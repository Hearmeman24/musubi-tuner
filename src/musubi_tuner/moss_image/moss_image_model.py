"""MOSS-Image DiT, text-to-image only.

Adapted from AI-Toolkit's MOSS-Image transformer (https://github.com/ostris/ai-toolkit, MIT, see
LICENSE.ai-toolkit in this directory). Module names follow the Comfy-Org/MOSS-Image files, with each
block's q/k/v fused into ``proj.qkv``.

One stream: image tokens, then text tokens, through blocks that share one AdaLN modulation. The text
first goes through a two-block refiner. The original evaluates every prompt at its true length; here a
batch is right-padded and the padding is masked out of every attention, with the same result.
"""

from dataclasses import dataclass, replace
from typing import Optional, Sequence

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from musubi_tuner.modules.attention import AttentionParams, attention
from musubi_tuner.utils.model_utils import create_cpu_offloading_wrapper


@dataclass(frozen=True)
class MossImageConfig:
    dim: int = 3072
    ffn_dim: int = 8192
    num_heads: int = 24
    num_layers: int = 42
    text_dim: int = 4096
    freq_dim: int = 256
    latent_channels: int = 128
    rope_base: float = 10000.0

    def __post_init__(self):
        if self.dim % self.num_heads or (self.dim // self.num_heads) % 8:
            raise ValueError("dim must divide into heads with a head dim divisible by 8")

    @property
    def head_dim(self) -> int:
        return self.dim // self.num_heads


# (sin, cos), each (B, L, 1, head_dim) in the compute dtype
Rope = tuple[torch.Tensor, torch.Tensor]


class RMSNorm(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.rms_norm(x.float(), (x.shape[-1],), eps=1e-6)
        return y.to(x.dtype) * self.weight


def situ(hidden: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    return (4.0 * torch.tanh(gate / 4.0) * torch.sigmoid(gate)) * (25.0 * torch.tanh(hidden / 25.0))


def apply_rope(x: torch.Tensor, rope: Rope) -> torch.Tensor:
    sin, cos = rope
    a, b = x.chunk(2, -1)
    return x * cos + torch.cat((-b, a), -1) * sin


def rope_bands(head_dim: int, base: float) -> torch.Tensor:
    num_bands = head_dim // 8
    exponent = torch.arange(num_bands, dtype=torch.float32) / num_bands
    return 1 / (base**exponent)


def joint_attention(qkv: torch.Tensor, q_norm: RMSNorm, k_norm: RMSNorm, heads: int, rope: Rope, attn_params: AttentionParams):
    """(B, L, 3 * D) fused projections -> (B, L, D). q and k are normalized per head, then rotated."""
    q, k, v = (t.unflatten(-1, (heads, -1)) for t in qkv.chunk(3, -1))
    q = apply_rope(q_norm(q), rope).to(v.dtype)
    k = apply_rope(k_norm(k), rope).to(v.dtype)
    return attention(q, k, v, attn_params=attn_params)


class MossImageTextBlock(nn.Module):
    """Text refiner block: no modulation, biased projections."""

    def __init__(self, dim: int, ffn_dim: int, heads: int):
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = RMSNorm(dim), RMSNorm(dim)
        self.q_norm, self.k_norm = RMSNorm(dim // heads), RMSNorm(dim // heads)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.ffn_gate, self.ffn_up = nn.Linear(dim, ffn_dim), nn.Linear(dim, ffn_dim)
        self.ffn_down = nn.Linear(ffn_dim, dim)

    def forward(self, x: torch.Tensor, rope: Rope, attn_params: AttentionParams) -> torch.Tensor:
        x = x + self.proj(joint_attention(self.qkv(self.norm1(x)), self.q_norm, self.k_norm, self.heads, rope, attn_params))
        y = self.norm2(x)
        return x + self.ffn_down(situ(self.ffn_up(y), self.ffn_gate(y)))


class MossImageTextEmbedder(nn.Module):
    def __init__(self, text_dim: int, dim: int, ffn_dim: int, heads: int):
        super().__init__()
        self.proj = nn.Linear(text_dim, dim)
        self.blocks = nn.ModuleList([MossImageTextBlock(dim, ffn_dim, heads) for _ in range(2)])


class MossImageBlock(nn.Module):
    def __init__(self, dim: int, ffn_dim: int, heads: int):
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = RMSNorm(dim), RMSNorm(dim)
        self.q_norm, self.k_norm = RMSNorm(dim // heads), RMSNorm(dim // heads)
        self.proj = nn.ModuleDict(
            {
                "qkv": nn.Linear(dim, 3 * dim, bias=False),
                "o": nn.Linear(dim, dim, bias=False),
                "ffn_up_gate": nn.Linear(dim, 2 * ffn_dim, bias=False),
                "ffn_down": nn.Linear(ffn_dim, dim, bias=False),
            }
        )

    def forward(self, x: torch.Tensor, rope: Rope, modulation: torch.Tensor, attn_params: AttentionParams) -> torch.Tensor:
        """modulation: (B, 6, D) as shift, scale, gate for the attention, then the same for the MLP."""
        shift_a, scale_a, gate_a, shift_f, scale_f, gate_f = modulation.unsqueeze(2).unbind(1)

        y = self.norm1(x) * (1 + scale_a) + shift_a
        attn = joint_attention(self.proj["qkv"](y), self.q_norm, self.k_norm, self.heads, rope, attn_params)
        x = x + self.proj["o"](attn) * gate_a

        y = self.norm2(x) * (1 + scale_f) + shift_f
        hidden, ffn_gate = self.proj["ffn_up_gate"](y).chunk(2, -1)
        return x + self.proj["ffn_down"](situ(hidden, ffn_gate)) * gate_f


class MossImageTransformer(nn.Module):
    def __init__(self, config: Optional[MossImageConfig] = None, attn_mode: str = "torch", split_attn: bool = False):
        super().__init__()
        config = MossImageConfig() if config is None else config
        self.config = config
        self.attn_mode = attn_mode
        self.split_attn = split_attn
        dim, ffn_dim, heads = config.dim, config.ffn_dim, config.num_heads
        self.video_embedder = nn.Linear(config.latent_channels, dim)
        self.text_embedder = MossImageTextEmbedder(config.text_dim, dim, ffn_dim, heads)
        self.time_embedding = nn.Sequential(nn.Linear(config.freq_dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.shared_block_modulation = nn.Linear(dim, 6 * dim)
        self.layers = nn.ModuleList([MossImageBlock(dim, ffn_dim, heads) for _ in range(config.num_layers)])
        self.final_norm_video = RMSNorm(dim)
        self.final_linear_video = nn.Linear(dim, config.latent_channels, bias=False)
        self.video_head_modulation = nn.Linear(dim, 2 * dim)
        self.gradient_checkpointing = False
        self.activation_cpu_offloading = False

    @property
    def device(self) -> torch.device:
        return self.final_norm_video.weight.device

    @property
    def dtype(self) -> torch.dtype:
        return self.final_norm_video.weight.dtype

    def enable_gradient_checkpointing(self, activation_cpu_offloading: bool = False):
        self.gradient_checkpointing = True
        self.activation_cpu_offloading = activation_cpu_offloading

    def disable_gradient_checkpointing(self):
        self.gradient_checkpointing = False
        self.activation_cpu_offloading = False

    def _run_block(self, block: nn.Module, *args):
        if not (self.gradient_checkpointing and torch.is_grad_enabled()):
            return block(*args)
        if self.activation_cpu_offloading:
            block = create_cpu_offloading_wrapper(block, self.device)
        return checkpoint(block, *args, use_reentrant=False)

    def _rope(self, text_lengths: Sequence[int], height: int, width: int, text_len: int, device: torch.device) -> Rope:
        """Coordinates are (reference, frame, h, w): image tokens sit at (0, that sample's true text length,
        centered h, centered w), text token i at (0, i, 0, 0). Phases are computed in fp32."""
        batch = len(text_lengths)
        num_image = height * width
        coords = torch.zeros(batch, num_image + text_len, 4, device=device)
        lengths = torch.tensor(text_lengths, dtype=torch.float32).to(device, non_blocking=True)
        coords[:, :num_image, 1] = lengths[:, None]
        h = torch.arange(height, device=device, dtype=torch.float32) - (height - 1) / 2
        w = torch.arange(width, device=device, dtype=torch.float32) - (width - 1) / 2
        coords[:, :num_image, 2] = h.repeat_interleave(width)
        coords[:, :num_image, 3] = w.repeat(height)
        coords[:, num_image:, 1] = torch.arange(text_len, device=device, dtype=torch.float32)

        phase = coords.unsqueeze(-1) * rope_bands(self.config.head_dim, self.config.rope_base).to(device)
        phase = phase.flatten(-2)  # (B, L, head_dim / 2)
        phase = torch.cat((phase, phase), -1).unsqueeze(-2)
        return phase.sin().to(self.dtype), phase.cos().to(self.dtype)

    def _time_modulation(self, timestep: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        half = self.config.freq_dim // 2
        freq = 10000 ** (-torch.arange(half, device=timestep.device, dtype=torch.float64) / half)
        phase = timestep.double()[:, None] * freq
        embedding = torch.cat((phase.cos(), phase.sin()), -1).to(self.dtype)
        time = self.time_embedding(embedding).to(self.dtype)
        batch = timestep.shape[0]
        return self.shared_block_modulation(time).view(batch, 6, -1), self.video_head_modulation(time).view(batch, 2, -1)

    def _attention_params(self, img_len: int, text_mask: Optional[torch.Tensor], text_lengths: Sequence[int]) -> AttentionParams:
        if text_mask is None:  # no padding: one plain call without a mask, also under split attention
            return AttentionParams.create_attention_params(self.attn_mode, False)
        params = AttentionParams.create_attention_params_from_mask(
            self.attn_mode, self.split_attn, img_len, text_mask, host_text_seqlens=text_lengths
        )
        # Padding is only added on purpose when every sample has the same length (a compile bucket). Trimming it
        # away inside attention() would bring back one shape, and one recompile, per text length.
        return replace(params, uniform_seqlen=None)

    def forward(
        self, latents: torch.Tensor, timestep: torch.Tensor, text_features: torch.Tensor, text_lengths: Sequence[int]
    ) -> torch.Tensor:
        """Predict the velocity (noise - clean).

        Args:
            latents: (B, C, H, W) normalized FLUX.2 latents.
            timestep: (B,) in 0..1000, 1000 = pure noise.
            text_features: (B, S, text_dim), right-padded.
            text_lengths: valid tokens per sample as Python ints, so that no block needs a GPU to CPU sync.
        """
        batch, channels, height, width = latents.shape
        text_len = text_features.shape[1]
        text_lengths = [int(n) for n in text_lengths]
        if channels != self.config.latent_channels:
            raise ValueError(f"expected {self.config.latent_channels} latent channels, got {channels}")
        if text_features.shape[0] != batch or len(text_lengths) != batch or timestep.shape != (batch,):
            raise ValueError("latents, timestep, text_features and text_lengths must have the same batch size")
        if min(text_lengths) < 1 or max(text_lengths) > text_len:
            raise ValueError(f"text lengths {text_lengths} must be between 1 and the padded length {text_len}")

        device, dtype = latents.device, self.dtype
        num_image = height * width
        text_mask = None
        if min(text_lengths) < text_len:
            lengths = torch.tensor(text_lengths).to(device, non_blocking=True)
            text_mask = torch.arange(text_len, device=device)[None] < lengths[:, None]

        modulation, head = self._time_modulation(timestep)
        rope = self._rope(text_lengths, height, width, text_len, device)
        text_rope = (rope[0][:, num_image:], rope[1][:, num_image:])

        text = self.text_embedder.proj(text_features.to(dtype))
        text_params = self._attention_params(0, text_mask, text_lengths)
        for block in self.text_embedder.blocks:
            text = self._run_block(block, text, text_rope, text_params)

        image = self.video_embedder(latents.flatten(2).transpose(1, 2).contiguous().to(dtype))
        x = torch.cat((image, text), 1)
        if torch.is_grad_enabled():
            # Same autograd state into every block, so torch.compile does not build a separate graph for the first one
            x.requires_grad_(True)
        joint_params = self._attention_params(num_image, text_mask, text_lengths)
        for block in self.layers:
            x = self._run_block(block, x, rope, modulation, joint_params)

        x = self.final_norm_video(x[:, :num_image])
        x = x * (1 + head[:, 1, None]) + head[:, 0, None]
        x = self.final_linear_video(x)
        return x.transpose(1, 2).reshape(batch, channels, height, width)
