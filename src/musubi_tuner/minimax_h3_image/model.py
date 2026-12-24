"""MiniMax-H3-Image: the MiniMax-H3 DiT without its audio stream, distilled to six steps for still images.

This is a separate checkpoint from MiniMax-H3 (one-frame training of the video DiT is `minimax_h3_* --one_frame`).
The blocks, text refiner and patching are MiniMax-H3's. What differs:

  - the packed sequence is [image | text | padding]: no audio rows. Order does not matter to the network, since every
    row carries its own rotary position; the released code puts the text first
  - six output heads, one per step of the sigma grid the model was distilled on. Head 0 is complete, heads 1 to 5 are
    offsets from it. Sampling uses exactly these six sigmas, so training draws only from them
  - batches: samples may have different text lengths and different steps

The structure follows AI-Toolkit's port (https://github.com/ostris/ai-toolkit, MIT).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from musubi_tuner.minimax_h3.model import MLP, Attention, MiniMaxH3Config, TokenRefiner
from musubi_tuner.minimax_h3.packing import H3VideoGeometry, _frame_grid, _unpack_video_rows, pack_video_rows
from musubi_tuner.modules.attention import AttentionParams
from musubi_tuner.utils.model_utils import create_cpu_offloading_wrapper

# The grid the heads were distilled on (pdd_config.json of the release); the last entry is the end of sampling
SIGMA_GRID = (1.0, 0.9675236940383911, 0.8875485062599182, 0.75, 0.5327739119529724, 0.23200887441635132, 0.0)
NUM_STEPS = len(SIGMA_GRID) - 1

# AdaLN rows of one timestep: 0 = image, 1 = text, 2 = audio (unused here, but the weights have it)
_MODALITIES = 3


def released_config() -> MiniMaxH3Config:
    return MiniMaxH3Config(time_embed_dim=8, adaln_curve_grid=1025)


class ImageAdalnProj(nn.Module):
    """Timestep embedding -> per-sample modulation, computed in fp32 whatever the stored dtype (the file has fp16
    weights, whose products can overflow fp16) and also under autocast."""

    def __init__(self, timestep_dim: int, hidden_size: int, expand: int, modalities: int, *, dtype, device=None):
        super().__init__()
        self.expand, self.modalities, self.hidden_size = expand, modalities, hidden_size
        self.linear = nn.Linear(timestep_dim, expand * hidden_size * modalities, dtype=dtype, device=device)

    def forward(self, timestep_embedding: torch.Tensor, dtype: torch.dtype) -> tuple[torch.Tensor, ...]:
        """(B, timestep_dim) -> ``expand`` tensors of (B, modalities, hidden)"""
        with torch.autocast(timestep_embedding.device.type, enabled=False):
            projected = F.linear(timestep_embedding.float(), self.linear.weight.float(), self.linear.bias.float())
        projected = projected.view(projected.shape[0], self.modalities, self.expand, self.hidden_size)
        return projected.to(dtype).unbind(2)


def _scale_shift(x: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor, num_image: int) -> torch.Tensor:
    image = x[:, :num_image] * (1.0 + scale[:, 0:1]) + shift[:, 0:1]
    text = x[:, num_image:] * (1.0 + scale[:, 1:2]) + shift[:, 1:2]
    return torch.cat((image, text), dim=1)


def _gate(x: torch.Tensor, gate: torch.Tensor, num_image: int) -> torch.Tensor:
    return torch.cat((x[:, :num_image] * gate[:, 0:1], x[:, num_image:] * gate[:, 1:2]), dim=1)


class H3ImageBlock(nn.Module):
    def __init__(self, config: MiniMaxH3Config, *, attn_mode: str, split_attn: bool, dtype, device=None):
        super().__init__()
        self.norm1 = nn.RMSNorm(config.hidden_size, eps=config.norm_eps, dtype=dtype, device=device)
        self.norm2 = nn.RMSNorm(config.hidden_size, eps=config.norm_eps, dtype=dtype, device=device)
        self.attn = Attention(
            config.hidden_size,
            config.num_attention_heads,
            config.attention_head_dim,
            config.qk_norm_eps,
            attn_mode=attn_mode,
            split_attn=split_attn,
            dtype=dtype,
            device=device,
        )
        self.mlp = MLP(config.hidden_size, config.ffn_hidden_size, dtype=dtype, device=device)
        self.adaln_proj = ImageAdalnProj(config.time_embed_dim, config.hidden_size, 6, _MODALITIES, dtype=dtype, device=device)

    def forward(
        self,
        x: torch.Tensor,
        timestep_embedding: torch.Tensor,
        rotation_table: torch.Tensor,
        attn_params: AttentionParams,
        num_image: int,
    ) -> torch.Tensor:
        shift_a, scale_a, gate_a, shift_f, scale_f, gate_f = self.adaln_proj(timestep_embedding, x.dtype)
        y = _scale_shift(self.norm1(x), scale_a, shift_a, num_image)
        x = x + _gate(self.attn(y, rotation_table, attn_params), gate_a, num_image)
        y = _scale_shift(self.norm2(x), scale_f, shift_f, num_image)
        return x + _gate(self.mlp(y), gate_f, num_image)


class ImageFinalLayer(nn.Module):
    def __init__(self, config: MiniMaxH3Config, *, dtype, device=None):
        super().__init__()
        self.norm = nn.RMSNorm(config.hidden_size, eps=config.final_norm_eps, dtype=dtype, device=device)
        self.adaln_proj = ImageAdalnProj(config.time_embed_dim, config.hidden_size, 2, 1, dtype=dtype, device=device)
        self.video_out = nn.Linear(config.hidden_size, NUM_STEPS * config.video_patch_dim, dtype=torch.float32, device=device)

    def forward(self, x: torch.Tensor, timestep_embedding: torch.Tensor, steps: torch.Tensor) -> torch.Tensor:
        shift, scale = self.adaln_proj(timestep_embedding, x.dtype)
        x = self.norm(x) * (1.0 + scale) + shift
        with torch.autocast(x.device.type, enabled=False):
            heads = self.video_out(x.float())
        heads = heads.view(x.shape[0], x.shape[1], NUM_STEPS, -1)
        offset = heads[torch.arange(x.shape[0], device=x.device), :, steps]
        return heads[:, :, 0] + offset * (steps > 0)[:, None, None]


class MiniMaxH3ImageModel(nn.Module):
    def __init__(
        self,
        config: MiniMaxH3Config | None = None,
        *,
        attn_mode: str = "torch",
        split_attn: bool = False,
        dtype: torch.dtype = torch.bfloat16,
        device=None,
    ):
        super().__init__()
        config = released_config() if config is None else config
        if config.adaln_curve_grid is None:
            raise ValueError("MiniMax-H3-Image is supported in its pruned form only (adaln_t_table)")
        self.config = config
        self.attn_mode = attn_mode
        self.split_attn = split_attn
        kwargs = dict(attn_mode=attn_mode, split_attn=split_attn, dtype=dtype, device=device)
        self.video_patch_proj = nn.Linear(config.video_patch_dim, config.hidden_size, dtype=torch.float32, device=device)
        self.condition_proj = nn.Linear(config.text_dim, config.hidden_size, dtype=dtype, device=device)
        table = torch.empty(config.adaln_curve_grid, config.time_embed_dim, dtype=torch.float32, device=device)
        self.register_buffer("adaln_t_table", table)
        self.rope = nn.Module()
        self.rope.register_buffer("inv_freq", torch.empty(config.rope_inv_freq_len, dtype=torch.float32, device=device))
        self.token_refiner = TokenRefiner(config, **kwargs)
        self.blocks = nn.ModuleList([H3ImageBlock(config, **kwargs) for _ in range(config.num_layers)])
        self.final_layer = ImageFinalLayer(config, dtype=dtype, device=device)
        self.gradient_checkpointing = False
        self.activation_cpu_offloading = False

    @property
    def device(self) -> torch.device:
        return self.video_patch_proj.weight.device

    @property
    def dtype(self) -> torch.dtype:
        return self.token_refiner.final_norm.weight.dtype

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

    def _timestep_embedding(self, steps: torch.Tensor) -> torch.Tensor:
        """The model's time is 1 - sigma, read off the published curve table in fp32."""
        t = 1.0 - torch.tensor(SIGMA_GRID, dtype=torch.float32, device=steps.device)[steps]
        table = self.adaln_t_table
        position = t * (table.shape[0] - 1)
        lower = position.floor().long().clamp(max=table.shape[0] - 2)
        return torch.lerp(table[lower], table[lower + 1], (position - lower)[:, None])

    def _rotation_table(self, text_lengths: Sequence[int], height: int, width: int, text_len: int, device) -> torch.Tensor:
        """Image rows sit at (that sample's text length, h, w), text row i at (i, 0, 0)."""
        frame, _ = _frame_grid(H3VideoGeometry(1, height, width))
        num_image = frame.shape[0]
        positions = torch.zeros(len(text_lengths), num_image + text_len, 3, dtype=torch.float32)
        positions[:, :num_image, 0] = torch.tensor(text_lengths, dtype=torch.float32)[:, None]
        positions[:, :num_image, 1:] = frame.float()
        positions[:, num_image:, 0] = torch.arange(text_len, dtype=torch.float32)
        angles = (positions.to(device, non_blocking=True).unsqueeze(-1) * self.rope.inv_freq.to(device)).flatten(2)
        cosine, sine = angles.cos(), angles.sin()
        # the layout minimax_h3.model._apply_rope_split_half reads: one 2x2 rotation per (row, pair)
        return torch.stack((cosine, -sine, sine, cosine), dim=-1).unflatten(-1, (2, 2)).unsqueeze(2).to(self.dtype)

    def _attention_params(self, img_len: int, text_mask: torch.Tensor | None, text_lengths: Sequence[int]) -> AttentionParams:
        if text_mask is None:  # no padding: one plain call without a mask, also under split attention
            return AttentionParams.create_attention_params(self.attn_mode, False)
        params = AttentionParams.create_attention_params_from_mask(
            self.attn_mode, self.split_attn, img_len, text_mask, host_text_seqlens=text_lengths
        )
        # Padding shared by every sample is a compile bucket; trimming it would bring back one shape per text length
        return replace(params, uniform_seqlen=None)

    def forward(
        self, latents: torch.Tensor, steps: torch.Tensor, text_features: torch.Tensor, text_lengths: Sequence[int]
    ) -> torch.Tensor:
        """Predict the data-ward velocity (clean - noise).

        Args:
            latents: (B, 24, H, W) normalized latents at sigma ``SIGMA_GRID[steps]``.
            steps: (B,) integer positions in the sigma grid, 0 (pure noise) to 5.
            text_features: (B, S, text_dim), right-padded.
            text_lengths: valid tokens per sample as Python ints, so that no block needs a GPU to CPU sync.
        """
        batch, _, height, width = latents.shape
        text_len = text_features.shape[1]
        text_lengths = [int(n) for n in text_lengths]
        if text_features.shape[0] != batch or len(text_lengths) != batch or steps.shape != (batch,):
            raise ValueError("latents, steps, text_features and text_lengths must have the same batch size")
        if min(text_lengths) < 1 or max(text_lengths) > text_len:
            raise ValueError(f"text lengths {text_lengths} must be between 1 and the padded length {text_len}")

        device, dtype = latents.device, self.dtype
        rows = pack_video_rows(latents.unsqueeze(2))
        num_image = rows.shape[1]
        text_mask = None
        if min(text_lengths) < text_len:
            lengths = torch.tensor(text_lengths).to(device, non_blocking=True)
            text_mask = torch.arange(text_len, device=device)[None] < lengths[:, None]

        steps = steps.to(device)
        timestep_embedding = self._timestep_embedding(steps)
        rotation_table = self._rotation_table(text_lengths, height, width, text_len, device)

        with torch.autocast(device.type, enabled=False):
            image = self.video_patch_proj(rows.float()).to(dtype)
        text = self.condition_proj(text_features.to(dtype)).to(dtype)
        text = self.token_refiner(text, self._attention_params(0, text_mask, text_lengths))

        x = torch.cat((image, text), dim=1)
        if torch.is_grad_enabled():
            # Same autograd state into every block, so torch.compile does not build a separate graph for the first one
            x.requires_grad_(True)
        attn_params = self._attention_params(num_image, text_mask, text_lengths)
        for block in self.blocks:
            x = self._run_block(block, x, timestep_embedding, rotation_table, attn_params, num_image)

        rows = self.final_layer(x[:, :num_image], timestep_embedding, steps)
        return _unpack_video_rows(rows, H3VideoGeometry(1, height, width)).squeeze(2)
