"""Loading and encoding for MiniMax-H3-Image. The VAE encoder and the text encoder are MiniMax-H3's."""

import hashlib
import json
import logging
from collections.abc import Sequence

import torch
from accelerate import init_empty_weights
from safetensors import safe_open

from musubi_tuner.minimax_h3.model import MiniMaxH3Config
from musubi_tuner.minimax_h3.text_encoder import H3Presentation, encode_h3_presentation
from musubi_tuner.minimax_h3_image.model import NUM_STEPS, SIGMA_GRID, MiniMaxH3ImageModel, released_config
from musubi_tuner.utils.safetensors_utils import load_split_weights

logger = logging.getLogger(__name__)

MAX_TEXT_TOKENS = 4096  # the release's prompt cap


def _check_checkpoint(path: str, config: MiniMaxH3Config) -> None:
    """Refuse the MiniMax-H3 video DiT and other files before reading 66 GB."""
    with safe_open(path, framework="pt", device="cpu") as f:
        keys = set(f.keys())
        metadata = f.metadata() or {}
        if "adaln_t_table" not in keys or "final_layer.video_out.weight" not in keys:
            raise ValueError(f"{path} is not a pruned MiniMax-H3-Image DiT (minimax_h3_image_pruned_bf16.safetensors)")
        rows = f.get_slice("final_layer.video_out.weight").get_shape()[0]
    if "audio_patch_proj.weight" in keys or rows != NUM_STEPS * config.video_patch_dim:
        raise ValueError(
            f"{path} is not MiniMax-H3-Image: it needs {NUM_STEPS} output heads and no audio stream. "
            "The MiniMax-H3 video DiT trains with minimax_h3_train_network.py."
        )
    if any(key.endswith((".comfy_quant", ".weight_scale")) for key in keys):
        raise ValueError(f"{path} is quantized: MiniMax-H3-Image trains on the bf16 file only")
    grid = json.loads(metadata.get("config", "{}")).get("transformer", {}).get("pdd_sigmas")
    if grid is not None and tuple(grid) != SIGMA_GRID:
        raise ValueError(f"{path} was distilled on another sigma grid: {grid}")


def load_transformer(
    path: str,
    *,
    device,
    attn_mode: str = "torch",
    split_attn: bool = False,
    disable_mmap: bool = False,
    config: MiniMaxH3Config | None = None,
) -> MiniMaxH3ImageModel:
    """Every tensor keeps the dtype it is stored in: bf16, with fp32 in and out projections and fp16 AdaLN weights."""
    config = released_config() if config is None else config
    _check_checkpoint(path, config)
    logger.info(f"Loading MiniMax-H3-Image DiT from {path}, device={device}")
    state_dict = load_split_weights(path, device=device, disable_mmap=disable_mmap)
    state_dict = {k: v for k, v in state_dict.items() if not k.endswith(".comfy_attention.config")}  # ComfyUI's own marker
    with init_empty_weights():
        model = MiniMaxH3ImageModel(config, attn_mode=attn_mode, split_attn=split_attn)
    model.load_state_dict(state_dict, strict=True, assign=True)
    return model.to(device).eval().requires_grad_(False)


@torch.no_grad()
def encode_images(vae, pixels: torch.Tensor, item_keys: Sequence[str]) -> torch.Tensor:
    """(B, 3, H, W) in [-1, 1] -> (B, 24, H/16, W/16) normalized posterior samples, seeded per item."""
    mean, logvar = vae.encode_moments(pixels).float().squeeze(2).chunk(2, dim=1)
    noise = []
    for key in item_keys:
        seed = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "little") % 2**63
        noise.append(torch.randn(mean.shape[1:], generator=torch.Generator().manual_seed(seed)))
    sample = mean + torch.exp(0.5 * logvar.clamp(-30.0, 20.0)) * torch.stack(noise).to(mean)
    shape = (1, -1, 1, 1)
    return (sample - vae.latents_mean.view(shape).to(sample)) / vae.latents_std.view(shape).to(sample)


def encode_prompt(processor, text_encoder, prompt: str) -> torch.Tensor:
    """One prompt, used verbatim -> (tokens, 5120) layer-50 hidden states."""
    features, _ = encode_h3_presentation(processor, text_encoder, H3Presentation(text=prompt))
    if features.shape[0] > MAX_TEXT_TOKENS:
        logger.warning(f"prompt has {features.shape[0]} tokens; only the first {MAX_TEXT_TOKENS} are used: {prompt[:80]!r}...")
    return features[:MAX_TEXT_TOKENS]  # the text encoder is causal, so cutting its output equals cutting the prompt
