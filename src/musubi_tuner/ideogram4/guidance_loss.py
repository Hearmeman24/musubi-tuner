"""Guidance loss for training LoRAs on a CFG-distilled Ideogram DiT (4.6).

Ideogram 4.6 samples without CFG, so its weights behave like ``g(c) = u + s*(c - u)``. Training on
the plain flow target pulls the LoRA out of that amplified space. The guidance loss instead trains
toward ``u + scale * (v_true - u)``, where ``v_true`` is the plain flow target and ``u`` is the
LoRA-active model's own no-grad prediction for the blank prompt at the same noisy input and time.
Samples whose noise level ``sigma`` is below ``sigma_min`` keep the plain target.

The blank-prompt features are written by ``ideogram4_cache_text_encoder_outputs.py --uncond_output``.
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass
from typing import Optional

import torch
from safetensors import safe_open
from safetensors.torch import save_file

logger = logging.getLogger(__name__)

UNCOND_CACHE_FORMAT = "ideogram4_guidance_uncond_v1"
UNCOND_CACHE_KEY = "llm_features"


def save_guidance_uncond_cache(path: str, features: torch.Tensor, text: str) -> None:
    if features.ndim != 2:
        raise ValueError(f"expected uncond features as (tokens, dim), got {tuple(features.shape)}")
    save_file(
        {UNCOND_CACHE_KEY: features.detach().to("cpu", torch.float32).contiguous()},
        path,
        metadata={"cache_format": UNCOND_CACHE_FORMAT, "uncond_text": text},
    )


def load_guidance_uncond_cache(path: str) -> torch.Tensor:
    with safe_open(path, framework="pt", device="cpu") as f:
        metadata = dict(f.metadata() or {})
        if metadata.get("cache_format") != UNCOND_CACHE_FORMAT:
            raise ValueError(f"{path}: cache_format must be {UNCOND_CACHE_FORMAT!r}, got {metadata.get('cache_format')!r}")
        if set(f.keys()) != {UNCOND_CACHE_KEY}:
            raise ValueError(f"{path}: expected exactly the key {UNCOND_CACHE_KEY!r}, got {sorted(f.keys())}")
        features = f.get_tensor(UNCOND_CACHE_KEY)
    if features.ndim != 2 or features.shape[0] < 1:
        raise ValueError(f"{path}: uncond features must be (tokens>=1, dim), got {tuple(features.shape)}")
    return features


def validate_guidance_loss_args(args: argparse.Namespace) -> None:
    scale = float(args.ideogram4_guidance_loss_scale)
    if scale < 0.0:
        raise ValueError(f"--ideogram4_guidance_loss_scale must be nonnegative, got {scale}")
    if not 0.0 <= float(args.ideogram4_guidance_loss_sigma_min) <= 1.0:
        raise ValueError(f"--ideogram4_guidance_loss_sigma_min must be in [0, 1], got {args.ideogram4_guidance_loss_sigma_min}")
    if scale > 0.0 and not args.ideogram4_guidance_loss_uncond_cache:
        raise ValueError(
            "--ideogram4_guidance_loss_scale requires --ideogram4_guidance_loss_uncond_cache"
            " (write one with ideogram4_cache_text_encoder_outputs.py --uncond_output)"
        )
    if scale == 0.0 and args.ideogram4_guidance_loss_uncond_cache:
        logger.warning("--ideogram4_guidance_loss_uncond_cache is ignored because --ideogram4_guidance_loss_scale is 0")


@dataclass(frozen=True)
class GuidanceLoss:
    scale: float
    sigma_min: float
    # (tokens, dim) blank-prompt features on CPU
    uncond_features: torch.Tensor

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> Optional["GuidanceLoss"]:
        """None when the guidance loss is off (scale 0)."""
        validate_guidance_loss_args(args)
        if float(args.ideogram4_guidance_loss_scale) == 0.0:
            return None
        return cls(
            scale=float(args.ideogram4_guidance_loss_scale),
            sigma_min=float(args.ideogram4_guidance_loss_sigma_min),
            uncond_features=load_guidance_uncond_cache(args.ideogram4_guidance_loss_uncond_cache),
        )

    def gate(self, sigma: torch.Tensor) -> torch.Tensor:
        """(B,) bool: the samples that get the guidance target (noise level sigma >= sigma_min)."""
        return sigma.reshape(-1) >= self.sigma_min

    def apply(self, v_true: torch.Tensor, uncond_pred: torch.Tensor, gate: torch.Tensor) -> tuple[torch.Tensor, dict[str, float]]:
        """Guidance target for the gated samples, the plain target elsewhere.

        ``uncond_pred`` holds the blank-prompt predictions of the gated samples only
        (``uncond_pred.shape[0] == gate.sum()``).
        """
        gated_true = v_true[gate].float()
        gap = gated_true - uncond_pred.detach().float()
        target = v_true.clone()
        target[gate] = (uncond_pred.detach().float() + self.scale * gap).to(v_true.dtype)
        return target, {"guidance/gap_rms": gap.pow(2).mean().sqrt().item()}
