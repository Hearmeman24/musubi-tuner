"""Ideogram 4 model variants and the sampling settings each one implies.

Ideogram 4.6 is the Ideogram 4 backbone plus a reference-image input path
(``ref_latent_proj`` + ``reference_latent_indicator``). Only text-to-image is
supported here, so 4.6 differs from 4 in three places: the two extra modules
(built so the strict load passes), the 12-step CFG-free sampler preset, and the
first-sigma convention. Everything that depends on the variant is read from
``SPECS`` below; the variant itself is detected once from the checkpoint keys.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from enum import Enum
from typing import Mapping, Optional, Sequence


# (str, Enum) rather than StrEnum: the package still supports Python 3.10
class Ideogram4Variant(str, Enum):
    V4 = "ideogram4"
    V4_6 = "ideogram4.6"


class CfgMode(str, Enum):
    """How a sampling step combines predictions.

    NONE: one conditional forward per step (Ideogram 4.6, a CFG-free distillation).
    SINGLE_DIT: the conditional DiT also runs the negative prompt (V4 default for LoRA sampling).
    UNCOND_DIT: the separate unconditional DiT runs the image-only negative (V4 official CFG).
    """

    NONE = "none"
    SINGLE_DIT = "single_dit"
    UNCOND_DIT = "uncond_dit"


@dataclass(frozen=True)
class VariantSpec:
    variant: Ideogram4Variant
    # in-features of ref_latent_proj (0 = no reference path)
    ref_in_channels: int
    sampler_presets: tuple[str, ...]
    default_sampler_preset: str
    # first-sigma override applied by default (None = start at the schedule's own first sigma)
    default_initial_sigma: Optional[float]
    uses_cfg: bool
    allows_unconditional_dit: bool


IDEOGRAM46_REF_IN_CHANNELS = 512

SPECS: dict[Ideogram4Variant, VariantSpec] = {
    Ideogram4Variant.V4: VariantSpec(
        variant=Ideogram4Variant.V4,
        ref_in_channels=0,
        sampler_presets=("V4_QUALITY_48", "V4_DEFAULT_20", "V4_TURBO_12"),
        default_sampler_preset="V4_DEFAULT_20",
        default_initial_sigma=1.004,
        uses_cfg=True,
        allows_unconditional_dit=True,
    ),
    Ideogram4Variant.V4_6: VariantSpec(
        variant=Ideogram4Variant.V4_6,
        ref_in_channels=IDEOGRAM46_REF_IN_CHANNELS,
        sampler_presets=("V4_6_TURBO_12",),
        default_sampler_preset="V4_6_TURBO_12",
        # ai-toolkit and ComfyUI start at the schedule's first sigma and end at 0
        default_initial_sigma=None,
        uses_cfg=False,
        allows_unconditional_dit=False,
    ),
}

REF_LATENT_PROJ_WEIGHT_KEY = "ref_latent_proj.weight"


def detect_variant_from_shapes(shapes: Mapping[str, Sequence[int]]) -> Ideogram4Variant:
    """Pick the variant from a checkpoint's tensor shapes (key -> shape)."""
    ref_shape = shapes.get(REF_LATENT_PROJ_WEIGHT_KEY)
    if ref_shape is None:
        return Ideogram4Variant.V4
    if len(ref_shape) == 2 and int(ref_shape[1]) == IDEOGRAM46_REF_IN_CHANNELS:
        return Ideogram4Variant.V4_6
    raise ValueError(
        f"unrecognized Ideogram checkpoint: {REF_LATENT_PROJ_WEIGHT_KEY} has shape {list(ref_shape)},"
        f" expected [*, {IDEOGRAM46_REF_IN_CHANNELS}] for Ideogram 4.6"
    )


def validate_sampler_preset(spec: VariantSpec, preset: str) -> str:
    if preset not in spec.sampler_presets:
        raise ValueError(f"sampler preset {preset!r} is not for {spec.variant.value}; choices: {list(spec.sampler_presets)}")
    return preset


def resolve_cfg_mode(spec: VariantSpec, args: argparse.Namespace, *, lora_sampling: bool) -> CfgMode:
    """The single place that decides how sampling combines predictions.

    ``lora_sampling`` is True for training-time samples: there only the conditional DiT carries the
    LoRA, so the unconditional DiT is used only on explicit opt-in.
    """
    unconditional_dit = getattr(args, "unconditional_dit", None)
    if not spec.uses_cfg:
        if unconditional_dit:
            raise ValueError(f"--unconditional_dit is not supported for {spec.variant.value} (it samples without CFG)")
        return CfgMode.NONE
    if not unconditional_dit:
        return CfgMode.SINGLE_DIT
    if lora_sampling and not getattr(args, "use_unconditional_dit_for_lora_sampling", False):
        return CfgMode.SINGLE_DIT
    return CfgMode.UNCOND_DIT


@dataclass(frozen=True)
class SamplingSettings:
    variant: Ideogram4Variant
    sampler_preset: str
    initial_sigma: Optional[float]
    cfg_mode: CfgMode


def resolve_sampling_settings(spec: VariantSpec, args: argparse.Namespace, *, lora_sampling: bool) -> SamplingSettings:
    """Fill ``--sampler_preset`` / ``--initial_sigma`` defaults from the variant and pick the CFG mode."""
    preset = getattr(args, "sampler_preset", None)
    preset = spec.default_sampler_preset if preset is None else validate_sampler_preset(spec, preset)
    initial_sigma = getattr(args, "initial_sigma", None)
    if initial_sigma is None:
        initial_sigma = spec.default_initial_sigma
    return SamplingSettings(
        variant=spec.variant,
        sampler_preset=preset,
        initial_sigma=initial_sigma,
        cfg_mode=resolve_cfg_mode(spec, args, lora_sampling=lora_sampling),
    )
