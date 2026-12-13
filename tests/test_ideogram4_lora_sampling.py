"""CFG-mode and sampling-settings resolution for Ideogram 4 / 4.6 (replaces sampling_policy)."""

from argparse import Namespace
from types import SimpleNamespace

import pytest
import torch

from musubi_tuner.ideogram4 import ideogram4_utils
from musubi_tuner.ideogram4.variants import (
    SPECS,
    CfgMode,
    Ideogram4Variant,
    resolve_cfg_mode,
    resolve_sampling_settings,
)

V4 = SPECS[Ideogram4Variant.V4]
V46 = SPECS[Ideogram4Variant.V4_6]


def _args(**overrides):
    values = {
        "unconditional_dit": None,
        "use_unconditional_dit_for_lora_sampling": False,
        "sampler_preset": None,
        "initial_sigma": None,
    }
    values.update(overrides)
    return Namespace(**values)


# (spec, unconditional_dit, opt-in flag, lora_sampling) -> expected mode
CFG_TABLE = [
    (V4, None, False, True, CfgMode.SINGLE_DIT),
    (V4, None, True, True, CfgMode.SINGLE_DIT),
    (V4, "u.safetensors", False, True, CfgMode.SINGLE_DIT),
    (V4, "u.safetensors", True, True, CfgMode.UNCOND_DIT),
    (V4, None, False, False, CfgMode.SINGLE_DIT),
    (V4, "u.safetensors", False, False, CfgMode.UNCOND_DIT),
    (V46, None, False, True, CfgMode.NONE),
    (V46, None, True, True, CfgMode.NONE),
    (V46, None, False, False, CfgMode.NONE),
]


@pytest.mark.parametrize("spec,uncond,opt_in,lora_sampling,expected", CFG_TABLE)
def test_cfg_mode_resolution_table(spec, uncond, opt_in, lora_sampling, expected):
    args = _args(unconditional_dit=uncond, use_unconditional_dit_for_lora_sampling=opt_in)
    assert resolve_cfg_mode(spec, args, lora_sampling=lora_sampling) is expected


@pytest.mark.parametrize("lora_sampling", [True, False])
def test_unconditional_dit_refused_on_46(lora_sampling):
    with pytest.raises(ValueError, match="unconditional_dit"):
        resolve_cfg_mode(V46, _args(unconditional_dit="u.safetensors"), lora_sampling=lora_sampling)


def test_sampling_defaults_resolve_from_variant():
    v4 = resolve_sampling_settings(V4, _args(), lora_sampling=True)
    assert (v4.sampler_preset, v4.initial_sigma, v4.cfg_mode) == ("V4_DEFAULT_20", 1.004, CfgMode.SINGLE_DIT)
    v46 = resolve_sampling_settings(V46, _args(), lora_sampling=True)
    assert (v46.sampler_preset, v46.initial_sigma, v46.cfg_mode) == ("V4_6_TURBO_12", None, CfgMode.NONE)


def test_explicit_settings_are_kept():
    s = resolve_sampling_settings(V4, _args(sampler_preset="V4_TURBO_12", initial_sigma=1.0), lora_sampling=False)
    assert (s.sampler_preset, s.initial_sigma) == ("V4_TURBO_12", 1.0)


@pytest.mark.parametrize("spec,preset", [(V46, "V4_DEFAULT_20"), (V46, "V4_TURBO_12"), (V4, "V4_6_TURBO_12")])
def test_cross_variant_preset_refused(spec, preset):
    with pytest.raises(ValueError, match="not for"):
        resolve_sampling_settings(spec, _args(sampler_preset=preset), lora_sampling=True)


def test_every_preset_belongs_to_exactly_one_variant():
    owners = {}
    for spec in SPECS.values():
        for preset in spec.sampler_presets:
            assert preset not in owners
            owners[preset] = spec.variant
    assert set(owners) == set(ideogram4_utils.PRESETS)


class _CountingTransformer:
    def __init__(self):
        self.config = SimpleNamespace(in_channels=2)
        self.calls = 0

    def __call__(self, *, llm_features, x, t, position_ids, attention_mask, indicator):
        self.calls += 1
        return torch.zeros_like(x)


def _generate(cfg_mode, **kwargs):
    original_decode = ideogram4_utils.decode_tokens_to_images
    ideogram4_utils.decode_tokens_to_images = lambda *a, **k: ["image"]
    try:
        return ideogram4_utils.generate_images(
            autoencoder=object(),
            text_features=[torch.ones(2, 4)],
            height=32,
            width=32,
            device=torch.device("cpu"),
            cfg_mode=cfg_mode,
            seed=0,
            show_progress=False,
            **kwargs,
        )
    finally:
        ideogram4_utils.decode_tokens_to_images = original_decode


def test_cfg_none_runs_one_forward_per_step():
    transformer = _CountingTransformer()
    _generate(CfgMode.NONE, conditional_transformer=transformer, sampler_preset="V4_6_TURBO_12")
    assert transformer.calls == 12


def test_cfg_single_dit_runs_two_forwards_per_step():
    transformer = _CountingTransformer()
    _generate(CfgMode.SINGLE_DIT, conditional_transformer=transformer, sampler_preset="V4_TURBO_12")
    assert transformer.calls == 24


def test_cfg_uncond_dit_splits_forwards_between_dits():
    cond, uncond = _CountingTransformer(), _CountingTransformer()
    _generate(CfgMode.UNCOND_DIT, conditional_transformer=cond, unconditional_transformer=uncond, sampler_preset="V4_TURBO_12")
    assert (cond.calls, uncond.calls) == (12, 12)


def test_cfg_none_refuses_negative_inputs():
    with pytest.raises(ValueError, match="NONE"):
        _generate(
            CfgMode.NONE,
            conditional_transformer=_CountingTransformer(),
            unconditional_text_features=[torch.zeros(1, 4)],
            sampler_preset="V4_6_TURBO_12",
        )


def test_cfg_modes_are_exactly_the_handled_ones():
    # generate_images and process_sample_prompts branch on these three; a new mode must be handled there
    assert set(CfgMode) == {CfgMode.NONE, CfgMode.SINGLE_DIT, CfgMode.UNCOND_DIT}


def test_unknown_cfg_mode_is_refused():
    with pytest.raises(AssertionError):
        _generate("bogus", conditional_transformer=_CountingTransformer(), sampler_preset="V4_6_TURBO_12")
