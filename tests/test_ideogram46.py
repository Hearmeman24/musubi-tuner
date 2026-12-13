"""Ideogram 4.6 (text-to-image) support: CPU-only, tiny configs, no real weights."""

import json
import math
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from accelerate import init_empty_weights
from safetensors.torch import save_file

from musubi_tuner.ideogram4 import ideogram4_utils
from musubi_tuner.ideogram4.constants import IMAGE_POSITION_OFFSET, LLM_TOKEN_INDICATOR, OUTPUT_IMAGE_INDICATOR
from musubi_tuner.ideogram4.guidance_loss import (
    GuidanceLoss,
    load_guidance_uncond_cache,
    save_guidance_uncond_cache,
    validate_guidance_loss_args,
)
from musubi_tuner.ideogram4.ideogram4_model import Ideogram4Config, Ideogram4Transformer
from musubi_tuner.ideogram4.sampler_configs import PRESETS
from musubi_tuner.ideogram4.variants import (
    IDEOGRAM46_REF_IN_CHANNELS,
    Ideogram4Variant,
    detect_variant_from_shapes,
)
from musubi_tuner.training import timesteps as timestep_utils

MANIFEST = json.loads((Path(__file__).parent / "fixtures" / "ideogram46_bf16_manifest.json").read_text())
MANIFEST_SHAPES = {k: v["shape"] for k, v in MANIFEST["tensors"].items()}
REF_KEYS = {"ref_latent_proj.weight", "ref_latent_proj.bias", "reference_latent_indicator.weight"}


def _tiny_config(ref_in_channels=0):
    return Ideogram4Config(
        emb_dim=32,
        num_layers=2,
        num_heads=2,
        intermediate_size=64,
        adanln_dim=16,
        in_channels=8,
        llm_features_dim=12,
        mrope_section=(4, 2, 2),
        ref_in_channels=ref_in_channels,
    )


def _tiny_pair():
    """A V4 and a 4.6 tiny model sharing every backbone weight."""
    torch.manual_seed(0)
    v46 = Ideogram4Transformer(_tiny_config(ref_in_channels=IDEOGRAM46_REF_IN_CHANNELS)).eval()
    with torch.no_grad():
        for p in v46.parameters():
            p.normal_(0.0, 0.2)
    v4 = Ideogram4Transformer(_tiny_config()).eval()
    v4.load_state_dict({k: v for k, v in v46.state_dict().items() if k not in REF_KEYS}, strict=True)
    return v4, v46


def _inputs(text_lengths, height=32, width=48, llm_dim=12, in_channels=8, seed=1):
    g = torch.Generator().manual_seed(seed)
    feats = [torch.randn(n, llm_dim, generator=g) for n in text_lengths]
    inputs = ideogram4_utils.build_sequence_inputs_from_features(feats, height, width, device=torch.device("cpu"))
    n_img = int(inputs["num_image_tokens"])
    z = torch.randn(len(text_lengths), n_img, in_channels, generator=g)
    x = torch.cat([z, torch.zeros(len(text_lengths), int(inputs["max_text_tokens"]), in_channels)], dim=1)
    t = torch.full((len(text_lengths),), 0.37)
    return feats, inputs, x, t


def _forward(model, inputs, x, t):
    with torch.no_grad():
        return model(
            llm_features=inputs["llm_features"],
            x=x,
            t=t,
            position_ids=inputs["position_ids"],
            attention_mask=inputs["attention_mask"],
            indicator=inputs["indicator"],
        )


# ---------------------------------------------------------------- key manifest / variant detection


def test_v46_model_keys_and_shapes_match_released_checkpoint():
    with init_empty_weights():
        model = Ideogram4Transformer(Ideogram4Config(ref_in_channels=IDEOGRAM46_REF_IN_CHANNELS))
    shapes = {k: list(v.shape) for k, v in model.state_dict().items()}
    assert len(MANIFEST_SHAPES) == 461
    assert shapes == MANIFEST_SHAPES


def test_v4_model_keys_are_the_manifest_minus_the_reference_path():
    with init_empty_weights():
        model = Ideogram4Transformer(Ideogram4Config())
    shapes = {k: list(v.shape) for k, v in model.state_dict().items()}
    assert shapes == {k: v for k, v in MANIFEST_SHAPES.items() if k not in REF_KEYS}


def test_variant_detection_from_keys():
    assert detect_variant_from_shapes(MANIFEST_SHAPES) is Ideogram4Variant.V4_6
    v4_shapes = {k: v for k, v in MANIFEST_SHAPES.items() if k not in REF_KEYS}
    assert detect_variant_from_shapes(v4_shapes) is Ideogram4Variant.V4
    with pytest.raises(ValueError, match="unrecognized"):
        detect_variant_from_shapes({**v4_shapes, "ref_latent_proj.weight": [4608, 256]})


def _write_tiny_checkpoint(path, model, metadata):
    save_file({k: v.contiguous() for k, v in model.state_dict().items()}, str(path), metadata=metadata)


def test_loader_detects_v46_without_model_type_metadata(tmp_path):
    _, v46 = _tiny_pair()
    path = tmp_path / "i46.safetensors"
    _write_tiny_checkpoint(path, v46, {"format": "pt"})
    loaded = ideogram4_utils.load_ideogram4_transformer(
        str(path),
        device="cpu",
        dtype=torch.float32,
        expected_model_type=ideogram4_utils.IDEOGRAM4_COND_MODEL_TYPE,
        config=_tiny_config(ref_in_channels=IDEOGRAM46_REF_IN_CHANNELS),
    )
    assert loaded.variant is Ideogram4Variant.V4_6
    assert ideogram4_utils.detect_ideogram4_variant(str(path)) is Ideogram4Variant.V4_6
    assert torch.equal(loaded.reference_latent_indicator.weight, v46.reference_latent_indicator.weight)


def test_loader_still_checks_model_type_for_v4(tmp_path):
    v4, _ = _tiny_pair()
    bad = tmp_path / "bad.safetensors"
    _write_tiny_checkpoint(bad, v4, {"format": "pt"})
    with pytest.raises(ValueError, match="model_type"):
        ideogram4_utils.load_ideogram4_transformer(
            str(bad), device="cpu", dtype=torch.float32, expected_model_type="ideogram4_cond", config=_tiny_config()
        )
    good = tmp_path / "good.safetensors"
    _write_tiny_checkpoint(good, v4, {"model_type": "ideogram4_cond"})
    loaded = ideogram4_utils.load_ideogram4_transformer(
        str(good), device="cpu", dtype=torch.float32, expected_model_type="ideogram4_cond", config=_tiny_config()
    )
    assert loaded.variant is Ideogram4Variant.V4
    assert loaded.ref_latent_proj is None and loaded.reference_latent_indicator is None


def test_loader_refuses_config_that_disagrees_with_the_checkpoint(tmp_path):
    _, v46 = _tiny_pair()
    path = tmp_path / "i46.safetensors"
    _write_tiny_checkpoint(path, v46, {})
    with pytest.raises(ValueError, match="ref_in_channels"):
        ideogram4_utils.load_ideogram4_transformer(
            str(path), device="cpu", dtype=torch.float32, expected_model_type=None, config=_tiny_config()
        )


# ---------------------------------------------------------------- reference indicator


def test_v46_forward_is_v4_forward_plus_indicator_row0():
    v4, v46 = _tiny_pair()
    _, inputs, x, t = _inputs([5, 3])
    row0 = v46.reference_latent_indicator.weight[0].detach()
    # adding row 0 at every position == shifting both image-indicator rows by it in the V4 model
    with torch.no_grad():
        v4.embed_image_indicator.weight += row0
    assert torch.allclose(_forward(v46, inputs, x, t), _forward(v4, inputs, x, t), atol=1e-5)


def test_v46_output_depends_on_indicator_row0_only():
    _, v46 = _tiny_pair()
    _, inputs, x, t = _inputs([4])
    base = _forward(v46, inputs, x, t)
    with torch.no_grad():
        v46.reference_latent_indicator.weight[1] += 1.0
        v46.ref_latent_proj.weight += 1.0
    assert torch.equal(_forward(v46, inputs, x, t), base)
    with torch.no_grad():
        v46.reference_latent_indicator.weight[0] += 0.5
    assert not torch.allclose(_forward(v46, inputs, x, t), base, atol=1e-4)


# ---------------------------------------------------------------- sequence order


def _text_first(inputs, x, n_img):
    """Reorder one unpadded sample from the fork's [image][text] to ai-toolkit's [text][image]."""
    perm = lambda a: torch.cat([a[:, n_img:], a[:, :n_img]], dim=1)  # noqa: E731
    text = inputs["llm_features"]  # text-only; the text-first run passes features for every position
    full = torch.cat([text.new_zeros(text.shape[0], n_img, text.shape[2]), text], dim=1)
    return {
        "llm_features": perm(full),
        "position_ids": perm(inputs["position_ids"]),
        "attention_mask": torch.ones(1, x.shape[1], dtype=torch.long),  # every token valid, no padding
        "indicator": perm(inputs["indicator"]),
    }, perm(x)


def test_image_velocity_does_not_depend_on_sequence_order():
    _, v46 = _tiny_pair()
    feats, inputs, x, t = _inputs([5])
    n_img = int(inputs["num_image_tokens"])
    ours = _forward(v46, inputs, x, t)[:, :n_img]
    tf_inputs, tf_x = _text_first(inputs, x, n_img)
    assert torch.equal(tf_inputs["indicator"][0, :5], torch.full((5,), LLM_TOKEN_INDICATOR))
    assert torch.equal(tf_inputs["indicator"][0, 5:], torch.full((n_img,), OUTPUT_IMAGE_INDICATOR))
    assert int(tf_inputs["position_ids"][0, 5, 1]) == IMAGE_POSITION_OFFSET
    theirs = _forward(v46, tf_inputs, tf_x, t)[:, 5:]
    assert torch.allclose(ours, theirs, atol=1e-5)


def test_padded_sample_matches_its_unpadded_text_first_run():
    _, v46 = _tiny_pair()
    feats, inputs, x, t = _inputs([6, 3])  # sample 1 carries 3 padding tokens
    n_img = int(inputs["num_image_tokens"])
    padded = _forward(v46, inputs, x, t)[1:, :n_img]

    single = ideogram4_utils.build_sequence_inputs_from_features([feats[1]], 32, 48, device=torch.device("cpu"))
    x1 = torch.cat([x[1:, :n_img], torch.zeros(1, 3, 8)], dim=1)
    tf_inputs, tf_x = _text_first(single, x1, n_img)
    theirs = _forward(v46, tf_inputs, tf_x, t[1:])[:, 3:]
    assert torch.allclose(padded, theirs, atol=1e-5)


# ---------------------------------------------------------------- schedules


def _ai_toolkit_sigmas(num_steps, width, height, mu, std, alpha):
    """ai-toolkit get_ideogram4_sigmas / ComfyUI ideogram4_sigmas (descending, last forced to 0)."""
    mean = mu + alpha * math.log((width * height) / (512 * 512))
    u = torch.linspace(0.0, 1.0, num_steps + 1, dtype=torch.float64)
    t = 1.0 - torch.special.expit(mean + std * torch.special.ndtri(u))
    t = t.clamp(1.0 / (1.0 + math.exp(0.5 * 18.0)), 1.0 / (1.0 + math.exp(0.5 * -15.0)))
    sigmas = (1.0 - t).flip(0)
    sigmas[-1] = 0.0
    return sigmas


def _fork_sigmas(preset, height, width):
    params = PRESETS[preset]
    schedule = ideogram4_utils.get_sampler_schedule(params, height, width)
    steps = list(ideogram4_utils._iter_denoising_steps(params, schedule, ideogram4_utils.make_step_intervals(params.num_steps)))
    for (_, s_prev, _), (t_next, _, _) in zip(steps, steps[1:]):
        assert s_prev == t_next  # consecutive steps chain
    return torch.tensor([1.0 - steps[0][0]] + [1.0 - s for _, s, _ in steps], dtype=torch.float64), [g for *_, g in steps]


@pytest.mark.parametrize("height,width", [(1024, 1024), (1344, 768)])
def test_v46_preset_matches_reference_schedule(height, width):
    sigmas, guidance = _fork_sigmas("V4_6_TURBO_12", height, width)
    expected = _ai_toolkit_sigmas(12, width, height, mu=1.25, std=2.25, alpha=0.25)
    assert len(sigmas) == 13
    assert torch.allclose(sigmas, expected, atol=1e-6)
    assert sigmas[-1] == 0.0
    assert guidance == [1.0] * 12


def test_v4_presets_unchanged():
    expected = {
        "V4_QUALITY_48": (48, (3.0,) * 3 + (7.0,) * 45, 0.0, 1.5),
        "V4_DEFAULT_20": (20, (3.0,) * 2 + (7.0,) * 18, 0.0, 1.75),
        "V4_TURBO_12": (12, (3.0,) * 1 + (7.0,) * 11, 0.5, 1.75),
    }
    for name, (steps, guidance, mu, std) in expected.items():
        p = PRESETS[name]
        assert (p.num_steps, p.guidance_schedule, p.mu, p.std, p.resolution_alpha, p.end_at_clean) == (
            steps,
            guidance,
            mu,
            std,
            0.5,
            False,
        )
        sigmas, _ = _fork_sigmas(name, 1024, 1024)
        # V4 keeps the schedule's clamped end (not forced to 0) and its 0.5 resolution shift
        reference = _ai_toolkit_sigmas(steps, 1024, 1024, mu=mu, std=std, alpha=0.5)
        assert torch.allclose(sigmas[:-1], reference[:-1], atol=1e-6)
        assert 0.0 < sigmas[-1] < 1e-3


def test_ideogram4_shift_alpha():
    u = torch.tensor([0.1, 0.5, 0.9], dtype=torch.float64)
    default = timestep_utils.compute_ideogram4_shift_timestep(u, 64, 64)
    assert torch.equal(default, timestep_utils.compute_ideogram4_shift_timestep(u, 64, 64, alpha=0.5))
    shifted = timestep_utils.compute_ideogram4_shift_timestep(u, 64, 64, alpha=0.25)
    mean = 0.25 * math.log(1024 * 1024 / (512 * 512))
    expected = torch.special.expit(mean + 1.5 * torch.special.ndtri(u))
    assert torch.allclose(shifted, expected)


def test_trainer_threads_ideogram4_shift_alpha():
    from musubi_tuner.training.trainer_base import NetworkTrainer

    def draw(alpha):
        args = SimpleNamespace(
            timestep_sampling="ideogram4_shift",
            min_timestep=None,
            max_timestep=None,
            preserve_distribution_shape=False,
            ideogram4_shift_alpha=alpha,
        )
        return NetworkTrainer().sample_timesteps(args, 1, [0.5], torch.zeros(1, 128, 64, 64), torch.device("cpu"))

    # u = 0.5 -> t = expit(alpha * log(4))
    assert torch.allclose(draw(0.25), torch.tensor([math.sqrt(2) / (1 + math.sqrt(2))]), atol=1e-6)  # expit(log sqrt2)
    assert torch.allclose(draw(0.5), torch.tensor([2.0 / 3.0]), atol=1e-6)  # expit(log 2)


# ---------------------------------------------------------------- guidance loss


def _guidance(scale=3.0, sigma_min=0.15, tokens=2, dim=12):
    return GuidanceLoss(scale=scale, sigma_min=sigma_min, uncond_features=torch.zeros(tokens, dim))


def test_guidance_target_algebra_and_gate():
    g = _guidance()
    v_true = torch.randn(3, 4, 2, 2)
    gate = g.gate(torch.tensor([0.1, 0.15, 0.9]))
    assert gate.tolist() == [False, True, True]
    u = torch.randn(2, 4, 2, 2)
    target, log = g.apply(v_true, u, gate)
    assert torch.equal(target[0], v_true[0])
    assert torch.allclose(target[1:], u + 3.0 * (v_true[1:] - u))
    assert log["guidance/gap_rms"] == pytest.approx((v_true[1:] - u).pow(2).mean().sqrt().item())


def test_guidance_scale_one_is_the_plain_target():
    v_true = torch.randn(2, 4, 2, 2)
    target, _ = _guidance(scale=1.0, sigma_min=0.0).apply(v_true, torch.randn(2, 4, 2, 2), torch.tensor([True, True]))
    assert torch.allclose(target, v_true, atol=1e-6)


def _guidance_args(**kw):
    values = dict(
        ideogram4_guidance_loss_scale=0.0, ideogram4_guidance_loss_sigma_min=0.0, ideogram4_guidance_loss_uncond_cache=None
    )
    values.update(kw)
    return SimpleNamespace(**values)


def test_guidance_args_validation_and_cache_roundtrip(tmp_path):
    assert GuidanceLoss.from_args(_guidance_args()) is None
    with pytest.raises(ValueError, match="uncond_cache"):
        validate_guidance_loss_args(_guidance_args(ideogram4_guidance_loss_scale=3.0))
    with pytest.raises(ValueError, match="sigma_min"):
        validate_guidance_loss_args(_guidance_args(ideogram4_guidance_loss_sigma_min=1.5))
    with pytest.raises(ValueError, match="nonnegative"):
        validate_guidance_loss_args(_guidance_args(ideogram4_guidance_loss_scale=-1.0))
    path = str(tmp_path / "uncond.safetensors")
    features = torch.randn(3, 12)
    save_guidance_uncond_cache(path, features, "")
    assert torch.equal(load_guidance_uncond_cache(path), features)
    g = GuidanceLoss.from_args(
        _guidance_args(
            ideogram4_guidance_loss_scale=3.0, ideogram4_guidance_loss_sigma_min=0.15, ideogram4_guidance_loss_uncond_cache=path
        )
    )
    assert (g.scale, g.sigma_min) == (3.0, 0.15) and torch.equal(g.uncond_features, features)
    bad = str(tmp_path / "bad.safetensors")
    save_file({"llm_features": features}, bad)
    with pytest.raises(ValueError, match="cache_format"):
        load_guidance_uncond_cache(bad)


class _StubDiT(torch.nn.Module):
    """Velocity = x * w + mean(llm_features); records each call's batch size and grad mode."""

    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(in_channels=4)
        self.w = torch.nn.Parameter(torch.tensor(2.0))
        self.calls = []

    def forward(self, *, llm_features, x, t, position_ids, attention_mask, indicator, text_lengths=None):
        self.calls.append({"batch": x.shape[0], "grad": torch.is_grad_enabled(), "llm_mean": float(llm_features.mean())})
        return x * self.w + llm_features.mean(dim=(1, 2), keepdim=True)


def test_call_dit_guidance_uncond_pass_is_no_grad_and_gated():
    from musubi_tuner.ideogram4_train_network import Ideogram4NetworkTrainer

    trainer = Ideogram4NetworkTrainer()
    trainer._guidance_loss = GuidanceLoss(scale=3.0, sigma_min=0.5, uncond_features=torch.full((2, 12), -1.0))
    model = _StubDiT()
    latents = torch.randn(3, 4, 2, 2)
    noise = torch.randn(3, 4, 2, 2)
    sigma = torch.tensor([0.2, 0.6, 0.9])  # sample 0 below sigma_min
    noisy = (1 - sigma.view(-1, 1, 1, 1)) * latents + sigma.view(-1, 1, 1, 1) * noise
    accelerator = SimpleNamespace(device=torch.device("cpu"), autocast=lambda: nullcontext())
    args = SimpleNamespace(gradient_checkpointing=False, timestep_sampling="ideogram4_shift")
    batch = {"i4_llm_features": [torch.full((3, 12), 0.5)] * 3}

    out = trainer.call_dit(args, accelerator, model, latents, batch, noise, noisy, sigma * 1000.0 + 1.0, torch.float32)

    # one no-grad blank-prompt pass over the 2 gated samples, then the grad pass over all 3
    assert [(c["batch"], c["grad"]) for c in model.calls] == [(2, False), (3, True)]
    # the blank-prompt features (2 text tokens of -1) reach the DiT text-only -> feature mean -1
    assert model.calls[0]["llm_mean"] == pytest.approx(-1.0)
    v_true = latents - noise
    u_grid = noisy[1:] * 2.0 - 1.0
    assert torch.allclose(out.target[0], v_true[0])
    assert torch.allclose(out.target[1:], u_grid + 3.0 * (v_true[1:] - u_grid), atol=1e-5)
    assert out.pred.requires_grad
    log = out.extra["guidance_log"]
    assert log["guidance/applied_fraction"] == pytest.approx(2 / 3)
    assert "guidance/gap_rms" in log


def test_call_dit_without_guidance_has_single_forward():
    from musubi_tuner.ideogram4_train_network import Ideogram4NetworkTrainer

    trainer = Ideogram4NetworkTrainer()
    model = _StubDiT()
    latents, noise = torch.randn(2, 4, 2, 2), torch.randn(2, 4, 2, 2)
    accelerator = SimpleNamespace(device=torch.device("cpu"), autocast=lambda: nullcontext())
    args = SimpleNamespace(gradient_checkpointing=False, timestep_sampling="ideogram4_shift")
    out = trainer.call_dit(
        args,
        accelerator,
        model,
        latents,
        {"i4_llm_features": [torch.zeros(1, 12)] * 2},
        noise,
        latents,
        torch.tensor([500.0, 900.0]),
        torch.float32,
    )
    assert len(model.calls) == 1
    assert torch.equal(out.target, latents - noise)
    assert out.extra["guidance_log"] == {}
