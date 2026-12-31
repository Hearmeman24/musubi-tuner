"""Ideogram 4.6 training fixes: no autocast, fp32 LoRA, training adapter, caption dropout, LoRA EMA.

CPU only, tiny configs, synthetic adapters; no real weights.
"""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from musubi_tuner.ideogram4 import ideogram4_utils
from musubi_tuner.ideogram4.guidance_loss import save_guidance_uncond_cache
from musubi_tuner.ideogram4.ideogram4_model import Ideogram4Config, Ideogram4Transformer
from musubi_tuner.ideogram4.lora_ema import LoraEma
from musubi_tuner.ideogram4.training_adapter import (
    ADAPTER_ATTR,
    get_training_adapter,
    install_training_adapter,
)
from musubi_tuner.ideogram4.variants import IDEOGRAM46_REF_IN_CHANNELS, Ideogram4Variant
from musubi_tuner.ideogram4_train_network import (
    Ideogram4NetworkTrainer,
    ideogram4_setup_parser,
    resolve_dit_autocast,
    validate_fix_args,
)
from musubi_tuner.networks import lora_ideogram4


def _tiny_model(dtype=torch.float32, seed=0):
    torch.manual_seed(seed)
    config = Ideogram4Config(
        emb_dim=32,
        num_layers=2,
        num_heads=2,
        intermediate_size=64,
        adanln_dim=16,
        in_channels=8,
        llm_features_dim=12,
        mrope_section=(4, 2, 2),
        ref_in_channels=IDEOGRAM46_REF_IN_CHANNELS,
    )
    model = Ideogram4Transformer(config).eval()
    with torch.no_grad():
        for p in model.parameters():
            p.normal_(0.0, 0.2)
    return model.to(dtype)


def _batch(n=2, height=32, width=48, seed=1):
    g = torch.Generator().manual_seed(seed)
    feats = [torch.randn(3 + i, 12, generator=g) for i in range(n)]
    inputs = ideogram4_utils.build_sequence_inputs_from_features(feats, height, width, device=torch.device("cpu"))
    n_img = int(inputs["num_image_tokens"])
    x = torch.cat([torch.randn(n, n_img, 8, generator=g), torch.zeros(n, int(inputs["max_text_tokens"]), 8)], dim=1)
    return dict(
        llm_features=inputs["llm_features"],
        x=x,
        t=torch.full((n,), 0.37),
        position_ids=inputs["position_ids"],
        attention_mask=inputs["attention_mask"],
        indicator=inputs["indicator"],
    )


def _record_autocast(model):
    seen = []

    def hook(module, inputs, output):
        seen.append(torch.is_autocast_enabled("cpu"))

    model.layers[0].attention.qkv.register_forward_hook(hook)
    return seen


# ---------------------------------------------------------------- 1. no autocast


def test_autocast_default_is_off_for_46_only():
    assert resolve_dit_autocast(Ideogram4Variant.V4_6, "auto") is False
    assert resolve_dit_autocast(Ideogram4Variant.V4, "auto") is True
    assert resolve_dit_autocast(Ideogram4Variant.V4_6, "on") is True
    assert resolve_dit_autocast(Ideogram4Variant.V4, "off") is False
    parser = ideogram4_setup_parser(__import__("argparse").ArgumentParser())
    assert parser.parse_args([]).ideogram4_dit_autocast == "auto"


def test_dit_guard_beats_an_outer_autocast():
    """accelerate.prepare() wraps forward in autocast under bf16; the DiT's guard must still turn it off."""
    model = _tiny_model(torch.bfloat16)
    seen = _record_autocast(model)
    batch = _batch()
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        model(**batch)
        model.autocast_enabled = False
        out = model(**batch)
    assert seen == [True, False]
    assert out.dtype == torch.float32 and torch.isfinite(out).all()


def test_dit_guard_beats_accelerate_prepare_wrapper():
    from accelerate import Accelerator
    from accelerate.state import AcceleratorState

    AcceleratorState._reset_state(True)
    try:
        accelerator = Accelerator(cpu=True, mixed_precision="bf16")
        model = _tiny_model(torch.bfloat16)
        model.autocast_enabled = False
        seen = _record_autocast(model)
        prepared = accelerator.prepare(model)
        with torch.no_grad():
            prepared(**_batch())
        assert seen == [False]
    finally:
        AcceleratorState._reset_state(True)


def test_trainer_dit_forward_skips_accelerator_autocast_when_off():
    trainer = Ideogram4NetworkTrainer()
    model = _tiny_model(torch.bfloat16)
    seen = _record_autocast(model)
    entered = []

    def autocast():
        entered.append(True)
        return torch.autocast("cpu", dtype=torch.bfloat16)

    accelerator = SimpleNamespace(device=torch.device("cpu"), autocast=autocast)
    args = SimpleNamespace()
    latents = torch.randn(1, 8, 2, 3)
    feats = [torch.randn(4, 12)]
    t = torch.tensor([0.5])
    with torch.no_grad():
        trainer._dit_autocast = True
        trainer._dit_forward(args, accelerator, model, feats, latents, t, torch.float32)
        trainer._dit_autocast = False
        trainer._dit_forward(args, accelerator, model, feats, latents, t, torch.float32)
    assert entered == [True] and seen == [True, False]


def test_load_transformer_sets_the_guard(tmp_path, monkeypatch):
    trainer = Ideogram4NetworkTrainer()
    trainer._dit_autocast = False
    model = _tiny_model(torch.bfloat16)
    model.variant = Ideogram4Variant.V4_6
    monkeypatch.setattr(ideogram4_utils, "load_ideogram4_transformer", lambda *a, **k: model)
    args = SimpleNamespace(dit_dtype="bfloat16", disable_numpy_memmap=False, ideogram4_training_adapter=None)
    loaded = trainer.load_transformer(None, args, "x", "torch", False, "cpu", None)
    assert loaded.autocast_enabled is False


def test_lora_master_weights_and_compute_are_fp32_over_bf16_base():
    model = _tiny_model(torch.bfloat16)
    model.autocast_enabled = False
    network = lora_ideogram4.create_arch_network(1.0, 4, 4.0, None, [], model)
    network.apply_to(None, model, apply_text_encoder=False, apply_unet=True)
    params, _ = network.prepare_optimizer_params(unet_lr=1e-4)
    trainable = [p for group in params for p in group["params"]]
    assert trainable and all(p.dtype == torch.float32 for p in trainable)

    lora = network.unet_loras[0]
    torch.nn.init.normal_(lora.lora_up.weight, std=0.1)
    seen = []
    lora.lora_down.register_forward_hook(lambda m, i, o: seen.append((i[0].dtype, o.dtype)))
    # the base Linear stays bf16
    assert model.layers[0].attention.qkv.weight.dtype == torch.bfloat16
    with torch.autocast("cpu", dtype=torch.bfloat16):  # what accelerate wraps forward in; the guard overrides it
        out = model(**_batch())
    out.square().mean().backward()
    assert seen and all(s == (torch.float32, torch.float32) for s in seen)
    assert lora.lora_up.weight.grad is not None and lora.lora_up.weight.grad.dtype == torch.float32
    # a 1e-4-relative update survives in the fp32 master weight (it would round away in bf16)
    w = lora.lora_up.weight.detach().clone()
    step = w * 1e-4
    assert not torch.equal(w + step, w)


# ---------------------------------------------------------------- 2. training adapter


def _adapter_sd(model, fmt, rank=2, seed=3, include_adaln=True):
    g = torch.Generator().manual_seed(seed)
    names = []
    for i in range(len(model.layers)):
        names += [f"layers.{i}.attention.qkv", f"layers.{i}.attention.o"]
        names += [f"layers.{i}.feed_forward.w{j}" for j in (1, 2, 3)]
        if include_adaln:
            names.append(f"layers.{i}.adaln_modulation")
    modules = dict(model.named_modules())
    sd, deltas = {}, {}
    for name in names:
        lin = modules[name]
        down = torch.randn(rank, lin.in_features, generator=g) * 0.3
        up = torch.randn(lin.out_features, rank, generator=g) * 0.3
        if fmt == "peft":
            sd[f"diffusion_model.{name}.lora_A.weight"] = down
            sd[f"diffusion_model.{name}.lora_B.weight"] = up
            scale = 1.0
        else:
            kname = "lora_unet_" + name.replace(".", "_")
            sd[f"{kname}.lora_down.weight"] = down
            sd[f"{kname}.lora_up.weight"] = up
            sd[f"{kname}.alpha"] = torch.tensor(1.0)
            scale = 1.0 / rank
        deltas[name] = (up @ down) * scale
    return sd, deltas


def _merged(model, deltas, multiplier=1.0):
    import copy

    merged = copy.deepcopy(model)
    modules = dict(merged.named_modules())
    with torch.no_grad():
        for name, d in deltas.items():
            modules[name].weight += multiplier * d
    return merged


@pytest.mark.parametrize("fmt", ["peft", "kohya"])
def test_adapter_equals_merged_weights_and_turns_off(tmp_path, fmt):
    model = _tiny_model()
    sd, deltas = _adapter_sd(model, fmt)
    path = str(tmp_path / "adapter.safetensors")
    save_file(sd, path)
    expected_on = _merged(model, deltas, 0.7)(**_batch())
    plain = model(**_batch())

    adapter = install_training_adapter(model, path, multiplier=0.7)
    assert adapter.num_modules == len(deltas) and adapter.rank == 2
    assert get_training_adapter(model) is adapter
    assert torch.allclose(model(**_batch()), expected_on, atol=1e-5)
    adapter.set_enabled(False)
    assert torch.allclose(model(**_batch()), plain, atol=1e-6)


def test_adapter_rejects_keys_that_do_not_match(tmp_path):
    model = _tiny_model()
    sd, _ = _adapter_sd(model, "peft")
    bad = dict(sd)
    bad["diffusion_model.layers.9.attention.qkv.lora_A.weight"] = torch.zeros(2, 32)
    bad["diffusion_model.layers.9.attention.qkv.lora_B.weight"] = torch.zeros(96, 2)
    with pytest.raises(ValueError, match="layers.9.attention.qkv: no Linear"):
        install_training_adapter(model, "bad", state_dict=bad)

    wrong_shape = dict(sd)
    wrong_shape["diffusion_model.layers.0.attention.o.lora_A.weight"] = torch.zeros(2, 31)
    with pytest.raises(ValueError, match="layers.0.attention.o"):
        install_training_adapter(_tiny_model(), "bad", state_dict=wrong_shape)

    half = {k: v for k, v in sd.items() if "layers.1.attention.o.lora_B" not in k}
    with pytest.raises(ValueError, match="both the down"):
        install_training_adapter(_tiny_model(), "bad", state_dict=half)

    junk = dict(sd, **{"some.other.tensor": torch.zeros(1)})
    with pytest.raises(ValueError, match="not LoRA weights"):
        install_training_adapter(_tiny_model(), "bad", state_dict=junk)
    # nothing was installed by the failed calls
    assert getattr(model, ADAPTER_ATTR, None) is None


def test_adapter_sits_under_the_lora_is_frozen_and_never_saved(tmp_path):
    model = _tiny_model()
    sd, deltas = _adapter_sd(model, "peft")
    path = str(tmp_path / "adapter.safetensors")
    save_file(sd, path)
    adapter = install_training_adapter(model, path)

    network = lora_ideogram4.create_arch_network(1.0, 4, 4.0, None, [], model)
    network.apply_to(None, model, apply_text_encoder=False, apply_unet=True)
    # the LoRA targets only the DiT's own Linears, never the adapter
    assert not any(ADAPTER_ATTR in lora.lora_name for lora in network.unet_loras)
    params, _ = network.prepare_optimizer_params(unet_lr=1e-4)
    trainable = {id(p) for group in params for p in group["params"]}
    adapter_tensors = [b for n, b in model.named_buffers() if ADAPTER_ATTR in n]
    assert adapter_tensors and all(not b.requires_grad and id(b) not in trainable for b in adapter_tensors)
    assert not any(ADAPTER_ATTR in n for n, _ in model.named_parameters())

    # LoRA + adapter == LoRA over the merged-adapter DiT
    for lora in network.unet_loras:
        torch.nn.init.normal_(lora.lora_up.weight, std=0.05)
    out = model(**_batch())
    merged = _merged(model, deltas)  # deepcopy carries the patched forwards; turn the copy's adapter off
    get_training_adapter(merged).set_enabled(False)
    assert torch.allclose(out, merged(**_batch()), atol=1e-5)

    # the saved LoRA holds only LoRA keys, the same count as without an adapter
    out_file = str(tmp_path / "lora.safetensors")
    network.save_weights(out_file, torch.float32, {})
    with safe_open(out_file, "pt") as f:
        keys = list(f.keys())
    assert keys and all(k.startswith("lora_unet_") for k in keys)
    assert not any(ADAPTER_ATTR in k or "lora_A" in k for k in keys)
    # 2 layers x (qkv, o, w1, w2, w3) x (down, up, alpha); adaln_modulation is excluded from the LoRA
    assert len(keys) == 2 * 5 * 3
    assert adapter.enabled


def test_trainer_turns_the_adapter_off_for_samples_only(tmp_path, monkeypatch):
    model = _tiny_model()
    model.variant = Ideogram4Variant.V4_6
    sd, _ = _adapter_sd(model, "kohya")
    path = str(tmp_path / "adapter.safetensors")
    save_file(sd, path)
    monkeypatch.setattr(ideogram4_utils, "load_ideogram4_transformer", lambda *a, **k: model)
    trainer = Ideogram4NetworkTrainer()
    trainer._sampling = SimpleNamespace(cfg_mode=None)
    args = SimpleNamespace(
        dit_dtype="bfloat16", disable_numpy_memmap=False, ideogram4_training_adapter=path, ideogram4_training_adapter_multiplier=1.0
    )
    trainer.load_transformer(None, args, "x", "torch", False, "cpu", None)
    adapter = trainer._training_adapter
    assert adapter is not None and adapter.active
    accelerator = SimpleNamespace(device=torch.device("cpu"))
    trainer.on_before_sample_images(accelerator, args, 0, 0, None, model, None, [], torch.bfloat16)
    assert not adapter.active
    trainer.on_after_sample_images(accelerator, args, 0, 0, None, model, None, [], torch.bfloat16)
    assert adapter.active


def test_real_adapter_key_layout_maps_onto_46_names():
    """The released files' key patterns (ostris PEFT, Fizgig kohya) map onto the fork's module names."""
    model = _tiny_model()
    linears = {n for n, m in model.named_modules() if isinstance(m, torch.nn.Linear)}
    for suffix in ("attention.qkv", "attention.o", "feed_forward.w1", "feed_forward.w2", "feed_forward.w3", "adaln_modulation"):
        assert f"layers.0.{suffix}" in linears


# ---------------------------------------------------------------- 3. caption dropout


def test_caption_dropout_args_validation(tmp_path):
    with pytest.raises(ValueError, match="requires --ideogram4_uncond_cache"):
        validate_fix_args(SimpleNamespace(ideogram4_caption_dropout_rate=0.1, ideogram4_uncond_cache=None))
    with pytest.raises(ValueError, match=r"\[0, 1\)"):
        validate_fix_args(SimpleNamespace(ideogram4_caption_dropout_rate=1.0, ideogram4_uncond_cache="x"))
    with pytest.raises(ValueError, match="no file"):
        validate_fix_args(SimpleNamespace(ideogram4_training_adapter=str(tmp_path / "missing.safetensors")))
    validate_fix_args(SimpleNamespace(ideogram4_caption_dropout_rate=0.0))


def test_caption_dropout_swaps_in_the_blank_prompt(tmp_path):
    blank = torch.full((2, 12), -1.0)
    cache = str(tmp_path / "uncond.safetensors")
    save_guidance_uncond_cache(cache, blank, "")
    trainer = Ideogram4NetworkTrainer()
    trainer._caption_dropout_rate = 0.25
    args = _train_args(cache)
    trainer.on_train_start(args, SimpleNamespace(process_index=0), None, None, None)

    captions = [torch.full((5, 12), float(i)) for i in range(4000)]
    out = trainer._apply_caption_dropout(args, captions)
    dropped = [o for o in out if o.shape[0] == 2]
    assert all(torch.equal(o, blank) for o in dropped)
    assert 0.22 < len(dropped) / len(captions) < 0.28
    kept = [(o, c) for o, c in zip(out, captions) if o.shape[0] == 5]
    assert all(o is c for o, c in kept)


def _train_args(cache, **kw):
    return SimpleNamespace(
        seed=42,
        ideogram4_uncond_cache=cache,
        ideogram4_lora_ema_decay=None,
        ideogram4_guidance_loss_scale=0.0,
        ideogram4_guidance_loss_sigma_min=0.0,
        ideogram4_guidance_loss_uncond_cache=None,
        **kw,
    )


class _StubDiT(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.tensor(2.0))
        self.llm_means = []

    def forward(self, *, llm_features, x, t, position_ids, attention_mask, indicator, text_lengths=None):
        self.llm_means.append([float(llm_features[i, :2].mean()) for i in range(llm_features.shape[0])])
        return x * self.w


def test_call_dit_feeds_dropped_samples_the_blank_prompt(tmp_path):
    cache = str(tmp_path / "uncond.safetensors")
    save_guidance_uncond_cache(cache, torch.full((2, 12), -1.0), "")
    trainer = Ideogram4NetworkTrainer()
    trainer._caption_dropout_rate = 0.5
    trainer.on_train_start(_train_args(cache), SimpleNamespace(process_index=0), None, None, None)
    trainer._caption_dropout_generator = torch.Generator().manual_seed(0)
    expected = (torch.rand(8, generator=torch.Generator().manual_seed(0)) < 0.5).tolist()
    model = _StubDiT()
    latents = torch.randn(8, 4, 2, 2)
    accelerator = SimpleNamespace(device=torch.device("cpu"), autocast=lambda: nullcontext())
    args = SimpleNamespace(timestep_sampling="ideogram4_shift")
    batch = {"i4_llm_features": [torch.full((3, 12), 0.5)] * 8}
    trainer.call_dit(args, accelerator, model, latents, batch, latents, latents, torch.full((8,), 500.0), torch.float32)
    assert model.llm_means == [[-1.0 if d else 0.5 for d in expected]]
    assert any(expected) and not all(expected)


# ---------------------------------------------------------------- 4. LoRA EMA


def test_ema_math_and_checkpoint_holds_ema_weights(tmp_path):
    model = _tiny_model()
    network = lora_ideogram4.create_arch_network(1.0, 2, 2.0, None, [], model)
    network.apply_to(None, model, apply_text_encoder=False, apply_unet=True)
    network.prepare_optimizer_params(unet_lr=1e-4)
    ema = LoraEma.attach(network, 0.999)
    name, p = next((n, p) for n, p in ema.params.items() if "lora_up" in n)
    start = p.detach().clone()
    expected = start.clone()
    for step in range(3):
        with torch.no_grad():
            p.add_(1.0)
        ema.update()
        d = min(0.999, (1 + step) / (10 + step))
        expected = d * expected + (1 - d) * p.detach()
    assert torch.allclose(ema.shadow[name], expected)
    assert ema.current_decay() == pytest.approx(4 / 13)

    live = p.detach().clone()
    out_file = str(tmp_path / "ema.safetensors")
    network.save_weights(out_file, torch.float32, {"ss_ideogram4_lora_ema": "true"})
    with safe_open(out_file, "pt") as f:
        assert name in f.keys()
        saved = f.get_tensor(name)
        assert f.metadata()["ss_ideogram4_lora_ema"] == "true"
    assert torch.allclose(saved, expected)
    assert torch.equal(p.detach(), live)  # live weights back after the save


def test_ema_off_by_default_and_metadata():
    parser = ideogram4_setup_parser(__import__("argparse").ArgumentParser())
    defaults = parser.parse_args([])
    assert defaults.ideogram4_lora_ema_decay is None
    assert defaults.ideogram4_caption_dropout_rate == 0.0
    assert defaults.ideogram4_training_adapter is None
    with pytest.raises(ValueError, match=r"\(0, 1\)"):
        validate_fix_args(SimpleNamespace(ideogram4_lora_ema_decay=1.0))

    trainer = Ideogram4NetworkTrainer()
    trainer._variant = Ideogram4Variant.V4_6
    trainer._dit_autocast = False
    args = SimpleNamespace(
        ideogram4_shift_alpha=0.25,
        ideogram4_guidance_loss_scale=0.0,
        ideogram4_training_adapter="/x/ideogram46_training_adapter_v1.safetensors",
        ideogram4_training_adapter_multiplier=1.0,
        ideogram4_caption_dropout_rate=0.1,
        ideogram4_lora_ema_decay=0.999,
    )
    md = trainer.extra_metadata(args)
    assert md["ss_ideogram4_lora_ema"] == "true" and md["ss_ideogram4_lora_ema_decay"] == "0.999"
    assert md["ss_ideogram4_dit_autocast"] == "off"
    assert md["ss_ideogram4_training_adapter"] == "ideogram46_training_adapter_v1.safetensors"
    assert md["ss_caption_dropout_rate"] == "0.1"
    md_off = trainer.extra_metadata(SimpleNamespace(ideogram4_shift_alpha=0.25, ideogram4_guidance_loss_scale=0.0))
    assert "ss_ideogram4_lora_ema" not in md_off and "ss_ideogram4_training_adapter" not in md_off


def test_trainer_ema_updates_only_on_sync_steps():
    model = _tiny_model()
    network = lora_ideogram4.create_arch_network(1.0, 2, 2.0, None, [], model)
    network.apply_to(None, model, apply_text_encoder=False, apply_unet=True)
    network.prepare_optimizer_params(unet_lr=1e-4)
    trainer = Ideogram4NetworkTrainer()
    accelerator = SimpleNamespace(process_index=0, unwrap_model=lambda m: m)
    trainer.on_train_start(_ema_args(), accelerator, network, None, None)
    assert trainer._lora_ema is not None
    trainer.on_post_optimizer_step(None, accelerator, network, None, False, 1)
    assert trainer._lora_ema.updates == 0
    trainer.on_post_optimizer_step(None, accelerator, network, None, True, 1)
    assert trainer._lora_ema.updates == 1


def _ema_args():
    args = _train_args(None)
    args.ideogram4_lora_ema_decay = 0.999
    args.resume = None
    return args


@pytest.mark.parametrize("name", ["ostris", "fizgig_v2"])
def test_released_adapter_keys_map_onto_the_full_46_model(name):
    """Every key of the released adapters (shapes recorded from their headers) maps onto the full-size 4.6 DiT."""
    import json
    from pathlib import Path

    from accelerate import init_empty_weights

    manifest = json.loads((Path(__file__).parent / "fixtures" / "ideogram46_training_adapter_keys.json").read_text())[name]
    with init_empty_weights():
        model = Ideogram4Transformer(Ideogram4Config(ref_in_channels=IDEOGRAM46_REF_IN_CHANNELS))
    sd = {k: (torch.tensor(4.0) if k.endswith(".alpha") else torch.empty(shape, device="meta")) for k, shape in manifest.items()}
    adapter = install_training_adapter(model, name, state_dict=sd)
    assert adapter.num_modules == len([k for k in manifest if k.endswith(("lora_A.weight", "lora_down.weight"))])
    assert adapter.num_modules == {"ostris": 34 * 6, "fizgig_v2": 34 * 5}[name]  # Fizgig has no adaln_modulation


def test_compiled_blocks_with_adapter_and_lora_have_no_graph_breaks(tmp_path):
    """--compile with the adapter under a LoRA: fullgraph=True, and toggling the adapter (samples) stays correct."""
    import argparse

    import torch._dynamo

    from musubi_tuner.utils import model_utils

    model = _tiny_model()
    sd, _ = _adapter_sd(model, "peft")
    adapter = install_training_adapter(model, "a", state_dict=sd)
    network = lora_ideogram4.create_arch_network(1.0, 4, 4.0, None, [], model)
    network.apply_to(None, model, apply_text_encoder=False, apply_unet=True)
    for lora in network.unet_loras:
        torch.nn.init.normal_(lora.lora_up.weight, std=0.05)
    model.autocast_enabled = False
    with torch.no_grad():
        eager_on = model(**_batch())
        adapter.set_enabled(False)
        eager_off = model(**_batch())
        adapter.set_enabled(True)
    args = argparse.Namespace(
        compile_dynamic=None, compile_backend="eager", compile_mode="default", compile_fullgraph=True, compile_cache_size_limit=64
    )
    torch._dynamo.reset()
    try:
        model_utils.compile_transformer(args, model, [model.layers], disable_linear=False)
        with torch.no_grad():
            assert torch.allclose(model(**_batch()), eager_on, atol=1e-5)
            adapter.set_enabled(False)
            assert torch.allclose(model(**_batch()), eager_off, atol=1e-5)
    finally:
        torch._dynamo.reset()
