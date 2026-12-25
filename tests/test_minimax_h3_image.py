"""MiniMax-H3-Image: checkpoint keys, the six heads, batching, LoRA layouts, and caches into the trainer."""

import argparse
import contextlib
import json
import multiprocessing
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image
from safetensors.torch import load_file, save_file

from musubi_tuner import minimax_h3_image_cache_latents, minimax_h3_image_cache_text_encoder_outputs
from musubi_tuner.dataset import config_utils
from musubi_tuner.dataset.config_utils import BlueprintGenerator, ConfigSanitizer
from musubi_tuner.minimax_h3.model import MiniMaxH3Config
from musubi_tuner.minimax_h3.video_vae import MiniMaxH3VideoVAE, load_video_vae
from musubi_tuner.minimax_h3_image import utils
from musubi_tuner.minimax_h3_image.model import NUM_STEPS, SIGMA_GRID, MiniMaxH3ImageModel
from musubi_tuner.minimax_h3_image_train_network import (
    STEP_WEIGHT_PRESETS,
    MiniMaxH3ImageNetworkTrainer,
    minimax_h3_image_setup_parser,
)
from musubi_tuner.moss_image.moss_image_utils import pad_text_features
from musubi_tuner.networks import lora_minimax_h3_image
from musubi_tuner.training.parser_common import setup_parser_common

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "tests" / "fixtures" / "minimax_h3_image_pruned_bf16_manifest.json"
CPU = torch.device("cpu")
TINY = MiniMaxH3Config(
    hidden_size=64,
    num_layers=2,
    token_refiner_num_layers=1,
    num_attention_heads=2,
    attention_head_dim=32,
    ffn_hidden_size=96,
    text_dim=24,
    time_embed_dim=8,
    rope_inv_freq_len=4,
    adaln_curve_grid=1025,
)


def _tiny(**kwargs):
    torch.manual_seed(0)
    model = MiniMaxH3ImageModel(TINY, dtype=torch.float32, **kwargs).eval().requires_grad_(False)
    for p in model.parameters():
        p.normal_(0.0, 0.15) if p.ndim > 1 else p.normal_(1.0, 0.1)
    model.adaln_t_table.normal_(0.0, 0.5)
    model.rope.inv_freq.copy_(1.0 / 10000 ** (torch.arange(4) / 4))
    return model


def _inputs(lengths, seed=1):
    g = torch.Generator().manual_seed(seed)
    features = [torch.randn(n, 24, generator=g) for n in lengths]
    latents = torch.randn(len(lengths), 24, 6, 4, generator=g)
    steps = torch.tensor([0, 3, 5])[: len(lengths)]
    return (latents, steps, *pad_text_features(features, device=CPU, dtype=torch.float32))


# region checkpoint and forward


def test_published_checkpoint_loads_strictly():
    dtypes = {"F16": torch.float16, "BF16": torch.bfloat16, "F32": torch.float32, "U8": torch.uint8}
    tensors = json.loads(MANIFEST.read_text())["tensors"]
    state_dict = {k: torch.empty(shape, dtype=dtypes[d], device="meta") for k, (d, shape) in tensors.items()}
    state_dict = {k: v for k, v in state_dict.items() if not k.endswith(".comfy_attention.config")}
    with torch.device("meta"):
        model = MiniMaxH3ImageModel()
    model.load_state_dict(state_dict, strict=True, assign=True)
    assert model.dtype == torch.bfloat16
    assert model.final_layer.video_out.weight.dtype == model.video_patch_proj.weight.dtype == torch.float32


def _save(model, path, extra=None, drop=(), metadata=None):
    state_dict = {k: v.clone() for k, v in model.state_dict().items() if k not in drop} | (extra or {})
    save_file(state_dict, path, metadata)


def test_load_transformer(tmp_path):
    model, path, x = _tiny(), tmp_path / "dit.safetensors", _inputs([5, 3])
    _save(model, path, {"blocks.0.attn.comfy_attention.config": torch.zeros(3, dtype=torch.uint8)})
    loaded = utils.load_transformer(str(path), device="cpu", config=TINY)
    assert torch.equal(loaded(*x), model(*x))


def test_other_checkpoints_are_refused(tmp_path):
    model, path = _tiny(), tmp_path / "dit.safetensors"

    def attempt(match, **kwargs):
        _save(model, path, **kwargs)
        with pytest.raises(ValueError, match=match):
            utils.load_transformer(str(path), device="cpu", config=TINY)

    attempt("not MiniMax-H3-Image", extra={"audio_patch_proj.weight": torch.zeros(2, 2)})
    attempt("not MiniMax-H3-Image", extra={"final_layer.video_out.weight": torch.zeros(96, 64)})
    attempt("not a pruned", drop=("adaln_t_table",))
    attempt("quantized", extra={"blocks.0.mlp.fc1.comfy_quant": torch.zeros(2, dtype=torch.uint8)})
    grid = json.dumps({"transformer": {"pdd_sigmas": [1.0, 0.5, 0.0]}})
    attempt("another sigma grid", metadata={"config": grid})


def test_each_step_uses_its_own_head():
    model, (latents, _, text, lengths) = _tiny(), _inputs([5])
    heads = {}
    for step in range(NUM_STEPS):
        heads[step] = model(latents, torch.tensor([step]), text, lengths)
    patch = TINY.video_patch_dim
    model.final_layer.video_out.weight[2 * patch : 3 * patch] += 0.1  # head 2
    for step in range(NUM_STEPS):
        same = torch.equal(model(latents, torch.tensor([step]), text, lengths), heads[step])
        assert same == (step != 2)
    model.final_layer.video_out.weight[:patch] += 0.1  # head 0 is part of every step
    assert not any(torch.equal(model(latents, torch.tensor([s]), text, lengths), heads[s]) for s in heads)


@pytest.mark.parametrize("split_attn", [False, True])
def test_batches_match_single_samples(split_attn):
    model = _tiny(split_attn=split_attn)
    latents, steps, text, lengths = _inputs([7, 2, 5])
    batched = model(latents, steps, text, lengths)
    padded = model(latents, steps, torch.nn.functional.pad(text, (0, 0, 0, 9)), lengths)
    for i, n in enumerate(lengths):
        single = model(latents[i : i + 1], steps[i : i + 1], text[i : i + 1, :n], [n])
        torch.testing.assert_close(batched[i : i + 1], single, atol=2e-5, rtol=1e-5)
        torch.testing.assert_close(padded[i : i + 1], single, atol=2e-5, rtol=1e-5)


def test_gradient_checkpointing_gives_the_same_gradients():
    grads = []
    for checkpointing in (False, True):
        model = _tiny()
        network = _network(model)
        _randomize(network)
        if checkpointing:
            model.enable_gradient_checkpointing()
        model(*_inputs([5, 3])).square().mean().backward()
        grads.append([p.grad for p in network.parameters()])
    assert all(torch.equal(a, b) for a, b in zip(*grads))


# endregion
# region LoRA


def _network(model, dim=4, alpha=4, **kwargs):
    network = lora_minimax_h3_image.create_arch_network(1.0, dim, alpha, None, None, model, **kwargs)
    network.apply_to(None, model, apply_text_encoder=False, apply_unet=True)
    network.prepare_grad_etc(model)
    return network


def _randomize(network):
    g = torch.Generator().manual_seed(3)
    with torch.no_grad():
        for p in network.parameters():
            p.normal_(0.0, 0.1, generator=g)


@pytest.mark.parametrize("alpha", [4, 3])
def test_lora_round_trip(tmp_path, alpha):
    x, model = _inputs([5, 3]), _tiny()
    base = model(*x)
    network = _network(model, alpha=alpha)
    _randomize(network)
    trained = model(*x)
    assert not torch.allclose(trained, base, atol=1e-2)

    path = tmp_path / "lora.safetensors"
    network.save_weights(str(path), None, None)
    assert set(load_file(path)) == {
        f"diffusion_model.blocks.{i}.{m}.lora_{ab}.weight"
        for i in range(2)
        for m in ("attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2")
        for ab in "AB"
    }

    for other_alpha in (alpha, 1):  # --network_weights
        model = _tiny()
        _network(model, alpha=other_alpha).load_weights(str(path))
        torch.testing.assert_close(model(*x), trained, atol=1e-5, rtol=1e-5)


def test_training_adapter_merges_as_base_weights(tmp_path):
    """The published adapter also covers the text refiner."""
    model, g = _tiny(), torch.Generator().manual_seed(7)
    weights, expected = {}, {}
    for name, module in model.named_modules():
        if name.endswith(("qkv_proj", "out_proj", "fc1", "fc2")):
            down, up = torch.randn(4, module.in_features, generator=g), torch.randn(module.out_features, 4, generator=g)
            weights |= {f"diffusion_model.{name}.lora_A.weight": down, f"diffusion_model.{name}.lora_B.weight": up}
            expected[name] = module.weight + up @ down
    assert any(name.startswith("token_refiner.") for name in expected)
    path = tmp_path / "adapter.safetensors"
    save_file(weights, path)
    args = SimpleNamespace(base_weights=[str(path)], base_weights_multiplier=None)
    accelerator = SimpleNamespace(print=lambda *a: None)
    MiniMaxH3ImageNetworkTrainer().merge_base_weights(args, accelerator, model, lora_minimax_h3_image, torch.float32)
    for name, weight in expected.items():
        torch.testing.assert_close(model.get_submodule(name).weight, weight)


# endregion
# region caches and trainer


class FakeVAE:
    """16x average pooling into 48 moment channels, with the attributes the cache reads."""

    quant_conv = SimpleNamespace(weight=torch.zeros(1))
    latents_mean, latents_std = torch.full((24,), 0.5), torch.full((24,), 2.0)

    def encode_moments(self, pixels):
        mean = torch.nn.functional.avg_pool2d(pixels, 16).repeat(1, 8, 1, 1)
        return torch.cat((mean, torch.full_like(mean, -30.0)), 1).unsqueeze(2)


def test_image_vae_file_loads_for_encoding(tmp_path):
    """Comfy-Org's image VAE has no latents_mean/std, and another decoder."""
    vae = MiniMaxH3VideoVAE(ch=128)
    vae.drop_decoder()
    state_dict = {k: v.half() for k, v in vae.state_dict().items() if not k.startswith("latents_")}
    path = tmp_path / "vae.safetensors"
    save_file(state_dict | {"post_quant_conv.weight": torch.zeros(24, 24, 1, 1), "decoder.x": torch.zeros(1)}, path)
    loaded = load_video_vae(path, dtype=torch.float32, load_decoder=False)
    assert torch.equal(loaded.latents_mean, vae.latents_mean) and torch.equal(loaded.latents_std, vae.latents_std)
    pixels = torch.rand(2, 3, 64, 96) * 2 - 1
    with torch.no_grad():
        latents = utils.encode_images(loaded, pixels, ["a", "b"])
    assert latents.shape == (2, 24, 4, 6)
    torch.testing.assert_close(latents[:1], utils.encode_images(loaded, pixels[:1], ["a"]), atol=1e-4, rtol=1e-4)


def _trainer_args(*extra):
    parser = minimax_h3_image_setup_parser(setup_parser_common())
    args = parser.parse_args(["--timestep_sampling", "uniform", *extra])
    args.dit_dtype = "float32"
    return args


@pytest.mark.parametrize(
    "extra, match",
    [
        (["--sample_prompts", "p.txt"], "--sample_prompts"),
        (["--blocks_to_swap", "4"], "--blocks_to_swap"),
        (["--fp8_base"], "--fp8_base"),
        (["--timestep_sampling", "shift"], "six sampling sigmas"),
        (["--min_timestep", "100"], "six sampling sigmas"),
        (["--weighting_scheme", "logit_normal"], "--weighting_scheme"),
        (["--step_weights", "sharp"], "--step_weights takes"),
        (["--step_weights", "1,2,3"], "--step_weights takes"),
        (["--step_weights", "0,0,0,0,0,0"], "--step_weights takes"),
        (["--step_weights", "1,1,1,1,1,-1"], "--step_weights takes"),
        (["--step_weights", "balanced", "--num_timestep_buckets", "6"], "--num_timestep_buckets"),
    ],
)
def test_unsupported_options_are_refused(extra, match):
    with pytest.raises(ValueError, match=match):
        MiniMaxH3ImageNetworkTrainer().handle_model_specific_args(_trainer_args(*extra))


def test_training_draws_only_the_six_sigmas_evenly():
    trainer, args = MiniMaxH3ImageNetworkTrainer(), _trainer_args()
    torch.manual_seed(0)
    zeros, ones = torch.zeros(6000, 24, 2, 2), torch.ones(6000, 24, 2, 2)
    noisy, timesteps = trainer.get_noisy_model_input_and_timesteps(args, ones, zeros, None, None, CPU, torch.float32)
    values, counts = timesteps.unique(return_counts=True)
    torch.testing.assert_close(values, torch.tensor(sorted(SIGMA_GRID[:-1])) * 1000)
    assert counts.min() > 850
    torch.testing.assert_close(noisy[:, 0, 0, 0] * 1000, timesteps)
    buckets = [(i + 0.5) / 6 for i in range(6)]
    _, timesteps = trainer.get_noisy_model_input_and_timesteps(args, ones[:6], zeros[:6], buckets, None, CPU, torch.float32)
    torch.testing.assert_close(timesteps, torch.tensor(SIGMA_GRID[:-1]) * 1000)


@pytest.mark.parametrize("value", [*STEP_WEIGHT_PRESETS, "0,1,1,2,0,0"])
def test_step_weights_set_how_often_each_step_is_drawn(value):
    trainer, args = MiniMaxH3ImageNetworkTrainer(), _trainer_args("--step_weights", value)
    trainer.handle_model_specific_args(args)
    torch.manual_seed(0)
    zeros, n = torch.zeros(20000, 24, 1, 1), 20000
    _, timesteps = trainer.get_noisy_model_input_and_timesteps(args, zeros, zeros, None, None, CPU, torch.float32)
    drawn = torch.stack([(timesteps - sigma * 1000).abs().lt(0.01).sum() / n for sigma in SIGMA_GRID[:-1]])
    weights = torch.tensor(STEP_WEIGHT_PRESETS.get(value) or [float(v) for v in value.split(",")])
    torch.testing.assert_close(drawn, weights / weights.sum(), atol=0.015, rtol=0)


def test_caches_reach_the_trainer(tmp_path, monkeypatch):
    images, cache = tmp_path / "images", tmp_path / "cache"
    images.mkdir()
    captions = {"a": "a fox", "b": "a longer caption"}
    for i, (name, caption) in enumerate(captions.items()):
        pixels = np.random.default_rng(i).integers(0, 256, (64, 96, 3), dtype=np.uint8)
        Image.fromarray(pixels).save(images / f"{name}.png")
        (images / f"{name}.txt").write_text(caption)
    user_config = {
        "general": {"resolution": [96, 64], "caption_extension": ".txt", "batch_size": 2, "enable_bucket": True},
        "datasets": [{"image_directory": str(images), "cache_directory": str(cache)}],
    }
    blueprint = BlueprintGenerator(ConfigSanitizer()).generate(user_config, argparse.Namespace(), architecture="mmh3i")
    dataset = config_utils.generate_dataset_group_by_blueprint(blueprint.dataset_group).datasets[0]

    def fake_encode(processor, model, presentation):
        ids = torch.tensor([ord(c) for c in presentation.text], dtype=torch.float32)
        return ids[:, None].expand(-1, 24) / 128, torch.ones(len(ids), dtype=torch.int64)

    monkeypatch.setattr(utils, "encode_h3_presentation", fake_encode)
    for _, batch in dataset.retrieve_latent_cache_batches(1):
        minimax_h3_image_cache_latents.encode_and_save_batch(FakeVAE(), batch)
    for batch in dataset.retrieve_text_encoder_output_cache_batches(1):
        minimax_h3_image_cache_text_encoder_outputs.encode_and_save_batch(None, None, batch)
    assert {p.name for p in cache.iterdir()} == {
        f"{name}{suffix}.safetensors" for name in captions for suffix in ("_0096x0064_mmh3i", "_mmh3i_te")
    }

    epoch = multiprocessing.Value("i", 1)
    group = config_utils.generate_dataset_group_by_blueprint(blueprint.dataset_group, training=True, shared_epoch=epoch)
    batch = group[0]
    assert batch["latents"].shape == (2, 24, 4, 6)
    assert sorted(len(f) for f in batch["h3_image_text_features"]) == sorted(len(c) for c in captions.values())

    model = _tiny()
    network = _network(model)
    latents, noise = batch["latents"], torch.randn(2, 24, 4, 6)
    args, trainer = _trainer_args(), MiniMaxH3ImageNetworkTrainer()
    trainer.handle_model_specific_args(args)
    accelerator = SimpleNamespace(device=CPU, autocast=contextlib.nullcontext)
    noisy, timesteps = trainer.get_noisy_model_input_and_timesteps(args, noise, latents, [0.0, 0.7], None, CPU, torch.float32)
    output = trainer.call_dit(args, accelerator, model, latents, batch, noise, noisy, timesteps, torch.float32)
    assert torch.equal(output.target, latents - noise)
    assert torch.equal(noisy[0], noise[0])  # step 0 is pure noise
    text, lengths = pad_text_features(batch["h3_image_text_features"], device=CPU, dtype=torch.float32)
    torch.testing.assert_close(output.pred, model(noisy, torch.tensor([0, 4]), text, lengths))

    loss, _ = trainer.compute_loss(args, output, timesteps, None, torch.float32, torch.float32, 0)
    loss.backward()
    assert all(p.grad is not None for p in network.parameters())


def test_autocast_keeps_the_fp32_layers():
    model, x = _tiny(), _inputs([5, 3])
    seen = {}
    model.final_layer.video_out.register_forward_hook(lambda m, i, o: seen.update(head=o.dtype))
    model.video_patch_proj.register_forward_hook(lambda m, i, o: seen.update(patch=o.dtype))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        model(*x)
    assert seen == {"head": torch.float32, "patch": torch.float32}


def test_top_level_entrypoints_exist():
    for name in ("cache_latents", "cache_text_encoder_outputs", "train_network"):
        assert f"from musubi_tuner.minimax_h3_image_{name} import main" in (ROOT / f"minimax_h3_image_{name}.py").read_text()


# endregion
