"""MOSS-Image: checkpoint keys, padding, LoRA targets and layouts, caption dropout, and caches into the trainer."""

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

from musubi_tuner import moss_image_cache_latents, moss_image_cache_text_encoder_outputs
from musubi_tuner.dataset import config_utils
from musubi_tuner.dataset.config_utils import BlueprintGenerator, ConfigSanitizer
from musubi_tuner.flux_2.flux2_models import AutoEncoder, AutoEncoderParams
from musubi_tuner.modules import attention as attention_module
from musubi_tuner.moss_image import moss_image_utils
from musubi_tuner.moss_image.moss_image_model import MossImageConfig, MossImageTransformer
from musubi_tuner.moss_image_train_network import MossImageNetworkTrainer, moss_image_setup_parser, text_pad_multiple
from musubi_tuner.networks import lora_moss_image
from musubi_tuner.training.parser_common import setup_parser_common

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "tests" / "fixtures" / "moss_image_base_bf16_manifest.json"
CPU = torch.device("cpu")


def _tiny(num_layers=2, latent_channels=16, **kwargs):
    torch.manual_seed(0)
    config = MossImageConfig(
        dim=64, ffn_dim=96, num_heads=4, num_layers=num_layers, text_dim=24, freq_dim=32, latent_channels=latent_channels
    )
    model = MossImageTransformer(config, **kwargs).eval().requires_grad_(False)
    for p in model.parameters():
        p.normal_(0.0, 0.15) if p.ndim > 1 else p.normal_(1.0, 0.1)
    return model


def _inputs(lengths, multiple=1, seed=1):
    g = torch.Generator().manual_seed(seed)
    features = [torch.randn(n, 24, generator=g) for n in lengths]
    latents = torch.randn(len(lengths), 16, 6, 4, generator=g)
    timestep = torch.tensor([980.0, 430.5, 12.0])[: len(lengths)]
    text, text_lengths = moss_image_utils.pad_text_features(features, device=CPU, dtype=torch.float32, multiple=multiple)
    return latents, timestep, text, text_lengths


# region checkpoint


def _manifest():
    return {k: torch.empty(s, device="meta") for k, s in json.loads(MANIFEST.read_text())["tensors"].items()}


def test_base_checkpoint_keys_match_strictly():
    state_dict = moss_image_utils.normalize_dit_state_dict(_manifest())
    config = moss_image_utils.config_from_state_dict(state_dict)
    assert config == MossImageConfig()
    with torch.device("meta"):
        model = MossImageTransformer(config)
    model.load_state_dict(state_dict, strict=True, assign=True)


@pytest.mark.parametrize("split", [False, True])
def test_load_transformer_reads_fused_and_split_files(tmp_path, split):
    model = _tiny()
    state_dict = dict(model.state_dict())
    state_dict["rope.bands"] = torch.ones(2)
    if split:
        for i in range(2):
            q, k, v = state_dict.pop(f"layers.{i}.proj.qkv.weight").chunk(3)
            state_dict |= {f"layers.{i}.proj.{n}.weight": t.clone() for n, t in zip("qkv", (q, k, v))}
    path = tmp_path / "dit.safetensors"
    save_file(state_dict, path)
    loaded = moss_image_utils.load_transformer(str(path), device="cpu", dtype=torch.float32)
    x = _inputs([5, 3])
    assert torch.equal(loaded(*x), model(*x))


def test_other_checkpoints_are_refused(tmp_path):
    path = tmp_path / "other.safetensors"
    save_file({"blocks.0.weight": torch.zeros(2, 2)}, path)
    with pytest.raises(ValueError, match="not a MOSS-Image DiT"):
        moss_image_utils.load_transformer(str(path), device="cpu", dtype=torch.float32)


# endregion
# region model


@pytest.mark.parametrize("split_attn", [False, True])
@pytest.mark.parametrize("multiple", [1, 16])
@pytest.mark.parametrize("lengths", [[9, 5, 1], [7, 7, 7]])
def test_padded_batch_equals_single_samples(lengths, multiple, split_attn):
    model = _tiny(split_attn=split_attn)
    latents, timestep, text, text_lengths = _inputs(lengths, multiple)
    assert text.shape[1] == -(-max(lengths) // multiple) * multiple
    batched = model(latents, timestep, text, text_lengths)
    for i, n in enumerate(lengths):
        single = model(latents[i : i + 1], timestep[i : i + 1], text[i : i + 1, :n], [n])
        torch.testing.assert_close(batched[i : i + 1], single, atol=2e-5, rtol=1e-5)


def test_image_position_follows_the_text_length():
    sin, cos = _tiny()._rope([9, 4], 2, 2, 9, CPU)
    assert not torch.equal(sin[0, :4], sin[1, :4])
    assert torch.equal(sin[0, 4:], sin[1, 4:])


@pytest.mark.parametrize("lengths", [[9, 5, 1], [7, 7, 7]])
def test_blocks_never_read_device_lengths(monkeypatch, lengths):
    seen = []
    real = attention_module.attention

    def spy(q, k, v, attn_params):
        seen.append(attn_params)
        return real(q, k, v, attn_params=attn_params)

    monkeypatch.setattr("musubi_tuner.moss_image.moss_image_model.attention", spy)
    _tiny()(*_inputs(lengths, multiple=16))
    assert len(seen) == 4  # 2 refiner blocks + 2 main blocks
    # masked at the bucket length: decided on the host, and not trimmed back to one shape per caption length
    assert all(p.seqlens_on_host and p.uniform_seqlen is None and p.attention_mask is not None for p in seen)

    seen.clear()
    _tiny()(*_inputs([7, 7, 7]))
    assert all(p.attention_mask is None for p in seen)


def test_gradient_checkpointing_keeps_lora_gradients():
    grads = []
    for enabled in (False, True):
        model = _tiny()
        network = _network(model)
        if enabled:
            model.enable_gradient_checkpointing()
        _randomize(network)
        model(*_inputs([5, 3])).square().mean().backward()
        grads.append({n: p.grad.clone() for n, p in network.named_parameters()})
    assert grads[0].keys() == grads[1].keys() and grads[0]
    for name, grad in grads[0].items():
        torch.testing.assert_close(grad, grads[1][name])


def test_invalid_text_lengths_are_refused():
    latents, timestep, text, _ = _inputs([5, 3])
    for lengths in ([5, 0], [6, 3], [5]):
        with pytest.raises(ValueError):
            _tiny()(latents, timestep, text, lengths)


# endregion
# region LoRA


def _network(model, dim=4, alpha=4, **kwargs):
    network = lora_moss_image.create_arch_network(1.0, dim, alpha, None, None, model, **kwargs)
    network.apply_to(None, model, apply_text_encoder=False, apply_unet=True)
    network.prepare_grad_etc(model)
    return network


def _randomize(network):
    g = torch.Generator().manual_seed(3)
    with torch.no_grad():
        for p in network.parameters():
            p.normal_(0.0, 0.1, generator=g)


def test_lora_trains_the_main_blocks_except_22():
    model = _tiny(num_layers=24)
    names = {lora.lora_name for lora in _network(model).unet_loras}
    expected = {f"lora_unet_layers_{i}_proj_{p}" for i in range(24) if i != 22 for p in ("qkv", "o", "ffn_up_gate", "ffn_down")}
    assert names == expected

    model = _tiny(num_layers=24)
    names = {lora.lora_name for lora in _network(model, include_patterns=r"[r'layers\.22\..*']").unet_loras}
    assert len(names) == 24 * 4


def _musubi_file(network, path):
    save_file({k: v.detach().clone() for k, v in network.state_dict().items()}, path)


@pytest.mark.parametrize("alpha", [4, 3])
@pytest.mark.parametrize("layout", ["ai-toolkit", "musubi"])
def test_save_and_load_round_trip(tmp_path, layout, alpha):
    x = _inputs([5, 3])
    model = _tiny()
    base = model(*x)
    network = _network(model, alpha=alpha)
    _randomize(network)
    trained = model(*x)
    assert not torch.allclose(trained, base, atol=1e-2)

    path = tmp_path / "lora.safetensors"
    if layout == "ai-toolkit":
        network.save_weights(str(path), None, None)
        saved = load_file(path)
        assert set(saved) == {
            f"diffusion_model.layers.{i}.proj.{p}.lora_{ab}.weight"
            for i in range(2)
            for p in ("q", "k", "v", "o", "ffn_up_gate", "ffn_down")
            for ab in "AB"
        }
        assert torch.equal(saved["diffusion_model.layers.0.proj.q.lora_A.weight"], network.unet_loras[0].lora_down.weight)
    else:
        _musubi_file(network, path)

    # --network_weights, also into a network with another alpha
    for other_alpha in (alpha, 1):
        model = _tiny()
        _network(model, alpha=other_alpha).load_weights(str(path))
        torch.testing.assert_close(model(*x), trained, atol=1e-5, rtol=1e-5)

    # --dim_from_weights
    model = _tiny()
    loaded = lora_moss_image.create_arch_network_from_weights(1.0, load_file(path), unet=model)
    loaded.apply_to(None, model, apply_text_encoder=False, apply_unet=True)
    loaded.load_weights(str(path))
    torch.testing.assert_close(model(*x), trained, atol=1e-5, rtol=1e-5)

    # --base_weights
    model = _tiny()
    weights = load_file(path)
    merged = lora_moss_image.create_arch_network_from_weights(1.0, weights, unet=model, for_inference=True)
    merged.merge_to(None, model, weights, torch.float32, "cpu")
    torch.testing.assert_close(model(*x), trained, atol=2e-5, rtol=1e-5)


def test_separately_trained_qkv_loads_exactly(tmp_path):
    g = torch.Generator().manual_seed(5)
    weights, deltas = {}, []
    for part, alpha in zip("qkv", (4.0, 2.0, 1.0)):
        down, up = torch.randn(4, 64, generator=g), torch.randn(64, 4, generator=g)
        key = f"diffusion_model.layers.0.proj.{part}"
        weights |= {f"{key}.lora_A.weight": down, f"{key}.lora_B.weight": up, f"{key}.alpha": torch.tensor(alpha)}
        deltas.append(up @ down * alpha / 4)
    fused = lora_moss_image.to_musubi_state_dict(weights)
    name = "lora_unet_layers_0_proj_qkv"
    scale = fused[f"{name}.alpha"] / fused[f"{name}.lora_down.weight"].shape[0]
    torch.testing.assert_close(fused[f"{name}.lora_up.weight"] @ fused[f"{name}.lora_down.weight"] * scale, torch.cat(deltas))


def test_lora_files_that_do_not_fit_are_refused(tmp_path):
    network = _network(_tiny())
    path = tmp_path / "lora.safetensors"
    network.save_weights(str(path), None, None)
    weights = load_file(path)

    def attempt(changed, match, **kwargs):
        save_file(changed, path)
        with pytest.raises(ValueError, match=match):
            _network(_tiny(), **kwargs).load_weights(str(path))

    attempt(weights, "rank 4, but this network has rank 8", dim=8)
    attempt({k: v for k, v in weights.items() if ".layers.1." not in k}, "does not cover the same modules")
    attempt({k: v for k, v in weights.items() if ".proj.k." not in k}, "needs all of q, k and v")
    attempt({k: v for k, v in weights.items() if not k.endswith(".proj.o.lora_B.weight")}, "expected a down and an up")
    attempt(weights | {"diffusion_model.video_embedder.lora_A.weight": torch.zeros(4, 16)}, "not a MOSS-Image LoRA")


# endregion
# region caches and trainer


class FakeTokenizer:
    """One token per character of the formatted prompt."""

    def apply_chat_template(self, messages, tokenize, add_generation_prompt, enable_thinking):
        assert not tokenize and add_generation_prompt and enable_thinking
        assert [m["role"] for m in messages] == ["user"]
        return f"<{messages[0]['content']}>"

    def __call__(self, text, return_tensors):
        return {"input_ids": torch.tensor([[ord(c) for c in text]])}


class FakeTextEncoder:
    device = CPU

    def __call__(self, input_ids, use_cache):
        assert input_ids.shape[0] == 1 and not use_cache
        return SimpleNamespace(last_hidden_state=input_ids[..., None].float().expand(-1, -1, 24) / 128)


def _trainer_args(*extra):
    parser = moss_image_setup_parser(setup_parser_common())
    args = parser.parse_args(["--timestep_sampling", "uniform_shift", "--discrete_flow_shift", "5", *extra])
    args.dit_dtype = "float32"
    return args


def _accelerator():
    return SimpleNamespace(device=CPU, autocast=contextlib.nullcontext)


def test_encode_prompt_keeps_the_first_tokens():
    features = moss_image_utils.encode_prompt(FakeTokenizer(), FakeTextEncoder(), "abcdef", max_tokens=4)
    assert (features[:, 0] * 128).tolist() == [ord(c) for c in "<abc"]


def test_text_encoder_loader_keeps_only_the_language_model(tmp_path):
    from transformers import Qwen3_5TextConfig, Qwen3_5TextModel

    config = moss_image_utils.QWEN3_5_9B_TEXT_CONFIG | {
        "vocab_size": 100,
        "hidden_size": 32,
        "intermediate_size": 48,
        "num_hidden_layers": 4,
        "layer_types": ["linear_attention"] * 3 + ["full_attention"],
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 16,
        "linear_key_head_dim": 8,
        "linear_value_head_dim": 8,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 2,
        "rope_parameters": moss_image_utils.QWEN3_5_9B_TEXT_CONFIG["rope_parameters"] | {"mrope_section": [1, 1, 0]},
    }
    torch.manual_seed(0)
    model = Qwen3_5TextModel(Qwen3_5TextConfig(**config)).eval()
    state_dict = {f"model.language_model.{k}": v.clone() for k, v in model.state_dict().items()}
    state_dict |= {"lm_head.weight": torch.zeros(2), "model.visual.x.weight": torch.zeros(2), "mtp.x.weight": torch.zeros(2)}
    path = tmp_path / "te.safetensors"
    save_file(state_dict, path)

    loaded = moss_image_utils.load_text_encoder(str(path), device="cpu", dtype=torch.float32, config=config)
    ids = torch.arange(1, 9)[None]
    assert torch.equal(
        loaded(input_ids=ids, use_cache=False).last_hidden_state, model(input_ids=ids, use_cache=False).last_hidden_state
    )
    loaded = moss_image_utils.load_text_encoder(str(path), device="cpu", dtype=torch.bfloat16, config=config)
    assert {p.dtype for p in loaded.parameters()} == {torch.bfloat16}
    assert torch.equal(loaded.rotary_emb.inv_freq, model.rotary_emb.inv_freq)  # still fp32


def test_captions_are_dropped_per_sample():
    features = [torch.full((3, 2), float(i)) for i in range(1, 2001)]
    uncond = torch.zeros(5, 2)
    assert all(a is b for a, b in zip(moss_image_utils.drop_captions(features, uncond, 0.0), features))
    assert all(f is uncond for f in moss_image_utils.drop_captions(features, uncond, 1.0))
    torch.manual_seed(0)
    mixed = moss_image_utils.drop_captions(features, uncond, 0.25)
    assert 0.2 < sum(f is uncond for f in mixed) / len(mixed) < 0.3
    assert all(m is uncond or m is f for m, f in zip(mixed, features))


def test_uncond_cache_round_trip(tmp_path):
    path = tmp_path / "sub" / "uncond.safetensors"
    moss_image_cache_text_encoder_outputs.write_uncond_cache(FakeTokenizer(), FakeTextEncoder(), str(path))
    features = moss_image_utils.load_uncond_cache(str(path))
    assert features.shape == (2, 24)  # the template alone
    save_file({"moss_text_features": features}, path)
    with pytest.raises(ValueError, match="cache_format"):
        moss_image_utils.load_uncond_cache(str(path))


@pytest.mark.parametrize(
    "extra, match",
    [
        (["--sample_prompts", "p.txt"], "--sample_prompts"),
        (["--blocks_to_swap", "4"], "--blocks_to_swap"),
        (["--fp8_base"], "--fp8_base"),
        (["--moss_image_caption_dropout_rate", "0.05"], "--moss_image_uncond_cache"),
        (["--moss_image_caption_dropout_rate", "1.5"], "between 0 and 1"),
    ],
)
def test_unsupported_options_are_refused(extra, match):
    with pytest.raises(ValueError, match=match):
        MossImageNetworkTrainer().handle_model_specific_args(_trainer_args(*extra))


def test_text_is_bucketed_only_for_static_compile():
    assert text_pad_multiple(_trainer_args()) == 1
    assert text_pad_multiple(_trainer_args("--compile")) == 64
    assert text_pad_multiple(_trainer_args("--compile", "--compile_dynamic", "true")) == 1


def test_caches_reach_the_trainer(tmp_path):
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
    blueprint = BlueprintGenerator(ConfigSanitizer()).generate(user_config, argparse.Namespace(), architecture="moss")
    dataset = config_utils.generate_dataset_group_by_blueprint(blueprint.dataset_group).datasets[0]

    torch.manual_seed(0)
    vae = AutoEncoder(AutoEncoderParams(ch=32, ch_mult=[1, 1, 1, 1], num_res_blocks=1)).eval()
    for _, batch in dataset.retrieve_latent_cache_batches(1):
        moss_image_cache_latents.encode_and_save_batch(vae, batch)
    for batch in dataset.retrieve_text_encoder_output_cache_batches(1):
        moss_image_cache_text_encoder_outputs.encode_and_save_batch(FakeTokenizer(), FakeTextEncoder(), batch)
    assert {p.name for p in cache.iterdir()} == {
        f"{name}{suffix}.safetensors" for name in captions for suffix in ("_0096x0064_moss", "_moss_te")
    }

    epoch = multiprocessing.Value("i", 1)
    group = config_utils.generate_dataset_group_by_blueprint(blueprint.dataset_group, training=True, shared_epoch=epoch)
    batch = group[0]
    assert batch["latents"].shape == (2, 128, 4, 6)
    assert sorted(len(f) for f in batch["moss_text_features"]) == sorted(len(c) + 2 for c in captions.values())

    uncond_path = tmp_path / "uncond.safetensors"
    moss_image_cache_text_encoder_outputs.write_uncond_cache(FakeTokenizer(), FakeTextEncoder(), str(uncond_path))
    model = _tiny(latent_channels=128)
    network = _network(model)
    latents, noise = batch["latents"], torch.randn(2, 128, 4, 6)

    def predict(*extra):
        args = _trainer_args(*extra)
        trainer = MossImageNetworkTrainer()
        trainer.handle_model_specific_args(args)
        noisy, timesteps = trainer.get_noisy_model_input_and_timesteps(args, noise, latents, [0.25, 0.75], None, CPU, torch.float32)
        output = trainer.call_dit(args, _accelerator(), model, latents, batch, noise, noisy, timesteps, torch.float32)
        return trainer, args, noisy, timesteps, output

    trainer, args, noisy, timesteps, output = predict()
    assert torch.equal(output.target, noise - latents)
    sigma = torch.tensor([0.25, 0.75])
    sigma = 5 * sigma / (1 + 4 * sigma)
    torch.testing.assert_close(noisy, (1 - sigma)[:, None, None, None] * latents + sigma[:, None, None, None] * noise)
    text, lengths = moss_image_utils.pad_text_features(batch["moss_text_features"], device=CPU, dtype=torch.float32)
    torch.testing.assert_close(output.pred, model(noisy, sigma * 1000, text, lengths))
    torch.testing.assert_close(predict("--compile")[-1].pred, output.pred, atol=2e-5, rtol=1e-5)

    loss, _ = trainer.compute_loss(args, output, timesteps, None, torch.float32, torch.float32, 0)
    loss.backward()
    assert all(p.grad is not None for p in network.parameters())
    assert all(p.grad is None for p in model.video_embedder.parameters())

    dropped = predict("--moss_image_caption_dropout_rate", "1", "--moss_image_uncond_cache", str(uncond_path))[-1].pred
    blank = moss_image_utils.load_uncond_cache(str(uncond_path)).float()
    torch.testing.assert_close(dropped, model(noisy, sigma * 1000, blank[None].expand(2, -1, -1), [2, 2]))


def test_top_level_entrypoints_exist():
    for name in ("cache_latents", "cache_text_encoder_outputs", "train_network"):
        script = ROOT / f"moss_image_{name}.py"
        assert script.read_text(encoding="utf-8") == (
            f'from musubi_tuner.moss_image_{name} import main\n\nif __name__ == "__main__":\n    main()\n'
        )


# endregion
