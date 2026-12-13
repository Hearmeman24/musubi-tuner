"""Ideogram 4.6 training speed changes must not change what the DiT computes.

- text-only llm_features (the 53248-wide norm/projection runs on text tokens only) == the old
  full-sequence features that were zero on every image position
- text padded to a multiple (the --compile bucket) leaves image outputs unchanged
- split attention (per-sample, mask-free) with host lengths == one masked attention call, and never
  reads the device lengths
- inputs are built on the device, in the requested dtype, with the old layout
"""

import pytest
import torch

from musubi_tuner.ideogram4 import ideogram4_utils
from musubi_tuner.ideogram4.ideogram4_model import Ideogram4Config, Ideogram4Transformer
from musubi_tuner.modules.attention import AttentionParams, attention


def _tiny(split_attn=False):
    torch.manual_seed(0)
    model = Ideogram4Transformer(
        Ideogram4Config(
            emb_dim=32,
            num_layers=2,
            num_heads=2,
            intermediate_size=64,
            adanln_dim=16,
            in_channels=8,
            llm_features_dim=12,
            mrope_section=(4, 2, 2),
            ref_in_channels=512,
        ),
        split_attn=split_attn,
    ).eval()
    with torch.no_grad():
        for p in model.parameters():
            p.normal_(0.0, 0.2)
    return model


def _batch(text_lengths, text_pad_multiple=1, seed=1, height=32, width=48):
    g = torch.Generator().manual_seed(seed)
    feats = [torch.randn(n, 12, generator=g) for n in text_lengths]
    inputs = ideogram4_utils.build_sequence_inputs_from_features(
        feats, height, width, device=torch.device("cpu"), text_pad_multiple=text_pad_multiple
    )
    n_img = int(inputs["num_image_tokens"])
    z = torch.randn(len(text_lengths), n_img, 8, generator=g)
    x = torch.nn.functional.pad(z, (0, 0, 0, int(inputs["max_text_tokens"])))
    t = torch.tensor([0.2, 0.7, 0.45][: len(text_lengths)])
    return feats, inputs, x, t


def _run(model, inputs, x, t, llm_features=None, text_lengths="inputs"):
    kwargs = {} if text_lengths is None else {"text_lengths": inputs["text_lengths"]}
    with torch.no_grad():
        return model(
            llm_features=inputs["llm_features"] if llm_features is None else llm_features,
            x=x,
            t=t,
            position_ids=inputs["position_ids"],
            attention_mask=inputs["attention_mask"],
            indicator=inputs["indicator"],
            **kwargs,
        )


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_text_only_features_equal_old_full_sequence_features(dtype):
    model = _tiny().to(dtype)
    _, inputs, x, t = _batch([5, 3, 7])
    n_img = int(inputs["num_image_tokens"])
    text = inputs["llm_features"]
    full = torch.cat([text.new_zeros(text.shape[0], n_img, text.shape[2]), text], dim=1)  # the old layout
    new = _run(model, inputs, x, t)
    old = _run(model, inputs, x, t, llm_features=full)
    assert torch.allclose(new[:, :n_img], old[:, :n_img], atol=1e-6 if dtype == torch.float32 else 0.0)


def test_host_text_lengths_match_mask_derived_lengths():
    model = _tiny()
    _, inputs, x, t = _batch([5, 3, 7])
    assert torch.equal(_run(model, inputs, x, t), _run(model, inputs, x, t, text_lengths=None))


@pytest.mark.parametrize("split_attn", [False, True])
def test_text_pad_multiple_leaves_image_outputs_unchanged(split_attn):
    model = _tiny(split_attn=split_attn)
    _, exact, x, t = _batch([5, 3, 7])
    _, padded, xp, _ = _batch([5, 3, 7], text_pad_multiple=16)
    assert int(padded["max_text_tokens"]) == 16 and padded["text_lengths"] == [5, 3, 7]
    n_img = int(exact["num_image_tokens"])
    assert torch.allclose(_run(model, padded, xp, t)[:, :n_img], _run(model, exact, x, t)[:, :n_img], atol=1e-6)


@pytest.mark.parametrize("lengths", [[5, 3, 7], [4, 4, 4]])
def test_split_attention_model_matches_masked_model(lengths):
    _, inputs, x, t = _batch(lengths)
    n_img = int(inputs["num_image_tokens"])
    masked = _run(_tiny(split_attn=False), inputs, x, t)[:, :n_img]
    split = _run(_tiny(split_attn=True), inputs, x, t)[:, :n_img]
    assert torch.allclose(split, masked, atol=1e-6)


def test_split_attention_uses_host_lengths_and_trims_uniform_batches():
    torch.manual_seed(0)
    b, img_len, txt, h, d = 3, 6, 4, 2, 8
    q, k, v = (torch.randn(b, img_len + txt, h, d) for _ in range(3))
    mask = torch.tensor([[1, 1, 1, 0], [1, 1, 0, 0], [1, 1, 1, 1]])
    ref = attention(q, k, v, AttentionParams.create_attention_params_from_mask("torch", False, img_len, mask))

    params = AttentionParams.create_attention_params_from_mask("torch", True, img_len, mask, host_text_seqlens=[3, 2, 4])
    assert params.host_seqlens == (9, 8, 10)
    params.seqlens = torch.full((b,), -1)  # wrong device lengths: the split path must slice with the host ones
    out = attention(q, k, v, params)
    for i, n in enumerate((9, 8, 10)):
        assert torch.allclose(out[i, :n], ref[i, :n], atol=1e-6)

    # equal lengths decided on the host: one trimmed batched call even with split attention, same result
    uniform = torch.tensor([[1, 1, 0, 0]] * b)
    ref_u = attention(q, k, v, AttentionParams.create_attention_params_from_mask("torch", True, img_len, uniform))
    params_u = AttentionParams.create_attention_params_from_mask("torch", True, img_len, uniform, host_text_seqlens=[2, 2, 2])
    out_u = attention(q, k, v, params_u)
    assert torch.allclose(out_u[:, :8], ref_u[:, :8], atol=1e-6)
    assert torch.equal(out_u[:, 8:], torch.zeros_like(out_u[:, 8:]))


def test_inputs_built_with_old_layout_and_requested_dtype():
    feats = [torch.ones(3, 12), torch.full((5, 12), 2.0)]
    inputs = ideogram4_utils.build_sequence_inputs_from_features(
        feats, 32, 48, device=torch.device("cpu"), dtype=torch.bfloat16, text_pad_multiple=4
    )
    n_img = 2 * 3
    assert inputs["llm_features"].dtype == torch.bfloat16 and tuple(inputs["llm_features"].shape) == (2, 8, 12)
    assert inputs["text_lengths"] == [3, 5] and inputs["max_text_tokens"] == 8
    assert torch.equal(inputs["attention_mask"].sum(1), torch.tensor([3, 5]))
    off = ideogram4_utils.IMAGE_POSITION_OFFSET
    rows, cols = torch.meshgrid(torch.arange(2), torch.arange(3), indexing="ij")
    expected_img = torch.stack([torch.zeros(6, dtype=torch.long), rows.reshape(-1), cols.reshape(-1)], 1) + off
    assert torch.equal(inputs["position_ids"][1, :n_img], expected_img)
    assert torch.equal(inputs["position_ids"][1, n_img : n_img + 5], torch.arange(5).unsqueeze(1).expand(5, 3))
    assert torch.equal(inputs["position_ids"][0, n_img + 3 :], torch.zeros(5, 3, dtype=torch.long))
    assert inputs["indicator"][0].tolist() == [2] * 6 + [3] * 3 + [0] * 5
    assert torch.equal(inputs["llm_features"][1, :5].float(), torch.full((5, 12), 2.0))
    assert torch.equal(inputs["llm_features"][0, 3:].float(), torch.zeros(5, 12))


def test_compiled_blocks_have_no_graph_breaks():
    """--compile wraps each block; fullgraph=True fails on any graph break (host syncs, data-dependent
    branches) in the attention path, for masked cond batches, uniform blank-prompt batches and split attention."""
    import argparse

    import torch._dynamo

    from musubi_tuner.utils import model_utils

    args = argparse.Namespace(
        compile_dynamic=None, compile_backend="eager", compile_mode="default", compile_fullgraph=True, compile_cache_size_limit=64
    )
    torch._dynamo.reset()
    try:
        for split_attn in (False, True):
            model = _tiny(split_attn=split_attn)
            eager = {lengths: _run(model, *_batch(lengths)[1:]) for lengths in ((5, 3, 7), (8, 8))}
            model_utils.compile_transformer(args, model, [model.layers], disable_linear=False)
            for lengths, expected in eager.items():
                assert torch.allclose(_run(model, *_batch(lengths)[1:]), expected, atol=1e-6)
    finally:
        torch._dynamo.reset()
