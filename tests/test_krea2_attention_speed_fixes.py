"""Equivalence tests for the Krea 2 attention speed fixes (CPU, SDPA path).

1. Host-decided equal-length trim (AttentionParams.seqlens_on_host / uniform_seqlen) must give
   the same output as the old device-side `torch.all(seqlens == seqlens[0])` check.
2. GQA via query-head folding ([B, Hq, L, D] -> [B, Hkv, g*L, D]) must match the old
   repeat_interleave of k/v.
3. The Krea 2 joint-sequence pad multiple must not change the image-token outputs.

`_old_torch_attention` is a copy of the SDPA branch of modules.attention.attention as it was
before these changes (trim decided on device, k/v expanded with repeat_interleave).
"""

import pytest
import torch

from musubi_tuner.krea2.krea2_mmdit import SingleMMDiTConfig, SingleStreamDiT
from musubi_tuner.modules.attention import AttentionParams, _sdpa, attention


def _old_torch_attention(q, k, v, attn_params: AttentionParams, drop_rate: float = 0.0):
    enable_gqa = q.shape[-2] != k.shape[-2]
    seqlen_trimmed = False
    if not attn_params.split_attn and attn_params.attention_mask is not None and attn_params.seqlens is not None:
        if torch.all(attn_params.seqlens == attn_params.seqlens[0]):
            seqlen = attn_params.seqlens[0].item()
            q, k, v = q[:, :seqlen], k[:, :seqlen], v[:, :seqlen]
            max_seqlen = attn_params.max_seqlen
            attn_params = AttentionParams.create_attention_params("torch", False)
            attn_params.max_seqlen = max_seqlen
            seqlen_trimmed = True

    transpose_fn = lambda x: x.transpose(1, 2)
    pad_fn = lambda x, pad_to: torch.nn.functional.pad(x, (0, 0, 0, pad_to - x.shape[-2]), value=0)

    if attn_params.split_attn:
        if attn_params.seqlens is None:
            attn_params = AttentionParams.create_attention_params("torch", True)
            attn_params.seqlens = torch.tensor([q.shape[1]] * q.shape[0], device=q.device)
            attn_params.max_seqlen = q.shape[1]
        q = [transpose_fn(q[i : i + 1, : attn_params.seqlens[i]]) for i in range(len(q))]
        k = [transpose_fn(k[i : i + 1, : attn_params.seqlens[i]]) for i in range(len(k))]
        v = [transpose_fn(v[i : i + 1, : attn_params.seqlens[i]]) for i in range(len(v))]
        x = []
        for i in range(len(q)):
            qi, ki, vi = q[i], k[i], v[i]
            if enable_gqa:
                g = qi.shape[1] // ki.shape[1]
                ki = ki.repeat_interleave(g, dim=1)
                vi = vi.repeat_interleave(g, dim=1)
            x_i = torch.nn.functional.scaled_dot_product_attention(qi, ki, vi, dropout_p=drop_rate)
            x.append(pad_fn(x_i, attn_params.max_seqlen))
        x = torch.cat(x, dim=0)
    else:
        q, k, v = transpose_fn(q), transpose_fn(k), transpose_fn(v)
        if enable_gqa:
            g = q.shape[1] // k.shape[1]
            k = k.repeat_interleave(g, dim=1)
            v = v.repeat_interleave(g, dim=1)
        x = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=attn_params.attention_mask, dropout_p=drop_rate)

    x = transpose_fn(x)
    x = x.reshape(x.shape[0], x.shape[1], -1)
    if seqlen_trimmed:
        x = torch.nn.functional.pad(x, (0, 0, 0, attn_params.max_seqlen - x.shape[1]), value=0)
    return x


def _tol(dtype):
    return dict(atol=1e-6, rtol=1e-5) if dtype == torch.float32 else dict(atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("split_attn", [False, True])
@pytest.mark.parametrize("txt_lens", [None, [7, 3], [6, 6], [8, 8]])
@pytest.mark.parametrize("host", [False, True])
@pytest.mark.parametrize("gqa", [1, 4])
def test_attention_matches_old(dtype, split_attn, txt_lens, host, gqa):
    torch.manual_seed(0)
    B, Hkv, D, img_len, max_txt = 2, 3, 16, 5, 8
    Hq = Hkv * gqa
    L = img_len + max_txt
    q = torch.randn(B, L, Hq, D, dtype=dtype)
    k = torch.randn(B, L, Hkv, D, dtype=dtype)
    v = torch.randn(B, L, Hkv, D, dtype=dtype)

    if txt_lens is None:
        mask = None
    else:
        mask = torch.zeros(B, max_txt, dtype=torch.bool)
        for i, n in enumerate(txt_lens):
            mask[i, :n] = True
    host_lens = txt_lens if host else None
    new_params = AttentionParams.create_attention_params_from_mask("torch", split_attn, img_len, mask, host_text_seqlens=host_lens)
    old_params = AttentionParams.create_attention_params_from_mask("torch", split_attn, img_len, mask)

    out_new = attention([q.clone(), k.clone(), v.clone()], attn_params=new_params)
    out_old = _old_torch_attention(q.clone(), k.clone(), v.clone(), old_params)
    assert out_new.shape == out_old.shape == (B, L, Hq * D)
    torch.testing.assert_close(out_new, out_old, **_tol(dtype))


def test_host_params_skip_cu_seqlens_for_sdpa_only():
    mask = torch.tensor([[True, True, False], [True, False, False]])
    sdpa = AttentionParams.create_attention_params_from_mask("torch", False, 4, mask, host_text_seqlens=[2, 1])
    assert sdpa.cu_seqlens is None and sdpa.seqlens_on_host and sdpa.uniform_seqlen is None
    same = AttentionParams.create_attention_params_from_mask("sdpa", False, 4, mask[:1], host_text_seqlens=[2])
    assert same.cu_seqlens is None and same.uniform_seqlen == 6
    for mode in ("flash", "flash3", "sageattn"):
        p = AttentionParams.create_attention_params_from_mask(mode, False, 4, mask)
        assert p.cu_seqlens.tolist() == [0, 6, 7, 12, 14]
        assert not p.seqlens_on_host


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_sdpa_fold_falls_back_for_per_query_mask(dtype):
    torch.manual_seed(1)
    B, Hkv, g, L, D = 2, 2, 4, 9, 8
    q = torch.randn(B, Hkv * g, L, D, dtype=dtype)
    k = torch.randn(B, Hkv, L, D, dtype=dtype)
    v = torch.randn(B, Hkv, L, D, dtype=dtype)
    per_query = torch.rand(B, 1, L, L) > 0.3
    per_query[..., 0] = True  # every query row keeps at least one key
    for mask in (per_query, torch.rand(B, 1, 1, L) > 0.3, None):
        if mask is not None:
            mask[..., 0] = True
        ref = torch.nn.functional.scaled_dot_product_attention(
            q, k.repeat_interleave(g, dim=1), v.repeat_interleave(g, dim=1), attn_mask=mask
        )
        torch.testing.assert_close(_sdpa(q, k, v, mask, 0.0, True), ref, **_tol(dtype))


def _tiny_dit(seq_pad_multiple):
    cfg = SingleMMDiTConfig(
        features=64,
        tdim=32,
        txtdim=32,
        heads=4,
        kvheads=1,  # GQA 4x, like K2's 48/12
        multiplier=1,
        layers=2,
        patch=2,
        channels=4,
        txtlayers=3,
        txtheads=2,
        txtkvheads=2,
    )
    torch.manual_seed(123)
    model = SingleStreamDiT(cfg, attn_mode="torch", split_attn=False, seq_pad_multiple=seq_pad_multiple)
    with torch.no_grad():
        for p in model.parameters():  # zero-initialised norms/modulations would hide differences
            p.copy_(torch.randn_like(p) * 0.2)
    return model.eval()


@pytest.mark.parametrize("txt_lens", [[5, 11], [7, 7], [9]])
def test_krea2_pad_multiple_does_not_change_outputs(txt_lens):
    B, max_txt, h, w = len(txt_lens), max(txt_lens), 6, 10  # 3*5 = 15 image tokens
    torch.manual_seed(7)
    img = torch.randn(B, (h // 2) * (w // 2), 4 * 2 * 2)
    context = torch.randn(B, max_txt, 3, 32)
    t = torch.rand(B)
    imgpos = torch.zeros(h // 2, w // 2, 3)
    imgpos[..., 1] = torch.arange(h // 2)[:, None]
    imgpos[..., 2] = torch.arange(w // 2)[None, :]
    imgpos = imgpos.reshape(1, -1, 3).repeat(B, 1, 1)
    pos = torch.cat((imgpos, torch.zeros(B, max_txt, 3)), dim=1)
    txtmask = torch.zeros(B, max_txt, dtype=torch.bool)
    for i, n in enumerate(txt_lens):
        txtmask[i, :n] = True
    mask = torch.cat((torch.ones(B, img.shape[1], dtype=torch.bool), txtmask), dim=1)

    outs = {}
    with torch.no_grad():
        for m in (256, 64, 1):
            model = _tiny_dit(m)
            outs[m] = model(img=img, context=context, t=t, pos=pos, mask=mask)
            outs[(m, "host")] = model(img=img, context=context, t=t, pos=pos, mask=mask, txt_seq_lens=txt_lens)
    ref = outs[256]
    assert ref.shape == img.shape
    for key, out in outs.items():
        torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-5, msg=f"{key} differs from pad 256")
