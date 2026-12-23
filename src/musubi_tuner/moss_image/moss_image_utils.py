"""Loading, prompt encoding and text caches for MOSS-Image."""

import logging
import os
import re
from collections.abc import Mapping, Sequence
from typing import Union

import torch
from accelerate import init_empty_weights
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import Qwen2Tokenizer, Qwen3_5TextConfig, Qwen3_5TextModel

from musubi_tuner.flux_2.flux2_models import AutoEncoder, AutoEncoderParams
from musubi_tuner.ideogram4.ideogram4_autoencoder import convert_diffusers_state_dict
from musubi_tuner.moss_image.moss_image_model import MossImageConfig, MossImageTransformer
from musubi_tuner.utils.safetensors_utils import load_split_weights

logger = logging.getLogger(__name__)

TOKENIZER_REPO = "OpenMOSS-Team/MOSS-Image-Base"
TOKENIZER_SUBFOLDER = "tokenizer"
MAX_TEXT_TOKENS = 4096
UNCOND_CACHE_KEY = "moss_text_features"
UNCOND_CACHE_FORMAT = "moss_image_uncond_v1"

# text_config of Qwen/Qwen3.5-9B, so that no config is fetched from the Hub
QWEN3_5_9B_TEXT_CONFIG = {
    "attention_bias": False,
    "attention_dropout": 0.0,
    "head_dim": 256,
    "hidden_act": "silu",
    "hidden_size": 4096,
    "intermediate_size": 12288,
    "layer_types": (["linear_attention"] * 3 + ["full_attention"]) * 8,
    "linear_conv_kernel_dim": 4,
    "linear_key_head_dim": 128,
    "linear_num_key_heads": 16,
    "linear_num_value_heads": 32,
    "linear_value_head_dim": 128,
    "max_position_embeddings": 262144,
    "num_attention_heads": 16,
    "num_hidden_layers": 32,
    "num_key_value_heads": 4,
    "rms_norm_eps": 1e-06,
    "rope_parameters": {
        "mrope_interleaved": True,
        "mrope_section": [11, 11, 10],
        "partial_rotary_factor": 0.25,
        "rope_theta": 10000000,
        "rope_type": "default",
    },
    "tie_word_embeddings": False,
    "vocab_size": 248320,
}

_TE_PREFIXES = ("model.language_model.", "language_model.", "model.")
_TE_DROPPED = ("lm_head.", "mtp.", "model.visual.", "visual.")
_SPLIT_Q = re.compile(r"(layers\.\d+\.proj)\.q\.weight")


# region DiT


def normalize_dit_state_dict(state_dict: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Drop the derived RoPE table and fuse split q/k/v into ``proj.qkv`` (rows q, k, v)."""
    out = {k: v for k, v in state_dict.items() if k != "rope.bands"}
    for key in list(out):
        match = _SPLIT_Q.fullmatch(key)
        if match is None:
            continue
        base = match.group(1)
        parts = [f"{base}.{name}.weight" for name in ("q", "k", "v")]
        missing = [p for p in parts if p not in out]
        if missing:
            raise ValueError(f"MOSS-Image checkpoint has {key} but not {missing}")
        out[f"{base}.qkv.weight"] = torch.cat([out.pop(p) for p in parts], dim=0)
    return out


def config_from_state_dict(state_dict: Mapping[str, torch.Tensor]) -> MossImageConfig:
    """Read the sizes from a normalized state dict."""
    try:
        latent_weight = state_dict["video_embedder.weight"]
        dim, latent_channels = latent_weight.shape
        return MossImageConfig(
            dim=dim,
            ffn_dim=state_dict["text_embedder.blocks.0.ffn_up.weight"].shape[0],
            num_heads=dim // state_dict["layers.0.q_norm.weight"].shape[0],
            num_layers=sum(1 for k in state_dict if re.fullmatch(r"layers\.\d+\.norm1\.weight", k)),
            text_dim=state_dict["text_embedder.proj.weight"].shape[1],
            freq_dim=state_dict["time_embedding.0.weight"].shape[1],
            latent_channels=latent_channels,
        )
    except KeyError as e:
        raise ValueError(f"not a MOSS-Image DiT checkpoint: {e} is missing") from e


def load_transformer(
    path: str,
    *,
    device: Union[str, torch.device],
    dtype: torch.dtype,
    attn_mode: str = "torch",
    split_attn: bool = False,
    disable_mmap: bool = False,
) -> MossImageTransformer:
    logger.info(f"Loading MOSS-Image DiT from {path}, device={device}, dtype={dtype}")
    state_dict = load_split_weights(path, device=device, disable_mmap=disable_mmap, dtype=dtype)
    quantized = [k for k in state_dict if k.endswith((".comfy_quant", ".scale_weight", ".weight_scale"))]
    if quantized:
        raise ValueError(f"{path} is quantized (for example {quantized[0]}); use the bf16 MOSS-Image weights")
    state_dict = normalize_dit_state_dict(state_dict)
    with init_empty_weights():
        model = MossImageTransformer(config_from_state_dict(state_dict), attn_mode=attn_mode, split_attn=split_attn)
    model.load_state_dict(state_dict, strict=True, assign=True)
    return model.eval()


# endregion
# region VAE


def load_vae(path: str, *, device: Union[str, torch.device], dtype: torch.dtype, disable_mmap: bool = False) -> AutoEncoder:
    """The FLUX.2 autoencoder: encode() returns 2x2 packed, BatchNorm normalized (B, 128, H/16, W/16) latents,
    which is the latent space MOSS-Image was trained in."""
    logger.info(f"Loading FLUX.2 VAE from {path}, device={device}, dtype={dtype}")
    state_dict = load_split_weights(path, device="cpu", disable_mmap=disable_mmap)
    if any(k.startswith("encoder.down_blocks.") for k in state_dict):
        state_dict = convert_diffusers_state_dict(state_dict)
    with init_empty_weights():
        vae = AutoEncoder(AutoEncoderParams())
    vae.load_state_dict(state_dict, strict=True, assign=True)
    return vae.to(device=device, dtype=dtype).eval().requires_grad_(False)


# endregion
# region text encoder


def load_tokenizer(repo_or_dir: str = TOKENIZER_REPO, subfolder: str = TOKENIZER_SUBFOLDER) -> Qwen2Tokenizer:
    # Qwen2Tokenizer rather than AutoTokenizer: the latter also looks for a config.json the folder does not have
    tokenizer = Qwen2Tokenizer.from_pretrained(repo_or_dir, subfolder=subfolder)
    # with an empty cache and no network, transformers can return a nearly empty tokenizer instead of raising
    if tokenizer.chat_template is None or len(tokenizer) < 1000:
        raise ValueError(f"incomplete MOSS-Image tokenizer in {repo_or_dir}/{subfolder}: {len(tokenizer)} tokens")
    return tokenizer


def convert_text_encoder_state_dict(state_dict: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Keep the language model only, with the key names of ``Qwen3_5TextModel``."""
    out = {}
    for key, value in state_dict.items():
        if key.startswith(_TE_DROPPED):
            continue
        prefix = next((p for p in _TE_PREFIXES if key.startswith(p)), "")
        out[key[len(prefix) :]] = value
    return out


def load_text_encoder(
    path: str,
    *,
    device: Union[str, torch.device],
    dtype: torch.dtype = torch.bfloat16,
    disable_mmap: bool = False,
    config: Union[Mapping, None] = None,
) -> Qwen3_5TextModel:
    logger.info(f"Loading Qwen3.5 text encoder from {path}, device={device}, dtype={dtype}")
    state_dict = load_split_weights(path, device=device, disable_mmap=disable_mmap, dtype=dtype)
    state_dict = convert_text_encoder_state_dict(state_dict)
    with init_empty_weights():
        model = Qwen3_5TextModel(Qwen3_5TextConfig(**(QWEN3_5_9B_TEXT_CONFIG if config is None else config)))
    model.load_state_dict(state_dict, strict=True, assign=True)
    # Move only, never cast: the rotary inv_freq buffers are not in the file and must stay in fp32
    return model.to(device).eval().requires_grad_(False)


def format_prompt(tokenizer, prompt: str) -> str:
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True, enable_thinking=True
    )


@torch.no_grad()
def encode_prompt(tokenizer, text_encoder, prompt: str, max_tokens: int = MAX_TEXT_TOKENS) -> torch.Tensor:
    """One prompt -> (tokens, 4096) final-normed hidden states.

    One unpadded forward per prompt: padding would leak into the linear-attention layers of Qwen3.5.
    """
    input_ids = tokenizer(format_prompt(tokenizer, prompt), return_tensors="pt")["input_ids"]
    if input_ids.shape[1] > max_tokens:
        logger.warning(f"prompt has {input_ids.shape[1]} tokens; only the first {max_tokens} are used: {prompt[:80]!r}...")
        input_ids = input_ids[:, :max_tokens]
    output = text_encoder(input_ids=input_ids.to(text_encoder.device), use_cache=False)
    return output.last_hidden_state[0]


# endregion
# region text features


def save_uncond_cache(path: str, features: torch.Tensor) -> None:
    if features.ndim != 2:
        raise ValueError(f"expected blank-prompt features as (tokens, dim), got {tuple(features.shape)}")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    save_file(
        {UNCOND_CACHE_KEY: features.detach().cpu().contiguous()}, path, metadata={"cache_format": UNCOND_CACHE_FORMAT, "prompt": ""}
    )


def load_uncond_cache(path: str) -> torch.Tensor:
    with safe_open(path, framework="pt", device="cpu") as f:
        cache_format = (f.metadata() or {}).get("cache_format")
        if cache_format != UNCOND_CACHE_FORMAT:
            raise ValueError(f"{path}: cache_format must be {UNCOND_CACHE_FORMAT!r}, got {cache_format!r}")
        features = f.get_tensor(UNCOND_CACHE_KEY)
    if features.ndim != 2 or features.shape[0] < 1:
        raise ValueError(f"{path}: blank-prompt features must be (tokens >= 1, dim), got {tuple(features.shape)}")
    return features


def pad_text_features(
    features: Sequence[torch.Tensor], *, device: torch.device, dtype: torch.dtype, multiple: int = 1
) -> tuple[torch.Tensor, list[int]]:
    """Per-sample (tokens, dim) features -> right-padded (B, S, dim) and the true lengths as Python ints.

    S is the longest length rounded up to ``multiple``; under torch.compile that keeps the number of shapes small.
    """
    if multiple < 1:
        raise ValueError(f"multiple must be >= 1, got {multiple}")
    lengths = [int(f.shape[0]) for f in features]
    padded_length = -(-max(lengths) // multiple) * multiple
    padded = torch.zeros(len(features), padded_length, features[0].shape[-1], device=device, dtype=dtype)
    for row, (item, length) in enumerate(zip(features, lengths)):
        padded[row, :length] = item.to(device, dtype, non_blocking=True)
    return padded, lengths


def drop_captions(features: Sequence[torch.Tensor], uncond: torch.Tensor, rate: float) -> list[torch.Tensor]:
    """Replace each sample's caption by the blank prompt with probability ``rate``, independently per sample."""
    draws = torch.rand(len(features)).tolist()
    return [uncond if draw < rate else item for item, draw in zip(features, draws)]


# endregion
