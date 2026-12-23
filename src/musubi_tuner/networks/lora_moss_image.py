# LoRA module for MOSS-Image
#
# Checkpoints are saved in AI-Toolkit's layout, which ComfyUI and other loaders address by module name:
# `diffusion_model.layers.N.proj.{q,k,v,o,ffn_up_gate,ffn_down}.lora_{A,B}.weight`, without alpha. The DiT fuses
# q/k/v into one projection, so the trained `qkv` LoRA is split on save (rows of lora_B, a copy of lora_A each).
# Both that layout and Musubi's own (`lora_unet_layers_N_proj_qkv.lora_down.weight`) can be loaded.
# The split and fuse rules follow AI-Toolkit (https://github.com/ostris/ai-toolkit, MIT, see
# ../moss_image/LICENSE.ai-toolkit).

import ast
import logging
import os
import re
from typing import Dict, List, Optional

import torch
import torch.nn as nn

import musubi_tuner.networks.lora as lora

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


# The main blocks only: AI-Toolkit trains the Linear layers under `layers.` and nothing else (the embedders, text
# refiner, shared modulation and output head stay frozen).
MOSS_IMAGE_TARGET_REPLACE_MODULES = ["MossImageBlock"]

# The recommended CFG runs its negative branch without block 22. AI-Toolkit's MOSS-Image presets keep the LoRA off
# that block, so that the contrast stays the base model's. `include_patterns` can bring it back.
DEFAULT_EXCLUDE_PATTERN = r"layers\.22\..*"

PREFIX = "lora_unet"
_MODULE = re.compile(r"(?:diffusion_model|transformer)\.(layers\.\d+\.proj)\.(q|k|v|qkv|o|ffn_up_gate|ffn_down)")
_SUFFIXES = {
    "lora_A.weight": "lora_down.weight",
    "lora_B.weight": "lora_up.weight",
    "lora_down.weight": "lora_down.weight",
    "lora_up.weight": "lora_up.weight",
    "alpha": "alpha",
}


def _lora_name(module_name: str) -> str:
    return f"{PREFIX}.{module_name}".replace(".", "_")


def _fuse_qkv(parts: Dict[str, Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    """Separate q, k, v LoRAs -> one LoRA on the fused projection."""
    downs = [parts[p]["lora_down.weight"] for p in "qkv"]
    ups = [parts[p]["lora_up.weight"] for p in "qkv"]
    alphas = [float(parts[p]["alpha"]) for p in "qkv"]
    if alphas.count(alphas[0]) == 3 and all(torch.equal(downs[0], d) for d in downs[1:]):
        return {"lora_down.weight": downs[0], "lora_up.weight": torch.cat(ups, dim=0), "alpha": torch.tensor(alphas[0])}
    # trained separately: the exact block form, with each part's scale folded in
    ups = [up * (alpha / up.shape[1]) for up, alpha in zip(ups, alphas)]
    down = torch.cat(downs, dim=0)
    return {"lora_down.weight": down, "lora_up.weight": torch.block_diag(*ups), "alpha": torch.tensor(float(down.shape[0]))}


def to_musubi_state_dict(weights_sd: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Musubi's or AI-Toolkit's layout -> Musubi's, with an alpha for every module (missing = rank, no scaling)."""
    if all(key.startswith(PREFIX + "_") for key in weights_sd):
        modules: Dict[str, Dict[str, torch.Tensor]] = {}
        for key, value in weights_sd.items():
            name, _, suffix = key.partition(".")
            modules.setdefault(name, {})[suffix] = value
    else:
        named: Dict[str, Dict[str, Dict[str, torch.Tensor]]] = {}
        unknown = []
        for key, value in weights_sd.items():
            suffix = next((s for s in _SUFFIXES if key.endswith("." + s)), None)
            match = _MODULE.fullmatch(key[: -len(suffix) - 1]) if suffix is not None else None
            if match is None:
                unknown.append(key)
                continue
            named.setdefault(match.group(1), {}).setdefault(match.group(2), {})[_SUFFIXES[suffix]] = value
        if unknown:
            raise ValueError(f"not a MOSS-Image LoRA in AI-Toolkit's or Musubi's layout: {len(unknown)} keys, e.g. {unknown[:3]}")

        modules = {}
        for block, parts in named.items():
            for name, tensors in parts.items():
                _require_pair(f"{block}.{name}", tensors)
            split = [p for p in "qkv" if p in parts]
            if split and len(split) != 3:
                raise ValueError(f"{block}: the LoRA has {split} but needs all of q, k and v to load into the fused projection")
            if split:
                parts["qkv"] = _fuse_qkv(parts)
            for name, tensors in parts.items():
                if name not in ("q", "k", "v"):
                    modules[_lora_name(f"{block}.{name}")] = tensors

    out = {}
    for name, tensors in modules.items():
        _require_pair(name, tensors)
        out.update({f"{name}.{suffix}": value for suffix, value in tensors.items()})
    return out


def _require_pair(name: str, tensors: Dict[str, torch.Tensor]) -> None:
    if "lora_down.weight" not in tensors or "lora_up.weight" not in tensors:
        raise ValueError(f"{name}: expected a down and an up weight, got {sorted(tensors)}")
    tensors.setdefault("alpha", torch.tensor(float(tensors["lora_down.weight"].shape[0])))


class MossImageLoRANetwork(lora.LoRANetwork):
    def __init__(self, target_replace_modules, prefix, text_encoders, unet, *args, **kwargs):
        super().__init__(target_replace_modules, prefix, text_encoders, unet, *args, **kwargs)
        # lora_name -> dotted module name, for saving
        self._module_names = {_lora_name(name): name for name, _ in unet.named_modules()}

    def export_state_dict(self, dtype: Optional[torch.dtype] = None) -> Dict[str, torch.Tensor]:
        """AI-Toolkit's layout. It has no alpha, so alpha / rank is folded into lora_B."""
        out = {}
        for module in self.unet_loras:
            name = f"diffusion_model.{self._module_names[module.lora_name]}"
            save_dtype = dtype or module.lora_up.weight.dtype
            down = module.lora_down.weight.detach().cpu().to(save_dtype)
            up = (module.lora_up.weight.detach().cpu().float() * module.scale).to(save_dtype)
            if name.endswith(".proj.qkv"):
                base = name[: -len("qkv")]
                for part, part_up in zip("qkv", up.chunk(3, dim=0)):
                    out[f"{base}{part}.lora_A.weight"] = down.clone()
                    out[f"{base}{part}.lora_B.weight"] = part_up.clone()
            else:
                out[f"{name}.lora_A.weight"] = down.clone()
                out[f"{name}.lora_B.weight"] = up.contiguous()
        return out

    def save_weights(self, file, dtype, metadata):
        if os.path.splitext(file)[1] != ".safetensors":
            raise ValueError(f"MOSS-Image LoRAs are saved as .safetensors only, got {file}")
        from safetensors.torch import save_file

        from musubi_tuner.utils import model_utils

        state_dict = self.export_state_dict(dtype)
        metadata = {} if metadata is None else metadata
        metadata["sshs_model_hash"], metadata["sshs_legacy_hash"] = model_utils.precalculate_safetensors_hashes(
            state_dict, metadata
        )
        save_file(state_dict, file, metadata)

    def load_weights(self, file):
        from safetensors.torch import load_file

        weights_sd = to_musubi_state_dict(load_file(file))
        modules = {module.lora_name: module for module in self.unet_loras}
        names = {key.partition(".")[0] for key in weights_sd}
        if names != modules.keys():
            raise ValueError(
                f"{file} does not cover the same modules as this network: "
                f"only in the file {sorted(names - modules.keys())[:3]}, only in the network {sorted(modules.keys() - names)[:3]}"
            )
        for name, module in modules.items():
            up_key, alpha_key = f"{name}.lora_up.weight", f"{name}.alpha"
            up = weights_sd[up_key]
            if up.shape[1] != module.lora_dim:
                raise ValueError(
                    f"{file}: {name} has rank {up.shape[1]}, but this network has rank {module.lora_dim}; "
                    "set --network_dim to match or use --dim_from_weights"
                )
            # The forward uses this network's alpha / rank, so bring the file's own scale into the weight.
            file_scale = float(weights_sd[alpha_key]) / up.shape[1]
            if file_scale != module.scale:
                weights_sd[up_key] = up.float() * (file_scale / module.scale)
            weights_sd[alpha_key] = module.alpha.detach().clone()
        return self.load_state_dict(weights_sd, strict=True)

    def merge_to(self, text_encoders, unet, weights_sd, dtype=None, device=None, non_blocking=False):
        super().merge_to(text_encoders, unet, to_musubi_state_dict(weights_sd), dtype, device, non_blocking)


def create_arch_network(
    multiplier: float,
    network_dim: Optional[int],
    network_alpha: Optional[float],
    vae: nn.Module,
    text_encoders: List[nn.Module],
    unet: nn.Module,
    neuron_dropout: Optional[float] = None,
    **kwargs,
):
    exclude_patterns = kwargs.get("exclude_patterns", None)
    exclude_patterns = [] if exclude_patterns is None else list(ast.literal_eval(exclude_patterns))
    exclude_patterns.append(DEFAULT_EXCLUDE_PATTERN)
    kwargs["exclude_patterns"] = exclude_patterns

    network = lora.create_network(
        MOSS_IMAGE_TARGET_REPLACE_MODULES,
        PREFIX,
        multiplier,
        network_dim,
        network_alpha,
        vae,
        text_encoders,
        unet,
        neuron_dropout=neuron_dropout,
        network_class=MossImageLoRANetwork,
        **kwargs,
    )
    if len(network.unet_loras) == 0:
        raise RuntimeError("MOSS-Image LoRA found zero target modules. Check the include and exclude patterns.")
    return network


def create_arch_network_from_weights(
    multiplier: float,
    weights_sd: Dict[str, torch.Tensor],
    text_encoders: Optional[List[nn.Module]] = None,
    unet: Optional[nn.Module] = None,
    for_inference: bool = False,
    **kwargs,
) -> lora.LoRANetwork:
    return lora.create_network_from_weights(
        MOSS_IMAGE_TARGET_REPLACE_MODULES,
        multiplier,
        to_musubi_state_dict(weights_sd),
        text_encoders,
        unet,
        for_inference,
        network_class=MossImageLoRANetwork,
        **kwargs,
    )
