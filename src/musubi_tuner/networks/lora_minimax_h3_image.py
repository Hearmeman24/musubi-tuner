# LoRA module for MiniMax-H3-Image
#
# Trains the same four Linears per block as networks.lora_minimax_h3. Checkpoints are saved in AI-Toolkit's layout
# (`diffusion_model.blocks.N.attn.qkv_proj.lora_{A,B}.weight`, without alpha), which ComfyUI and vLLM-Omni load by module
# name. Both that layout and Musubi's own can be loaded.

import os
from typing import Dict, List, Optional

import torch
import torch.nn as nn

import musubi_tuner.networks.lora as lora
from musubi_tuner.networks.lora_minimax_h3 import _DEFAULT_EXCLUDE_PATTERN, _pattern_list, convert_lora_state_dict

MINIMAX_H3_IMAGE_TARGET_REPLACE_MODULES = ["H3ImageBlock"]
PREFIX = "lora_unet"


class H3ImageLoRANetwork(lora.LoRANetwork):
    def __init__(self, target_replace_modules, prefix, text_encoders, unet, *args, **kwargs):
        super().__init__(target_replace_modules, prefix, text_encoders, unet, *args, **kwargs)
        # lora_name -> dotted module name, for saving
        self._module_names = {f"{PREFIX}.{name}".replace(".", "_"): name for name, _ in unet.named_modules()}

    def export_state_dict(self, dtype: Optional[torch.dtype] = None) -> Dict[str, torch.Tensor]:
        """AI-Toolkit's layout. It has no alpha, so alpha / rank is folded into lora_B."""
        out = {}
        for module in self.unet_loras:
            name = f"diffusion_model.{self._module_names[module.lora_name]}"
            save_dtype = dtype or module.lora_up.weight.dtype
            out[f"{name}.lora_A.weight"] = module.lora_down.weight.detach().cpu().to(save_dtype).clone()
            out[f"{name}.lora_B.weight"] = (module.lora_up.weight.detach().cpu().float() * module.scale).to(save_dtype)
        return out

    def save_weights(self, file, dtype, metadata):
        if os.path.splitext(file)[1] != ".safetensors":
            raise ValueError(f"MiniMax-H3-Image LoRAs are saved as .safetensors only, got {file}")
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

        weights_sd = convert_lora_state_dict(load_file(file))
        for module in self.unet_loras:
            up_key, alpha_key = f"{module.lora_name}.lora_up.weight", f"{module.lora_name}.alpha"
            if up_key not in weights_sd or alpha_key not in weights_sd:
                continue  # reported by the strict load
            # The forward uses this network's alpha / rank, so bring the file's own scale into the weight.
            up = weights_sd[up_key]
            weights_sd[up_key] = up.float() * (float(weights_sd[alpha_key]) / up.shape[1] / module.scale)
            weights_sd[alpha_key] = module.alpha.detach().clone()
        return self.load_state_dict(weights_sd, strict=True)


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
    kwargs["exclude_patterns"] = _pattern_list(kwargs.get("exclude_patterns")) + [_DEFAULT_EXCLUDE_PATTERN]
    network = lora.create_network(
        MINIMAX_H3_IMAGE_TARGET_REPLACE_MODULES,
        PREFIX,
        multiplier,
        network_dim,
        network_alpha,
        vae,
        text_encoders,
        unet,
        neuron_dropout=neuron_dropout,
        network_class=H3ImageLoRANetwork,
        **kwargs,
    )
    if not network.unet_loras:
        raise RuntimeError("MiniMax-H3-Image LoRA found zero target modules; check the include and exclude patterns")
    return network


def create_arch_network_from_weights(
    multiplier: float,
    weights_sd: Dict[str, torch.Tensor],
    text_encoders: Optional[List[nn.Module]] = None,
    unet: Optional[nn.Module] = None,
    for_inference: bool = False,
    **kwargs,
) -> lora.LoRANetwork:
    # Search every Linear: the weights decide the coverage, and the training adapter also has token_refiner modules
    return lora.create_network_from_weights(
        None,
        multiplier,
        convert_lora_state_dict(weights_sd),
        text_encoders,
        unet,
        for_inference,
        network_class=H3ImageLoRANetwork,
        **kwargs,
    )
