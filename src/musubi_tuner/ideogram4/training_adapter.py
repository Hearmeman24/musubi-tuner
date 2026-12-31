"""Frozen training adapter for Ideogram 4.6 (a CFG-free, 12-step distillation).

LoRAs trained straight on the distilled 4.6 DiT break its distillation ("broken faces and text at 12
steps"). The official trainers instead train over a frozen "training adapter": a LoRA that is on while the
user's LoRA trains, so the user's LoRA learns only the new concept, and that is switched off for sampling
and inference. This module loads such an adapter and hooks it into the DiT's Linear layers.

Supported files:
- ai-toolkit / PEFT: ``diffusion_model.layers.N.attention.qkv.lora_A.weight`` / ``lora_B.weight``
  (``ostris/ideogram_4_training_adapter``; no alpha keys: scale 1)
- kohya: ``lora_unet_layers_N_attention_qkv.lora_down.weight`` / ``lora_up.weight`` / ``alpha``
  (``ShootTheSound/Fizgig-Ideogram-4.6-Training-Adapter``)

Every key in the file must map onto a Linear of the DiT with matching shapes, or loading fails.

The adapter is installed on the raw DiT before the user's LoRA is applied, so the user's LoRA wraps it
("sits on top"). Its weights are buffers of a non-Linear module, so the LoRA network never targets them,
they never get gradients, and they are never part of the saved LoRA. They are registered on the Linear
they adapt, so block swapping moves them with their block.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file

logger = logging.getLogger(__name__)

# The default adapter and its pinned revision (the runner downloads it at pod start)
OSTRIS_ADAPTER_REPO = "ostris/ideogram_4_training_adapter"
OSTRIS_ADAPTER_REVISION = "ca6dbdb1b52fdee52124a8f59060bb175dc61595"
OSTRIS_ADAPTER_FILE = "ideogram46_training_adapter_v1.safetensors"

ADAPTER_ATTR = "ideogram4_training_adapter"

_PEFT_PREFIXES = ("diffusion_model.", "transformer.", "model.diffusion_model.")
_PEFT_RE = re.compile(r"^(?P<module>.+)\.lora_(?P<part>A|B)\.weight$")
_KOHYA_RE = re.compile(r"^lora_unet_(?P<module>.+)\.(?P<part>lora_down\.weight|lora_up\.weight|alpha)$")


class Ideogram4AdapterDelta(nn.Module):
    """``scale * up(down(x))`` for one Linear, from frozen buffers. Deliberately not an ``nn.Linear``."""

    def __init__(self, down: torch.Tensor, up: torch.Tensor, scale: float):
        super().__init__()
        self.register_buffer("down", down.detach().clone(), persistent=False)
        self.register_buffer("up", up.detach().clone(), persistent=False)
        self.scale = float(scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        down = self.down.to(x.dtype)
        up = self.up.to(x.dtype)
        return F.linear(F.linear(x, down), up) * self.scale


@dataclass
class TrainingAdapter:
    """The installed adapter. ``multiplier`` 0 (or ``enabled`` False) gives the plain DiT."""

    path: str
    rank: int
    num_modules: int
    multiplier: float = 1.0
    enabled: bool = True

    def set_enabled(self, enabled: bool) -> None:
        self.enabled = bool(enabled)

    @property
    def active(self) -> bool:
        return self.enabled and self.multiplier != 0.0


def _group_adapter_keys(state_dict: dict[str, torch.Tensor]) -> dict[str, dict[str, torch.Tensor]]:
    """module name in the DiT (``layers.0.attention.qkv``, or a kohya name) -> {down, up, alpha?}."""
    groups: dict[str, dict[str, torch.Tensor]] = {}
    unknown = []
    for key, value in state_dict.items():
        name = key
        for prefix in _PEFT_PREFIXES:
            if name.startswith(prefix):
                name = name[len(prefix) :]
                break
        m = _PEFT_RE.match(name)
        if m:
            part = {"A": "down", "B": "up"}[m["part"]]
            groups.setdefault(("peft", m["module"]), {})[part] = value
            continue
        m = _KOHYA_RE.match(key)
        if m:
            part = {"lora_down.weight": "down", "lora_up.weight": "up", "alpha": "alpha"}[m["part"]]
            groups.setdefault(("kohya", m["module"]), {})[part] = value
            continue
        unknown.append(key)
    if unknown:
        raise ValueError(f"training adapter has {len(unknown)} keys that are not LoRA weights, e.g. {unknown[:3]}")
    return groups


def install_training_adapter(
    model: nn.Module, path: str, multiplier: float = 1.0, *, state_dict: dict[str, torch.Tensor] | None = None
) -> TrainingAdapter:
    """Hook the adapter at ``path`` into ``model``'s Linears. Raises if any key does not match the model."""
    if getattr(model, ADAPTER_ATTR, None) is not None:
        raise RuntimeError("a training adapter is already installed on this DiT")
    sd = load_file(path) if state_dict is None else state_dict
    if not sd:
        raise ValueError(f"{path}: the training adapter is empty")
    groups = _group_adapter_keys(sd)

    linears = {name: module for name, module in model.named_modules() if isinstance(module, nn.Linear)}
    kohya_names = {name.replace(".", "_"): name for name in linears}

    problems = []
    resolved: list[tuple[str, nn.Linear, dict[str, torch.Tensor]]] = []
    for (fmt, raw_name), parts in sorted(groups.items()):
        name = raw_name if fmt == "peft" else kohya_names.get(raw_name)
        linear = linears.get(name) if name is not None else None
        if linear is None:
            problems.append(f"{raw_name}: no Linear of that name in the DiT")
            continue
        if "down" not in parts or "up" not in parts:
            problems.append(f"{raw_name}: needs both the down (A) and up (B) weights, has {sorted(parts)}")
            continue
        down, up = parts["down"], parts["up"]
        if down.ndim != 2 or up.ndim != 2 or down.shape[0] != up.shape[1]:
            problems.append(f"{raw_name}: down {tuple(down.shape)} and up {tuple(up.shape)} are not a LoRA pair")
            continue
        if down.shape[1] != linear.in_features or up.shape[0] != linear.out_features:
            problems.append(
                f"{raw_name}: adapter maps {down.shape[1]}->{up.shape[0]}, the Linear is"
                f" {linear.in_features}->{linear.out_features}"
            )
            continue
        resolved.append((name, linear, parts))
    if problems:
        raise ValueError(
            f"{path}: {len(problems)} training adapter modules do not match this DiT:\n  " + "\n  ".join(problems[:20])
        )

    adapter = TrainingAdapter(
        path=path, rank=int(resolved[0][2]["down"].shape[0]), num_modules=len(resolved), multiplier=float(multiplier)
    )
    for name, linear, parts in resolved:
        rank = parts["down"].shape[0]
        alpha = float(parts["alpha"]) if "alpha" in parts else float(rank)
        delta = Ideogram4AdapterDelta(parts["down"], parts["up"], alpha / rank)
        weight = linear.weight
        delta.to(device=weight.device, dtype=_storage_dtype(weight))
        linear.add_module(ADAPTER_ATTR, delta)
        org_forward = linear.forward

        def forward(x, _org=org_forward, _delta=delta):
            out = _org(x)
            if not adapter.active:
                return out
            return out + (_delta(x) * adapter.multiplier).to(out.dtype)

        linear.forward = forward
    setattr(model, ADAPTER_ATTR, adapter)
    logger.info(
        "Ideogram training adapter %s: %d modules, rank %d, multiplier %s", path, len(resolved), adapter.rank, adapter.multiplier
    )
    return adapter


def _storage_dtype(weight: torch.Tensor) -> torch.dtype:
    # fp8 base weights: keep the adapter in bf16
    return weight.dtype if weight.dtype in (torch.float32, torch.float16, torch.bfloat16) else torch.bfloat16


def get_training_adapter(model: nn.Module) -> TrainingAdapter | None:
    model = getattr(model, "module", model)
    model = getattr(model, "_orig_mod", model)
    return getattr(model, ADAPTER_ATTR, None)
