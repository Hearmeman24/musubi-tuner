"""EMA of the trained LoRA weights (Ideogram 4.6 official recipe: decay 0.999).

The shadow copy is fp32 and lives on the parameters' device. The decay warms up like diffusers'
EMAModel (``min(decay, (1 + n) / (10 + n))`` after n updates), so a short run is not dominated by
the zero-initialised start. While attached, ``save_weights`` on the network writes the EMA weights
and then puts the live weights back, so every checkpoint holds the EMA.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn as nn


@dataclass
class LoraEma:
    decay: float
    params: dict[str, nn.Parameter]
    shadow: dict[str, torch.Tensor]
    updates: int = 0
    _org_save_weights: object = field(default=None, repr=False)

    @classmethod
    def attach(cls, network: nn.Module, decay: float) -> "LoraEma":
        if not 0.0 < decay < 1.0:
            raise ValueError(f"EMA decay must be in (0, 1), got {decay}")
        params = {name: p for name, p in network.named_parameters() if p.requires_grad}
        if not params:
            raise ValueError("LoRA EMA found no trainable parameters")
        shadow = {name: p.detach().to(torch.float32).clone() for name, p in params.items()}
        ema = cls(decay=decay, params=params, shadow=shadow)
        ema._org_save_weights = network.save_weights

        def save_weights(file, dtype, metadata):
            with ema.swapped_in():
                return ema._org_save_weights(file, dtype, metadata)

        network.save_weights = save_weights
        return ema

    def current_decay(self) -> float:
        return min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))

    @torch.no_grad()
    def update(self) -> None:
        decay = self.current_decay()
        for name, p in self.params.items():
            self.shadow[name].lerp_(p.detach().to(torch.float32), 1.0 - decay)
        self.updates += 1

    def swapped_in(self):
        return _SwapIn(self)


class _SwapIn:
    def __init__(self, ema: LoraEma):
        self.ema = ema
        self.live: dict[str, torch.Tensor] = {}

    @torch.no_grad()
    def __enter__(self):
        for name, p in self.ema.params.items():
            self.live[name] = p.detach().clone()
            p.copy_(self.ema.shadow[name].to(p.dtype))
        return self

    @torch.no_grad()
    def __exit__(self, *exc):
        for name, p in self.ema.params.items():
            p.copy_(self.live[name])
        self.live.clear()
        return False
