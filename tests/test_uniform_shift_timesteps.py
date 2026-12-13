"""`uniform_shift`: a uniform t draw, then the flow-matching time shift by --discrete_flow_shift.

It differs from `shift`, which applies the same transform to a logit-normal draw and so
almost never samples low noise levels.
"""

import argparse
from types import SimpleNamespace

import torch

from musubi_tuner.training import parser_common
from musubi_tuner.training.trainer_base import DIRECT_TIMESTEP_SAMPLING_METHODS, NetworkTrainer


def _args(method: str, shift: float = 3.0) -> SimpleNamespace:
    return SimpleNamespace(
        timestep_sampling=method,
        discrete_flow_shift=shift,
        sigmoid_scale=1.0,
        min_timestep=None,
        max_timestep=None,
        preserve_distribution_shape=False,
    )


def _sample(method: str, n: int, shift: float = 3.0) -> torch.Tensor:
    torch.manual_seed(0)
    latents = torch.zeros(n, 16, 1, 8, 8)
    return NetworkTrainer().sample_timesteps(_args(method, shift), n, None, latents, torch.device("cpu"))


def test_parser_accepts_uniform_shift():
    parser = argparse.ArgumentParser()
    parser_common._add_timestep_args(parser)
    assert parser.parse_args(["--timestep_sampling", "uniform_shift"]).timestep_sampling == "uniform_shift"
    assert "uniform_shift" in DIRECT_TIMESTEP_SAMPLING_METHODS


def test_uniform_shift_maps_given_uniform_samples_exactly():
    latents = torch.zeros(3, 16, 1, 8, 8)
    t = NetworkTrainer().sample_timesteps(_args("uniform_shift"), 3, [0.0, 0.5, 1.0], latents, torch.device("cpu"))
    # t' = 3t / (1 + 2t): 0 -> 0, 0.5 -> 0.75, 1 -> 1
    assert torch.allclose(t.flatten().float(), torch.tensor([0.0, 0.75, 1.0]), atol=1e-6)


def test_uniform_shift_keeps_low_noise_samples_that_shift_drops():
    n = 200_000
    low_uniform = (_sample("uniform_shift", n) < 0.15).float().mean().item()
    low_logit = (_sample("shift", n) < 0.15).float().mean().item()
    assert abs(low_uniform - 0.15 / 2.7) < 0.005  # t < 0.15 / (3 - 2*0.15) = 0.0556
    assert low_logit < 0.01
