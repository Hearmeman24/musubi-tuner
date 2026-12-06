import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from musubi_tuner.hv_train_network import setup_parser_common
from musubi_tuner.minimax_h3.model import MiniMaxH3Config, MiniMaxH3Model
from musubi_tuner.minimax_h3.packing import H3VideoGeometry, build_h3_layout
from musubi_tuner.minimax_h3_train_network import MiniMaxH3NetworkTrainer, minimax_h3_setup_parser

NUM_LAYERS = 3


def _model(seed: int = 0) -> MiniMaxH3Model:
    torch.manual_seed(seed)
    config = MiniMaxH3Config(
        hidden_size=16,
        num_layers=NUM_LAYERS,
        token_refiner_num_layers=1,
        num_attention_heads=2,
        attention_head_dim=8,
        ffn_hidden_size=24,
        text_dim=12,
        timestep_input_dim=4,
        time_embed_hidden_size=16,
        time_embed_dim=8,
        rope_inv_freq_len=1,
    )
    model = MiniMaxH3Model(config, dtype=torch.float32)
    with torch.no_grad():
        model.rope.inv_freq.fill_(1.0)
    return model.train()


def _inputs(seed: int = 1) -> dict:
    generator = torch.Generator().manual_seed(seed)
    return {
        "video_latents": torch.randn(1, 24, 2, 4, 4, generator=generator),
        "audio_latents": torch.randn(1, 32, 2, 8, generator=generator),
        "text_hidden_states": torch.randn(1, 3, 12, generator=generator),
        "text_token_tags": torch.tensor([[1, 0, 1]], dtype=torch.int64),
        "layout": build_h3_layout(task="t2va", text_length=3, target_video=H3VideoGeometry(2, 4, 4), target_audio_frames=8),
        "model_t_video": torch.full((1,), 0.25),
        "model_t_audio": torch.full((1,), 0.75),
    }


def _loss_and_grads(model: MiniMaxH3Model) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    output = model(**_inputs())
    loss = output.video.square().mean() + output.audio.square().mean()
    loss.backward()
    grads = {name: param.grad.detach().clone() for name, param in model.named_parameters() if param.grad is not None}
    return loss.detach(), grads


def _count_checkpoint_calls(monkeypatch) -> list[int]:
    calls = []
    original = torch.utils.checkpoint.checkpoint

    def counting(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(torch.utils.checkpoint, "checkpoint", counting)
    return calls


def test_default_checkpoints_every_block(monkeypatch):
    calls = _count_checkpoint_calls(monkeypatch)
    model = _model()
    model.enable_gradient_checkpointing()

    assert model.no_checkpoint_blocks == 0
    _loss_and_grads(model)
    assert len(calls) == NUM_LAYERS


@pytest.mark.parametrize("skipped", [1, 2, NUM_LAYERS])
def test_first_blocks_skip_checkpointing(monkeypatch, skipped):
    calls = _count_checkpoint_calls(monkeypatch)
    model = _model()
    model.enable_gradient_checkpointing()
    model.set_no_checkpoint_blocks(skipped)

    _loss_and_grads(model)
    assert len(calls) == NUM_LAYERS - skipped


def test_setting_is_inert_without_gradient_checkpointing(monkeypatch):
    calls = _count_checkpoint_calls(monkeypatch)
    model = _model()
    model.set_no_checkpoint_blocks(1)

    _loss_and_grads(model)
    assert calls == []


@pytest.mark.parametrize("value", [-1, NUM_LAYERS + 1])
def test_out_of_range_block_count_is_rejected(value):
    with pytest.raises(ValueError, match="no_checkpoint_blocks"):
        _model().set_no_checkpoint_blocks(value)


def test_loss_and_gradients_match_full_checkpointing_and_none():
    reference_loss, reference_grads = _loss_and_grads(_model())  # no checkpointing at all

    for skipped in range(NUM_LAYERS + 1):
        model = _model()
        model.enable_gradient_checkpointing()
        model.set_no_checkpoint_blocks(skipped)
        loss, grads = _loss_and_grads(model)

        assert torch.equal(loss, reference_loss), skipped
        assert grads.keys() == reference_grads.keys()
        for name, grad in grads.items():
            assert torch.equal(grad, reference_grads[name]), (skipped, name)


def _args(**overrides) -> SimpleNamespace:
    parser = minimax_h3_setup_parser(setup_parser_common())
    defaults = {
        action.dest: action.default
        for action in parser._actions
        if action.dest != "help" and action.default is not argparse.SUPPRESS
    }
    defaults.update(parser._defaults)
    defaults.update(task="t2va")
    return SimpleNamespace(**(defaults | overrides))


def test_parser_default_leaves_every_block_checkpointed():
    parser = minimax_h3_setup_parser(argparse.ArgumentParser())

    assert parser.parse_args(["--task", "t2va"]).h3_no_ckpt_blocks == 0
    assert parser.parse_args(["--task", "t2va", "--h3_no_ckpt_blocks", "36"]).h3_no_ckpt_blocks == 36


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"h3_no_ckpt_blocks": -1, "gradient_checkpointing": True}, ">= 0"),
        ({"h3_no_ckpt_blocks": 4, "gradient_checkpointing": False}, "--gradient_checkpointing"),
    ],
)
def test_trainer_rejects_unusable_values(overrides, message):
    with pytest.raises(ValueError, match=message):
        MiniMaxH3NetworkTrainer().handle_model_specific_args(_args(**overrides))


def test_trainer_applies_the_value_once_the_transformer_is_loaded():
    trainer = MiniMaxH3NetworkTrainer()
    args = _args(h3_no_ckpt_blocks=2, gradient_checkpointing=True)
    trainer.handle_model_specific_args(args)
    model = _model()

    trainer.on_transformer_loaded(args, SimpleNamespace(device=torch.device("cpu")), model)

    assert model.no_checkpoint_blocks == 2
