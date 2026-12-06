import json
import os
import socket
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.multiprocessing as mp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from musubi_tuner.training.trainer_base import seed_torch_per_process

SEED = 42
ITEMS = 8
EPOCHS = 2


def test_single_process_rng_is_untouched():
    torch.manual_seed(SEED)
    expected = torch.randn(4)

    torch.manual_seed(SEED)
    seed_torch_per_process(SEED, SimpleNamespace(num_processes=1, process_index=0))
    assert torch.equal(torch.randn(4), expected)


def test_each_process_gets_its_own_stream():
    draws = []
    for index in range(3):
        torch.manual_seed(SEED)
        seed_torch_per_process(SEED, SimpleNamespace(num_processes=3, process_index=index))
        draws.append(torch.randn(4))
    torch.manual_seed(SEED + 1)
    assert torch.equal(draws[1], torch.randn(4))
    assert not torch.equal(draws[0], draws[1]) and not torch.equal(draws[1], draws[2])


def _worker(rank: int, world_size: int, port: int, out_dir: str, per_process_seed: bool) -> None:
    # mirrors the trainer: set_seed for every process, prepare the shuffled loader, then draw
    # noise and a timestep per step from the global torch RNG
    os.environ.update(
        RANK=str(rank),
        LOCAL_RANK=str(rank),
        WORLD_SIZE=str(world_size),
        LOCAL_WORLD_SIZE=str(world_size),
        MASTER_ADDR="127.0.0.1",
        MASTER_PORT=str(port),
    )
    from accelerate import Accelerator
    from accelerate.utils import set_seed

    set_seed(SEED)
    accelerator = Accelerator(cpu=True)
    loader = torch.utils.data.DataLoader(list(range(ITEMS)), batch_size=1, shuffle=True)
    loader = accelerator.prepare(loader)
    if per_process_seed:
        seed_torch_per_process(SEED, accelerator)

    epochs = []
    for _ in range(EPOCHS):
        items, noise, timesteps = [], [], []
        for batch in loader:
            items.append(int(batch[0]))
            noise.append(torch.randn(4).tolist())
            timesteps.append(torch.rand(1).item())
        epochs.append({"items": items, "noise": noise, "timesteps": timesteps})
    Path(out_dir, f"rank{rank}.json").write_text(json.dumps(epochs))
    torch.distributed.barrier()  # accelerate's own barrier passes a device id that gloo on macOS rejects
    torch.distributed.destroy_process_group()


def _run(tmp_path: Path, per_process_seed: bool, world_size: int = 2) -> list[list[dict]]:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    mp.start_processes(_worker, args=(world_size, port, str(tmp_path), per_process_seed), nprocs=world_size, start_method="spawn")
    return [json.loads((tmp_path / f"rank{rank}.json").read_text()) for rank in range(world_size)]


@pytest.mark.skipif(not torch.distributed.is_available(), reason="needs torch.distributed")
def test_without_the_fix_every_process_draws_the_same_noise(tmp_path):
    rank0, rank1 = _run(tmp_path, per_process_seed=False)

    for epoch0, epoch1 in zip(rank0, rank1):
        assert epoch0["noise"] == epoch1["noise"]
        assert epoch0["timesteps"] == epoch1["timesteps"]


@pytest.mark.skipif(not torch.distributed.is_available(), reason="needs torch.distributed")
def test_processes_draw_different_noise_and_still_split_the_items(tmp_path):
    rank0, rank1 = _run(tmp_path, per_process_seed=True)

    for epoch0, epoch1 in zip(rank0, rank1):
        # each item is seen exactly once per epoch, split across the two processes
        assert sorted(epoch0["items"] + epoch1["items"]) == list(range(ITEMS))
        assert len(epoch0["items"]) == len(epoch1["items"]) == ITEMS // 2
        for noise0, noise1 in zip(epoch0["noise"], epoch1["noise"]):
            assert noise0 != noise1
        for t0, t1 in zip(epoch0["timesteps"], epoch1["timesteps"]):
            assert t0 != t1
    # the shuffle still changes between epochs
    assert rank0[0]["items"] + rank1[0]["items"] != rank0[1]["items"] + rank1[1]["items"]
