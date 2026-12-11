import json
import os
import re
import signal
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from musubi_tuner.training import dashboard_reporter as dr
from musubi_tuner.training.dashboard_reporter import DashboardReporter, NullReporter, RunState

# the shape a reader uses to recognise a checkpoint: <name>_<branch without underscores>_epoch<N>.safetensors
CHECKPOINT_RE = re.compile(r"^(?P<name>.+)_(?P<branch>[^_]+)_epoch(?P<epoch>\d+)\.safetensors$")
STORAGE_ENV = ("R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY", "R2_BUCKET", "R2_ACCOUNT_ID", "DASHBOARD_S3_ENDPOINT_URL")


class MemoryStore:
    def __init__(self):
        self.objects: dict[str, bytes] = {}
        self.lock = threading.Lock()

    def put(self, key, body, content_type):
        with self.lock:
            self.objects[key] = bytes(body)

    def upload_file(self, path, key):
        with self.lock:
            self.objects[key] = Path(path).read_bytes()

    def get_json(self, key):
        body = self.objects.get(key)
        return json.loads(body) if body is not None else None

    def json(self, key):
        return json.loads(self.objects[key])

    def lines(self, key):
        return [json.loads(line) for line in self.objects[key].decode().splitlines()]


class BrokenStore:
    def put(self, *args):
        raise RuntimeError("storage down")

    upload_file = put
    get_json = put


class Clock:
    def __init__(self, now=1_000.0):
        self.now = now

    def __call__(self):
        return self.now


def _reporter(store, clock=None, **kwargs):
    defaults = dict(
        model_type="minimax_h3",
        output_name="my_lora_v2",
        trigger_word="mytrigger",
        hourly_usd=36.0,
        worker_id="pod-1",
        heartbeat_s=3600,  # ticks are driven by hand in tests
        clock=clock or Clock(),
        poll_gpu=lambda: {},
    )
    return DashboardReporter("job-123", store, **(defaults | kwargs))


@pytest.fixture(autouse=True)
def _no_storage_env(monkeypatch):
    for name in STORAGE_ENV + ("DASHBOARD_JOB_ID", "RANK", "POD_HOURLY_USD", "DASHBOARD_STARTED_AT"):
        monkeypatch.delenv(name, raising=False)


@pytest.mark.parametrize("current", list(RunState))
@pytest.mark.parametrize("target", list(RunState))
def test_transition_table(current, target):
    allowed = current is RunState.RUNNING and target in (RunState.COMPLETE, RunState.FAILED)
    assert dr.can_transition(current, target) is allowed


def test_checkpoint_name_is_recognised_by_the_reader_shape():
    name = dr.checkpoint_name("my_lora_v2", "minimax_h3", 7)

    assert name == "my_lora_v2_minimax-h3_epoch7.safetensors"
    match = CHECKPOINT_RE.match(name)
    assert match and match["name"] == "my_lora_v2" and match["branch"] == "minimax-h3" and match["epoch"] == "7"


def test_a_complete_run_writes_every_object(tmp_path):
    store, clock = MemoryStore(), Clock()
    reporter = _reporter(store, clock)
    assert store.json("runs/job-123/run.json")["status"] == "running"

    clock.now += 60
    reporter.begin_training(
        config={"learning_rate": 1e-4},
        total_epochs=2,
        total_steps=10,
        steps_per_epoch=5,
        num_train_items=20,
        gpu={"name": "GPU", "count": 4, "vram_gb": 80.0},
    )
    for step in range(1, 11):
        clock.now += 3.5
        reporter.step(global_step=step, epoch=1 + (step > 5), loss=0.5 / step, average_loss=0.4, logs={"loss/video": 0.3})
        reporter.tick()
        if step in (5, 10):
            path = tmp_path / f"epoch{step // 5}.safetensors"
            path.write_bytes(b"x" * (100 + step))
            reporter.checkpoint(str(path), step // 5, step)
    status = store.json("runs/job-123/status.json")
    assert status["status"] == "running" and status["stage"] == "training"
    assert (status["step"], status["total_steps"], status["epoch"], status["total_epochs"]) == (10, 10, 2, 2)
    assert status["loss"] == pytest.approx(0.05)
    assert status["it_s"] == pytest.approx(1 / 3.5, abs=1e-3) and status["eta_s"] == 0
    assert status["reported_at"] == clock.now
    assert status["cost_usd_so_far"] == pytest.approx(36.0 * (60 + 35) / 3600, abs=1e-3)
    assert {status[k] for k in ("trigger_word", "model_type", "backend", "output_name")} == {
        "mytrigger",
        "minimax_h3",
        "musubi",
        "my_lora_v2",
    }

    reporter._uploads.join()  # both uploads land before the end, so no upload stage is shown
    clock.now += 5
    reporter.finish(RunState.COMPLETE)

    run = store.json("runs/job-123/run.json")
    assert run["status"] == "complete" and store.json("runs/job-123/status.json")["status"] == "complete"
    assert run["model_type"] == "minimax_h3" and run["backend"] == "musubi" and run["started_at"] == 1_000.0
    assert run["totals"] == {"epochs": 2, "steps": 10, "steps_per_epoch": 5}
    assert run["gpu"]["count"] == 4 and run["gpu"]["hourly_usd"] == 36.0
    assert run["provenance"]["worker_id"] == "pod-1"
    assert run["elapsed_s"] == 100.0 and run["cost_usd"] == 1.0
    assert [(c["epoch"], c["filename"], c["s3_key"], c["size_bytes"]) for c in run["checkpoints"]] == [
        (1, "my_lora_v2_minimax-h3_epoch1.safetensors", "lora-outputs/job-123/my_lora_v2_minimax-h3_epoch1.safetensors", 105),
        (2, "my_lora_v2_minimax-h3_epoch2.safetensors", "lora-outputs/job-123/my_lora_v2_minimax-h3_epoch2.safetensors", 110),
    ]
    assert store.objects["lora-outputs/job-123/my_lora_v2_minimax-h3_epoch2.safetensors"] == b"x" * 110
    assert [s["name"] for s in run["stages"]] == ["training"] and "duration_s" in run["stages"][-1]
    points = store.lines("runs/job-123/metrics.jsonl")
    assert all({"t", "step", "epoch", "loss"} <= point.keys() for point in points)
    assert points[-1]["musubi_metrics"] == {
        "source": "tensorboard",
        "step": 10,
        "loss_current": 0.05,
        "loss_average": 0.4,
        "loss_video": 0.3,
    }


def test_uploads_still_in_flight_show_as_an_upload_stage(tmp_path):
    store = MemoryStore()
    reporter = _reporter(store)
    release = threading.Event()
    upload_file = store.upload_file

    def slow_upload(path, key):
        release.wait(5)
        upload_file(path, key)

    store.upload_file = slow_upload
    path = tmp_path / "last.safetensors"
    path.write_bytes(b"x")
    reporter.stage("training")
    reporter.checkpoint(str(path), 3, 30)
    threading.Timer(0.2, release.set).start()
    reporter.finish(RunState.COMPLETE)

    run = store.json("runs/job-123/run.json")
    assert [s["name"] for s in run["stages"]] == ["training", "upload"]
    assert [c["epoch"] for c in run["checkpoints"]] == [3]


def test_finish_runs_once_and_records_the_error():
    store = MemoryStore()
    reporter = _reporter(store)

    reporter.finish(RunState.FAILED, ValueError("out of memory"))
    reporter.finish(RunState.COMPLETE)
    reporter.stage("training")

    run = store.json("runs/job-123/run.json")
    assert run["status"] == "failed" and run["error"] == "out of memory" and run["error_type"] == "ValueError"
    assert store.json("runs/job-123/status.json")["status"] == "failed"


def test_cost_fields_are_left_out_without_a_price():
    store = MemoryStore()
    reporter = _reporter(store, hourly_usd=None)
    reporter.tick()
    reporter.finish(RunState.COMPLETE)

    assert "cost_usd_so_far" not in store.json("runs/job-123/status.json")
    assert "cost_usd" not in store.json("runs/job-123/run.json")


def test_storage_errors_never_reach_the_caller(tmp_path):
    path = tmp_path / "epoch1.safetensors"
    path.write_bytes(b"x")
    reporter = _reporter(BrokenStore())

    reporter.stage("training")
    reporter.begin_training(config={}, total_epochs=1, total_steps=1, steps_per_epoch=1)
    reporter.step(global_step=1, epoch=1, loss=float("nan"))
    reporter.tick()
    reporter.checkpoint(str(path), 1, 1)
    reporter.finish(RunState.COMPLETE)

    assert reporter.state is RunState.COMPLETE


def test_a_failed_upload_is_recorded_and_training_goes_on(tmp_path):
    store = MemoryStore()
    reporter = _reporter(store)

    reporter.checkpoint(str(tmp_path / "missing.safetensors"), 1, 5)
    reporter.finish(RunState.COMPLETE)

    run = store.json("runs/job-123/run.json")
    assert run["checkpoints"] == [] and run["status"] == "complete"


def test_a_later_process_continues_the_stages_and_start_time():
    store, clock = MemoryStore(), Clock(1_000.0)
    cache = _reporter(store, clock, write_run_json=False, output_name=None)
    cache.stage("caching_latents")
    clock.now = 1_300.0
    cache.close()

    training = _reporter(store, clock)
    training.stage("loading_model")
    training.finish(RunState.COMPLETE)

    run = store.json("runs/job-123/run.json")
    assert run["started_at"] == 1_000.0 and run["elapsed_s"] == 300.0
    assert [s["name"] for s in run["stages"]] == ["caching_latents", "loading_model"]


def test_a_finished_earlier_attempt_is_not_continued():
    store, clock = MemoryStore(), Clock(1_000.0)
    _reporter(store, clock).finish(RunState.FAILED)
    clock.now = 2_000.0

    retry = _reporter(store, clock)
    assert retry.started_at == 2_000.0 and retry.stages == []


def test_factories_are_off_without_configuration(monkeypatch):
    args = SimpleNamespace(dashboard_job_id="job-123", output_name="x", dashboard_trigger_word=None)
    assert isinstance(dr.for_training(args, "minimax_h3"), NullReporter)  # no storage settings

    for name in ("R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY", "R2_BUCKET"):
        monkeypatch.setenv(name, "set")
    monkeypatch.setenv("DASHBOARD_S3_ENDPOINT_URL", "http://127.0.0.1:9")
    assert isinstance(dr.for_training(SimpleNamespace(dashboard_job_id=None), "minimax_h3"), NullReporter)
    assert isinstance(dr.for_training(SimpleNamespace(dashboard_job_id="bad/id"), "minimax_h3"), NullReporter)
    monkeypatch.setenv("RANK", "1")
    assert isinstance(dr.for_training(args, "minimax_h3"), NullReporter)


def test_store_from_env_needs_every_setting():
    assert dr.store_from_env({}) is None
    assert dr.store_from_env({"R2_ACCESS_KEY_ID": "a", "R2_SECRET_ACCESS_KEY": "b", "R2_BUCKET": "c"}) is None


def test_training_config_drops_credentials():
    args = SimpleNamespace(learning_rate=1e-4, huggingface_token="t", wandb_api_key="k", dims=[1, 2], dtype=object())
    config = dr.training_config(args)

    assert config["learning_rate"] == 1e-4 and config["dims"] == [1, 2] and isinstance(config["dtype"], str)
    assert "huggingface_token" not in config and "wandb_api_key" not in config


def test_cache_phase_failure_marks_the_run_failed(monkeypatch):
    store = MemoryStore()
    monkeypatch.setattr(
        dr,
        "_reporter_from_env",
        lambda job_id, write_run_json, **identity: _reporter(store, write_run_json=write_run_json, **identity),
    )

    with pytest.raises(RuntimeError):
        with dr.stage_from_env("caching_latents", model_type="minimax_h3"):
            raise RuntimeError("decode failed")

    assert store.json("runs/job-123/status.json")["status"] == "failed"
    assert store.json("runs/job-123/run.json")["error"] == "decode failed"


def test_cache_phase_success_leaves_the_run_running(monkeypatch):
    store = MemoryStore()
    monkeypatch.setattr(
        dr,
        "_reporter_from_env",
        lambda job_id, write_run_json, **identity: _reporter(store, write_run_json=write_run_json, **identity),
    )

    with dr.stage_from_env("caching_text_embeddings", model_type="minimax_h3"):
        pass

    status = store.json("runs/job-123/status.json")
    assert status["status"] == "running" and status["stage"] == "caching_text_embeddings"
    assert "runs/job-123/run.json" not in store.objects


class _RecordingReporter(NullReporter):
    def __init__(self):
        self.finished = []

    def finish(self, state, error=None):
        self.finished.append((state, error))


def _trainer_with(monkeypatch, body):
    from musubi_tuner.training.trainer_base import NetworkTrainer

    reporter = _RecordingReporter()
    monkeypatch.setattr(dr, "for_training", lambda args, model_type: reporter)
    trainer = NetworkTrainer.__new__(NetworkTrainer)
    monkeypatch.setattr(NetworkTrainer, "architecture", property(lambda self: "arch"))
    monkeypatch.setattr(NetworkTrainer, "_train", lambda self, args: body())
    return trainer, reporter


def test_train_reports_complete(monkeypatch):
    trainer, reporter = _trainer_with(monkeypatch, lambda: None)
    trainer.train(SimpleNamespace())

    assert reporter.finished == [(RunState.COMPLETE, None)]


@pytest.mark.parametrize("error", [RuntimeError("boom"), KeyboardInterrupt(), SystemExit(143)])
def test_train_reports_failed_and_reraises(monkeypatch, error):
    def body():
        raise error

    trainer, reporter = _trainer_with(monkeypatch, body)
    with pytest.raises(type(error)):
        trainer.train(SimpleNamespace())

    assert reporter.finished == [(RunState.FAILED, error)]


def test_sigterm_becomes_system_exit():
    previous = signal.getsignal(signal.SIGTERM)
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    try:
        dr._raise_on_sigterm()
        with pytest.raises(SystemExit) as raised:
            os.kill(os.getpid(), signal.SIGTERM)
        assert raised.value.code == 128 + signal.SIGTERM
    finally:
        signal.signal(signal.SIGTERM, previous)


@pytest.mark.parametrize(
    ("error", "text"),
    [
        (RuntimeError("CUDA out of memory"), "CUDA out of memory"),
        (KeyboardInterrupt(), "KeyboardInterrupt"),
        (SystemExit(128 + signal.SIGTERM), "terminated by SIGTERM"),
        (SystemExit(2), "exited with code 2"),
    ],
)
def test_errors_are_described_for_people(error, text):
    assert dr.describe_error(error) == text


def test_drawn_sigmas_are_binned_per_epoch_into_run_json():
    store = MemoryStore()
    reporter = _reporter(store)
    reporter.begin_training(config={}, total_epochs=2, total_steps=4, steps_per_epoch=2)
    draws = [(1, [0.95], 1.0), (1, [0.10, 0.12], 0.0), (2, [0.51], 1.0), (2, [0.999], 1.0)]
    for step, (epoch, sigmas, applied) in enumerate(draws, start=1):
        logs = {"loss/video": 0.2 * step, "guidance/applied": applied}
        logs.update({f"noise/sigma_video/{i}": s for i, s in enumerate(sigmas)})
        reporter.step(global_step=step, epoch=epoch, loss=1.0, logs=logs)
        reporter.tick()
    # epoch 1 ended when epoch 2 began, so the heartbeat already wrote it
    noise = store.json("runs/job-123/run.json")["noise"]
    assert noise["bins"] == 40 and "1" in noise["epochs"]
    one = noise["epochs"]["1"]
    assert one["count"][38] == 1 and one["count"][4] == 2 and sum(one["count"]) == 3
    assert one["loss_sum"][4] == pytest.approx(0.8) and one["guided"] == 1
    reporter.finish(RunState.COMPLETE)
    two = store.json("runs/job-123/run.json")["noise"]["epochs"]["2"]
    assert two["count"][20] == 1 and two["count"][39] == 1 and two["guided"] == 2


def test_steps_without_sigma_logs_leave_no_noise_field():
    store = MemoryStore()
    reporter = _reporter(store)
    reporter.step(global_step=1, epoch=1, loss=1.0, logs={"loss/video": 0.3})
    reporter.finish(RunState.COMPLETE)
    assert "noise" not in store.json("runs/job-123/run.json")
