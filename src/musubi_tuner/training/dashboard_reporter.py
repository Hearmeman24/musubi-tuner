"""Optional run reporting to an S3-compatible bucket, for an external training dashboard.

Off unless a job id is given (``--dashboard_job_id`` or ``DASHBOARD_JOB_ID``) and the storage
settings are in the environment. When on, the main process writes:

    runs/<job_id>/status.json    every ~10 s: stage, step, epoch, loss, rate, ETA, cost so far
    runs/<job_id>/run.json       at start, after each uploaded checkpoint, when an epoch ends, and at the end
    runs/<job_id>/metrics.jsonl  the tick series, rewritten whole about every 60 s
    lora-outputs/<job_id>/<output_name>_<branch>_epoch<N>.safetensors
                                 each saved epoch, listed in run.json ``checkpoints``

run.json ``noise`` holds, per epoch, a histogram of the video sigmas the trainer drew (the
``noise/sigma_video/<i>`` step logs, one per batch item) over NOISE_BINS equal bins of [0, 1],
the summed unweighted video loss in each bin, and how many draws had the guidance loss applied:

    {"bins": 40, "epochs": {"1": {"count": [...], "loss_sum": [...], "guided": 12}}}

Only the main process reports, so in a multi-GPU run these are that GPU's draws.

Both JSON files end as ``complete`` or ``failed``, also when training raises or receives SIGTERM.
A process killed outright (SIGKILL, the OOM killer) cannot write anything; the reader is expected
to treat a ``running`` status that has gone quiet as stalled.

Environment:
    R2_ACCESS_KEY_ID, R2_SECRET_ACCESS_KEY, R2_BUCKET   credentials and bucket
    R2_ACCOUNT_ID or DASHBOARD_S3_ENDPOINT_URL          Cloudflare R2 account, or any S3 endpoint
    POD_HOURLY_USD          the whole machine's hourly price; cost fields are omitted without it
    RUNPOD_POD_ID           recorded as provenance.worker_id
    DASHBOARD_STARTED_AT    epoch seconds the run started (default: the first reporting process)
    DASHBOARD_JOB_ID        job id for the cache scripts, and the default for --dashboard_job_id

Every entry point swallows its own errors: reporting must never stop a training run.
"""

from __future__ import annotations

import io
import json
import logging
import math
import os
import queue
import re
import signal
import subprocess
import threading
import time
from contextlib import contextmanager
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Optional

logger = logging.getLogger(__name__)

RUNS_PREFIX = "runs"
CHECKPOINT_PREFIX = "lora-outputs"
HEARTBEAT_S = 10.0
METRICS_EVERY_TICKS = 6  # metrics.jsonl is rewritten whole, so less often than status.json
UPLOAD_DRAIN_S = 1800.0  # how long the end of a run waits for checkpoint uploads still in flight
NOISE_BINS = 40
NOISE_SIGMA_PREFIX = "noise/sigma_video/"
JOB_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,128}$")
_SECRET_ARG_RE = re.compile(r"(token|secret|password|api_key|access_key)", re.I)
# musubi's scalar log names -> the dashboard's musubi metric fields
_METRIC_FIELDS = {
    "loss/video": "loss_video",
    "loss/audio": "loss_audio",
    "grad/norm": "grad_norm",
    "grad/mean_norm": "grad_mean_norm",
    "grad/max": "grad_max",
}


class RunState(str, Enum):
    """The stored run status. A reader derives anything else (stalled, lost) from silence."""

    RUNNING = "running"
    COMPLETE = "complete"
    FAILED = "failed"


# every write of the state goes through _transition; terminal states have no way out
_NEXT: dict[RunState, frozenset[RunState]] = {
    RunState.RUNNING: frozenset({RunState.COMPLETE, RunState.FAILED}),
    RunState.COMPLETE: frozenset(),
    RunState.FAILED: frozenset(),
}


def can_transition(current: RunState, target: RunState) -> bool:
    return target in _NEXT[current]


def checkpoint_name(output_name: str, model_type: str, epoch: int) -> str:
    """``<output_name>_<branch>_epoch<N>.safetensors``; the branch carries no underscore."""
    return f"{output_name}_{model_type.replace('_', '-')}_epoch{epoch}.safetensors"


# ---------------------------------------------------------------------------
# storage
# ---------------------------------------------------------------------------


class S3Store:
    """The three calls the reporter needs, on a boto3 S3 client."""

    def __init__(self, client, bucket: str):
        self.client = client
        self.bucket = bucket

    def put(self, key: str, body: bytes, content_type: str) -> None:
        self.client.upload_fileobj(io.BytesIO(body), self.bucket, key, ExtraArgs={"ContentType": content_type})

    def upload_file(self, path: str, key: str) -> None:
        self.client.upload_file(path, self.bucket, key, ExtraArgs={"ContentType": "application/octet-stream"})

    def get_json(self, key: str) -> Optional[dict]:
        try:
            body = self.client.get_object(Bucket=self.bucket, Key=key)["Body"].read()
        except Exception:
            return None
        value = json.loads(body)
        return value if isinstance(value, dict) else None


def store_from_env(environ: Mapping[str, str] = os.environ) -> Optional[S3Store]:
    key = environ.get("R2_ACCESS_KEY_ID")
    secret = environ.get("R2_SECRET_ACCESS_KEY")
    bucket = environ.get("R2_BUCKET")
    endpoint = environ.get("DASHBOARD_S3_ENDPOINT_URL")
    if not endpoint and environ.get("R2_ACCOUNT_ID"):
        endpoint = f"https://{environ['R2_ACCOUNT_ID']}.r2.cloudflarestorage.com"
    if not (key and secret and bucket and endpoint):
        return None
    try:
        import boto3
        from botocore.config import Config
    except ImportError:
        logger.warning("dashboard reporting needs boto3; reporting is off")
        return None
    client = boto3.client(
        "s3",
        aws_access_key_id=key,
        aws_secret_access_key=secret,
        endpoint_url=endpoint,
        region_name=environ.get("DASHBOARD_S3_REGION", "auto"),
        config=Config(connect_timeout=10, read_timeout=60, retries={"total_max_attempts": 3, "mode": "standard"}),
    )
    return S3Store(client, bucket)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _float_env(environ: Mapping[str, str], name: str) -> Optional[float]:
    value = environ.get(name)
    if not value:
        return None
    try:
        number = float(value)
    except ValueError:
        logger.warning("ignoring %s=%r: not a number", name, value)
        return None
    return number if math.isfinite(number) and number >= 0 else None


def _finite(value: Any) -> Optional[float]:
    try:
        number = float(value.item() if hasattr(value, "item") else value)
    except (TypeError, ValueError, RuntimeError):
        return None
    return number if math.isfinite(number) else None


def gpu_stats() -> dict:
    """Live utilisation across all visible GPUs: mean load, the fullest card's memory, total power."""
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.used,temperature.gpu,power.draw",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if result.returncode != 0:
            return {}
        rows = [[float(part) for part in line.split(",")] for line in result.stdout.strip().splitlines() if line.strip()]
        if not rows:
            return {}
        return {
            "gpu_util": round(sum(row[0] for row in rows) / len(rows), 1),
            "vram_used_mb": max(row[1] for row in rows),
            "gpu_temp_c": max(row[2] for row in rows),
            "gpu_power_w": round(sum(row[3] for row in rows), 1),
        }
    except Exception:
        return {}


def gpu_info(accelerator) -> Optional[dict]:
    """Name, count (training processes) and memory of the GPUs a run trains on."""
    try:
        import torch

        device = torch.device(accelerator.device)
        if device.type != "cuda":
            return None
        properties = torch.cuda.get_device_properties(device)
        return {
            "name": properties.name,
            "count": int(accelerator.num_processes),
            "vram_gb": round(properties.total_memory / 1024**3, 1),
        }
    except Exception:
        return None


def describe_error(error: BaseException) -> str:
    if isinstance(error, SystemExit):
        code = error.code
        if isinstance(code, int) and code > 128 and code - 128 in {s.value for s in signal.Signals}:
            return f"terminated by {signal.Signals(code - 128).name}"
        return f"exited with code {code}"
    return str(error) or type(error).__name__


def code_ref() -> Optional[str]:
    """The commit this code runs from: MUSUBI_REF, else the checkout's HEAD."""
    if os.environ.get("MUSUBI_REF"):
        return os.environ["MUSUBI_REF"]
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parent, capture_output=True, text=True, timeout=5
        )
        return result.stdout.strip() if result.returncode == 0 else None
    except Exception:
        return None


def training_config(args) -> dict:
    """The parsed arguments, JSON-safe, with anything that looks like a credential removed."""
    config = {}
    for name, value in sorted(vars(args).items()):
        if _SECRET_ARG_RE.search(name):
            continue
        if value is None or isinstance(value, (bool, int, float, str)):
            config[name] = value
        elif isinstance(value, (list, tuple)):
            config[name] = [item if isinstance(item, (bool, int, float, str)) else str(item) for item in value]
        else:
            config[name] = str(value)
    return config


# ---------------------------------------------------------------------------
# the reporter
# ---------------------------------------------------------------------------


class NullReporter:
    """What callers get when reporting is off: the same calls, doing nothing."""

    enabled = False

    def stage(self, name: str) -> None:
        pass

    def begin_training(self, **kwargs) -> None:
        pass

    def step(self, **kwargs) -> None:
        pass

    def checkpoint(self, path: str, epoch: int, step: int) -> None:
        pass

    def finish(self, state: RunState, error: Optional[BaseException] = None) -> None:
        pass

    def close(self) -> None:
        pass


class DashboardReporter:
    enabled = True

    def __init__(
        self,
        job_id: str,
        store,
        *,
        model_type: str,
        output_name: Optional[str] = None,
        trigger_word: Optional[str] = None,
        backend: str = "musubi",
        hourly_usd: Optional[float] = None,
        worker_id: Optional[str] = None,
        started_at: Optional[float] = None,
        heartbeat_s: float = HEARTBEAT_S,
        write_run_json: bool = True,
        clock: Callable[[], float] = time.time,
        poll_gpu: Callable[[], dict] = gpu_stats,
    ):
        self.job_id = job_id
        self.store = store
        self.model_type = model_type
        self.output_name = output_name
        self.hourly_usd = hourly_usd
        self.clock = clock
        self.poll_gpu = poll_gpu
        self.heartbeat_s = heartbeat_s
        self.write_run_json = write_run_json
        self.state = RunState.RUNNING
        self.identity = {
            "trigger_word": trigger_word,
            "output_name": output_name,
            "model_type": model_type,
            "backend": backend,
        }
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._ticks = 0
        self._rate_points: list[tuple[float, int]] = []
        self.series: list[dict] = []
        self.stages: list[dict] = []
        self.progress: dict = {"step": 0, "total_steps": None, "epoch": 0, "total_epochs": None, "loss": None}
        self.musubi_metrics: Optional[dict] = None
        self.noise: dict[int, dict] = {}  # epoch -> {"count", "loss_sum", "guided"}
        self._noise_written_epoch = 0
        self.started_at = started_at if started_at is not None else self.clock()
        self._adopt_running_status(started_at_given=started_at is not None)
        self.run: dict = {
            "job_id": job_id,
            "status": self.state.value,
            "started_at": self.started_at,
            **self.identity,
            "provenance": {"worker_id": worker_id, "musubi_ref": code_ref()},
            "checkpoints": [],
            "stages": self.stages,
        }
        self._uploads: "queue.Queue[Optional[tuple[str, int, int]]]" = queue.Queue()
        self._uploader = threading.Thread(target=self._upload_loop, name="dashboard-upload", daemon=True)
        self._uploader.start()
        self._heartbeat = threading.Thread(target=self._heartbeat_loop, name="dashboard-heartbeat", daemon=True)
        self._heartbeat.start()
        if write_run_json:
            self._write_run()

    # -- storage -------------------------------------------------------------

    def _key(self, name: str) -> str:
        return f"{RUNS_PREFIX}/{self.job_id}/{name}"

    def _put_json(self, name: str, value: dict) -> None:
        try:
            self.store.put(self._key(name), json.dumps(value, default=str).encode(), "application/json")
        except Exception as e:
            logger.warning("dashboard: writing %s failed: %s", name, e)

    def _write_run(self) -> None:
        with self._lock:
            self.run["status"] = self.state.value
            self.run["stages"] = self.stages
            self.run["updated_at"] = self.clock()
            if self.noise:
                self.run["noise"] = {
                    "bins": NOISE_BINS,
                    "epochs": {str(epoch): self.noise[epoch] for epoch in sorted(self.noise)},
                }
            snapshot = json.loads(json.dumps(self.run, default=str))
        self._put_json("run.json", snapshot)

    def _write_metrics(self) -> None:
        with self._lock:
            body = "\n".join(json.dumps(point, default=str) for point in self.series).encode()
        if not body:
            return
        try:
            self.store.put(self._key("metrics.jsonl"), body, "application/x-ndjson")
        except Exception as e:
            logger.warning("dashboard: writing metrics.jsonl failed: %s", e)

    def _adopt_running_status(self, started_at_given: bool) -> None:
        """Continue the stage history and start time of an earlier process of the same run
        (the cache scripts run before training), so cost and phases span the whole run."""
        try:
            previous = self.store.get_json(self._key("status.json"))
        except Exception:
            previous = None
        if not previous or previous.get("status") != RunState.RUNNING.value or previous.get("job_id") != self.job_id:
            return
        if isinstance(previous.get("stages"), list):
            self.stages = [dict(item) for item in previous["stages"] if isinstance(item, dict) and item.get("name")]
        earlier = previous.get("started_at")
        if not started_at_given and isinstance(earlier, (int, float)) and earlier <= self.clock():
            self.started_at = float(earlier)

    # -- status --------------------------------------------------------------

    def _elapsed(self, now: float) -> float:
        return max(0.0, now - self.started_at)

    def _cost(self, elapsed: float) -> Optional[float]:
        return round(self.hourly_usd * elapsed / 3600, 3) if self.hourly_usd is not None else None

    def _status(self, now: float, point: dict) -> dict:
        status = {**{k: v for k, v in self.identity.items() if v}, **point}
        status.update(
            {
                "job_id": self.job_id,
                "status": self.state.value,
                "stage": self.stages[-1]["name"] if self.stages else None,
                "stages": self.stages,
                "started_at": self.started_at,
                "reported_at": now,
                "elapsed_s": round(self._elapsed(now), 1),
                "total_steps": self.progress["total_steps"],
                "total_epochs": self.progress["total_epochs"],
            }
        )
        cost = self._cost(self._elapsed(now))
        if cost is not None:
            status["cost_usd_so_far"] = cost
        return status

    def _rate(self) -> float:
        """Steps per second over the last ten steps, so loading and compile warm-up do not drag it down."""
        if len(self._rate_points) < 2:
            return 0.0
        (t0, s0), (t1, s1) = self._rate_points[0], self._rate_points[-1]
        return (s1 - s0) / (t1 - t0) if t1 > t0 and s1 > s0 else 0.0

    def tick(self) -> None:
        """One heartbeat: append a metrics point, write status.json, and every few ticks metrics.jsonl."""
        try:
            stats = self.poll_gpu()
            with self._lock:
                if self.state is not RunState.RUNNING:
                    return
                now = self.clock()
                elapsed = self._elapsed(now)
                progress = dict(self.progress)
                point = {
                    "t": round(elapsed, 1),
                    "step": progress["step"],
                    "epoch": progress["epoch"],
                    "loss": progress["loss"],
                }
                if progress["total_steps"]:
                    point["percent"] = round(100 * progress["step"] / progress["total_steps"], 2)
                if self.musubi_metrics:
                    point["musubi_metrics"] = dict(self.musubi_metrics)
                rate = self._rate()
                if rate and progress["total_steps"]:
                    point["it_s"] = round(rate, 3)
                    point["eta_s"] = round(max(0, progress["total_steps"] - progress["step"]) / rate)
                    point["epochs_remaining"] = max(0, (progress["total_epochs"] or 0) - (progress["epoch"] or 0))
                point.update(stats)
                self.series.append(point)
                status = self._status(now, point)
                self._ticks += 1
                flush = self._ticks % METRICS_EVERY_TICKS == 0
                # an epoch has ended since run.json last carried the noise histogram
                noise_due = self.write_run_json and any(
                    self._noise_written_epoch < epoch < (progress["epoch"] or 0) for epoch in self.noise
                )
                if noise_due:
                    self._noise_written_epoch = (progress["epoch"] or 0) - 1
            self._put_json("status.json", status)
            if noise_due:
                self._write_run()
            if flush:
                self._write_metrics()
        except Exception as e:
            logger.warning("dashboard: heartbeat failed: %s", e)

    def _heartbeat_loop(self) -> None:
        self.tick()
        while not self._stop.wait(self.heartbeat_s):
            self.tick()

    # -- events --------------------------------------------------------------

    def stage(self, name: str) -> None:
        """A phase boundary (caching_text_embeddings, caching_latents, loading_model, training, upload)."""
        try:
            with self._lock:
                if self.state is not RunState.RUNNING or (self.stages and self.stages[-1]["name"] == name):
                    return
                now = self.clock()
                if self.stages and "duration_s" not in self.stages[-1]:
                    self.stages[-1]["duration_s"] = round(now - self.stages[-1]["at"], 1)
                self.stages.append({"name": name, "at": now})
            if self.write_run_json:
                self._write_run()
            self.tick()
        except Exception as e:
            logger.warning("dashboard: stage %s failed: %s", name, e)

    def begin_training(
        self,
        *,
        config: dict,
        total_epochs: int,
        total_steps: int,
        steps_per_epoch: int,
        num_train_items: Optional[int] = None,
        gpu: Optional[dict] = None,
    ) -> None:
        try:
            with self._lock:
                self.progress.update(total_epochs=total_epochs, total_steps=total_steps)
                self.run.update(
                    {
                        "config": config,
                        "totals": {"epochs": total_epochs, "steps": total_steps, "steps_per_epoch": steps_per_epoch},
                        "dataset": {"image_count": num_train_items} if num_train_items is not None else None,
                    }
                )
                if gpu:
                    self.run["gpu"] = {**gpu, "hourly_usd": self.hourly_usd, "hourly_usd_scope": "pod"}
            self.stage("training")
            self._write_run()
        except Exception as e:
            logger.warning("dashboard: begin_training failed: %s", e)

    def step(
        self,
        *,
        global_step: int,
        epoch: int,
        loss: Any,
        average_loss: Any = None,
        logs: Optional[Mapping[str, Any]] = None,
    ) -> None:
        """Called every training step; only stores numbers, the heartbeat thread does the writing."""
        try:
            current = _finite(loss)
            metrics = {"source": "tensorboard", "step": int(global_step)}
            if current is not None:
                metrics["loss_current"] = current
            average = _finite(average_loss)
            if average is not None:
                metrics["loss_average"] = average
            for name, field in _METRIC_FIELDS.items():
                if logs and name in logs:
                    value = _finite(logs[name])
                    if value is not None:
                        metrics[field] = value
            with self._lock:
                if global_step > 0 and (not self._rate_points or self._rate_points[-1][1] != global_step):
                    self._rate_points.append((self.clock(), int(global_step)))
                    del self._rate_points[:-11]
                self.progress.update(step=int(global_step), epoch=int(epoch), loss=current)
                self.musubi_metrics = metrics
                if logs:
                    self._record_noise(int(epoch), logs, current)
        except Exception as e:
            logger.warning("dashboard: step failed: %s", e)

    def _record_noise(self, epoch: int, logs: Mapping[str, Any], loss: Optional[float]) -> None:
        """Bin this step's drawn video sigmas into the epoch's histogram. Caller holds the lock."""
        sigmas = [_finite(value) for name, value in logs.items() if name.startswith(NOISE_SIGMA_PREFIX)]
        sigmas = [sigma for sigma in sigmas if sigma is not None]
        if not sigmas:
            return
        video_loss = _finite(logs["loss/video"]) if "loss/video" in logs else loss
        bucket = self.noise.setdefault(
            epoch, {"count": [0] * NOISE_BINS, "loss_sum": [0.0] * NOISE_BINS, "guided": 0}
        )
        for sigma in sigmas:
            index = min(NOISE_BINS - 1, max(0, int(sigma * NOISE_BINS)))
            bucket["count"][index] += 1
            if video_loss is not None:
                bucket["loss_sum"][index] += video_loss
        applied = _finite(logs.get("guidance/applied")) if "guidance/applied" in logs else None
        if applied:
            bucket["guided"] += len(sigmas)

    def checkpoint(self, path: str, epoch: int, step: int) -> None:
        """Queue a saved LoRA for upload; training does not wait for it."""
        try:
            if self.state is RunState.RUNNING and self.output_name:
                self._uploads.put((str(path), int(epoch), int(step)))
        except Exception as e:
            logger.warning("dashboard: queuing checkpoint %s failed: %s", path, e)

    def _upload_loop(self) -> None:
        while True:
            item = self._uploads.get()
            try:
                if item is None:
                    return
                self._upload(*item)
            except Exception as e:
                logger.warning("dashboard: checkpoint upload failed: %s", e)
            finally:
                self._uploads.task_done()

    def _upload(self, path: str, epoch: int, step: int) -> None:
        filename = checkpoint_name(self.output_name, self.model_type, epoch)
        key = f"{CHECKPOINT_PREFIX}/{self.job_id}/{filename}"
        size = os.path.getsize(path)
        started = self.clock()
        try:
            self.store.upload_file(path, key)
        except Exception as e:
            logger.warning("dashboard: uploading epoch %d failed: %s", epoch, e)
            with self._lock:
                self.run.setdefault("upload_errors", []).append({"epoch": epoch, "filename": filename, "error": str(e)})
            self._write_run()
            return
        logger.info("dashboard: uploaded epoch %d to %s in %.1f s", epoch, key, self.clock() - started)
        with self._lock:
            checkpoints = [c for c in self.run["checkpoints"] if c.get("epoch") != epoch]
            checkpoints.append(
                {"epoch": epoch, "filename": filename, "s3_key": key, "size_bytes": size, "step": step, "at": self.clock()}
            )
            self.run["checkpoints"] = sorted(checkpoints, key=lambda c: c["epoch"])
        self._write_run()
        self._write_metrics()

    def close(self) -> None:
        """Stop this process's reporting without ending the run (a cache phase that succeeded)."""
        try:
            self._uploads.put(None)
            self._uploader.join(UPLOAD_DRAIN_S)
            self._stop.set()
            self._heartbeat.join(self.heartbeat_s + 10)
            self.tick()
        except Exception as e:
            logger.warning("dashboard: closing failed: %s", e)

    def finish(self, state: RunState, error: Optional[BaseException] = None) -> None:
        """Wait for uploads in flight, then write the final status to both JSON files. Runs once."""
        try:
            with self._lock:
                if not can_transition(self.state, state):
                    return
            if self._uploads.unfinished_tasks:
                self.stage("upload")
            self._uploads.put(None)
            self._uploader.join(UPLOAD_DRAIN_S)
            if self._uploader.is_alive():
                logger.warning("dashboard: checkpoint uploads still running after %.0f s; finishing anyway", UPLOAD_DRAIN_S)
            self._stop.set()
            self._heartbeat.join(self.heartbeat_s + 10)
            with self._lock:
                self.state = state
                now = self.clock()
                elapsed = self._elapsed(now)
                if self.stages and "duration_s" not in self.stages[-1]:
                    self.stages[-1]["duration_s"] = round(now - self.stages[-1]["at"], 1)
                self.run.update({"finished_at": now, "elapsed_s": round(elapsed, 1), "billable_s": round(elapsed, 1)})
                cost = self._cost(elapsed)
                if cost is not None:
                    self.run["cost_usd"] = cost
                if error is not None:
                    self.run["error"] = describe_error(error)
                    self.run["error_type"] = type(error).__name__
                losses = [
                    p["musubi_metrics"]["loss_current"] for p in self.series if "loss_current" in (p.get("musubi_metrics") or {})
                ]
                if losses:
                    self.run.update(loss_first=losses[0], loss_last=losses[-1], loss_min=min(losses))
                status = {
                    **{k: v for k, v in self.identity.items() if v},
                    "job_id": self.job_id,
                    "status": state.value,
                    "stage": self.stages[-1]["name"] if self.stages else None,
                    "stages": self.stages,
                    "started_at": self.started_at,
                    "reported_at": now,
                    "elapsed_s": round(elapsed, 1),
                }
                if cost is not None:
                    status["cost_usd_so_far"] = cost
            self._write_metrics()
            self._write_run()
            self._put_json("status.json", status)
        except Exception as e:
            logger.warning("dashboard: finishing the run failed: %s", e)


# ---------------------------------------------------------------------------
# factories
# ---------------------------------------------------------------------------


def _reporter_from_env(job_id: Optional[str], *, write_run_json: bool, **identity):
    if not job_id:
        return NullReporter()
    if not JOB_ID_RE.match(job_id):
        logger.warning("dashboard reporting is off: job id %r must match %s", job_id, JOB_ID_RE.pattern)
        return NullReporter()
    store = store_from_env()
    if store is None:
        logger.info("dashboard reporting is off: no storage settings in the environment")
        return NullReporter()
    reporter = DashboardReporter(
        job_id,
        store,
        hourly_usd=_float_env(os.environ, "POD_HOURLY_USD"),
        worker_id=os.environ.get("RUNPOD_POD_ID"),
        started_at=_float_env(os.environ, "DASHBOARD_STARTED_AT"),
        write_run_json=write_run_json,
        **identity,
    )
    logger.info("dashboard reporting on for job %s", job_id)
    return reporter


def _raise_on_sigterm() -> None:
    """Turn SIGTERM into SystemExit, so a stopped run still writes its final status."""
    try:
        if threading.current_thread() is threading.main_thread() and signal.getsignal(signal.SIGTERM) is signal.SIG_DFL:

            def handler(signum, frame):
                raise SystemExit(128 + signum)

            signal.signal(signal.SIGTERM, handler)
    except Exception as e:
        logger.warning("dashboard: could not install the SIGTERM handler: %s", e)


def for_training(args, model_type: str):
    """The reporter for a training process: real on the main process when configured, else a no-op."""
    try:
        if int(os.environ.get("RANK", "0")) != 0:
            return NullReporter()
        reporter = _reporter_from_env(
            getattr(args, "dashboard_job_id", None) or os.environ.get("DASHBOARD_JOB_ID"),
            write_run_json=True,
            model_type=model_type,
            output_name=getattr(args, "output_name", None),
            trigger_word=getattr(args, "dashboard_trigger_word", None),
        )
        if reporter.enabled:
            _raise_on_sigterm()
        return reporter
    except Exception as e:
        logger.warning("dashboard reporting is off: %s", e)
        return NullReporter()


@contextmanager
def stage_from_env(stage: str, model_type: str) -> Iterator[None]:
    """Report a pre-training phase (a cache script) under DASHBOARD_JOB_ID.

    The run stays ``running`` when the phase succeeds, since training follows; it is marked
    ``failed`` if the phase raises.
    """
    try:
        reporter = _reporter_from_env(os.environ.get("DASHBOARD_JOB_ID"), write_run_json=False, model_type=model_type)
        reporter.stage(stage)
    except Exception as e:
        logger.warning("dashboard reporting is off: %s", e)
        reporter = NullReporter()
    try:
        yield
    except BaseException as e:
        if reporter.enabled:
            reporter.write_run_json = True
            reporter.finish(RunState.FAILED, e)
        raise
    reporter.close()
