"""Training monitor: memory diagnostics, signal handling, and crash forensics.

Provides a TrainerCallback that logs system RAM, GPU memory, and process RSS
at regular intervals and key training events (eval, save, epoch boundaries).
Also installs signal handlers to capture diagnostic info when a process is
being killed (SIGTERM, SIGHUP — SIGKILL cannot be caught).

Usage:
    from utils.training_monitor import MemoryMonitorCallback, install_signal_handlers

    install_signal_handlers(output_dir)
    trainer = SFTTrainer(..., callbacks=[MemoryMonitorCallback(log_every_steps=10)])
"""

import gc
import json
import os
import signal
import sys
import time
from datetime import datetime
from pathlib import Path

import torch
from transformers import TrainerCallback

from utils.logging_utils import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Memory snapshot utility
# ---------------------------------------------------------------------------
def get_memory_snapshot() -> dict:
    """Collect a comprehensive memory snapshot (RAM + GPU).

    Returns:
        Dictionary with memory stats in human-readable format.
    """
    snapshot = {"timestamp": datetime.now().isoformat()}

    # --- System RAM ---
    try:
        import psutil
        vm = psutil.virtual_memory()
        proc = psutil.Process(os.getpid())
        proc_mem = proc.memory_info()
        snapshot["system_ram"] = {
            "total_gb": round(vm.total / 1e9, 2),
            "used_gb": round(vm.used / 1e9, 2),
            "available_gb": round(vm.available / 1e9, 2),
            "percent_used": vm.percent,
            "process_rss_gb": round(proc_mem.rss / 1e9, 2),
            "process_vms_gb": round(proc_mem.vms / 1e9, 2),
        }
    except ImportError:
        # Fallback: read /proc/meminfo
        try:
            with open("/proc/meminfo") as f:
                lines = f.readlines()
            meminfo = {}
            for line in lines:
                parts = line.split(":")
                if len(parts) == 2:
                    key = parts[0].strip()
                    val_kb = int(parts[1].strip().split()[0])
                    meminfo[key] = val_kb
            snapshot["system_ram"] = {
                "total_gb": round(meminfo.get("MemTotal", 0) / 1e6, 2),
                "available_gb": round(meminfo.get("MemAvailable", 0) / 1e6, 2),
                "percent_used": round(
                    100 * (1 - meminfo.get("MemAvailable", 0) / max(meminfo.get("MemTotal", 1), 1)), 1
                ),
            }
            # Process RSS from /proc/self/status
            with open("/proc/self/status") as f:
                for line in f:
                    if line.startswith("VmRSS:"):
                        rss_kb = int(line.split()[1])
                        snapshot["system_ram"]["process_rss_gb"] = round(rss_kb / 1e6, 2)
                    elif line.startswith("VmSize:"):
                        vms_kb = int(line.split()[1])
                        snapshot["system_ram"]["process_vms_gb"] = round(vms_kb / 1e6, 2)
        except Exception:
            snapshot["system_ram"] = {"error": "could not read memory info"}

    # --- GPU Memory ---
    try:
        gpu_info = []
        for i in range(torch.cuda.device_count()):
            allocated = torch.cuda.memory_allocated(i)
            reserved = torch.cuda.memory_reserved(i)
            total = torch.cuda.get_device_properties(i).total_mem
            gpu_info.append({
                "device": i,
                "allocated_gb": round(allocated / 1e9, 2),
                "reserved_gb": round(reserved / 1e9, 2),
                "total_gb": round(total / 1e9, 2),
                "free_gb": round((total - reserved) / 1e9, 2),
            })
        snapshot["gpu"] = gpu_info
    except Exception as exc:
        snapshot["gpu"] = {"error": str(exc)}

    return snapshot


def format_memory_log(snapshot: dict, prefix: str = "") -> str:
    """Format a memory snapshot into a compact log line."""
    parts = [prefix] if prefix else []

    ram = snapshot.get("system_ram", {})
    if "error" not in ram:
        parts.append(
            f"RAM: {ram.get('process_rss_gb', '?')}GB RSS, "
            f"{ram.get('available_gb', '?')}GB avail / {ram.get('total_gb', '?')}GB total "
            f"({ram.get('percent_used', '?')}%)"
        )

    gpus = snapshot.get("gpu", {})
    if isinstance(gpus, list):
        for g in gpus:
            parts.append(
                f"GPU{g['device']}: {g['allocated_gb']}GB alloc, "
                f"{g['free_gb']}GB free / {g['total_gb']}GB total"
            )

    return " | ".join(parts)


# ---------------------------------------------------------------------------
# TrainerCallback for memory monitoring
# ---------------------------------------------------------------------------
class MemoryMonitorCallback(TrainerCallback):
    """Logs memory diagnostics at regular intervals and key training events.

    Writes system metrics (RAM + GPU) + training metrics (loss, lr, grad_norm)
    to disk every ``log_every_steps`` steps so they are never lost even if
    the SLURM job is killed before training ends.

    Output layout under ``<output_dir>/monitor/``:
        memory_train_begin.json          — snapshot at training start
        memory_step_<N>.json             — snapshot every log_every_steps steps
        memory_epoch_end_step_<N>.json   — snapshot at each epoch boundary
        step_metrics.jsonl               — consolidated append-only log of all
                                          step records (one JSON per line)

    Args:
        log_every_steps: Persist a snapshot every N training steps.
        output_dir: Directory under which ``monitor/`` will be created.
    """

    def __init__(self, log_every_steps: int = 50, output_dir: str | None = None):
        self.log_every_steps = log_every_steps
        self.output_dir = output_dir
        self._peak_rss_gb = 0.0
        self._step_start_time = None
        self._step_log_buffer: list = []   # in-memory buffer flushed to JSONL

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _extract_train_metrics(self, state) -> dict:
        """Pull latest training metrics from the Trainer log_history."""
        metrics: dict = {}
        if state.log_history:
            for entry in reversed(state.log_history):
                if "loss" in entry:
                    metrics["train_loss"] = round(entry["loss"], 6)
                    metrics["learning_rate"] = entry.get("learning_rate")
                    metrics["grad_norm"] = entry.get("grad_norm")
                    metrics["epoch"] = entry.get("epoch")
                    break
            for entry in reversed(state.log_history):
                if "eval_loss" in entry:
                    metrics["eval_loss"] = round(entry["eval_loss"], 6)
                    break
        return metrics

    def _write_step_snapshot(self, snapshot: dict, state, event_tag: str):
        """Write per-step JSON + append to the consolidated JSONL log."""
        if not self.output_dir:
            return
        try:
            monitor_dir = Path(self.output_dir) / "monitor"
            monitor_dir.mkdir(parents=True, exist_ok=True)

            # Enrich snapshot with training metrics
            train_metrics = self._extract_train_metrics(state)
            record = {
                "event": event_tag,
                "global_step": state.global_step,
                "max_steps": state.max_steps,
                "peak_rss_gb": round(self._peak_rss_gb, 2),
                **train_metrics,
                **snapshot,  # timestamp, system_ram, gpu
            }

            # 1. Individual step file
            step_file = monitor_dir / f"memory_{event_tag}.json"
            step_file.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")

            # 2. Append to consolidated JSONL (one line per record)
            jsonl_path = monitor_dir / "step_metrics.jsonl"
            with jsonl_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record) + "\n")

            self._step_log_buffer.append(record)
        except Exception:
            pass  # Never crash training for monitoring failures

    def _write_snapshot(self, snapshot: dict, event: str):
        """Write a plain snapshot JSON to output_dir (used for train_begin,
        epoch_end, and crash forensics — no training-metric enrichment)."""
        if not self.output_dir:
            return
        try:
            monitor_dir = Path(self.output_dir) / "monitor"
            monitor_dir.mkdir(parents=True, exist_ok=True)
            path = monitor_dir / f"memory_{event}.json"
            path.write_text(json.dumps(snapshot, indent=2) + "\n", encoding="utf-8")
        except Exception:
            pass  # Don't crash training for monitoring failures

    # ------------------------------------------------------------------
    # Trainer hooks
    # ------------------------------------------------------------------
    def on_train_begin(self, args, state, control, **kwargs):
        snapshot = get_memory_snapshot()
        logger.info("[MONITOR] Training started. %s", format_memory_log(snapshot, "INIT"))
        self._write_snapshot(snapshot, "train_begin")

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step > 0 and state.global_step % self.log_every_steps == 0:
            snapshot = get_memory_snapshot()
            rss = snapshot.get("system_ram", {}).get("process_rss_gb", 0)
            if rss > self._peak_rss_gb:
                self._peak_rss_gb = rss

            logger.info(
                "[MONITOR] Step %d/%d. %s | Peak RSS: %.2fGB",
                state.global_step, state.max_steps,
                format_memory_log(snapshot, f"STEP-{state.global_step}"),
                self._peak_rss_gb,
            )

            # Persist to disk so metrics survive a SLURM kill
            self._write_step_snapshot(snapshot, state, f"step_{state.global_step}")

    def on_evaluate(self, args, state, control, **kwargs):
        snapshot = get_memory_snapshot()
        logger.info("[MONITOR] Eval at step %d. %s", state.global_step, format_memory_log(snapshot, "EVAL"))

    def on_save(self, args, state, control, **kwargs):
        # Force garbage collection before save to reduce memory pressure
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        snapshot = get_memory_snapshot()
        logger.info("[MONITOR] Save at step %d. %s", state.global_step, format_memory_log(snapshot, "SAVE"))

    def on_epoch_end(self, args, state, control, **kwargs):
        # Force garbage collection at epoch boundary to prevent memory spikes
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        snapshot = get_memory_snapshot()
        logger.info(
            "[MONITOR] Epoch boundary (step %d). %s",
            state.global_step, format_memory_log(snapshot, "EPOCH-END"),
        )
        # Write both the plain epoch snapshot AND a full step-metric record
        self._write_snapshot(snapshot, f"epoch_end_step_{state.global_step}")
        self._write_step_snapshot(snapshot, state, f"epoch_end_step_{state.global_step}")

    def on_train_end(self, args, state, control, **kwargs):
        snapshot = get_memory_snapshot()
        logger.info(
            "[MONITOR] Training complete. Peak RSS: %.2fGB. %s",
            self._peak_rss_gb, format_memory_log(snapshot, "FINISH"),
        )
        # Final summary record
        self._write_step_snapshot(snapshot, state, "train_end")


# ---------------------------------------------------------------------------
# Signal handlers for crash forensics
# ---------------------------------------------------------------------------
_SIGNAL_NAMES = {}
if hasattr(signal, "SIGTERM"):
    _SIGNAL_NAMES[signal.SIGTERM] = "SIGTERM (graceful termination — likely SLURM walltime or scancel)"
if hasattr(signal, "SIGHUP"):
    _SIGNAL_NAMES[signal.SIGHUP] = "SIGHUP (hangup — SSH disconnect or session timeout)"
# SIGUSR1/SIGUSR2 are sometimes used by SLURM for pre-emption warnings
if hasattr(signal, "SIGUSR1"):
    _SIGNAL_NAMES[signal.SIGUSR1] = "SIGUSR1 (SLURM pre-emption warning)"
if hasattr(signal, "SIGUSR2"):
    _SIGNAL_NAMES[signal.SIGUSR2] = "SIGUSR2 (user-defined signal)"

_original_handlers = {}


def _signal_handler(signum, frame):
    """Log diagnostic info when receiving a termination signal."""
    sig_name = _SIGNAL_NAMES.get(signum, f"Signal {signum}")
    logger.critical("=" * 70)
    logger.critical("[CRASH FORENSICS] Received %s", sig_name)
    logger.critical("=" * 70)

    # Capture memory state at time of signal
    try:
        snapshot = get_memory_snapshot()
        logger.critical("[CRASH FORENSICS] Memory at crash:\n%s", json.dumps(snapshot, indent=2))

        # Diagnose likely cause
        ram = snapshot.get("system_ram", {})
        avail_gb = ram.get("available_gb", 999)
        rss_gb = ram.get("process_rss_gb", 0)
        total_gb = ram.get("total_gb", 999)
        pct_used = ram.get("percent_used", 0)

        if avail_gb < 5:
            logger.critical(
                "[CRASH FORENSICS] LIKELY CAUSE: System RAM exhaustion! "
                "Only %.1fGB available out of %.1fGB total (%.1f%% used). "
                "Process RSS: %.1fGB. This will trigger the OOM killer (SIGKILL).",
                avail_gb, total_gb, pct_used, rss_gb,
            )
        elif pct_used > 90:
            logger.critical(
                "[CRASH FORENSICS] WARNING: System RAM very high at %.1f%%. "
                "OOM kill is imminent if memory grows further.",
                pct_used,
            )

        if hasattr(signal, "SIGHUP") and signum == signal.SIGHUP:
            logger.critical(
                "[CRASH FORENSICS] SIGHUP usually means: SSH session timeout, "
                "terminal disconnect, or JupyterLab session expiry."
            )
        elif hasattr(signal, "SIGTERM") and signum == signal.SIGTERM:
            logger.critical(
                "[CRASH FORENSICS] SIGTERM usually means: SLURM walltime limit, "
                "scancel command, or system maintenance."
            )

        # Write crash report to disk
        _output_dir = os.environ.get("TRAINING_OUTPUT_DIR", ".")
        crash_dir = Path(_output_dir) / "monitor"
        crash_dir.mkdir(parents=True, exist_ok=True)
        crash_file = crash_dir / f"crash_{signum}_{int(time.time())}.json"
        crash_data = {
            "signal": sig_name,
            "signal_number": signum,
            "pid": os.getpid(),
            "timestamp": datetime.now().isoformat(),
            "memory_snapshot": snapshot,
        }
        crash_file.write_text(json.dumps(crash_data, indent=2) + "\n", encoding="utf-8")
        logger.critical("[CRASH FORENSICS] Crash report written to: %s", crash_file)

    except Exception as exc:
        logger.critical("[CRASH FORENSICS] Failed to capture diagnostics: %s", exc)

    # Call original handler (allows graceful shutdown)
    original = _original_handlers.get(signum)
    if original and callable(original) and original not in (signal.SIG_DFL, signal.SIG_IGN):
        original(signum, frame)
    else:
        # Default: re-raise with default handler
        signal.signal(signum, signal.SIG_DFL)
        os.kill(os.getpid(), signum)


def install_signal_handlers(output_dir: str | None = None):
    """Install signal handlers for crash forensics.

    Call this at the start of training. Handlers log memory diagnostics
    when the process receives SIGTERM or SIGHUP. SIGKILL cannot be caught
    but the periodic monitoring will show the memory trend leading up to it.

    Args:
        output_dir: Directory to write crash report JSON files.
    """
    if output_dir:
        os.environ["TRAINING_OUTPUT_DIR"] = str(output_dir)

    for sig in _SIGNAL_NAMES:
        try:
            _original_handlers[sig] = signal.getsignal(sig)
            signal.signal(sig, _signal_handler)
            logger.info("[MONITOR] Installed signal handler for %s", _SIGNAL_NAMES[sig])
        except (OSError, ValueError):
            pass  # Can't set handler for this signal (e.g., not main thread)
