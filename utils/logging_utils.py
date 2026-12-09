"""Centralized logging setup and append-safe results persistence.

Provides a configured logger factory and thread-safe JSON results file
management with file locking for concurrent access on HPC environments.

Usage:
    from utils.logging_utils import get_logger, append_result, load_results

    logger = get_logger(__name__)
    logger.info("Starting experiment")
    append_result(result_dict)
"""

try:
    import fcntl
except ImportError:
    fcntl = None
import json
import logging
import sys
from pathlib import Path


# ---------------------------------------------------------------------------
# Required keys for every result entry in all_results.json
# ---------------------------------------------------------------------------
_REQUIRED_RESULT_KEYS: frozenset[str] = frozenset({
    "experiment_id",
    "module",
    "technique",
    "language",
    "timestamp",
    "chrf",
    "bleu",
    "perplexity",
    "script_purity_output",
    "code_switch_rate",
    "peak_vram_gb",
    "inference_latency_ms_b1",
    "tokens_per_sec_b8",
    "trainable_params_M",
    "trainable_pct",
    "train_time_hrs",
    "notes",
})

_OPTIONAL_RESULT_KEYS: frozenset[str] = frozenset({
    "bertscore_f1",
    "comet_score",
    "llm_judge_score",
    "llm_judge_breakdown",
    "llm_judge_thinking_logged",
    "generation_byte_fallback_rate",
    "prompt_sensitivity_delta",
    "prompt_sensitivity_mean_acc",
    # English retention benchmarks (catastrophic forgetting)
    "mmlu_accuracy",
    "mmlu_category_scores",
    "mgsm_en_accuracy",
    "gpqa_accuracy",
})


import os
import datetime

_LOGGING_SETUP = False


def setup_logging(module: str, log_filename_prefix: str) -> None:
    """Set up consolidated logging for the active module run.

    Creates:
    - results/module_<idx>_<name>/logs/module_<idx>_<name>_<timestamp>.log
    - results/pipeline_<timestamp>.log

    Args:
        module: The directory name of the active module under results,
            e.g. "module_0_prestudy".
        log_filename_prefix: The prefix of the consolidated log file,
            e.g. "module_0_prestudy".
    """
    global _LOGGING_SETUP
    if _LOGGING_SETUP:
        return

    # Get or generate timestamp
    timestamp = os.environ.get("PIPELINE_RUN_TIMESTAMP")
    if not timestamp:
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        os.environ["PIPELINE_RUN_TIMESTAMP"] = timestamp

    # Create module logs directory
    log_dir = Path("results") / module / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    # Create main results directory for pipeline.log
    Path("results").mkdir(parents=True, exist_ok=True)

    module_log_file = log_dir / f"{log_filename_prefix}_{timestamp}.log"
    pipeline_log_file = Path("results") / f"pipeline_{timestamp}.log"

    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)

    # Remove existing handlers to avoid duplicates
    for h in list(root_logger.handlers):
        root_logger.removeHandler(h)

    formatter = logging.Formatter(
        "[%(asctime)s][%(name)s][%(levelname)s] %(message)s"
    )

    # Stream Handler (console)
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)

    # Module Log File Handler
    try:
        mod_handler = logging.FileHandler(module_log_file, encoding="utf-8")
        mod_handler.setLevel(logging.INFO)
        mod_handler.setFormatter(formatter)
        root_logger.addHandler(mod_handler)
    except Exception as exc:
        sys.stderr.write(f"Warning: Could not create module log file: {exc}\n")

    # Pipeline Log File Handler
    try:
        pipe_handler = logging.FileHandler(pipeline_log_file, encoding="utf-8")
        pipe_handler.setLevel(logging.INFO)
        pipe_handler.setFormatter(formatter)
        root_logger.addHandler(pipe_handler)
    except Exception as exc:
        sys.stderr.write(f"Warning: Could not create pipeline log file: {exc}\n")

    _LOGGING_SETUP = True


def get_logger(name: str) -> logging.Logger:
    """Return a logger configured with a standard format and stdout handler.

    Ensures that duplicate handlers are never attached, even when called
    multiple times with the same *name*.

    Args:
        name: Hierarchical logger name (typically ``__name__``).

    Returns:
        A ``logging.Logger`` instance at INFO level.
    """
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)

    root_logger = logging.getLogger()
    if root_logger.handlers:
        for h in list(logger.handlers):
            logger.removeHandler(h)
    elif not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setLevel(logging.INFO)
        formatter = logging.Formatter(
            "[%(asctime)s][%(name)s][%(levelname)s] %(message)s"
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)

    return logger


def append_result(
    result: dict,
    results_path: str = "results/all_results.json",
) -> None:
    """Append one result dict to the JSON array at *results_path*.

    The function acquires an exclusive file lock via ``fcntl`` on a
    companion ``.lock`` file so that concurrent writers on the same HPC
    node never corrupt the results file.

    Args:
        result: A dict whose keys must be a superset of the schema
            defined in ``_REQUIRED_RESULT_KEYS``.
        results_path: Filesystem path (relative or absolute) to the
            JSON array file.  Parent directories are created if absent.

    Raises:
        ValueError: If *result* is missing any required keys.
        PermissionError: If the results file or lock file cannot be
            opened for writing.
    """
    logger = get_logger(__name__)

    # --- Validate required keys ------------------------------------------------
    missing = _REQUIRED_RESULT_KEYS - set(result.keys())
    if missing:
        raise ValueError(
            f"Result dict is missing required keys: {sorted(missing)}"
        )

    # --- Default optional keys -------------------------------------------------
    for key in _OPTIONAL_RESULT_KEYS:
        result.setdefault(key, None)

    path = Path(results_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = Path(f"{results_path}.lock")

    lock_fd = None
    try:
        # Acquire exclusive lock on a separate .lock file.
        if fcntl is not None:
            lock_fd = open(lock_path, "w", encoding="utf-8")  # noqa: SIM115
            fcntl.flock(lock_fd, fcntl.LOCK_EX)

        # Read existing array.
        results: list[dict] = []
        if path.exists() and path.stat().st_size > 0:
            try:
                results = json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                logger.warning(
                    "Malformed JSON at %s — starting fresh array.", path
                )
                results = []

        # Update existing entry with the same experiment_id to prevent duplicates, otherwise append
        updated = False
        for idx, r in enumerate(results):
            if r.get("experiment_id") == result["experiment_id"]:
                results[idx] = result
                updated = True
                break
        if not updated:
            results.append(result)
            
        path.write_text(
            json.dumps(results, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        logger.info("Result saved/updated: %s → %s", result["experiment_id"], path)

    except PermissionError as exc:
        raise PermissionError(
            f"Cannot write to results file {path}: {exc}"
        ) from exc
    finally:
        if lock_fd is not None and fcntl is not None:
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
            lock_fd.close()


def load_results(
    results_path: str = "results/all_results.json",
) -> list[dict]:
    """Read and return the results array from *results_path*.

    Args:
        results_path: Path to the JSON array file.

    Returns:
        A list of result dicts.  Returns ``[]`` if the file does not
        exist.

    Raises:
        json.JSONDecodeError: If the file exists but contains malformed
            JSON (the error message includes the file path for context).
    """
    path = Path(results_path)
    if not path.exists():
        return []

    text = path.read_text(encoding="utf-8")
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise json.JSONDecodeError(
            f"Malformed JSON in {path}: {exc.msg}",
            exc.doc,
            exc.pos,
        ) from exc
    return data
