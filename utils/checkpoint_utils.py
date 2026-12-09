"""Checkpoint path construction and existence checks.

Provides deterministic path generation for model checkpoints across all
modules and techniques, plus validation that a checkpoint directory
contains the expected model artifacts.

Usage:
    from utils.checkpoint_utils import get_checkpoint_path, checkpoint_exists
"""

import pathlib
import re

from utils.logging_utils import get_logger

logger = get_logger(__name__)


_MODULE_MAP = {
    0: "module_0_prestudy",
    1: "module_1_monolingual_ft",
    2: "module_2_sequential_ft",
    3: "module_3_multilingual_fusion",
}


def get_checkpoint_path(
    module: int,
    technique: str,
    language: str,
    base_dir: str = "results",
) -> pathlib.Path:
    """Construct the canonical checkpoint directory path.

    The returned path follows the convention
    ``{base_dir}/finetuned_models/{module_folder}/{technique}_{language}``.

    Args:
        module: Experiment module number (0, 1, 2, or 3).
        technique: Fine-tuning technique identifier (e.g. ``"lora"``).
        language: Language name (e.g. ``"kannada"``).
        base_dir: Root directory for all result artefacts.

    Returns:
        A ``pathlib.Path`` pointing to the checkpoint directory.
    """
    module_folder = _MODULE_MAP.get(module, f"module_{module}")
    return pathlib.Path(base_dir) / "finetuned_models" / module_folder / f"{technique}_{language}"


def checkpoint_exists(
    module: int,
    technique: str,
    language: str,
    base_dir: str = "results",
) -> bool:
    """Check whether a valid checkpoint exists at the canonical path.

    A checkpoint is considered valid if the directory exists **and**
    contains at least one of the following marker files:

    - ``config.json``
    - ``adapter_config.json``
    - ``adapter_model.safetensors``
    - any file matching ``*.safetensors``

    Args:
        module: Experiment module number.
        technique: Fine-tuning technique identifier.
        language: Language name.
        base_dir: Root directory for result artefacts.

    Returns:
        ``True`` if a valid checkpoint is found, ``False`` otherwise.
    """
    ckpt_path = get_checkpoint_path(module, technique, language, base_dir)
    if not ckpt_path.exists() or not ckpt_path.is_dir():
        return False

    marker_files = {"config.json", "adapter_config.json", "adapter_model.safetensors"}
    for child in ckpt_path.iterdir():
        if child.name in marker_files:
            return True
        if child.suffix == ".safetensors":
            return True

    return False


def _is_checkpoint_valid(checkpoint_path: pathlib.Path) -> bool:
    """Check whether a checkpoint directory contains the required files.

    A checkpoint is considered valid if it contains ``trainer_state.json``,
    which is the last file written during a HuggingFace Trainer save.
    If this file is missing, the checkpoint was likely corrupted by a
    mid-save crash (e.g. disk full, OOM, signal).

    Args:
        checkpoint_path: Path to a ``checkpoint-{N}`` directory.

    Returns:
        ``True`` if the checkpoint appears complete, ``False`` otherwise.
    """
    trainer_state = checkpoint_path / "trainer_state.json"
    return trainer_state.exists()


def get_latest_checkpoint(
    checkpoint_dir: str | pathlib.Path,
) -> pathlib.Path | None:
    """Find the latest *valid* ``checkpoint-{N}`` subdirectory by step number.

    Scans *checkpoint_dir* for subdirectories whose names match
    ``checkpoint-{N}`` where *N* is a positive integer.  Returns the
    path with the largest *N* that passes integrity validation
    (i.e. contains ``trainer_state.json``).

    Corrupted checkpoints (from mid-save crashes) are logged and skipped
    so the next most recent valid checkpoint is returned instead.

    Args:
        checkpoint_dir: Parent directory to scan.

    Returns:
        A ``pathlib.Path`` to the latest valid checkpoint subdirectory,
        or ``None`` if no valid checkpoints exist.
    """
    ckpt_dir = pathlib.Path(checkpoint_dir)
    if not ckpt_dir.exists() or not ckpt_dir.is_dir():
        return None

    pattern = re.compile(r"^checkpoint-(\d+)$")
    candidates: list[tuple[int, pathlib.Path]] = []

    for child in ckpt_dir.iterdir():
        if not child.is_dir():
            continue
        match = pattern.match(child.name)
        if match:
            step_num = int(match.group(1))
            candidates.append((step_num, child))

    if not candidates:
        return None

    # Sort descending by step number so we try the latest first
    candidates.sort(key=lambda x: x[0], reverse=True)

    for step_num, ckpt_path in candidates:
        if _is_checkpoint_valid(ckpt_path):
            return ckpt_path
        else:
            logger.warning(
                "Skipping corrupted checkpoint %s "
                "(missing trainer_state.json — likely from a mid-save crash). "
                "Delete it manually to free disk space: rm -rf %s",
                ckpt_path.name,
                ckpt_path,
            )

    return None


def cleanup_corrupted_checkpoints(
    checkpoint_dir: str | pathlib.Path,
) -> list[pathlib.Path]:
    """Remove checkpoint directories that failed to save completely.

    Scans for ``checkpoint-{N}`` subdirectories missing ``trainer_state.json``
    and deletes them.  This is useful after a crash to reclaim disk space
    and prevent resume failures.

    Args:
        checkpoint_dir: Parent directory containing checkpoint subdirectories.

    Returns:
        List of paths that were removed.
    """
    import shutil

    ckpt_dir = pathlib.Path(checkpoint_dir)
    if not ckpt_dir.exists() or not ckpt_dir.is_dir():
        return []

    pattern = re.compile(r"^checkpoint-(\d+)$")
    removed: list[pathlib.Path] = []

    for child in ckpt_dir.iterdir():
        if not child.is_dir():
            continue
        if not pattern.match(child.name):
            continue
        if not _is_checkpoint_valid(child):
            logger.warning("Removing corrupted checkpoint: %s", child)
            shutil.rmtree(child, ignore_errors=True)
            removed.append(child)

    return removed
