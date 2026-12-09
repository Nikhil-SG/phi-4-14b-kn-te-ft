"""Shared dataset loading, prompt formatting, and text utilities.

Provides configuration loading from YAML, Phi-4 chat-template prompt
formatting, Unicode script purity computation, and JSONL I/O helpers
used across all modules of the Dravidian fine-tuning study.

Usage:
    from utils.data_utils import load_config, format_phi4_prompt, load_jsonl
"""

# Redirect Hugging Face cache directories to local workspace folders to prevent global caching
import os
from pathlib import Path
_project_root = Path(__file__).resolve().parent.parent
os.environ["HF_HOME"] = str(_project_root / "models" / ".hf_cache")
os.environ["HF_DATASETS_CACHE"] = str(_project_root / "data" / ".hf_cache")
os.environ["TRANSFORMERS_CACHE"] = str(_project_root / "models" / ".hf_cache")
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import json
import logging
from pathlib import Path

import yaml

from utils.logging_utils import get_logger

logger = get_logger(__name__)


def _ensure_model_in_model_dir(hf_token: str = "") -> None:
    """Ensure that all models and datasets are present.

    If not, downloads them to their respective locations in models/ and data/.
    Handles multi-process coordination to avoid race conditions.
    """
    model_dir = Path("models") / "phi-4"
    config_file = model_dir / "config.json"

    judge_dir = Path("models") / "sarvam-m"
    judge_config = judge_dir / "config.json"

    muril_dir = Path("models") / "muril-base-cased"
    muril_config = muril_dir / "config.json"

    mmlu_dir = Path("data") / "english" / "mmlu"
    mgsm_dir = Path("data") / "english" / "mgsm"
    gpqa_dir = Path("data") / "english" / "gpqa"

    indic_mmlu_kn_dir = Path("data") / "mmlu-indic" / "kn"
    indic_mmlu_te_dir = Path("data") / "mmlu-indic" / "te"

    def _check_all_resources_present() -> bool:
        return (
            config_file.exists() and
            judge_config.exists() and
            muril_config.exists() and
            (mmlu_dir / "test.jsonl").exists() and (mmlu_dir / "validation.jsonl").exists() and
            (mgsm_dir / "test.jsonl").exists() and (mgsm_dir / "train.jsonl").exists() and
            (gpqa_dir / "test.jsonl").exists() and
            (indic_mmlu_kn_dir / "dataset_info.json").exists() and
            (indic_mmlu_te_dir / "dataset_info.json").exists()
        )

    if _check_all_resources_present():
        return

    import os
    import time
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))

    if local_rank == 0:
        logger.info("Some base models, judge models, or datasets are missing. Initiating downloads...")
        
        # Authenticate if token provided
        if hf_token:
            try:
                from huggingface_hub import login
                logger.info("Authenticating with Hugging Face Hub using the configured hf_token...")
                login(token=hf_token)
            except Exception as e:
                logger.warning("Hugging Face login failed: %s", e)

        from huggingface_hub import snapshot_download
        import datasets as hf_datasets

        # 1. Base Model phi-4
        if not config_file.exists():
            logger.info("Base model config.json not found. Downloading microsoft/phi-4...")
            model_dir.mkdir(parents=True, exist_ok=True)
            try:
                snapshot_download(
                    repo_id="microsoft/phi-4",
                    local_dir=str(model_dir),
                    local_dir_use_symlinks=False,
                    ignore_patterns=["*.msgpack", "*.h5", "*.ot"],
                    token=hf_token if hf_token else None,
                    cache_dir=str(Path("models") / ".hf_cache"),
                )
                logger.info("Base model downloaded successfully to 'models/phi-4/'.")
            except Exception as exc:
                logger.error("Error downloading base model: %s", exc)
                raise exc

        # 2. Judge Model sarvam-m
        if not judge_config.exists():
            logger.info("Judge model config.json not found. Downloading sarvamai/sarvam-m...")
            judge_dir.mkdir(parents=True, exist_ok=True)
            try:
                snapshot_download(
                    repo_id="sarvamai/sarvam-m",
                    local_dir=str(judge_dir),
                    local_dir_use_symlinks=False,
                    ignore_patterns=["*.msgpack", "*.h5", "*.ot"],
                    token=hf_token if hf_token else None,
                    cache_dir=str(Path("models") / ".hf_cache"),
                )
                logger.info("Judge model downloaded successfully to 'models/sarvam-m/'.")
            except Exception as exc:
                logger.error("Error downloading judge model: %s", exc)
                raise exc

        # 3. MuRIL Model muril-base-cased
        if not muril_config.exists():
            logger.info("MuRIL model config.json not found. Downloading google/muril-base-cased...")
            muril_dir.mkdir(parents=True, exist_ok=True)
            try:
                snapshot_download(
                    repo_id="google/muril-base-cased",
                    local_dir=str(muril_dir),
                    local_dir_use_symlinks=False,
                    ignore_patterns=["*.msgpack", "*.h5", "*.ot"],
                    token=hf_token if hf_token else None,
                    cache_dir=str(Path("models") / ".hf_cache"),
                )
                logger.info("MuRIL model downloaded successfully to 'models/muril-base-cased/'.")
            except Exception as exc:
                logger.error("Error downloading MuRIL model: %s", exc)
                raise exc

        # 4. MMLU dataset
        if not (mmlu_dir / "test.jsonl").exists() or not (mmlu_dir / "validation.jsonl").exists():
            logger.info("MMLU dataset test/validation files not found. Downloading cais/mmlu...")
            mmlu_dir.mkdir(parents=True, exist_ok=True)
            for split, filename in [("test", "test.jsonl"), ("validation", "validation.jsonl")]:
                ds = None
                for tok in [hf_token, None]:
                    try:
                        ds = hf_datasets.load_dataset("cais/mmlu", "all", split=split, token=tok, cache_dir=str(Path("data") / ".hf_cache"))
                        break
                    except Exception:
                        try:
                            ds = hf_datasets.load_dataset("cais/mmlu", split=split, token=tok, cache_dir=str(Path("data") / ".hf_cache"))
                            break
                        except Exception:
                            continue
                if ds is None:
                    raise ValueError(f"Could not download MMLU dataset split {split}")
                ds.to_json(str(mmlu_dir / filename))
                logger.info("Cached MMLU %s split to %s.", split, mmlu_dir / filename)

        # 5. MGSM dataset
        if not (mgsm_dir / "test.jsonl").exists() or not (mgsm_dir / "train.jsonl").exists():
            logger.info("MGSM dataset test/train files not found. Downloading juletxara/mgsm...")
            mgsm_dir.mkdir(parents=True, exist_ok=True)
            for split, filename in [("test", "test.jsonl"), ("train", "train.jsonl")]:
                ds = None
                for tok in [hf_token, None]:
                    try:
                        ds = hf_datasets.load_dataset("juletxara/mgsm", "en", split=split, token=tok, cache_dir=str(Path("data") / ".hf_cache"))
                        break
                    except Exception:
                        try:
                            ds = hf_datasets.load_dataset("juletxara/mgsm", split=split, token=tok, cache_dir=str(Path("data") / ".hf_cache"))
                            break
                        except Exception:
                            continue
                if ds is None:
                    raise ValueError(f"Could not download MGSM dataset split {split}")
                ds.to_json(str(mgsm_dir / filename))
                logger.info("Cached MGSM %s split to %s.", split, mgsm_dir / filename)

        # 6. GPQA dataset
        if not (gpqa_dir / "test.jsonl").exists():
            logger.info("GPQA dataset file not found. Downloading Idavidrein/gpqa...")
            gpqa_dir.mkdir(parents=True, exist_ok=True)
            ds = None
            for tok in [hf_token, None]:
                try:
                    ds = hf_datasets.load_dataset("Idavidrein/gpqa", "gpqa_main", split="train", token=tok, cache_dir=str(Path("data") / ".hf_cache"))
                    break
                except Exception:
                    try:
                        ds = hf_datasets.load_dataset("Idavidrein/gpqa", split="train", token=tok, cache_dir=str(Path("data") / ".hf_cache"))
                        break
                    except Exception:
                        continue
            if ds is None:
                raise ValueError("Could not download GPQA dataset")
            ds.to_json(str(gpqa_dir / "test.jsonl"))
            logger.info("Cached GPQA dataset to %s.", gpqa_dir / "test.jsonl")

        # 7. IndicMMLU dataset
        if not (indic_mmlu_kn_dir / "dataset_info.json").exists() or not (indic_mmlu_te_dir / "dataset_info.json").exists():
            logger.info("IndicMMLU dataset files not found. Downloading ai4bharat/IndicMMLU...")
            for lang, target_dir in [("kn", indic_mmlu_kn_dir), ("te", indic_mmlu_te_dir)]:
                if not (target_dir / "dataset_info.json").exists():
                    ds = None
                    # Try correct name first with and without token, then fallback name
                    for name in ["ai4bharat/IndicMMLU", "ai4bharat/indic-mmlu", "sarvamai/mmlu-indic"]:
                        for tok in [hf_token, None]:
                            try:
                                ds = hf_datasets.load_dataset(name, lang, split="test", token=tok, cache_dir=str(Path("data") / ".hf_cache"))
                                break
                            except Exception:
                                continue
                        if ds is not None:
                            break
                    
                    if ds is None:
                        # Try without language config
                        for tok in [hf_token, None]:
                            try:
                                ds = hf_datasets.load_dataset("ai4bharat/IndicMMLU", split="test", token=tok, cache_dir=str(Path("data") / ".hf_cache"))
                                if "language" in ds.column_names:
                                    ds = ds.filter(lambda x: x["language"] == lang)
                                break
                            except Exception:
                                continue
                                
                    if ds is None:
                        raise ValueError(f"Could not download IndicMMLU dataset for language {lang}")
                        
                    target_dir.mkdir(parents=True, exist_ok=True)
                    ds.save_to_disk(str(target_dir))
                    logger.info("Saved IndicMMLU (%s) to %s.", lang, target_dir)

        logger.info("All base models, auxiliary models, and benchmark datasets verified/downloaded successfully.")
    else:
        # Wait for rank 0 to finish downloading all files
        logger.info("Process rank %d waiting for model/dataset downloads by rank 0...", local_rank)
        start_time = time.time()
        # Poll every 5 seconds, timeout after 30 minutes (1800s)
        while not _check_all_resources_present():
            time.sleep(5)
            if time.time() - start_time > 1800:
                raise TimeoutError("Timed out waiting for process rank 0 to download model assets.")


def load_config(path: str, download_model: bool = True) -> dict:
    """Load a YAML configuration file and return its contents as a dict.

    Args:
        path: Filesystem path to a YAML file.
        download_model: Whether to automatically download the model files
            if this is model.yaml.

    Returns:
        The parsed YAML content as a Python dict.

    Raises:
        FileNotFoundError: If *path* does not exist.
        ValueError: If the parsed YAML is not a dict (e.g. a bare list
            or scalar).
    """
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    with open(config_path, "r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)

    if not isinstance(data, dict):
        raise ValueError(
            f"Expected a YAML mapping (dict) in {config_path}, "
            f"got {type(data).__name__}"
        )

    # Automatically check and download model if config targets 'model' or 'models/phi-4'
    if download_model and config_path.name == "model.yaml":
        model_id = data.get("model_id")
        hf_token = data.get("hf_token", "")
        if model_id in ["model", "models/phi-4"]:
            _ensure_model_in_model_dir(hf_token=hf_token)

    return data


def format_phi4_prompt(
    instruction: str,
    input_text: str,
    output: str,
    include_output: bool = True,
) -> str:
    """Format a training or inference example using Phi-4's chat template.

    Phi-4 special tokens: ``<|user|>``, ``<|assistant|>``, ``<|end|>``.
    The BOS token is *not* added — the tokenizer handles that.

    Args:
        instruction: The user instruction in native script.
        input_text: Optional context string; pass ``""`` when absent.
        output: The expected assistant response.
        include_output: If ``True`` (training mode), the assistant
            response is appended with a closing ``<|end|>`` token.
            If ``False`` (inference mode), the prompt stops after
            ``<|assistant|>\\n`` so the model can generate freely.

    Returns:
        The fully formatted prompt string.
    """
    instruction = instruction.rstrip()
    input_text = input_text.rstrip()
    output = output.rstrip()

    if input_text:
        user_block = f"<|user|>\n{instruction}\n\n{input_text}<|end|>"
    else:
        user_block = f"<|user|>\n{instruction}<|end|>"

    if include_output:
        return f"{user_block}\n<|assistant|>\n{output}<|end|>"
    return f"{user_block}\n<|assistant|>\n"


def compute_script_purity(
    text: str,
    unicode_start: str,
    unicode_end: str,
) -> float:
    """Compute the fraction of non-whitespace characters in a target Unicode range.

    Args:
        text: Input text to analyse.
        unicode_start: Hex string for the start of the Unicode block
            (e.g. ``"0C80"`` for Kannada).
        unicode_end: Hex string for the end of the Unicode block
            (e.g. ``"0CFF"`` for Kannada).

    Returns:
        A float in ``[0.0, 1.0]`` representing the fraction of
        non-whitespace characters whose code point falls within
        ``[unicode_start, unicode_end]``.  Returns ``0.0`` for empty
        or whitespace-only text.
    """
    start = int(unicode_start, 16)
    end = int(unicode_end, 16)

    non_ws_chars = [ch for ch in text if not ch.isspace()]
    if not non_ws_chars:
        return 0.0

    in_range = sum(1 for ch in non_ws_chars if start <= ord(ch) <= end)
    return in_range / len(non_ws_chars)


def load_jsonl(path: str) -> list[dict]:
    """Read a UTF-8 JSONL file and return a list of dicts.

    Lines that fail ``json.loads()`` are skipped with a logged warning
    rather than raising an exception, so partial files can still be used.

    Args:
        path: Filesystem path to the JSONL file.

    Returns:
        A list of parsed dicts, one per valid line.

    Raises:
        FileNotFoundError: If *path* does not exist.
    """
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"JSONL file not found: {file_path}")

    records: list[dict] = []
    with open(file_path, "r", encoding="utf-8") as fh:
        for line_num, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                logger.warning(
                    "Skipping malformed JSON on line %d of %s",
                    line_num,
                    file_path,
                )
    return records


def save_jsonl(data: list[dict], path: str) -> None:
    """Write a list of dicts to a UTF-8 JSONL file (one JSON object per line).

    Parent directories are created if absent.

    Args:
        data: The list of dicts to serialise.
        path: Destination filesystem path.

    Raises:
        TypeError: If any item in *data* is not a dict.
        PermissionError: If the file cannot be opened for writing.
    """
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)

    for idx, item in enumerate(data):
        if not isinstance(item, dict):
            raise TypeError(
                f"Item at index {idx} is {type(item).__name__}, expected dict"
            )

    try:
        with open(file_path, "w", encoding="utf-8") as fh:
            for item in data:
                fh.write(json.dumps(item, ensure_ascii=False) + "\n")
    except PermissionError as exc:
        raise PermissionError(
            f"Cannot write JSONL file {file_path}: {exc}"
        ) from exc
