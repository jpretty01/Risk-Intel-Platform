"""
utils.py - Shared utility functions for Program Risk AI.

Why this module exists:
    Small helper functions that are used across multiple modules belong here
    rather than being duplicated or placed in domain-specific modules. Keeping
    them centralized makes testing easier and avoids circular imports.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def generate_run_id() -> str:
    """
    Generate a short, unique run identifier.

    We use UUID4 (random) truncated to 8 hex characters. This is short enough
    to be human-readable in filenames while having negligible collision probability
    for the number of runs this system will realistically produce.

    Returns:
        8-character hex string, e.g. "a3f2c1b0"
    """
    return uuid.uuid4().hex[:8]


def utc_now_iso() -> str:
    """
    Return the current UTC time as an ISO 8601 string.
    Always use UTC to avoid timezone ambiguity in run logs.
    """
    return datetime.now(tz=timezone.utc).isoformat()


def get_git_hash() -> str | None:
    """
    Attempt to get the current git commit hash for traceability.

    Including the git hash in run metadata makes it possible to reproduce
    any run by checking out the exact commit that produced it.

    Returns:
        Short (8-char) git hash string, or None if git is unavailable or
        the directory is not a git repository.
    """
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if result.returncode == 0:
            return result.stdout.strip()
    except (subprocess.TimeoutExpired, FileNotFoundError, OSError):
        pass
    return None


def hash_file(path: Path) -> str:
    """
    Compute the SHA-256 hash of a file's contents.

    Used to fingerprint data files so we can detect if the training data
    has changed between runs without storing the full file in the run log.

    Args:
        path: Path to the file to hash.

    Returns:
        Hex-encoded SHA-256 digest string.

    Raises:
        FileNotFoundError: If the file does not exist.
    """
    sha256 = hashlib.sha256()
    with open(path, "rb") as f:
        # Read in chunks to handle large files without loading into memory.
        for chunk in iter(lambda: f.read(65536), b""):
            sha256.update(chunk)
    return sha256.hexdigest()


def hash_dataframe(df: pd.DataFrame) -> str:
    """
    Compute a deterministic hash of a DataFrame's contents.

    We hash the CSV representation of the first 1000 rows and the shape,
    which is fast and sufficient to detect meaningful data changes.

    Args:
        df: DataFrame to hash.

    Returns:
        Hex-encoded SHA-256 digest string.
    """
    # Use a fixed number of rows to keep this fast for large DataFrames.
    sample = df.head(1000).to_csv(index=False)
    shape_str = f"{df.shape[0]}x{df.shape[1]}"
    content = f"{shape_str}:{sample}"
    return hashlib.sha256(content.encode("utf-8")).hexdigest()[:16]


def ensure_dir(path: Path) -> Path:
    """
    Create a directory (and all parents) if it does not exist.

    Args:
        path: Directory path to create.

    Returns:
        The same path, for chaining.
    """
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_json(data: dict[str, Any], path: Path, indent: int = 2) -> None:
    """
    Save a dictionary as a pretty-printed JSON file.

    Args:
        data: Dictionary to serialize.
        path: Output file path.
        indent: JSON indentation level.
    """
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=indent, default=_json_serializer)


def load_json(path: Path) -> dict[str, Any]:
    """
    Load a JSON file and return its contents as a dict.

    Args:
        path: Path to the JSON file.

    Returns:
        Parsed dictionary.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the file is not valid JSON.
    """
    if not path.exists():
        raise FileNotFoundError(f"JSON file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _json_serializer(obj: Any) -> Any:
    """
    Custom JSON serializer for types not handled by the default encoder.
    Used as the `default` argument to json.dump.
    """
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, datetime):
        return obj.isoformat()
    raise TypeError(f"Object of type {type(obj)} is not JSON serializable")


def clip_probability(p: float) -> float:
    """
    Clip a probability value to the valid range [0.0, 1.0].

    Floating-point arithmetic can occasionally produce values slightly
    outside this range; clipping prevents downstream errors.

    Args:
        p: Probability value.

    Returns:
        Clipped probability in [0.0, 1.0].
    """
    return float(np.clip(p, 0.0, 1.0))


def format_metric(value: float, decimals: int = 4) -> float:
    """
    Round a metric value to a fixed number of decimal places.
    Ensures consistent formatting in reports and JSON outputs.
    """
    return round(float(value), decimals)


def check_artifacts_exist(artifacts_dir: Path, required_files: list[str]) -> list[str]:
    """
    Check which required artifact files are missing from a directory.

    Used by CLI commands to give helpful error messages when a user runs
    steps out of order (e.g., trying to evaluate before training).

    Args:
        artifacts_dir: Directory to check.
        required_files: List of filenames that must exist.

    Returns:
        List of missing filenames. Empty list means all files are present.
    """
    missing = []
    for fname in required_files:
        if not (artifacts_dir / fname).exists():
            missing.append(fname)
    return missing
