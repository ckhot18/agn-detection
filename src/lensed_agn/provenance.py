"""Small provenance helpers for reproducible experiments."""
from __future__ import annotations

import hashlib
import platform
import subprocess
import sys
import warnings
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any, Iterable


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_commit(root: str | Path) -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def git_is_dirty(root: str | Path) -> bool | None:
    """Return True if the git working tree has uncommitted changes, False if clean, None if unknown."""
    try:
        out = subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=root,
            text=True,
            stderr=subprocess.DEVNULL,
        )
        return bool(out.strip())
    except (OSError, subprocess.CalledProcessError):
        return None


def environment_versions() -> dict[str, str]:
    names = ("numpy", "pandas", "scipy", "scikit-learn", "astropy", "photutils", "joblib", "torch", "h5py")
    result = {"python": sys.version, "platform": platform.platform()}
    for name in names:
        try:
            result[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            result[name] = "not-installed"
    return result


def build_experiment_provenance(
    root: str | Path,
    *,
    script_path: str | Path | None = None,
    source_paths: Iterable[str | Path] = (),
    data_paths: Iterable[str | Path] = (),
    config: dict[str, Any] | None = None,
    seeds: dict[str, int] | list[int] | int | None = None,
    allow_dirty: bool = True,
) -> dict[str, Any]:
    """Capture reproducibility metadata for an experiment run.

    Warns when the git working tree is dirty or unavailable. Raises RuntimeError
    if ``allow_dirty=False`` and the working tree is dirty or not a git repo.
    """
    root_path = Path(root)
    commit = git_commit(root_path)
    dirty = git_is_dirty(root_path)

    warning_msg: str | None = None
    if dirty is None:
        warning_msg = "Git status unavailable; commit provenance cannot be verified."
    elif dirty:
        warning_msg = "Git working tree is dirty; results may not be reproducible from commit alone."

    if warning_msg is not None:
        if not allow_dirty:
            raise RuntimeError(warning_msg)
        warnings.warn(warning_msg, UserWarning, stacklevel=2)

    def _hash_map(paths: Iterable[str | Path]) -> dict[str, str]:
        out: dict[str, str] = {}
        for p in paths:
            path_obj = Path(p)
            if path_obj.is_file():
                out[str(p)] = sha256_file(path_obj)
        return out

    script_info: dict[str, str] | None = None
    if script_path is not None:
        sp = Path(script_path)
        script_info = {"path": str(script_path)}
        if sp.is_file():
            script_info["sha256"] = sha256_file(sp)

    return {
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": commit,
        "git_dirty": dirty,
        "dirty_warning": warning_msg,
        "script": script_info,
        "source_sha256": _hash_map(source_paths),
        "data_sha256": _hash_map(data_paths),
        "config": config or {},
        "seeds": seeds,
        "environment": environment_versions(),
    }
