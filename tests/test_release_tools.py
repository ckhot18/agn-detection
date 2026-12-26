"""Tests for release packaging and fetch/verification helpers."""

from __future__ import annotations

from pathlib import Path

import pytest

from scripts.fetch_prediction_release import extract_archive, verify_manifest
from scripts.package_prediction_release import (
    collect_heavy_files,
    package_release,
    sha256_file,
)


def test_package_and_fetch_round_trip(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    heavy = repo / "experiments" / "demo" / "predictions.parquet"
    heavy.parent.mkdir(parents=True)
    heavy.write_bytes(b"prediction-bytes")
    other = repo / "reports" / "demo" / "summary.csv"
    other.parent.mkdir(parents=True)
    other.write_text("a,b\n1,2\n", encoding="utf-8")

    files = collect_heavy_files(repo, ("experiments", "reports"))
    assert files == [Path("experiments/demo/predictions.parquet")]

    manifest, archive, rows = package_release(
        repo_root=repo,
        roots=("experiments", "reports"),
        output_dir=tmp_path / "release",
        make_archive=True,
    )
    assert len(rows) == 1
    assert archive.exists() and manifest.exists()
    assert sha256_file(heavy) == rows[0]["sha256"]

    dest = tmp_path / "restored"
    extract_archive(archive, dest)
    assert (dest / "experiments/demo/predictions.parquet").read_bytes() == b"prediction-bytes"
    assert not (dest / "reports/demo/summary.csv").exists()

    count, errors = verify_manifest(manifest, dest)
    assert count == 1 and errors == []

    (dest / "experiments/demo/predictions.parquet").write_bytes(b"tampered")
    _, errors = verify_manifest(manifest, dest)
    assert any("Size mismatch" in error for error in errors)


def test_extract_rejects_path_traversal(tmp_path: Path) -> None:
    import zipfile

    bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad, "w") as zf:
        zf.writestr("../escape.txt", "nope")
    with pytest.raises(ValueError, match="Unsafe"):
        extract_archive(bad, tmp_path / "dest")
