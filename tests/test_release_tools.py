"""Tests for release packaging and fetch/verification helpers."""

from __future__ import annotations

from pathlib import Path
import zipfile

import pytest

from scripts.fetch_prediction_release import extract_archive, verify_manifest
from scripts.package_prediction_release import (
    collect_heavy_files,
    package_release,
    plan_archive_shards,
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

    manifest, archives, rows = package_release(
        repo_root=repo,
        roots=("experiments", "reports"),
        output_dir=tmp_path / "release",
        make_archive=True,
    )
    assert len(rows) == 1
    assert len(archives) == 1
    assert archives[0].name == "prediction_artifacts.zip"
    assert archives[0].exists() and manifest.exists()
    assert sha256_file(heavy) == rows[0]["sha256"]

    dest = tmp_path / "restored"
    extract_archive(archives[0], dest)
    assert (dest / "experiments/demo/predictions.parquet").read_bytes() == b"prediction-bytes"
    assert not (dest / "reports/demo/summary.csv").exists()

    count, errors = verify_manifest(manifest, dest)
    assert count == 1 and errors == []

    (dest / "experiments/demo/predictions.parquet").write_bytes(b"tampered")
    _, errors = verify_manifest(manifest, dest)
    assert any("Size mismatch" in error for error in errors)


def test_package_release_splits_into_shards(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    for name, payload in (
        ("a.parquet", b"a" * 60),
        ("b.npy", b"b" * 60),
        ("c.joblib", b"c" * 30),
    ):
        path = repo / "experiments" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)

    files = collect_heavy_files(repo, ("experiments",))
    shards = plan_archive_shards(repo, files, max_shard_bytes=100)
    assert len(shards) == 2
    assert [len(shard) for shard in shards] == [1, 2]

    manifest, archives, rows = package_release(
        repo_root=repo,
        roots=("experiments",),
        output_dir=tmp_path / "release",
        max_shard_bytes=100,
    )
    assert len(rows) == 3
    assert [path.name for path in archives] == [
        "prediction_artifacts_part01.zip",
        "prediction_artifacts_part02.zip",
    ]
    members = []
    for archive in archives:
        with zipfile.ZipFile(archive) as zf:
            members.append(set(zf.namelist()))
    assert members[0].isdisjoint(members[1])
    assert set().union(*members) == {
        "experiments/a.parquet",
        "experiments/b.npy",
        "experiments/c.joblib",
    }

    dest = tmp_path / "restored"
    for archive in archives:
        extract_archive(archive, dest)
    count, errors = verify_manifest(manifest, dest)
    assert count == 3 and errors == []


def test_package_release_rejects_file_larger_than_shard(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    path = repo / "experiments" / "big.npy"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"x" * 200)

    with pytest.raises(ValueError, match="larger than"):
        plan_archive_shards(repo, [Path("experiments/big.npy")], 100)


def test_extract_rejects_path_traversal(tmp_path: Path) -> None:
    bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad, "w") as zf:
        zf.writestr("../escape.txt", "nope")
    with pytest.raises(ValueError, match="Unsafe"):
        extract_archive(bad, tmp_path / "dest")
