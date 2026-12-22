"""Tests for src/lensed_agn/provenance.py."""

from __future__ import annotations

from pathlib import Path

import pytest

from lensed_agn.provenance import build_experiment_provenance, sha256_file


def test_build_experiment_provenance_captures_hashes_and_config(tmp_path: Path) -> None:
    script = tmp_path / "run_exp.py"
    script.write_text("print('hello')\n", encoding="utf-8")
    data = tmp_path / "data.csv"
    data.write_text("a,b\n1,2\n", encoding="utf-8")

    with pytest.warns(UserWarning, match="Git status unavailable"):
        prov = build_experiment_provenance(
            tmp_path,
            script_path=script,
            source_paths=[script],
            data_paths=[data],
            config={"batch_size": 32},
            seeds={"global": 42},
            allow_dirty=True,
        )

    assert prov["git_commit"] is None
    assert prov["git_dirty"] is None
    assert prov["dirty_warning"] is not None
    assert prov["script"]["path"] == str(script)
    assert prov["script"]["sha256"] == sha256_file(script)
    assert prov["source_sha256"][str(script)] == sha256_file(script)
    assert prov["data_sha256"][str(data)] == sha256_file(data)
    assert prov["config"] == {"batch_size": 32}
    assert prov["seeds"] == {"global": 42}
    assert "python" in prov["environment"]


def test_build_experiment_provenance_strict_raises_on_unavailable_git(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="Git status unavailable"):
        build_experiment_provenance(tmp_path, allow_dirty=False)
