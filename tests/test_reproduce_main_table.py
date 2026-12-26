"""Tests for scripts/reproduce_main_table.py."""

from __future__ import annotations

from pathlib import Path

import pytest

from scripts.reproduce_main_table import (
    check_readme_table,
    format_main_table,
    load_main_table_rows,
)


def test_reproduced_table_matches_readme_and_saved_values() -> None:
    rows = load_main_table_rows()
    assert len(rows) == 6
    table = format_main_table(rows)
    assert check_readme_table(table)
    assert "| E1 features (56) | HistGB, 5 seeds | 0.9558 ± 0.0002 | 0.6393 ± 0.0014 | 0.6722 ± 0.0102 |" in table
    assert "| CNN-4 | 3-seed mean | 0.9879 ± 0.0013 | 0.6659 ± 0.0440 | 0.5661 ± 0.0264 |" in table
    assert "**0.8965 ± 0.0017**" in table
    assert "**0.7620 ± 0.0021**" in table
    assert "**0.9918**" in table


def test_missing_summary_table_fails(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_main_table_rows(root=tmp_path)
