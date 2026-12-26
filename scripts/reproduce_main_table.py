"""Reproduce the six-row README main table from saved summary CSVs.

Reads only machine-readable result tables under ``reports/``; it does not train
a model, read images, or require challenge data. Run from the repository root:

    python scripts/reproduce_main_table.py
    python scripts/reproduce_main_table.py --check
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
README_PATH = ROOT / "README.md"
SETTINGS: tuple[str, ...] = ("MIXED", "D1_TO_D2", "D2_TO_D1")
REQUIRED_COLUMNS = ("setting", "feature_set", "test_roc_auc_mean", "test_roc_auc_sd")
CNN_REQUIRED_COLUMNS = ("setting", "roc_auc_mean", "roc_auc_sd")
ENSEMBLE_REQUIRED_COLUMNS = ("setting", "arm", "test_roc_auc")
COMBINED_REQUIRED_COLUMNS = ("setting", "rule", "roc_auc")

MULTISEED_PATH = ROOT / "reports/lens_physics_v3/multiseed/multiseed_auc_summary.csv"
CNN_PATH = ROOT / "reports/cnn_v3_multiseed/multiseed_cnn_summary.csv"
ENSEMBLE_PATH = ROOT / "reports/lens_physics_v3/ensemble/ensemble_summary.csv"
COMBINED_PATH = ROOT / "reports/lens_physics_v3/combined_pipeline/combined_summary.csv"


def _read_csv(path: Path, required: tuple[str, ...]) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing saved summary table: {path}")
    frame = pd.read_csv(path)
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"{path} is missing columns: {missing}")
    return frame


def _lookup(
    frame: pd.DataFrame,
    filters: dict[str, Any],
    value_column: str,
    source: str,
) -> float:
    mask = pd.Series(True, index=frame.index)
    for column, expected in filters.items():
        mask &= frame[column].astype(str) == str(expected)
    selected = frame.loc[mask, value_column]
    if len(selected) != 1:
        raise ValueError(
            f"Expected one {value_column} row in {source} for {filters}, got {len(selected)}"
        )
    value = float(selected.iloc[0])
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"ROC-AUC outside [0, 1] in {source} for {filters}: {value}")
    return value


def _mean_sd(mean: float, sd: float) -> str:
    return f"{mean:.4f} ± {sd:.4f}"


def load_main_table_rows(root: Path = ROOT) -> list[dict[str, Any]]:
    """Load and format the six README main-table rows from saved CSVs."""
    multiseed = _read_csv(root / MULTISEED_PATH.relative_to(ROOT), REQUIRED_COLUMNS)
    cnn = _read_csv(root / CNN_PATH.relative_to(ROOT), CNN_REQUIRED_COLUMNS)
    ensemble = _read_csv(root / ENSEMBLE_PATH.relative_to(ROOT), ENSEMBLE_REQUIRED_COLUMNS)
    combined = _read_csv(root / COMBINED_PATH.relative_to(ROOT), COMBINED_REQUIRED_COLUMNS)

    rows: list[dict[str, Any]] = []
    feature_specs = (
        ("E1 features (56)", "HistGB, 5 seeds", "e1_56"),
        ("Physics-informed (115)", "HistGB, 5 seeds", "lens_115"),
        ("Physics core (90)", "HistGB, 5 seeds", "lens_physics_core"),
    )
    for label, scope, feature_set in feature_specs:
        cells = {}
        for setting in SETTINGS:
            base = {"setting": setting, "feature_set": feature_set}
            mean = _lookup(multiseed, base, "test_roc_auc_mean", "multiseed_auc_summary.csv")
            sd = _lookup(multiseed, base, "test_roc_auc_sd", "multiseed_auc_summary.csv")
            cells[setting] = _mean_sd(mean, sd)
        rows.append({"model": label, "scope": scope, "cells": cells})

    cnn_cells = {}
    for setting in SETTINGS:
        base = {"setting": setting}
        mean = _lookup(cnn, base, "roc_auc_mean", "multiseed_cnn_summary.csv")
        sd = _lookup(cnn, base, "roc_auc_sd", "multiseed_cnn_summary.csv")
        cnn_cells[setting] = _mean_sd(mean, sd)
    rows.append({"model": "CNN-4", "scope": "3-seed mean", "cells": cnn_cells})

    fusion_cells = {
        setting: f"{_lookup(ensemble, {'setting': setting, 'arm': 'rank_fusion_w0.5'}, 'test_roc_auc', 'ensemble_summary.csv'):.4f}"
        for setting in SETTINGS
    }
    rows.append(
        {
            "model": "CNN + physics fusion (w = 0.5)",
            "scope": "Seed-42 CNN + seed-42 HistGB",
            "cells": fusion_cells,
        }
    )

    agreement_cells = {
        setting: f"{_lookup(combined, {'setting': setting, 'rule': 'agreement_plain'}, 'roc_auc', 'combined_summary.csv'):.4f}"
        for setting in SETTINGS
    }
    rows.append(
        {
            "model": "3-seed TTA CNN + physics (agreement)",
            "scope": "3-seed TTA CNN + seed-42 HistGB",
            "cells": agreement_cells,
        }
    )
    return rows


def _cell_numeric(cell: str) -> float:
    match = re.match(r"([0-9]*\.[0-9]+)", cell.lstrip("*"))
    if not match:
        raise ValueError(f"Cannot parse numeric cell value: {cell!r}")
    return float(match.group(1))


def format_main_table(rows: list[dict[str, Any]]) -> str:
    """Format rows as the README Markdown table, bolding the best AUC per column."""
    best_by_setting = {
        setting: max(_cell_numeric(row["cells"][setting]) for row in rows)
        for setting in SETTINGS
    }
    lines = [
        "| Model | Seeds / scope | MIXED | D1_TO_D2 | D2_TO_D1 |",
        "|---|---|---|---|---|",
    ]
    for row in rows:
        cells = []
        for setting in SETTINGS:
            cell = row["cells"][setting]
            if _cell_numeric(cell) == best_by_setting[setting]:
                cell = f"**{cell}**"
            cells.append(cell)
        lines.append(f"| {row['model']} | {row['scope']} | {' | '.join(cells)} |")
    return "\n".join(lines)


def check_readme_table(table: str, readme_path: Path = README_PATH) -> bool:
    """Return True if ``table`` appears verbatim in the README."""
    if not readme_path.exists():
        return False
    text = readme_path.read_text(encoding="utf-8").replace("\r\n", "\n")
    return table in text


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Exit non-zero unless the generated table appears verbatim in README.md.",
    )
    args = parser.parse_args(argv)
    table = format_main_table(load_main_table_rows())
    print(table)
    if args.check and not check_readme_table(table):
        print("README main table does not match the saved summary CSVs.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
