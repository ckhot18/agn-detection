"""Assemble one definitive results table with uncertainty for raw_v3.

Sources (all produced by committed, reproducible scripts):

- ``multiseed/multiseed_auc_summary.csv``: HistGB, five seeds, four feature sets.
- ``lens_v3_summary.csv``: seed-42 benchmark for every model and feature set.
- ``cnn_v3_results.json``: CNN-4 seed-42 AUC with stratified bootstrap CI.
- ``ensemble/ensemble_summary.csv``: rank fusion AUC with bootstrap CI.
- ``ensemble/ensemble_weight_sweep.csv``: fusion weight sweep.

Feature-model rows report mean ± SD over five seeds with a 95% t-interval
(``t(0.975, df=4) * SD / sqrt(5)``).  Single-seed CNN/fusion rows report the
stratified bootstrap 95% interval.  The script also computes fusion diagnostics
(Spearman correlation between member scores) and the best worst-case weight.

Outputs (``reports/lens_physics_v3/definitive``)::

    definitive_results.csv
    DEFINITIVE_RESULTS.md
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, t

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src",):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

SETTINGS: tuple[str, ...] = ("MIXED", "D1_TO_D2", "D2_TO_D1")
FEATURE_LABELS: dict[str, str] = {
    "e1_56": "E1 historical",
    "lens_physics_core": "Physics core (90)",
    "lens_115": "Physics full (115)",
    "e1_lens_171": "E1 + physics (171)",
}
CNN_TEMPLATES: dict[str, str] = {
    "MIXED": "experiments/cnn_v3/cnn4/MIXED/seed_42/test_predictions.parquet",
    "D1_TO_D2": "experiments/cnn_v3/cnn4/D1_TO_D2/seed_42/test_predictions.parquet",
    "D2_TO_D1": "experiments/cnn_v3/cnn4/D2_TO_D1/seed_42/test_predictions.parquet",
}
LENS_TEMPLATE = "experiments/lens_v3/{setting}/lens_115/hist_gb/test_predictions.parquet"


def t_confidence_interval(mean: float, sd: float, n: int, level: float = 0.95) -> tuple[float, float]:
    """Return a two-sided t-interval for a mean with unknown variance."""
    if n < 2:
        return float("nan"), float("nan")
    half = float(t.ppf(0.5 + level / 2.0, df=n - 1)) * sd / np.sqrt(n)
    return mean - half, mean + half


def best_worst_case_weight(sweep_df: pd.DataFrame, settings: tuple[str, ...] = ("D1_TO_D2", "D2_TO_D1")) -> tuple[float, float]:
    """Return the weight maximising the minimum AUC across the given settings."""
    pivot = sweep_df.pivot(index="lens_weight", columns="setting", values="roc_auc")
    worst_case = pivot[list(settings)].min(axis=1)
    best_weight = float(worst_case.idxmax())
    return best_weight, float(worst_case.max())


def feature_multiseed_table(multiseed_df: pd.DataFrame) -> pd.DataFrame:
    """Collapse five-seed AUCs into mean, SD, and 95% t-interval rows."""
    rows: list[dict[str, Any]] = []
    for feature_set, label in FEATURE_LABELS.items():
        for setting in SETTINGS:
            sub = multiseed_df[
                (multiseed_df["feature_set"] == feature_set) & (multiseed_df["setting"] == setting)
            ]
            if sub.empty:
                continue
            row = sub.iloc[0]
            mean, sd, n = float(row["test_roc_auc_mean"]), float(row["test_roc_auc_sd"]), int(row["n_seeds"])
            low, high = t_confidence_interval(mean, sd, n)
            rows.append(
                {
                    "model": label,
                    "feature_set": feature_set,
                    "setting": setting,
                    "n_seeds": n,
                    "roc_auc_mean": round(mean, 4),
                    "roc_auc_sd": round(sd, 4),
                    "ci95_low": round(low, 4),
                    "ci95_high": round(high, 4),
                    "uncertainty": "5-seed t-interval",
                }
            )
    return pd.DataFrame(rows)


def cnn_and_fusion_table(
    cnn_results: dict[str, Any], ensemble_df: pd.DataFrame
) -> pd.DataFrame:
    """Extract seed-42 CNN and fusion AUCs with their bootstrap intervals."""
    cnn_by_setting = {
        r["setting"]: r["test"]
        for r in cnn_results["results"]
        if r["config_name"] == "cnn4" and r["seed"] == 42
    }
    rows: list[dict[str, Any]] = []
    for setting in SETTINGS:
        cnn = cnn_by_setting.get(setting)
        if cnn is None:
            continue
        rows.append(
            {
                "model": "CNN-4",
                "feature_set": "cnn4",
                "setting": setting,
                "n_seeds": 1,
                "roc_auc_mean": round(float(cnn["roc_auc"]), 4),
                "roc_auc_sd": float("nan"),
                "ci95_low": round(float(cnn["roc_auc_ci95"]["ci95_low"]), 4),
                "ci95_high": round(float(cnn["roc_auc_ci95"]["ci95_high"]), 4),
                "uncertainty": "bootstrap CI (single seed)",
            }
        )
        fusion = ensemble_df[(ensemble_df["setting"] == setting) & (ensemble_df["arm"] == "rank_fusion_w0.5")]
        if not fusion.empty:
            row = fusion.iloc[0]
            rows.append(
                {
                    "model": "CNN + physics fusion",
                    "feature_set": "rank_fusion_w0.5",
                    "setting": setting,
                    "n_seeds": 1,
                    "roc_auc_mean": round(float(row["test_roc_auc"]), 4),
                    "roc_auc_sd": float("nan"),
                    "ci95_low": round(float(row["test_roc_auc_ci_low"]), 4),
                    "ci95_high": round(float(row["test_roc_auc_ci_high"]), 4),
                    "uncertainty": "bootstrap CI (single seed)",
                }
            )
    return pd.DataFrame(rows)


def fusion_diagnostics(
    cnn_templates: dict[str, str], lens_template: str
) -> pd.DataFrame:
    """Compute member AUCs and score correlation for each fusion setting."""
    rows: list[dict[str, Any]] = []
    for setting in SETTINGS:
        cnn = pd.read_parquet(ROOT / cnn_templates[setting])[["object_id", "prob"]]
        lens = pd.read_parquet(ROOT / lens_template.format(setting=setting))[
            ["object_id", "prob"]
        ]
        merged = lens.merge(cnn, on="object_id", suffixes=("_lens", "_cnn"), validate="one_to_one")
        rho = float(spearmanr(merged["prob_lens"], merged["prob_cnn"]).statistic)
        rows.append({"setting": setting, "spearman_rho_members": round(rho, 4), "n_objects": int(len(merged))})
    return pd.DataFrame(rows)


def write_markdown(
    table: pd.DataFrame,
    diagnostics: pd.DataFrame,
    best_weight: tuple[float, float],
    path: Path,
) -> None:
    """Write the definitive results table and fusion diagnostics as Markdown."""
    lines = [
        "# Definitive raw_v3 Results",
        "",
        "Feature models: five-seed HistGB mean ± SD [95% t-interval].",
        "CNN-4 and rank fusion: seed 42 AUC [stratified bootstrap 95% CI].",
        "All rows use the identical frozen `splits_v3.json` protocol.",
        "",
        "| Model | Setting | Seeds | ROC-AUC | Uncertainty | 95% interval |",
        "|---|---|---|---|---|---|",
    ]
    order = {label: i for i, label in enumerate(
        ["E1 historical", "Physics core (90)", "Physics full (115)", "E1 + physics (171)", "CNN-4", "CNN + physics fusion"]
    )}
    for _, row in table.sort_values(["model", "setting"], key=lambda s: s.map(order) if s.name == "model" else s).iterrows():
        value = f"{row['roc_auc_mean']:.4f}"
        if not np.isnan(row["roc_auc_sd"]):
            value = f"{row['roc_auc_mean']:.4f} ± {row['roc_auc_sd']:.4f}"
        lines.append(
            f"| {row['model']} | {row['setting']} | {row['n_seeds']} | {value} | "
            f"{row['uncertainty']} | {row['ci95_low']:.4f}–{row['ci95_high']:.4f} |"
        )
    lines += [
        "",
        "## Fusion diagnostics",
        "",
        "| Setting | Spearman ρ between CNN and feature scores |",
        "|---|---|",
    ]
    for _, row in diagnostics.iterrows():
        lines.append(f"| {row['setting']} | {row['spearman_rho_members']:.3f} |")
    lines += [
        "",
        f"Best worst-case fusion weight across `D1_TO_D2` and `D2_TO_D1`: "
        f"**w = {best_weight[0]:.1f}** (worst-case AUC {best_weight[1]:.4f}).",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    """CLI entry point for assembling the definitive results table."""
    parser = argparse.ArgumentParser(description="Assemble definitive raw_v3 results.")
    parser.add_argument(
        "--report-dir", type=Path, default=Path("reports/lens_physics_v3")
    )
    parser.add_argument(
        "--cnn-results", type=Path, default=Path("reports/cnn_v3/cnn_v3_results.json")
    )
    args = parser.parse_args()

    report_dir = args.report_dir
    out_dir = report_dir / "definitive"
    out_dir.mkdir(parents=True, exist_ok=True)

    multiseed_df = pd.read_csv(report_dir / "multiseed/multiseed_auc_summary.csv")
    ensemble_df = pd.read_csv(report_dir / "ensemble/ensemble_summary.csv")
    sweep_df = pd.read_csv(report_dir / "ensemble/ensemble_weight_sweep.csv")
    cnn_results = json.loads(args.cnn_results.read_text(encoding="utf-8"))

    table = pd.concat(
        [feature_multiseed_table(multiseed_df), cnn_and_fusion_table(cnn_results, ensemble_df)],
        ignore_index=True,
    )
    table.to_csv(out_dir / "definitive_results.csv", index=False)

    diagnostics = fusion_diagnostics(CNN_TEMPLATES, LENS_TEMPLATE)
    diagnostics.to_csv(out_dir / "fusion_diagnostics.csv", index=False)
    best_weight = best_worst_case_weight(sweep_df)
    write_markdown(table, diagnostics, best_weight, out_dir / "DEFINITIVE_RESULTS.md")
    print(table.to_string(index=False))
    print(diagnostics.to_string(index=False))
    print(f"Best worst-case fusion weight: {best_weight}")


if __name__ == "__main__":
    main()
