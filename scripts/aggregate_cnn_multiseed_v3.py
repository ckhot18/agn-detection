"""Aggregate multi-seed CNN predictions and evaluate the seed ensemble.

For each setting this collects every available ``seed_*/test_predictions.parquet``
under ``experiments/cnn_v3/cnn4``, checks that all seeds cover the same objects
with the same labels, and reports:

- per-seed ROC-AUC, average precision and recall at 1% FPR,
- mean +/- SD across seeds (the number that replaces the single-seed caveat),
- the seed-averaged ensemble (mean probability) and its paired bootstrap delta
  against the best individual seed.

Outputs (``reports/cnn_v3_multiseed``)::

    multiseed_cnn_summary.csv
    multiseed_cnn_per_seed.csv
    multiseed_cnn_ensemble_deltas.csv
    multiseed_cnn_results.json
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from lensed_agn.lens_evaluation import (  # noqa: E402
    compute_binary_metrics,
    paired_stratified_bootstrap_delta,
)

SEED = 42
SETTINGS: tuple[str, ...] = ("MIXED", "D1_TO_D2", "D2_TO_D1")
PREDICTION_TEMPLATE = "experiments/cnn_v3/{config}/{setting}/seed_{seed}/test_predictions.parquet"
PAIRED_METRICS: tuple[str, ...] = ("roc_auc", "average_precision", "recall_at_fpr_1pct")


def discover_seeds(root: Path, template: str, config: str, setting: str) -> list[int]:
    """Return the sorted seeds that have a saved prediction file."""
    seeds: list[int] = []
    pattern = template.format(config=config, setting=setting, seed="*")
    for path in root.glob(pattern):
        try:
            seeds.append(int(path.parent.name.split("_")[1]))
        except (IndexError, ValueError):
            continue
    return sorted(seeds)


def load_seed_predictions(
    root: Path, template: str, config: str, setting: str, seeds: list[int]
) -> dict[int, pd.DataFrame]:
    """Load each seed's predictions and verify identical coverage and labels.

    Args:
        root: Repository root.
        template: Path template with ``{config}``, ``{setting}`` and ``{seed}``.
        config: CNN configuration name.
        setting: Split setting.
        seeds: Seeds to load.

    Returns:
        Dictionary seed -> prediction table indexed by object ID.

    Raises:
        ValueError: If a seed is missing or the tables disagree on IDs/labels.
    """
    tables: dict[int, pd.DataFrame] = {}
    reference_ids: list[str] | None = None
    reference_labels: np.ndarray | None = None
    for seed in seeds:
        path = root / template.format(config=config, setting=setting, seed=seed)
        if not path.is_file():
            raise ValueError(f"Missing prediction file for seed {seed}: {path}")
        frame = pd.read_parquet(path).set_index("object_id")
        if frame.index.duplicated().any():
            raise ValueError(f"Seed {seed} has duplicate object IDs")
        ids = frame.index.tolist()
        labels = frame["label"].to_numpy(dtype=int)
        if reference_ids is None:
            reference_ids, reference_labels = ids, labels
        elif ids != reference_ids:
            raise ValueError(f"Seed {seed} covers different objects or a different order")
        elif not np.array_equal(labels, reference_labels):
            raise ValueError(f"Seed {seed} disagrees on labels")
        tables[seed] = frame
    if not tables:
        raise ValueError("No seeds supplied")
    return tables


def summarize_multiseed(
    tables: dict[int, pd.DataFrame],
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, np.ndarray]]:
    """Compute per-seed metrics, mean +/- SD, and the seed-averaged ensemble.

    Args:
        tables: seed -> prediction table (same objects and labels).

    Returns:
        ``(per_seed_df, summary_df, ensemble_probs)`` where ``ensemble_probs``
        maps ``{"prob": ..., "label": ...}`` to arrays.
    """
    seeds = sorted(tables)
    labels = tables[seeds[0]]["label"].to_numpy(dtype=int)
    rows: list[dict[str, Any]] = []
    for seed in seeds:
        probs = tables[seed]["prob"].to_numpy(dtype=float)
        metrics = compute_binary_metrics(labels, probs)
        rows.append(
            {
                "seed": seed,
                "roc_auc": float(metrics["roc_auc"]),
                "average_precision": float(metrics["average_precision"]),
                "recall_at_fpr_1pct": float(metrics["recall_at_fpr_1pct"]),
            }
        )
    per_seed = pd.DataFrame(rows)
    probs_stack = np.stack([tables[seed]["prob"].to_numpy(dtype=float) for seed in seeds])
    ensemble = probs_stack.mean(axis=0)
    ensemble_metrics = compute_binary_metrics(labels, ensemble)
    summary = pd.DataFrame(
        [
            {
                "n_seeds": len(seeds),
                "seeds": " ".join(str(s) for s in seeds),
                "roc_auc_mean": float(per_seed["roc_auc"].mean()),
                "roc_auc_sd": float(per_seed["roc_auc"].std(ddof=1)) if len(seeds) > 1 else 0.0,
                "roc_auc_min": float(per_seed["roc_auc"].min()),
                "roc_auc_max": float(per_seed["roc_auc"].max()),
                "average_precision_mean": float(per_seed["average_precision"].mean()),
                "average_precision_sd": float(per_seed["average_precision"].std(ddof=1))
                if len(seeds) > 1
                else 0.0,
                "recall_at_fpr_1pct_mean": float(per_seed["recall_at_fpr_1pct"].mean()),
                "recall_at_fpr_1pct_sd": float(per_seed["recall_at_fpr_1pct"].std(ddof=1))
                if len(seeds) > 1
                else 0.0,
                "ensemble_roc_auc": float(ensemble_metrics["roc_auc"]),
                "ensemble_average_precision": float(ensemble_metrics["average_precision"]),
                "ensemble_recall_at_fpr_1pct": float(ensemble_metrics["recall_at_fpr_1pct"]),
            }
        ]
    )
    return per_seed, summary, {"prob": ensemble, "label": labels}


def run_aggregation(
    out_dir: Path,
    config: str = "cnn4",
    template: str = PREDICTION_TEMPLATE,
    n_boot: int = 1000,
    seed: int = SEED,
) -> dict[str, Any]:
    """Aggregate every setting and write the CSV/JSON artifacts."""
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    per_seed_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    delta_rows: list[dict[str, Any]] = []
    per_setting: dict[str, Any] = {}

    for setting in SETTINGS:
        seeds = discover_seeds(ROOT, template, config, setting)
        if not seeds:
            print(f"[multiseed][{setting}] no predictions yet, skipping", flush=True)
            continue
        tables = load_seed_predictions(ROOT, template, config, setting, seeds)
        per_seed, summary, ensemble = summarize_multiseed(tables)
        per_seed.insert(0, "setting", setting)
        summary.insert(0, "setting", setting)
        per_seed_rows.append(per_seed)
        summary_rows.append(summary)
        best_seed = int(per_seed.loc[per_seed["roc_auc"].idxmax(), "seed"])
        meta = tables[best_seed]
        strata = (
            meta["pipeline_code"].astype(str) + "_" + meta["class_code"].astype(str)
        ).to_numpy()
        result = paired_stratified_bootstrap_delta(
            ensemble["label"],
            ensemble["prob"],
            tables[best_seed]["prob"].to_numpy(dtype=float),
            strata,
            n_boot=n_boot,
            seed=seed,
            metrics=PAIRED_METRICS,
        )
        for metric_name, values in result.items():
            delta_rows.append(
                {
                    "setting": setting,
                    "comparison": f"seed_ensemble_minus_best_seed_{best_seed}",
                    "metric": metric_name,
                    "estimate": round(float(values["estimate"]), 5),
                    "ci95_low": round(float(values["ci95_low"]), 5),
                    "ci95_high": round(float(values["ci95_high"]), 5),
                    "fraction_positive": round(float(values["fraction_positive"]), 4),
                    "n_boot": n_boot,
                }
            )
        per_setting[setting] = summary.iloc[0].to_dict()
        print(
            f"[multiseed][{setting}] seeds={seeds} AUC={summary.iloc[0]['roc_auc_mean']:.4f}"
            f"+/-{summary.iloc[0]['roc_auc_sd']:.4f} ensemble={summary.iloc[0]['ensemble_roc_auc']:.4f}",
            flush=True,
        )

    if per_seed_rows:
        pd.concat(per_seed_rows, ignore_index=True).to_csv(
            out_dir / "multiseed_cnn_per_seed.csv", index=False
        )
        pd.concat(summary_rows, ignore_index=True).to_csv(
            out_dir / "multiseed_cnn_summary.csv", index=False
        )
    if delta_rows:
        pd.DataFrame(delta_rows).to_csv(out_dir / "multiseed_cnn_ensemble_deltas.csv", index=False)
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "config": config,
        "settings": per_setting,
        "ensemble_deltas": delta_rows,
    }
    (out_dir / "multiseed_cnn_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[multiseed] Finished in {time.perf_counter() - t0:.1f}s -> {out_dir}")
    return report


def main() -> None:
    """CLI entry point for multi-seed CNN aggregation."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", type=Path, default=Path("reports/cnn_v3_multiseed"))
    parser.add_argument("--config", default="cnn4")
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    run_aggregation(out_dir=args.out_dir, config=args.config, n_boot=args.n_boot, seed=args.seed)


if __name__ == "__main__":
    main()
