"""Near-duplicate grouped sensitivity analysis (RQ10).

The leakage audit found pervasive near-duplicate cutouts with no usable
grouping threshold, so the frozen splits are object-level.  This script bounds
the consequence instead of re-splitting: near-duplicate groups that cross the
train/val/test boundaries are removed entirely, and the benchmark is
re-evaluated.

For every setting:

1. ``frozen_full``: the saved HistGB AUC on the full test split (reference).
2. ``frozen_clean``: the same frozen model on the cleaned test split.
3. ``frozen_removed``: the same model on the removed test objects only - if
   near-duplicate leakage inflates the benchmark, this subset should score
   much higher.
4. ``retrained_clean``: HistGB retrained on the cleaned train split and
   evaluated on the cleaned test split, with a paired bootstrap against
   ``frozen_clean``.

Outputs (``reports/leakage_sensitivity_v3``)::

    leakage_sensitivity_summary.csv
    leakage_sensitivity_paired_deltas.csv
    leakage_sensitivity_results.json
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
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from lensed_agn.lens_evaluation import paired_stratified_bootstrap_delta  # noqa: E402
from lensed_agn.lens_features import LENS_FEATURE_NAMES  # noqa: E402
from lensed_agn.provenance import build_experiment_provenance  # noqa: E402
from train_baselines_v2 import make_model  # noqa: E402

SEED = 42
SETTINGS: tuple[str, ...] = ("MIXED", "D1_TO_D2", "D2_TO_D1")
PAIRED_METRICS: tuple[str, ...] = ("roc_auc", "average_precision")


def cross_boundary_groups(
    groups: pd.DataFrame, split_of: dict[str, str]
) -> set[str]:
    """Return group IDs whose members appear in more than one split.

    Args:
        groups: Table with ``object_id`` and ``leakage_group_id``.
        split_of: Mapping object ID -> split name for the current setting.

    Returns:
        Set of leaking group IDs.  Objects absent from ``split_of`` are
        ignored (they belong to another setting).
    """
    members = groups[groups["object_id"].isin(split_of)].copy()
    members["split"] = members["object_id"].map(split_of)
    spans = members.groupby("leakage_group_id")["split"].nunique()
    return set(spans[spans > 1].index)


def clean_ids(
    ids: list[str], groups: pd.DataFrame, leaking: set[str]
) -> list[str]:
    """Drop every object whose group is in ``leaking``."""
    flagged = set(groups.loc[groups["leakage_group_id"].isin(leaking), "object_id"])
    return [oid for oid in ids if oid not in flagged]


def run_sensitivity(
    lens_features_path: Path,
    splits_path: Path,
    groups_path: Path,
    out_dir: Path,
    n_boot: int = 1000,
    seed: int = SEED,
) -> dict[str, Any]:
    """Run the four-way comparison for every setting."""
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    features = pd.read_parquet(lens_features_path).set_index("object_id", drop=False)
    splits = json.loads(splits_path.read_text(encoding="utf-8"))
    groups = pd.read_parquet(groups_path) if groups_path.suffix == ".parquet" else pd.read_csv(groups_path)
    required = {"object_id", "leakage_group_id"}
    if not required.issubset(groups.columns):
        raise ValueError(f"Group table missing columns: {sorted(required - set(groups.columns))}")

    summary_rows: list[dict[str, Any]] = []
    delta_rows: list[dict[str, Any]] = []

    for setting in SETTINGS:
        cfg = splits["settings"][setting]
        split_of = {
            oid: split
            for split in ("train", "val", "test")
            for oid in cfg[split]
        }
        leaking = cross_boundary_groups(groups, split_of)
        flagged = set(groups.loc[groups["leakage_group_id"].isin(leaking), "object_id"])
        train_full = [oid for oid in cfg["train"] if oid in features.index]
        test_full = [oid for oid in cfg["test"] if oid in features.index]
        train_clean = clean_ids(train_full, groups, leaking)
        test_clean = clean_ids(test_full, groups, leaking)
        test_removed = [oid for oid in test_full if oid in flagged]

        estimator, _ = make_model("hist_gb", seed)
        estimator.fit(
            features.loc[train_full, list(LENS_FEATURE_NAMES)].to_numpy(dtype=np.float64),
            features.loc[train_full, "label"].to_numpy(dtype=int),
        )

        def predict(ids: list[str]) -> np.ndarray:
            return estimator.predict_proba(
                features.loc[ids, list(LENS_FEATURE_NAMES)].to_numpy(dtype=np.float64)
            )[:, 1]

        y_full = features.loc[test_full, "label"].to_numpy(dtype=int)
        y_clean = features.loc[test_clean, "label"].to_numpy(dtype=int)
        y_removed = features.loc[test_removed, "label"].to_numpy(dtype=int)
        prob_full = predict(test_full)
        prob_clean = predict(test_clean)
        prob_removed = predict(test_removed) if test_removed else np.array([])

        retrained, _ = make_model("hist_gb", seed)
        retrained.fit(
            features.loc[train_clean, list(LENS_FEATURE_NAMES)].to_numpy(dtype=np.float64),
            features.loc[train_clean, "label"].to_numpy(dtype=int),
        )
        prob_retrained = retrained.predict_proba(
            features.loc[test_clean, list(LENS_FEATURE_NAMES)].to_numpy(dtype=np.float64)
        )[:, 1]

        def auc(y: np.ndarray, p: np.ndarray) -> float:
            return float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 and len(y) else float("nan")

        summary_rows.append(
            {
                "setting": setting,
                "n_groups": int(groups["leakage_group_id"].nunique()),
                "n_leaking_groups": int(len(leaking)),
                "n_objects_flagged": int(len(flagged)),
                "n_train_full": len(train_full),
                "n_train_clean": len(train_clean),
                "n_test_full": len(test_full),
                "n_test_clean": len(test_clean),
                "n_test_removed": len(test_removed),
                "frozen_full_auc": auc(y_full, prob_full),
                "frozen_clean_auc": auc(y_clean, prob_clean),
                "frozen_removed_auc": auc(y_removed, prob_removed) if len(y_removed) else float("nan"),
                "retrained_clean_auc": auc(y_clean, prob_retrained),
            }
        )
        print(
            f"[leakage][{setting}] leaking_groups={len(leaking)} removed_test={len(test_removed)} "
            f"frozen_full={summary_rows[-1]['frozen_full_auc']:.4f} "
            f"frozen_clean={summary_rows[-1]['frozen_clean_auc']:.4f} "
            f"removed={summary_rows[-1]['frozen_removed_auc']:.4f} "
            f"retrained_clean={summary_rows[-1]['retrained_clean_auc']:.4f}",
            flush=True,
        )

        strata = (
            features.loc[test_clean, "pipeline_code"].astype(str)
            + "_"
            + features.loc[test_clean, "class_code"].astype(str)
        ).to_numpy()
        result = paired_stratified_bootstrap_delta(
            y_clean,
            prob_retrained,
            prob_clean,
            strata,
            n_boot=n_boot,
            seed=seed,
            metrics=PAIRED_METRICS,
        )
        for metric_name, values in result.items():
            delta_rows.append(
                {
                    "setting": setting,
                    "comparison": "retrained_clean_minus_frozen_clean",
                    "metric": metric_name,
                    "estimate": round(float(values["estimate"]), 5),
                    "ci95_low": round(float(values["ci95_low"]), 5),
                    "ci95_high": round(float(values["ci95_high"]), 5),
                    "fraction_positive": round(float(values["fraction_positive"]), 4),
                    "n_boot": n_boot,
                }
            )

    summary_df = pd.DataFrame(summary_rows)
    delta_df = pd.DataFrame(delta_rows)
    summary_df.to_csv(out_dir / "leakage_sensitivity_summary.csv", index=False)
    delta_df.to_csv(out_dir / "leakage_sensitivity_paired_deltas.csv", index=False)
    provenance = build_experiment_provenance(
        ROOT,
        script_path=Path(__file__).resolve(),
        source_paths=[ROOT / "scripts/leakage_sensitivity_v3.py", ROOT / "src/lensed_agn/lens_evaluation.py"],
        data_paths=[lens_features_path, splits_path, groups_path],
        config={
            "n_boot": n_boot,
            "cleaning": "drop every object of a group spanning >1 split",
            "model": "HistGradientBoosting (train_baselines_v2.make_model)",
        },
        seeds={"global": seed},
        allow_dirty=True,
    )
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "seed": seed,
        "n_boot": n_boot,
        "provenance": provenance,
        "summary": summary_rows,
        "paired_deltas": delta_rows,
    }
    (out_dir / "leakage_sensitivity_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[leakage] Finished in {time.perf_counter() - t0:.1f}s -> {out_dir}")
    return report


def main() -> None:
    """CLI entry point for the grouped sensitivity analysis."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--lens-features", type=Path, default=Path("data/processed_v3/lens_features_v3.parquet"))
    parser.add_argument("--splits", type=Path, default=Path("data/interim_v3/splits_v3.json"))
    parser.add_argument("--groups", type=Path, default=Path("reports/splits_v3/duplicate_groups.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("reports/leakage_sensitivity_v3"))
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    run_sensitivity(
        lens_features_path=args.lens_features,
        splits_path=args.splits,
        groups_path=args.groups,
        out_dir=args.out_dir,
        n_boot=args.n_boot,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
