"""Train and evaluate the extended invariant feature set (115 + 5 features).

Both the frozen 115-feature baseline and the extended 120-feature set are
retrained in this script with the identical HistGradientBoosting configuration
and seed, so the paired bootstrap isolates the effect of the five new features.
The MIXED model's permutation importance for the new features is also recorded.

Outputs (``reports/lens_physics_v3/extended_features``)::

    extended_summary.csv
    extended_paired_deltas.csv
    extended_permutation_importance.csv
    extended_results.json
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
from sklearn.inspection import permutation_importance

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from lensed_agn.lens_evaluation import (  # noqa: E402
    compute_binary_metrics,
    paired_stratified_bootstrap_delta,
)
from lensed_agn.lens_features import LENS_FEATURE_NAMES  # noqa: E402
from lensed_agn.lens_features_v2 import EXTENDED_FEATURE_NAMES  # noqa: E402
from lensed_agn.provenance import build_experiment_provenance  # noqa: E402
from train_baselines_v2 import make_model  # noqa: E402

SEED = 42
SETTINGS: tuple[str, ...] = ("MIXED", "D1_TO_D2", "D2_TO_D1")
PAIRED_METRICS: tuple[str, ...] = ("roc_auc", "average_precision", "recall_at_fpr_1pct")
IMPORTANCE_SAMPLE = 5000


def load_extended_table(base_path: Path, extra_path: Path) -> pd.DataFrame:
    """Merge the frozen 115 features with the extended ones, indexed by object ID.

    Raises:
        ValueError: If the two tables do not cover exactly the same objects.
    """
    base = pd.read_parquet(base_path)
    extra = pd.read_parquet(extra_path)
    missing = set(extra.columns) - set(EXTENDED_FEATURE_NAMES) - {"object_id"}
    if missing:
        raise ValueError(f"Unexpected extra columns: {sorted(missing)}")
    merged = base.merge(extra, on="object_id", how="inner", validate="one_to_one")
    if len(merged) != len(base):
        raise ValueError(
            f"Extended table covers {len(merged)} of {len(base)} base objects"
        )
    return merged.set_index("object_id", drop=False)


def run_extended(
    base_features_path: Path,
    extra_features_path: Path,
    splits_path: Path,
    out_dir: Path,
    n_boot: int = 1000,
    seed: int = SEED,
) -> dict[str, Any]:
    """Train base and extended models per setting and compare them pairwise."""
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    table = load_extended_table(base_features_path, extra_features_path)
    splits = json.loads(splits_path.read_text(encoding="utf-8"))
    base_names = list(LENS_FEATURE_NAMES)
    extended_names = base_names + list(EXTENDED_FEATURE_NAMES)

    summary_rows: list[dict[str, Any]] = []
    delta_rows: list[dict[str, Any]] = []
    importance_rows: list[dict[str, Any]] = []

    for setting in SETTINGS:
        cfg = splits["settings"][setting]
        train = table.loc[cfg["train"]]
        test = table.loc[cfg["test"]]
        y_train = train["label"].to_numpy(dtype=int)
        y_test = test["label"].to_numpy(dtype=int)
        probs: dict[str, np.ndarray] = {}
        fitted: dict[str, Any] = {}
        for name, columns in (("base_115", base_names), ("extended_120", extended_names)):
            estimator, _ = make_model("hist_gb", seed)
            estimator.fit(train[columns].to_numpy(dtype=np.float64), y_train)
            fitted[name] = (estimator, columns)
            probs[name] = estimator.predict_proba(test[columns].to_numpy(dtype=np.float64))[:, 1]
            metrics = compute_binary_metrics(y_test, probs[name])
            summary_rows.append(
                {
                    "setting": setting,
                    "feature_set": name,
                    "n_features": len(columns),
                    "roc_auc": float(metrics["roc_auc"]),
                    "average_precision": float(metrics["average_precision"]),
                    "recall_at_fpr_1pct": float(metrics["recall_at_fpr_1pct"]),
                }
            )
            print(f"[extended][{setting}][{name}] AUC={metrics['roc_auc']:.4f}", flush=True)
        strata = (test["pipeline_code"].astype(str) + "_" + test["class_code"].astype(str)).to_numpy()
        result = paired_stratified_bootstrap_delta(
            y_test,
            probs["extended_120"],
            probs["base_115"],
            strata,
            n_boot=n_boot,
            seed=seed,
            metrics=PAIRED_METRICS,
        )
        for metric_name, values in result.items():
            delta_rows.append(
                {
                    "setting": setting,
                    "comparison": "extended_120_minus_base_115",
                    "metric": metric_name,
                    "estimate": round(float(values["estimate"]), 5),
                    "ci95_low": round(float(values["ci95_low"]), 5),
                    "ci95_high": round(float(values["ci95_high"]), 5),
                    "fraction_positive": round(float(values["fraction_positive"]), 4),
                    "n_boot": n_boot,
                }
            )

        if setting == "MIXED":
            rng = np.random.default_rng(seed)
            sample = rng.choice(len(test), size=min(IMPORTANCE_SAMPLE, len(test)), replace=False)
            estimator, columns = fitted["extended_120"]
            X_sample = test[columns].to_numpy(dtype=np.float64)[sample]
            y_sample = y_test[sample]
            importance = permutation_importance(
                estimator,
                X_sample,
                y_sample,
                scoring="roc_auc",
                n_repeats=3,
                random_state=seed,
                n_jobs=1,
            )
            for i, feature in enumerate(columns):
                if feature not in EXTENDED_FEATURE_NAMES:
                    continue
                importance_rows.append(
                    {
                        "feature": feature,
                        "importance_mean": float(importance.importances_mean[i]),
                        "importance_std": float(importance.importances_std[i]),
                        "n_repeats": 3,
                        "n_objects": len(sample),
                    }
                )

    summary_df = pd.DataFrame(summary_rows)
    delta_df = pd.DataFrame(delta_rows)
    importance_df = pd.DataFrame(importance_rows)
    summary_df.to_csv(out_dir / "extended_summary.csv", index=False)
    delta_df.to_csv(out_dir / "extended_paired_deltas.csv", index=False)
    importance_df.to_csv(out_dir / "extended_permutation_importance.csv", index=False)
    provenance = build_experiment_provenance(
        ROOT,
        script_path=Path(__file__).resolve(),
        source_paths=[
            ROOT / "scripts/train_lens_extended_v3.py",
            ROOT / "src/lensed_agn/lens_features.py",
            ROOT / "src/lensed_agn/lens_features_v2.py",
            ROOT / "src/lensed_agn/lens_evaluation.py",
        ],
        data_paths=[base_features_path, extra_features_path, splits_path],
        config={
            "model": "HistGradientBoosting (train_baselines_v2.make_model)",
            "n_boot": n_boot,
            "importance_repeats": 3,
            "importance_sample": IMPORTANCE_SAMPLE,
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
        "permutation_importance": importance_rows,
    }
    (out_dir / "extended_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[extended] Finished in {time.perf_counter() - t0:.1f}s -> {out_dir}")
    return report


def main() -> None:
    """CLI entry point for the extended feature benchmark."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--lens-features", type=Path, default=Path("data/processed_v3/lens_features_v3.parquet"))
    parser.add_argument(
        "--extra-features", type=Path, default=Path("data/processed_v3/lens_features_v2_extra.parquet")
    )
    parser.add_argument("--splits", type=Path, default=Path("data/interim_v3/splits_v3.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("reports/lens_physics_v3/extended_features"))
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    run_extended(
        base_features_path=args.lens_features,
        extra_features_path=args.extra_features,
        splits_path=args.splits,
        out_dir=args.out_dir,
        n_boot=args.n_boot,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
