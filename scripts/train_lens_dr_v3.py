"""Train and evaluate on domain-randomised features.

Three training conditions are compared per setting with the same HistGB
configuration:

- ``base``: the frozen 115 features,
- ``dr_only``: features extracted from domain-randomised images,
- ``base_plus_dr``: both training sets concatenated (augmentation).

Each is evaluated on two test renderings: the clean test images and the
randomised test images (which stand in for a differently rendered target).  If
randomisation helps, ``base_plus_dr`` should be at least as good as ``base`` on
the clean rendering and clearly better on the randomised one.

Outputs (``reports/lens_physics_v3/domain_randomized_features``)::

    dr_summary.csv
    dr_paired_deltas.csv
    dr_results.json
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
from lensed_agn.lens_features import LENS_FEATURE_NAMES  # noqa: E402
from lensed_agn.provenance import build_experiment_provenance  # noqa: E402
from train_baselines_v2 import make_model  # noqa: E402

SEED = 42
SETTINGS: tuple[str, ...] = ("MIXED", "D1_TO_D2", "D2_TO_D1")
PAIRED_METRICS: tuple[str, ...] = ("roc_auc", "average_precision", "recall_at_fpr_1pct")


def merge_renderings(base: pd.DataFrame, randomized: pd.DataFrame) -> pd.DataFrame:
    """Join clean and randomised features by object ID with a ``_dr`` suffix.

    Args:
        base: Frozen feature table with metadata and the 115 columns.
        randomized: Domain-randomised table with ``object_id`` and the 115 columns.

    Returns:
        Table indexed by ``object_id`` containing metadata plus both renderings.

    Raises:
        ValueError: If the tables do not cover exactly the same objects.
    """
    renamed = randomized.rename(
        columns={name: f"{name}_dr" for name in LENS_FEATURE_NAMES}
    )
    merged = base.merge(renamed, on="object_id", how="inner", validate="one_to_one")
    if len(merged) != len(base) or len(merged) != len(randomized):
        raise ValueError(
            f"Rendering tables differ in coverage: base {len(base)}, "
            f"randomized {len(randomized)}, merged {len(merged)}"
        )
    return merged.set_index("object_id", drop=False)


def training_matrix(
    merged: pd.DataFrame, ids: list[str], condition: str
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(X, y)`` for one training condition.

    ``base_plus_dr`` concatenates the clean and randomised rows of the same
    objects, which doubles the training set without new labels.

    Args:
        merged: Output of :func:`merge_renderings`.
        ids: Training object IDs.
        condition: ``base``, ``dr_only`` or ``base_plus_dr``.
    """
    clean = merged.loc[ids]
    base_X = clean[list(LENS_FEATURE_NAMES)].to_numpy(dtype=np.float64)
    dr_X = clean[[f"{name}_dr" for name in LENS_FEATURE_NAMES]].to_numpy(dtype=np.float64)
    y = clean["label"].to_numpy(dtype=int)
    if condition == "base":
        return base_X, y
    if condition == "dr_only":
        return dr_X, y
    if condition == "base_plus_dr":
        return np.vstack([base_X, dr_X]), np.concatenate([y, y])
    raise ValueError(f"Unknown training condition: {condition!r}")


def rendering_matrix(merged: pd.DataFrame, ids: list[str], rendering: str) -> np.ndarray:
    """Return the test features for one rendering (``clean`` or ``randomized``)."""
    frame = merged.loc[ids]
    if rendering == "clean":
        return frame[list(LENS_FEATURE_NAMES)].to_numpy(dtype=np.float64)
    if rendering == "randomized":
        return frame[[f"{name}_dr" for name in LENS_FEATURE_NAMES]].to_numpy(dtype=np.float64)
    raise ValueError(f"Unknown rendering: {rendering!r}")


def run_dr_features(
    base_features_path: Path,
    dr_features_path: Path,
    splits_path: Path,
    out_dir: Path,
    n_boot: int = 1000,
    seed: int = SEED,
) -> dict[str, Any]:
    """Train the three conditions and evaluate both test renderings."""
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    base = pd.read_parquet(base_features_path)
    randomized = pd.read_parquet(dr_features_path)
    merged = merge_renderings(base, randomized)
    splits = json.loads(splits_path.read_text(encoding="utf-8"))
    summary_rows: list[dict[str, Any]] = []
    delta_rows: list[dict[str, Any]] = []

    for setting in SETTINGS:
        cfg = splits["settings"][setting]
        ids_train = cfg["train"]
        meta_test = merged.loc[cfg["test"]].reset_index(drop=True)
        y_test = meta_test["label"].to_numpy(dtype=int)
        strata = (
            meta_test["pipeline_code"].astype(str) + "_" + meta_test["class_code"].astype(str)
        ).to_numpy()
        probs: dict[tuple[str, str], np.ndarray] = {}
        for condition in ("base", "dr_only", "base_plus_dr"):
            X_train, y_train = training_matrix(merged, ids_train, condition)
            estimator, _ = make_model("hist_gb", seed)
            estimator.fit(X_train, y_train)
            for rendering in ("clean", "randomized"):
                X_test = rendering_matrix(merged, cfg["test"], rendering)
                probs[(condition, rendering)] = estimator.predict_proba(X_test)[:, 1]
                metrics = compute_binary_metrics(y_test, probs[(condition, rendering)])
                summary_rows.append(
                    {
                        "setting": setting,
                        "condition": condition,
                        "rendering": rendering,
                        "n_train": int(len(y_train)),
                        "roc_auc": float(metrics["roc_auc"]),
                        "average_precision": float(metrics["average_precision"]),
                        "recall_at_fpr_1pct": float(metrics["recall_at_fpr_1pct"]),
                    }
                )
                print(
                    f"[dr][{setting}][{condition:12s}][{rendering:10s}] "
                    f"AUC={metrics['roc_auc']:.4f}",
                    flush=True,
                )
        for condition in ("dr_only", "base_plus_dr"):
            for rendering in ("clean", "randomized"):
                result = paired_stratified_bootstrap_delta(
                    y_test,
                    probs[(condition, rendering)],
                    probs[("base", rendering)],
                    strata,
                    n_boot=n_boot,
                    seed=seed,
                    metrics=PAIRED_METRICS,
                )
                for metric_name, values in result.items():
                    delta_rows.append(
                        {
                            "setting": setting,
                            "rendering": rendering,
                            "comparison": f"{condition}_minus_base",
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
    summary_df.to_csv(out_dir / "dr_summary.csv", index=False)
    delta_df.to_csv(out_dir / "dr_paired_deltas.csv", index=False)
    provenance = build_experiment_provenance(
        ROOT,
        script_path=Path(__file__).resolve(),
        source_paths=[
            ROOT / "scripts/train_lens_dr_v3.py",
            ROOT / "src/lensed_agn/domain_randomization.py",
            ROOT / "src/lensed_agn/lens_evaluation.py",
        ],
        data_paths=[base_features_path, dr_features_path, splits_path],
        config={
            "model": "HistGradientBoosting (train_baselines_v2.make_model)",
            "conditions": ["base", "dr_only", "base_plus_dr"],
            "renderings": ["clean", "randomized"],
            "n_boot": n_boot,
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
    (out_dir / "dr_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[dr] Finished in {time.perf_counter() - t0:.1f}s -> {out_dir}")
    return report


def main() -> None:
    """CLI entry point for the domain-randomised feature comparison."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--lens-features", type=Path, default=Path("data/processed_v3/lens_features_v3.parquet"))
    parser.add_argument("--dr-features", type=Path, default=Path("data/processed_v3/lens_features_dr_v3.parquet"))
    parser.add_argument("--splits", type=Path, default=Path("data/interim_v3/splits_v3.json"))
    parser.add_argument(
        "--out-dir", type=Path, default=Path("reports/lens_physics_v3/domain_randomized_features")
    )
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    run_dr_features(
        base_features_path=args.lens_features,
        dr_features_path=args.dr_features,
        splits_path=args.splits,
        out_dir=args.out_dir,
        n_boot=args.n_boot,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
