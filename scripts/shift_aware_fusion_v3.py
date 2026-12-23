"""Label-free shift-aware fusion of the CNN and physics-informed features (RQ8).

Fixed equal-weight rank fusion is unsafe because the CNN collapses on one
target pipeline.  This script tests a fusion rule that needs no target labels:
trust each member in proportion to how much it agrees with the other one.

- ``feature_only`` / ``cnn_only``: single members.
- ``fixed_0.5`` / ``fixed_0.6``: the earlier fixed blends.
- ``agreement_weighted``: per object, ``w_cnn = 1 - |rank_cnn - rank_feat|``
  (ranks in [0, 1]) and ``score = w_cnn * rank_cnn + (1 - w_cnn) * rank_feat``.
  When the members agree the CNN keeps its say; when they disagree the
  feature model dominates.

Every rule is label free at application time; target labels are used only for
the final evaluation.  Paired bootstrap deltas compare each rule with the
feature-only baseline.

Outputs (``reports/lens_physics_v3/shift_aware_fusion``)::

    fusion_summary.csv
    fusion_paired_deltas.csv
    fusion_results.json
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
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from lensed_agn.lens_evaluation import (  # noqa: E402
    compute_binary_metrics,
    paired_stratified_bootstrap_delta,
)
from lensed_agn.provenance import build_experiment_provenance  # noqa: E402

SEED = 42
SETTINGS: tuple[str, ...] = ("MIXED", "D1_TO_D2", "D2_TO_D1")
FEATURE_TEMPLATE = "experiments/lens_v3/{setting}/lens_115/hist_gb/test_predictions.parquet"
CNN_TEMPLATE = "experiments/cnn_v3/cnn4/{setting}/seed_42/test_predictions.parquet"
PAIRED_METRICS: tuple[str, ...] = ("roc_auc", "average_precision", "recall_at_fpr_1pct")


def rank_normalize(score: np.ndarray) -> np.ndarray:
    """Map scores to [0, 1] by average rank (ties share their mean rank)."""
    values = np.asarray(score, dtype=float)
    if values.ndim != 1 or len(values) == 0:
        raise ValueError("rank_normalize expects a non-empty 1-D array")
    return (rankdata(values, method="average") - 1.0) / max(len(values) - 1, 1)


def agreement_weights(rank_cnn: np.ndarray, rank_feature: np.ndarray) -> np.ndarray:
    """Per-object CNN weights ``1 - |rank_cnn - rank_feature|`` in [0, 1]."""
    a = np.asarray(rank_cnn, dtype=float)
    b = np.asarray(rank_feature, dtype=float)
    if a.shape != b.shape:
        raise ValueError("Rank arrays must have the same shape")
    if a.min() < 0 or a.max() > 1 or b.min() < 0 or b.max() > 1:
        raise ValueError("Ranks must lie in [0, 1]")
    return np.clip(1.0 - np.abs(a - b), 0.0, 1.0)


def fuse(
    rank_cnn: np.ndarray, rank_feature: np.ndarray, rule: str
) -> np.ndarray:
    """Combine two rank vectors under a named rule.

    Args:
        rank_cnn: CNN scores mapped to [0, 1] ranks.
        rank_feature: Feature-model scores mapped to [0, 1] ranks.
        rule: One of ``cnn_only``, ``feature_only``, ``fixed_0.5``,
            ``fixed_0.6``, ``agreement_weighted``.

    Returns:
        Fused score of the same length.
    """
    c = np.asarray(rank_cnn, dtype=float)
    f = np.asarray(rank_feature, dtype=float)
    if rule == "cnn_only":
        return c.copy()
    if rule == "feature_only":
        return f.copy()
    if rule == "fixed_0.5":
        return 0.5 * c + 0.5 * f
    if rule == "fixed_0.6":
        return 0.6 * f + 0.4 * c
    if rule == "agreement_weighted":
        w = agreement_weights(c, f)
        return w * c + (1.0 - w) * f
    raise ValueError(f"Unknown fusion rule: {rule!r}")


FUSION_RULES: tuple[str, ...] = (
    "feature_only",
    "cnn_only",
    "fixed_0.5",
    "fixed_0.6",
    "agreement_weighted",
)


def align_predictions(feature: pd.DataFrame, cnn: pd.DataFrame) -> pd.DataFrame:
    """Join the two prediction tables on object ID and check label agreement."""
    left = feature[["object_id", "label", "pipeline_code", "class_code", "prob"]].rename(
        columns={"prob": "prob_feature"}
    )
    right = cnn[["object_id", "label", "prob"]].rename(columns={"prob": "prob_cnn"})
    merged = left.merge(right, on="object_id", suffixes=("", "_cnn"), validate="one_to_one")
    if not np.array_equal(merged["label"], merged["label_cnn"]):
        raise ValueError("Feature and CNN prediction tables disagree on labels")
    return merged.drop(columns=["label_cnn"])


def run_fusion(
    out_dir: Path,
    feature_template: str = FEATURE_TEMPLATE,
    cnn_template: str = CNN_TEMPLATE,
    n_boot: int = 1000,
    seed: int = SEED,
) -> dict[str, Any]:
    """Evaluate every fusion rule on every setting with paired bootstrap deltas."""
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_rows: list[dict[str, Any]] = []
    delta_rows: list[dict[str, Any]] = []
    paths: dict[str, dict[str, str]] = {}

    for setting in SETTINGS:
        feature_path = ROOT / feature_template.format(setting=setting)
        cnn_path = ROOT / cnn_template.format(setting=setting)
        if not feature_path.is_file() or not cnn_path.is_file():
            raise FileNotFoundError(f"Missing predictions for {setting}")
        paths[setting] = {"feature": str(feature_path), "cnn": str(cnn_path)}
        merged = align_predictions(pd.read_parquet(feature_path), pd.read_parquet(cnn_path))
        y = merged["label"].to_numpy(dtype=int)
        rank_feature = rank_normalize(merged["prob_feature"].to_numpy())
        rank_cnn = rank_normalize(merged["prob_cnn"].to_numpy())
        scores: dict[str, np.ndarray] = {}
        for rule in FUSION_RULES:
            scores[rule] = fuse(rank_cnn, rank_feature, rule)
            metrics = compute_binary_metrics(y, scores[rule])
            summary_rows.append(
                {
                    "setting": setting,
                    "rule": rule,
                    "n_objects": int(len(y)),
                    "roc_auc": float(metrics["roc_auc"]),
                    "average_precision": float(metrics["average_precision"]),
                    "recall_at_fpr_1pct": float(metrics["recall_at_fpr_1pct"]),
                }
            )
            print(f"[fusion][{setting}][{rule:20s}] AUC={metrics['roc_auc']:.4f}", flush=True)
        strata = (
            merged["pipeline_code"].astype(str) + "_" + merged["class_code"].astype(str)
        ).to_numpy()
        for rule in FUSION_RULES:
            if rule == "feature_only":
                continue
            result = paired_stratified_bootstrap_delta(
                y,
                scores[rule],
                scores["feature_only"],
                strata,
                n_boot=n_boot,
                seed=seed,
                metrics=PAIRED_METRICS,
            )
            for metric_name, values in result.items():
                delta_rows.append(
                    {
                        "setting": setting,
                        "comparison": f"{rule}_minus_feature_only",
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
    summary_df.to_csv(out_dir / "fusion_summary.csv", index=False)
    delta_df.to_csv(out_dir / "fusion_paired_deltas.csv", index=False)
    provenance = build_experiment_provenance(
        ROOT,
        script_path=Path(__file__).resolve(),
        source_paths=[
            ROOT / "scripts/shift_aware_fusion_v3.py",
            ROOT / "src/lensed_agn/lens_evaluation.py",
        ],
        data_paths=[
            *(Path(p) for per_setting in paths.values() for p in per_setting.values())
        ],
        config={"rules": list(FUSION_RULES), "n_boot": n_boot},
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
    (out_dir / "fusion_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[fusion] Finished in {time.perf_counter() - t0:.1f}s -> {out_dir}")
    return report


def main() -> None:
    """CLI entry point for shift-aware fusion."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", type=Path, default=Path("reports/lens_physics_v3/shift_aware_fusion"))
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    run_fusion(out_dir=args.out_dir, n_boot=args.n_boot, seed=args.seed)


if __name__ == "__main__":
    main()
