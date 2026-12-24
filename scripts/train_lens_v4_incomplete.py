"""Multi-seed masked-band v4 models across all 199,996 raw_v3 objects.

The complete-only v4 benchmark discards 80,947 objects (40.5%) missing one or
more bands.  This experiment combines complete v4 features with masked-band v4
features (native NaN in unavailable-band descriptors) and compares:

- ``complete_only``: HistGB trained on complete objects; incomplete rows are
  median-imputed with complete-training medians (transparent baseline).
- ``combined_masked``: HistGB trained on complete + incomplete objects with
  native NaN support.

Evaluations use frozen all-object splits for ``ALL_MIXED``, ``ALL_D1_TO_D2``,
and ``ALL_D2_TO_D1`` on held-out complete, incomplete, and union objects.
Multiple seeds give mean ± SD; seed-42 stratified paired bootstrap deltas
(``n_boot=1000``, strata ``pipeline_code_class_code``) compare variants on
identical objects.  Retrieval metrics include recall at 0.1%/1% FPR and top-k
budget precision/recall.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import json
from pathlib import Path
import sys
import time
from typing import Any

from joblib import Parallel, delayed, dump
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT, ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from lensed_agn.lens_evaluation import (  # noqa: E402
    compute_threshold_metrics,
    paired_stratified_bootstrap_delta,
    retrieval_metrics_summary,
    threshold_transfer_metrics,
)
from lensed_agn.lens_features_v4 import feature_schema_hash_v4  # noqa: E402
from lensed_agn.lens_v4_datasets import (  # noqa: E402
    load_v4_all_object_tables,
    materialize_v4_all_split,
)
from lensed_agn.provenance import build_experiment_provenance, sha256_file  # noqa: E402
from train_baselines_v2 import make_model, select_val_f1_threshold  # noqa: E402

SETTINGS: tuple[str, ...] = ("ALL_MIXED", "ALL_D1_TO_D2", "ALL_D2_TO_D1")
VARIANTS: tuple[str, ...] = ("complete_only", "combined_masked")
SEEDS: tuple[int, ...] = (42, 101, 202, 303, 404)
BOOTSTRAP_METRICS: tuple[str, ...] = (
    "roc_auc",
    "average_precision",
    "recall_at_fpr_1pct",
    "precision_at_top_1pct",
)


def fit_training_medians(X_train_complete: np.ndarray) -> np.ndarray:
    """Compute per-feature medians from finite complete training rows only."""
    if not np.isfinite(X_train_complete).all():
        raise ValueError("Complete training matrix must be finite")
    return np.median(X_train_complete, axis=0)


def impute_with_medians(X: np.ndarray, medians: np.ndarray) -> np.ndarray:
    """Replace NaN entries by fixed training medians."""
    if X.shape[1] != medians.shape[0]:
        raise ValueError("Feature dimension mismatch during median imputation")
    return np.where(np.isnan(X), medians[None, :], X)


def evaluate_subset(
    y: np.ndarray, prob: np.ndarray, threshold: float
) -> dict[str, float]:
    """Compute retrieval, threshold, and prevalence-independent metrics."""
    retrieval = retrieval_metrics_summary(y, prob)
    threshold_block = threshold_transfer_metrics(y, prob, threshold)
    at_th = compute_threshold_metrics(y, prob, threshold)
    out: dict[str, float] = {
        "n_objects": float(retrieval["n_objects"]),
        "positive_count": float(retrieval["positive_count"]),
    }
    for key in (
        "roc_auc",
        "average_precision",
        "recall_at_fpr_0p1pct",
        "recall_at_fpr_1pct",
        "precision_at_top_0p1pct",
        "precision_at_top_1pct",
        "recall_at_top_0p1pct",
        "recall_at_top_1pct",
        "fpr_at_top_1pct",
        "enrichment_at_top_0p1pct",
        "enrichment_at_top_1pct",
        "candidates_per_lens_top_1pct",
    ):
        out[key] = float(retrieval[key])
    out["val_f1_threshold"] = float(threshold_block["threshold"])
    out["flag_rate_val_th"] = float(threshold_block["flag_rate"])
    out["false_positive_rate_val_th"] = float(threshold_block["false_positive_rate"])
    out["balanced_accuracy_val_th"] = float(at_th["balanced_accuracy"])
    out["f1_val_th"] = float(at_th["f1"])
    out["precision_val_th"] = float(at_th["precision"])
    out["recall_val_th"] = float(at_th["recall"])
    return out


def summarize_seeds(summary_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate per-seed rows into means and sample SDs by setting/subset/variant."""
    metric_cols = [
        c
        for c in summary_df.columns
        if c not in ("setting", "variant", "seed", "eval_subset", "fit_seconds")
    ]
    rows: list[dict[str, Any]] = []
    for (setting, variant, subset), chunk in summary_df.groupby(
        ["setting", "variant", "eval_subset"], sort=True
    ):
        row: dict[str, Any] = {
            "setting": str(setting),
            "variant": str(variant),
            "eval_subset": str(subset),
            "n_seeds": int(chunk["seed"].nunique()),
        }
        for col in metric_cols:
            values = chunk[col].to_numpy(dtype=float)
            row[f"{col}_mean"] = float(values.mean())
            row[f"{col}_sd"] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
        rows.append(row)
    return pd.DataFrame(rows)


def _fmt(value: float, digits: int = 4) -> str:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return "NA"
    return f"{v:.{digits}f}" if np.isfinite(v) else "NA"


def _bootstrap_job(job: dict[str, Any]) -> list[dict[str, Any]]:
    """Run one paired stratified bootstrap comparison (parallel-safe)."""
    delta = paired_stratified_bootstrap_delta(
        job["y"],
        job["score_a"],
        job["score_b"],
        job["strata"],
        n_boot=job["n_boot"],
        seed=42,
        metrics=BOOTSTRAP_METRICS,
    )
    rows: list[dict[str, Any]] = []
    for metric_name, values in delta.items():
        rows.append(
            {
                "setting": job["setting"],
                "seed": 42,
                "eval_subset": job["eval_subset"],
                "comparison": "combined_masked_minus_complete_only",
                "metric": metric_name,
                "estimate": round(float(values["estimate"]), 5),
                "ci95_low": round(float(values["ci95_low"]), 5),
                "ci95_high": round(float(values["ci95_high"]), 5),
                "fraction_positive": round(float(values["fraction_positive"]), 4),
                "n_boot": job["n_boot"],
            }
        )
    return rows


def write_report(
    report_dir: Path,
    summary_seeds: pd.DataFrame,
    paired_df: pd.DataFrame,
    by_n_bands: pd.DataFrame,
    provenance: dict[str, Any],
) -> None:
    """Write a self-contained Markdown report from saved result tables."""
    lines: list[str] = []
    lines.append("# Masked-Band v4 Multi-Seed Evaluation (All 199,996 Objects)")
    lines.append("")
    lines.append(
        f"**Generated:** {datetime.now(timezone.utc).date().isoformat()} "
        f"(script provenance commit `{provenance.get('git_commit', 'NA')}`)"
    )
    lines.append("")
    lines.append(
        "**Scope:** all 199,996 raw_v3 objects (119,049 complete five-band + "
        "80,947 incomplete-band); frozen all-object splits; five HistGB seeds "
        "(42, 101, 202, 303, 404); uncertainty across seeds is mean ± sample SD. "
        "Seed-42 paired stratified bootstrap deltas use `n_boot=1000`, seed 42, "
        "strata `pipeline_code_class_code`."
    )
    lines.append("")
    lines.append("## 1. Held-out retrieval summary (five-seed mean ± SD)")
    lines.append("")
    lines.append(
        "| Setting | Variant | Test subset | n | ROC-AUC | R@1%FPR | P@top1% | R@top1% | bal_acc @ val th |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for setting in SETTINGS:
        for variant in VARIANTS:
            for subset in ("complete", "incomplete", "all"):
                sub = summary_seeds[
                    (summary_seeds["setting"] == setting)
                    & (summary_seeds["variant"] == variant)
                    & (summary_seeds["eval_subset"] == subset)
                ]
                if sub.empty:
                    continue
                r = sub.iloc[0]
                lines.append(
                    f"| {setting} | {variant} | {subset} | "
                    f"{int(round(r['n_objects_mean']))} | "
                    f"{_fmt(r['roc_auc_mean'])} ± {_fmt(r['roc_auc_sd'])} | "
                    f"{_fmt(r['recall_at_fpr_1pct_mean'])} ± {_fmt(r['recall_at_fpr_1pct_sd'])} | "
                    f"{_fmt(r['precision_at_top_1pct_mean'])} ± {_fmt(r['precision_at_top_1pct_sd'])} | "
                    f"{_fmt(r['recall_at_top_1pct_mean'])} ± {_fmt(r['recall_at_top_1pct_sd'])} | "
                    f"{_fmt(r['balanced_accuracy_val_th_mean'])} ± {_fmt(r['balanced_accuracy_val_th_sd'])} |"
                )
    lines.append("")
    lines.append("## 2. Seed-42 paired delta: combined_masked - complete_only")
    lines.append("")
    if paired_df.empty:
        lines.append("Paired bootstrap not run (`--n-boot 0`).")
    else:
        lines.append("| Setting | Subset | Metric | Δ | 95% CI | frac > 0 |")
        lines.append("|---|---|---|---|---|---|")
        for _, r in paired_df.iterrows():
            lines.append(
                f"| {r['setting']} | {r['eval_subset']} | {r['metric']} | "
                f"{r['estimate']:+.4f} | [{r['ci95_low']:+.4f}, {r['ci95_high']:+.4f}] | "
                f"{r['fraction_positive']:.3f} |"
            )
    lines.append("")
    lines.append("## 3. Incomplete-test AUC by available band count (five-seed mean)")
    lines.append("")
    if by_n_bands.empty:
        lines.append("No incomplete subset groups met the minimum-size criterion.")
    else:
        lines.append("| Setting | n_bands | Variant | n | ROC-AUC mean | ROC-AUC SD |")
        lines.append("|---|---|---|---|---|---|")
        for (setting, n_bands, variant), chunk in by_n_bands.groupby(
            ["setting", "n_bands", "variant"], sort=True
        ):
            lines.append(
                f"| {setting} | {int(n_bands)} | {variant} | {int(chunk['n_objects'].iloc[0])} | "
                f"{_fmt(chunk['roc_auc'].mean())} | {_fmt(chunk['roc_auc'].std(ddof=1) if len(chunk) > 1 else 0.0)} |"
            )
    lines.append("")
    lines.append("## 4. Caveats")
    lines.append("")
    lines.append(
        "- Missing bands in raw_v3 are not guaranteed missing completely at random; "
        "masked performance describes this dataset's missingness pattern, not arbitrary real-world dropout."
    )
    lines.append(
        "- The complete-only baseline imputes incomplete test rows with fixed complete-training "
        "medians; combined_masked can exploit missingness indicators natively via HistGB NaN routing."
    )
    lines.append(
        "- Complete-only validation thresholds are selected on complete validation rows while "
        "combined_masked thresholds use all validation rows; the resulting threshold transfer is "
        "reported on held-out test subsets. Source thresholds should not be assumed portable."
    )
    lines.append(
        "- v4 features were designed after the v3 retrieval audit (post-hoc/target-informed); "
        "the frozen splits are unchanged but these gains are not a prospective estimate."
    )
    lines.append(
        "- Complete and incomplete test splits are class-balanced by the frozen split protocol; "
        "precision at top budgets is prevalence-independent only for the budget itself, not for thresholded precision."
    )
    lines.append("")
    (report_dir / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-seed masked-band v4 models.")
    parser.add_argument("--complete", type=Path, default=Path("data/processed_v3/lens_features_v4.parquet"))
    parser.add_argument("--incomplete", type=Path, default=Path("data/processed_v3/lens_features_v4_incomplete.parquet"))
    parser.add_argument("--manifest", type=Path, default=Path("data/interim_v3/manifest_v3.parquet"))
    parser.add_argument("--splits-all", type=Path, default=Path("data/interim_v3/splits_v3_all.json"))
    parser.add_argument("--exp-dir", type=Path, default=Path("experiments/lens_v4_incomplete"))
    parser.add_argument("--report-dir", type=Path, default=Path("reports/lens_physics_v4/incomplete"))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    t0 = time.perf_counter()
    args.report_dir.mkdir(parents=True, exist_ok=True)
    args.exp_dir.mkdir(parents=True, exist_ok=True)

    meta_df, matrix, splits = load_v4_all_object_tables(
        args.complete, args.incomplete, args.manifest, args.splits_all
    )
    print(
        f"[v4-masked] loaded {len(meta_df)} objects x {matrix.shape[1]} features "
        f"(complete={int(meta_df['is_complete_5band'].sum())}, incomplete={int((~meta_df['is_complete_5band']).sum())})",
        flush=True,
    )

    summary_rows: list[dict[str, Any]] = []
    paired_rows: list[dict[str, Any]] = []
    bootstrap_jobs: list[dict[str, Any]] = []
    by_n_band_rows: list[dict[str, Any]] = []
    stored_probs: dict[tuple[str, int, str], np.ndarray] = {}
    stored_meta: dict[str, dict[str, np.ndarray]] = {}
    test_masks: dict[str, dict[str, np.ndarray]] = {}

    for setting in SETTINGS:
        cfg = splits["settings"][setting]
        matrices, meta_parts = materialize_v4_all_split(meta_df, matrix, cfg)
        test_meta = meta_parts["test"]
        stored_meta[setting] = test_meta
        y_val_all = meta_parts["val"]["label"]
        y_test_all = test_meta["label"]
        complete_train = meta_parts["train"]["is_complete_5band"]
        complete_val = meta_parts["val"]["is_complete_5band"]
        complete_test = test_meta["is_complete_5band"]
        masks = {
            "all": np.ones(len(y_test_all), dtype=bool),
            "complete": complete_test,
            "incomplete": ~complete_test,
        }
        test_masks[setting] = masks
        medians = fit_training_medians(matrices["train"][complete_train])
        X_val_imputed = impute_with_medians(matrices["val"], medians)
        X_test_imputed = impute_with_medians(matrices["test"], medians)

        for seed in args.seeds:
            for variant in VARIANTS:
                est, model_cfg = make_model("hist_gb", seed=seed)
                t_fit = time.perf_counter()
                if variant == "complete_only":
                    est.fit(
                        matrices["train"][complete_train],
                        meta_parts["train"]["label"][complete_train],
                    )
                    X_val = X_val_imputed[complete_val]
                    y_val = y_val_all[complete_val]
                    X_test = X_test_imputed
                elif variant == "combined_masked":
                    est.fit(matrices["train"], meta_parts["train"]["label"])
                    X_val = matrices["val"]
                    y_val = y_val_all
                    X_test = matrices["test"]
                else:
                    raise ValueError(f"Unknown variant: {variant}")
                fit_seconds = time.perf_counter() - t_fit
                t_inf = time.perf_counter()
                prob_val = est.predict_proba(X_val)[:, 1]
                prob_val_all = est.predict_proba(
                    X_val_imputed if variant == "complete_only" else matrices["val"]
                )[:, 1]
                prob_test = est.predict_proba(X_test)[:, 1]
                inference_seconds = time.perf_counter() - t_inf
                threshold = select_val_f1_threshold(y_val, prob_val)
                stored_probs[(setting, seed, variant)] = prob_test

                for subset_name in ("complete", "incomplete", "all"):
                    mask = masks[subset_name]
                    metrics = evaluate_subset(
                        y_test_all[mask], prob_test[mask], threshold
                    )
                    row = {
                        "setting": setting,
                        "variant": variant,
                        "seed": int(seed),
                        "eval_subset": subset_name,
                        "fit_seconds": round(float(fit_seconds), 3),
                        "inference_seconds": round(float(inference_seconds), 3),
                        **{
                            key: round(float(value), 5)
                            if key not in ("n_objects", "positive_count")
                            else int(round(value))
                            for key, value in metrics.items()
                        },
                    }
                    summary_rows.append(row)

                incomplete_mask = masks["incomplete"]
                for n_bands in sorted(
                    np.unique(test_meta["n_bands"][incomplete_mask])
                ):
                    mask = incomplete_mask & (test_meta["n_bands"] == n_bands)
                    if int(mask.sum()) < 20 or np.unique(y_test_all[mask]).size < 2:
                        continue
                    metrics = evaluate_subset(
                        y_test_all[mask], prob_test[mask], threshold
                    )
                    by_n_band_rows.append(
                        {
                            "setting": setting,
                            "seed": int(seed),
                            "variant": variant,
                            "n_bands": int(n_bands),
                            "n_objects": int(mask.sum()),
                            "roc_auc": round(float(metrics["roc_auc"]), 5),
                            "average_precision": round(float(metrics["average_precision"]), 5),
                            "recall_at_fpr_1pct": round(float(metrics["recall_at_fpr_1pct"]), 5),
                            "precision_at_top_1pct": round(float(metrics["precision_at_top_1pct"]), 5),
                        }
                    )

                run_dir = args.exp_dir / setting / variant / f"seed_{seed}"
                run_dir.mkdir(parents=True, exist_ok=True)
                pd.DataFrame(
                    {
                        "object_id": test_meta["object_id"],
                        "pipeline_code": test_meta["pipeline_code"],
                        "class_code": test_meta["class_code"],
                        "label": y_test_all,
                        "is_complete_5band": test_meta["is_complete_5band"],
                        "n_bands": test_meta["n_bands"],
                        "band_mask": test_meta["band_mask"],
                        "prob": prob_test.astype(np.float64),
                        "pred_val_th": (prob_test >= threshold).astype(int),
                    }
                ).to_parquet(run_dir / "test_predictions.parquet", index=False)
                pd.DataFrame(
                    {
                        "object_id": meta_parts["val"]["object_id"],
                        "pipeline_code": meta_parts["val"]["pipeline_code"],
                        "class_code": meta_parts["val"]["class_code"],
                        "label": y_val_all,
                        "is_complete_5band": meta_parts["val"]["is_complete_5band"],
                        "n_bands": meta_parts["val"]["n_bands"],
                        "prob": prob_val_all,
                        "pred_val_th": (prob_val_all >= threshold).astype(int),
                    }
                ).to_parquet(run_dir / "val_predictions.parquet", index=False)
                (run_dir / "run_config.json").write_text(
                    json.dumps(
                        {
                            "setting": setting,
                            "variant": variant,
                            "seed": seed,
                            "model": model_cfg,
                            "val_f1_threshold": float(threshold),
                            "fit_seconds": float(fit_seconds),
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )
                dump(est, run_dir / "model.joblib", compress=3)
                complete_metrics = next(
                    r for r in summary_rows[-3:] if r["eval_subset"] == "complete"
                )
                incomplete_metrics = next(
                    r for r in summary_rows[-3:] if r["eval_subset"] == "incomplete"
                )
                print(
                    f"[v4-masked][{setting}][{variant}][seed {seed}] "
                    f"AUC all={summary_rows[-1]['roc_auc']:.4f} "
                    f"complete={complete_metrics['roc_auc']:.4f} "
                    f"incomplete={incomplete_metrics['roc_auc']:.4f} "
                    f"fit={fit_seconds:.1f}s",
                    flush=True,
                )
                del est
                gc.collect()
        paired_probs = {
            variant: stored_probs[(setting, 42, variant)]
            for variant in VARIANTS
            if (setting, 42, variant) in stored_probs
        }
        for key in [k for k in stored_probs if k[0] == setting]:
            del stored_probs[key]
        if paired_probs:
            for subset_name in ("all", "complete", "incomplete"):
                mask = masks[subset_name]
                bootstrap_jobs.append(
                    {
                        "setting": setting,
                        "eval_subset": subset_name,
                        "y": y_test_all[mask],
                        "score_a": paired_probs["combined_masked"][mask],
                        "score_b": paired_probs["complete_only"][mask],
                        "strata": test_meta["strata"][mask],
                        "n_boot": args.n_boot,
                    }
                )
        del matrices, meta_parts
        gc.collect()

    if bootstrap_jobs:
        results = Parallel(n_jobs=args.workers)(
            delayed(_bootstrap_job)(job) for job in bootstrap_jobs
        )
        for job, rows in zip(bootstrap_jobs, results):
            paired_rows.extend(rows)
            auc_row = next(r for r in rows if r["metric"] == "roc_auc")
            print(
                f"[v4-masked paired][{job['setting']}][{job['eval_subset']}] "
                f"dAUC={auc_row['estimate']:+.4f} "
                f"({auc_row['ci95_low']:+.4f}, {auc_row['ci95_high']:+.4f})",
                flush=True,
            )

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(args.report_dir / "all_objects_summary.csv", index=False)
    summary_seeds = summarize_seeds(summary_df)
    summary_seeds.to_csv(args.report_dir / "all_objects_seed_summary.csv", index=False)
    paired_df = pd.DataFrame(paired_rows)
    paired_df.to_csv(args.report_dir / "all_objects_paired_bootstrap.csv", index=False)
    by_n_bands_df = pd.DataFrame(by_n_band_rows)
    by_n_bands_df.to_csv(args.report_dir / "incomplete_by_n_bands.csv", index=False)
    provenance = build_experiment_provenance(
        ROOT,
        script_path=Path(__file__).resolve(),
        source_paths=[
            ROOT / "src/lensed_agn/lens_features_v4.py",
            ROOT / "src/lensed_agn/lens_v4_datasets.py",
            ROOT / "src/lensed_agn/lens_evaluation.py",
            ROOT / "src/lensed_agn/provenance.py",
            ROOT / "scripts/extract_lens_features_v4.py",
            ROOT / "scripts/train_lens_v4_incomplete.py",
            ROOT / "scripts/train_baselines_v2.py",
        ],
        data_paths=[args.complete, args.incomplete, args.manifest, args.splits_all],
        config={
            "settings": list(SETTINGS),
            "variants": list(VARIANTS),
            "seeds": args.seeds,
            "n_boot": args.n_boot,
            "bootstrap_seed": 42,
            "bootstrap_workers": args.workers,
            "v4_feature_schema_hash": feature_schema_hash_v4(),
            "model": "HistGradientBoosting (max_iter=200, lr=0.05, leaves=31, min_leaf=20)",
        },
        seeds={"run_seeds": args.seeds, "bootstrap": 42},
    )
    results = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "seeds": args.seeds,
        "n_boot": args.n_boot,
        "provenance": provenance,
        "feature_files": {
            "complete": {"path": str(args.complete), "sha256": sha256_file(args.complete)},
            "incomplete": {"path": str(args.incomplete), "sha256": sha256_file(args.incomplete)},
        },
        "summary": summary_rows,
        "seed_summary": summary_seeds.to_dict(orient="records"),
        "paired_bootstrap": paired_rows,
    }
    (args.report_dir / "incomplete_results.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    write_report(args.report_dir, summary_seeds, paired_df, by_n_bands_df, provenance)
    print(
        f"[v4-masked] finished in {time.perf_counter() - t0:.1f}s -> {args.report_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
