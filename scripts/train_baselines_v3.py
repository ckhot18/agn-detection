"""PART B: Classical ML Baselines & Evaluation on raw_v3.

Trains DummyClassifier, LogisticRegression, ExtraTreesClassifier, and
HistGradientBoostingClassifier on the frozen 56 E1 features using
data/interim_v3/splits_v3.json across MIXED (plus D1-only / D2-only test
breakdowns), D1_TO_D2, and D2_TO_D1.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
from typing import Any

from joblib import dump
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
)

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from lensed_agn.provenance import environment_versions, git_commit, sha256_file  # noqa: E402
from lensed_agn.schema import E1_FEATURE_NAMES, feature_schema_hash  # noqa: E402
from train_baselines_v2 import (  # noqa: E402
    MODEL_LABELS,
    MODEL_ORDER,
    SEED,
    SETTINGS,
    make_model,
    select_val_f1_threshold,
    stratified_bootstrap_ci,
)


def compute_metrics(
    sub_df: pd.DataFrame,
    prob: np.ndarray,
    val_threshold: float,
    n_boot: int = 1000,
    seed: int = SEED,
) -> dict[str, Any]:
    """Compute ROC-AUC, AP, balanced accuracy, precision, recall, F1, CM, and 95% CIs."""
    y_true = sub_df["label"].to_numpy(dtype=int)
    strata = (sub_df["pipeline_code"].astype(str) + "_" + sub_df["class_code"].astype(str)).to_numpy()
    ci = stratified_bootstrap_ci(y_true, prob, strata, n_boot=n_boot, seed=seed)

    def _at_thresh(th: float) -> dict[str, Any]:
        pred = (prob >= th).astype(int)
        return {
            "threshold": float(th),
            "balanced_accuracy": float(balanced_accuracy_score(y_true, pred)),
            "precision": float(precision_score(y_true, pred, zero_division=0)),
            "recall": float(recall_score(y_true, pred, zero_division=0)),
            "f1": float(f1_score(y_true, pred, zero_division=0)),
            "confusion_matrix": confusion_matrix(y_true, pred, labels=[0, 1]).tolist(),
        }

    return {
        "n_objects": int(len(sub_df)),
        "positive_count": int(y_true.sum()),
        "negative_count": int((1 - y_true).sum()),
        "roc_auc": float(roc_auc_score(y_true, prob)),
        "roc_auc_ci95": ci["roc_auc"],
        "average_precision": float(average_precision_score(y_true, prob)),
        "average_precision_ci95": ci["average_precision"],
        "at_threshold_0_50": _at_thresh(0.50),
        "at_val_f1_threshold": _at_thresh(val_threshold),
    }


def run_baselines_v3(
    features_path: Path,
    splits_path: Path,
    exp_dir: Path,
    report_dir: Path,
    seed: int = SEED,
    n_boot: int = 1000,
) -> dict[str, Any]:
    """Train and evaluate all 4 classical ML baselines across MIXED, D1_TO_D2, D2_TO_D1."""
    t0 = time.perf_counter()
    df = pd.read_parquet(features_path).set_index("object_id", drop=False)
    splits = json.loads(splits_path.read_text(encoding="utf-8"))
    feat_cols = list(E1_FEATURE_NAMES)

    exp_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    all_results: dict[str, Any] = {}
    summary_rows: list[dict[str, Any]] = []

    for setting in SETTINGS:
        cfg_s = splits["settings"][setting]
        tr_df = df.loc[cfg_s["train"]]
        va_df = df.loc[cfg_s["val"]]
        te_df = df.loc[cfg_s["test"]]

        X_tr = tr_df[feat_cols].to_numpy(dtype=np.float64)
        y_tr = tr_df["label"].to_numpy(dtype=int)
        X_va = va_df[feat_cols].to_numpy(dtype=np.float64)
        y_va = va_df["label"].to_numpy(dtype=int)
        X_te = te_df[feat_cols].to_numpy(dtype=np.float64)

        setting_res: dict[str, Any] = {}
        fig_roc, ax_roc = plt.subplots(figsize=(6, 5))
        fig_pr, ax_pr = plt.subplots(figsize=(6, 5))

        for mkey in MODEL_ORDER:
            est, mcfg = make_model(mkey, seed=seed)
            t_fit = time.perf_counter()
            est.fit(X_tr, y_tr)
            fit_time = time.perf_counter() - t_fit

            t_inf = time.perf_counter()
            prob_va = est.predict_proba(X_va)[:, 1]
            prob_te = est.predict_proba(X_te)[:, 1]
            inf_time = time.perf_counter() - t_inf

            val_th = select_val_f1_threshold(y_va, prob_va)
            val_metrics = compute_metrics(va_df, prob_va, val_th, n_boot=n_boot, seed=seed)
            te_metrics = compute_metrics(te_df, prob_te, val_th, n_boot=n_boot, seed=seed)

            model_out: dict[str, Any] = {
                "model_key": mkey,
                "model_label": MODEL_LABELS[mkey],
                "config": mcfg,
                "fit_seconds": round(fit_time, 3),
                "inference_seconds": round(inf_time, 3),
                "val_f1_threshold": float(val_th),
                "val": val_metrics,
                "test": te_metrics,
            }

            if setting == "MIXED":
                for pcode in ("D1", "D2"):
                    mask = (te_df["pipeline_code"] == pcode).to_numpy()
                    model_out[f"test_{pcode}"] = compute_metrics(
                        te_df.iloc[mask], prob_te[mask], val_th, n_boot=n_boot, seed=seed
                    )

            # Save model & predictions
            run_dir = exp_dir / setting / mkey
            run_dir.mkdir(parents=True, exist_ok=True)
            dump(est, run_dir / "model.joblib")
            pred_df = pd.DataFrame(
                {
                    "object_id": te_df["object_id"].to_numpy(),
                    "pipeline_code": te_df["pipeline_code"].to_numpy(),
                    "class_code": te_df["class_code"].to_numpy(),
                    "label": te_df["label"].to_numpy(dtype=int),
                    "prob": prob_te,
                    "pred_val_th": (prob_te >= val_th).astype(int),
                }
            )
            pred_df.to_parquet(run_dir / "test_predictions.parquet", index=False)

            fpr, tpr, _ = roc_curve(te_df["label"].to_numpy(dtype=int), prob_te)
            ax_roc.plot(fpr, tpr, label=f"{MODEL_LABELS[mkey]} ({te_metrics['roc_auc']:.4f})")
            prec, rec, _ = precision_recall_curve(te_df["label"].to_numpy(dtype=int), prob_te)
            ax_pr.plot(rec, prec, label=f"{MODEL_LABELS[mkey]} ({te_metrics['average_precision']:.4f})")

            setting_res[mkey] = model_out
            summary_rows.append(
                {
                    "setting": setting,
                    "model": mkey,
                    "val_roc_auc": round(val_metrics["roc_auc"], 4),
                    "test_roc_auc": round(te_metrics["roc_auc"], 4),
                    "test_ap": round(te_metrics["average_precision"], 4),
                    "test_f1_val_th": round(te_metrics["at_val_f1_threshold"]["f1"], 4),
                    "test_bal_acc_val_th": round(
                        te_metrics["at_val_f1_threshold"]["balanced_accuracy"], 4
                    ),
                    "fit_s": round(fit_time, 2),
                }
            )
            print(
                f"[{setting}] {mkey}: val_AUC={val_metrics['roc_auc']:.4f} "
                f"test_AUC={te_metrics['roc_auc']:.4f} test_AP={te_metrics['average_precision']:.4f}"
            )

        ax_roc.plot([0, 1], [0, 1], "k--", alpha=0.4)
        ax_roc.set_xlabel("FPR")
        ax_roc.set_ylabel("TPR")
        ax_roc.set_title(f"ROC — {setting} (raw_v3)")
        ax_roc.legend(loc="lower right")
        fig_roc.tight_layout()
        fig_roc.savefig(report_dir / f"roc_{setting}.png", dpi=150)
        plt.close(fig_roc)

        ax_pr.set_xlabel("Recall")
        ax_pr.set_ylabel("Precision")
        ax_pr.set_title(f"PR — {setting} (raw_v3)")
        ax_pr.legend(loc="lower left")
        fig_pr.tight_layout()
        fig_pr.savefig(report_dir / f"pr_{setting}.png", dpi=150)
        plt.close(fig_pr)

        all_results[setting] = setting_res

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(report_dir / "baseline_v3_summary.csv", index=False)

    full_report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "seed": seed,
        "n_boot": n_boot,
        "feature_schema_hash": feature_schema_hash(),
        "features_sha256": sha256_file(features_path),
        "splits_sha256": sha256_file(splits_path),
        "git_commit": git_commit(ROOT),
        "environment": environment_versions(),
        "results": all_results,
    }
    (report_dir / "baseline_v3_results.json").write_text(
        json.dumps(full_report, indent=2), encoding="utf-8"
    )
    return full_report


def main() -> None:
    """CLI entry point for raw_v3 classical ML baselines."""
    parser = argparse.ArgumentParser(description="Train and evaluate raw_v3 classical ML baselines.")
    parser.add_argument("--features", type=Path, default=Path("data/processed_v3/e1_features_v3.parquet"))
    parser.add_argument("--splits", type=Path, default=Path("data/interim_v3/splits_v3.json"))
    parser.add_argument("--exp-dir", type=Path, default=Path("experiments/baseline_v3"))
    parser.add_argument("--report-dir", type=Path, default=Path("reports/baseline_v3"))
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--n-boot", type=int, default=1000)
    args = parser.parse_args()

    run_baselines_v3(
        features_path=args.features,
        splits_path=args.splits,
        exp_dir=args.exp_dir,
        report_dir=args.report_dir,
        seed=args.seed,
        n_boot=args.n_boot,
    )


if __name__ == "__main__":
    main()
