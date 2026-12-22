"""Task 3: raw_v3 Domain-Shift Diagnostics (Experiments 1-6).

Runs:
  Exp 1: E1 Pipeline classification (D1 vs D2) overall, lens-only, non-lens-only
  Exp 2: Feature distribution differences (Cohen's d, KS, Wasserstein, BH-FDR)
  Exp 3: Domain feature & group permutation importance
  Exp 4: Lens-detector feature reliance (ExtraTrees MIXED, LogReg D1_TO_D2/D2_TO_D1)
  Exp 5: CNN-4 embedding domain separability (overall, lens-only, non-lens-only)
  Exp 6: Error analysis (FP/FN rates across D1/D2, lens/non-lens, ML vs CNN-4)
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any

import h5py
from joblib import load
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, wasserstein_distance
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from lensed_agn.cnn_model import CompactFiveBandCNN  # noqa: E402
from lensed_agn.provenance import environment_versions, git_commit  # noqa: E402
from lensed_agn.schema import E1_FEATURE_NAMES  # noqa: E402
from train_baselines_v2 import stratified_bootstrap_ci  # noqa: E402
from train_cnn_v3 import HDF5FiveBandDataset, fit_streaming_stats  # noqa: E402


SEED = 42


def feature_group(name: str) -> str:
    """Map an E1 feature name to one of 4 scientific groups."""
    if name.endswith(("_background", "_noise_mad")):
        return "background_noise"
    if name.endswith("_peak_snr") or name in {
        "stack_peak_snr",
        "detected_peak_count",
        "brightest_peak_snr",
        "second_peak_snr",
        "nearest_peak_to_centre_px",
        "first_peak_pair_distance_px",
    }:
        return "spatial_peaks"
    if name.endswith(("_ellipticity", "_radial_rms", "_centroid_x_offset", "_centroid_y_offset")):
        return "shape_morphology"
    if name.endswith(("_positive_sum", "_central_aperture_r2", "_central_aperture_r5")):
        return "brightness_intensity"
    raise ValueError(f"Unknown E1 feature name: {name!r}")


def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg FDR adjustment."""
    n = len(pvals)
    order = np.argsort(pvals)
    ranked = pvals[order]
    adj = np.minimum(1.0, ranked * n / (np.arange(1, n + 1)))
    for i in range(n - 2, -1, -1):
        adj[i] = min(adj[i], adj[i + 1])
    out = np.empty(n, dtype=np.float64)
    out[order] = adj
    return out


def eval_domain_clf(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    strata_te: np.ndarray,
    n_boot: int = 500,
) -> tuple[Pipeline, dict[str, Any]]:
    """Train StandardScaler + LogisticRegression for D1(0) vs D2(1) and evaluate."""
    clf = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=2000, random_state=SEED))])
    clf.fit(X_tr, y_tr)
    prob = clf.predict_proba(X_te)[:, 1]
    pred = (prob >= 0.5).astype(int)
    ci = stratified_bootstrap_ci(y_te, prob, strata_te, n_boot=n_boot, seed=SEED)
    return clf, {
        "n_test": int(len(y_te)),
        "roc_auc": float(roc_auc_score(y_te, prob)),
        "roc_auc_ci95": ci["roc_auc"],
        "average_precision": float(average_precision_score(y_te, prob)),
        "average_precision_ci95": ci["average_precision"],
        "confusion_matrix": confusion_matrix(y_te, pred, labels=[0, 1]).tolist(),
    }


def run_exp1_and_exp3(
    df: pd.DataFrame, splits: dict[str, Any], feat_cols: list[str]
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Exp 1: Pipeline classification & Exp 3: Permutation importance."""
    cfg = splits["settings"]["MIXED"]
    tr_df = df.loc[cfg["train"]]
    te_df = df.loc[cfg["test"]]

    results: dict[str, Any] = {}
    perm_rows: list[dict[str, Any]] = []

    for subset_name, mask_fn in [
        ("overall", lambda d: np.ones(len(d), dtype=bool)),
        ("lens_only", lambda d: (d["label"] == 1).to_numpy()),
        ("non_lens_only", lambda d: (d["label"] == 0).to_numpy()),
    ]:
        tr_sub = tr_df.iloc[mask_fn(tr_df)]
        te_sub = te_df.iloc[mask_fn(te_df)]
        X_tr = tr_sub[feat_cols].to_numpy(dtype=np.float64)
        y_tr = (tr_sub["pipeline_code"] == "D2").astype(int).to_numpy()
        X_te = te_sub[feat_cols].to_numpy(dtype=np.float64)
        y_te = (te_sub["pipeline_code"] == "D2").astype(int).to_numpy()
        strata_te = (te_sub["pipeline_code"].astype(str) + "_" + te_sub["class_code"].astype(str)).to_numpy()

        clf, metrics = eval_domain_clf(X_tr, y_tr, X_te, y_te, strata_te)
        results[subset_name] = metrics

        pi = permutation_importance(clf, X_te, y_te, scoring="roc_auc", n_repeats=5, random_state=SEED, n_jobs=1)
        for idx, fname in enumerate(feat_cols):
            perm_rows.append(
                {
                    "subset": subset_name,
                    "feature": fname,
                    "group": feature_group(fname),
                    "importance_mean": float(pi.importances_mean[idx]),
                    "importance_std": float(pi.importances_std[idx]),
                }
            )
        print(f"[Exp1] {subset_name}: ROC-AUC={metrics['roc_auc']:.4f} AP={metrics['average_precision']:.4f}")

    return results, pd.DataFrame(perm_rows)


def run_exp2(df: pd.DataFrame, feat_cols: list[str]) -> pd.DataFrame:
    """Exp 2: Feature distribution differences (D1 vs D2) overall, lens, non-lens."""
    rows: list[dict[str, Any]] = []
    for subset_name, sub_df in [
        ("overall", df),
        ("lens_only", df[df["label"] == 1]),
        ("non_lens_only", df[df["label"] == 0]),
    ]:
        d1 = sub_df[sub_df["pipeline_code"] == "D1"]
        d2 = sub_df[sub_df["pipeline_code"] == "D2"]
        pvals = []
        tmp = []
        for f in feat_cols:
            v1 = d1[f].to_numpy(dtype=np.float64)
            v2 = d2[f].to_numpy(dtype=np.float64)
            pooled_sd = np.sqrt(((len(v1) - 1) * v1.var(ddof=1) + (len(v2) - 1) * v2.var(ddof=1)) / (len(v1) + len(v2) - 2))
            cohens_d = (v2.mean() - v1.mean()) / pooled_sd if pooled_sd > 0 else 0.0
            ks_res = ks_2samp(v1, v2)
            w_dist = float(wasserstein_distance(v1, v2))
            pvals.append(float(ks_res.pvalue))
            tmp.append(
                {
                    "subset": subset_name,
                    "feature": f,
                    "group": feature_group(f),
                    "d1_mean": float(v1.mean()),
                    "d2_mean": float(v2.mean()),
                    "d1_median": float(np.median(v1)),
                    "d2_median": float(np.median(v2)),
                    "cohens_d": float(cohens_d),
                    "ks_stat": float(ks_res.statistic),
                    "ks_pval": float(ks_res.pvalue),
                    "wasserstein": w_dist,
                }
            )
        fdr = bh_fdr(np.array(pvals))
        for r, q in zip(tmp, fdr):
            r["ks_fdr"] = float(q)
            rows.append(r)
    return pd.DataFrame(rows)


def run_exp4(df: pd.DataFrame, splits: dict[str, Any], feat_cols: list[str], exp_base_dir: Path) -> pd.DataFrame:
    """Exp 4: Lens-detector permutation importance on held-out test sets."""
    rows: list[dict[str, Any]] = []
    for setting, mkey in [("MIXED", "extra_trees"), ("D1_TO_D2", "logreg"), ("D2_TO_D1", "logreg")]:
        te_df = df.loc[splits["settings"][setting]["test"]]
        X_te = te_df[feat_cols].to_numpy(dtype=np.float64)
        y_te = te_df["label"].to_numpy(dtype=int)
        est = load(exp_base_dir / setting / mkey / "model.joblib")
        pi = permutation_importance(est, X_te, y_te, scoring="roc_auc", n_repeats=5, random_state=SEED, n_jobs=1)
        for idx, fname in enumerate(feat_cols):
            rows.append(
                {
                    "setting": setting,
                    "model": mkey,
                    "feature": fname,
                    "group": feature_group(fname),
                    "importance_mean": float(pi.importances_mean[idx]),
                }
            )
    return pd.DataFrame(rows)


@torch.no_grad()
def run_exp5(
    manifest_df: pd.DataFrame,
    splits: dict[str, Any],
    h5_path: Path,
    ckpt_path: Path,
    batch_size: int = 256,
) -> dict[str, Any]:
    """Exp 5: CNN-4 embedding domain separability on MIXED train/test."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with h5py.File(h5_path, "r") as hf:
        raw_ids = hf["object_id"][:]
        h5_ids = [x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in raw_ids]
    id_to_idx = {oid: i for i, oid in enumerate(h5_ids)}

    cfg = splits["settings"]["MIXED"]
    tr_df = manifest_df.loc[cfg["train"]]
    te_df = manifest_df.loc[cfg["test"]]
    tr_idx = np.array([id_to_idx[o] for o in cfg["train"]], dtype=np.int64)
    te_idx = np.array([id_to_idx[o] for o in cfg["test"]], dtype=np.int64)

    mean, std, arcsinh_scale = fit_streaming_stats(h5_path, tr_idx, use_arcsinh=True)
    model = CompactFiveBandCNN().to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    model.eval()

    def _extract_embs(indices: np.ndarray, targets: np.ndarray) -> np.ndarray:
        ds = HDF5FiveBandDataset(h5_path, indices, targets, mean, std, arcsinh_scale, dihedral=False)
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
        embs = []
        for x, _ in loader:
            embs.append(model.forward_embeddings(x.to(device)).cpu().numpy())
        ds.close()
        return np.concatenate(embs, axis=0)

    E_tr = _extract_embs(tr_idx, tr_df["target"].to_numpy())
    E_te = _extract_embs(te_idx, te_df["target"].to_numpy())

    out: dict[str, Any] = {}
    for subset_name, mask_fn in [
        ("overall", lambda d: np.ones(len(d), dtype=bool)),
        ("lens_only", lambda d: (d["target"] == 1).to_numpy()),
        ("non_lens_only", lambda d: (d["target"] == 0).to_numpy()),
    ]:
        m_tr = mask_fn(tr_df)
        m_te = mask_fn(te_df)
        y_tr = (tr_df.iloc[m_tr]["pipeline_code"] == "D2").astype(int).to_numpy()
        y_te = (te_df.iloc[m_te]["pipeline_code"] == "D2").astype(int).to_numpy()
        strata_te = (te_df.iloc[m_te]["pipeline_code"].astype(str) + "_" + te_df.iloc[m_te]["class_code"].astype(str)).to_numpy()
        _, metrics = eval_domain_clf(E_tr[m_tr], y_tr, E_te[m_te], y_te, strata_te)
        out[subset_name] = metrics
        print(f"[Exp5][CNN-4 emb] {subset_name}: ROC-AUC={metrics['roc_auc']:.4f}")
    return out


def run_exp6(exp_base_dir: Path, exp_cnn_dir: Path) -> pd.DataFrame:
    """Exp 6: Error analysis (FP/FN rates) across D1/D2, lens/non-lens, ML vs CNN-4."""
    rows: list[dict[str, Any]] = []
    sources = [
        ("MIXED", "extra_trees", exp_base_dir / "MIXED" / "extra_trees" / "test_predictions.parquet"),
        ("D1_TO_D2", "logreg", exp_base_dir / "D1_TO_D2" / "logreg" / "test_predictions.parquet"),
        ("D2_TO_D1", "logreg", exp_base_dir / "D2_TO_D1" / "logreg" / "test_predictions.parquet"),
        ("MIXED", "cnn4", exp_cnn_dir / "cnn4" / "MIXED" / "seed_42" / "test_predictions.parquet"),
        ("D1_TO_D2", "cnn4", exp_cnn_dir / "cnn4" / "D1_TO_D2" / "seed_42" / "test_predictions.parquet"),
        ("D2_TO_D1", "cnn4", exp_cnn_dir / "cnn4" / "D2_TO_D1" / "seed_42" / "test_predictions.parquet"),
    ]
    for setting, model_name, ppath in sources:
        pred_df = pd.read_parquet(ppath)
        for pcode, sub in pred_df.groupby("pipeline_code"):
            y = sub["label"].to_numpy(dtype=int)
            yhat = sub["pred_val_th"].to_numpy(dtype=int)
            fp = int(((y == 0) & (yhat == 1)).sum())
            fn = int(((y == 1) & (yhat == 0)).sum())
            tn = int(((y == 0) & (yhat == 0)).sum())
            tp = int(((y == 1) & (yhat == 1)).sum())
            rows.append(
                {
                    "setting": setting,
                    "model": model_name,
                    "pipeline_code": str(pcode),
                    "n": len(sub),
                    "tp": tp,
                    "fp": fp,
                    "tn": tn,
                    "fn": fn,
                    "fpr": round(fp / max(fp + tn, 1), 4),
                    "fnr": round(fn / max(fn + tp, 1), 4),
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run raw_v3 domain-shift diagnostics.")
    parser.add_argument("--features", type=Path, default=Path("data/processed_v3/e1_features_v3.parquet"))
    parser.add_argument("--manifest", type=Path, default=Path("data/interim_v3/manifest_v3.parquet"))
    parser.add_argument("--splits", type=Path, default=Path("data/interim_v3/splits_v3.json"))
    parser.add_argument("--h5", type=Path, default=Path("data/processed_v3/images_v3.h5"))
    parser.add_argument("--exp-base-dir", type=Path, default=Path("experiments/baseline_v3"))
    parser.add_argument("--exp-cnn-dir", type=Path, default=Path("experiments/cnn_v3"))
    parser.add_argument("--out-exp-dir", type=Path, default=Path("experiments/domain_shift_v3"))
    parser.add_argument("--out-rep-dir", type=Path, default=Path("reports/domain_shift_v3"))
    args = parser.parse_args()

    args.out_exp_dir.mkdir(parents=True, exist_ok=True)
    args.out_rep_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(args.features).set_index("object_id", drop=False)
    manifest_df = pd.read_parquet(args.manifest)
    manifest_df = manifest_df[manifest_df["is_complete_5band"] == True].set_index("object_id", drop=False)  # noqa: E712
    splits = json.loads(args.splits.read_text(encoding="utf-8"))
    feat_cols = list(E1_FEATURE_NAMES)

    exp1_res, perm_df = run_exp1_and_exp3(df, splits, feat_cols)
    perm_df.to_csv(args.out_rep_dir / "domain_permutation_importance.csv", index=False)

    dist_df = run_exp2(df, feat_cols)
    dist_df.to_csv(args.out_rep_dir / "feature_distributions_d1_vs_d2.csv", index=False)

    lens_imp_df = run_exp4(df, splits, feat_cols, args.exp_base_dir)
    lens_imp_df.to_csv(args.out_rep_dir / "lens_detector_importance.csv", index=False)

    exp5_res = run_exp5(
        manifest_df,
        splits,
        args.h5,
        args.exp_cnn_dir / "cnn4" / "MIXED" / "seed_42" / "best_model.pt",
    )

    err_df = run_exp6(args.exp_base_dir, args.exp_cnn_dir)
    err_df.to_csv(args.out_rep_dir / "error_analysis.csv", index=False)

    # Top-10 domain KS plot
    top10 = dist_df[dist_df["subset"] == "overall"].nlargest(10, "ks_stat")
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(top10["feature"][::-1], top10["ks_stat"][::-1])
    ax.set_xlabel("KS Statistic (D1 vs D2)")
    ax.set_title("Top 10 Domain-Shifted E1 Features (raw_v3)")
    fig.tight_layout()
    fig.savefig(args.out_rep_dir / "top10_domain_ks.png", dpi=150)
    plt.close(fig)

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit(ROOT),
        "environment": environment_versions(),
        "exp1_e1_pipeline_classification": exp1_res,
        "exp5_cnn4_embedding_domain_classification": exp5_res,
    }
    (args.out_rep_dir / "domain_shift_v3_results.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print("Saved domain_shift_v3 results.")


if __name__ == "__main__":
    main()
