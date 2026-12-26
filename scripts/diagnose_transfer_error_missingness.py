"""Transfer-mechanism, low-FPR error, and missing-band shortcut diagnostics (raw_v3).

Read-only with respect to frozen data/splits and saved v4 outputs.  All analyses
are post-hoc exploratory diagnostics on the frozen benchmark; target test labels
are used for descriptive error/shift summaries only (never for fitting or
selecting the evaluated saved models).  The only newly fitted models are
diagnostic missingness-only classifiers, trained on source splits with fixed
HistGradientBoosting configs (five seeds) and logistic regression for comparison.

Outputs (default ``reports/transfer_error_missingness_2026-12-26``):
    TRANSFER_ERROR_MISSINGNESS_REPORT.md
    transfer_error_missingness_results.json
    feature_shift_by_setting.csv
    feature_group_shift_summary.csv
    family_shift_summary.csv
    v4_group_ablation_vs_shift.csv
    error_summary.csv
    error_feature_summary.csv
    error_feature_contrasts.csv
    error_examples.csv
    rescued_lost_summary.csv
    rescued_lost_objects.csv
    rescued_lost_feature_summary.csv
    missingness_by_stratum.csv
    missingness_mask_distribution.csv
    missingness_mask_distances.csv
    missingness_association_tests.csv
    missingness_shortcut_metrics.csv
    missingness_shortcut_summary.csv
    all_object_reference_summary.csv
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
import warnings
from typing import Any, Iterable

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT, ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from lensed_agn.lens_evaluation import retrieval_metrics_summary  # noqa: E402
from lensed_agn.lens_features import LENS_FEATURE_NAMES  # noqa: E402
from lensed_agn.lens_features_v4 import V4_FEATURE_GROUPS, V4_FEATURE_NAMES  # noqa: E402
from lensed_agn.lens_model_verifier import VERIFIER_FEATURE_NAMES  # noqa: E402
from lensed_agn.provenance import build_experiment_provenance, sha256_file  # noqa: E402
from train_baselines_v2 import make_model  # noqa: E402

DEFAULT_OUT_DIR = Path("reports/transfer_error_missingness_2026-12-26")
BANDS: tuple[str, ...] = ("g", "r", "i", "z", "y")
BAND_BITS: dict[str, int] = {b: 1 << i for i, b in enumerate(BANDS)}
SEED = 42
HISTGB_SEEDS: tuple[int, ...] = (42, 101, 202, 303, 404)
DEV_SETTINGS: tuple[str, ...] = ("D1_TO_D2", "D2_TO_D1")
ALL_SETTINGS: tuple[str, ...] = ("ALL_MIXED", "ALL_D1_TO_D2", "ALL_D2_TO_D1")
TARGET_FPR = 0.01
TOP_BUDGET = 0.01
MISSINGNESS_FEATURES: tuple[str, ...] = (
    "n_bands",
    "missing_g",
    "missing_r",
    "missing_i",
    "missing_z",
    "missing_y",
)
ERROR_MODELS: dict[str, tuple[str, str]] = {
    "lens_115": ("lens_v4", "lens_115"),
    "lens_v4_83": ("lens_v4", "lens_v4_83"),
    "lens_v4_83_plus_verifier": ("lens_verifier_v4", "lens_v4_83_plus_verifier"),
    "verifier_13": ("lens_verifier_v4", "verifier_13"),
}
KEY_V4_FEATURES: tuple[str, ...] = (
    "mg_stack_peak_snr",
    "mg_pairs_valid_count",
    "mg_achromatic_pair_frac",
    "mg_geom_n_matched",
    "arc_resid_flux_frac",
    "arc_resid_peak_snr",
    "arc_az_cv",
    "arc_crossband_corr_mean",
    "az_fourier_m2_coh",
    "map_crossband_corr_mean",
    "scale_ratio_s2_s1",
    "autocorr_lag1",
)
REPORT_FEATURES: tuple[str, ...] = KEY_V4_FEATURES + tuple(VERIFIER_FEATURE_NAMES)
STRUCTURAL_FEATURES: tuple[str, ...] = (
    "lmv_n_peaks",
    "lmv_sis_evidence",
    "lmv_pair_opposition",
    "lmv_ring_radius_cv",
    "lmv_ell_arc_flux_frac",
    "lmv_ell_arc_corr_mean",
    "arc_resid_flux_frac",
    "arc_az_cv",
    "az_fourier_m2_coh",
)
VERIFIER_GROUPS: dict[str, str] = {
    "lmv_n_peaks": "verifier_peaks_ring",
    "lmv_ring_radius_cv": "verifier_peaks_ring",
    "lmv_pair_opposition": "verifier_peaks_ring",
    "lmv_sis2_rms_norm": "verifier_sis",
    "lmv_sis3_rms_norm": "verifier_sis",
    "lmv_sis4_rms_norm": "verifier_sis",
    "lmv_sis4_theta_e": "verifier_sis",
    "lmv_sis_evidence": "verifier_sis",
    "lmv_ell_arc_flux_frac": "verifier_arc",
    "lmv_ell_arc_peak_snr": "verifier_arc",
    "lmv_ell_arc_az_cv": "verifier_arc",
    "lmv_ell_arc_coverage": "verifier_arc",
    "lmv_ell_arc_corr_mean": "verifier_arc",
}
V4_GROUPS_MAP: dict[str, str] = {
    feat: group for group, feats in V4_FEATURE_GROUPS.items() for feat in feats
}
FLUX_NOISE_SUFFIXES = {"background", "noise", "peak_snr", "log_flux_r12", "log_flux_r3"}


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        value = float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, float):
        return value if np.isfinite(value) else None
    if isinstance(value, Path):
        return value.as_posix()
    return value


def _fmt(value: Any, digits: int = 4) -> str:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return "NA"
    if not np.isfinite(v):
        return "NA"
    return f"{v:.{digits}f}"


def _md_table(
    df: pd.DataFrame,
    columns: list[str],
    *,
    digits: dict[str, int] | None = None,
    max_rows: int | None = None,
) -> list[str]:
    """Render a compact Markdown table for the report."""
    if df is None or len(df) == 0:
        return ["_(no rows)_"]
    digits = digits or {}
    sub = df[columns] if max_rows is None else df.head(max_rows)[columns]
    lines = ["| " + " | ".join(columns) + " |", "|" + "|".join(["---"] * len(columns)) + "|"]
    for _, row in sub.iterrows():
        cells: list[str] = []
        for col in columns:
            val = row[col]
            if isinstance(val, (bool, np.bool_)):
                cells.append("True" if bool(val) else "False")
            elif isinstance(val, (int, np.integer)):
                cells.append(f"{int(val):,}")
            elif isinstance(val, (float, np.floating)):
                cells.append(_fmt(val, digits.get(col, 4)))
            else:
                text = str(val)
                if text == "nan":
                    text = "NA"
                cells.append(text.replace("|", "/"))
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def v3_feature_group(name: str) -> str:
    """Coarse semantic group for v3 image/texture features."""
    if name.startswith("color_"):
        return "v3_color"
    if name.startswith("peak") or name == "peak_count":
        return "v3_pair"
    if "_" in name:
        band, suffix = name.split("_", 1)
        if band in BANDS:
            if suffix in FLUX_NOISE_SUFFIXES:
                return "v3_band_flux_noise"
            return "v3_band_morphology"
    return "v3_other"


def build_feature_metadata() -> dict[str, dict[str, str]]:
    """Return feature -> group/family mappings for all declared feature sets."""
    meta: dict[str, dict[str, str]] = {}
    for name in LENS_FEATURE_NAMES:
        meta[name] = {"family": "v3_image", "group": v3_feature_group(name)}
    for name in V4_FEATURE_NAMES:
        meta[name] = {"family": "v4_physics", "group": V4_GROUPS_MAP[name]}
    for name in VERIFIER_FEATURE_NAMES:
        meta[name] = {"family": "verifier", "group": VERIFIER_GROUPS[name]}
    return meta


def missingness_features(manifest: pd.DataFrame) -> pd.DataFrame:
    """Build manifest-only missingness indicator features (no photometry)."""
    out = pd.DataFrame({"object_id": manifest["object_id"].astype(str).to_numpy()})
    mask = manifest["band_mask"].to_numpy(dtype=int)
    out["n_bands"] = manifest["n_bands"].to_numpy(dtype=int)
    for band, bit in BAND_BITS.items():
        out[f"missing_{band}"] = ((mask & bit) == 0).astype(int)
    out["missing_any"] = (out["n_bands"] < 5).astype(int)
    return out


def threshold_for_target_fpr(
    y_true: np.ndarray, prob: np.ndarray, target_fpr: float
) -> dict[str, float]:
    """Choose the highest-TPR threshold with source FPR <= target_fpr (source-only)."""
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(prob, dtype=float)
    if len(np.unique(y)) < 2:
        raise ValueError("threshold selection requires both classes")
    fpr, tpr, thresholds = roc_curve(y, p)
    eligible = np.where(fpr <= target_fpr + 1e-12)[0]
    if len(eligible) == 0:
        return {"threshold": float("inf"), "source_fpr": 0.0, "source_tpr": 0.0}
    best_tpr = float(np.max(tpr[eligible]))
    candidates = eligible[np.isclose(tpr[eligible], best_tpr, rtol=0, atol=1e-12)]
    idx = int(candidates[0])  # earliest index = highest threshold / lowest FPR
    threshold = float(thresholds[idx])
    if not np.isfinite(threshold):
        threshold = float(np.max(p) + np.finfo(float).eps)
    return {
        "threshold": threshold,
        "source_fpr": float(fpr[idx]),
        "source_tpr": float(tpr[idx]),
    }


def flag_top_fraction(prob: np.ndarray, fraction: float) -> tuple[np.ndarray, int]:
    """Stable label-free top-k budget selector (matches lens_evaluation)."""
    p = np.asarray(prob, dtype=float)
    n = len(p)
    k = max(1, int(round(fraction * n)))
    order = np.argsort(-p, kind="mergesort")[:k]
    flagged = np.zeros(n, dtype=bool)
    flagged[order] = True
    return flagged, k


def error_counts(y_true: np.ndarray, flagged: np.ndarray) -> dict[str, Any]:
    """Confusion counts and retrieval rates for a binary flagging decision."""
    y = np.asarray(y_true, dtype=int)
    f = np.asarray(flagged, dtype=bool)
    tp = int((f & (y == 1)).sum())
    fp = int((f & (y == 0)).sum())
    fn = int(((~f) & (y == 1)).sum())
    tn = int(((~f) & (y == 0)).sum())
    n_pos = tp + fn
    n_neg = tn + fp
    recall = tp / n_pos if n_pos else float("nan")
    fpr = fp / n_neg if n_neg else float("nan")
    precision = tp / (tp + fp) if (tp + fp) else float("nan")
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "n_flagged": tp + fp,
        "flag_rate": float((tp + fp) / max(len(y), 1)),
        "recall": float(recall),
        "false_positive_rate": float(fpr),
        "precision": float(precision),
        "balanced_accuracy": float(0.5 * (recall + (1.0 - fpr))),
    }


def _class_stats(matrix: np.ndarray) -> dict[str, np.ndarray]:
    """NaN-aware mean/std/quantiles per feature column."""
    x = np.asarray(matrix, dtype=float)
    with np.errstate(all="ignore"):
        return {
            "mean": np.nanmean(x, axis=0),
            "std": np.nanstd(x, axis=0, ddof=0),
            "q25": np.nanpercentile(x, 25, axis=0) if x.size else np.full(x.shape[1], np.nan),
            "median": np.nanmedian(x, axis=0),
            "q75": np.nanpercentile(x, 75, axis=0) if x.size else np.full(x.shape[1], np.nan),
        }


def _safe_scale(scale: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    out = np.where(np.isfinite(scale) & (np.abs(scale) > 1e-9), scale, fallback)
    return np.where(np.isfinite(out) & (np.abs(out) > 1e-9), out, 1.0)


def compute_feature_shift(
    feature_df: pd.DataFrame,
    manifest: pd.DataFrame,
    src_ids: Iterable[str],
    tgt_ids: Iterable[str],
    feature_names: Iterable[str],
    feature_meta: dict[str, dict[str, str]],
    setting: str,
) -> pd.DataFrame:
    """Label-conditional source-vs-target feature shift statistics (descriptive)."""
    names = list(feature_names)
    src_ids = list(map(str, src_ids))
    tgt_ids = list(map(str, tgt_ids))
    labels = manifest.set_index(manifest["object_id"].astype(str))["target"].astype(int)
    y_src = labels.loc[src_ids].to_numpy(dtype=int)
    y_tgt = labels.loc[tgt_ids].to_numpy(dtype=int)
    x_src = feature_df.loc[src_ids, names].to_numpy(dtype=float)
    x_tgt = feature_df.loc[tgt_ids, names].to_numpy(dtype=float)
    src_stats = {
        "L": _class_stats(x_src[y_src == 1]),
        "N": _class_stats(x_src[y_src == 0]),
    }
    tgt_stats = {
        "L": _class_stats(x_tgt[y_tgt == 1]),
        "N": _class_stats(x_tgt[y_tgt == 0]),
    }
    mean_scale = _safe_scale(
        np.sqrt(0.5 * (src_stats["L"]["std"] ** 2 + src_stats["N"]["std"] ** 2)),
        np.ones(len(names)),
    )
    iqr_src = 0.5 * (
        (src_stats["L"]["q75"] - src_stats["L"]["q25"]) + (src_stats["N"]["q75"] - src_stats["N"]["q25"])
    )
    robust_scale = _safe_scale(iqr_src, mean_scale)

    def effect(stat_l: str, stat_n: str, scale: np.ndarray, kind: str) -> tuple[np.ndarray, ...]:
        src_eff = (src_stats["L"][kind] - src_stats["N"][kind]) / scale
        tgt_eff = (tgt_stats["L"][kind] - tgt_stats["N"][kind]) / scale
        shift_l = (tgt_stats["L"][kind] - src_stats["L"][kind]) / scale
        shift_n = (tgt_stats["N"][kind] - src_stats["N"][kind]) / scale
        return src_eff, tgt_eff, shift_l, shift_n

    src_eff_m, tgt_eff_m, shift_l_m, shift_n_m = effect("L", "N", mean_scale, "mean")
    src_eff_r, tgt_eff_r, shift_l_r, shift_n_r = effect("L", "N", robust_scale, "median")

    def reversal(src_eff: np.ndarray, tgt_eff: np.ndarray, minimum: float) -> np.ndarray:
        return (src_eff * tgt_eff < 0) & (np.minimum(np.abs(src_eff), np.abs(tgt_eff)) >= minimum)

    rows = []
    for i, name in enumerate(names):
        meta = feature_meta.get(name, {"family": "unknown", "group": "unknown"})
        rows.append(
            {
                "setting": setting,
                "family": meta["family"],
                "group": meta["group"],
                "feature": name,
                "source_effect_mean": src_eff_m[i],
                "target_effect_mean": tgt_eff_m[i],
                "shift_L_mean": shift_l_m[i],
                "shift_N_mean": shift_n_m[i],
                "separation_change_mean": abs(tgt_eff_m[i]) - abs(src_eff_m[i]),
                "reversal_mean": bool(reversal(src_eff_m, tgt_eff_m, 0.1)[i]),
                "source_effect_robust": src_eff_r[i],
                "target_effect_robust": tgt_eff_r[i],
                "shift_L_robust": shift_l_r[i],
                "shift_N_robust": shift_n_r[i],
                "separation_change_robust": abs(tgt_eff_r[i]) - abs(src_eff_r[i]),
                "total_shift_robust": 0.5 * (abs(shift_l_r[i]) + abs(shift_n_r[i])),
                "common_shift_robust": 0.5 * abs(shift_l_r[i] + shift_n_r[i]),
                "differential_shift_robust": 0.5 * abs(shift_l_r[i] - shift_n_r[i]),
                "reversal_robust": bool(reversal(src_eff_r, tgt_eff_r, 0.1)[i]),
                "reversal_strong_robust": bool(reversal(src_eff_r, tgt_eff_r, 0.25)[i]),
                "source_mean_L": src_stats["L"]["mean"][i],
                "source_mean_N": src_stats["N"]["mean"][i],
                "source_median_L": src_stats["L"]["median"][i],
                "source_median_N": src_stats["N"]["median"][i],
                "target_mean_L": tgt_stats["L"]["mean"][i],
                "target_mean_N": tgt_stats["N"]["mean"][i],
                "target_median_L": tgt_stats["L"]["median"][i],
                "target_median_N": tgt_stats["N"]["median"][i],
                "source_scale_mean": mean_scale[i],
                "source_scale_robust": robust_scale[i],
            }
        )
    return pd.DataFrame(rows).round(6)


def summarize_group_shift(shift_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate shift metrics by setting/family/group."""
    group_cols = ["setting", "family", "group"]
    grouped = shift_df.groupby(group_cols)
    out = grouped.agg(
        n_features=("feature", "count"),
        mean_total_shift_robust=("total_shift_robust", "mean"),
        median_total_shift_robust=("total_shift_robust", "median"),
        p90_total_shift_robust=("total_shift_robust", lambda s: float(np.nanpercentile(s, 90))),
        mean_separation_change_robust=("separation_change_robust", "mean"),
        median_separation_change_robust=("separation_change_robust", "median"),
        mean_abs_source_effect_robust=("source_effect_robust", lambda s: float(np.nanmean(np.abs(s)))),
        mean_abs_target_effect_robust=("target_effect_robust", lambda s: float(np.nanmean(np.abs(s)))),
        reversal_count_robust=("reversal_robust", "sum"),
        reversal_fraction_robust=("reversal_robust", "mean"),
        strong_reversal_count_robust=("reversal_strong_robust", "sum"),
        mean_common_shift_robust=("common_shift_robust", "mean"),
        mean_differential_shift_robust=("differential_shift_robust", "mean"),
        reversal_fraction_mean=("reversal_mean", "mean"),
    ).reset_index()
    return out.round(6)


def load_feature_tables(root: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    v3 = pd.read_parquet(root / "data/processed_v3/lens_features_v3.parquet")
    v4 = pd.read_parquet(root / "data/processed_v3/lens_features_v4.parquet")
    ver = pd.read_parquet(root / "data/processed_v3/lens_verifier_v4.parquet")
    for df, name in ((v3, "v3"), (v4, "v4"), (ver, "verifier")):
        if df["object_id"].astype(str).duplicated().any():
            raise ValueError(f"duplicate object_id in {name} feature table")
    v3 = v3.assign(object_id=v3["object_id"].astype(str)).set_index("object_id")
    v4 = v4.assign(object_id=v4["object_id"].astype(str)).set_index("object_id")
    ver = ver.assign(object_id=ver["object_id"].astype(str)).set_index("object_id")
    combined = v4[list(V4_FEATURE_NAMES)].join(ver[list(VERIFIER_FEATURE_NAMES)], how="inner")
    if len(combined) != len(v4) or len(combined) != len(ver):
        raise ValueError("v4/verifier complete-object feature tables do not align")
    return v3, v4, ver, combined


def v4_ablation_join(
    root: Path, group_summary: pd.DataFrame
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Join saved v4 feel-group ablation drops with feature-shift diagnostics."""
    main = pd.read_csv(root / "reports/lens_physics_v4/summary_main.csv")
    ablation = pd.read_csv(root / "reports/lens_physics_v4/summary_ablation.csv")
    rows: list[dict[str, Any]] = []
    for setting in DEV_SETTINGS:
        full = main[(main["setting"] == setting) & (main["feature_set"] == "lens_v4_83")]
        if len(full) != 1:
            raise ValueError(f"expected one lens_v4_83 row for {setting}")
        full_row = full.iloc[0]
        for group in V4_FEATURE_GROUPS:
            minus = ablation[(ablation["setting"] == setting) & (ablation["feature_set"] == f"v4_minus_{group}")]
            only = ablation[(ablation["setting"] == setting) & (ablation["feature_set"] == f"v4_only_{group}")]
            if len(minus) != 1 or len(only) != 1:
                raise ValueError(f"missing ablation row {setting}/{group}")
            shift = group_summary[
                (group_summary["setting"] == setting)
                & (group_summary["family"] == "v4_physics")
                & (group_summary["group"] == group)
            ]
            if len(shift) != 1:
                raise ValueError(f"missing shift row {setting}/{group}")
            mrow = minus.iloc[0]
            orow = only.iloc[0]
            srow = shift.iloc[0]
            rows.append(
                {
                    "setting": setting,
                    "group": group,
                    "n_features": int(srow["n_features"]),
                    "full_auc": float(full_row["test_roc_auc_mean"]),
                    "full_ap": float(full_row["test_average_precision_mean"]),
                    "full_r1": float(full_row["test_recall_at_fpr_1pct_mean"]),
                    "minus_auc": float(mrow["test_roc_auc_mean"]),
                    "minus_ap": float(mrow["test_average_precision_mean"]),
                    "minus_r1": float(mrow["test_recall_at_fpr_1pct_mean"]),
                    "auc_drop_minus": float(full_row["test_roc_auc_mean"]) - float(mrow["test_roc_auc_mean"]),
                    "ap_drop_minus": float(full_row["test_average_precision_mean"]) - float(mrow["test_average_precision_mean"]),
                    "r1_drop_minus": float(full_row["test_recall_at_fpr_1pct_mean"]) - float(mrow["test_recall_at_fpr_1pct_mean"]),
                    "only_auc": float(orow["test_roc_auc_mean"]),
                    "only_ap": float(orow["test_average_precision_mean"]),
                    "only_r1": float(orow["test_recall_at_fpr_1pct_mean"]),
                    "mean_total_shift_robust": float(srow["mean_total_shift_robust"]),
                    "median_total_shift_robust": float(srow["median_total_shift_robust"]),
                    "mean_separation_change_robust": float(srow["mean_separation_change_robust"]),
                    "reversal_fraction_robust": float(srow["reversal_fraction_robust"]),
                    "mean_common_shift_robust": float(srow["mean_common_shift_robust"]),
                    "mean_differential_shift_robust": float(srow["mean_differential_shift_robust"]),
                }
            )
    joined = pd.DataFrame(rows)
    corr: dict[str, Any] = {}
    shift_cols = [
        "mean_total_shift_robust",
        "median_total_shift_robust",
        "mean_separation_change_robust",
        "reversal_fraction_robust",
        "mean_common_shift_robust",
        "mean_differential_shift_robust",
    ]
    for setting in DEV_SETTINGS:
        sub = joined[joined["setting"] == setting]
        corr[setting] = {}
        for shift_col in shift_cols:
            for ablation_col in ("auc_drop_minus", "r1_drop_minus"):
                rho, p = spearmanr(sub[shift_col], sub[ablation_col], nan_policy="omit")
                corr[setting][f"{shift_col}_vs_{ablation_col}"] = {
                    "spearman_rho": float(rho),
                    "p_value": float(p),
                    "n_groups": int(len(sub)),
                }
    return joined.round(6), corr


def load_seed42_predictions(
    root: Path, family: str, feature_set: str, setting: str, partition: str
) -> pd.DataFrame:
    path = root / "experiments" / family / setting / feature_set / f"seed_{SEED}" / f"{partition}_predictions.parquet"
    if not path.exists():
        raise FileNotFoundError(path)
    df = pd.read_parquet(path)
    df["object_id"] = df["object_id"].astype(str)
    return df


def _saved_threshold_lookup(root: Path) -> dict[tuple[str, str, int], float]:
    """Read saved validation-F1 thresholds from committed run tables."""
    lookup: dict[tuple[str, str, int], float] = {}
    for rel in ("reports/lens_physics_v4/runs.csv", "reports/lens_physics_v4/verifier_pilot/runs.csv"):
        path = root / rel
        if not path.exists():
            continue
        runs = pd.read_csv(path)
        for row in runs.itertuples(index=False):
            key = (str(row.setting), str(row.feature_set), int(row.seed))
            value = float(row.val_f1_threshold)
            if key in lookup and not np.isclose(lookup[key], value, atol=1e-12):
                raise ValueError(f"inconsistent saved thresholds for {key}")
            lookup[key] = value
    return lookup


def _quantile_summary(df: pd.DataFrame, feature_names: list[str]) -> dict[str, Any]:
    if len(df) == 0:
        nan_map = {f: float("nan") for f in feature_names}
        return {
            "n": 0,
            "median": dict(nan_map),
            "q25": dict(nan_map),
            "q75": dict(nan_map),
            "mean": dict(nan_map),
        }
    x = df[feature_names].to_numpy(dtype=float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(x, axis=0)
        q25 = np.nanpercentile(x, 25, axis=0)
        q75 = np.nanpercentile(x, 75, axis=0)
        mean = np.nanmean(x, axis=0)
    return {
        "n": int(len(df)),
        "median": {f: float(v) for f, v in zip(feature_names, med)},
        "q25": {f: float(v) for f, v in zip(feature_names, q25)},
        "q75": {f: float(v) for f, v in zip(feature_names, q75)},
        "mean": {f: float(v) for f, v in zip(feature_names, mean)},
    }


def analyze_errors(
    root: Path,
    manifest: pd.DataFrame,
    splits: dict[str, Any],
    combined_features: pd.DataFrame,
    threshold_lookup: dict[tuple[str, str, int], float],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Low-FPR, top-k, and source-threshold error diagnostics using seed-42 predictions."""
    manifest_idx = manifest.assign(object_id=manifest["object_id"].astype(str)).set_index("object_id")
    report_features = list(REPORT_FEATURES)
    summary_rows: list[dict[str, Any]] = []
    feature_long_rows: list[dict[str, Any]] = []
    contrast_rows: list[dict[str, Any]] = []
    example_rows: list[dict[str, Any]] = []
    saved_frames: dict[tuple[str, str], dict[str, Any]] = {}

    for setting in ("MIXED",) + DEV_SETTINGS:
        test_ids = list(map(str, splits["settings"][setting]["test"]))
        val_ids = list(map(str, splits["settings"][setting]["val"]))
        for model_name, (family, feature_set) in ERROR_MODELS.items():
            val_df = load_seed42_predictions(root, family, feature_set, setting, "val").set_index("object_id")
            test_df = load_seed42_predictions(root, family, feature_set, setting, "test").set_index("object_id")
            if set(val_df.index) != set(val_ids) or set(test_df.index) != set(test_ids):
                raise ValueError(f"prediction IDs do not match split for {setting}/{model_name}")
            val_df = val_df.reindex(val_ids)
            test_df = test_df.reindex(test_ids)
            y_val = val_df["label"].to_numpy(dtype=int)
            p_val = val_df["prob"].to_numpy(dtype=float)
            y_test = test_df["label"].to_numpy(dtype=int)
            p_test = test_df["prob"].to_numpy(dtype=float)
            saved_frames[(setting, model_name)] = {
                "test_ids": test_ids,
                "y_test": y_test,
                "p_test": p_test,
                "pred_val_th": test_df["pred_val_th"].to_numpy(dtype=int).astype(bool),
                "p_val": p_val,
                "y_val": y_val,
            }

            fpr_threshold = threshold_for_target_fpr(y_val, p_val, TARGET_FPR)
            flagged_fpr = p_test >= fpr_threshold["threshold"]
            flagged_top, k_top = flag_top_fraction(p_test, TOP_BUDGET)
            saved_threshold = threshold_lookup.get((setting, feature_set, SEED), float("nan"))
            flagged_saved = test_df["pred_val_th"].to_numpy(dtype=int).astype(bool)

            mode_info = {
                "fpr_1pct_val": {
                    "flagged": flagged_fpr,
                    "threshold": fpr_threshold["threshold"],
                    "source_fpr": fpr_threshold["source_fpr"],
                    "source_tpr": fpr_threshold["source_tpr"],
                    "budget_k": "",
                },
                "top_1pct": {
                    "flagged": flagged_top,
                    "threshold": float(np.min(p_test[flagged_top])) if flagged_top.any() else float("nan"),
                    "source_fpr": float("nan"),
                    "source_tpr": float("nan"),
                    "budget_k": int(k_top),
                },
                "source_val_f1": {
                    "flagged": flagged_saved,
                    "threshold": saved_threshold,
                    "source_fpr": float("nan"),
                    "source_tpr": float("nan"),
                    "budget_k": "",
                },
            }
            features_test = combined_features.reindex(test_ids)
            if features_test[report_features].isna().all(axis=1).any():
                raise ValueError("missing feature rows for test IDs")
            rank_desc = np.empty(len(test_ids), dtype=int)
            order = np.argsort(-p_test, kind="mergesort")
            rank_desc[order] = np.arange(1, len(test_ids) + 1)

            for mode, info in mode_info.items():
                flagged = info["flagged"]
                counts = error_counts(y_test, flagged)
                row = {
                    "setting": setting,
                    "model": model_name,
                    "mode": mode,
                    "threshold": info["threshold"],
                    "budget_k": info["budget_k"],
                    "source_fpr": info["source_fpr"],
                    "source_tpr": info["source_tpr"],
                    "n_test": int(len(y_test)),
                    "n_positive": int(y_test.sum()),
                    "n_negative": int((y_test == 0).sum()),
                    **counts,
                }
                summary_rows.append(row)

                # Per-category feature summaries for a declared feature panel.
                categories = {
                    "TP": flagged & (y_test == 1),
                    "FP": flagged & (y_test == 0),
                    "FN": (~flagged) & (y_test == 1),
                    "TN": (~flagged) & (y_test == 0),
                }
                stats_cache: dict[str, dict[str, Any]] = {}
                for cat, mask in categories.items():
                    stats = _quantile_summary(features_test.loc[mask], report_features)
                    stats_cache[cat] = stats
                    for feat in report_features:
                        feature_long_rows.append(
                            {
                                "setting": setting,
                                "model": model_name,
                                "mode": mode,
                                "feature": feat,
                                "category": cat,
                                "n": stats["n"],
                                "median": stats["median"][feat],
                                "q25": stats["q25"][feat],
                                "q75": stats["q75"][feat],
                                "mean": stats["mean"][feat],
                            }
                        )
                # Robust FP-vs-TP and FN-vs-TN contrasts.
                for feat in report_features:
                    tp_s, fp_s, fn_s, tn_s = (stats_cache[c] for c in ("TP", "FP", "FN", "TN"))

                    def robust_diff(a: dict[str, Any], b: dict[str, Any]) -> float:
                        med_diff = a["median"][feat] - b["median"][feat]
                        scale = 0.5 * (
                            (a["q75"][feat] - a["q25"][feat]) + (b["q75"][feat] - b["q25"][feat])
                        )
                        if not np.isfinite(scale) or abs(scale) < 1e-9:
                            scale = abs(med_diff) if np.isfinite(med_diff) and abs(med_diff) > 1e-9 else 1.0
                        return float(med_diff / scale) if np.isfinite(med_diff) else float("nan")

                    contrast_rows.append(
                        {
                            "setting": setting,
                            "model": model_name,
                            "mode": mode,
                            "feature": feat,
                            "n_tp": tp_s["n"],
                            "n_fp": fp_s["n"],
                            "median_tp": tp_s["median"][feat],
                            "median_fp": fp_s["median"][feat],
                            "contrast_fp_vs_tp": robust_diff(fp_s, tp_s),
                            "n_fn": fn_s["n"],
                            "n_tn": tn_s["n"],
                            "median_fn": fn_s["median"][feat],
                            "median_tn": tn_s["median"][feat],
                            "contrast_fn_vs_tn": robust_diff(fn_s, tn_s),
                        }
                    )

                # Top examples: highest-scoring FPs and highest-scoring missed
                # positives (the hard negatives/positives near the boundary).
                for cat, mask, sort_desc in (
                    ("FP_example", (flagged) & (y_test == 0), True),
                    ("FN_example", (~flagged) & (y_test == 1), True),
                ):
                    idx = np.where(mask)[0]
                    idx = idx[np.argsort(-p_test[idx], kind="mergesort")][:10]
                    for i in idx:
                        rec: dict[str, Any] = {
                            "setting": setting,
                            "model": model_name,
                            "mode": mode,
                            "example_type": cat,
                            "object_id": test_ids[i],
                            "pipeline_code": str(manifest_idx.loc[test_ids[i], "pipeline_code"]),
                            "class_code": str(manifest_idx.loc[test_ids[i], "class_code"]),
                            "label": int(y_test[i]),
                            "prob": float(p_test[i]),
                            "threshold": info["threshold"],
                            "budget_k": info["budget_k"],
                            "score_rank_desc": int(rank_desc[i]),
                        }
                        for feat in STRUCTURAL_FEATURES:
                            rec[feat] = float(features_test.iloc[i][feat]) if np.isfinite(
                                features_test.iloc[i][feat]
                            ) else float("nan")
                        example_rows.append(rec)

    summary_df = pd.DataFrame(summary_rows)
    feature_df = pd.DataFrame(feature_long_rows)
    contrast_df = pd.DataFrame(contrast_rows)
    examples_df = pd.DataFrame(example_rows)

    # Rescue / loss analysis at the source-val FPR-1% operating point.
    rescued_rows: list[dict[str, Any]] = []
    rescued_obj_rows: list[dict[str, Any]] = []
    rescued_feat_rows: list[dict[str, Any]] = []
    candidates = ("lens_v4_83", "lens_v4_83_plus_verifier", "verifier_13")
    for setting in DEV_SETTINGS:
        test_ids = list(map(str, splits["settings"][setting]["test"]))
        ref = saved_frames[(setting, "lens_115")]
        if ref["test_ids"] != test_ids:
            raise ValueError("reference test IDs changed")
        y = ref["y_test"]
        ref_flag = ref["p_test"] >= threshold_for_target_fpr(ref["y_val"], ref["p_val"], TARGET_FPR)["threshold"]
        features_test = combined_features.reindex(test_ids)
        for cand in candidates:
            cfr = saved_frames[(setting, cand)]
            if cfr["test_ids"] != test_ids:
                raise ValueError("candidate test IDs changed")
            cand_flag = cfr["p_test"] >= threshold_for_target_fpr(cfr["y_val"], cfr["p_val"], TARGET_FPR)["threshold"]
            pos = y == 1
            neg = y == 0
            rescued = pos & (~ref_flag) & cand_flag
            lost = pos & ref_flag & (~cand_flag)
            shared_tp = pos & ref_flag & cand_flag
            both_missed = pos & (~ref_flag) & (~cand_flag)
            new_fp = neg & (~ref_flag) & cand_flag
            removed_fp = neg & ref_flag & (~cand_flag)
            shared_fp = neg & ref_flag & cand_flag
            both_tn = neg & (~ref_flag) & (~cand_flag)
            n_pos = int(pos.sum())
            n_neg = int(neg.sum())
            rescued_rows.append(
                {
                    "setting": setting,
                    "candidate": cand,
                    "reference": "lens_115",
                    "n_positive": n_pos,
                    "n_negative": n_neg,
                    "ref_tp": int(shared_tp.sum() + lost.sum()),
                    "cand_tp": int(shared_tp.sum() + rescued.sum()),
                    "shared_tp": int(shared_tp.sum()),
                    "rescued_positive": int(rescued.sum()),
                    "lost_positive": int(lost.sum()),
                    "both_missed_positive": int(both_missed.sum()),
                    "net_positive_change": int(rescued.sum() - lost.sum()),
                    "ref_fp": int(shared_fp.sum() + removed_fp.sum()),
                    "cand_fp": int(shared_fp.sum() + new_fp.sum()),
                    "shared_fp": int(shared_fp.sum()),
                    "new_fp": int(new_fp.sum()),
                    "removed_fp": int(removed_fp.sum()),
                    "net_fp_change": int(new_fp.sum() - removed_fp.sum()),
                }
            )
            # Per-object list for rescued/lost positives (with key descriptors).
            for status, mask in (("rescued_positive", rescued), ("lost_positive", lost)):
                idx = np.where(mask)[0]
                for i in idx:
                    rec = {
                        "setting": setting,
                        "candidate": cand,
                        "status": status,
                        "object_id": test_ids[i],
                        "pipeline_code": str(manifest_idx.loc[test_ids[i], "pipeline_code"]),
                        "class_code": str(manifest_idx.loc[test_ids[i], "class_code"]),
                        "ref_prob": float(ref["p_test"][i]),
                        "candidate_prob": float(cfr["p_test"][i]),
                    }
                    for feat in STRUCTURAL_FEATURES:
                        rec[feat] = float(features_test.iloc[i][feat]) if np.isfinite(
                            features_test.iloc[i][feat]
                        ) else float("nan")
                    rescued_obj_rows.append(rec)
            # Feature contrast: rescued vs lost positives (median difference; robust IQR contrast).
            for cat_name, cat_mask in (
                ("rescued", rescued),
                ("lost", lost),
                ("shared_tp", shared_tp),
            ):
                stats = _quantile_summary(features_test.loc[cat_mask], report_features)
                for feat in report_features:
                    rescued_feat_rows.append(
                        {
                            "setting": setting,
                            "candidate": cand,
                            "category": cat_name,
                            "feature": feat,
                            "n": stats["n"],
                            "median": stats["median"][feat],
                            "q25": stats["q25"][feat],
                            "q75": stats["q75"][feat],
                        }
                    )
    rescued_df = pd.DataFrame(rescued_rows)
    rescued_obj_df = pd.DataFrame(rescued_obj_rows)
    rescued_feat_df = pd.DataFrame(rescued_feat_rows)
    return summary_df, feature_df, contrast_df, examples_df, rescued_df, rescued_obj_df, rescued_feat_df


def _chi_square_association(
    name: str,
    comparison: str,
    row_values: pd.Series,
    col_values: pd.Series,
    note: str,
) -> dict[str, Any]:
    table = pd.crosstab(row_values, col_values)
    obs = table.to_numpy(dtype=float)
    chi2, p, dof, _ = chi2_contingency(obs, correction=False)
    n = float(obs.sum())
    denom = n * min(obs.shape[0] - 1, obs.shape[1] - 1)
    cramers_v = float(np.sqrt(chi2 / denom)) if denom > 0 else float("nan")
    return {
        "test": name,
        "comparison": comparison,
        "n": int(n),
        "table_rows": int(obs.shape[0]),
        "table_cols": int(obs.shape[1]),
        "chi2": float(chi2),
        "dof": int(dof),
        "p_value": float(p),
        "cramers_v": cramers_v,
        "note": note,
    }


def missingness_diagnostics(
    manifest: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Strata rates, mask distribution, distribution distances, and chi-square tests."""
    m = manifest.copy()
    m["object_id"] = m["object_id"].astype(str)
    m["stratum"] = m["pipeline_code"].astype(str) + "_" + m["class_code"].astype(str)
    miss = missingness_features(m)
    m = m.merge(miss, on="object_id", suffixes=("", "_miss"), validate="one_to_one")
    if "n_bands_miss" in m.columns:
        m = m.drop(columns=["n_bands_miss"])
    stratum_rows: list[dict[str, Any]] = []
    for (pipe, cls), sub in m.groupby(["pipeline_code", "class_code"], sort=True):
        row = {
            "stratum": f"{pipe}_{cls}",
            "pipeline_code": pipe,
            "class_code": cls,
            "n_objects": int(len(sub)),
            "n_complete": int(sub["is_complete_5band"].sum()),
            "n_incomplete": int((~sub["is_complete_5band"]).sum()),
            "incomplete_fraction": float((~sub["is_complete_5band"]).mean()),
            "mean_n_bands": float(sub["n_bands"].mean()),
        }
        for band in BANDS:
            row[f"missing_{band}_fraction"] = float(sub[f"missing_{band}"].mean())
        stratum_rows.append(row)
    overall = {
        "stratum": "ALL",
        "pipeline_code": "ALL",
        "class_code": "ALL",
        "n_objects": int(len(m)),
        "n_complete": int(m["is_complete_5band"].sum()),
        "n_incomplete": int((~m["is_complete_5band"]).sum()),
        "incomplete_fraction": float((~m["is_complete_5band"]).mean()),
        "mean_n_bands": float(m["n_bands"].mean()),
    }
    for band in BANDS:
        overall[f"missing_{band}_fraction"] = float(m[f"missing_{band}"].mean())
    stratum_df = pd.DataFrame(stratum_rows + [overall]).round(6)

    # Mask distribution by stratum.
    mask_counts = pd.crosstab(m["band_mask"], m["stratum"]).reindex(columns=[r["stratum"] for r in stratum_rows], fill_value=0)
    mask_dist = pd.DataFrame({"band_mask": mask_counts.index.astype(int), "missing_bands": [
        ",".join(b for b, bit in BAND_BITS.items() if not (int(mask) & bit))
        for mask in mask_counts.index
    ]})
    mask_dist["n_total"] = mask_counts.sum(axis=1).to_numpy()
    for col in mask_counts.columns:
        mask_dist[f"n_{col}"] = mask_counts[col].to_numpy()
        mask_dist[f"frac_{col}"] = (mask_counts[col] / max(mask_counts[col].sum(), 1)).to_numpy()
    mask_dist = mask_dist.sort_values("n_total", ascending=False).round(6)

    # Distribution distances between mask distributions.
    pc = pd.crosstab(m["band_mask"], m["stratum"])
    pipe_mask = pd.crosstab(m["band_mask"], m["pipeline_code"])
    cls_mask = pd.crosstab(m["band_mask"], m["class_code"])
    dists = {
        "D1": pipe_mask["D1"] / pipe_mask["D1"].sum(),
        "D2": pipe_mask["D2"] / pipe_mask["D2"].sum(),
        "L": cls_mask["L"] / cls_mask["L"].sum(),
        "N": cls_mask["N"] / cls_mask["N"].sum(),
    }
    for col in pc.columns:
        dists[col] = pc[col] / pc[col].sum()
    pairs = [
        ("D1_L", "D1_N"),
        ("D2_L", "D2_N"),
        ("D1_L", "D2_L"),
        ("D1_N", "D2_N"),
        ("D1", "D2"),
        ("L", "N"),
        ("D1_L", "D1"),
        ("D1_L", "D2_N"),
    ]
    distance_rows = []
    for a, b in pairs:
        p = dists[a].to_numpy(dtype=float)
        q = dists[b].to_numpy(dtype=float)
        p = p / p.sum()
        q = q / q.sum()
        tv = 0.5 * float(np.abs(p - q).sum())
        m_mid = 0.5 * (p + q)
        with np.errstate(divide="ignore", invalid="ignore"):
            js_div = 0.5 * float(
                np.nansum(np.where(p > 0, p * np.log2(p / m_mid), 0.0))
                + np.nansum(np.where(q > 0, q * np.log2(q / m_mid), 0.0))
            )
        distance_rows.append(
            {"group_a": a, "group_b": b, "total_variation": tv, "jensen_shannon_divergence_bits": js_div}
        )
    distance_df = pd.DataFrame(distance_rows).round(6)

    # Association tests (descriptive; large N makes tiny effects significant).
    tests = [
        _chi_square_association(
            "class_vs_missing_any", "L vs N | all objects", m["class_code"], m["missing_any"],
            "2x2; missing_any=1 if n_bands<5",
        ),
        _chi_square_association(
            "class_vs_missing_any", "L vs N | D1 only",
            m.loc[m["pipeline_code"] == "D1", "class_code"], m.loc[m["pipeline_code"] == "D1", "missing_any"],
            "within-pipeline check",
        ),
        _chi_square_association(
            "class_vs_missing_any", "L vs N | D2 only",
            m.loc[m["pipeline_code"] == "D2", "class_code"], m.loc[m["pipeline_code"] == "D2", "missing_any"],
            "within-pipeline check",
        ),
        _chi_square_association(
            "pipeline_vs_missing_any", "D1 vs D2 | all objects", m["pipeline_code"], m["missing_any"],
            "missingness as pipeline identifier",
        ),
        _chi_square_association(
            "pipeline_vs_missing_any", "D1 vs D2 | L only",
            m.loc[m["class_code"] == "L", "pipeline_code"], m.loc[m["class_code"] == "L", "missing_any"],
            "within-class check",
        ),
        _chi_square_association(
            "pipeline_vs_missing_any", "D1 vs D2 | N only",
            m.loc[m["class_code"] == "N", "pipeline_code"], m.loc[m["class_code"] == "N", "missing_any"],
            "within-class check",
        ),
        _chi_square_association(
            "class_vs_band_mask", "L vs N | all objects (32 masks)", m["class_code"], m["band_mask"],
            "2x32 mask-pattern test",
        ),
        _chi_square_association(
            "class_vs_band_mask", "L vs N | D1 only (32 masks)",
            m.loc[m["pipeline_code"] == "D1", "class_code"], m.loc[m["pipeline_code"] == "D1", "band_mask"],
            "within-pipeline mask-pattern test",
        ),
        _chi_square_association(
            "class_vs_band_mask", "L vs N | D2 only (32 masks)",
            m.loc[m["pipeline_code"] == "D2", "class_code"], m.loc[m["pipeline_code"] == "D2", "band_mask"],
            "within-pipeline mask-pattern test",
        ),
        _chi_square_association(
            "pipeline_vs_band_mask", "D1 vs D2 | all objects (32 masks)", m["pipeline_code"], m["band_mask"],
            "2x32 mask-pattern test",
        ),
        _chi_square_association(
            "stratum_vs_band_mask", "D1_L/D1_N/D2_L/D2_N | 32 masks", m["stratum"], m["band_mask"],
            "4x32 joint stratum test",
        ),
        _chi_square_association(
            "stratum_vs_n_bands", "D1_L/D1_N/D2_L/D2_N | n_bands=1..5", m["stratum"], m["n_bands"],
            "4x5 count test",
        ),
        _chi_square_association(
            "class_vs_n_bands", "L vs N | all objects (n_bands=1..5)", m["class_code"], m["n_bands"],
            "2x5 count test",
        ),
        _chi_square_association(
            "pipeline_vs_n_bands", "D1 vs D2 | all objects (n_bands=1..5)", m["pipeline_code"], m["n_bands"],
            "2x5 count test",
        ),
    ]
    tests_df = pd.DataFrame(tests).round(6)
    return stratum_df, mask_dist, distance_df, tests_df


def _metrics_row(
    setting: str,
    target: str,
    model: str,
    seed: int,
    eval_split: str,
    eval_subset: str,
    y: np.ndarray,
    prob: np.ndarray,
) -> dict[str, Any]:
    y_arr = np.asarray(y, dtype=int)
    if len(y_arr) == 0 or len(np.unique(y_arr)) < 2:
        return {
            "setting": setting,
            "target": target,
            "model": model,
            "seed": int(seed),
            "eval_split": eval_split,
            "eval_subset": eval_subset,
            "n_objects": int(len(y_arr)),
            "positive_count": int(y_arr.sum()) if len(y_arr) else 0,
            "roc_auc": float("nan"),
            "average_precision": float("nan"),
            "recall_at_fpr_0p1pct": float("nan"),
            "recall_at_fpr_1pct": float("nan"),
            "precision_at_top_1pct": float("nan"),
            "recall_at_top_1pct": float("nan"),
            "fpr_at_top_1pct": float("nan"),
        }
    metrics = retrieval_metrics_summary(y_arr, np.asarray(prob, dtype=float))
    return {
        "setting": setting,
        "target": target,
        "model": model,
        "seed": int(seed),
        "eval_split": eval_split,
        "eval_subset": eval_subset,
        "n_objects": int(len(y_arr)),
        "positive_count": int(y_arr.sum()),
        "roc_auc": float(metrics["roc_auc"]),
        "average_precision": float(metrics["average_precision"]),
        "recall_at_fpr_0p1pct": float(metrics["recall_at_fpr_0p1pct"]),
        "recall_at_fpr_1pct": float(metrics["recall_at_fpr_1pct"]),
        "precision_at_top_1pct": float(metrics["precision_at_top_1pct"]),
        "recall_at_top_1pct": float(metrics["recall_at_top_1pct"]),
        "fpr_at_top_1pct": float(metrics["fpr_at_top_1pct"]),
    }


def missingness_shortcut_models(
    root: Path,
    manifest: pd.DataFrame,
    splits_all: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train/evaluate missingness-only classifiers on source splits (diagnostic only)."""
    m = manifest.assign(object_id=manifest["object_id"].astype(str)).set_index("object_id")
    miss = missingness_features(manifest).set_index("object_id")
    x_all = miss[list(MISSINGNESS_FEATURES)].astype(float)
    y_label = m["target"].astype(int)
    y_pipe = (m["pipeline_code"].astype(str) == "D2").astype(int)
    subset_ids = {
        "all": set(m.index),
        "complete": set(m.index[m["is_complete_5band"].to_numpy(dtype=bool)]),
        "incomplete": set(m.index[~m["is_complete_5band"].to_numpy(dtype=bool)]),
        "D1": set(m.index[m["pipeline_code"].astype(str).eq("D1").to_numpy()]),
        "D2": set(m.index[m["pipeline_code"].astype(str).eq("D2").to_numpy()]),
    }
    raw_rows: list[dict[str, Any]] = []
    for setting in ALL_SETTINGS:
        cfg = splits_all["settings"][setting]
        train_ids = list(map(str, cfg["train"]))
        val_ids = list(map(str, cfg["val"]))
        test_ids = list(map(str, cfg["test"]))
        x_train = x_all.loc[train_ids].to_numpy(dtype=float)
        x_val = x_all.loc[val_ids].to_numpy(dtype=float)
        x_test = x_all.loc[test_ids].to_numpy(dtype=float)

        target_specs: list[tuple[str, pd.Series, bool]] = [
            ("label", y_label, True),
        ]
        if setting == "ALL_MIXED":
            target_specs.append(("pipeline", y_pipe, False))

        for target, y_series, add_pipeline_subsets in target_specs:
            y_train_all = y_series.loc[train_ids].to_numpy(dtype=int)
            y_val_all = y_series.loc[val_ids].to_numpy(dtype=int)
            y_test_all = y_series.loc[test_ids].to_numpy(dtype=int)

            # HistGB five seeds.
            for seed in HISTGB_SEEDS:
                model, _ = make_model("hist_gb", seed=seed)
                model.fit(x_train, y_train_all)
                val_rows: list[dict[str, Any]] = []
                test_rows: list[dict[str, Any]] = []
                for eval_split, ids_eval, x_eval, y_eval, store in (
                    ("val", val_ids, x_val, y_val_all, val_rows),
                    ("test", test_ids, x_test, y_test_all, test_rows),
                ):
                    prob = model.predict_proba(x_eval)[:, 1]
                    id_arr = np.array(ids_eval, dtype=object)
                    subsets = ["all", "complete", "incomplete"]
                    if add_pipeline_subsets and eval_split == "test":
                        subsets += ["D1", "D2"]
                    for subset in subsets:
                        mask = np.array([oid in subset_ids[subset] for oid in id_arr])
                        store.append(
                            _metrics_row(
                                setting, target, "hist_gb_missingness", seed,
                                eval_split, subset, y_eval[mask], prob[mask],
                            )
                        )
                raw_rows.extend(val_rows)
                raw_rows.extend(test_rows)

            # Logistic regression comparison (deterministic with seed 42).
            log_model = make_pipeline(
                StandardScaler(),
                LogisticRegression(max_iter=2000, random_state=SEED, solver="lbfgs"),
            )
            log_model.fit(x_train, y_train_all)
            for eval_split, ids_eval, x_eval, y_eval in (
                ("val", val_ids, x_val, y_val_all),
                ("test", test_ids, x_test, y_test_all),
            ):
                prob = log_model.predict_proba(x_eval)[:, 1]
                id_arr = np.array(ids_eval, dtype=object)
                subsets = ["all", "complete", "incomplete"]
                if add_pipeline_subsets and eval_split == "test":
                    subsets += ["D1", "D2"]
                for subset in subsets:
                    mask = np.array([oid in subset_ids[subset] for oid in id_arr])
                    raw_rows.append(
                        _metrics_row(
                            setting, target, "logreg_missingness", SEED,
                            eval_split, subset, y_eval[mask], prob[mask],
                        )
                    )

    raw_df = pd.DataFrame(raw_rows)
    metric_cols = [
        "roc_auc",
        "average_precision",
        "recall_at_fpr_0p1pct",
        "recall_at_fpr_1pct",
        "precision_at_top_1pct",
        "recall_at_top_1pct",
        "fpr_at_top_1pct",
    ]
    summary_rows: list[dict[str, Any]] = []
    for key, sub in raw_df.groupby(["setting", "target", "model", "eval_split", "eval_subset"], sort=True):
        row = {
            "setting": key[0],
            "target": key[1],
            "model": key[2],
            "eval_split": key[3],
            "eval_subset": key[4],
            "n_seeds": int(sub["seed"].nunique()),
            "n_objects": int(sub["n_objects"].iloc[0]),
            "positive_count": int(sub["positive_count"].iloc[0]),
        }
        for col in metric_cols:
            vals = sub[col].to_numpy(dtype=float)
            row[f"{col}_mean"] = float(np.nanmean(vals)) if np.isfinite(vals).any() else float("nan")
            row[f"{col}_sd"] = float(np.nanstd(vals, ddof=1)) if len(vals) > 1 and np.isfinite(vals).any() else 0.0
        summary_rows.append(row)
    summary_df = pd.DataFrame(summary_rows).round(6)
    return raw_df.round(6), summary_df


def load_all_object_reference(root: Path) -> pd.DataFrame:
    path = root / "reports/lens_physics_v4/incomplete/all_objects_summary.csv"
    df = pd.read_csv(path)
    metric_cols = [
        "roc_auc",
        "average_precision",
        "recall_at_fpr_0p1pct",
        "recall_at_fpr_1pct",
        "precision_at_top_1pct",
        "flag_rate_val_th",
    ]
    rows = []
    for key, sub in df.groupby(["setting", "variant", "eval_subset"], sort=True):
        row = {
            "setting": key[0],
            "variant": key[1],
            "eval_subset": key[2],
            "n_seeds": int(sub["seed"].nunique()),
            "n_objects": int(sub["n_objects"].iloc[0]),
            "positive_count": int(sub["positive_count"].iloc[0]),
        }
        for col in metric_cols:
            row[f"{col}_mean"] = float(sub[col].mean())
            row[f"{col}_sd"] = float(sub[col].std(ddof=1))
        rows.append(row)
    return pd.DataFrame(rows).round(6)


def _sha256_inputs(root: Path) -> list[dict[str, Any]]:
    rels = [
        "data/interim_v3/manifest_v3.parquet",
        "data/interim_v3/splits_v3.json",
        "data/interim_v3/splits_v3_all.json",
        "data/processed_v3/lens_features_v3.parquet",
        "data/processed_v3/lens_features_v4.parquet",
        "data/processed_v3/lens_verifier_v4.parquet",
        "reports/lens_physics_v4/summary_main.csv",
        "reports/lens_physics_v4/summary_ablation.csv",
        "reports/lens_physics_v4/runs.csv",
        "reports/lens_physics_v4/verifier_pilot/runs.csv",
        "reports/lens_physics_v4/incomplete/all_objects_summary.csv",
    ]
    rows = []
    for rel in rels:
        p = root / rel
        if p.exists():
            rows.append({"path": rel, "size_bytes": int(p.stat().st_size), "sha256": sha256_file(p)})
    return rows


def write_report(
    out_dir: Path,
    results: dict[str, Any],
    tables: dict[str, pd.DataFrame],
    audit_context: dict[str, Any],
) -> None:
    """Write the Markdown report from computed tables/JSON."""
    lines: list[str] = []
    lines.append("# Transfer Mechanism, Low-FPR Error, and Missing-Band Shortcut Diagnostics (`raw_v3`)")
    lines.append("")
    lines.append(
        f"**Generated:** {results['generated_at_utc']}  \n"
        f"**Script:** [`scripts/diagnose_transfer_error_missingness.py`](../../scripts/diagnose_transfer_error_missingness.py) "
        f"(sha256 `{results['script']['sha256']}`)  \n"
        f"**Machine-readable output:** [`transfer_error_missingness_results.json`](transfer_error_missingness_results.json)  \n"
        f"**Git commit at generation:** `{results.get('git_commit')}` (dirty: `{results.get('git_dirty')}`)"
    )
    lines.append("")
    lines.append(
        "**Trust label: post-hoc exploratory / target-informed diagnostic.** All saved v4/verifier/ensemble "
        "models were motivated by earlier v3 retrieval failures; this report diagnoses frozen seed-42 saved "
        "predictions and label-conditional feature shifts using target-test labels for description only. It does "
        "not select models/thresholds for the prospective January evaluation. Feature-shift statistics and error "
        "descriptors are descriptive; no new significance claims are made. Missingness-only classifiers are newly "
        "fitted diagnostic probes (five HistGB seeds 42/101/202/303/404; deterministic logistic regression), trained "
        "on source splits and evaluated on frozen splits. See `reports/AUDIT_INCONSISTENCIES_2026-12-24.md` and "
        "`reports/MODEL_SELECTION_2026-12-24.md` for historical disclosure."
    )
    lines.append("")

    # 1. Scope and definitions.
    lines.append("## 1. Scope, inputs, and definitions")
    lines.append("")
    lines.append(
        "- **Feature families:** v3 image-derived `lens_115` (115 features; coarse semantic groups), v4 physics "
        "`lens_v4_83` (83 features in seven declared groups), and calibration-free `verifier_13` (13 features). "
        "All complete-object tables align on 119,049 objects; v4-verifier combined table is used for candidate error descriptors."
    )
    lines.append(
        "- **Transfer split semantics:** `D1_TO_D2` source train/val = D1 slice of MIXED, target test = D2 slice of "
        "MIXED; `D2_TO_D1` is the reverse. Source-target shifts below compare source train vs target test, "
        "conditioned on labels (L vs N) for diagnosis only."
    )
    lines.append(
        "- **Shift metrics:** per feature, source L-vs-N effect and target L-vs-N effect are standardized by the "
        "*source* class-pooled scale: mean-based scale = pooled source within-class SD; robust scale = mean source "
        "within-class IQR (fallback to mean scale/1.0 for near-constant features). `separation_change = "
        "|target_effect| - |source_effect|` (negative = weaker class separation in target); `total_shift` = average "
        "absolute class-conditional median shift; `common_shift` = shared shift; `differential_shift` = class-"
        "dependent shift. `reversal_robust` requires opposite signs with min(|source_effect|, |target_effect|) >= 0.1; "
        "`reversal_strong_robust` uses >= 0.25."
    )
    lines.append(
        "- **Operating modes for error inspection (seed-42 saved predictions):** "
        "(i) `fpr_1pct_val` = threshold chosen on source-val to achieve FPR <= 1% then applied to target test; "
        "(ii) `top_1pct` = label-free top 1% target-test scores (k = max(1, round(0.01 n))); "
        "(iii) `source_val_f1` = saved source-validation F1 binary threshold (`pred_val_th`). "
        "Models: `lens_115` (v3), `lens_v4_83`, `lens_v4_83_plus_verifier`, standalone `verifier_13`."
    )
    lines.append(
        "- **Missingness-only probes:** features are manifest-only indicators `{n_bands, missing_g, missing_r, "
        "missing_i, missing_z, missing_y}` (no photometry/physics). Probe targets are lens label (L=1) and, where "
        "both pipelines exist in training, pipeline identity (D2=1). Models: HistGradientBoosting fixed config "
        "(max_iter=200, lr=0.05, leaves=31, min_samples_leaf=20) x 5 seeds and standardized logistic regression."
    )
    lines.append(
        f"- **Input hashes:** {len(results['inputs'])} declared inputs hashed (see JSON); saved v4 results are "
        "trusted only as committed artifacts, not re-trained here."
    )
    lines.append("")

    # 2. Transfer mechanism.
    lines.append("## 2. Transfer mechanism and D1/D2 asymmetry")
    lines.append("")
    lines.append("### 2.1 Family-level shift summary")
    lines.append("")
    fam = tables["family_shift_summary"]
    lines.extend(
        _md_table(
            fam,
            [
                "setting",
                "family",
                "n_features",
                "mean_total_shift_robust",
                "median_total_shift_robust",
                "mean_separation_change_robust",
                "reversal_count_robust",
                "reversal_fraction_robust",
                "mean_common_shift_robust",
                "mean_differential_shift_robust",
            ],
            digits={
                "mean_total_shift_robust": 3,
                "median_total_shift_robust": 3,
                "mean_separation_change_robust": 3,
                "reversal_fraction_robust": 3,
                "mean_common_shift_robust": 3,
                "mean_differential_shift_robust": 3,
            },
        )
    )
    lines.append("")
    fam_text = results["summary"]["family_shift"]
    lines.append(
        f"- **Asymmetry summary:** median total robust shift for v4 physics features is "
        f"`{fam_text['v4_physics_D1_TO_D2_median_total_shift']:.3f}` (D1_TO_D2) vs "
        f"`{fam_text['v4_physics_D2_TO_D1_median_total_shift']:.3f}` (D2_TO_D1); robust reversal fractions are "
        f"`{fam_text['v4_physics_D1_TO_D2_reversal_fraction']:.3f}` vs "
        f"`{fam_text['v4_physics_D2_TO_D1_reversal_fraction']:.3f}`. For v3 image features the corresponding medians "
        f"are `{fam_text['v3_image_D1_TO_D2_median_total_shift']:.3f}` vs "
        f"`{fam_text['v3_image_D2_TO_D1_median_total_shift']:.3f}` and reversal fractions "
        f"`{fam_text['v3_image_D1_TO_D2_reversal_fraction']:.3f}` vs "
        f"`{fam_text['v3_image_D2_TO_D1_reversal_fraction']:.3f}`."
    )
    lines.append(
        "- **Reading:** the hypothesis that the harder direction simply has more feature shift is only partly "
        "supported: v4 physics features shift more in `D1_TO_D2`, but v3 image features shift more in `D2_TO_D1`, "
        "and separation change differs by family. The asymmetry is mechanism/group-specific rather than a single "
        "scalar shift ordering. Family aggregates also mix features with different dynamic ranges, so per-feature "
        "and group tables are the primary evidence."
    )
    lines.append("")
    lines.append("**Group-level shift summary (source vs target class effect magnitudes; robust scale):**")
    lines.append("")
    gs = tables["feature_group_shift_summary"]
    lines.extend(
        _md_table(
            gs,
            [
                "setting",
                "family",
                "group",
                "n_features",
                "mean_abs_source_effect_robust",
                "mean_abs_target_effect_robust",
                "mean_separation_change_robust",
                "mean_total_shift_robust",
                "median_total_shift_robust",
                "reversal_fraction_robust",
            ],
            digits={
                "mean_abs_source_effect_robust": 3,
                "mean_abs_target_effect_robust": 3,
                "mean_separation_change_robust": 3,
                "mean_total_shift_robust": 3,
                "median_total_shift_robust": 3,
                "reversal_fraction_robust": 3,
            },
        )
    )
    lines.append("")
    for setting in ("D1_TO_D2", "D2_TO_D1"):
        sub = gs[gs["setting"] == setting].copy()
        gain = sub.sort_values("mean_separation_change_robust", ascending=False).head(3)
        loss = sub.sort_values("mean_separation_change_robust", ascending=True).head(3)
        def _grp_text(frame: pd.DataFrame) -> str:
            return "; ".join(
                f"`{r['family']}/{r['group']}` |src|={r['mean_abs_source_effect_robust']:.2f} "
                f"|tgt|={r['mean_abs_target_effect_robust']:.2f} dSep={r['mean_separation_change_robust']:+.2f}"
                for _, r in frame.iterrows()
            )
        lines.append(
            f"- **{setting} separation-gain groups:** {_grp_text(gain)}. "
            f"**Separation-loss groups:** {_grp_text(loss)}."
        )
    lines.append(
        "- **Mechanism interpretation:** a large source effect that collapses to near zero in the target (negative "
        "`dSep`) means the source-learned class cue is absent/uninformative in the target pipeline; near-zero source "
        "effect with large target effect (positive `dSep`) means the target contains class information the source "
        "could not teach. Both patterns are visible above and explain why a single-direction transfer can lose or "
        "gain ranking depending on which feature groups dominate."
    )
    lines.append("")
    lines.append("### 2.2 v4 group shift vs saved leave-one-group-out ablation")
    lines.append("")
    ab = tables["v4_group_ablation_vs_shift"]
    lines.extend(
        _md_table(
            ab,
            [
                "setting",
                "group",
                "n_features",
                "full_auc",
                "minus_auc",
                "auc_drop_minus",
                "full_r1",
                "minus_r1",
                "r1_drop_minus",
                "only_auc",
                "only_r1",
                "median_total_shift_robust",
                "reversal_fraction_robust",
                "mean_separation_change_robust",
            ],
            digits={
                "full_auc": 4,
                "minus_auc": 4,
                "auc_drop_minus": 4,
                "full_r1": 4,
                "minus_r1": 4,
                "r1_drop_minus": 4,
                "only_auc": 4,
                "only_r1": 4,
                "median_total_shift_robust": 3,
                "reversal_fraction_robust": 3,
                "mean_separation_change_robust": 3,
            },
        )
    )
    lines.append("")
    corr = results["summary"]["ablation_shift_spearman"]
    lines.append(
        f"- **Group rank association (n=7 groups per setting; descriptive only):** Spearman rho between "
        f"`median_total_shift_robust` and `auc_drop_minus` is "
        f"`{_fmt(corr['D1_TO_D2']['median_total_shift_robust_vs_auc_drop_minus']['spearman_rho'], 3)}` "
        f"(p=`{_fmt(corr['D1_TO_D2']['median_total_shift_robust_vs_auc_drop_minus']['p_value'], 3)}`) for D1_TO_D2 and "
        f"`{_fmt(corr['D2_TO_D1']['median_total_shift_robust_vs_auc_drop_minus']['spearman_rho'], 3)}` "
        f"(p=`{_fmt(corr['D2_TO_D1']['median_total_shift_robust_vs_auc_drop_minus']['p_value'], 3)}`) for D2_TO_D1. "
        f"Between `reversal_fraction_robust` and `r1_drop_minus`: "
        f"`{_fmt(corr['D1_TO_D2']['reversal_fraction_robust_vs_r1_drop_minus']['spearman_rho'], 3)}` (D1_TO_D2) and "
        f"`{_fmt(corr['D2_TO_D1']['reversal_fraction_robust_vs_r1_drop_minus']['spearman_rho'], 3)}` (D2_TO_D1)."
    )
    lines.append(
        "- **Caveat:** leave-one-group-out ablation values are reused from committed `reports/lens_physics_v4/"
        "summary_ablation.csv` (five seeds, no paired ablation error bars; target-test-informed exploratory); "
        "rank correlations across seven groups are descriptive and not a formal causal test."
    )
    lines.append("")
    lines.append("### 2.3 Most shifted features and direction reversals")
    lines.append("")
    top_shift = tables["top_shifted_features"]
    lines.extend(
        _md_table(
            top_shift,
            [
                "setting",
                "family",
                "group",
                "feature",
                "source_effect_robust",
                "target_effect_robust",
                "separation_change_robust",
                "total_shift_robust",
                "reversal_robust",
            ],
            digits={
                "source_effect_robust": 3,
                "target_effect_robust": 3,
                "separation_change_robust": 3,
                "total_shift_robust": 3,
            },
        )
    )
    lines.append("")
    rev = tables["top_reversed_features"]
    if len(rev):
        lines.extend(
            _md_table(
                rev,
                [
                    "setting",
                    "family",
                    "group",
                    "feature",
                    "source_effect_robust",
                    "target_effect_robust",
                    "separation_change_robust",
                    "total_shift_robust",
                    "reversal_strong_robust",
                ],
                digits={
                    "source_effect_robust": 3,
                    "target_effect_robust": 3,
                    "separation_change_robust": 3,
                    "total_shift_robust": 3,
                },
            )
        )
    else:
        lines.append("_No robust direction reversals at the declared threshold._")
    lines.append("")
    lines.append(
        f"- Robust reversals (min |effect| >= 0.1) by setting/family: "
        f"`{json.dumps(results['summary']['reversal_counts_by_setting_family'])}`. "
        f"Strong reversals (>= 0.25): `{json.dumps(results['summary']['strong_reversal_counts_by_setting_family'])}`. "
        "Features with large common shifts but preserved class separation are absolute-offset differences; "
        "reversals and separation loss indicate class-conditional mechanism changes that can invert ranking."
    )
    lines.append("")

    # 3. Error analysis.
    lines.append("## 3. Low-FPR, top-k, and source-threshold error analysis (seed 42)")
    lines.append("")
    es = tables["error_summary"]
    lines.append(
        "Binary error counts for each setting/model/operating mode. `threshold/k` shows the probability threshold "
        "or top-k budget; `source_fpr/tpr` are validation operating coordinates for threshold modes. "
        "`source_val_f1` uses the saved validation-F1 decision column."
    )
    lines.append("")
    for setting in ("MIXED", "D1_TO_D2", "D2_TO_D1"):
        sub = es[es["setting"] == setting].copy()
        sub["threshold_or_k"] = [
            (
                f"k={int(r['budget_k'])}"
                if str(r["mode"]) == "top_1pct"
                else (f"{float(r['threshold']):.4f}" if np.isfinite(float(r["threshold"])) else "NA")
            )
            for _, r in sub.iterrows()
        ]
        lines.append(f"### 3.{1 + ['MIXED','D1_TO_D2','D2_TO_D1'].index(setting)} {setting}")
        lines.append("")
        lines.extend(
            _md_table(
                sub,
                [
                    "model",
                    "mode",
                    "threshold_or_k",
                    "n_flagged",
                    "tp",
                    "fp",
                    "fn",
                    "tn",
                    "recall",
                    "false_positive_rate",
                    "precision",
                    "flag_rate",
                ],
                digits={
                    "recall": 4,
                    "false_positive_rate": 4,
                    "precision": 4,
                    "flag_rate": 4,
                },
            )
        )
        lines.append("")
    lines.append(
        "- **Source-threshold transfer failure:** at the saved validation-F1 threshold, target FPR is far above 1% "
        "for every setting/model (see `source_val_f1` rows), confirming that balanced held-out precision/recall at "
        "the saved threshold is not a deployable operating point under pipeline shift. The source-val-selected "
        "1%-FPR threshold is the appropriate low-FPR retrieval comparison; even it transfers with reduced recall "
        "and imperfect target FPR."
    )
    lines.append("")
    lines.append("### 3.4 FP/FN structural descriptors for v4 candidates")
    lines.append("")
    for setting in DEV_SETTINGS:
        lines.append(f"**{setting} — `lens_v4_83` at `fpr_1pct_val` (median per outcome; robust FP-vs-TP / FN-vs-TN contrast)**")
        lines.append("")
        contrast = tables["error_feature_contrasts"]
        c_sub = contrast[
            (contrast["setting"] == setting)
            & (contrast["model"] == "lens_v4_83")
            & (contrast["mode"] == "fpr_1pct_val")
            & (contrast["feature"].isin(STRUCTURAL_FEATURES))
        ].copy()
        c_sub["feature"] = pd.Categorical(c_sub["feature"], categories=list(STRUCTURAL_FEATURES), ordered=True)
        c_sub = c_sub.sort_values("feature")
        lines.extend(
            _md_table(
                c_sub,
                [
                    "feature",
                    "n_tp",
                    "median_tp",
                    "n_fp",
                    "median_fp",
                    "contrast_fp_vs_tp",
                    "n_fn",
                    "median_fn",
                    "n_tn",
                    "median_tn",
                    "contrast_fn_vs_tn",
                ],
                digits={
                    "median_tp": 4,
                    "median_fp": 4,
                    "contrast_fp_vs_tp": 2,
                    "median_fn": 4,
                    "median_tn": 4,
                    "contrast_fn_vs_tn": 2,
                },
            )
        )
        lines.append("")
    lines.append(
        "- **Lens-like descriptor reading:** a negative `contrast_fp_vs_tp` means false positives have lower "
        "median descriptor values than true positives (weaker arc/ring/SIS evidence), whereas a near-zero contrast "
        "means FP candidates look structurally similar to TPs. Positive `contrast_fn_vs_tn` means missed lenses "
        "still have higher medians than non-lens TNs. Use the table to separate 'lens-like false positives' from "
        "'weak-signal misses'; this is descriptive seed-42 evidence, not a new classifier."
    )
    lines.append("")
    lines.append("### 3.5 Highest-scoring FP and missed-positive examples")
    lines.append("")
    ex = tables["error_examples"]
    for setting in DEV_SETTINGS:
        sub = ex[
            (ex["setting"] == setting)
            & (ex["model"] == "lens_v4_83_plus_verifier")
            & (ex["mode"] == "fpr_1pct_val")
        ].copy()
        sub["features_summary"] = [
            (
                f"lmv_n_peaks={r['lmv_n_peaks']:.2f}; lmv_sis_ev={r['lmv_sis_evidence']:.2f}; "
                f"lmv_arc_flux={r['lmv_ell_arc_flux_frac']:.2f}; lmv_arc_corr={r['lmv_ell_arc_corr_mean']:.2f}; "
                f"arc_resid={r['arc_resid_flux_frac']:.3f}"
            )
            for _, r in sub.iterrows()
        ]
        lines.append(
            f"**{setting} — `lens_v4_83_plus_verifier`, top-10 highest-scoring FPs and missed positives at `fpr_1pct_val`**"
        )
        lines.append("")
        lines.extend(
            _md_table(
                sub,
                [
                    "example_type",
                    "object_id",
                    "pipeline_code",
                    "class_code",
                    "label",
                    "prob",
                    "score_rank_desc",
                    "threshold",
                    "features_summary",
                ],
                digits={"prob": 4, "threshold": 4},
                max_rows=20,
            )
        )
        lines.append("")
    lines.append(
        "Full examples for all settings/models/modes (top 10 FP + top 10 FN each) are in [`error_examples.csv`]"
        "(error_examples.csv)."
    )
    lines.append("")
    lines.append("### 3.6 Rescued and lost positives vs `lens_115`")
    lines.append("")
    rl = tables["rescued_lost_summary"]
    lines.extend(
        _md_table(
            rl,
            [
                "setting",
                "candidate",
                "n_positive",
                "ref_tp",
                "cand_tp",
                "shared_tp",
                "rescued_positive",
                "lost_positive",
                "net_positive_change",
                "ref_fp",
                "cand_fp",
                "new_fp",
                "removed_fp",
                "net_fp_change",
            ],
        )
    )
    lines.append("")
    rl_feat = tables["rescued_lost_feature_contrast"]
    if len(rl_feat):
        lines.append(
            "Rescued-vs-lost positive descriptor contrasts (median difference divided by pooled IQR; negative "
            "means rescued objects have lower median than lost objects; n_rescued/n_lost in CSV):"
        )
        lines.append("")
        lines.extend(
            _md_table(
                rl_feat,
                [
                    "setting",
                    "candidate",
                    "feature",
                    "n_rescued",
                    "n_lost",
                    "median_rescued",
                    "median_lost",
                    "median_shared_tp",
                    "contrast_rescued_vs_lost",
                ],
                digits={
                    "median_rescued": 4,
                    "median_lost": 4,
                    "median_shared_tp": 4,
                    "contrast_rescued_vs_lost": 2,
                },
                max_rows=24,
            )
        )
        lines.append("")
    lines.append(
        "- **Rescue/loss reading:** `lens_v4_83` and `+verifier` gain many more positives than they lose in "
        "D1_TO_D2 at the low-FPR operating point, while changes in D2_TO_D1 depend on the candidate; the per-"
        "object CSV and feature contrasts show whether rescued objects are those with stronger structural "
        "descriptors invisible to v3 image features, and whether lost positives differ systematically."
    )
    lines.append("")

    # 4. Missingness.
    lines.append("## 4. Missing-band and missingness shortcut audit")
    lines.append("")
    lines.append("### 4.1 Missingness by pipeline/class stratum")
    lines.append("")
    st = tables["missingness_by_stratum"]
    lines.extend(
        _md_table(
            st,
            [
                "stratum",
                "n_objects",
                "n_complete",
                "n_incomplete",
                "incomplete_fraction",
                "mean_n_bands",
                "missing_g_fraction",
                "missing_r_fraction",
                "missing_i_fraction",
                "missing_z_fraction",
                "missing_y_fraction",
            ],
            digits={
                "incomplete_fraction": 4,
                "mean_n_bands": 3,
                "missing_g_fraction": 4,
                "missing_r_fraction": 4,
                "missing_i_fraction": 4,
                "missing_z_fraction": 4,
                "missing_y_fraction": 4,
            },
        )
    )
    lines.append("")
    lines.append("### 4.2 Mask-pattern distribution and dataset/class distances")
    lines.append("")
    md = tables["missingness_mask_distribution"]
    lines.extend(
        _md_table(
            md,
            [
                "band_mask",
                "missing_bands",
                "n_total",
                "n_D1_L",
                "n_D1_N",
                "n_D2_L",
                "n_D2_N",
                "frac_D1_L",
                "frac_D1_N",
                "frac_D2_L",
                "frac_D2_N",
            ],
            digits={
                "frac_D1_L": 4,
                "frac_D1_N": 4,
                "frac_D2_L": 4,
                "frac_D2_N": 4,
            },
            max_rows=10,
        )
    )
    lines.append("")
    lines.append("Top 10 masks shown; full 32-row table in `missingness_mask_distribution.csv`.")
    lines.append("")
    dist = tables["missingness_mask_distances"]
    lines.extend(
        _md_table(
            dist,
            ["group_a", "group_b", "total_variation", "jensen_shannon_divergence_bits"],
            digits={"total_variation": 4, "jensen_shannon_divergence_bits": 4},
        )
    )
    lines.append("")
    lines.append("### 4.3 Chi-square association tests (descriptive; large N)")
    lines.append("")
    at = tables["missingness_association_tests"]
    lines.extend(
        _md_table(
            at,
            ["test", "comparison", "n", "table_rows", "table_cols", "chi2", "dof", "p_value", "cramers_v"],
            digits={"chi2": 2, "p_value": 4, "cramers_v": 4},
        )
    )
    lines.append("")
    lines.append(
        "- **Interpretation caution:** with n ~ 200,000 even tiny effects can reach significance, so p-values alone "
        "are not the effect size; Cramer's V and mask-distribution distances are the relevant summaries. On raw_v3 "
        "these effect sizes are very small and most chi-square tests are non-significant, indicating no strong "
        "missingness/label or missingness/pipeline association in this dataset. Missingness rates and patterns are "
        "still dataset-specific (see strata/distances); if the official test schema differs, raw missingness could "
        "become an identifier or shortcut risk. The missingness-only probes below measure the label and pipeline "
        "shortcut available from missingness indicators alone."
    )
    lines.append("")
    lines.append("### 4.4 Missingness-only shortcut probe vs saved all-object physics models")
    lines.append("")
    ms = tables["missingness_shortcut_summary"]
    ref = tables["all_object_reference_summary"]
    # Build compact comparison table for label target on test, and pipeline target mixed.
    comp_rows: list[dict[str, Any]] = []
    for setting in ALL_SETTINGS:
        for subset in ("all", "complete", "incomplete"):
            h = ms[
                (ms["setting"] == setting)
                & (ms["target"] == "label")
                & (ms["model"] == "hist_gb_missingness")
                & (ms["eval_split"] == "test")
                & (ms["eval_subset"] == subset)
            ]
            lg = ms[
                (ms["setting"] == setting)
                & (ms["target"] == "label")
                & (ms["model"] == "logreg_missingness")
                & (ms["eval_split"] == "test")
                & (ms["eval_subset"] == subset)
            ]
            comb = ref[
                (ref["setting"] == setting)
                & (ref["variant"] == "combined_masked")
                & (ref["eval_subset"] == subset)
            ]
            only = ref[
                (ref["setting"] == setting)
                & (ref["variant"] == "complete_only")
                & (ref["eval_subset"] == subset)
            ]
            if len(h):
                row = {
                    "setting": setting,
                    "target": "label",
                    "eval_subset": subset,
                    "n": int(h["n_objects"].iloc[0]),
                    "miss_histgb_auc_mean": float(h["roc_auc_mean"].iloc[0]),
                    "miss_histgb_auc_sd": float(h["roc_auc_sd"].iloc[0]),
                    "miss_histgb_r1_mean": float(h["recall_at_fpr_1pct_mean"].iloc[0]),
                    "miss_logreg_auc": float(lg["roc_auc_mean"].iloc[0]) if len(lg) else float("nan"),
                    "combined_masked_auc": float(comb["roc_auc_mean"].iloc[0]) if len(comb) else float("nan"),
                    "combined_masked_r1": float(comb["recall_at_fpr_1pct_mean"].iloc[0]) if len(comb) else float("nan"),
                    "complete_only_auc": float(only["roc_auc_mean"].iloc[0]) if len(only) else float("nan"),
                    "complete_only_r1": float(only["recall_at_fpr_1pct_mean"].iloc[0]) if len(only) else float("nan"),
                }
                comp_rows.append(row)
    pipe_row = ms[
        (ms["setting"] == "ALL_MIXED")
        & (ms["target"] == "pipeline")
        & (ms["model"] == "hist_gb_missingness")
        & (ms["eval_split"] == "test")
        & (ms["eval_subset"] == "all")
    ]
    if len(pipe_row):
        comp_rows.append(
            {
                "setting": "ALL_MIXED",
                "target": "pipeline",
                "eval_subset": "all",
                "n": int(pipe_row["n_objects"].iloc[0]),
                "miss_histgb_auc_mean": float(pipe_row["roc_auc_mean"].iloc[0]),
                "miss_histgb_auc_sd": float(pipe_row["roc_auc_sd"].iloc[0]),
                "miss_histgb_r1_mean": float(pipe_row["recall_at_fpr_1pct_mean"].iloc[0]),
                "miss_logreg_auc": float(
                    ms[
                        (ms["setting"] == "ALL_MIXED")
                        & (ms["target"] == "pipeline")
                        & (ms["model"] == "logreg_missingness")
                        & (ms["eval_split"] == "test")
                        & (ms["eval_subset"] == "all")
                    ]["roc_auc_mean"].iloc[0]
                ),
                "combined_masked_auc": float("nan"),
                "combined_masked_r1": float("nan"),
                "complete_only_auc": float("nan"),
                "complete_only_r1": float("nan"),
            }
        )
    comp_df = pd.DataFrame(comp_rows)
    lines.extend(
        _md_table(
            comp_df,
            [
                "setting",
                "target",
                "eval_subset",
                "n",
                "miss_histgb_auc_mean",
                "miss_histgb_auc_sd",
                "miss_histgb_r1_mean",
                "miss_logreg_auc",
                "combined_masked_auc",
                "combined_masked_r1",
                "complete_only_auc",
                "complete_only_r1",
            ],
            digits={
                "miss_histgb_auc_mean": 4,
                "miss_histgb_auc_sd": 4,
                "miss_histgb_r1_mean": 4,
                "miss_logreg_auc": 4,
                "combined_masked_auc": 4,
                "combined_masked_r1": 4,
                "complete_only_auc": 4,
                "complete_only_r1": 4,
            },
        )
    )
    lines.append("")
    # Val summary for transfer probe.
    val_rows = ms[
        (ms["target"] == "label")
        & (ms["model"] == "hist_gb_missingness")
        & (ms["eval_split"] == "val")
        & (ms["eval_subset"] == "all")
    ]
    lines.append(
        "Validation (source) missingness-only AUC (all objects): "
        + "; ".join(
            f"`{r['setting']}`={_fmt(r['roc_auc_mean'], 4)}"
            for _, r in val_rows.iterrows()
        )
        + ". Full per-seed/per-subset metrics are in `missingness_shortcut_metrics.csv` / `missingness_shortcut_summary.csv`."
    )
    lines.append("")
    lines.append(
        "- **Comparison boundary:** `combined_masked` saved physics models use full masked physics features plus "
        "missingness handling; `complete_only` uses 5-band features only (predictions exist for all objects via "
        "masked feature imputation/compatibility; see `reports/lens_physics_v4/incomplete/REPORT.md`). "
        "Missingness-only AUC near 0.5 means missingness indicators alone do not explain the all-object physics "
        "performance; any clearly elevated value, especially within incomplete objects, is a shortcut risk that "
        "must be separated from physics features in the prospective protocol."
    )
    lines.append("")
    lines.append("### 4.5 Missingness findings (data-driven summary)")
    lines.append("")
    s4 = results["summary"]["missingness"]
    lines.append(
        f"- Incomplete-object fractions by stratum: "
        f"`D1_L={s4['incomplete_D1_L']:.3f}`, `D1_N={s4['incomplete_D1_N']:.3f}`, "
        f"`D2_L={s4['incomplete_D2_L']:.3f}`, `D2_N={s4['incomplete_D2_N']:.3f}` (max-min = "
        f"`{s4['max_minus_min_incomplete_rate']:.3f}`)."
    )
    lines.append(
        f"- Class-vs-missing_any Cramér's V: all=`{s4['class_vs_missing_any_all_V']:.4f}`, "
        f"D1=`{s4['class_vs_missing_any_D1_V']:.4f}`, D2=`{s4['class_vs_missing_any_D2_V']:.4f}`; "
        f"pipeline-vs-band-mask V: `{s4['pipeline_vs_band_mask_V']:.4f}`; stratum-vs-band-mask V: "
        f"`{s4['stratum_vs_band_mask_V']:.4f}`; D1-vs-D2 mask total variation: `{s4['TV_D1_D2']:.4f}`."
    )
    lines.append(
        f"- Missingness-only label AUC (test, all objects, HistGB mean): ALL_MIXED=`{s4['miss_label_auc_all_mixed']:.4f}`, "
        f"ALL_D1_TO_D2=`{s4['miss_label_auc_all_d1_to_d2']:.4f}`, ALL_D2_TO_D1=`{s4['miss_label_auc_all_d2_to_d1']:.4f}`; "
        f"incomplete-only test AUC: ALL_MIXED=`{s4['miss_label_auc_incomplete_all_mixed']:.4f}`, "
        f"ALL_D1_TO_D2=`{s4['miss_label_auc_incomplete_all_d1_to_d2']:.4f}`, "
        f"ALL_D2_TO_D1=`{s4['miss_label_auc_incomplete_all_d2_to_d1']:.4f}`. "
        f"Pipeline-identity AUC from missingness (ALL_MIXED test): `{s4['miss_pipeline_auc_all_mixed']:.4f}`."
    )
    lines.append("")
    lines.append(
        "- **Protocol consequence:** on raw_v3, missingness-only indicators are at chance for both label and "
        "pipeline, so no missingness shortcut is detected. This is dataset-specific, not a guarantee for the "
        "official test set: the frozen January protocol keeps raw missingness out of the primary feature set as a "
        "standalone shortcut, includes a missingness-only diagnostic control, and evaluates thresholds separately "
        "for complete vs incomplete subsets."
    )
    lines.append("")

    # 5. Limitations and reproduce.
    lines.append("## 5. Limitations, provenance, and reproduce")
    lines.append("")
    lines.append(
        "- **Trust boundary:** post-hoc exploratory analysis of already-observed target splits; seed-42 error exact "
        "counts and examples are single-seed descriptions (five-seed main results are in `reports/lens_physics_v4`). "
        "Rescued/lost comparisons use each model's own source-val 1%-FPR threshold, not a shared threshold."
    )
    lines.append(
        "- **v4 result provenance caveat:** v4 ablation tables reuse saved predictions and have no paired ablation "
        "error bars; v4 feature design and verifier were informed by earlier v3 retrieval failures/target-test "
        "observations, so none of these diagnostics constitute prospective validation."
    )
    lines.append(
        "- **Shift caveats:** feature shifts use target-test labels for label-conditional summaries; robust IQR "
        "standardization can be unstable for near-constant/sparse features (scale fallback recorded in CSV); "
        "descriptive correlations across seven groups are underpowered."
    )
    lines.append(
        "- **Missingness caveats:** association tests are large-N descriptive; missingness-only probes are diagnostic "
        "new fits on frozen splits (not candidate models for the paper's main claim); if the official test set's "
        "missingness/schema differs, all missingness behavior must be re-audited without target tuning."
    )
    lines.append(
        "- **UNVERIFIED items:** official test schema/metrics/prevalence/license unavailable as of 2026-12-26; "
        "absence of undocumented exploratory peeking and clean-clone full reproduction remain UNVERIFIED."
    )
    lines.append("")
    lines.append("### Reproduce")
    lines.append("")
    lines.append("```powershell")
    lines.append("$env:PYTHONPATH='src;.;scripts'; .venv\\Scripts\\python.exe scripts\\diagnose_transfer_error_missingness.py")
    lines.append("```")
    lines.append("")
    lines.append(
        "The script is read-only for input data/splits/saved predictions and writes only the listed output "
        "directory. Missingness-only probes are seeded (runtime in JSON)."
    )
    lines.append("")
    report = "\n".join(lines)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "TRANSFER_ERROR_MISSINGNESS_REPORT.md").write_text(report, encoding="utf-8")


def run(root: Path, out_dir: Path) -> dict[str, Any]:
    t0 = time.perf_counter()
    manifest = pd.read_parquet(root / "data/interim_v3/manifest_v3.parquet")
    manifest["object_id"] = manifest["object_id"].astype(str)
    splits_complete = json.loads((root / "data/interim_v3/splits_v3.json").read_text(encoding="utf-8"))
    splits_all = json.loads((root / "data/interim_v3/splits_v3_all.json").read_text(encoding="utf-8"))
    feature_meta = build_feature_metadata()
    v3, v4, ver, combined = load_feature_tables(root)

    # --- Feature shift diagnostics ---------------------------------------
    print("[diagnostics] computing source->target feature shifts...", flush=True)
    shift_parts = []
    for setting in DEV_SETTINGS:
        src_ids = list(map(str, splits_complete["settings"][setting]["train"]))
        tgt_ids = list(map(str, splits_complete["settings"][setting]["test"]))
        for family, df, names in (
            ("v3_image", v3, LENS_FEATURE_NAMES),
            ("v4_physics", v4, V4_FEATURE_NAMES),
            ("verifier", ver, VERIFIER_FEATURE_NAMES),
        ):
            part = compute_feature_shift(
                df, manifest, src_ids, tgt_ids, names, feature_meta, setting
            )
            part["family"] = family
            # Feature meta carries family/group; overwrite family consistently.
            part["family"] = part["feature"].map(lambda x: feature_meta[x]["family"])
            shift_parts.append(part)
    shift_df = pd.concat(shift_parts, ignore_index=True).round(6)
    group_summary = summarize_group_shift(shift_df)
    family_summary = (
        shift_df.groupby(["setting", "family"])
        .agg(
            n_features=("feature", "count"),
            mean_total_shift_robust=("total_shift_robust", "mean"),
            median_total_shift_robust=("total_shift_robust", "median"),
            mean_separation_change_robust=("separation_change_robust", "mean"),
            mean_abs_source_effect_robust=("source_effect_robust", lambda s: float(np.nanmean(np.abs(s)))),
            mean_abs_target_effect_robust=("target_effect_robust", lambda s: float(np.nanmean(np.abs(s)))),
            reversal_count_robust=("reversal_robust", "sum"),
            reversal_fraction_robust=("reversal_robust", "mean"),
            strong_reversal_count_robust=("reversal_strong_robust", "sum"),
            mean_common_shift_robust=("common_shift_robust", "mean"),
            mean_differential_shift_robust=("differential_shift_robust", "mean"),
        )
        .reset_index()
        .round(6)
    )
    ablation_shift, ablation_corr = v4_ablation_join(root, group_summary)

    # Top shifted and reversed features for the report (per setting).
    top_shift_rows = []
    top_rev_rows = []
    for setting in DEV_SETTINGS:
        sub = shift_df[shift_df["setting"] == setting]
        top_shift_rows.append(
            sub.sort_values("total_shift_robust", ascending=False).head(10)
        )
        rev = sub[sub["reversal_robust"].astype(bool)].copy()
        if len(rev):
            rev["rev_strength"] = np.minimum(
                rev["source_effect_robust"].abs(), rev["target_effect_robust"].abs()
            )
            top_rev_rows.append(rev.sort_values("rev_strength", ascending=False).head(10))
    top_shift = pd.concat(top_shift_rows, ignore_index=True)
    top_rev = pd.concat(top_rev_rows, ignore_index=True) if top_rev_rows else pd.DataFrame()
    if len(top_rev):
        top_rev = top_rev.drop(columns=["rev_strength"])

    # --- Error diagnostics ----------------------------------------------
    print("[diagnostics] computing low-FPR/top-k/source-threshold error diagnostics...", flush=True)
    threshold_lookup = _saved_threshold_lookup(root)
    (
        error_summary,
        error_feature_long,
        error_contrasts,
        error_examples,
        rescued_summary,
        rescued_objects,
        rescued_features,
    ) = analyze_errors(root, manifest, splits_complete, combined, threshold_lookup)

    # Build rescued-vs-lost feature contrast table (top absolute contrasts per setting/candidate).
    rl_feat_rows: list[dict[str, Any]] = []
    if len(rescued_features):
        for (setting, cand), sub in rescued_features.groupby(["setting", "candidate"], sort=True):
            piv = sub.pivot(index="feature", columns="category", values=["n", "median", "q25", "q75"])
            # Pivot with MultiIndex columns; flatten for clarity.
            flat = sub.pivot_table(
                index="feature",
                columns="category",
                values=["n", "median", "q25", "q75"],
                aggfunc="first",
            )
            for feat in REPORT_FEATURES:
                def getv(cat: str, stat: str) -> float:
                    try:
                        return float(flat.loc[feat, (stat, cat)])
                    except Exception:
                        return float("nan")

                n_r, n_l = getv("rescued", "n"), getv("lost", "n")
                med_r, med_l, med_s = getv("rescued", "median"), getv("lost", "median"), getv("shared_tp", "median")
                scale = 0.5 * (
                    (getv("rescued", "q75") - getv("rescued", "q25"))
                    + (getv("lost", "q75") - getv("lost", "q25"))
                )
                diff = med_r - med_l
                if not np.isfinite(scale) or abs(scale) < 1e-9:
                    scale = abs(diff) if np.isfinite(diff) and abs(diff) > 1e-9 else 1.0
                contrast = diff / scale if np.isfinite(diff) else float("nan")
                rl_feat_rows.append(
                    {
                        "setting": setting,
                        "candidate": cand,
                        "feature": feat,
                        "n_rescued": int(n_r) if np.isfinite(n_r) else 0,
                        "n_lost": int(n_l) if np.isfinite(n_l) else 0,
                        "median_rescued": med_r,
                        "median_lost": med_l,
                        "median_shared_tp": med_s,
                        "contrast_rescued_vs_lost": contrast,
                    }
                )
    rl_feat_df = pd.DataFrame(rl_feat_rows)
    if len(rl_feat_df):
        rl_feat_df["abs_contrast"] = rl_feat_df["contrast_rescued_vs_lost"].abs()
        # Show top 4 features by |contrast| per setting/candidate (require both groups >= 5).
        rl_feat_top = (
            rl_feat_df[(rl_feat_df["n_rescued"] >= 5) & (rl_feat_df["n_lost"] >= 5)]
            .sort_values(["setting", "candidate", "abs_contrast"], ascending=[True, True, False])
            .groupby(["setting", "candidate"], group_keys=False)
            .head(4)
            .drop(columns=["abs_contrast"])
            .round(6)
        )
    else:
        rl_feat_top = pd.DataFrame()

    # --- Missingness diagnostics ----------------------------------------
    print("[diagnostics] computing missingness distributions and association tests...", flush=True)
    stratum_df, mask_dist, mask_distances, association_df = missingness_diagnostics(manifest)
    print("[diagnostics] fitting missingness-only shortcut probes...", flush=True)
    miss_raw, miss_summary = missingness_shortcut_models(root, manifest, splits_all)
    ref_summary = load_all_object_reference(root)

    # --- Summary values used in report/prose ----------------------------
    def fam_val(setting: str, family: str, col: str) -> float:
        r = family_summary[(family_summary["setting"] == setting) & (family_summary["family"] == family)]
        return float(r[col].iloc[0])

    rev_counts = (
        shift_df.groupby(["setting", "family"])["reversal_robust"].sum().astype(int).to_dict()
    )
    strong_counts = (
        shift_df.groupby(["setting", "family"])["reversal_strong_robust"].sum().astype(int).to_dict()
    )
    stratum_map = stratum_df.set_index("stratum")
    missing_summary: dict[str, Any] = {
        "incomplete_D1_L": float(stratum_map.loc["D1_L", "incomplete_fraction"]),
        "incomplete_D1_N": float(stratum_map.loc["D1_N", "incomplete_fraction"]),
        "incomplete_D2_L": float(stratum_map.loc["D2_L", "incomplete_fraction"]),
        "incomplete_D2_N": float(stratum_map.loc["D2_N", "incomplete_fraction"]),
    }
    missing_summary["max_minus_min_incomplete_rate"] = float(
        max(missing_summary[k] for k in ("incomplete_D1_L", "incomplete_D1_N", "incomplete_D2_L", "incomplete_D2_N"))
        - min(missing_summary[k] for k in ("incomplete_D1_L", "incomplete_D1_N", "incomplete_D2_L", "incomplete_D2_N"))
    )
    assoc = association_df.copy()
    assoc["key"] = assoc["test"] + "::" + assoc["comparison"]

    def assoc_v(key_substring: str, col: str = "cramers_v") -> float:
        rows = assoc[assoc["key"].str.contains(key_substring, regex=False)]
        return float(rows[col].iloc[0]) if len(rows) else float("nan")

    missing_summary["class_vs_missing_any_all_V"] = assoc_v("class_vs_missing_any::L vs N | all objects")
    missing_summary["class_vs_missing_any_D1_V"] = assoc_v("class_vs_missing_any::L vs N | D1 only")
    missing_summary["class_vs_missing_any_D2_V"] = assoc_v("class_vs_missing_any::L vs N | D2 only")
    missing_summary["pipeline_vs_band_mask_V"] = assoc_v("pipeline_vs_band_mask::D1 vs D2 | all objects (32 masks)")
    missing_summary["stratum_vs_band_mask_V"] = assoc_v("stratum_vs_band_mask::D1_L/D1_N/D2_L/D2_N | 32 masks")
    missing_summary["TV_D1_D2"] = float(
        mask_distances[
            (mask_distances["group_a"] == "D1") & (mask_distances["group_b"] == "D2")
        ]["total_variation"].iloc[0]
    )

    def miss_metric(setting: str, target: str, split: str, subset: str, col: str) -> float:
        row = miss_summary[
            (miss_summary["setting"] == setting)
            & (miss_summary["target"] == target)
            & (miss_summary["model"] == "hist_gb_missingness")
            & (miss_summary["eval_split"] == split)
            & (miss_summary["eval_subset"] == subset)
        ]
        return float(row[f"{col}_mean"].iloc[0]) if len(row) else float("nan")

    missing_summary["miss_label_auc_all_mixed"] = miss_metric("ALL_MIXED", "label", "test", "all", "roc_auc")
    missing_summary["miss_label_auc_all_d1_to_d2"] = miss_metric("ALL_D1_TO_D2", "label", "test", "all", "roc_auc")
    missing_summary["miss_label_auc_all_d2_to_d1"] = miss_metric("ALL_D2_TO_D1", "label", "test", "all", "roc_auc")
    missing_summary["miss_label_auc_incomplete_all_mixed"] = miss_metric("ALL_MIXED", "label", "test", "incomplete", "roc_auc")
    missing_summary["miss_label_auc_incomplete_all_d1_to_d2"] = miss_metric("ALL_D1_TO_D2", "label", "test", "incomplete", "roc_auc")
    missing_summary["miss_label_auc_incomplete_all_d2_to_d1"] = miss_metric("ALL_D2_TO_D1", "label", "test", "incomplete", "roc_auc")
    missing_summary["miss_pipeline_auc_all_mixed"] = miss_metric("ALL_MIXED", "pipeline", "test", "all", "roc_auc")

    prov = build_experiment_provenance(root)
    results: dict[str, Any] = {
        "schema_version": "transfer-error-missingness-v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "git_commit": prov.get("git_commit"),
        "git_dirty": prov.get("git_dirty"),
        "environment": prov.get("environment"),
        "script": {
            "path": "scripts/diagnose_transfer_error_missingness.py",
            "sha256": sha256_file(Path(__file__).resolve()),
        },
        "inputs": _sha256_inputs(root),
        "config": {
            "seed": SEED,
            "histgb_seeds": list(HISTGB_SEEDS),
            "target_fpr": TARGET_FPR,
            "top_budget": TOP_BUDGET,
            "error_models": {k: {"family": v[0], "feature_set": v[1]} for k, v in ERROR_MODELS.items()},
            "missingness_features": list(MISSINGNESS_FEATURES),
            "shift_reversal_thresholds": {"robust": 0.1, "strong_robust": 0.25},
        },
        "summary": {
            "family_shift": {
                "v4_physics_D1_TO_D2_median_total_shift": fam_val("D1_TO_D2", "v4_physics", "median_total_shift_robust"),
                "v4_physics_D2_TO_D1_median_total_shift": fam_val("D2_TO_D1", "v4_physics", "median_total_shift_robust"),
                "v4_physics_D1_TO_D2_reversal_fraction": fam_val("D1_TO_D2", "v4_physics", "reversal_fraction_robust"),
                "v4_physics_D2_TO_D1_reversal_fraction": fam_val("D2_TO_D1", "v4_physics", "reversal_fraction_robust"),
                "v3_image_D1_TO_D2_median_total_shift": fam_val("D1_TO_D2", "v3_image", "median_total_shift_robust"),
                "v3_image_D2_TO_D1_median_total_shift": fam_val("D2_TO_D1", "v3_image", "median_total_shift_robust"),
                "v3_image_D1_TO_D2_reversal_fraction": fam_val("D1_TO_D2", "v3_image", "reversal_fraction_robust"),
                "v3_image_D2_TO_D1_reversal_fraction": fam_val("D2_TO_D1", "v3_image", "reversal_fraction_robust"),
                "verifier_D1_TO_D2_median_total_shift": fam_val("D1_TO_D2", "verifier", "median_total_shift_robust"),
                "verifier_D2_TO_D1_median_total_shift": fam_val("D2_TO_D1", "verifier", "median_total_shift_robust"),
            },
            "ablation_shift_spearman": ablation_corr,
            "reversal_counts_by_setting_family": {f"{k[0]}::{k[1]}": int(v) for k, v in rev_counts.items()},
            "strong_reversal_counts_by_setting_family": {f"{k[0]}::{k[1]}": int(v) for k, v in strong_counts.items()},
            "error_example_top_models": {
                "lens_v4_83_D1_TO_D2_fpr1_tp_fp_fn_tn": {
                    "tp": int(error_summary[(error_summary.setting == "D1_TO_D2") & (error_summary.model == "lens_v4_83") & (error_summary["mode"] == "fpr_1pct_val")]["tp"].iloc[0]),
                    "fp": int(error_summary[(error_summary.setting == "D1_TO_D2") & (error_summary.model == "lens_v4_83") & (error_summary["mode"] == "fpr_1pct_val")]["fp"].iloc[0]),
                    "fn": int(error_summary[(error_summary.setting == "D1_TO_D2") & (error_summary.model == "lens_v4_83") & (error_summary["mode"] == "fpr_1pct_val")]["fn"].iloc[0]),
                    "tn": int(error_summary[(error_summary.setting == "D1_TO_D2") & (error_summary.model == "lens_v4_83") & (error_summary["mode"] == "fpr_1pct_val")]["tn"].iloc[0]),
                }
            },
            "missingness": missing_summary,
        },
        "trust_label": "post-hoc exploratory / target-informed diagnostic (seed-42 error analysis; five-seed missingness-only probes)",
        "limitations": [
            "All target-test summaries are exploratory/post-hoc and not prospective validation.",
            "Seed-42 single-seed error examples supplement five-seed committed main-result tables.",
            "Shift metrics are descriptive; robust IQR standardization can be unstable for sparse features.",
            "Missingness-only probes are diagnostic new fits, not candidate models for the primary paper claim.",
            "Official challenge test data/metrics/license unavailable on 2026-12-26; UNVERIFIED items remain.",
        ],
    }
    results = _json_safe(results)

    tables = {
        "feature_shift": shift_df,
        "feature_group_shift_summary": group_summary,
        "family_shift_summary": family_summary,
        "v4_group_ablation_vs_shift": ablation_shift,
        "top_shifted_features": top_shift,
        "top_reversed_features": top_rev,
        "error_summary": error_summary,
        "error_feature_summary": error_feature_long,
        "error_feature_contrasts": error_contrasts,
        "error_examples": error_examples,
        "rescued_lost_summary": rescued_summary,
        "rescued_lost_objects": rescued_objects,
        "rescued_lost_feature_summary": rescued_features,
        "rescued_lost_feature_contrast": rl_feat_top,
        "missingness_by_stratum": stratum_df,
        "missingness_mask_distribution": mask_dist,
        "missingness_mask_distances": mask_distances,
        "missingness_association_tests": association_df,
        "missingness_shortcut_metrics": miss_raw,
        "missingness_shortcut_summary": miss_summary,
        "all_object_reference_summary": ref_summary,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(shift_df).to_csv(out_dir / "feature_shift_by_setting.csv", index=False)
    group_summary.to_csv(out_dir / "feature_group_shift_summary.csv", index=False)
    family_summary.to_csv(out_dir / "family_shift_summary.csv", index=False)
    ablation_shift.to_csv(out_dir / "v4_group_ablation_vs_shift.csv", index=False)
    error_summary.to_csv(out_dir / "error_summary.csv", index=False)
    error_feature_long.to_csv(out_dir / "error_feature_summary.csv", index=False)
    error_contrasts.to_csv(out_dir / "error_feature_contrasts.csv", index=False)
    error_examples.to_csv(out_dir / "error_examples.csv", index=False)
    rescued_summary.to_csv(out_dir / "rescued_lost_summary.csv", index=False)
    rescued_objects.to_csv(out_dir / "rescued_lost_objects.csv", index=False)
    rescued_features.to_csv(out_dir / "rescued_lost_feature_summary.csv", index=False)
    rl_feat_top.to_csv(out_dir / "rescued_lost_feature_contrast.csv", index=False)
    stratum_df.to_csv(out_dir / "missingness_by_stratum.csv", index=False)
    mask_dist.to_csv(out_dir / "missingness_mask_distribution.csv", index=False)
    mask_distances.to_csv(out_dir / "missingness_mask_distances.csv", index=False)
    association_df.to_csv(out_dir / "missingness_association_tests.csv", index=False)
    miss_raw.to_csv(out_dir / "missingness_shortcut_metrics.csv", index=False)
    miss_summary.to_csv(out_dir / "missingness_shortcut_summary.csv", index=False)
    ref_summary.to_csv(out_dir / "all_object_reference_summary.csv", index=False)
    (out_dir / "transfer_error_missingness_results.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    write_report(out_dir, results, tables, {})
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Transfer/error/missingness diagnostics for raw_v3.")
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()
    root = args.root.resolve()
    results = run(root, args.output_dir)
    print(
        json.dumps(
            {
                "output_dir": str(args.output_dir),
                "runtime_seconds": results["runtime_seconds"],
                "summary_keys": list(results["summary"].keys()),
                "missingness_summary": results["summary"]["missingness"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
