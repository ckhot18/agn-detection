"""Fixed-split E5/E6 feature ablations using frozen E1 v1 features."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lensed_agn.provenance import environment_versions, git_commit, sha256_file
from lensed_agn.schema import E1_FEATURE_NAMES, feature_schema_hash, validate_feature_frame

PER_BAND_SUFFIXES = ("background", "noise_mad", "peak_snr", "positive_sum", "central_aperture_r2", "central_aperture_r5", "centroid_y_offset", "centroid_x_offset", "ellipticity", "radial_rms")
STACK = ("stack_peak_snr", "detected_peak_count", "brightest_peak_snr", "second_peak_snr", "nearest_peak_to_centre_px", "first_peak_pair_distance_px")


def groups() -> dict[str, list[str]]:
    by_suffix = lambda suffixes: [f"{band}_{suffix}" for band in "grizy" for suffix in suffixes]
    background_noise = by_suffix(("background", "noise_mad"))
    brightness = by_suffix(("peak_snr", "positive_sum", "central_aperture_r2", "central_aperture_r5"))
    morphology = by_suffix(("ellipticity", "radial_rms"))
    position = by_suffix(("centroid_y_offset", "centroid_x_offset"))
    result = {
        "all_56": list(E1_FEATURE_NAMES), "background_noise": background_noise,
        "brightness_intensity": brightness, "morphology_shape": morphology,
        "centroid_position": position, "peak_geometry": list(STACK),
        "morphology_plus_geometry": morphology + list(STACK),
        "all_except_background_noise": [x for x in E1_FEATURE_NAMES if x not in background_noise],
        "all_except_geometry": [x for x in E1_FEATURE_NAMES if x not in STACK],
        "per_band_50_no_stack": [f"{band}_{suffix}" for band in "grizy" for suffix in PER_BAND_SUFFIXES],
    }
    return result


def band_sets() -> dict[str, list[str]]:
    per_band = {band: [f"{band}_{suffix}" for suffix in PER_BAND_SUFFIXES] for band in "grizy"}
    result = {f"{band}_only": values for band, values in per_band.items()}
    result["all_five_per_band"] = [name for band in "grizy" for name in per_band[band]]
    for band in "grizy":
        result[f"all_except_{band}"] = [name for other in "grizy" if other != band for name in per_band[other]]
    return result


def make_model(name: str, seed: int):
    if name == "extra_trees":
        return ExtraTreesClassifier(n_estimators=400, min_samples_leaf=2, max_features="sqrt", class_weight="balanced", random_state=seed, n_jobs=-1)
    return HistGradientBoostingClassifier(learning_rate=0.06, max_leaf_nodes=15, l2_regularization=1.0, max_iter=285, early_stopping=False, random_state=seed)


def metric_row(y: np.ndarray, probability: np.ndarray) -> dict[str, float]:
    return {"roc_auc": float(roc_auc_score(y, probability)), "average_precision": float(average_precision_score(y, probability))}


def e4_partitions(frame: pd.DataFrame) -> dict[str, tuple[pd.DataFrame, pd.DataFrame]]:
    location = ROOT / "experiments/E4_cross_domain/outputs_v1/splits"
    a, b = pd.read_csv(location / "SLSim_to_SIMCT.csv"), pd.read_csv(location / "SIMCT_to_SLSim.csv")
    lookup = frame.set_index("object_id", drop=False)
    take = lambda ids: lookup.loc[ids].copy()
    slsim_train, slsim_val, simct_target = (take(a.loc[a.partition == p, "object_id"].tolist()) for p in ("source_train", "source_validation", "target_test"))
    simct_train, simct_val, slsim_target = (take(b.loc[b.partition == p, "object_id"].tolist()) for p in ("source_train", "source_validation", "target_test"))
    mixed_train = pd.concat([slsim_train, simct_train], ignore_index=True)
    mixed_val = pd.concat([slsim_val, simct_val], ignore_index=True)
    return {"mixed": (mixed_train, mixed_val), "SLSim_to_SIMCT": (slsim_train, simct_target), "SIMCT_to_SLSim": (simct_train, slsim_target), "SLSim_validation": (slsim_train, slsim_val), "SIMCT_validation": (simct_train, simct_val)}


def plot_results(table: pd.DataFrame, output: Path, title: str) -> None:
    for metric in ("roc_auc", "average_precision"):
        pivot = table[table.evaluation == "mixed_validation"].pivot(index="ablation", columns="model", values=metric).sort_values("extra_trees", ascending=False)
        fig, axis = plt.subplots(figsize=(11, max(4, len(pivot) * 0.36)))
        pivot.plot.barh(ax=axis)
        axis.set(xlim=(0, 1), xlabel=metric.replace("_", " ").title(), title=f"{title}: mixed-domain validation {metric}")
        fig.tight_layout(); fig.savefig(output / f"mixed_{metric}.png", dpi=160); plt.close(fig)
    cross = table[table.evaluation.isin(["SLSim_to_SIMCT", "SIMCT_to_SLSim"])].copy()
    fig, axes = plt.subplots(1, 2, figsize=(15, max(4, len(cross.ablation.unique()) * 0.42)), sharey=True)
    for axis, direction in zip(axes, ("SLSim_to_SIMCT", "SIMCT_to_SLSim")):
        subset = cross[cross.evaluation == direction].pivot(index="ablation", columns="model", values="roc_auc").sort_index()
        subset.plot.barh(ax=axis)
        axis.set(xlim=(0, 1), xlabel="ROC-AUC", title=direction.replace("_to_", " -> "))
        axis.axvline(0.5, color="black", linewidth=.8, linestyle="--")
    axes[0].set_ylabel("Feature subset")
    fig.suptitle(f"{title}: cross-domain ROC-AUC", y=1.02)
    fig.tight_layout(); fig.savefig(output / "cross_domain_roc_auc.png", dpi=160, bbox_inches="tight"); plt.close(fig)


def permutation(model_name: str, train: pd.DataFrame, validation: pd.DataFrame, columns: list[str], seed: int) -> pd.DataFrame:
    model = make_model(model_name, seed)
    model.fit(train[columns], train.target)
    scorers = {"roc_auc": "roc_auc", "average_precision": "average_precision"}
    rows = []
    for metric, scorer in scorers.items():
        result = permutation_importance(model, validation[columns], validation.target, scoring=scorer, n_repeats=5, random_state=seed, n_jobs=-1)
        rows.extend({"model": model_name, "context": "", "metric": metric, "feature": feature, "importance_mean": float(mean), "importance_std": float(std)} for feature, mean, std in zip(columns, result.importances_mean, result.importances_std))
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=("E5", "E6"), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(f"Output directory must be new or empty: {args.output_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    frame = pd.read_parquet(ROOT / "data/processed/e1_features.parquet")
    validate_feature_frame(frame)
    sets = groups() if args.kind == "E5" else band_sets()
    parts = e4_partitions(frame)
    evaluations = {"mixed_validation": parts["mixed"], "SLSim_to_SIMCT": parts["SLSim_to_SIMCT"], "SIMCT_to_SLSim": parts["SIMCT_to_SLSim"]}
    rows = []
    for label, columns in sets.items():
        for model_name in ("extra_trees", "hist_gradient_boosting"):
            for evaluation, (train, test) in evaluations.items():
                model = make_model(model_name, 42)
                model.fit(train[columns], train.target)
                score = metric_row(test.target.to_numpy(), model.predict_proba(test[columns])[:, 1])
                rows.append({"ablation": label, "model": model_name, "evaluation": evaluation, "feature_count": len(columns), **score})
    table = pd.DataFrame(rows)
    table.to_csv(args.output_dir / "results.csv", index=False)
    plot_results(table, args.output_dir / "plots", f"{args.kind} ablation") if (args.output_dir / "plots").mkdir(exist_ok=True) is None else None
    # Validation-only, repeated permutation importance for all E1 features.
    importance = []
    for context in ("mixed", "SLSim_validation", "SIMCT_validation"):
        train, validation = parts[context]
        for model_name in ("extra_trees", "hist_gradient_boosting"):
            values = permutation(model_name, train, validation, list(E1_FEATURE_NAMES), 42)
            values["context"] = context
            importance.append(values)
    pd.concat(importance, ignore_index=True).to_csv(args.output_dir / "permutation_importance.csv", index=False)
    metadata = {"kind": args.kind, "feature_sets": sets, "feature_schema_sha256": feature_schema_hash(), "e4_split_sources": ["experiments/E4_cross_domain/outputs_v1/splits/SLSim_to_SIMCT.csv", "experiments/E4_cross_domain/outputs_v1/splits/SIMCT_to_SLSim.csv"], "models": {"extra_trees": "400 trees; min_samples_leaf=2; max_features=sqrt; balanced", "hist_gradient_boosting": "learning_rate=0.06; max_leaf_nodes=15; l2_regularization=1.0; max_iter=285; no early stopping"}, "environment": environment_versions(), "git_commit": git_commit(ROOT), "input_feature_sha256": sha256_file(ROOT / "data/processed/e1_features.parquet")}
    (args.output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
