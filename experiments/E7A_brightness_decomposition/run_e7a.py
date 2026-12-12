"""E7A: decompose frozen E1-v1 brightness features on fixed E4 partitions."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from lensed_agn.provenance import environment_versions, git_commit, sha256_file
from lensed_agn.schema import E1_FEATURE_NAMES, feature_schema_hash, validate_feature_frame


def feature_sets() -> dict[str, list[str]]:
    family = lambda suffixes: [f"{band}_{suffix}" for band in "grizy" for suffix in suffixes]
    peak = family(("peak_snr",))
    positive = family(("positive_sum",))
    small = family(("central_aperture_r2",))
    large = family(("central_aperture_r5",))
    brightness = peak + positive + small + large
    return {"peak_snr_only": peak, "positive_intensity_only": positive, "small_aperture_only": small, "large_aperture_only": large, "peak_snr_plus_positive_intensity": peak + positive, "small_plus_large_aperture": small + large, "all_brightness_features": brightness, "all_56_reference": list(E1_FEATURE_NAMES)}


def model(name: str, seed: int):
    if name == "extra_trees":
        return ExtraTreesClassifier(n_estimators=400, min_samples_leaf=2, max_features="sqrt", class_weight="balanced", random_state=seed, n_jobs=-1)
    return HistGradientBoostingClassifier(learning_rate=0.06, max_leaf_nodes=15, l2_regularization=1.0, max_iter=285, early_stopping=False, random_state=seed)


def partitions(frame: pd.DataFrame) -> dict[str, tuple[pd.DataFrame, pd.DataFrame]]:
    folder = ROOT / "experiments/E4_cross_domain/outputs_v1/splits"
    first, second = pd.read_csv(folder / "SLSim_to_SIMCT.csv"), pd.read_csv(folder / "SIMCT_to_SLSim.csv")
    lookup = frame.set_index("object_id", drop=False)
    take = lambda table, part: lookup.loc[table.loc[table.partition == part, "object_id"].tolist()].copy()
    sl_train, sl_val, sim_target = take(first, "source_train"), take(first, "source_validation"), take(first, "target_test")
    sim_train, sim_val, sl_target = take(second, "source_train"), take(second, "source_validation"), take(second, "target_test")
    return {"SLSim_source_validation": (sl_train, sl_val), "SIMCT_source_validation": (sim_train, sim_val), "SLSim_to_SIMCT": (sl_train, sim_target), "SIMCT_to_SLSim": (sim_train, sl_target)}


def bootstrap(y: np.ndarray, p: np.ndarray, seed: int, repeats: int = 500) -> dict[str, list[float]]:
    rng, out = np.random.default_rng(seed), {"roc_auc": [], "average_precision": []}
    for _ in range(repeats):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].min() != y[idx].max():
            out["roc_auc"].append(roc_auc_score(y[idx], p[idx]))
            out["average_precision"].append(average_precision_score(y[idx], p[idx]))
    return {key: [float(np.quantile(value, .025)), float(np.quantile(value, .975))] for key, value in out.items()}


def plot(table: pd.DataFrame, output: Path) -> None:
    for metric in ("roc_auc", "average_precision"):
        cross = table[table.evaluation.isin(["SLSim_to_SIMCT", "SIMCT_to_SLSim"])]
        fig, axes = plt.subplots(1, 2, figsize=(15, 5), sharey=True)
        for axis, direction in zip(axes, ("SLSim_to_SIMCT", "SIMCT_to_SLSim")):
            pivot = cross[cross.evaluation == direction].pivot(index="feature_set", columns="model", values=metric)
            pivot.plot.barh(ax=axis)
            axis.axvline(.5, color="black", linestyle="--", linewidth=.8)
            axis.set(xlim=(0, 1), title=direction.replace("_to_", " -> "), xlabel=metric.replace("_", " ").title())
        fig.suptitle(f"E7A brightness decomposition: cross-domain {metric}", y=1.02)
        fig.tight_layout(); fig.savefig(output / f"cross_domain_{metric}.png", dpi=160, bbox_inches="tight"); plt.close(fig)
    source = table[table.evaluation.str.contains("source_validation")].pivot_table(index="feature_set", columns=["evaluation", "model"], values="roc_auc")
    fig, axis = plt.subplots(figsize=(11, 5)); source.plot.barh(ax=axis); axis.set(xlim=(0, 1), title="E7A source-domain validation ROC-AUC", xlabel="ROC-AUC"); fig.tight_layout(); fig.savefig(output / "source_validation_roc_auc.png", dpi=160); plt.close(fig)


def main() -> None:
    output = Path(__file__).resolve().parent / "outputs_v1"
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output directory already exists: {output}")
    output.mkdir(parents=True)
    frame = pd.read_parquet(ROOT / "data/processed/e1_features.parquet")
    validate_feature_frame(frame)
    parts, sets, rows, detail = partitions(frame), feature_sets(), [], {}
    for label, columns in sets.items():
        for name in ("extra_trees", "hist_gradient_boosting"):
            for evaluation, (train, test) in parts.items():
                fitted = model(name, 42); fitted.fit(train[columns], train.target)
                probability = fitted.predict_proba(test[columns])[:, 1]
                y = test.target.to_numpy()
                values = {"roc_auc": float(roc_auc_score(y, probability)), "average_precision": float(average_precision_score(y, probability))}
                if "_to_" in evaluation:
                    ci = bootstrap(y, probability, 42)
                    values.update({"roc_auc_ci_low": ci["roc_auc"][0], "roc_auc_ci_high": ci["roc_auc"][1], "ap_ci_low": ci["average_precision"][0], "ap_ci_high": ci["average_precision"][1]})
                rows.append({"feature_set": label, "feature_count": len(columns), "model": name, "evaluation": evaluation, **values})
                detail[f"{label}/{name}/{evaluation}"] = values
    results = pd.DataFrame(rows); results.to_csv(output / "results.csv", index=False)
    (output / "plots").mkdir(); plot(results, output / "plots")
    metadata = {"experiment_id": "E7A_brightness_decomposition_v1", "feature_sets": sets, "feature_schema_sha256": feature_schema_hash(), "e4_split_references": ["experiments/E4_cross_domain/outputs_v1/splits/SLSim_to_SIMCT.csv", "experiments/E4_cross_domain/outputs_v1/splits/SIMCT_to_SLSim.csv"], "models": {"extra_trees": "400 trees; min_samples_leaf=2; max_features=sqrt; class_weight=balanced", "hist_gradient_boosting": "learning_rate=0.06; max_leaf_nodes=15; l2_regularization=1.0; max_iter=285; early_stopping=false"}, "bootstrap": {"replicates": 500, "confidence_level": .95, "applies_to": "cross-domain results only"}, "input_feature_sha256": sha256_file(ROOT / "data/processed/e1_features.parquet"), "environment": environment_versions(), "git_commit": git_commit(ROOT), "metrics": detail}
    (output / "metrics.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
