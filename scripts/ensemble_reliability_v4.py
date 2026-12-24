"""Feature-set ensembles, source-only selection, and reliability-gated CNN fusion (v4).

Reads saved five-seed v4 HistGB test/validation predictions and three-seed
dihedral-TTA CNN test predictions.  Two questions are separated:

1. **Feature ensembles (source-only selection).** For each setting, average
   rank-normalised probabilities across seeds within each of six feature sets
   (E1, v3 physics, physics core, v4, v3+v4, v4 physics core), form a fixed
   candidate pool of single sets, equal-weight blends, and a small
   validation-weighted blend, then choose a candidate using source validation
   only: maximize the worst pipeline-specific source-validation ROC-AUC, tie
   by overall validation ROC-AUC, then fewer components/features.  Target test
   labels are not used for this selection.

2. **Reliability-gated CNN fusion (tested research bet).** The selected
   feature ensemble is fused in rank space with the three-seed dihedral-TTA
   CNN.  The pre-specified reliability gate is inverse-variance weighting of
   per-object cross-seed rank dispersion::

       w_cnn = var_feat / (var_cnn + var_feat)

   so a member whose seeds disagree strongly on an object is down-weighted.
   Both members' ranks lie in [0, 1]; fusion is label-free at application time
   and needs no target-side fitting.  Fixed w=0.5 and agreement weighting are
   reported as baselines.  All fusion comparisons are exploratory/post-hoc
   and evaluated with seed-42 paired stratified bootstrap (``n_boot=1000``,
   strata ``pipeline_code_class_code``) on the frozen complete-object test
   splits.

Outputs (``reports/lens_physics_v4/ensemble``)::

    ensemble_summary.csv
    validation_candidates.csv
    selected_feature_weights.csv
    reliability_gate_summary.csv
    paired_deltas.csv
    ensemble_results.json
    REPORT.md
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
from joblib import Parallel, delayed
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT, ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from lensed_agn.lens_evaluation import (  # noqa: E402
    paired_stratified_bootstrap_delta,
    retrieval_metrics_summary,
)
from lensed_agn.lens_v4_datasets import (  # noqa: E402
    V4_MAIN_FEATURE_SETS,
    V4_REFERENCE_FEATURE_SETS,
)
from lensed_agn.provenance import build_experiment_provenance  # noqa: E402

SETTINGS: tuple[str, ...] = ("MIXED", "D1_TO_D2", "D2_TO_D1")
FEATURE_SETS_V4: tuple[str, ...] = tuple(
    dict.fromkeys((*V4_REFERENCE_FEATURE_SETS, *V4_MAIN_FEATURE_SETS))
)
V4_SEEDS: tuple[int, ...] = (42, 101, 202, 303, 404)
CNN_SEEDS: tuple[int, ...] = (42, 101, 202)
EXP_DIR = Path("experiments/lens_v4")
CNN_TTA_TEMPLATE = "reports/lens_physics_v3/cnn_tta/seed_{seed}/predictions_{setting}.parquet"
PAIRED_METRICS: tuple[str, ...] = (
    "roc_auc",
    "recall_at_fpr_0p1pct",
    "recall_at_fpr_1pct",
    "precision_at_top_1pct",
)
EQUAL_GROUPS: dict[str, tuple[str, ...]] = {
    "equal_main4": (
        "lens_115",
        "lens_v4_83",
        "lens_v3_v4_198",
        "lens_v4_physics_core",
    ),
    "equal_v4_family3": (
        "lens_v4_83",
        "lens_v3_v4_198",
        "lens_v4_physics_core",
    ),
    "equal_all6": tuple(FEATURE_SETS_V4),
}
FEATURE_SET_SIZES: dict[str, int] = {
    "e1_56": 56,
    "lens_115": 115,
    "lens_physics_core": 90,
    "lens_v4_83": 83,
    "lens_v3_v4_198": 198,
    "lens_v4_physics_core": 67,
}


def rank_normalize(values: np.ndarray) -> np.ndarray:
    """Map a 1-D score vector to average ranks in [0, 1]."""
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("rank_normalize expects a non-empty 1-D array")
    if not np.isfinite(arr).all():
        raise ValueError("rank_normalize requires finite scores")
    return (rankdata(arr, method="average") - 1.0) / max(arr.size - 1, 1)


def agreement_weights(rank_a: np.ndarray, rank_b: np.ndarray) -> np.ndarray:
    """Per-object agreement weight ``1 - |rank_a - rank_b|`` in [0, 1]."""
    a = np.asarray(rank_a, dtype=float)
    b = np.asarray(rank_b, dtype=float)
    if a.shape != b.shape:
        raise ValueError("Rank arrays must have the same shape")
    if a.size == 0 or np.any((a < 0) | (a > 1)) or np.any((b < 0) | (b > 1)):
        raise ValueError("Ranks must lie in [0, 1]")
    return np.clip(1.0 - np.abs(a - b), 0.0, 1.0)


def reliability_cnn_weight(
    var_cnn: np.ndarray, var_feat: np.ndarray, eps: float = 1e-12
) -> np.ndarray:
    """Inverse-variance CNN weight; ties (both zero) get 0.5."""
    vc = np.asarray(var_cnn, dtype=float)
    vf = np.asarray(var_feat, dtype=float)
    if vc.shape != vf.shape:
        raise ValueError("Variance arrays must have the same shape")
    if np.any(vc < 0) or np.any(vf < 0):
        raise ValueError("Variances must be non-negative")
    if np.any(~np.isfinite(vc)) or np.any(~np.isfinite(vf)):
        raise ValueError("Variances must be finite")
    total = vc + vf
    w = np.where(total > eps, vf / np.maximum(total, eps), 0.5)
    return np.clip(w, 0.0, 1.0)


def optimize_simplex_auc(
    val_scores: np.ndarray, y_val: np.ndarray
) -> tuple[np.ndarray, float]:
    """Fit non-negative simplex weights maximizing validation ROC-AUC.

    Uses deterministic pairwise mass-transfer coordinate ascent (ROC-AUC is
    piecewise constant, so gradient optimizers are unreliable).  Starts from
    the equal-weight blend and every single stream.
    """
    X = np.asarray(val_scores, dtype=float)
    y = np.asarray(y_val, dtype=int)
    if X.ndim != 2 or len(X) != len(y) or X.shape[1] == 0:
        raise ValueError("Invalid validation score matrix")
    if not np.isfinite(X).all():
        raise ValueError("Validation scores must be finite")
    if np.unique(y).size < 2:
        raise ValueError("Validation labels must contain both classes")
    n = X.shape[1]

    def auc_of(w: np.ndarray) -> float:
        return float(roc_auc_score(y, X @ w))

    starts = [np.ones(n, dtype=float) / n]
    starts.extend(np.eye(n, dtype=float))
    best_w = starts[0].copy()
    best_auc = auc_of(best_w)
    for w in starts[1:]:
        value = auc_of(w)
        if value > best_auc + 1e-12:
            best_w, best_auc = w.copy(), value

    for step in (0.25, 0.125, 0.0625, 0.03125, 0.015625, 0.0078125):
        improved = True
        while improved:
            improved = False
            best_move: tuple[float, np.ndarray] | None = None
            for i in range(n):
                if best_w[i] < step - 1e-12:
                    continue
                for j in range(n):
                    if i == j:
                        continue
                    candidate = best_w.copy()
                    candidate[i] -= step
                    candidate[j] += step
                    candidate = np.clip(candidate, 0.0, 1.0)
                    candidate /= candidate.sum()
                    value = auc_of(candidate)
                    if value > best_auc + 1e-12 and (
                        best_move is None or value > best_move[0]
                    ):
                        best_move = (value, candidate)
            if best_move is not None:
                best_auc, best_w = best_move
                improved = True
    return best_w, best_auc


def summarize_seed_ranks(per_seed: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return mean rank score and across-seed variance from ``(n, seeds)``."""
    arr = np.asarray(per_seed, dtype=float)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError("Expected non-empty (objects, seeds) rank matrix")
    if np.any(~np.isfinite(arr)):
        raise ValueError("Ranks must be finite")
    return arr.mean(axis=1), arr.var(axis=1, ddof=0)


def load_feature_split_ranks(
    exp_dir: Path,
    setting: str,
    feature_sets: tuple[str, ...],
    seeds: tuple[int, ...],
    split_name: str,
) -> tuple[pd.DataFrame, np.ndarray, list[Path]]:
    """Load metadata and per-seed normalized ranks for every feature set.

    Returns:
      - ``reference``: DataFrame with ``object_id``, ``pipeline_code``,
        ``class_code``, and ``label`` for the split.
      - ``ranks``: array ``(n_objects, n_feature_sets, n_seeds)`` of
        per-seed normalized test/validation ranks, all aligned by object ID.
      - ``paths_used``: files read.
    """
    if split_name not in ("val", "test"):
        raise ValueError("split_name must be 'val' or 'test'")
    reference: pd.DataFrame | None = None
    ref_ids: list[str] | None = None
    per_set: list[np.ndarray] = []
    paths_used: list[Path] = []
    for feature_set in feature_sets:
        per_seed: list[np.ndarray] = []
        for seed in seeds:
            path = (
                exp_dir
                / setting
                / feature_set
                / f"seed_{seed}"
                / f"{split_name}_predictions.parquet"
            )
            if not path.is_file():
                raise FileNotFoundError(f"Missing prediction file: {path}")
            frame = pd.read_parquet(path)
            required = {"object_id", "pipeline_code", "class_code", "label", "prob"}
            if not required.issubset(frame.columns):
                raise ValueError(f"Prediction file lacks columns: {path}")
            frame = frame.assign(object_id=frame["object_id"].astype(str))
            if frame["object_id"].duplicated().any():
                raise ValueError(f"Duplicate object_id in {path}")
            if reference is None:
                reference = (
                    frame[["object_id", "pipeline_code", "class_code", "label"]]
                    .reset_index(drop=True)
                    .copy()
                )
                ref_ids = reference["object_id"].tolist()
            else:
                assert ref_ids is not None
                indexed = frame.set_index("object_id")
                missing = set(ref_ids) - set(indexed.index)
                if missing:
                    raise ValueError(f"{len(missing)} reference IDs missing from {path}")
                frame = indexed.loc[ref_ids].reset_index()
                if not np.array_equal(
                    frame["label"].astype(int).to_numpy(),
                    reference["label"].astype(int).to_numpy(),
                ):
                    raise ValueError(f"Label disagreement in {path}")
                for col in ("pipeline_code", "class_code"):
                    if not np.array_equal(
                        frame[col].astype(str).to_numpy(),
                        reference[col].astype(str).to_numpy(),
                    ):
                        raise ValueError(f"{col} disagreement in {path}")
            per_seed.append(rank_normalize(frame["prob"].to_numpy(dtype=float)))
            paths_used.append(path)
        per_set.append(np.stack(per_seed, axis=1))
    assert reference is not None
    return reference, np.stack(per_set, axis=1), paths_used


def make_candidate(
    per_seed_ranks: np.ndarray,
    feature_sets: tuple[str, ...],
    weights_by_set: dict[str, float],
    kind: str,
    n_components: int,
) -> dict[str, Any]:
    """Build one candidate stream from weighted per-seed ranks."""
    w = np.array(
        [float(weights_by_set.get(name, 0.0)) for name in feature_sets], dtype=float
    )
    if w.sum() <= 0:
        raise ValueError("Candidate must have positive total weight")
    w = w / w.sum()
    per_seed = np.tensordot(per_seed_ranks, w, axes=([1], [0]))
    score, var = summarize_seed_ranks(per_seed)
    weights = {
        name: float(w[i]) for i, name in enumerate(feature_sets) if w[i] > 0
    }
    return {
        "score": score,
        "var": var,
        "weights": weights,
        "n_components": int(n_components),
        "n_features": int(
            sum(FEATURE_SET_SIZES.get(name, 0) for name in weights)
        ),
        "kind": kind,
    }


def build_feature_candidates(
    ranks: np.ndarray,
    feature_sets: tuple[str, ...],
    y_for_fit: np.ndarray | None = None,
) -> dict[str, dict[str, Any]]:
    """Build candidate feature-ensemble streams.

    ``ranks`` has shape ``(n_objects, n_feature_sets, n_seeds)``.  If
    ``y_for_fit`` is provided, also fit the validation-weighted blend on
    source validation labels.  Candidate variances are the actual cross-seed
    variances of the weighted per-seed rank blend.
    """
    arr = np.asarray(ranks, dtype=float)
    if arr.ndim != 3 or arr.shape[1] != len(feature_sets):
        raise ValueError("Rank tensor shape does not match feature set list")
    candidates: dict[str, dict[str, Any]] = {}
    for name in feature_sets:
        candidates[f"single_{name}"] = make_candidate(
            arr, feature_sets, {name: 1.0}, "single", 1
        )
    for cand_name, members in EQUAL_GROUPS.items():
        weights = {member: 1.0 / len(members) for member in members}
        candidates[cand_name] = make_candidate(
            arr, feature_sets, weights, "equal", len(members)
        )
    if y_for_fit is not None:
        seed_scores = arr.mean(axis=2)
        w, _ = optimize_simplex_auc(seed_scores, np.asarray(y_for_fit, dtype=int))
        weights = {name: float(w[i]) for i, name in enumerate(feature_sets)}
        used = sum(1 for value in weights.values() if value > 0.02)
        candidates["val_optimized_all6"] = make_candidate(
            arr, feature_sets, weights, "validation_weighted", max(1, used)
        )
    return candidates


def _safe_auc(y: np.ndarray, score: np.ndarray) -> float:
    y = np.asarray(y, dtype=int)
    if np.unique(y).size < 2:
        return float("nan")
    return float(roc_auc_score(y, score))


def validation_table(
    setting: str,
    val_meta: pd.DataFrame,
    val_candidates: dict[str, dict[str, Any]],
) -> tuple[pd.DataFrame, str]:
    """Score candidates on source validation and choose with source-only rule."""
    y_val = val_meta["label"].astype(int).to_numpy()
    pipe_values = val_meta["pipeline_code"].astype(str).to_numpy()
    pipelines = sorted(pd.unique(pipe_values))
    rows: list[dict[str, Any]] = []
    for name, cand in val_candidates.items():
        score = cand["score"]
        overall = _safe_auc(y_val, score)
        per_pipe = {
            p: _safe_auc(y_val[pipe_values == p], score[pipe_values == p])
            for p in pipelines
        }
        finite = [v for v in per_pipe.values() if np.isfinite(v)]
        worst = min(finite) if finite else float("nan")
        rows.append(
            {
                "setting": setting,
                "candidate": name,
                "kind": cand["kind"],
                "n_components": int(cand["n_components"]),
                "n_features": int(cand["n_features"]),
                "val_roc_auc_overall": round(overall, 5),
                "val_roc_auc_D1": round(per_pipe.get("D1", float("nan")), 5)
                if "D1" in per_pipe
                else np.nan,
                "val_roc_auc_D2": round(per_pipe.get("D2", float("nan")), 5)
                if "D2" in per_pipe
                else np.nan,
                "val_worst_pipeline_auc": round(worst, 5),
                "validation_pipelines": ",".join(pipelines),
                "weights_json": json.dumps(cand["weights"], sort_keys=True),
            }
        )
    table = pd.DataFrame(rows)
    # Source-only rule: maximize worst pipeline AUC, tie overall AUC, then
    # simpler model (fewer components, then fewer features), then name.
    ranked = table.assign(
        _neg_worst=-table["val_worst_pipeline_auc"],
        _neg_overall=-table["val_roc_auc_overall"],
    ).sort_values(
        ["_neg_worst", "_neg_overall", "n_components", "n_features", "candidate"],
        kind="mergesort",
    )
    selected = str(ranked.iloc[0]["candidate"])
    table["selected"] = table["candidate"] == selected
    return table, selected


def load_cnn_ranks(
    setting: str,
    reference_ids: list[str],
    ref_labels: np.ndarray,
    cnn_seeds: tuple[int, ...],
    template: str = CNN_TTA_TEMPLATE,
) -> tuple[np.ndarray, np.ndarray, list[Path]]:
    """Return seed-averaged CNN TTA rank score and cross-seed variance."""
    per_seed: list[np.ndarray] = []
    paths_used: list[Path] = []
    for seed in cnn_seeds:
        path = ROOT / template.format(seed=seed, setting=setting)
        if not path.is_file():
            raise FileNotFoundError(f"Missing CNN TTA predictions: {path}")
        frame = pd.read_parquet(path)
        frame["object_id"] = frame["object_id"].astype(str)
        if frame["object_id"].duplicated().any():
            raise ValueError(f"Duplicate object_id in CNN TTA {path}")
        indexed = frame.set_index("object_id")
        missing = set(reference_ids) - set(indexed.index)
        if missing:
            raise ValueError(f"{len(missing)} IDs missing from CNN TTA {path}")
        aligned = indexed.loc[reference_ids]
        if not np.array_equal(
            aligned["label"].astype(int).to_numpy(), ref_labels.astype(int)
        ):
            raise ValueError(f"CNN TTA labels disagree with feature labels in {path}")
        per_seed.append(
            rank_normalize(aligned["prob_dihedral_tta"].to_numpy(dtype=float))
        )
        paths_used.append(path)
    return (*summarize_seed_ranks(np.stack(per_seed, axis=1)), paths_used)


def fuse_rank_scores(
    cnn_score: np.ndarray,
    feature_score: np.ndarray,
    cnn_var: np.ndarray,
    feature_var: np.ndarray,
) -> dict[str, tuple[np.ndarray, float | None]]:
    """Return named fused score arrays and mean CNN weight."""
    if not (
        cnn_score.shape == feature_score.shape == cnn_var.shape == feature_var.shape
    ):
        raise ValueError("Fusion inputs must be aligned 1-D arrays")
    ag = agreement_weights(cnn_score, feature_score)
    w_rel = reliability_cnn_weight(cnn_var, feature_var)
    return {
        "fixed_0.5": (
            0.5 * cnn_score + 0.5 * feature_score,
            0.5,
        ),
        "agreement_weighted": (
            ag * cnn_score + (1.0 - ag) * feature_score,
            float(ag.mean()),
        ),
        "reliability_weighted": (
            w_rel * cnn_score + (1.0 - w_rel) * feature_score,
            float(w_rel.mean()),
        ),
    }


def _fmt(value: Any, digits: int = 4) -> str:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return "NA"
    return f"{v:.{digits}f}" if np.isfinite(v) else "NA"


def _bootstrap_job(job: dict[str, Any]) -> list[dict[str, Any]]:
    """Run one paired stratified bootstrap comparison (parallel-safe)."""
    result = paired_stratified_bootstrap_delta(
        job["y"],
        job["score_a"],
        job["score_b"],
        job["strata"],
        n_boot=job["n_boot"],
        seed=42,
        metrics=PAIRED_METRICS,
    )
    rows: list[dict[str, Any]] = []
    for metric, values in result.items():
        rows.append(
            {
                "setting": job["setting"],
                "comparison": job["comparison"],
                "metric": metric,
                "estimate": round(float(values["estimate"]), 5),
                "ci95_low": round(float(values["ci95_low"]), 5),
                "ci95_high": round(float(values["ci95_high"]), 5),
                "fraction_positive": round(
                    float(values["fraction_positive"]), 4
                ),
                "n_boot": job["n_boot"],
            }
        )
    return rows


def write_report(
    out_dir: Path,
    summary_df: pd.DataFrame,
    validation_df: pd.DataFrame,
    delta_df: pd.DataFrame,
    gate_df: pd.DataFrame,
    provenance: dict[str, Any],
    selected_by_setting: dict[str, str],
) -> None:
    lines: list[str] = []
    lines.append("# v4 Feature Ensembles and Reliability-Gated CNN Fusion")
    lines.append("")
    lines.append(
        f"**Generated:** {datetime.now(timezone.utc).date().isoformat()} "
        f"(provenance commit `{provenance.get('git_commit', 'NA')}`)"
    )
    lines.append("")
    lines.append(
        "**Scope:** frozen `raw_v3` complete-object test splits; five-seed "
        "HistGB feature ensembles (seeds 42/101/202/303/404) and three-seed "
        "dihedral-TTA CNN ensemble (seeds 42/101/202). All target-test "
        "comparisons are exploratory/post-hoc; the feature-ensemble candidate "
        "is chosen using source validation only and the reliability gate has "
        "no fitted parameters. Seed-42 paired stratified bootstrap deltas use "
        "`n_boot=1000`, strata `pipeline_code_class_code`."
    )
    lines.append("")
    lines.append("## 1. Source-validation selection of feature ensemble")
    lines.append("")
    lines.append(
        "| Setting | Selected candidate | Val worst-pipeline AUC | "
        "Val overall AUC | Components | Features | Validation pipelines |"
    )
    lines.append("|---|---|---|---|---|---|---|")
    for setting in SETTINGS:
        row = validation_df[
            (validation_df["setting"] == setting)
            & (validation_df["selected"] == True)  # noqa: E712
        ]
        if row.empty:
            continue
        r = row.iloc[0]
        lines.append(
            f"| {setting} | {r['candidate']} | "
            f"{_fmt(r['val_worst_pipeline_auc'])} | "
            f"{_fmt(r['val_roc_auc_overall'])} | "
            f"{int(r['n_components'])} | {int(r['n_features'])} | "
            f"{r['validation_pipelines']} |"
        )
    lines.append("")
    lines.append(
        "Rule frozen before target-test inspection: maximize worst "
        "pipeline-specific source-validation ROC-AUC; tie by overall "
        "source-validation ROC-AUC, then fewer components, fewer features, "
        "and candidate name."
    )
    lines.append("")
    lines.append("### Validation candidate table")
    lines.append("")
    lines.append(
        "| Setting | Candidate | Kind | Val D1 | Val D2 | Val worst | "
        "Val overall | Components | Features | Selected |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    for _, r in validation_df.iterrows():
        lines.append(
            f"| {r['setting']} | {r['candidate']} | {r['kind']} | "
            f"{_fmt(r['val_roc_auc_D1'])} | {_fmt(r['val_roc_auc_D2'])} | "
            f"{_fmt(r['val_worst_pipeline_auc'])} | "
            f"{_fmt(r['val_roc_auc_overall'])} | {int(r['n_components'])} | "
            f"{int(r['n_features'])} | "
            f"{'yes' if bool(r['selected']) else 'no'} |"
        )
    lines.append("")
    lines.append("## 2. Held-out test retrieval summary")
    lines.append("")
    lines.append(
        "| Setting | Model | ROC-AUC | AP | R@0.1%FPR | R@1%FPR | "
        "P@top0.1% | P@top1% | R@top1% | Mean CNN weight |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    for setting in SETTINGS:
        sub = summary_df[summary_df["setting"] == setting]
        for _, r in sub.iterrows():
            lines.append(
                f"| {setting} | {r['model']} | {_fmt(r['roc_auc'])} | "
                f"{_fmt(r['average_precision'])} | "
                f"{_fmt(r['recall_at_fpr_0p1pct'])} | "
                f"{_fmt(r['recall_at_fpr_1pct'])} | "
                f"{_fmt(r['precision_at_top_0p1pct'])} | "
                f"{_fmt(r['precision_at_top_1pct'])} | "
                f"{_fmt(r['recall_at_top_1pct'])} | "
                f"{_fmt(r.get('mean_cnn_weight'), 3)} |"
            )
    lines.append("")
    lines.append("## 3. Seed-42 paired bootstrap deltas")
    lines.append("")
    if delta_df.empty:
        lines.append("Paired bootstrap not run (`--n-boot 0`).")
    else:
        lines.append(
            "| Setting | Comparison | Metric | Δ | 95% CI | frac > 0 |"
        )
        lines.append("|---|---|---|---|---|---|")
        for _, r in delta_df.iterrows():
            lines.append(
                f"| {r['setting']} | {r['comparison']} | {r['metric']} | "
                f"{r['estimate']:+.4f} | "
                f"[{r['ci95_low']:+.4f}, {r['ci95_high']:+.4f}] | "
                f"{r['fraction_positive']:.3f} |"
            )
    lines.append("")
    lines.append("## 4. Reliability gate weights")
    lines.append("")
    lines.append(
        "Per-object CNN weight is `w_cnn = var_feat / (var_cnn + var_feat)`, "
        "where variances are across-seed dispersions of the blended rank "
        "scores on each object; both-zero ties get 0.5. No target labels or "
        "fitted gate parameters are used."
    )
    lines.append("")
    lines.append(
        "| Setting | Mean w_cnn | Median w_cnn | Min w_cnn | Max w_cnn | "
        "Mean var_cnn | Mean var_feat |"
    )
    lines.append("|---|---|---|---|---|---|---|")
    for _, r in gate_df.iterrows():
        lines.append(
            f"| {r['setting']} | {_fmt(r['mean_w_cnn'], 3)} | "
            f"{_fmt(r['median_w_cnn'], 3)} | {_fmt(r['min_w_cnn'], 3)} | "
            f"{_fmt(r['max_w_cnn'], 3)} | {_fmt(r['var_cnn_mean'], 5)} | "
            f"{_fmt(r['var_feat_mean'], 5)} |"
        )
    lines.append("")
    lines.append("## 5. Caveats")
    lines.append("")
    lines.append(
        "- All fusion rules and feature-combination candidates are evaluated "
        "on the same held-out target splits; these are exploratory comparisons, "
        "not a pre-registered model-selection estimate."
    )
    lines.append(
        "- Cross-seed rank dispersion is a weak, uncalibrated proxy for "
        "reliability; inverse-variance weighting can fail if seeds share "
        "correlated errors or collapse together under shift."
    )
    lines.append(
        "- The feature-ensemble selection uses only source validation, but the "
        "v4 feature family was designed after inspecting v3 retrieval failures "
        "(post-hoc/target-informed). The frozen splits are unchanged."
    )
    lines.append(
        "- No target-side feature normalization, AdaBN, CORAL/DANN, or "
        "transductive fitting is used; rank fusion is label-free at application "
        "time."
    )
    lines.append(
        "- Test splits are class-balanced (~50% lenses); precision at fixed top "
        "budgets is prevalence-independent only for the budget itself, not for "
        "thresholded precision. Official challenge schema/prevalence remain "
        "unavailable."
    )
    lines.append("")
    (out_dir / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="v4 feature ensembles and reliability-gated CNN fusion."
    )
    parser.add_argument("--exp-dir", type=Path, default=EXP_DIR)
    parser.add_argument(
        "--out-dir", type=Path, default=Path("reports/lens_physics_v4/ensemble")
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=list(V4_SEEDS))
    parser.add_argument(
        "--cnn-seeds", nargs="+", type=int, default=list(CNN_SEEDS)
    )
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    summary_rows: list[dict[str, Any]] = []
    validation_frames: list[pd.DataFrame] = []
    selected_weight_rows: list[dict[str, Any]] = []
    gate_rows: list[dict[str, Any]] = []
    delta_rows: list[dict[str, Any]] = []
    bootstrap_jobs: list[dict[str, Any]] = []
    selected_by_setting: dict[str, str] = {}
    paths_used: list[Path] = []

    for setting in SETTINGS:
        val_meta, val_ranks, val_paths = load_feature_split_ranks(
            args.exp_dir, setting, FEATURE_SETS_V4, tuple(args.seeds), "val"
        )
        test_meta, test_ranks, test_paths = load_feature_split_ranks(
            args.exp_dir, setting, FEATURE_SETS_V4, tuple(args.seeds), "test"
        )
        paths_used.extend(val_paths)
        paths_used.extend(test_paths)
        y_val = val_meta["label"].astype(int).to_numpy()
        y_test = test_meta["label"].astype(int).to_numpy()

        val_candidates = build_feature_candidates(
            val_ranks, FEATURE_SETS_V4, y_for_fit=y_val
        )
        vtable, selected_name = validation_table(setting, val_meta, val_candidates)
        validation_frames.append(vtable)
        selected_by_setting[setting] = selected_name
        selected_weights = val_candidates[selected_name]["weights"]
        for feature_set, weight in sorted(selected_weights.items()):
            selected_weight_rows.append(
                {
                    "setting": setting,
                    "selected_candidate": selected_name,
                    "feature_set": feature_set,
                    "weight": float(weight),
                }
            )

        selected_candidate = make_candidate(
            test_ranks,
            FEATURE_SETS_V4,
            selected_weights,
            val_candidates[selected_name]["kind"],
            int(val_candidates[selected_name]["n_components"]),
        )
        feature_score = selected_candidate["score"]
        feature_var = selected_candidate["var"]
        cnn_score, cnn_var, cnn_paths = load_cnn_ranks(
            setting,
            test_meta["object_id"].astype(str).tolist(),
            y_test,
            tuple(args.cnn_seeds),
        )
        paths_used.extend(cnn_paths)
        fusion_scores = fuse_rank_scores(
            cnn_score, feature_score, cnn_var, feature_var
        )
        w_rel = reliability_cnn_weight(cnn_var, feature_var)
        gate_rows.append(
            {
                "setting": setting,
                "mean_w_cnn": float(w_rel.mean()),
                "median_w_cnn": float(np.median(w_rel)),
                "min_w_cnn": float(w_rel.min()),
                "max_w_cnn": float(w_rel.max()),
                "var_cnn_mean": float(cnn_var.mean()),
                "var_feat_mean": float(feature_var.mean()),
            }
        )
        strata = (
            test_meta["pipeline_code"].astype(str)
            + "_"
            + test_meta["class_code"].astype(str)
        ).to_numpy()

        f_index = {name: i for i, name in enumerate(FEATURE_SETS_V4)}
        single_115_score, _ = summarize_seed_ranks(test_ranks[:, f_index["lens_115"], :])
        single_v4_score, _ = summarize_seed_ranks(test_ranks[:, f_index["lens_v4_83"], :])
        model_scores: dict[str, tuple[np.ndarray, float | None, str]] = {
            f"feature_selected::{selected_name}": (
                feature_score,
                None,
                "feature_selected",
            ),
            "single_lens_115": (single_115_score, None, "reference_single"),
            "single_lens_v4_83": (single_v4_score, None, "reference_single"),
            "cnn_tta_ensemble": (cnn_score, 1.0, "cnn"),
        }
        for name, (score, mean_w) in fusion_scores.items():
            model_scores[name] = (score, mean_w, "fusion")

        for model_name, (score, mean_w, kind) in model_scores.items():
            retrieval = retrieval_metrics_summary(y_test, score)
            row: dict[str, Any] = {
                "setting": setting,
                "model": model_name,
                "kind": kind,
                "n_objects": int(retrieval["n_objects"]),
                "roc_auc": float(retrieval["roc_auc"]),
                "average_precision": float(retrieval["average_precision"]),
                "recall_at_fpr_0p1pct": float(retrieval["recall_at_fpr_0p1pct"]),
                "recall_at_fpr_1pct": float(retrieval["recall_at_fpr_1pct"]),
                "precision_at_top_0p1pct": float(
                    retrieval["precision_at_top_0p1pct"]
                ),
                "precision_at_top_1pct": float(retrieval["precision_at_top_1pct"]),
                "recall_at_top_0p1pct": float(retrieval["recall_at_top_0p1pct"]),
                "recall_at_top_1pct": float(retrieval["recall_at_top_1pct"]),
                "mean_cnn_weight": mean_w,
            }
            if model_name == "reliability_weighted":
                row.update(
                    {
                        "median_cnn_weight": float(np.median(w_rel)),
                        "min_cnn_weight": float(w_rel.min()),
                        "max_cnn_weight": float(w_rel.max()),
                    }
                )
            summary_rows.append(row)
            print(
                f"[ensemble][{setting}][{model_name:42s}] "
                f"AUC={row['roc_auc']:.4f} "
                f"R@1%FPR={row['recall_at_fpr_1pct']:.4f}",
                flush=True,
            )

        if args.n_boot > 0:
            comparisons = [
                (
                    "feature_selected_minus_single_lens_115",
                    feature_score,
                    single_115_score,
                ),
                (
                    "reliability_weighted_minus_feature_selected",
                    fusion_scores["reliability_weighted"][0],
                    feature_score,
                ),
                (
                    "fixed_0.5_minus_feature_selected",
                    fusion_scores["fixed_0.5"][0],
                    feature_score,
                ),
                (
                    "agreement_weighted_minus_feature_selected",
                    fusion_scores["agreement_weighted"][0],
                    feature_score,
                ),
                (
                    "reliability_weighted_minus_fixed_0.5",
                    fusion_scores["reliability_weighted"][0],
                    fusion_scores["fixed_0.5"][0],
                ),
                (
                    "reliability_weighted_minus_agreement_weighted",
                    fusion_scores["reliability_weighted"][0],
                    fusion_scores["agreement_weighted"][0],
                ),
                (
                    "cnn_tta_ensemble_minus_feature_selected",
                    cnn_score,
                    feature_score,
                ),
            ]
            for comp_name, score_a, score_b in comparisons:
                bootstrap_jobs.append(
                    {
                        "setting": setting,
                        "comparison": comp_name,
                        "y": y_test,
                        "score_a": score_a,
                        "score_b": score_b,
                        "strata": strata,
                        "n_boot": args.n_boot,
                    }
                )

    if bootstrap_jobs:
        results = Parallel(n_jobs=args.workers)(
            delayed(_bootstrap_job)(job) for job in bootstrap_jobs
        )
        for job, rows in zip(bootstrap_jobs, results):
            delta_rows.extend(rows)
            auc_row = next(r for r in rows if r["metric"] == "roc_auc")
            print(
                f"[ensemble][{job['setting']}] {job['comparison']} "
                f"dAUC={auc_row['estimate']:+.4f}",
                flush=True,
            )

    summary_df = pd.DataFrame(summary_rows)
    validation_df = pd.concat(validation_frames, ignore_index=True)
    selected_weights_df = pd.DataFrame(selected_weight_rows)
    gate_df = pd.DataFrame(gate_rows)
    delta_df = pd.DataFrame(delta_rows)
    summary_df.to_csv(args.out_dir / "ensemble_summary.csv", index=False)
    validation_df.to_csv(args.out_dir / "validation_candidates.csv", index=False)
    selected_weights_df.to_csv(
        args.out_dir / "selected_feature_weights.csv", index=False
    )
    gate_df.to_csv(args.out_dir / "reliability_gate_summary.csv", index=False)
    delta_df.to_csv(args.out_dir / "paired_deltas.csv", index=False)

    provenance_paths = list(
        dict.fromkeys([*paths_used, ROOT / "data/interim_v3/splits_v3.json"])
    )
    provenance = build_experiment_provenance(
        ROOT,
        script_path=Path(__file__).resolve(),
        source_paths=[
            ROOT / "src/lensed_agn/lens_evaluation.py",
            ROOT / "src/lensed_agn/lens_v4_datasets.py",
            ROOT / "scripts/ensemble_reliability_v4.py",
            ROOT / "scripts/train_lens_v4_features.py",
        ],
        data_paths=provenance_paths,
        config={
            "settings": list(SETTINGS),
            "feature_sets": list(FEATURE_SETS_V4),
            "v4_seeds": args.seeds,
            "cnn_seeds": args.cnn_seeds,
            "equal_groups": {k: list(v) for k, v in EQUAL_GROUPS.items()},
            "bootstrap_seed": 42,
            "n_boot": args.n_boot,
            "bootstrap_workers": args.workers,
            "source_only_selection": (
                "maximize worst pipeline-specific source-validation ROC-AUC; "
                "tie by overall val AUC, fewer components, fewer features, name"
            ),
            "reliability_gate": (
                "w_cnn = var_feat / (var_cnn + var_feat); both-zero -> 0.5; "
                "variances are cross-seed rank variances of each member's blend"
            ),
            "selected_by_setting": selected_by_setting,
        },
        seeds={"v4": args.seeds, "cnn": args.cnn_seeds, "bootstrap": 42},
    )
    results = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "selected_by_setting": selected_by_setting,
        "provenance": provenance,
        "summary": summary_rows,
        "validation_candidates": validation_df.to_dict(orient="records"),
        "selected_feature_weights": selected_weight_rows,
        "reliability_gate": gate_rows,
        "paired_deltas": delta_rows,
    }
    (args.out_dir / "ensemble_results.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    write_report(
        args.out_dir,
        summary_df,
        validation_df,
        delta_df,
        gate_df,
        provenance,
        selected_by_setting,
    )
    print(
        f"[ensemble] finished in {time.perf_counter() - t0:.1f}s -> {args.out_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
