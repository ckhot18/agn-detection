"""Dihedral test-time augmentation (TTA) for the five-band CNN (RQ8/RQ9).

The CNN is the least transferable model and its result is a single seed.  TTA is
the cheap half of the planned robustness work: average the sigmoid outputs over
the eight dihedral transforms of the square cutout (four rotations times a
horizontal flip, which generates the full D4 group).

The per-band arcsinh scale and standardisation are refitted on the training
split exactly as in ``train_cnn_v3.py``.  The untransformed pass is checked
against the saved test predictions before any TTA number is interpreted.

Multi-seed CNN retraining is not included: it needs GPU-hours that this
environment does not provide (CPU-only PyTorch here).

Outputs (``reports/lens_physics_v3/cnn_tta``)::

    cnn_tta_summary.csv
    cnn_tta_paired_deltas.csv
    cnn_tta_results.json
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
from typing import Any

import h5py
import numpy as np
import pandas as pd
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from lensed_agn.cnn_model import CompactFiveBandCNN  # noqa: E402
from lensed_agn.lens_evaluation import (  # noqa: E402
    compute_binary_metrics,
    paired_stratified_bootstrap_delta,
)
from lensed_agn.provenance import build_experiment_provenance  # noqa: E402
from train_cnn_v3 import fit_streaming_stats  # noqa: E402

SEED = 42
SETTINGS: tuple[str, ...] = ("MIXED", "D1_TO_D2", "D2_TO_D1")
CNN_DIR = "experiments/cnn_v3/cnn4"
PREDICTION_TEMPLATE = "experiments/cnn_v3/cnn4/{setting}/seed_{seed}/test_predictions.parquet"
PAIRED_METRICS: tuple[str, ...] = ("roc_auc", "average_precision", "recall_at_fpr_1pct")
DIHEDRAL: tuple[tuple[int, bool], ...] = tuple((k, flip) for k in range(4) for flip in (False, True))


def dihedral_batch(x: torch.Tensor, k_rot: int, flip_h: bool) -> torch.Tensor:
    """Apply one dihedral element to a batched ``(B, 5, H, W)`` tensor."""
    out = torch.rot90(x, k=k_rot, dims=(2, 3))
    if flip_h:
        out = torch.flip(out, dims=(3,))
    return out


def preprocess_batch(
    images: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    arcsinh_scale: np.ndarray | None,
) -> torch.Tensor:
    """Apply the training-fitted arcsinh and per-band standardisation."""
    arr = np.asarray(images, dtype=np.float32)
    if arcsinh_scale is not None:
        arr = np.arcsinh(arr / arcsinh_scale.reshape(1, 5, 1, 1).astype(np.float32))
    arr = (arr - mean.reshape(5, 1, 1).astype(np.float32)) / std.reshape(5, 1, 1).astype(np.float32)
    return torch.from_numpy(arr)


@torch.no_grad()
def predict_plain_and_tta(
    model: nn.Module,
    h5_path: Path,
    indices: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    arcsinh_scale: np.ndarray | None,
    batch_size: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (plain probabilities, dihedral-averaged probabilities)."""
    model.eval()
    plain_parts: list[np.ndarray] = []
    tta_parts: list[np.ndarray] = []
    with h5py.File(h5_path, "r") as hf:
        dataset = hf["images"]
        for start in range(0, len(indices), batch_size):
            idx = np.asarray(indices[start : start + batch_size], dtype=np.int64)
            order = np.argsort(idx)
            images = dataset[idx[order].tolist()].astype(np.float32)
            images = images[np.argsort(order)]
            x = preprocess_batch(images, mean, std, arcsinh_scale)
            total = torch.zeros(len(x))
            for j, (k_rot, flip_h) in enumerate(DIHEDRAL):
                logits = model(dihedral_batch(x, k_rot, flip_h))
                prob = torch.sigmoid(logits)
                if j == 0:
                    plain_parts.append(prob.numpy())
                total += prob
            tta_parts.append((total / len(DIHEDRAL)).numpy())
            if start % (batch_size * 20) == 0:
                print(f"[tta] {start + len(idx)}/{len(indices)} objects", flush=True)
    return np.concatenate(plain_parts), np.concatenate(tta_parts)


def run_tta(
    h5_path: Path,
    manifest_path: Path,
    splits_path: Path,
    out_dir: Path,
    cnn_dir: str = CNN_DIR,
    prediction_template: str = PREDICTION_TEMPLATE,
    n_boot: int = 1000,
    batch_size: int = 256,
    seed: int = SEED,
) -> dict[str, Any]:
    """Evaluate dihedral TTA for every setting against the plain CNN pass."""
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_df = pd.read_parquet(manifest_path)
    manifest_df = manifest_df[manifest_df["is_complete_5band"] == True].set_index("object_id", drop=False)  # noqa: E712
    splits = json.loads(splits_path.read_text(encoding="utf-8"))
    with h5py.File(h5_path, "r") as hf:
        raw_ids = hf["object_id"][:]
    h5_ids = [x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in raw_ids]
    id_to_h5_idx = {oid: idx for idx, oid in enumerate(h5_ids)}

    summary_rows: list[dict[str, Any]] = []
    delta_rows: list[dict[str, Any]] = []
    checks: list[dict[str, Any]] = []
    models: dict[str, str] = {}

    for setting in SETTINGS:
        cfg = splits["settings"][setting]
        tr_idx = np.array([id_to_h5_idx[oid] for oid in cfg["train"]], dtype=np.int64)
        te_ids = cfg["test"]
        te_idx = np.array([id_to_h5_idx[oid] for oid in te_ids], dtype=np.int64)
        te_df = manifest_df.loc[te_ids]
        y_test = te_df["target"].to_numpy(dtype=int)

        mean, std, arcsinh_scale = fit_streaming_stats(h5_path, tr_idx, use_arcsinh=True)
        model = CompactFiveBandCNN()
        ckpt_path = ROOT / cnn_dir / setting / f"seed_{seed}" / "best_model.pt"
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Missing CNN checkpoint: {ckpt_path}")
        models[setting] = str(ckpt_path)
        model.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True))
        model.eval()

        plain, tta = predict_plain_and_tta(
            model, h5_path, te_idx, mean, std, arcsinh_scale, batch_size=batch_size
        )
        saved_path = ROOT / prediction_template.format(setting=setting, seed=seed)
        saved = pd.read_parquet(saved_path).set_index("object_id").loc[te_ids, "prob"].to_numpy()
        checks.append(
            {
                "setting": setting,
                "max_abs_diff_vs_saved": float(np.max(np.abs(plain - saved))),
                "plain_auc": float(compute_binary_metrics(y_test, plain)["roc_auc"]),
                "saved_auc": float(compute_binary_metrics(y_test, saved)["roc_auc"]),
            }
        )
        pd.DataFrame(
            {
                "object_id": te_ids,
                "label": y_test,
                "pipeline_code": te_df["pipeline_code"].to_numpy(),
                "class_code": te_df["class_code"].to_numpy(),
                "prob_plain": plain,
                "prob_dihedral_tta": tta,
            }
        ).to_parquet(out_dir / f"predictions_{setting}.parquet", index=False)
        for name, probs in (("plain", plain), ("dihedral_tta", tta)):
            metrics = compute_binary_metrics(y_test, probs)
            summary_rows.append(
                {
                    "setting": setting,
                    "arm": name,
                    "n_objects": int(len(y_test)),
                    "roc_auc": float(metrics["roc_auc"]),
                    "average_precision": float(metrics["average_precision"]),
                    "recall_at_fpr_1pct": float(metrics["recall_at_fpr_1pct"]),
                }
            )
            print(f"[tta][{setting}][{name:14s}] AUC={metrics['roc_auc']:.4f}", flush=True)
        strata = (te_df["pipeline_code"].astype(str) + "_" + te_df["class_code"].astype(str)).to_numpy()
        result = paired_stratified_bootstrap_delta(
            y_test, tta, plain, strata, n_boot=n_boot, seed=seed, metrics=PAIRED_METRICS
        )
        for metric_name, values in result.items():
            delta_rows.append(
                {
                    "setting": setting,
                    "comparison": "dihedral_tta_minus_plain",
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
    checks_df = pd.DataFrame(checks)
    summary_df.to_csv(out_dir / "cnn_tta_summary.csv", index=False)
    delta_df.to_csv(out_dir / "cnn_tta_paired_deltas.csv", index=False)
    checks_df.to_csv(out_dir / "cnn_tta_reproduction_check.csv", index=False)
    provenance = build_experiment_provenance(
        ROOT,
        script_path=Path(__file__).resolve(),
        source_paths=[
            ROOT / "scripts/evaluate_cnn_tta_v3.py",
            ROOT / "scripts/train_cnn_v3.py",
            ROOT / "src/lensed_agn/cnn_model.py",
            ROOT / "src/lensed_agn/lens_evaluation.py",
        ],
        data_paths=[h5_path, manifest_path, splits_path, *(Path(p) for p in models.values())],
        config={
            "tta": [f"rot{k}_flip{int(flip)}" for k, flip in DIHEDRAL],
            "n_transforms": len(DIHEDRAL),
            "n_boot": n_boot,
            "multi_seed_retraining": "not run (CPU-only environment)",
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
        "reproduction_check": checks,
        "summary": summary_rows,
        "paired_deltas": delta_rows,
    }
    (out_dir / "cnn_tta_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[tta] Finished in {time.perf_counter() - t0:.1f}s -> {out_dir}")
    return report


def main() -> None:
    """CLI entry point for CNN dihedral TTA."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--h5", type=Path, default=Path("data/processed_v3/images_v3.h5"))
    parser.add_argument("--manifest", type=Path, default=Path("data/interim_v3/manifest_v3.parquet"))
    parser.add_argument("--splits", type=Path, default=Path("data/interim_v3/splits_v3.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("reports/lens_physics_v3/cnn_tta"))
    parser.add_argument("--cnn-dir", default=CNN_DIR)
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    run_tta(
        h5_path=args.h5,
        manifest_path=args.manifest,
        splits_path=args.splits,
        out_dir=args.out_dir,
        cnn_dir=args.cnn_dir,
        n_boot=args.n_boot,
        batch_size=args.batch_size,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
