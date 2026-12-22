"""Test-time BatchNorm adaptation (AdaBN) for the five-band CNN under pipeline shift.

The CNN-4 model wins in-distribution but collapses on the other simulation
pipeline (test AUC 0.7103 for ``D1_TO_D2`` and 0.5925 for ``D2_TO_D1``).  AdaBN
is an unsupervised, label-free adaptation: re-estimate the BatchNorm running
statistics on the target images, then predict with the same weights.

Three arms are compared on the target test split of every setting:

- ``source``: the frozen checkpoint as trained;
- ``adabn_target``: BN statistics re-estimated on the **unlabeled target test
  images** (transductive test-time adaptation; no labels are used);
- ``adabn_source``: a control that re-estimates BN statistics on the **source
  validation images** instead.  If target adaptation helps more than this
  control, the gain is specific to the target domain rather than a generic
  effect of refreshing BN statistics.

All preprocessing (arcsinh scale, per-band mean/std) is fit on the training
split, exactly as during CNN training.  Threshold-dependent metrics use the
threshold selected on the source validation split *before* adaptation.

Outputs (``reports/lens_physics_v3/adabn``)::

    adabn_summary.csv
    adabn_paired_deltas.csv
    adabn_results.json
    adabn_auc_comparison.png
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
from typing import Any

import matplotlib

matplotlib.use("Agg")
import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from lensed_agn.cnn_model import CompactFiveBandCNN  # noqa: E402
from lensed_agn.lens_datasets import split_row_indices  # noqa: E402
from lensed_agn.lens_evaluation import (  # noqa: E402
    compute_binary_metrics,
    compute_threshold_metrics,
    paired_stratified_bootstrap_delta,
)
from lensed_agn.provenance import build_experiment_provenance  # noqa: E402
from train_baselines_v2 import select_val_f1_threshold  # noqa: E402
from train_cnn_v3 import (  # noqa: E402
    HDF5FiveBandDataset,
    fit_streaming_stats,
    predict_loader,
    set_seed,
)

SEED = 42
SETTINGS: tuple[str, ...] = ("MIXED", "D1_TO_D2", "D2_TO_D1")
CHECKPOINT_TEMPLATE = "experiments/cnn_v3/cnn4/{setting}/seed_42/best_model.pt"
BATCH_SIZE = 256
PAIRED_METRICS: tuple[str, ...] = ("roc_auc", "average_precision", "recall_at_fpr_1pct")
ARMS: tuple[str, ...] = ("source", "adabn_target", "adabn_source")


def collect_bn_modules(model: nn.Module) -> list[nn.BatchNorm2d]:
    """Return every BatchNorm2d layer in ``model``."""
    return [m for m in model.modules() if isinstance(m, nn.BatchNorm2d)]


def reset_bn_stats(model: nn.Module) -> None:
    """Reset BN running statistics and switch every BN layer to cumulative mode.

    ``momentum=None`` makes PyTorch use a cumulative moving average, so the
    statistics after a full pass equal the statistics of all presented images
    instead of an exponentially weighted recent window.  Other layers keep
    their current mode (the model itself is set to eval by the caller).
    """
    for module in collect_bn_modules(model):
        module.reset_running_stats()
        module.momentum = None
        module.train()


@torch.no_grad()
def adapt_bn_statistics(model: nn.Module, loader: DataLoader, device: torch.device) -> None:
    """AdaBN: re-estimate BatchNorm statistics on a pass over ``loader``.

    Only BatchNorm layers are put in training mode; dropout and every other
    layer stay in evaluation mode.  No labels or gradients are used.

    Args:
        model: CNN whose BN statistics should be adapted.
        loader: Unlabeled (or label-ignoring) image loader.
        device: Torch device for the forward pass.
    """
    model.eval()
    reset_bn_stats(model)
    for x, _ in loader:
        model(x.to(device))
    for module in collect_bn_modules(model):
        module.momentum = 0.1  # restore the default for later use
        module.eval()
    model.eval()


def _strata(frame: pd.DataFrame) -> np.ndarray:
    """Pipeline x class strata for stratified bootstrap resampling."""
    return (frame["pipeline_code"].astype(str) + "_" + frame["class_code"].astype(str)).to_numpy()


def evaluate_arm(
    arm: str,
    setting: str,
    y_test: np.ndarray,
    prob: np.ndarray,
    val_threshold: float,
) -> dict[str, Any]:
    """Collect threshold-free, thresholded, and calibration metrics for one arm."""
    metrics = compute_binary_metrics(y_test, prob)
    threshold_metrics = compute_threshold_metrics(y_test, prob, val_threshold)
    row: dict[str, Any] = {"setting": setting, "arm": arm, "val_f1_threshold": val_threshold}
    for key in (
        "roc_auc",
        "average_precision",
        "recall_at_fpr_1pct",
        "recall_at_fpr_0p1pct",
        "precision_at_recall_90pct",
        "brier",
        "log_loss",
        "ece_10bins",
    ):
        row[key] = float(metrics[key])
    for key in ("precision", "recall", "f1", "balanced_accuracy"):
        row[f"at_val_th_{key}"] = float(threshold_metrics[key])
    return row


def plot_comparison(summary_df: pd.DataFrame, out_path: Path) -> None:
    """Bar chart of target-test AUC per setting and adaptation arm."""
    settings = list(dict.fromkeys(summary_df["setting"]))
    colors = {"source": "#4C72B0", "adabn_target": "#55A868", "adabn_source": "#DD8452"}
    width = 0.26
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i, arm in enumerate(ARMS):
        values = [summary_df[(summary_df.setting == s) & (summary_df.arm == arm)]["roc_auc"].iloc[0] for s in settings]
        positions = np.arange(len(settings)) + (i - 1) * width
        ax.bar(positions, values, width=width, label=arm, color=colors[arm])
        for pos, value in zip(positions, values):
            ax.text(pos, value + 0.005, f"{value:.3f}", ha="center", fontsize=7)
    ax.set_xticks(np.arange(len(settings)), settings)
    ax.set_ylabel("Target test ROC-AUC")
    ax.set_ylim(0.0, 1.05)
    ax.set_title("AdaBN test-time adaptation of CNN-4 (raw_v3)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_adabn(
    h5_path: Path,
    manifest_path: Path,
    splits_path: Path,
    out_dir: Path,
    checkpoint_template: str = CHECKPOINT_TEMPLATE,
    n_boot: int = 1000,
    seed: int = SEED,
) -> dict[str, Any]:
    """Run source / target-adapted / source-adapted CNN evaluation for all settings."""
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    manifest_df = pd.read_parquet(manifest_path)
    manifest_df = manifest_df[manifest_df["is_complete_5band"] == True].set_index("object_id", drop=False)  # noqa: E712
    splits = json.loads(splits_path.read_text(encoding="utf-8"))

    summary_rows: list[dict[str, Any]] = []
    delta_rows: list[dict[str, Any]] = []
    checkpoints: dict[str, str] = {}

    for setting in SETTINGS:
        checkpoint = ROOT / checkpoint_template.format(setting=setting)
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Missing CNN checkpoint: {checkpoint}")
        checkpoints[setting] = str(checkpoint)
        cfg = splits["settings"][setting]
        # Complete-object splits are a subset of the full lens-table rows; the
        # manifest is the canonical complete-object table here.
        tr_idx_all = split_row_indices(manifest_df, cfg["train"])
        va_idx_all = split_row_indices(manifest_df, cfg["val"])
        te_idx_all = split_row_indices(manifest_df, cfg["test"])
        te_df = manifest_df.iloc[te_idx_all]

        with h5py.File(h5_path, "r") as hf:
            raw_ids = hf["object_id"][:]
        h5_ids = [x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in raw_ids]
        id_to_h5_idx = {oid: idx for idx, oid in enumerate(h5_ids)}
        tr_idx = np.array([id_to_h5_idx[oid] for oid in cfg["train"]], dtype=np.int64)
        va_idx = np.array([id_to_h5_idx[oid] for oid in cfg["val"]], dtype=np.int64)
        te_idx = np.array([id_to_h5_idx[oid] for oid in cfg["test"]], dtype=np.int64)

        mean, std, arcsinh_scale = fit_streaming_stats(h5_path, tr_idx, use_arcsinh=True)
        y_val = manifest_df.iloc[va_idx_all]["target"].to_numpy(dtype=int)
        y_test = te_df["target"].to_numpy(dtype=int)
        va_ds = HDF5FiveBandDataset(h5_path, va_idx, y_val, mean, std, arcsinh_scale)
        te_ds = HDF5FiveBandDataset(h5_path, te_idx, y_test, mean, std, arcsinh_scale)
        va_loader = DataLoader(va_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
        te_loader = DataLoader(te_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

        model = CompactFiveBandCNN().to(device)
        model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
        val_probs, _ = predict_loader(model, va_loader, device)
        val_threshold = select_val_f1_threshold(y_val, val_probs)

        source_probs, _ = predict_loader(model, te_loader, device)
        arms: dict[str, np.ndarray] = {"source": source_probs}

        adapt_bn_statistics(model, te_loader, device)
        arms["adabn_target"] = predict_loader(model, te_loader, device)[0]

        # Control: refresh BN statistics on source validation images instead.
        model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
        adapt_bn_statistics(model, va_loader, device)
        arms["adabn_source"] = predict_loader(model, te_loader, device)[0]

        for arm in ARMS:
            summary_rows.append(evaluate_arm(arm, setting, y_test, arms[arm], val_threshold))
            print(
                f"[adabn][{setting}][{arm:11s}] AUC={summary_rows[-1]['roc_auc']:.4f} "
                f"AP={summary_rows[-1]['average_precision']:.4f} "
                f"R@1%={summary_rows[-1]['recall_at_fpr_1pct']:.4f}",
                flush=True,
            )

        strata = _strata(te_df)
        for name, prob_a, prob_b in (
            ("adabn_target_minus_source", arms["adabn_target"], arms["source"]),
            ("adabn_target_minus_adabn_source", arms["adabn_target"], arms["adabn_source"]),
        ):
            result = paired_stratified_bootstrap_delta(
                y_test, prob_a, prob_b, strata, n_boot=n_boot, seed=seed, metrics=PAIRED_METRICS
            )
            for metric_name, values in result.items():
                delta_rows.append(
                    {
                        "setting": setting,
                        "comparison": name,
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
    summary_df.to_csv(out_dir / "adabn_summary.csv", index=False)
    delta_df.to_csv(out_dir / "adabn_paired_deltas.csv", index=False)
    plot_comparison(summary_df, out_dir / "adabn_auc_comparison.png")

    provenance = build_experiment_provenance(
        ROOT,
        script_path=Path(__file__).resolve(),
        source_paths=[
            ROOT / "scripts/adapt_cnn_v3.py",
            ROOT / "scripts/train_cnn_v3.py",
            ROOT / "src/lensed_agn/cnn_model.py",
        ],
        data_paths=[h5_path, manifest_path, splits_path, *(Path(p) for p in checkpoints.values())],
        config={
            "method": "AdaBN",
            "arms": list(ARMS),
            "batch_size": BATCH_SIZE,
            "n_boot": n_boot,
            "target_adaptation_uses_labels": False,
        },
        seeds={"global": seed},
        allow_dirty=True,
    )
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "device": str(device),
        "seed": seed,
        "n_boot": n_boot,
        "checkpoints": checkpoints,
        "provenance": provenance,
        "summary": summary_rows,
        "paired_deltas": delta_rows,
    }
    (out_dir / "adabn_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[adabn] Finished in {time.perf_counter() - t0:.1f}s -> {out_dir}")
    return report


def main() -> None:
    """CLI entry point for AdaBN test-time adaptation."""
    parser = argparse.ArgumentParser(description="AdaBN test-time adaptation of CNN-4.")
    parser.add_argument("--h5", type=Path, default=Path("data/processed_v3/images_v3.h5"))
    parser.add_argument("--manifest", type=Path, default=Path("data/interim_v3/manifest_v3.parquet"))
    parser.add_argument("--splits", type=Path, default=Path("data/interim_v3/splits_v3.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("reports/lens_physics_v3/adabn"))
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    run_adabn(
        h5_path=args.h5,
        manifest_path=args.manifest,
        splits_path=args.splits,
        out_dir=args.out_dir,
        n_boot=args.n_boot,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
