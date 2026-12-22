"""Audit whether numeric simulation IDs pair related cutouts in raw_v3.

The manifest contains 199,996 objects but only 100,000 distinct 8-digit
numeric IDs.  Within one pipeline every ID appears exactly twice, once as a
lens (``L``) and once as a non-lens (``N``); ``D2`` IDs are offset by
``2,000,000`` from ``D1`` IDs.  ``leakage_group_id`` is currently the object ID,
so this audit asks whether same-ID objects are related samples (shared field,
shared seed, or shared cutout) that should be grouped in splits - or merely
independent indexing.

Evidence collected per pair:

- Pearson correlation of the ``g``-band image, globally and in the outer region
  (``r >= 12 px``), where a shared background/field would dominate;
- absolute difference of the outer-annulus background level;
- distance between the brightest pixels;
- RA/DEC from the FITS headers and their sky separation (arcsec);
- equality of header keys that could encode simulation provenance.

Same-ID pairs are compared with random pairs using Mann-Whitney U tests.  A
nearest-neighbour duplicate search over a larger sample detects whether any two
objects are near-identical images with different IDs.  Contact sheets show
representative pairs.  Machine-readable results go to
``reports/leakage_audit_v3/``; the interpretation is written separately in
``LEAKAGE_AUDIT_REPORT.md``.

The original raw data is read-only and is never modified.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sys
import time
from typing import Any

import matplotlib

matplotlib.use("Agg")
from astropy.io import fits
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
from scipy.stats import mannwhitneyu

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from lensed_agn.fits_io import read_image_fast  # noqa: E402
from lensed_agn.provenance import build_experiment_provenance  # noqa: E402

SEED = 42
N_PAIRS = 150
N_DUP_SAMPLE = 800
OUTER_RADIUS = 12.0
D2_ID_OFFSET = 2_000_000  # D2 numeric IDs start 2,000,000 above D1 IDs
OBJECT_ID_PATTERN = re.compile(r"^(D[12])_([LN])(\d{8})$")
HEADER_KEYS_OF_INTEREST: tuple[str, ...] = ("RA_OBJ", "DEC_OBJ", "BAND")
RELATIONSHIPS: tuple[str, ...] = (
    "d1_lens_nonlens",
    "d2_lens_nonlens",
    "cross_d1_d2_same_index",
    "random_d1",
    "random_d2",
    "random_cross",
)
SAME_ID_RELATIONSHIPS: tuple[str, ...] = (
    "d1_lens_nonlens",
    "d2_lens_nonlens",
    "cross_d1_d2_same_index",
)
METRIC_COLUMNS: tuple[str, ...] = (
    "pearson_all",
    "pearson_outer",
    "background_absdiff",
    "peak_distance_px",
    "sky_separation_arcsec",
)


def parse_object_id(object_id: str) -> dict[str, Any]:
    """Split ``D1_L00000000`` into pipeline, class, and integer simulation ID."""
    match = OBJECT_ID_PATTERN.match(str(object_id))
    if match is None:
        raise ValueError(f"Unrecognised object_id: {object_id!r}")
    pipeline, class_code, numeric = match.groups()
    return {
        "pipeline": pipeline,
        "class_code": class_code,
        "numeric_id": int(numeric),
        "cutout_index": int(numeric) - (D2_ID_OFFSET if pipeline == "D2" else 0),
    }


def outer_region_mask(height: int, width: int, radius: float = OUTER_RADIUS) -> np.ndarray:
    """Boolean mask of pixels at least ``radius`` from the cutout centre."""
    yy, xx = np.mgrid[0:height, 0:width]
    yc, xc = (height - 1) / 2.0, (width - 1) / 2.0
    return np.hypot(yy - yc, xx - xc) >= radius


def pair_metrics(
    image_a: np.ndarray, image_b: np.ndarray, header_a: Any, header_b: Any
) -> dict[str, float]:
    """Compute similarity and coordinate metrics for one pair of g-band images.

    Args:
        image_a: First 2-D image.
        image_b: Second 2-D image with the same shape.
        header_a: FITS header of the first image.
        header_b: FITS header of the second image.

    Returns:
        Dictionary with global/outer Pearson correlations, background
        difference, brightest-pixel distance, and sky separation.
    """
    if image_a.shape != image_b.shape:
        raise ValueError("Pair images must have the same shape")
    finite = np.isfinite(image_a) & np.isfinite(image_b)
    if not finite.all():
        raise ValueError("Pair images contain non-finite pixels")
    outer = outer_region_mask(*image_a.shape)

    def _corr(mask: np.ndarray) -> float:
        x, y = image_a[mask], image_b[mask]
        if x.std() == 0 or y.std() == 0:
            return float("nan")
        return float(np.corrcoef(x, y)[0, 1])

    background_a = float(np.median(image_a[outer]))
    background_b = float(np.median(image_b[outer]))
    peak_a = np.unravel_index(np.argmax(image_a), image_a.shape)
    peak_b = np.unravel_index(np.argmax(image_b), image_b.shape)

    ra_a, dec_a = header_a.get("RA_OBJ"), header_a.get("DEC_OBJ")
    ra_b, dec_b = header_b.get("RA_OBJ"), header_b.get("DEC_OBJ")
    if None in (ra_a, dec_a, ra_b, dec_b):
        separation = float("nan")
    else:
        mean_dec = np.radians((float(dec_a) + float(dec_b)) / 2.0)
        dra = (float(ra_a) - float(ra_b)) * np.cos(mean_dec) * 3600.0
        ddec = (float(dec_a) - float(dec_b)) * 3600.0
        separation = float(np.hypot(dra, ddec))

    return {
        "pearson_all": _corr(np.ones_like(finite)),
        "pearson_outer": _corr(outer),
        "background_absdiff": abs(background_a - background_b),
        "peak_distance_px": float(np.hypot(peak_a[0] - peak_b[0], peak_a[1] - peak_b[1])),
        "sky_separation_arcsec": separation,
    }


def header_comparison(header_a: Any, header_b: Any) -> dict[str, Any]:
    """Compare selected FITS header keys between two images."""
    out: dict[str, Any] = {}
    for key in HEADER_KEYS_OF_INTEREST:
        va, vb = header_a.get(key), header_b.get(key)
        out[f"header_{key}_equal"] = bool(va == vb)
        out[f"header_{key}_a"] = va
        out[f"header_{key}_b"] = vb
    return out


def build_pair_table(
    manifest: pd.DataFrame, rng: np.random.Generator, n_pairs: int
) -> pd.DataFrame:
    """Sample pairs for every relationship and compute their metrics."""
    complete = manifest[manifest["is_complete_5band"] == True]  # noqa: E712
    by_id = complete.set_index("object_id")
    parsed = {oid: parse_object_id(oid) for oid in by_id.index}

    d1_ids = sorted({p["numeric_id"] for oid, p in parsed.items() if p["pipeline"] == "D1"})
    d2_ids = sorted({p["numeric_id"] for oid, p in parsed.items() if p["pipeline"] == "D2"})

    def _pick(pool: list[int], n: int) -> list[int]:
        return rng.choice(pool, size=min(n, len(pool)), replace=False).tolist()

    sampled_d1 = _pick(d1_ids, n_pairs)
    sampled_d2 = _pick(d2_ids, n_pairs)

    def _exists(oid: str) -> bool:
        return oid in by_id.index

    pairs: list[tuple[str, str, str]] = []
    for numeric in sampled_d1:
        a, b = f"D1_L{numeric:08d}", f"D1_N{numeric:08d}"
        if _exists(a) and _exists(b):
            pairs.append(("d1_lens_nonlens", a, b))
    for numeric in sampled_d2:
        a, b = f"D2_L{numeric:08d}", f"D2_N{numeric:08d}"
        if _exists(a) and _exists(b):
            pairs.append(("d2_lens_nonlens", a, b))
    for numeric in sampled_d1:
        a, b = f"D1_L{numeric:08d}", f"D2_L{numeric + D2_ID_OFFSET:08d}"
        if _exists(a) and _exists(b):
            pairs.append(("cross_d1_d2_same_index", a, b))
    for i, numeric in enumerate(sampled_d1):
        a, b = f"D1_L{numeric:08d}", f"D1_L{sampled_d1[(i + 17) % len(sampled_d1)]:08d}"
        if a != b and _exists(a) and _exists(b):
            pairs.append(("random_d1", a, b))
    for i, numeric in enumerate(sampled_d2):
        a, b = f"D2_L{numeric:08d}", f"D2_L{sampled_d2[(i + 17) % len(sampled_d2)]:08d}"
        if a != b and _exists(a) and _exists(b):
            pairs.append(("random_d2", a, b))
    for i, numeric in enumerate(sampled_d1):
        a, b = f"D1_L{numeric:08d}", f"D2_L{sampled_d2[(i + 17) % len(sampled_d2)]:08d}"
        if _exists(a) and _exists(b):
            pairs.append(("random_cross", a, b))

    rows: list[dict[str, Any]] = []
    for relationship, a, b in pairs:
        image_a = read_image_fast(by_id.loc[a, "path_g"])
        image_b = read_image_fast(by_id.loc[b, "path_g"])
        header_a = fits.getheader(by_id.loc[a, "path_g"])
        header_b = fits.getheader(by_id.loc[b, "path_g"])
        row: dict[str, Any] = {"relationship": relationship, "object_a": a, "object_b": b}
        row.update(pair_metrics(image_a, image_b, header_a, header_b))
        row.update(header_comparison(header_a, header_b))
        rows.append(row)
    return pd.DataFrame(rows)


def summarize_relationships(pair_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate pair metrics per relationship and test same-ID vs random."""
    rows: list[dict[str, Any]] = []
    for relationship, group in pair_df.groupby("relationship"):
        row: dict[str, Any] = {"relationship": relationship, "n_pairs": int(len(group))}
        for metric in METRIC_COLUMNS:
            values = group[metric].dropna()
            row[f"{metric}_median"] = round(float(values.median()), 4) if len(values) else float("nan")
            row[f"{metric}_p10"] = round(float(values.quantile(0.1)), 4) if len(values) else float("nan")
            row[f"{metric}_p90"] = round(float(values.quantile(0.9)), 4) if len(values) else float("nan")
        rows.append(row)
    summary = pd.DataFrame(rows)

    # Mann-Whitney: each same-ID relationship against its matching random control.
    controls = {
        "d1_lens_nonlens": "random_d1",
        "d2_lens_nonlens": "random_d2",
        "cross_d1_d2_same_index": "random_cross",
    }
    tests: list[dict[str, Any]] = []
    for same, control in controls.items():
        for metric in METRIC_COLUMNS:
            a = pair_df[pair_df.relationship == same][metric].dropna()
            b = pair_df[pair_df.relationship == control][metric].dropna()
            if len(a) < 3 or len(b) < 3:
                continue
            stat = mannwhitneyu(a, b, alternative="two-sided")
            tests.append(
                {
                    "relationship": same,
                    "control": control,
                    "metric": metric,
                    "median_same": round(float(a.median()), 4),
                    "median_control": round(float(b.median()), 4),
                    "p_value": round(float(stat.pvalue), 5),
                }
            )
    summary.attrs["tests"] = tests
    return summary


def nearest_neighbour_duplicates(
    manifest: pd.DataFrame, rng: np.random.Generator, n_sample: int
) -> pd.DataFrame:
    """Find each sampled object's most similar other image to detect duplicates.

    Images are mean-centred and L2-normalised, so the matrix product is the
    Pearson correlation.  A near-duplicate would appear as a maximum
    correlation close to 1 with a *different* object ID.
    """
    complete = manifest[manifest["is_complete_5band"] == True]  # noqa: E712
    sample = complete.sample(n=min(n_sample, len(complete)), random_state=int(rng.integers(1 << 31)))
    images = np.stack([read_image_fast(p) for p in sample["path_g"]]).astype(np.float64)
    flat = images.reshape(len(images), -1)
    flat -= flat.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(flat, axis=1, keepdims=True)
    flat /= np.maximum(norms, 1e-12)
    corr = flat @ flat.T
    np.fill_diagonal(corr, -np.inf)
    best = corr.argmax(axis=1)
    rows = []
    for i, oid in enumerate(sample["object_id"]):
        j = int(best[i])
        rows.append(
            {
                "object_id": oid,
                "nearest_object_id": sample["object_id"].iloc[j],
                "max_correlation": round(float(corr[i, j]), 4),
                "same_numeric_id": parse_object_id(oid)["numeric_id"]
                == parse_object_id(sample["object_id"].iloc[j])["numeric_id"],
            }
        )
    return pd.DataFrame(rows)


def duplicate_relationship_audit(
    manifest: pd.DataFrame,
    splits: dict[str, Any],
    rng: np.random.Generator,
    n_sample: int = N_DUP_SAMPLE,
    threshold: float = 0.99,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Find near-duplicate image pairs in a sample and check split co-membership.

    Two objects are "near-duplicate" when their mean-centred, L2-normalised
    ``g``-band images have Pearson correlation above ``threshold``.  For every
    such pair the high-pass correlation is also computed: a shared smooth
    galaxy profile alone gives a high raw correlation, but only a shared scene
    (or shared noise realisation) keeps the correlation after removing scales
    larger than a few pixels.

    Args:
        manifest: Object-level manifest.
        splits: Parsed ``splits_v3.json`` (or grouped variant).
        rng: Seeded generator for the sample.
        n_sample: Number of complete objects to compare.
        threshold: Raw-correlation threshold for candidate pairs.

    Returns:
        Tuple of (pair table, summary dictionary with split-contamination
        counts and a crude extrapolation of the pair rate).
    """
    complete = manifest[manifest["is_complete_5band"] == True]  # noqa: E712
    sample = complete.sample(
        n=min(n_sample, len(complete)), random_state=int(rng.integers(1 << 31))
    ).reset_index(drop=True)
    images = np.stack([read_image_fast(p) for p in sample["path_g"]]).astype(np.float64)
    high_pass = images - np.stack([gaussian_filter(img, 2.0) for img in images])

    def _normalise(matrix: np.ndarray) -> np.ndarray:
        flat = matrix.reshape(len(matrix), -1)
        flat = flat - flat.mean(axis=1, keepdims=True)
        return flat / np.maximum(np.linalg.norm(flat, axis=1, keepdims=True), 1e-12)

    corr = _normalise(images) @ _normalise(images).T
    corr_hp = _normalise(high_pass) @ _normalise(high_pass).T
    upper = np.triu_indices(len(sample), k=1)
    mask = corr[upper] >= threshold
    pair_rows: list[dict[str, Any]] = []
    for i, j in zip(upper[0][mask], upper[1][mask]):
        a, b = sample["object_id"].iloc[i], sample["object_id"].iloc[j]
        row: dict[str, Any] = {
            "object_a": a,
            "object_b": b,
            "pipeline_a": sample["pipeline_code"].iloc[i],
            "pipeline_b": sample["pipeline_code"].iloc[j],
            "class_a": sample["class_code"].iloc[i],
            "class_b": sample["class_code"].iloc[j],
            "corr": round(float(corr[i, j]), 4),
            "corr_high_pass": round(float(corr_hp[i, j]), 4),
            "same_numeric_id": parse_object_id(a)["numeric_id"] == parse_object_id(b)["numeric_id"],
        }
        for setting, cfg in splits["settings"].items():
            partition = {
                oid: part for part in ("train", "val", "test") for oid in cfg[part]
            }
            pa, pb = partition.get(a), partition.get(b)
            row[f"{setting}_partition_a"] = pa
            row[f"{setting}_partition_b"] = pb
            row[f"{setting}_cross_split"] = bool(pa and pb and pa != pb)
        pair_rows.append(row)
    pair_df = pd.DataFrame(pair_rows)

    n = len(sample)
    n_possible = n * (n - 1) / 2
    detected = len(pair_df)
    strict = int((pair_df["corr_high_pass"] > 0.9).sum()) if detected else 0
    cross = {
        setting: int(pair_df[f"{setting}_cross_split"].sum()) if detected else 0
        for setting in splits["settings"]
    }
    cross_strict = {
        setting: int(
            ((pair_df["corr_high_pass"] > 0.9) & pair_df[f"{setting}_cross_split"]).sum()
        )
        if detected
        else 0
        for setting in splits["settings"]
    }
    summary = {
        "n_sample": int(n),
        "threshold": threshold,
        "n_candidate_pairs": int(detected),
        "fraction_objects_with_candidate": round(2 * detected / max(n, 1), 4),
        "n_strict_pairs_highpass_gt_0.9": strict,
        "n_cross_split_pairs": cross,
        "n_cross_split_strict_pairs": cross_strict,
        "pair_rate_extrapolated_to_complete": round(detected / n_possible, 6),
        # Conservative one-partner-per-object model: half the affected objects
        # are pairs.  (Multiplying the pair rate by C(N, 2) would instead assume
        # every object could pair with every other, which is not supported.)
        "n_pairs_expected_in_complete_set": int(
            round((2 * detected / max(n, 1)) * len(complete) / 2)
        ),
    }
    return pair_df, summary


def plot_contact_sheet(manifest: pd.DataFrame, pair_df: pd.DataFrame, out_path: Path) -> None:
    """Plot representative pairs as image A, image B, and their difference."""
    by_id = manifest.set_index("object_id")
    chosen: list[tuple[str, str, str]] = []
    for relationship in SAME_ID_RELATIONSHIPS:
        sub = pair_df[pair_df.relationship == relationship].head(2)
        chosen.extend((relationship, a, b) for a, b in zip(sub["object_a"], sub["object_b"]))
    fig, axes = plt.subplots(len(chosen), 3, figsize=(7, 2.3 * len(chosen)), squeeze=False)
    for row, (relationship, a, b) in zip(axes, chosen):
        image_a = read_image_fast(by_id.loc[a, "path_g"])
        image_b = read_image_fast(by_id.loc[b, "path_g"])
        for ax, image, title in zip(
            row, (image_a, image_b, image_a - image_b), (f"{a}", f"{b}", f"difference ({relationship})")
        ):
            # Symmetric colour limits make the two images directly comparable.
            limit = float(np.percentile(np.abs(image), 99.5)) or 1.0
            ax.imshow(image, cmap="gray", vmin=-limit, vmax=limit)
            ax.set_title(title, fontsize=7)
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_audit(
    manifest_path: Path,
    out_dir: Path,
    splits_path: Path = Path("data/interim_v3/splits_v3.json"),
    n_pairs: int = N_PAIRS,
    n_dup_sample: int = N_DUP_SAMPLE,
    seed: int = SEED,
) -> dict[str, Any]:
    """Run the pairing audit and write machine-readable outputs."""
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_parquet(manifest_path)
    splits = json.loads(splits_path.read_text(encoding="utf-8"))
    rng = np.random.default_rng(seed)

    pair_df = build_pair_table(manifest, rng, n_pairs)
    pair_df.to_csv(out_dir / "pair_metrics.csv", index=False)
    summary = summarize_relationships(pair_df)
    tests = summary.attrs.get("tests", [])
    summary.to_csv(out_dir / "relationship_summary.csv", index=False)

    duplicates = nearest_neighbour_duplicates(manifest, rng, n_dup_sample)
    duplicates.to_csv(out_dir / "nearest_neighbour_duplicates.csv", index=False)
    duplicate_pairs, duplicate_summary = duplicate_relationship_audit(
        manifest, splits, rng, n_sample=n_dup_sample
    )
    duplicate_pairs.to_csv(out_dir / "duplicate_pairs.csv", index=False)
    plot_contact_sheet(manifest, pair_df, out_dir / "contact_sheet.png")

    # Structural facts about the numeric-ID scheme.
    parsed = manifest["object_id"].map(parse_object_id)
    numeric_ids = parsed.map(lambda d: d["numeric_id"])
    pipeline = parsed.map(lambda d: d["pipeline"])
    id_counts = numeric_ids.value_counts()
    d1_range = (int(numeric_ids[pipeline == "D1"].min()), int(numeric_ids[pipeline == "D1"].max()))
    d2_range = (int(numeric_ids[pipeline == "D2"].min()), int(numeric_ids[pipeline == "D2"].max()))
    structure = {
        "n_objects": int(len(manifest)),
        "n_numeric_ids": int(numeric_ids.nunique()),
        "id_multiplicity": {str(k): int(v) for k, v in id_counts.value_counts().items()},
        "d1_numeric_id_range": list(d1_range),
        "d2_numeric_id_range": list(d2_range),
        "d2_minus_d1_offset": d2_range[0] - d1_range[0],
        "leakage_group_id_equals_object_id": bool(
            (manifest["leakage_group_id"] == manifest["object_id"]).all()
        ),
    }

    provenance = build_experiment_provenance(
        ROOT,
        script_path=Path(__file__).resolve(),
        source_paths=[ROOT / "scripts/audit_cutout_pairing_v3.py"],
        data_paths=[manifest_path, splits_path],
        config={
            "n_pairs": n_pairs,
            "n_dup_sample": n_dup_sample,
            "outer_radius_px": OUTER_RADIUS,
            "relationships": list(RELATIONSHIPS),
        },
        seeds={"global": seed},
        allow_dirty=True,
    )
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "seed": seed,
        "provenance": provenance,
        "structure": structure,
        "relationship_summary": summary.to_dict(orient="records"),
        "mannwhitney_tests": tests,
        "duplicate_check": {
            "n_sampled": int(len(duplicates)),
            "max_correlation_median": round(float(duplicates["max_correlation"].median()), 4),
            "max_correlation_max": round(float(duplicates["max_correlation"].max()), 4),
            "n_same_numeric_id_nearest": int(duplicates["same_numeric_id"].sum()),
        },
        "duplicate_audit": duplicate_summary,
    }
    (out_dir / "audit_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[audit] Finished in {time.perf_counter() - t0:.1f}s -> {out_dir}")
    return report


def main() -> None:
    """CLI entry point for the cutout-pairing audit."""
    parser = argparse.ArgumentParser(description="Audit numeric-ID pairing in raw_v3.")
    parser.add_argument(
        "--manifest", type=Path, default=Path("data/interim_v3/manifest_v3.parquet")
    )
    parser.add_argument(
        "--splits", type=Path, default=Path("data/interim_v3/splits_v3.json")
    )
    parser.add_argument(
        "--out-dir", type=Path, default=Path("reports/leakage_audit_v3")
    )
    parser.add_argument("--n-pairs", type=int, default=N_PAIRS)
    parser.add_argument("--n-dup-sample", type=int, default=N_DUP_SAMPLE)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    run_audit(
        manifest_path=args.manifest,
        out_dir=args.out_dir,
        splits_path=args.splits,
        n_pairs=args.n_pairs,
        n_dup_sample=args.n_dup_sample,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
