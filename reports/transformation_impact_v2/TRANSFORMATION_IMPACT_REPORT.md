# Phase 9: Transformation Impact & Asymmetric Transfer Report (`raw_v2`)

**Date:** 2026-12-17  
**Dataset:** `data/raw_v2/small_dataset` (`4,000` objects, `56` E1 features)  
**Script:** [`scripts/run_transformation_impact_v2.py`](../../scripts/run_transformation_impact_v2.py)  
**Tests:** [`tests/test_v2_transformation_impact.py`](../../tests/test_v2_transformation_impact.py) (`27 passed` across full `pytest` suite)

---

## 1. Paired Bootstrap Results (`n_boot = 2,000` identical resamples)

Full table: [`paired_bootstrap_results.csv`](../../experiments/transformation_impact_v2/paired_bootstrap_results.csv)

| Setting | Intervention Arm | ROC-AUC (95% CI) | `Δ` AUC vs Original (95% CI) | Statistically Distinguishable from 0? |
|---|---|---|---|---|
| `MIXED` | `original` | 0.9226 (0.9006–0.9408) | `0.0000` | — |
| `MIXED` | `background_subtraction_only` | 0.9195 (0.8973–0.9381) | `-0.0032` (`-0.0143` to `+0.0078`) | **No** |
| `MIXED` | `background_subtraction_plus_noise_normalization` | 0.9125 (0.8881–0.9331) | `-0.0101` (`-0.0252` to `+0.0044`) | **No** |
| `D1_TO_D2` | `original` | 0.7017 (0.6432–0.7563) | `0.0000` | — |
| `D1_TO_D2` | `background_subtraction_only` | 0.6934 (0.6329–0.7493) | `-0.0084` (`-0.0527` to `+0.0347`) | **No** |
| `D1_TO_D2` | `background_subtraction_plus_noise_normalization` | 0.6342 (0.5712–0.6957) | **`-0.0676`** (`-0.1226` to `-0.0115`) | **Yes (Degrades)** |
| `D2_TO_D1` | `original` | 0.6175 (0.5572–0.6813) | `0.0000` | — |
| `D2_TO_D1` | `background_subtraction_only` | 0.6424 (0.5831–0.7034) | `+0.0249` (`-0.0033` to `+0.0528`) | **No** |
| `D2_TO_D1` | `background_subtraction_plus_noise_normalization` | 0.6742 (0.6135–0.7366) | **`+0.0568`** (`+0.0158` to `+0.1018`) | **Yes (Improves)** |

---

## 2. Answers to the Seven Diagnostic Questions

1. **What does background subtraction actually change?**  
   It removes the per-band `3-sigma` clipped median offset (`bg_noise_distributions.csv`), shifting `{band}_background` toward `0` while leaving `noise_mad`, `peak_snr`, `ellipticity`, and `radial_rms` largely unchanged. Its effect on `MIXED`, `D1_TO_D2`, and `D2_TO_D1` AUC is not statistically distinguishable from zero.
2. **What does noise normalisation actually change?**  
   It divides every pixel by the `3-sigma` clipped `std`, rescaling `{band}_noise_mad` toward `1.0` and compressing raw-unit intensity features (`positive_sum`, `central_aperture_r2`, `central_aperture_r5`) into SNR-like units (`feature_transformation_impact.csv`).
3. **Which features are most affected?**  
   `{band}_background` (under Arm B) and `{band}_noise_mad`, `{band}_positive_sum`, `{band}_central_aperture_r2`, `{band}_central_aperture_r5` (under Arm C).
4. **Why might transfer behave asymmetrically?**  
   In `D1` (SLSim), `D1_L` has much higher raw-unit `positive_sum` and `central_aperture` than `D1_N`, whereas `D2` (SIMCT) has ~2x–3x lower raw intensities. Dividing by `3-sigma` noise removes `D1`'s raw-scale advantage when transferring `D1 -> D2` (`-0.0676` AUC), while bringing `D2`-trained models onto a common SNR-like scale when transferring `D2 -> D1` (`+0.0568` AUC).
5. **Are observed AUC changes statistically distinguishable from zero?**  
   Yes, **only** for `background_subtraction_plus_noise_normalization` in cross-pipeline transfer: `-0.0676` (`D1_TO_D2`) and `+0.0568` (`D2_TO_D1`).
6. **What evidence supports or contradicts preservation of lensing information?**  
   Visual audit (`experiments/transformation_impact_v2/visual_audit/visual_audit_*.png`) and `MIXED` AUC (`0.9125` vs `0.9226`, `Δ = -0.0101`, not significant) show that lensing morphology and `MIXED` discriminability are preserved.
7. **What remains unknown?**  
   Whether feature-level domain alignment (e.g., CORAL) or multi-domain training/augmentation can improve `D2_TO_D1` without hurting `D1_TO_D2`.
