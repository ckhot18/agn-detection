# Benchmark Freeze, Leakage, Alignment, and Provenance Audit (`raw_v3`)

**Generated:** 2026-12-26T14:02:21.231431+00:00  
**Audit ID:** `raw_v3_freeze_2026-12-26`  
**Git commit at generation:** `6b6d2aa90c5e99039315f88cb9445ac1161c1ec2` (dirty: `False`)  
**Script:** [`scripts/audit_benchmark_freeze.py`](../../scripts/audit_benchmark_freeze.py) (sha256 `1b4b390f5b26338b03b171db8ba503fb05d0b387b11e2704213142aeb4b6ca4c`)  
**Machine-readable output:** [`benchmark_freeze.json`](benchmark_freeze.json), [`artifact_hashes.csv`](artifact_hashes.csv), [`prediction_inventory.csv`](prediction_inventory.csv)

**Scope.** End-to-end read-only audit of the frozen `raw_v3` benchmark artifacts, splits, feature tables, HDF5 archive, saved prediction files, saved result summaries, and provenance/trust labels. No saved result or frozen split is modified by this audit.

## 1. Freeze verdict

- Checks: **25 PASS**, **2 WARN**, **0 FAIL** (total 27)
- Verdict: Frozen artifacts and saved predictions are internally consistent; known near-duplicate cross-split limitation and UNVERIFIED disclosures remain.
- **Important boundary:** this freezes the current `raw_v3` artifacts and labels evidence honestly; it does not turn post-hoc v4/follow-up results into prospective validation, and the known cross-split near-duplicate similarity limitation remains.

## 2. Dataset and frozen splits

Manifest objects: **199,996** = **119,049** complete five-band + **80,947** incomplete-band. Class/pipeline counts: `{"D1_L": 50000, "D1_N": 50000, "D2_L": 49998, "D2_N": 49998}`. Missing-band count histogram: `{"1": 78, "2": 1566, "3": 14369, "4": 64934, "5": 119049}`.

| Split set | Setting | Train | Val | Test | Lens frac (train/val/test) |
|---|---|---:|---:|---:|---|
| complete | MIXED | 83,333 | 17,857 | 17,859 | 0.5006 / 0.5006 / 0.5006 |
| complete | D1_TO_D2 | 41,796 | 8,956 | 8,902 | 0.5016 / 0.5016 / 0.4997 |
| complete | D2_TO_D1 | 41,537 | 8,901 | 8,957 | 0.4996 / 0.4996 / 0.5016 |
| all | ALL_MIXED | 139,995 | 29,998 | 30,003 | 0.5000 / 0.5000 / 0.5000 |
| all | ALL_D1_TO_D2 | 69,999 | 14,999 | 15,001 | 0.5000 / 0.5000 / 0.5000 |
| all | ALL_D2_TO_D1 | 69,996 | 14,999 | 15,002 | 0.5000 / 0.5000 / 0.5000 |

**Transfer split construction (verified against `MIXED`):** `D1_TO_D2` train+val are the `D1` subset of the `MIXED` train/val partitions (source-only) and `D1_TO_D2` test is the `D2` subset of `MIXED` test (target-only); `D2_TO_D1` mirrors this with `D1`/`D2` swapped. No target-pipeline object appears in a transfer train/val split and no source-pipeline object appears in its transfer test split. Lens fractions stay near 0.5 within each pipeline/class stratum.

## 3. Leakage and provenance findings

- **Numeric-ID pairing:** 199,996 objects, 100,000 distinct numeric IDs, 100,000 pipeline-local numeric groups; D1 range `0..49999`, D2 range `2000000..2049999` (offset 2,000,000). Groups containing both L and N variants: **99,996**; singleton groups: **4** (D2 has 49,998 L and 49,998 N, so 2 IDs are L-only and 2 N-only: `D2_2019282, D2_2022686, D2_2032620, D2_2035003`).
- **Same numeric-ID cross-split counts:** the two `L`/`N` variants of an ID can fall in different partitions because splits are object-level. The prior cutout-pairing audit measured coordinates and pixel similarity of same-ID pairs against random controls and found no measurable relationship (see [`reports/leakage_audit_v3/LEAKAGE_AUDIT_REPORT.md`](../leakage_audit_v3/LEAKAGE_AUDIT_REPORT.md)); the counts below are structural, not evidence of image leakage.

| Setting | Numeric groups in split | Both variants present | Groups spanning splits | Objects in spanning groups | Test objects |
|---|---:|---:|---:|---:|---:|
| MIXED | 83,690 | 35,359 | 16,344 | 32,688 | 9,026 |
| D1_TO_D2 | 46,439 | 13,215 | 3,719 | 7,438 | 0 |
| D2_TO_D1 | 46,277 | 13,118 | 3,599 | 7,198 | 0 |

In the transfer settings (`D1_TO_D2`, `D2_TO_D1`) same-ID variants can only cross the train/val boundary within the source pipeline (the D1 and D2 numeric ranges are disjoint), so test cross-split counts are 0. This is a structural train-vs-val pairing only; the prior pairing audit found no coordinates/pixel/background/peak relationship for same-ID pairs. The all-object split counts are recorded in `benchmark_freeze.json`.

- **Near-duplicate continuum (known limitation):** full g-band scan found 267,209 strict pairs (raw corr >= 0.99, high-pass corr >= 0.9), involving 13,305 complete objects (11.2%) in 860 connected components; largest component 10,361 objects; 133 cross-pipeline groups, 152 cross-class groups. No non-arbitrary grouping threshold exists; object-level splits are retained.

| Setting | Duplicate groups in split | Cross-split groups | Objects in cross-split groups | Test objects in cross-split groups | Fraction of test objects |
|---|---:|---:|---:|---:|---:|
| MIXED | 860 | 498 | 12,438 | 1,942 | 0.9888 |
| D1_TO_D2 | 810 | 269 | 9,835 | 65 | 0.7647 |
| D2_TO_D1 | 411 | 58 | 1,931 | 1,587 | 0.8446 |

- **Bounded sensitivity:** the existing leakage-cleaned sensitivity run lowers frozen AUC by only `0.0037/0.0021/0.0101` MIXED/`D1_TO_D2`/`D2_TO_D1`, while removed objects score `0.92-0.999` ([`reports/leakage_sensitivity_v3/REPORT.md`](../leakage_sensitivity_v3/REPORT.md)). This bounds but does not eliminate the limitation.

### 3.1 Exact raw-byte HDF5 scan

All 119,049 complete objects x 5 bands in `images_v3.h5` were hashed as raw float32 bytes (blake2b-128 over raw float32 little-endian bytes; object hash over concatenated band digests). Non-finite image values: `0`.

- All-band exact duplicate groups: **0** (objects: 0, max group size 1).
- Objects sharing at least one exact band with another object: **0**.
- Same numeric-ID pairs sharing all-band exact bytes: **0**; sharing any band exact bytes: **0**.

| Setting | All-band exact duplicate groups | All-band exact cross-split groups | Cross-split test objects | Any-band duplicate objects | Any-band crossing splits |
|---|---:|---:|---:|---:|---:|
| MIXED | 0 | 0 | 0 | 0 | 0 |
| D1_TO_D2 | 0 | 0 | 0 | 0 | 0 |
| D2_TO_D1 | 0 | 0 | 0 | 0 | 0 |

## 4. Feature alignment and schema checks

| Feature table | Rows | Features | Schema exact | IDs exact | Metadata aligned | NaN feature cells |
|---|---:|---:|---|---|---|---:|
| `e1_features_v3` | 119,049 | 56 | True | True | True | 0 |
| `lens_features_v3` | 119,049 | 115 | True | True | True | 0 |
| `lens_features_v4` | 119,049 | 83 | True | True | True | 0 |
| `lens_features_v4_incomplete` | 80,947 | 83 | True | True | True | 1,326 |
| `lens_features_v4_all` | 199,996 | 83 | True | True | True | 1,326 |
| `lens_verifier_v4` | 119,049 | 13 | True | True | True | 449,137 |

HDF5/feature order checks: `{"h5_equals_v4_order": true, "h5_equals_v3_order": true, "v3_equals_v4_order": true, "h5_equals_manifest_complete_order": true}`.

`lens_features_v4_all` vs complete+incomplete concatenation: `{"index_aligned": true, "nan_mismatch": 0, "max_abs_diff": 0.0}`.

Schema hashes: `{"v4_feature_schema_hash_saved": "90b0f7a400fba392afc9bd109751cb509a3348414f0db12ba6ec3e8668ce6e5e", "v4_feature_schema_hash_code": "90b0f7a400fba392afc9bd109751cb509a3348414f0db12ba6ec3e8668ce6e5e", "v3_lens_schema_hash_saved": "d7d432096150bf069d19a8ee9b87514e5aceb8bf897636e816cc694984b695ba", "v3_lens_schema_hash_code": "d7d432096150bf069d19a8ee9b87514e5aceb8bf897636e816cc694984b695ba", "v3_e1_schema_hash_saved": "8f3d5ddd83aa268fcd618fdf8dc6031b78ea7a5d106bd1b7b84e0d2a1d078702", "v3_e1_schema_hash_code": "8f3d5ddd83aa268fcd618fdf8dc6031b78ea7a5d106bd1b7b84e0d2a1d078702"}`.

Recorded provenance data-hash checks: 4 files checked, mismatches: `0`.

## 5. Saved prediction and result alignment

- Prediction files: **870** files, **10,891,988** rows, **181.0 MB**; valid: **870**, invalid: **0**, unrecognized: **0**.

| Family | Files | Rows | Valid | Invalid |
|---|---:|---:|---:|---:|
| `baseline_v3` | 12 | 142,872 | 12 | 0 |
| `cnn_v3` | 12 | 142,872 | 12 | 0 |
| `lens_incomplete_v3` | 6 | 120,012 | 6 | 0 |
| `lens_v3` | 63 | 750,078 | 63 | 0 |
| `lens_v4` | 600 | 7,143,200 | 600 | 0 |
| `lens_v4_incomplete` | 60 | 1,200,020 | 60 | 0 |
| `lens_verifier_v4` | 90 | 1,071,480 | 90 | 0 |
| `reports` | 15 | 178,590 | 15 | 0 |
| `self_supervised_v4` | 12 | 142,864 | 12 | 0 |

- Recomputed five-seed means from saved `lens_v4` test predictions for `summary_main.csv`: 18 rows, mismatches: **0**, max |ΔAUC| = 0.00e+00, max |ΔR@1%FPR| = 0.00e+00.

## 6. Check log

| Check | Category | Status | Summary |
|---|---|---|---|
| `manifest::required_columns` | manifest | **PASS** | missing=[] |
| `manifest::unique_ids` | manifest | **PASS** | keys=n_objects,n_unique |
| `manifest::label_band_group_consistency` | manifest | **PASS** | keys=target_equals_L_flag,n_bands_equals_bitcount,complete_equals_n5,missing_bands_matches_mask |
| `manifest::dataset_version` | manifest | **PASS** | keys=raw_v3 |
| `manifest::file_audit_coverage` | manifest | **PASS** | keys=rows,expected_band_files_from_manifest,unique_object_band_pairs,size_bytes_sum |
| `splits::disjoint_and_complete_coverage` | splits | **PASS** | problems=0 |
| `splits::expected_sizes_and_balance` | splits | **PASS** | keys=size_matches |
| `splits::split_seed_and_ratios` | splits | **PASS** | keys=complete_seed,all_seed,ratios |
| `leakage::near_duplicate_cross_split` | leakage | **WARN** | keys=accepted_pairs,objects_in_groups,n_groups,object_fraction |
| `leakage::same_numeric_id_pairing` | leakage | **WARN** | keys=numeric_pairing,same_id_cross_split,same_id_cross_split_all_objects |
| `feature::e1_features_v3` | feature_alignment | **PASS** | keys=path,rows,n_features,columns_schema_exact |
| `feature::e1_features_v3::finite` | feature_alignment | **PASS** | keys=n_nan_feature_cells,all_nan_columns |
| `feature::lens_features_v3` | feature_alignment | **PASS** | keys=path,rows,n_features,columns_schema_exact |
| `feature::lens_features_v3::finite` | feature_alignment | **PASS** | keys=n_nan_feature_cells,all_nan_columns |
| `feature::lens_features_v4` | feature_alignment | **PASS** | keys=path,rows,n_features,columns_schema_exact |
| `feature::lens_features_v4::finite` | feature_alignment | **PASS** | keys=n_nan_feature_cells,all_nan_columns |
| `feature::lens_features_v4_incomplete` | feature_alignment | **PASS** | keys=path,rows,n_features,columns_schema_exact |
| `feature::lens_features_v4_all` | feature_alignment | **PASS** | keys=path,rows,n_features,columns_schema_exact |
| `feature::lens_verifier_v4` | feature_alignment | **PASS** | keys=path,rows,n_features,columns_schema_exact |
| `alignment::h5_feature_order` | feature_alignment | **PASS** | keys=h5_equals_v4_order,h5_equals_v3_order,v3_equals_v4_order,h5_equals_manifest_complete_order |
| `alignment::v4_all_equals_complete_plus_incomplete` | feature_alignment | **PASS** | keys=index_aligned,nan_mismatch,max_abs_diff |
| `alignment::schema_hashes` | feature_alignment | **PASS** | keys=e1_schema_hash_code,lens_schema_hash_code,v4_schema_hash_code,v4_feature_groups |
| `provenance::schema_hash_match_saved` | provenance | **PASS** | keys=v4_feature_schema_hash_saved,v4_feature_schema_hash_code,v3_lens_schema_hash_saved,v3_lens_schema_hash_code |
| `provenance::recorded_data_hashes` | provenance | **PASS** | keys=checked_files,mismatches |
| `h5::exact_raw_byte_duplicates` | leakage | **PASS** | keys=h5_meta,exact_summary |
| `predictions::all_valid` | prediction_alignment | **PASS** | files=870, invalid=0 |
| `results::v4_main_recomputed_from_predictions` | result_reproducibility | **PASS** | rows=18, mismatches=0 |

Full check details, per-file prediction validation, and artifact hashes are in the JSON/CSV outputs.

## 7. Definitions, seeds, and metrics

- **Dataset:** `raw_v3`, bands `['g', 'r', 'i', 'z', 'y']`, cutout shape `[41, 41]`, uncalibrated raw pixel flux; brightness/colour statements are relative.
- **Splits:** seed 42, ratios `{'train': 0.7, 'val': 0.15, 'test': 0.15}`; grouping: object-level (leakage_group_id == object_id); near-duplicate continuum documented, grouping not applied.
- **Models/seeds:** HistGB config `{"max_iter": 200, "learning_rate": 0.05, "max_leaf_nodes": 31, "min_samples_leaf": 20, "random_state": 42}`, seeds `[42, 101, 202, 303, 404]`; CNN seeds `[42, 101, 202]`; bootstrap seed `42`; v4 ablation no paired error bars `True`.
- **Feature sets:** E1 `56`, `lens_115` `115`, `lens_v4_83` `83`, `lens_v3_v4_198` `198`, `lens_v4_physics_core` `67`, verifier `13`. v4 group counts: `{"detection": 16, "pairs": 21, "geometry": 10, "arc": 13, "azimuthal": 12, "map_coherence": 3, "scale_texture": 8}`.
- **Calibration semantics:** cross-band SED/log-ratio features use raw calibrated pixel flux and are NOT invariant to per-band scaling; shape/arc/azimuthal/scale-texture features are affine-calibration invariant.
- **Selection/fusion:** source-only rule: maximize worst pipeline-specific source-validation ROC-AUC; tie by overall source-validation ROC-AUC, then fewer components/features, then candidate name. Selected feature ensembles: `{"MIXED": "val_optimized_all6", "D1_TO_D2": "val_optimized_all6", "D2_TO_D1": "val_optimized_all6"}`. Scope: post-hoc exploratory; no fusion promoted to default.
- **Metrics:** ranking `['roc_auc', 'average_precision']`, low-FPR `['recall_at_fpr_0p1pct', 'recall_at_fpr_1pct']`, candidate budgets `['precision_at_top_k', 'recall_at_top_k', 'enrichment_at_top_k', 'candidates_per_true_lens']`, calibration `['brier', 'log_loss', 'ece_10bins']`, prevalence conversion: `precision(pi) = pi*recall / (pi*recall + (1-pi)*fpr)`; bootstrap: `{"type": "object-level stratified percentile bootstrap, paired for deltas", "n_boot": 1000, "seed": 42, "strata": "pipeline_code_class_code", "verification_note": "per-experiment n_boot may differ for leakage sensitivity (500) or ablation (none); see reports"}`.

## 8. Evidence trust labels

| Scope | Label | Notes |
|---|---|---|
| raw_v3 dataset, manifest, frozen complete/all splits, feature tables, HDF5 archive | **frozen / pre-specified (hash-recorded here)** | Split JSON seed=42; object-level grouping retained per reports/splits_v3/GROUPING_DECISION.md; hashes recorded in artifact_hashes.csv and benchmark_freeze.json. |
| v3 main feature benchmark (e1_56, lens_115, lens_physics_core; five HistGB seeds; seed-42 predictions) | **pre-specified main benchmark; exploratory follow-ups disclosed separately** | HistGB defaults and feature schema were fixed before v3 follow-ups; splits frozen. Later target-test-informed choices are listed in reports/MODEL_SELECTION_2026-12-24.md; undocumented pre-log peeking cannot be excluded (UNVERIFIED). |
| v3 follow-up diagnostics (interventions, mitigations, fusion, TTA, calibration, operational, style, SVM, DR, robust selection, leakage sensitivity) | **post-hoc exploratory (some target-test-informed; seed scope noted per report)** | Several methods/rules were chosen or interpreted after observing target-test performance; fixed-weight fusion, shift-aware fusion, operational evaluation and style decomposition use seed-42 feature predictions. See AUDIT_INCONSISTENCIES_2026-12-24.md and MODEL_SELECTION_2026-12-24.md. |
| v4 physics features, five-seed main benchmark, feature-group ablations, verifier, feature ensemble/fusion, masked-band all-object models, masked SSL pilot | **post-hoc exploratory / target-informed** | v4 feature definitions were motivated by the v3 retrieval-failure audit; verifier features by v3 failure modes/prototype; all target-test comparisons on frozen splits are exploratory, not prospective validation. Source-only ensemble/fusion selection rules are documented, but the candidate pool itself was evaluated post-hoc. |
| January confirmatory evaluation | **not yet run; protocol to be frozen before official test release** | No official test labels, metric, schema, prevalence or license were available on 2026-12-26. Frozen protocol defines source-only selection, candidates, baselines, thresholds/operating modes, metrics and no-test-tuning rules before official test data are inspected. |
| undocumented exploratory peeking, historical artifacts, end-to-end clean-clone reproduction of all experiments | **UNVERIFIED** | Repository logs cannot prove absence of undocumented peeking; full reproduction pipeline has not been rerun end-to-end beyond recorded milestones; raw FITS files are external and not tracked in git/re-hashed here beyond manifest/file_audit and H5 archive checks. |

## 9. Hash inventory and excluded artifacts

Full per-file SHA-256 inventory: **435** artifacts ({"data_interim": 5, "data_processed": 11, "report_or_result": 294, "experiment_config_or_metadata": 125}) in [`artifact_hashes.csv`](artifact_hashes.csv); every prediction file is hashed in [`prediction_inventory.csv`](prediction_inventory.csv) (870 files).

Key data/config hashes (complete list in CSV/JSON):

| Path | SHA-256 | Size (bytes) |
|---|---|---:|
| `data/interim_v3/manifest_v3.parquet` | `66194bbb6635d49d275b9f7e5c7456d4533b567ce6d4fd1586967cda9280353f` | 7,491,000 |
| `data/interim_v3/splits_v3.json` | `d30b6b6483509eb037cd21da25cc97cdd14ccb8bc8a89a643b2b0cf6b380a66c` | 8,931,460 |
| `data/interim_v3/splits_v3_all.json` | `082f97b007e88259ed8cf67e9dcd6c4485da9af22ea3afd9391a4d7b322d768c` | 20,955,617 |
| `data/interim_v3/file_audit_v3.parquet` | `e4a1cf53edcf125e70d36f46fa9a29d49c2a3263db9212013968ebbdf203d09d` | 5,855,745 |
| `data/processed_v3/images_v3.h5` | `3ac37cd471e7e036bb2f11a027bf361c7f591c7b6b440c86ada9efee64dd3dcb` | 4,008,303,631 |
| `data/processed_v3/e1_features_v3.parquet` | `9a63953c84482292aa8c02c9ad601e3f4ee58386ae3ab6ccec5493ddbf48d78b` | 61,386,543 |
| `data/processed_v3/lens_features_v3.parquet` | `9fcf62303e69c01ad9cb57724854a6f13115e5e5c958d4689b8ac2cd1a5e5947` | 74,056,475 |
| `data/processed_v3/lens_features_v4.parquet` | `ba8b615a308baf67f666746c6a6b6b38a1c62c57ebb852a7238998d46fed99af` | 27,976,359 |
| `data/processed_v3/lens_features_v4_all.parquet` | `12d78832f21fb2ee8e2506ea8058d499882aec21c4cb562296cfc07e6514ae91` | 47,236,584 |
| `data/processed_v3/lens_features_v4_incomplete.parquet` | `11bceb1579c00d390cbbd3dd215a9d8bd90e59466fd4cc322dcbfa5640b9298e` | 18,974,541 |
| `data/processed_v3/lens_verifier_v4.parquet` | `a73da05d20cec9799f04ba7d3c29ae11912a1baf6676acfb212625d10a462086` | 4,581,026 |
| `reports/lens_physics_v4/v4_results.json` | `fa52483b55b3eaa274e7a1f7dad158383e564c64b98017bd54f2087727f04123` | 2,794 |
| `reports/lens_physics_v4/ensemble/ensemble_results.json` | `e0d9ddb2c6c33c7e982f29ec64567710aceb18fa723e7ba7687a87ec5227bfd7` | 85,994 |
| `reports/lens_physics_v4/verifier_pilot/verifier_results.json` | `3c63b6f557a7261c9221815a50927fccea2b3ed932711cd74053b6354668c34a` | 3,300 |
| `reports/lens_physics_v4/incomplete/incomplete_results.json` | `4ceb70767d56999a63cb67bd5222885d3b7db91cb0973badf0eeec5facbcc6ef` | 142,012 |
| `reports/splits_v3/near_duplicate_summary.json` | `8d9c6342a0473b80d6e55e40ef1539f9d382ad96fa5b79e2a55f4c96fd556ecd` | 2,349 |

Excluded from the hash inventory:

- data/raw/** (external untracked 15.5 GB FITS; manifest/file_audit and HDF5 archive audited instead)
- experiments/**/model.joblib,*.pt,pretrained_encoder.pt (generated checkpoints gitignored)
- reports/splits_v3/near_duplicate_pairs.csv (large regenerable pair table)
- logs and transient caches

## 10. Limitations and UNVERIFIED disclosures

- Near-duplicate g-band correlations cross object-level splits (known limitation; bounded in reports/leakage_sensitivity_v3).
- v4, verifier, ensemble/fusion, masked-band, and SSL results are post-hoc/target-informed exploratory evidence, not prospective validation.
- Official test set labels/metric/schema/prevalence/license unavailable on 2026-12-26; no confirmatory claim is made.
- Absence of undocumented exploratory peeking and full end-to-end clean-clone reproduction remain UNVERIFIED.
- Exact raw-byte hashing covers the 119,049 complete objects stored in images_v3.h5; incomplete-band raw FITS pixels are not rehashed here.

## 11. Reproduce

```powershell
$env:PYTHONPATH='src;.;scripts'; .venv\Scripts\python.exe scripts\audit_benchmark_freeze.py
```

The script is read-only for data/results and writes only into the output directory. Hashing `images_v3.h5` (4.0 GB) is the slowest step; `--skip-h5-hash` / `--skip-predictions` exist for quick partial re-audits but are marked WARN.
