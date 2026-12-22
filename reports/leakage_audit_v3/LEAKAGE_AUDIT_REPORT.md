# Cutout-Pairing and Leakage Audit (`raw_v3`)

**Date:** 2026-12-23
**Script:** [`scripts/audit_cutout_pairing_v3.py`](../../scripts/audit_cutout_pairing_v3.py)
**Machine-readable results:** `audit_results.json`, `pair_metrics.csv`,
`relationship_summary.csv`, `duplicate_pairs.csv`,
`nearest_neighbour_duplicates.csv`, `contact_sheet.png`
**Seed:** 42

## 1. Why this audit exists

`manifest_v3.parquet` has 199,996 objects but only 100,000 distinct 8-digit
numeric IDs.  Within one pipeline each ID appears exactly twice, once as a lens
(`L`) and once as a non-lens (`N`).  `leakage_group_id` is currently equal to
`object_id`, so splits treat those pairs as independent.  The audit tests
whether same-ID objects are actually related samples.

## 2. Structural facts (confirmed)

| Fact | Value |
|---|---|
| Objects | 199,996 |
| Distinct numeric IDs | 100,000 |
| ID multiplicity | 99,996 IDs appear twice, 4 appear once |
| `D1` numeric ID range | 0 - 49,999 |
| `D2` numeric ID range | 2,000,000 - 2,049,999 |
| `D2 - D1` offset | 2,000,000 |
| `leakage_group_id == object_id` | True |

The pairing of `L` and `N` under one ID is a naming convention.  Nothing in the
files states that the two simsets share a field.

## 3. Coordinates

`RA_OBJ` and `DEC_OBJ` are present in every FITS header.  The current manifest
does not store them because `build_manifest_v3.py` only reads headers with
`--verify-headers`, but the audit reads them directly from the current files.

| Relationship | Median sky separation | Random control | Mann-Whitney p |
|---|---|---|---|
| `D1_L` vs `D1_N`, same ID | 24,978 arcsec | 21,679 arcsec | 0.29 |
| `D2_L` vs `D2_N`, same ID | 403,916 arcsec | 383,782 arcsec | 0.89 |
| `D1_L` vs `D2_L`, same index | 339,794 arcsec | 328,995 arcsec | 0.16 |

Same-ID pairs are as far apart on the sky as random pairs.  The coordinates
behave like independent draws per simset.

**Note on an old artifact:** `reports/fits_header_dump_D1_L00000000.txt` (dated
2026-12-11) lists a different RA/DEC for the same object ID than the current
`raw_v3` file.  It therefore documents an earlier dataset version and is not
used as evidence here.

## 4. Pixel similarity of same-ID pairs

Pearson correlation of the `g`-band images, with the outer region
(`r >= 12 px`) where a shared background or field would dominate:

| Relationship | Outer corr (median) | Random control | p |
|---|---|---|---|
| `D1_L` / `D1_N` same ID | -0.003 | +0.035 | 2e-05 |
| `D2_L` / `D2_N` same ID | -0.002 | +0.007 | 0.51 |
| `D1_L` / `D2_L` same index | +0.021 | +0.009 | 0.35 |

Same-ID pairs are **not** more similar than random pairs.  The only significant
difference is in the opposite direction: `D1` same-ID pairs are *less*
correlated in the outer region than random `D1` pairs.  Background-level
difference and brightest-pixel distance also show no same-ID advantage.

## 5. What the IDs represent: decision

**Confirmed:** numeric IDs pair one `L` and one `N` simset within a pipeline by
naming convention, and `D2` IDs are offset by 2,000,000.

**Not supported:** that same-ID simsets share a cutout, field, noise
realisation, or random seed.  Coordinates, outer-region correlations,
background levels, and peak positions all behave like independent draws.  There
is no measurable relationship to group.

**Decision:** retain object-level grouping for the numeric-ID question.  The
current `leakage_group_id = object_id` is not contradicted by any measured
evidence.

**Assumption that remains:** header coordinates could in principle be random
bookkeeping rather than true pointings.  Even under that assumption, the pixel
evidence (outer region, background, peaks) is independent, so the conclusion
does not rest on the coordinates alone.

## 6. Separate finding: near-duplicate images across unrelated IDs

The audit also searched for near-duplicate `g`-band images in an 800-object
sample, independent of ID structure.

- Nearest-neighbour correlation per object: median 0.784, 90th percentile
  0.966, maximum 0.9994.  **16.1%** of objects have a neighbour above 0.95 and
  **2.9%** above 0.99.  The nearest neighbour was never the same-ID partner.
- Two pairs exceed 0.99 raw correlation.  Both keep a high-pass correlation
  above 0.9 (0.971 and 0.980), so they share fine-scale structure, not just a
  smooth profile.  Both are `D1`-`D1` pairs, and both straddle `MIXED` splits
  (one also straddles `D1_TO_D2` train/val).  Under a conservative
  one-partner-per-object model this extrapolates to roughly **300 pairs** in
  the complete set.
- The similarity is a continuum, not a bimodal duplicate/no-duplicate split:
  among pairs with raw correlation 0.95-0.98 the high-pass correlation has a
  median of 0.87.  A full scan of all complete objects (see section 6a) confirms
  that this cannot be reduced to a small set of duplicates.

## 6a. Full near-duplicate scan (supersedes the sample estimate)

A full `g`-band scan of all 119,049 complete objects
([`scripts/find_near_duplicates_v3.py`](../../scripts/find_near_duplicates_v3.py),
`reports/splits_v3/`) found **267,209 pairs** with raw correlation >= 0.99 and
high-pass correlation >= 0.9, involving **13,305 objects (11.2%)** in 860
connected components.  The component sizes are heavy-tailed at every threshold:

| Threshold | Pairs | Objects | Groups | Largest group |
|---|---|---|---|---|
| 0.990 | 267,209 | 13,305 | 860 | 10,361 |
| 0.995 | 74,676 | 6,698 | 819 | 4,129 |
| 0.999 | 3,157 | 1,343 | 212 | 498 |
| 0.9995 | 759 | 614 | 143 | 105 |
| 0.9999 | 19 | 37 | 18 | 3 |

There is no threshold that yields clean small duplicate pairs.  The giant
component is a chaining artefact of a continuous similarity graph, and most
pairs are `D1`-`D1` (265,280 vs 1,740 `D1`-`D2` and 189 `D2`-`D2`).

**Decision:** the near-duplicate relationship is not a usable grouping unit.
No split can make these objects independent without collapsing the dataset, and
any threshold would be arbitrary.  The existing object-level splits are
retained.  The grouping implementation (`src/lensed_agn/leakage.py`,
`create_splits_v3.py --group-column`, `build_manifest_v3.py
--duplicate-groups`, `regroup_splits_v3.py`) is tested and available if a
defensible group definition appears (for example official cutout metadata).
The pervasive similarity is recorded as a limitation: in-distribution scores
measure performance within this simulation family, not on independent fields.
See [`reports/splits_v3/GROUPING_DECISION.md`](../splits_v3/GROUPING_DECISION.md).

**Implication:** the numeric-ID scheme is not the leakage channel, but the
simulation family itself is highly self-similar.  This limits how much any
object-level split can claim about independent-field generalisation.

## 7. Reproduce

```powershell
python scripts/audit_cutout_pairing_v3.py --n-pairs 150 --n-dup-sample 800
```

## 8. `raw_v2` audit (separate dataset)

`raw_v2` was checked independently rather than assumed to inherit `raw_v3`'s
structure.

| Check | `raw_v2` result |
|---|---|
| Manifest objects | 4,000 |
| Distinct numeric IDs | 2,000 (each pairs one `L` and one `N` within a pipeline) |
| `leakage_group_id` column | Absent |
| Same-ID pairs sharing RA/DEC | 0 of 2,000 |
| Same-ID pairs in different `MIXED` partitions | **0** - all pairs are together (1,400 train, 300 val, 300 test) |

`raw_v2`'s split generator already kept the numeric-ID pairs together, so its
historical results are not exposed to ID-level leakage.  `raw_v2` is a subset of
`raw_v3` (identical object IDs and coordinates, e.g. `D1_L00000000` at
RA 62.689, Dec -35.426 in both), so the pervasive image-similarity limitation
documented above applies to it as well.  No corrected `raw_v2` splits are
needed for the ID question.
