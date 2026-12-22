# Grouping Decision

**Date:** 2026-12-23
**Question:** which unit defines an independent sample for `raw_v3` splits?
**Evidence:** [`reports/leakage_audit_v3/LEAKAGE_AUDIT_REPORT.md`](../leakage_audit_v3/LEAKAGE_AUDIT_REPORT.md),
[`near_duplicate_summary.json`](near_duplicate_summary.json),
[`near_duplicate_pairs.csv`](near_duplicate_pairs.csv).

## What was tested

1. **Numeric simulation IDs.**  100,000 IDs for 199,996 objects; each ID pairs
   one lens and one non-lens simset within a pipeline.  Coordinates, outer-region
   pixel correlations, background levels, and peak positions show no
   relationship between same-ID objects (they are indistinguishable from random
   pairs).  The `L`/`N` pairing is a naming convention.
2. **Image near-duplicates.**  A full `g`-band scan (119,049 complete objects)
   found 267,209 pairs with raw correlation >= 0.99 and high-pass correlation
   >= 0.9, involving 11.2% of objects.  Connected components form a heavy-tailed
   distribution with a 10,361-object giant component at 0.99, and no threshold
   gives clean small pairs.

## Decision

- **Keep the existing object-level splits.**  Numeric-ID grouping is not
  supported, and similarity-based grouping is not a well-defined unit.
- **Do not claim independent-field generalisation.**  The simulation family is
  intrinsically self-similar; in-distribution numbers measure performance
  within it.
- The grouping machinery is implemented and tested but not activated:
  - [`src/lensed_agn/leakage.py`](../../src/lensed_agn/leakage.py)
  - `scripts/build_manifest_v3.py --duplicate-groups`
  - `scripts/create_splits_v3.py --group-column`
  - [`scripts/regroup_splits_v3.py`](../../scripts/regroup_splits_v3.py)

## What would change this decision

- Official challenge metadata giving the true cutout / field / simulation ID
  per simset, or a published group column.
- A validation sample with genuinely independent fields, on which duplicates
  can be calibrated.
- Evidence that the giant component is an artefact of the correlation metric
  rather than the data (e.g. a structural similarity metric with a clear
  bimodal distribution).

Until one of these exists, any grouping threshold would be arbitrary, and the
honest choice is to keep the frozen object-level protocol and state its limits.
