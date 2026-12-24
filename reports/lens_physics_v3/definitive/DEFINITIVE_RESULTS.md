# Definitive raw_v3 Results

Feature models: five-seed HistGB mean ± SD [95% t-interval].
CNN-4 and rank fusion: seed 42 AUC [stratified bootstrap 95% CI].
All rows use the identical frozen `splits_v3.json` protocol.

> **Update 2026-12-24:** the CNN-4 and fusion rows are historical seed-42
> reference values.  Plain and TTA CNN were later evaluated on three seeds
> (`reports/cnn_v3_multiseed/REPORT.md`, `reports/lens_physics_v3/cnn_tta/REPORT.md`);
> combined pipeline and paired recomputations are in
> `reports/lens_physics_v3/combined_pipeline/REPORT.md` and
> `reports/lens_physics_v3/analysis/cnn_multiseed_paired_deltas.csv`.  The
> feature rows remain current five-seed means.

| Model | Setting | Seeds | ROC-AUC | Uncertainty | 95% interval |
|---|---|---|---|---|---|
| E1 historical | D1_TO_D2 | 5 | 0.6393 ± 0.0014 | 5-seed t-interval | 0.6376–0.6410 |
| E1 historical | D2_TO_D1 | 5 | 0.6722 ± 0.0102 | 5-seed t-interval | 0.6595–0.6849 |
| E1 historical | MIXED | 5 | 0.9558 ± 0.0002 | 5-seed t-interval | 0.9556–0.9561 |
| Physics core (90) | D1_TO_D2 | 5 | 0.7620 ± 0.0021 | 5-seed t-interval | 0.7594–0.7646 |
| Physics core (90) | D2_TO_D1 | 5 | 0.8799 ± 0.0038 | 5-seed t-interval | 0.8753–0.8846 |
| Physics core (90) | MIXED | 5 | 0.9794 ± 0.0001 | 5-seed t-interval | 0.9793–0.9795 |
| Physics full (115) | D1_TO_D2 | 5 | 0.7420 ± 0.0060 | 5-seed t-interval | 0.7346–0.7495 |
| Physics full (115) | D2_TO_D1 | 5 | 0.8965 ± 0.0017 | 5-seed t-interval | 0.8943–0.8986 |
| Physics full (115) | MIXED | 5 | 0.9807 ± 0.0002 | 5-seed t-interval | 0.9804–0.9810 |
| E1 + physics (171) | D1_TO_D2 | 5 | 0.7148 ± 0.0043 | 5-seed t-interval | 0.7094–0.7202 |
| E1 + physics (171) | D2_TO_D1 | 5 | 0.8714 ± 0.0033 | 5-seed t-interval | 0.8672–0.8755 |
| E1 + physics (171) | MIXED | 5 | 0.9820 ± 0.0001 | 5-seed t-interval | 0.9818–0.9821 |
| CNN-4 | D1_TO_D2 | 1 | 0.7103 | bootstrap CI (single seed) | 0.6997–0.7210 |
| CNN-4 | D2_TO_D1 | 1 | 0.5925 | bootstrap CI (single seed) | 0.5810–0.6040 |
| CNN-4 | MIXED | 1 | 0.9864 | bootstrap CI (single seed) | 0.9851–0.9876 |
| CNN + physics fusion | D1_TO_D2 | 1 | 0.7583 | bootstrap CI (single seed) | 0.7486–0.7676 |
| CNN + physics fusion | D2_TO_D1 | 1 | 0.8049 | bootstrap CI (single seed) | 0.7962–0.8137 |
| CNN + physics fusion | MIXED | 1 | 0.9902 | bootstrap CI (single seed) | 0.9893–0.9912 |

## Fusion diagnostics

| Setting | Spearman ρ between CNN and feature scores |
|---|---|
| MIXED | 0.907 |
| D1_TO_D2 | 0.544 |
| D2_TO_D1 | 0.285 |

Best worst-case fusion weight across `D1_TO_D2` and `D2_TO_D1`: **w = 0.6** (worst-case AUC 0.7607).
