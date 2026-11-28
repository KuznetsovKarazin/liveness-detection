# 2x2 BN re-estimation on fitting/dev (20261128-ANETBN2X2-pilot-33d5d8e)

Status: **PASS**. Scope pilot: 3 units, 3 complete. No test frame is assembled or evaluated, no test score or metric is read; every number is a fitting or development number (the development frames were also the early-stopping set of the checkpoints: in-sample).

Started 2026-11-28T16:13:42+0100, finished 2026-11-28T18:25:45+0100; wall time 7923 s of a cap of 220 minutes; process CPU time (all threads) 40044 s; peak resident memory 6.69 GB.

## Controls

| run | network | fold | seed | control | pass |
|---|---|---|---|---|---|
| anet_v1_p4 | AttackNetV1 | 1 | 42 | structure | 1 |
| anet_v1_p4 | AttackNetV1 | 1 | 42 | baseline | 1 |
| anet_v1_p4 | AttackNetV1 | 1 | 42 | E00 | 1 |
| anet_v1_p4 | AttackNetV1 | 1 | 42 | E00_chain | 1 |
| anet_v1_p4 | AttackNetV1 | 1 | 42 | duplicates_E01 | 1 |
| anet_v1_p4 | AttackNetV1 | 1 | 42 | duplicates_E11 | 1 |
| anet_v1_p4 | AttackNetV1 | 1 | 42 | determinism | 1 |
| anet_v1_p4 | AttackNetV1 | 1 | 42 | weights | 1 |
| anet_v1_p4 | AttackNetV1 | 1 | 42 | masks_E01_all | 1 |
| anet_v1_p4 | AttackNetV1 | 1 | 42 | masks_E11_all | 1 |
| anet_v1_p4 | AttackNetV1 | 1 | 42 | masks_E01_101-104 | 1 |
| anet_v1_p4 | AttackNetV1 | 1 | 42 | masks_E01_105-108 | 1 |
| anet_v1_p4 | AttackNetV1 | 1 | 42 | masks_E11_101-104 | 1 |
| anet_v1_p4 | AttackNetV1 | 1 | 42 | masks_E11_105-108 | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 1 | 42 | structure | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 1 | 42 | baseline | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 1 | 42 | E00 | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 1 | 42 | E00_chain | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 1 | 42 | duplicates_E01 | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 1 | 42 | duplicates_E11 | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 1 | 42 | determinism | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 1 | 42 | weights | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 1 | 42 | masks_E01_all | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 1 | 42 | masks_E11_all | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 1 | 42 | masks_E01_101-104 | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 1 | 42 | masks_E01_105-108 | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 1 | 42 | masks_E11_101-104 | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 1 | 42 | masks_E11_105-108 | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 1 | 42 | structure | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 1 | 42 | baseline | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 1 | 42 | E00 | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 1 | 42 | E00_chain | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 1 | 42 | duplicates_E01 | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 1 | 42 | duplicates_E11 | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 1 | 42 | determinism | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 1 | 42 | weights | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 1 | 42 | masks_E01_all | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 1 | 42 | masks_E11_all | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 1 | 42 | masks_E01_101-104 | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 1 | 42 | masks_E01_105-108 | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 1 | 42 | masks_E11_101-104 | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 1 | 42 | masks_E11_105-108 | 1 |

## Time per unit

| unit | wall s | CPU s |
|---|---|---|
| v1-p4_AttackNetV1_fold1_seed42 | 2813.1 | 13973.1 |
| v2_1-p4_AttackNetV2_1_fold1_seed42 | 2808.6 | 13952.5 |
| v2_2-p4_AttackNetV2_2_fold1_seed42 | 2265.0 | 12047.4 |

Cell metrics: public (cells.csv, effects.csv, montecarlo.csv).
