# 2x2 BN re-estimation on fitting/dev (20261129-ANETBN2X2-p12-36-25abf8f)

Status: **PASS**. Scope p12-36: 36 units, 36 complete. No test frame is assembled or evaluated, no test score or metric is read; every number is a fitting or development number (the development frames were also the early-stopping set of the checkpoints: in-sample).

Started 2026-11-29T16:44:24+0100, finished 2026-11-30T04:21:50+0100; wall time 41845 s of a cap of 1140 minutes; process CPU time (all threads) 209730 s; peak resident memory 6.99 GB.

## Controls

| run | network | fold | seed | control | pass |
|---|---|---|---|---|---|
| anet_v1_p12 | AttackNetV1 | 1 | 42 | structure | 1 |
| anet_v1_p12 | AttackNetV1 | 1 | 42 | baseline | 1 |
| anet_v1_p12 | AttackNetV1 | 1 | 42 | E00 | 1 |
| anet_v1_p12 | AttackNetV1 | 1 | 42 | E00_chain | 1 |
| anet_v1_p12 | AttackNetV1 | 1 | 42 | duplicates_E01 | 1 |
| anet_v1_p12 | AttackNetV1 | 1 | 42 | duplicates_E11 | 1 |
| anet_v1_p12 | AttackNetV1 | 1 | 42 | determinism | 1 |
| anet_v1_p12 | AttackNetV1 | 1 | 42 | weights | 1 |
| anet_v1_p12 | AttackNetV1 | 1 | 42 | masks_E01_all | 1 |
| anet_v1_p12 | AttackNetV1 | 1 | 42 | masks_E11_all | 1 |
| anet_v2_1_p12 | AttackNetV2_1 | 1 | 42 | structure | 1 |
| anet_v2_1_p12 | AttackNetV2_1 | 1 | 42 | baseline | 1 |
| anet_v2_1_p12 | AttackNetV2_1 | 1 | 42 | E00 | 1 |
| anet_v2_1_p12 | AttackNetV2_1 | 1 | 42 | E00_chain | 1 |
| anet_v2_1_p12 | AttackNetV2_1 | 1 | 42 | duplicates_E01 | 1 |
| anet_v2_1_p12 | AttackNetV2_1 | 1 | 42 | duplicates_E11 | 1 |
| anet_v2_1_p12 | AttackNetV2_1 | 1 | 42 | determinism | 1 |
| anet_v2_1_p12 | AttackNetV2_1 | 1 | 42 | weights | 1 |
| anet_v2_1_p12 | AttackNetV2_1 | 1 | 42 | masks_E01_all | 1 |
| anet_v2_1_p12 | AttackNetV2_1 | 1 | 42 | masks_E11_all | 1 |
| anet_v2_2_p12 | AttackNetV2_2 | 1 | 42 | structure | 1 |
| anet_v2_2_p12 | AttackNetV2_2 | 1 | 42 | baseline | 1 |
| anet_v2_2_p12 | AttackNetV2_2 | 1 | 42 | E00 | 1 |
| anet_v2_2_p12 | AttackNetV2_2 | 1 | 42 | E00_chain | 1 |
| anet_v2_2_p12 | AttackNetV2_2 | 1 | 42 | duplicates_E01 | 1 |
| anet_v2_2_p12 | AttackNetV2_2 | 1 | 42 | duplicates_E11 | 1 |
| anet_v2_2_p12 | AttackNetV2_2 | 1 | 42 | determinism | 1 |
| anet_v2_2_p12 | AttackNetV2_2 | 1 | 42 | weights | 1 |
| anet_v2_2_p12 | AttackNetV2_2 | 1 | 42 | masks_E01_all | 1 |
| anet_v2_2_p12 | AttackNetV2_2 | 1 | 42 | masks_E11_all | 1 |
| anet_v1_p12 | AttackNetV1 | 1 | 43 | structure | 1 |
| anet_v1_p12 | AttackNetV1 | 1 | 43 | baseline | 1 |
| anet_v1_p12 | AttackNetV1 | 1 | 43 | E00 | 1 |
| anet_v1_p12 | AttackNetV1 | 1 | 43 | E00_chain | 1 |
| anet_v1_p12 | AttackNetV1 | 1 | 43 | weights | 1 |
| anet_v1_p12 | AttackNetV1 | 1 | 43 | masks_E01_all | 1 |
| anet_v1_p12 | AttackNetV1 | 1 | 43 | masks_E11_all | 1 |
| anet_v2_1_p12 | AttackNetV2_1 | 1 | 43 | structure | 1 |
| anet_v2_1_p12 | AttackNetV2_1 | 1 | 43 | baseline | 1 |
| anet_v2_1_p12 | AttackNetV2_1 | 1 | 43 | E00 | 1 |
| anet_v2_1_p12 | AttackNetV2_1 | 1 | 43 | E00_chain | 1 |
| anet_v2_1_p12 | AttackNetV2_1 | 1 | 43 | weights | 1 |
| anet_v2_1_p12 | AttackNetV2_1 | 1 | 43 | masks_E01_all | 1 |
| anet_v2_1_p12 | AttackNetV2_1 | 1 | 43 | masks_E11_all | 1 |
| anet_v2_2_p12 | AttackNetV2_2 | 1 | 43 | structure | 1 |
| anet_v2_2_p12 | AttackNetV2_2 | 1 | 43 | baseline | 1 |
| anet_v2_2_p12 | AttackNetV2_2 | 1 | 43 | E00 | 1 |
| anet_v2_2_p12 | AttackNetV2_2 | 1 | 43 | E00_chain | 1 |
| anet_v2_2_p12 | AttackNetV2_2 | 1 | 43 | weights | 1 |
| anet_v2_2_p12 | AttackNetV2_2 | 1 | 43 | masks_E01_all | 1 |
| anet_v2_2_p12 | AttackNetV2_2 | 1 | 43 | masks_E11_all | 1 |
| anet_v1_p12 | AttackNetV1 | 1 | 44 | structure | 1 |
| anet_v1_p12 | AttackNetV1 | 1 | 44 | baseline | 1 |
| anet_v1_p12 | AttackNetV1 | 1 | 44 | E00 | 1 |
| anet_v1_p12 | AttackNetV1 | 1 | 44 | E00_chain | 1 |
| anet_v1_p12 | AttackNetV1 | 1 | 44 | weights | 1 |
| anet_v1_p12 | AttackNetV1 | 1 | 44 | masks_E01_all | 1 |
| anet_v1_p12 | AttackNetV1 | 1 | 44 | masks_E11_all | 1 |
| anet_v2_1_p12 | AttackNetV2_1 | 1 | 44 | structure | 1 |
| anet_v2_1_p12 | AttackNetV2_1 | 1 | 44 | baseline | 1 |
| anet_v2_1_p12 | AttackNetV2_1 | 1 | 44 | E00 | 1 |
| anet_v2_1_p12 | AttackNetV2_1 | 1 | 44 | E00_chain | 1 |
| anet_v2_1_p12 | AttackNetV2_1 | 1 | 44 | weights | 1 |
| anet_v2_1_p12 | AttackNetV2_1 | 1 | 44 | masks_E01_all | 1 |
| anet_v2_1_p12 | AttackNetV2_1 | 1 | 44 | masks_E11_all | 1 |
| anet_v2_2_p12 | AttackNetV2_2 | 1 | 44 | structure | 1 |
| anet_v2_2_p12 | AttackNetV2_2 | 1 | 44 | baseline | 1 |
| anet_v2_2_p12 | AttackNetV2_2 | 1 | 44 | E00 | 1 |
| anet_v2_2_p12 | AttackNetV2_2 | 1 | 44 | E00_chain | 1 |
| anet_v2_2_p12 | AttackNetV2_2 | 1 | 44 | weights | 1 |
| anet_v2_2_p12 | AttackNetV2_2 | 1 | 44 | masks_E01_all | 1 |
| anet_v2_2_p12 | AttackNetV2_2 | 1 | 44 | masks_E11_all | 1 |
| anet_v1_p12 | AttackNetV1 | 2 | 42 | structure | 1 |
| anet_v1_p12 | AttackNetV1 | 2 | 42 | baseline | 1 |
| anet_v1_p12 | AttackNetV1 | 2 | 42 | E00 | 1 |
| anet_v1_p12 | AttackNetV1 | 2 | 42 | E00_chain | 1 |
| anet_v1_p12 | AttackNetV1 | 2 | 42 | weights | 1 |
| anet_v1_p12 | AttackNetV1 | 2 | 42 | masks_E01_all | 1 |
| anet_v1_p12 | AttackNetV1 | 2 | 42 | masks_E11_all | 1 |
| anet_v2_1_p12 | AttackNetV2_1 | 2 | 42 | structure | 1 |
| anet_v2_1_p12 | AttackNetV2_1 | 2 | 42 | baseline | 1 |
| anet_v2_1_p12 | AttackNetV2_1 | 2 | 42 | E00 | 1 |
| anet_v2_1_p12 | AttackNetV2_1 | 2 | 42 | E00_chain | 1 |
| anet_v2_1_p12 | AttackNetV2_1 | 2 | 42 | weights | 1 |
| anet_v2_1_p12 | AttackNetV2_1 | 2 | 42 | masks_E01_all | 1 |
| anet_v2_1_p12 | AttackNetV2_1 | 2 | 42 | masks_E11_all | 1 |
| anet_v2_2_p12 | AttackNetV2_2 | 2 | 42 | structure | 1 |
| anet_v2_2_p12 | AttackNetV2_2 | 2 | 42 | baseline | 1 |
| anet_v2_2_p12 | AttackNetV2_2 | 2 | 42 | E00 | 1 |
| anet_v2_2_p12 | AttackNetV2_2 | 2 | 42 | E00_chain | 1 |
| anet_v2_2_p12 | AttackNetV2_2 | 2 | 42 | weights | 1 |
| anet_v2_2_p12 | AttackNetV2_2 | 2 | 42 | masks_E01_all | 1 |
| anet_v2_2_p12 | AttackNetV2_2 | 2 | 42 | masks_E11_all | 1 |
| anet_v1_p12 | AttackNetV1 | 2 | 43 | structure | 1 |
| anet_v1_p12 | AttackNetV1 | 2 | 43 | baseline | 1 |
| anet_v1_p12 | AttackNetV1 | 2 | 43 | E00 | 1 |
| anet_v1_p12 | AttackNetV1 | 2 | 43 | E00_chain | 1 |
| anet_v1_p12 | AttackNetV1 | 2 | 43 | weights | 1 |
| anet_v1_p12 | AttackNetV1 | 2 | 43 | masks_E01_all | 1 |
| anet_v1_p12 | AttackNetV1 | 2 | 43 | masks_E11_all | 1 |
| anet_v2_1_p12 | AttackNetV2_1 | 2 | 43 | structure | 1 |
| anet_v2_1_p12 | AttackNetV2_1 | 2 | 43 | baseline | 1 |
| anet_v2_1_p12 | AttackNetV2_1 | 2 | 43 | E00 | 1 |
| anet_v2_1_p12 | AttackNetV2_1 | 2 | 43 | E00_chain | 1 |
| anet_v2_1_p12 | AttackNetV2_1 | 2 | 43 | weights | 1 |
| anet_v2_1_p12 | AttackNetV2_1 | 2 | 43 | masks_E01_all | 1 |
| anet_v2_1_p12 | AttackNetV2_1 | 2 | 43 | masks_E11_all | 1 |
| anet_v2_2_p12 | AttackNetV2_2 | 2 | 43 | structure | 1 |
| anet_v2_2_p12 | AttackNetV2_2 | 2 | 43 | baseline | 1 |
| anet_v2_2_p12 | AttackNetV2_2 | 2 | 43 | E00 | 1 |
| anet_v2_2_p12 | AttackNetV2_2 | 2 | 43 | E00_chain | 1 |
| anet_v2_2_p12 | AttackNetV2_2 | 2 | 43 | weights | 1 |
| anet_v2_2_p12 | AttackNetV2_2 | 2 | 43 | masks_E01_all | 1 |
| anet_v2_2_p12 | AttackNetV2_2 | 2 | 43 | masks_E11_all | 1 |
| anet_v1_p12 | AttackNetV1 | 2 | 44 | structure | 1 |
| anet_v1_p12 | AttackNetV1 | 2 | 44 | baseline | 1 |
| anet_v1_p12 | AttackNetV1 | 2 | 44 | E00 | 1 |
| anet_v1_p12 | AttackNetV1 | 2 | 44 | E00_chain | 1 |
| anet_v1_p12 | AttackNetV1 | 2 | 44 | weights | 1 |
| anet_v1_p12 | AttackNetV1 | 2 | 44 | masks_E01_all | 1 |
| anet_v1_p12 | AttackNetV1 | 2 | 44 | masks_E11_all | 1 |
| anet_v2_1_p12 | AttackNetV2_1 | 2 | 44 | structure | 1 |
| anet_v2_1_p12 | AttackNetV2_1 | 2 | 44 | baseline | 1 |
| anet_v2_1_p12 | AttackNetV2_1 | 2 | 44 | E00 | 1 |
| anet_v2_1_p12 | AttackNetV2_1 | 2 | 44 | E00_chain | 1 |
| anet_v2_1_p12 | AttackNetV2_1 | 2 | 44 | weights | 1 |
| anet_v2_1_p12 | AttackNetV2_1 | 2 | 44 | masks_E01_all | 1 |
| anet_v2_1_p12 | AttackNetV2_1 | 2 | 44 | masks_E11_all | 1 |
| anet_v2_2_p12 | AttackNetV2_2 | 2 | 44 | structure | 1 |
| anet_v2_2_p12 | AttackNetV2_2 | 2 | 44 | baseline | 1 |
| anet_v2_2_p12 | AttackNetV2_2 | 2 | 44 | E00 | 1 |
| anet_v2_2_p12 | AttackNetV2_2 | 2 | 44 | E00_chain | 1 |
| anet_v2_2_p12 | AttackNetV2_2 | 2 | 44 | weights | 1 |
| anet_v2_2_p12 | AttackNetV2_2 | 2 | 44 | masks_E01_all | 1 |
| anet_v2_2_p12 | AttackNetV2_2 | 2 | 44 | masks_E11_all | 1 |
| anet_v1_p12 | AttackNetV1 | 3 | 42 | structure | 1 |
| anet_v1_p12 | AttackNetV1 | 3 | 42 | baseline | 1 |
| anet_v1_p12 | AttackNetV1 | 3 | 42 | E00 | 1 |
| anet_v1_p12 | AttackNetV1 | 3 | 42 | E00_chain | 1 |
| anet_v1_p12 | AttackNetV1 | 3 | 42 | weights | 1 |
| anet_v1_p12 | AttackNetV1 | 3 | 42 | masks_E01_all | 1 |
| anet_v1_p12 | AttackNetV1 | 3 | 42 | masks_E11_all | 1 |
| anet_v2_1_p12 | AttackNetV2_1 | 3 | 42 | structure | 1 |
| anet_v2_1_p12 | AttackNetV2_1 | 3 | 42 | baseline | 1 |
| anet_v2_1_p12 | AttackNetV2_1 | 3 | 42 | E00 | 1 |
| anet_v2_1_p12 | AttackNetV2_1 | 3 | 42 | E00_chain | 1 |
| anet_v2_1_p12 | AttackNetV2_1 | 3 | 42 | weights | 1 |
| anet_v2_1_p12 | AttackNetV2_1 | 3 | 42 | masks_E01_all | 1 |
| anet_v2_1_p12 | AttackNetV2_1 | 3 | 42 | masks_E11_all | 1 |
| anet_v2_2_p12 | AttackNetV2_2 | 3 | 42 | structure | 1 |
| anet_v2_2_p12 | AttackNetV2_2 | 3 | 42 | baseline | 1 |
| anet_v2_2_p12 | AttackNetV2_2 | 3 | 42 | E00 | 1 |
| anet_v2_2_p12 | AttackNetV2_2 | 3 | 42 | E00_chain | 1 |
| anet_v2_2_p12 | AttackNetV2_2 | 3 | 42 | weights | 1 |
| anet_v2_2_p12 | AttackNetV2_2 | 3 | 42 | masks_E01_all | 1 |
| anet_v2_2_p12 | AttackNetV2_2 | 3 | 42 | masks_E11_all | 1 |
| anet_v1_p12 | AttackNetV1 | 3 | 43 | structure | 1 |
| anet_v1_p12 | AttackNetV1 | 3 | 43 | baseline | 1 |
| anet_v1_p12 | AttackNetV1 | 3 | 43 | E00 | 1 |
| anet_v1_p12 | AttackNetV1 | 3 | 43 | E00_chain | 1 |
| anet_v1_p12 | AttackNetV1 | 3 | 43 | weights | 1 |
| anet_v1_p12 | AttackNetV1 | 3 | 43 | masks_E01_all | 1 |
| anet_v1_p12 | AttackNetV1 | 3 | 43 | masks_E11_all | 1 |
| anet_v2_1_p12 | AttackNetV2_1 | 3 | 43 | structure | 1 |
| anet_v2_1_p12 | AttackNetV2_1 | 3 | 43 | baseline | 1 |
| anet_v2_1_p12 | AttackNetV2_1 | 3 | 43 | E00 | 1 |
| anet_v2_1_p12 | AttackNetV2_1 | 3 | 43 | E00_chain | 1 |
| anet_v2_1_p12 | AttackNetV2_1 | 3 | 43 | weights | 1 |
| anet_v2_1_p12 | AttackNetV2_1 | 3 | 43 | masks_E01_all | 1 |
| anet_v2_1_p12 | AttackNetV2_1 | 3 | 43 | masks_E11_all | 1 |
| anet_v2_2_p12 | AttackNetV2_2 | 3 | 43 | structure | 1 |
| anet_v2_2_p12 | AttackNetV2_2 | 3 | 43 | baseline | 1 |
| anet_v2_2_p12 | AttackNetV2_2 | 3 | 43 | E00 | 1 |
| anet_v2_2_p12 | AttackNetV2_2 | 3 | 43 | E00_chain | 1 |
| anet_v2_2_p12 | AttackNetV2_2 | 3 | 43 | weights | 1 |
| anet_v2_2_p12 | AttackNetV2_2 | 3 | 43 | masks_E01_all | 1 |
| anet_v2_2_p12 | AttackNetV2_2 | 3 | 43 | masks_E11_all | 1 |
| anet_v1_p12 | AttackNetV1 | 3 | 44 | structure | 1 |
| anet_v1_p12 | AttackNetV1 | 3 | 44 | baseline | 1 |
| anet_v1_p12 | AttackNetV1 | 3 | 44 | E00 | 1 |
| anet_v1_p12 | AttackNetV1 | 3 | 44 | E00_chain | 1 |
| anet_v1_p12 | AttackNetV1 | 3 | 44 | weights | 1 |
| anet_v1_p12 | AttackNetV1 | 3 | 44 | masks_E01_all | 1 |
| anet_v1_p12 | AttackNetV1 | 3 | 44 | masks_E11_all | 1 |
| anet_v2_1_p12 | AttackNetV2_1 | 3 | 44 | structure | 1 |
| anet_v2_1_p12 | AttackNetV2_1 | 3 | 44 | baseline | 1 |
| anet_v2_1_p12 | AttackNetV2_1 | 3 | 44 | E00 | 1 |
| anet_v2_1_p12 | AttackNetV2_1 | 3 | 44 | E00_chain | 1 |
| anet_v2_1_p12 | AttackNetV2_1 | 3 | 44 | weights | 1 |
| anet_v2_1_p12 | AttackNetV2_1 | 3 | 44 | masks_E01_all | 1 |
| anet_v2_1_p12 | AttackNetV2_1 | 3 | 44 | masks_E11_all | 1 |
| anet_v2_2_p12 | AttackNetV2_2 | 3 | 44 | structure | 1 |
| anet_v2_2_p12 | AttackNetV2_2 | 3 | 44 | baseline | 1 |
| anet_v2_2_p12 | AttackNetV2_2 | 3 | 44 | E00 | 1 |
| anet_v2_2_p12 | AttackNetV2_2 | 3 | 44 | E00_chain | 1 |
| anet_v2_2_p12 | AttackNetV2_2 | 3 | 44 | weights | 1 |
| anet_v2_2_p12 | AttackNetV2_2 | 3 | 44 | masks_E01_all | 1 |
| anet_v2_2_p12 | AttackNetV2_2 | 3 | 44 | masks_E11_all | 1 |
| anet_v1_p12 | AttackNetV1 | 4 | 42 | structure | 1 |
| anet_v1_p12 | AttackNetV1 | 4 | 42 | baseline | 1 |
| anet_v1_p12 | AttackNetV1 | 4 | 42 | E00 | 1 |
| anet_v1_p12 | AttackNetV1 | 4 | 42 | E00_chain | 1 |
| anet_v1_p12 | AttackNetV1 | 4 | 42 | weights | 1 |
| anet_v1_p12 | AttackNetV1 | 4 | 42 | masks_E01_all | 1 |
| anet_v1_p12 | AttackNetV1 | 4 | 42 | masks_E11_all | 1 |
| anet_v2_1_p12 | AttackNetV2_1 | 4 | 42 | structure | 1 |
| anet_v2_1_p12 | AttackNetV2_1 | 4 | 42 | baseline | 1 |
| anet_v2_1_p12 | AttackNetV2_1 | 4 | 42 | E00 | 1 |
| anet_v2_1_p12 | AttackNetV2_1 | 4 | 42 | E00_chain | 1 |
| anet_v2_1_p12 | AttackNetV2_1 | 4 | 42 | weights | 1 |
| anet_v2_1_p12 | AttackNetV2_1 | 4 | 42 | masks_E01_all | 1 |
| anet_v2_1_p12 | AttackNetV2_1 | 4 | 42 | masks_E11_all | 1 |
| anet_v2_2_p12 | AttackNetV2_2 | 4 | 42 | structure | 1 |
| anet_v2_2_p12 | AttackNetV2_2 | 4 | 42 | baseline | 1 |
| anet_v2_2_p12 | AttackNetV2_2 | 4 | 42 | E00 | 1 |
| anet_v2_2_p12 | AttackNetV2_2 | 4 | 42 | E00_chain | 1 |
| anet_v2_2_p12 | AttackNetV2_2 | 4 | 42 | weights | 1 |
| anet_v2_2_p12 | AttackNetV2_2 | 4 | 42 | masks_E01_all | 1 |
| anet_v2_2_p12 | AttackNetV2_2 | 4 | 42 | masks_E11_all | 1 |
| anet_v1_p12 | AttackNetV1 | 4 | 43 | structure | 1 |
| anet_v1_p12 | AttackNetV1 | 4 | 43 | baseline | 1 |
| anet_v1_p12 | AttackNetV1 | 4 | 43 | E00 | 1 |
| anet_v1_p12 | AttackNetV1 | 4 | 43 | E00_chain | 1 |
| anet_v1_p12 | AttackNetV1 | 4 | 43 | weights | 1 |
| anet_v1_p12 | AttackNetV1 | 4 | 43 | masks_E01_all | 1 |
| anet_v1_p12 | AttackNetV1 | 4 | 43 | masks_E11_all | 1 |
| anet_v2_1_p12 | AttackNetV2_1 | 4 | 43 | structure | 1 |
| anet_v2_1_p12 | AttackNetV2_1 | 4 | 43 | baseline | 1 |
| anet_v2_1_p12 | AttackNetV2_1 | 4 | 43 | E00 | 1 |
| anet_v2_1_p12 | AttackNetV2_1 | 4 | 43 | E00_chain | 1 |
| anet_v2_1_p12 | AttackNetV2_1 | 4 | 43 | weights | 1 |
| anet_v2_1_p12 | AttackNetV2_1 | 4 | 43 | masks_E01_all | 1 |
| anet_v2_1_p12 | AttackNetV2_1 | 4 | 43 | masks_E11_all | 1 |
| anet_v2_2_p12 | AttackNetV2_2 | 4 | 43 | structure | 1 |
| anet_v2_2_p12 | AttackNetV2_2 | 4 | 43 | baseline | 1 |
| anet_v2_2_p12 | AttackNetV2_2 | 4 | 43 | E00 | 1 |
| anet_v2_2_p12 | AttackNetV2_2 | 4 | 43 | E00_chain | 1 |
| anet_v2_2_p12 | AttackNetV2_2 | 4 | 43 | weights | 1 |
| anet_v2_2_p12 | AttackNetV2_2 | 4 | 43 | masks_E01_all | 1 |
| anet_v2_2_p12 | AttackNetV2_2 | 4 | 43 | masks_E11_all | 1 |
| anet_v1_p12 | AttackNetV1 | 4 | 44 | structure | 1 |
| anet_v1_p12 | AttackNetV1 | 4 | 44 | baseline | 1 |
| anet_v1_p12 | AttackNetV1 | 4 | 44 | E00 | 1 |
| anet_v1_p12 | AttackNetV1 | 4 | 44 | E00_chain | 1 |
| anet_v1_p12 | AttackNetV1 | 4 | 44 | weights | 1 |
| anet_v1_p12 | AttackNetV1 | 4 | 44 | masks_E01_all | 1 |
| anet_v1_p12 | AttackNetV1 | 4 | 44 | masks_E11_all | 1 |
| anet_v2_1_p12 | AttackNetV2_1 | 4 | 44 | structure | 1 |
| anet_v2_1_p12 | AttackNetV2_1 | 4 | 44 | baseline | 1 |
| anet_v2_1_p12 | AttackNetV2_1 | 4 | 44 | E00 | 1 |
| anet_v2_1_p12 | AttackNetV2_1 | 4 | 44 | E00_chain | 1 |
| anet_v2_1_p12 | AttackNetV2_1 | 4 | 44 | weights | 1 |
| anet_v2_1_p12 | AttackNetV2_1 | 4 | 44 | masks_E01_all | 1 |
| anet_v2_1_p12 | AttackNetV2_1 | 4 | 44 | masks_E11_all | 1 |
| anet_v2_2_p12 | AttackNetV2_2 | 4 | 44 | structure | 1 |
| anet_v2_2_p12 | AttackNetV2_2 | 4 | 44 | baseline | 1 |
| anet_v2_2_p12 | AttackNetV2_2 | 4 | 44 | E00 | 1 |
| anet_v2_2_p12 | AttackNetV2_2 | 4 | 44 | E00_chain | 1 |
| anet_v2_2_p12 | AttackNetV2_2 | 4 | 44 | weights | 1 |
| anet_v2_2_p12 | AttackNetV2_2 | 4 | 44 | masks_E01_all | 1 |
| anet_v2_2_p12 | AttackNetV2_2 | 4 | 44 | masks_E11_all | 1 |

## Time per unit

| unit | wall s | CPU s |
|---|---|---|
| v1-p12_AttackNetV1_fold1_seed42 | 1736.2 | 8251.2 |
| v2_1-p12_AttackNetV2_1_fold1_seed42 | 1728.2 | 8243.6 |
| v2_2-p12_AttackNetV2_2_fold1_seed42 | 1439.3 | 7198.3 |
| v1-p12_AttackNetV1_fold1_seed43 | 1181.5 | 5900.8 |
| v2_1-p12_AttackNetV2_1_fold1_seed43 | 1180.3 | 5898.2 |
| v2_2-p12_AttackNetV2_2_fold1_seed43 | 986.1 | 5147.2 |
| v1-p12_AttackNetV1_fold1_seed44 | 1188.6 | 5925.7 |
| v2_1-p12_AttackNetV2_1_fold1_seed44 | 1189.6 | 5939.6 |
| v2_2-p12_AttackNetV2_2_fold1_seed44 | 992.6 | 5168.5 |
| v1-p12_AttackNetV1_fold2_seed42 | 1195.1 | 5929.5 |
| v2_1-p12_AttackNetV2_1_fold2_seed42 | 1212.8 | 5977.5 |
| v2_2-p12_AttackNetV2_2_fold2_seed42 | 1001.2 | 5185.2 |
| v1-p12_AttackNetV1_fold2_seed43 | 1204.2 | 5937.6 |
| v2_1-p12_AttackNetV2_1_fold2_seed43 | 1194.0 | 5897.9 |
| v2_2-p12_AttackNetV2_2_fold2_seed43 | 989.0 | 5118.8 |
| v1-p12_AttackNetV1_fold2_seed44 | 1191.7 | 5884.8 |
| v2_1-p12_AttackNetV2_1_fold2_seed44 | 1189.1 | 5867.1 |
| v2_2-p12_AttackNetV2_2_fold2_seed44 | 982.0 | 5088.5 |
| v1-p12_AttackNetV1_fold3_seed42 | 1175.3 | 5860.5 |
| v2_1-p12_AttackNetV2_1_fold3_seed42 | 1174.7 | 5863.2 |
| v2_2-p12_AttackNetV2_2_fold3_seed42 | 966.5 | 5086.5 |
| v1-p12_AttackNetV1_fold3_seed43 | 1179.1 | 5869.6 |
| v2_1-p12_AttackNetV2_1_fold3_seed43 | 1172.6 | 5855.0 |
| v2_2-p12_AttackNetV2_2_fold3_seed43 | 970.6 | 5082.5 |
| v1-p12_AttackNetV1_fold3_seed44 | 1171.0 | 5855.5 |
| v2_1-p12_AttackNetV2_1_fold3_seed44 | 1179.3 | 5869.6 |
| v2_2-p12_AttackNetV2_2_fold3_seed44 | 973.8 | 5089.9 |
| v1-p12_AttackNetV1_fold4_seed42 | 1177.6 | 5872.2 |
| v2_1-p12_AttackNetV2_1_fold4_seed42 | 1176.9 | 5869.0 |
| v2_2-p12_AttackNetV2_2_fold4_seed42 | 973.8 | 5084.4 |
| v1-p12_AttackNetV1_fold4_seed43 | 1174.0 | 5847.1 |
| v2_1-p12_AttackNetV2_1_fold4_seed43 | 1173.9 | 5849.5 |
| v2_2-p12_AttackNetV2_2_fold4_seed43 | 965.7 | 5062.6 |
| v1-p12_AttackNetV1_fold4_seed44 | 1171.7 | 5843.7 |
| v2_1-p12_AttackNetV2_1_fold4_seed44 | 1182.3 | 5890.8 |
| v2_2-p12_AttackNetV2_2_fold4_seed44 | 982.6 | 5155.3 |

Cell metrics: public (cells.csv, effects.csv, montecarlo.csv).
