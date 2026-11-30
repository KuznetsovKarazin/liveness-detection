# 2x2 BN re-estimation on fitting/dev (20261128-ANETBN2X2-p4-36-1ad187d)

Status: **PASS**. Scope p4-36: 36 units, 36 complete. No test frame is assembled or evaluated, no test score or metric is read; every number is a fitting or development number (the development frames were also the early-stopping set of the checkpoints: in-sample).

Started 2026-11-28T19:08:23+0100, finished 2026-11-29T16:42:34+0100; wall time 77652 s of a cap of 2180 minutes; process CPU time (all threads) 405485 s; peak resident memory 7.36 GB.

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
| anet_v1_p4 | AttackNetV1 | 1 | 43 | structure | 1 |
| anet_v1_p4 | AttackNetV1 | 1 | 43 | baseline | 1 |
| anet_v1_p4 | AttackNetV1 | 1 | 43 | E00 | 1 |
| anet_v1_p4 | AttackNetV1 | 1 | 43 | E00_chain | 1 |
| anet_v1_p4 | AttackNetV1 | 1 | 43 | weights | 1 |
| anet_v1_p4 | AttackNetV1 | 1 | 43 | masks_E01_all | 1 |
| anet_v1_p4 | AttackNetV1 | 1 | 43 | masks_E11_all | 1 |
| anet_v1_p4 | AttackNetV1 | 1 | 43 | masks_E01_101-104 | 1 |
| anet_v1_p4 | AttackNetV1 | 1 | 43 | masks_E01_105-108 | 1 |
| anet_v1_p4 | AttackNetV1 | 1 | 43 | masks_E11_101-104 | 1 |
| anet_v1_p4 | AttackNetV1 | 1 | 43 | masks_E11_105-108 | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 1 | 43 | structure | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 1 | 43 | baseline | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 1 | 43 | E00 | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 1 | 43 | E00_chain | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 1 | 43 | weights | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 1 | 43 | masks_E01_all | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 1 | 43 | masks_E11_all | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 1 | 43 | masks_E01_101-104 | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 1 | 43 | masks_E01_105-108 | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 1 | 43 | masks_E11_101-104 | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 1 | 43 | masks_E11_105-108 | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 1 | 43 | structure | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 1 | 43 | baseline | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 1 | 43 | E00 | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 1 | 43 | E00_chain | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 1 | 43 | weights | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 1 | 43 | masks_E01_all | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 1 | 43 | masks_E11_all | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 1 | 43 | masks_E01_101-104 | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 1 | 43 | masks_E01_105-108 | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 1 | 43 | masks_E11_101-104 | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 1 | 43 | masks_E11_105-108 | 1 |
| anet_v1_p4 | AttackNetV1 | 1 | 44 | structure | 1 |
| anet_v1_p4 | AttackNetV1 | 1 | 44 | baseline | 1 |
| anet_v1_p4 | AttackNetV1 | 1 | 44 | E00 | 1 |
| anet_v1_p4 | AttackNetV1 | 1 | 44 | E00_chain | 1 |
| anet_v1_p4 | AttackNetV1 | 1 | 44 | weights | 1 |
| anet_v1_p4 | AttackNetV1 | 1 | 44 | masks_E01_all | 1 |
| anet_v1_p4 | AttackNetV1 | 1 | 44 | masks_E11_all | 1 |
| anet_v1_p4 | AttackNetV1 | 1 | 44 | masks_E01_101-104 | 1 |
| anet_v1_p4 | AttackNetV1 | 1 | 44 | masks_E01_105-108 | 1 |
| anet_v1_p4 | AttackNetV1 | 1 | 44 | masks_E11_101-104 | 1 |
| anet_v1_p4 | AttackNetV1 | 1 | 44 | masks_E11_105-108 | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 1 | 44 | structure | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 1 | 44 | baseline | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 1 | 44 | E00 | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 1 | 44 | E00_chain | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 1 | 44 | weights | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 1 | 44 | masks_E01_all | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 1 | 44 | masks_E11_all | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 1 | 44 | masks_E01_101-104 | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 1 | 44 | masks_E01_105-108 | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 1 | 44 | masks_E11_101-104 | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 1 | 44 | masks_E11_105-108 | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 1 | 44 | structure | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 1 | 44 | baseline | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 1 | 44 | E00 | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 1 | 44 | E00_chain | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 1 | 44 | weights | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 1 | 44 | masks_E01_all | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 1 | 44 | masks_E11_all | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 1 | 44 | masks_E01_101-104 | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 1 | 44 | masks_E01_105-108 | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 1 | 44 | masks_E11_101-104 | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 1 | 44 | masks_E11_105-108 | 1 |
| anet_v1_p4 | AttackNetV1 | 2 | 42 | structure | 1 |
| anet_v1_p4 | AttackNetV1 | 2 | 42 | baseline | 1 |
| anet_v1_p4 | AttackNetV1 | 2 | 42 | E00 | 1 |
| anet_v1_p4 | AttackNetV1 | 2 | 42 | E00_chain | 1 |
| anet_v1_p4 | AttackNetV1 | 2 | 42 | weights | 1 |
| anet_v1_p4 | AttackNetV1 | 2 | 42 | masks_E01_all | 1 |
| anet_v1_p4 | AttackNetV1 | 2 | 42 | masks_E11_all | 1 |
| anet_v1_p4 | AttackNetV1 | 2 | 42 | masks_E01_101-104 | 1 |
| anet_v1_p4 | AttackNetV1 | 2 | 42 | masks_E01_105-108 | 1 |
| anet_v1_p4 | AttackNetV1 | 2 | 42 | masks_E11_101-104 | 1 |
| anet_v1_p4 | AttackNetV1 | 2 | 42 | masks_E11_105-108 | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 2 | 42 | structure | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 2 | 42 | baseline | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 2 | 42 | E00 | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 2 | 42 | E00_chain | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 2 | 42 | weights | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 2 | 42 | masks_E01_all | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 2 | 42 | masks_E11_all | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 2 | 42 | masks_E01_101-104 | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 2 | 42 | masks_E01_105-108 | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 2 | 42 | masks_E11_101-104 | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 2 | 42 | masks_E11_105-108 | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 2 | 42 | structure | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 2 | 42 | baseline | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 2 | 42 | E00 | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 2 | 42 | E00_chain | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 2 | 42 | weights | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 2 | 42 | masks_E01_all | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 2 | 42 | masks_E11_all | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 2 | 42 | masks_E01_101-104 | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 2 | 42 | masks_E01_105-108 | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 2 | 42 | masks_E11_101-104 | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 2 | 42 | masks_E11_105-108 | 1 |
| anet_v1_p4 | AttackNetV1 | 2 | 43 | structure | 1 |
| anet_v1_p4 | AttackNetV1 | 2 | 43 | baseline | 1 |
| anet_v1_p4 | AttackNetV1 | 2 | 43 | E00 | 1 |
| anet_v1_p4 | AttackNetV1 | 2 | 43 | E00_chain | 1 |
| anet_v1_p4 | AttackNetV1 | 2 | 43 | weights | 1 |
| anet_v1_p4 | AttackNetV1 | 2 | 43 | masks_E01_all | 1 |
| anet_v1_p4 | AttackNetV1 | 2 | 43 | masks_E11_all | 1 |
| anet_v1_p4 | AttackNetV1 | 2 | 43 | masks_E01_101-104 | 1 |
| anet_v1_p4 | AttackNetV1 | 2 | 43 | masks_E01_105-108 | 1 |
| anet_v1_p4 | AttackNetV1 | 2 | 43 | masks_E11_101-104 | 1 |
| anet_v1_p4 | AttackNetV1 | 2 | 43 | masks_E11_105-108 | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 2 | 43 | structure | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 2 | 43 | baseline | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 2 | 43 | E00 | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 2 | 43 | E00_chain | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 2 | 43 | weights | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 2 | 43 | masks_E01_all | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 2 | 43 | masks_E11_all | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 2 | 43 | masks_E01_101-104 | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 2 | 43 | masks_E01_105-108 | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 2 | 43 | masks_E11_101-104 | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 2 | 43 | masks_E11_105-108 | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 2 | 43 | structure | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 2 | 43 | baseline | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 2 | 43 | E00 | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 2 | 43 | E00_chain | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 2 | 43 | weights | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 2 | 43 | masks_E01_all | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 2 | 43 | masks_E11_all | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 2 | 43 | masks_E01_101-104 | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 2 | 43 | masks_E01_105-108 | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 2 | 43 | masks_E11_101-104 | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 2 | 43 | masks_E11_105-108 | 1 |
| anet_v1_p4 | AttackNetV1 | 2 | 44 | structure | 1 |
| anet_v1_p4 | AttackNetV1 | 2 | 44 | baseline | 1 |
| anet_v1_p4 | AttackNetV1 | 2 | 44 | E00 | 1 |
| anet_v1_p4 | AttackNetV1 | 2 | 44 | E00_chain | 1 |
| anet_v1_p4 | AttackNetV1 | 2 | 44 | weights | 1 |
| anet_v1_p4 | AttackNetV1 | 2 | 44 | masks_E01_all | 1 |
| anet_v1_p4 | AttackNetV1 | 2 | 44 | masks_E11_all | 1 |
| anet_v1_p4 | AttackNetV1 | 2 | 44 | masks_E01_101-104 | 1 |
| anet_v1_p4 | AttackNetV1 | 2 | 44 | masks_E01_105-108 | 1 |
| anet_v1_p4 | AttackNetV1 | 2 | 44 | masks_E11_101-104 | 1 |
| anet_v1_p4 | AttackNetV1 | 2 | 44 | masks_E11_105-108 | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 2 | 44 | structure | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 2 | 44 | baseline | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 2 | 44 | E00 | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 2 | 44 | E00_chain | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 2 | 44 | weights | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 2 | 44 | masks_E01_all | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 2 | 44 | masks_E11_all | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 2 | 44 | masks_E01_101-104 | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 2 | 44 | masks_E01_105-108 | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 2 | 44 | masks_E11_101-104 | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 2 | 44 | masks_E11_105-108 | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 2 | 44 | structure | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 2 | 44 | baseline | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 2 | 44 | E00 | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 2 | 44 | E00_chain | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 2 | 44 | weights | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 2 | 44 | masks_E01_all | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 2 | 44 | masks_E11_all | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 2 | 44 | masks_E01_101-104 | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 2 | 44 | masks_E01_105-108 | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 2 | 44 | masks_E11_101-104 | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 2 | 44 | masks_E11_105-108 | 1 |
| anet_v1_p4 | AttackNetV1 | 3 | 42 | structure | 1 |
| anet_v1_p4 | AttackNetV1 | 3 | 42 | baseline | 1 |
| anet_v1_p4 | AttackNetV1 | 3 | 42 | E00 | 1 |
| anet_v1_p4 | AttackNetV1 | 3 | 42 | E00_chain | 1 |
| anet_v1_p4 | AttackNetV1 | 3 | 42 | weights | 1 |
| anet_v1_p4 | AttackNetV1 | 3 | 42 | masks_E01_all | 1 |
| anet_v1_p4 | AttackNetV1 | 3 | 42 | masks_E11_all | 1 |
| anet_v1_p4 | AttackNetV1 | 3 | 42 | masks_E01_101-104 | 1 |
| anet_v1_p4 | AttackNetV1 | 3 | 42 | masks_E01_105-108 | 1 |
| anet_v1_p4 | AttackNetV1 | 3 | 42 | masks_E11_101-104 | 1 |
| anet_v1_p4 | AttackNetV1 | 3 | 42 | masks_E11_105-108 | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 3 | 42 | structure | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 3 | 42 | baseline | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 3 | 42 | E00 | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 3 | 42 | E00_chain | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 3 | 42 | weights | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 3 | 42 | masks_E01_all | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 3 | 42 | masks_E11_all | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 3 | 42 | masks_E01_101-104 | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 3 | 42 | masks_E01_105-108 | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 3 | 42 | masks_E11_101-104 | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 3 | 42 | masks_E11_105-108 | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 3 | 42 | structure | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 3 | 42 | baseline | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 3 | 42 | E00 | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 3 | 42 | E00_chain | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 3 | 42 | weights | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 3 | 42 | masks_E01_all | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 3 | 42 | masks_E11_all | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 3 | 42 | masks_E01_101-104 | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 3 | 42 | masks_E01_105-108 | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 3 | 42 | masks_E11_101-104 | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 3 | 42 | masks_E11_105-108 | 1 |
| anet_v1_p4 | AttackNetV1 | 3 | 43 | structure | 1 |
| anet_v1_p4 | AttackNetV1 | 3 | 43 | baseline | 1 |
| anet_v1_p4 | AttackNetV1 | 3 | 43 | E00 | 1 |
| anet_v1_p4 | AttackNetV1 | 3 | 43 | E00_chain | 1 |
| anet_v1_p4 | AttackNetV1 | 3 | 43 | weights | 1 |
| anet_v1_p4 | AttackNetV1 | 3 | 43 | masks_E01_all | 1 |
| anet_v1_p4 | AttackNetV1 | 3 | 43 | masks_E11_all | 1 |
| anet_v1_p4 | AttackNetV1 | 3 | 43 | masks_E01_101-104 | 1 |
| anet_v1_p4 | AttackNetV1 | 3 | 43 | masks_E01_105-108 | 1 |
| anet_v1_p4 | AttackNetV1 | 3 | 43 | masks_E11_101-104 | 1 |
| anet_v1_p4 | AttackNetV1 | 3 | 43 | masks_E11_105-108 | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 3 | 43 | structure | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 3 | 43 | baseline | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 3 | 43 | E00 | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 3 | 43 | E00_chain | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 3 | 43 | weights | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 3 | 43 | masks_E01_all | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 3 | 43 | masks_E11_all | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 3 | 43 | masks_E01_101-104 | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 3 | 43 | masks_E01_105-108 | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 3 | 43 | masks_E11_101-104 | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 3 | 43 | masks_E11_105-108 | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 3 | 43 | structure | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 3 | 43 | baseline | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 3 | 43 | E00 | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 3 | 43 | E00_chain | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 3 | 43 | weights | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 3 | 43 | masks_E01_all | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 3 | 43 | masks_E11_all | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 3 | 43 | masks_E01_101-104 | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 3 | 43 | masks_E01_105-108 | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 3 | 43 | masks_E11_101-104 | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 3 | 43 | masks_E11_105-108 | 1 |
| anet_v1_p4 | AttackNetV1 | 3 | 44 | structure | 1 |
| anet_v1_p4 | AttackNetV1 | 3 | 44 | baseline | 1 |
| anet_v1_p4 | AttackNetV1 | 3 | 44 | E00 | 1 |
| anet_v1_p4 | AttackNetV1 | 3 | 44 | E00_chain | 1 |
| anet_v1_p4 | AttackNetV1 | 3 | 44 | weights | 1 |
| anet_v1_p4 | AttackNetV1 | 3 | 44 | masks_E01_all | 1 |
| anet_v1_p4 | AttackNetV1 | 3 | 44 | masks_E11_all | 1 |
| anet_v1_p4 | AttackNetV1 | 3 | 44 | masks_E01_101-104 | 1 |
| anet_v1_p4 | AttackNetV1 | 3 | 44 | masks_E01_105-108 | 1 |
| anet_v1_p4 | AttackNetV1 | 3 | 44 | masks_E11_101-104 | 1 |
| anet_v1_p4 | AttackNetV1 | 3 | 44 | masks_E11_105-108 | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 3 | 44 | structure | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 3 | 44 | baseline | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 3 | 44 | E00 | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 3 | 44 | E00_chain | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 3 | 44 | weights | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 3 | 44 | masks_E01_all | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 3 | 44 | masks_E11_all | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 3 | 44 | masks_E01_101-104 | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 3 | 44 | masks_E01_105-108 | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 3 | 44 | masks_E11_101-104 | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 3 | 44 | masks_E11_105-108 | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 3 | 44 | structure | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 3 | 44 | baseline | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 3 | 44 | E00 | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 3 | 44 | E00_chain | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 3 | 44 | weights | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 3 | 44 | masks_E01_all | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 3 | 44 | masks_E11_all | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 3 | 44 | masks_E01_101-104 | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 3 | 44 | masks_E01_105-108 | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 3 | 44 | masks_E11_101-104 | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 3 | 44 | masks_E11_105-108 | 1 |
| anet_v1_p4 | AttackNetV1 | 4 | 42 | structure | 1 |
| anet_v1_p4 | AttackNetV1 | 4 | 42 | baseline | 1 |
| anet_v1_p4 | AttackNetV1 | 4 | 42 | E00 | 1 |
| anet_v1_p4 | AttackNetV1 | 4 | 42 | E00_chain | 1 |
| anet_v1_p4 | AttackNetV1 | 4 | 42 | weights | 1 |
| anet_v1_p4 | AttackNetV1 | 4 | 42 | masks_E01_all | 1 |
| anet_v1_p4 | AttackNetV1 | 4 | 42 | masks_E11_all | 1 |
| anet_v1_p4 | AttackNetV1 | 4 | 42 | masks_E01_101-104 | 1 |
| anet_v1_p4 | AttackNetV1 | 4 | 42 | masks_E01_105-108 | 1 |
| anet_v1_p4 | AttackNetV1 | 4 | 42 | masks_E11_101-104 | 1 |
| anet_v1_p4 | AttackNetV1 | 4 | 42 | masks_E11_105-108 | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 4 | 42 | structure | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 4 | 42 | baseline | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 4 | 42 | E00 | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 4 | 42 | E00_chain | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 4 | 42 | weights | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 4 | 42 | masks_E01_all | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 4 | 42 | masks_E11_all | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 4 | 42 | masks_E01_101-104 | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 4 | 42 | masks_E01_105-108 | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 4 | 42 | masks_E11_101-104 | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 4 | 42 | masks_E11_105-108 | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 4 | 42 | structure | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 4 | 42 | baseline | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 4 | 42 | E00 | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 4 | 42 | E00_chain | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 4 | 42 | weights | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 4 | 42 | masks_E01_all | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 4 | 42 | masks_E11_all | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 4 | 42 | masks_E01_101-104 | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 4 | 42 | masks_E01_105-108 | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 4 | 42 | masks_E11_101-104 | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 4 | 42 | masks_E11_105-108 | 1 |
| anet_v1_p4 | AttackNetV1 | 4 | 43 | structure | 1 |
| anet_v1_p4 | AttackNetV1 | 4 | 43 | baseline | 1 |
| anet_v1_p4 | AttackNetV1 | 4 | 43 | E00 | 1 |
| anet_v1_p4 | AttackNetV1 | 4 | 43 | E00_chain | 1 |
| anet_v1_p4 | AttackNetV1 | 4 | 43 | weights | 1 |
| anet_v1_p4 | AttackNetV1 | 4 | 43 | masks_E01_all | 1 |
| anet_v1_p4 | AttackNetV1 | 4 | 43 | masks_E11_all | 1 |
| anet_v1_p4 | AttackNetV1 | 4 | 43 | masks_E01_101-104 | 1 |
| anet_v1_p4 | AttackNetV1 | 4 | 43 | masks_E01_105-108 | 1 |
| anet_v1_p4 | AttackNetV1 | 4 | 43 | masks_E11_101-104 | 1 |
| anet_v1_p4 | AttackNetV1 | 4 | 43 | masks_E11_105-108 | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 4 | 43 | structure | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 4 | 43 | baseline | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 4 | 43 | E00 | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 4 | 43 | E00_chain | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 4 | 43 | weights | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 4 | 43 | masks_E01_all | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 4 | 43 | masks_E11_all | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 4 | 43 | masks_E01_101-104 | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 4 | 43 | masks_E01_105-108 | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 4 | 43 | masks_E11_101-104 | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 4 | 43 | masks_E11_105-108 | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 4 | 43 | structure | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 4 | 43 | baseline | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 4 | 43 | E00 | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 4 | 43 | E00_chain | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 4 | 43 | weights | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 4 | 43 | masks_E01_all | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 4 | 43 | masks_E11_all | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 4 | 43 | masks_E01_101-104 | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 4 | 43 | masks_E01_105-108 | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 4 | 43 | masks_E11_101-104 | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 4 | 43 | masks_E11_105-108 | 1 |
| anet_v1_p4 | AttackNetV1 | 4 | 44 | structure | 1 |
| anet_v1_p4 | AttackNetV1 | 4 | 44 | baseline | 1 |
| anet_v1_p4 | AttackNetV1 | 4 | 44 | E00 | 1 |
| anet_v1_p4 | AttackNetV1 | 4 | 44 | E00_chain | 1 |
| anet_v1_p4 | AttackNetV1 | 4 | 44 | weights | 1 |
| anet_v1_p4 | AttackNetV1 | 4 | 44 | masks_E01_all | 1 |
| anet_v1_p4 | AttackNetV1 | 4 | 44 | masks_E11_all | 1 |
| anet_v1_p4 | AttackNetV1 | 4 | 44 | masks_E01_101-104 | 1 |
| anet_v1_p4 | AttackNetV1 | 4 | 44 | masks_E01_105-108 | 1 |
| anet_v1_p4 | AttackNetV1 | 4 | 44 | masks_E11_101-104 | 1 |
| anet_v1_p4 | AttackNetV1 | 4 | 44 | masks_E11_105-108 | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 4 | 44 | structure | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 4 | 44 | baseline | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 4 | 44 | E00 | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 4 | 44 | E00_chain | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 4 | 44 | weights | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 4 | 44 | masks_E01_all | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 4 | 44 | masks_E11_all | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 4 | 44 | masks_E01_101-104 | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 4 | 44 | masks_E01_105-108 | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 4 | 44 | masks_E11_101-104 | 1 |
| anet_v2_1_p4 | AttackNetV2_1 | 4 | 44 | masks_E11_105-108 | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 4 | 44 | structure | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 4 | 44 | baseline | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 4 | 44 | E00 | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 4 | 44 | E00_chain | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 4 | 44 | weights | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 4 | 44 | masks_E01_all | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 4 | 44 | masks_E11_all | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 4 | 44 | masks_E01_101-104 | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 4 | 44 | masks_E01_105-108 | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 4 | 44 | masks_E11_101-104 | 1 |
| anet_v2_2_p4 | AttackNetV2_2 | 4 | 44 | masks_E11_105-108 | 1 |

## Time per unit

| unit | wall s | CPU s |
|---|---|---|
| v1-p4_AttackNetV1_fold1_seed42 | 2796.6 | 14056.7 |
| v2_1-p4_AttackNetV2_1_fold1_seed42 | 2773.6 | 13941.5 |
| v2_2-p4_AttackNetV2_2_fold1_seed42 | 2237.2 | 12036.0 |
| v1-p4_AttackNetV1_fold1_seed43 | 2218.2 | 11569.9 |
| v2_1-p4_AttackNetV2_1_fold1_seed43 | 2222.3 | 11549.6 |
| v2_2-p4_AttackNetV2_2_fold1_seed43 | 1819.5 | 10080.4 |
| v1-p4_AttackNetV1_fold1_seed44 | 2235.2 | 11599.2 |
| v2_1-p4_AttackNetV2_1_fold1_seed44 | 2232.5 | 11584.0 |
| v2_2-p4_AttackNetV2_2_fold1_seed44 | 1817.2 | 10037.3 |
| v1-p4_AttackNetV1_fold2_seed42 | 2236.8 | 11509.4 |
| v2_1-p4_AttackNetV2_1_fold2_seed42 | 2235.6 | 11508.2 |
| v2_2-p4_AttackNetV2_2_fold2_seed42 | 1813.0 | 9991.2 |
| v1-p4_AttackNetV1_fold2_seed43 | 2293.3 | 11611.3 |
| v2_1-p4_AttackNetV2_1_fold2_seed43 | 2310.1 | 11664.2 |
| v2_2-p4_AttackNetV2_2_fold2_seed43 | 1825.7 | 9980.4 |
| v1-p4_AttackNetV1_fold2_seed44 | 2231.7 | 11496.7 |
| v2_1-p4_AttackNetV2_1_fold2_seed44 | 2253.5 | 11477.3 |
| v2_2-p4_AttackNetV2_2_fold2_seed44 | 1815.6 | 9959.2 |
| v1-p4_AttackNetV1_fold3_seed42 | 2220.4 | 11495.0 |
| v2_1-p4_AttackNetV2_1_fold3_seed42 | 2251.4 | 11505.2 |
| v2_2-p4_AttackNetV2_2_fold3_seed42 | 1801.2 | 9985.3 |
| v1-p4_AttackNetV1_fold3_seed43 | 2264.8 | 11495.8 |
| v2_1-p4_AttackNetV2_1_fold3_seed43 | 2319.2 | 11735.2 |
| v2_2-p4_AttackNetV2_2_fold3_seed43 | 1846.2 | 10099.3 |
| v1-p4_AttackNetV1_fold3_seed44 | 2275.5 | 11657.8 |
| v2_1-p4_AttackNetV2_1_fold3_seed44 | 2282.7 | 11659.9 |
| v2_2-p4_AttackNetV2_2_fold3_seed44 | 1842.2 | 10092.5 |
| v1-p4_AttackNetV1_fold4_seed42 | 2265.2 | 11573.3 |
| v2_1-p4_AttackNetV2_1_fold4_seed42 | 2223.9 | 11513.4 |
| v2_2-p4_AttackNetV2_2_fold4_seed42 | 1828.7 | 10032.2 |
| v1-p4_AttackNetV1_fold4_seed43 | 2263.3 | 11620.9 |
| v2_1-p4_AttackNetV2_1_fold4_seed43 | 2266.8 | 11644.3 |
| v2_2-p4_AttackNetV2_2_fold4_seed43 | 1850.0 | 10110.2 |
| v1-p4_AttackNetV1_fold4_seed44 | 2263.8 | 11643.0 |
| v2_1-p4_AttackNetV2_1_fold4_seed44 | 2256.1 | 11635.1 |
| v2_2-p4_AttackNetV2_2_fold4_seed44 | 1840.1 | 10071.4 |

Cell metrics: public (cells.csv, effects.csv, montecarlo.csv).
