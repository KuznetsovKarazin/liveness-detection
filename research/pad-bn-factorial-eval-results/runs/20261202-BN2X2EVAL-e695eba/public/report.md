# Evaluation 20261202-BN2X2EVAL-e695eba of the three new BN states of the 2x2 on the NUAA test

Status: **PASS**. Primary subset: patience 4, threshold 0.5, twelve fold-seed units per network; patience 12 descriptive. Values in percentage points; 95% percentile intervals of the valid draws (registered NOTE.md §6.3).

## Effects within a unit, mean over the twelve units, ACER, patience 4: LivenessNet and ResNet-18 (PR #43)

| network | augmentation | dropout | interaction |
|---|---|---|---|
| LivenessNet | -1.89 [-3.09, -0.66] | 0.32 [-0.25, 0.85] | -0.20 [-0.48, -0.01] |
| ResNet-18 | -2.37 [-5.71, 2.44] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |

## Effects within a unit, mean over the twelve units, ACER, patience 4: the three AttackNets (PR #44)

| network | augmentation | dropout | interaction |
|---|---|---|---|
| AttackNetV1 | -4.72 [-6.95, -0.52] | -0.90 [-2.87, 2.37] | 1.01 [-1.41, 2.61] |
| AttackNetV2_1 | -4.53 [-7.77, -0.69] | 0.86 [-1.82, 3.04] | 2.63 [-0.24, 4.98] |
| AttackNetV2_2 | -4.22 [-8.49, -1.03] | -0.67 [-1.75, 1.37] | 2.05 [0.47, 3.66] |

No common table of the five networks: every CSV file holds the rows of one registration (_arch, _anet). Patience 12 is descriptive, with the same draws and intervals. Monte Carlo comparison: test effect against the development scale: a comparison across partitions, descriptive only.

E00 statistics of the 2x2 bit-identical to the parents in 120 of 120 units. Units.csv of the two earlier evaluations reproduced exactly before the test.

Command: `evaluate`
