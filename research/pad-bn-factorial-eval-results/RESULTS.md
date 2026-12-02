# The three new BN states of the 2x2 on the NUAA test: results of the one evaluation (20261202-BN2X2EVAL-e695eba)

This folder publishes the aggregated results of the single test evaluation of the three new BN states (E10, E01, E11)
of the 2x2 BN re-estimation, for LivenessNet and ResNet-18 (registration of pull request #43) and for the three
AttackNets (registration of pull request #44). The command is `scripts/pad_bn_factorial_eval.py evaluate` of pull
request #47 (`research/pad-bn-factorial-eval/`); it was run once, attempt 1, and it was not repeated. Status: PASS.

Values are percentage points (pp). Threshold 0.5 (attack if the score is above 0.5; a tie is bona fide). Every mean is
the unweighted mean over the twelve fold-seed units (folds 1-4 x seeds 42, 43, 44). Every interval is the 95% percentile
interval of the valid bootstrap draws of the registered §6.3 (16 identifiers, `numpy.random.default_rng(20261122)`,
10,000 draws); for each interval this text says only whether it lies below zero, above zero or contains zero, or
whether the quantity is identically zero (zero by construction for any weight, interval [0, 0]). The intervals are
individual, with no correction for multiplicity.
Patience 4 is the primary subset; patience 12 is descriptive, with the same draws.

## Runs

| item | value | source |
|---|---|---|
| run | `20261202-BN2X2EVAL-e695eba`, official, attempt 1, no previous attempt, no second reading | `status.json` lines 3, 9-15 |
| commit | `e695eba`, tree clean (`dirty` false; 0 lines of `git status --porcelain` at launch) | `status.json` lines 4-5; `conditions.txt` lines 23-25 |
| configuration | SHA-256 `5121e9c4...` (`delivery/bn2x2eval/pad_bn_factorial_eval.json` of pull request #47) | `status.json` line 6 |
| command line | `python -I -B scripts/pad_bn_factorial_eval.py evaluate --config delivery/bn2x2eval/pad_bn_factorial_eval.json --out-root results/bn2x2eval --attempt 1 --i-am-authorized` (recorded with the defaults; the launch script passes `evaluate --attempt 1 --i-am-authorized`) | `status.json` line 8; `conditions.txt` line 31 |
| registration record | `registration_record.json` (copied here), SHA-256 `5d38eb0f...` equal to `status.json`; pull request #43 merged as `e4b25a6` (head `6695b29`), pull request #44 merged as `78f2bc4` (head `cca92eb`) | `status.json` lines 22-32 |
| started, finished | 2026-12-02T12:44:06+0100, 2026-12-02T14:01:54+0100 | `status.json` lines 35-36 |
| wall time, process CPU time | 4,668.5 s, 40,127.0 s | `status.json` lines 37-38 |
| threads | intra-op 10, inter-op 10, requested and effective; no `TF_NUM_` variable set | `status.json` lines 203-217; `conditions.txt` lines 18-19 |
| outcome | PASS; `stopped` null; no non-finite test score | `status.json` lines 33-34, 355-356 |

### Sequence

1. The registration record was written after both registrations were merged, and its SHA-256 is recorded in
   `status.json`.
2. `check-inputs` was repeated immediately before `evaluate` by the launch script: PASS, "registration record present
   and equal to the pinned values", exit 0 (`conditions.txt` lines 26-29). Its line says "code pinned (19 files)";
   `checks_before_test.code_unchanged` in `status.json` is 20: the 19 pinned files plus the command file itself
   (`check_code` in `scripts/pad_bn_factorial_eval.py` of pull request #47).
3. `evaluate`, exit 0 (`conditions.txt` lines 31-32). Before any test frame was read for the new states, every one of
   the 312 new states was scored on the development frames of its fold and compared with the development scores saved by the 2x2: 312 of
   312 passed (identifiers equal, maximum absolute difference 0.0 against the tolerance 1e-5, 0 discordant decisions at
   0.5; `status.json` lines 350-354, `reproduction_*.csv`). In `run.log` the 120 "dev reproduced" lines (312 states)
   all precede the first of the 120 "test scored" lines (lines 4-123 and 124-243). The E00 test scores of the two
   earlier evaluations (120 files) had already been read, by `check-inputs` and by `evaluate`, to reproduce their
   `units.csv` before the dev reproduction (`delivery/bn2x2eval/NOTE.md` §1 of pull request #47).

### Conditions of the measurement

From `conditions.txt` (written by the launch script of pull request #47, not by the evaluation): before, 2026-12-02
12:43:52 +0100, load averages 10.50 9.60 8.49, CPU 74.64% idle, memory free 46%, AC power, `powermode` 0, nice 0
(lines 3-8, 13-17); after, 2026-12-02 14:01:55 +0100, load averages 9.29 10.32 11.19, CPU 83.57% idle, memory free
59% (lines 34-39). The load at the launch (load averages 10.50 9.60 8.49, CPU 74.64% idle) shows that other processes
were running when the evaluation started; the load averages after the end include the evaluation itself (10 threads,
40,127.0 s of process CPU time in 4,668.5 s of wall time); the load during the evaluation was not recorded. This may
affect the measured time. In this run the new states reproduced the development scores of the 2x2 (312 of 312); the
E00 statistics were found bit-identical to the parents by the four 2x2 runs (120 of 120 units, read by the command from
their public `controls.csv`, `delivery/bn2x2eval/NOTE.md` §1 of pull request #47).

### Time against the estimate and the cap

Wall time 4,668.5 s (1.297 hours) against the estimate of 5,236.4 s of pull request #47 (README, "Cap"): ratio 0.892.
Against the cap of 3.0 hours of wall time (10,800 s): ratio 0.432 (`derived/derive.log.txt` line 3). One execution; the
time holds for the conditions above.

## Controls

The eight rows of `controls.csv`, all passed (value 1), are repeated in `derived/controls_summary.csv`: the registration
record; E00 units reproduced exactly from the `units.csv` of the two earlier evaluations (20261121-ARCHEVAL-332fbdf and
20261124-ANETEVAL-7c22b1a, by SHA-256); E00 checkpoints equal to those of the 2x2 (120 units); E00 statistics
bit-identical to the parents (120 of 120 units for each of the statistics, the stored statistics and the development
scores, as recorded in the `controls.csv` of the four 2x2 runs; reported, not a gate); ResNet-18 copies identical (24 units: for ResNet-18, E01 = E00 and E11 = E10 by construction); Monte Carlo scale
rows (45 quantities); guardian at 0.5 (120 units, 4 cells, 5 networks); checks before the results (configuration
unchanged, code 20, trial runs 4, evaluations 2).

Test frames per fold: 3,242, 3,114, 3,439, 2,819 (total 12,614); attack 1,819, 1,744, 2,052, 1,894; bona fide 1,423,
1,370, 1,387, 925 (`derived/derive.log.txt` line 10). Units deciding every test frame bona fide, or every frame attack,
at 0.5: 0 in every network, patience and cell (`one_class_*.csv`).

## Results: LivenessNet and ResNet-18 (pull request #43)

Effects within a unit: A = m(E10) - m(E00), D = m(E01) - m(E00), I = m(E11) - m(E10) - m(E01) + m(E00). For ResNet-18
D = I = 0 by construction; their interval is [0, 0] ("identically zero"). "Units +/-/0": units with a positive,
negative, zero ACER effect. The twelve values per unit (registered §6.1, "all twelve values reported") are the rows
`fold<k>_seed<s>` of `effects_*.csv` and `gaps_*.csv` of the evaluation; `derived/effects_summary_*.csv` and
`derived/gaps_summary_*.csv` give their counts by sign, their minimum and their maximum.

### Effects, patience 4 (primary)

| network | effect | ACER mean [95% interval] | vs zero | APCER mean [95% interval] | vs zero | BPCER mean [95% interval] | vs zero | ACER units +/-/0 |
|---|---|---|---|---|---|---|---|---|
| LivenessNet | A | -1.89 [-3.09, -0.66] | below zero | -1.66 [-2.63, -0.38] | below zero | -2.12 [-4.74, -0.23] | below zero | 2/10/0 |
| LivenessNet | D | 0.32 [-0.25, 0.85] | contains zero | -0.20 [-1.03, 0.56] | contains zero | 0.85 [0.24, 1.58] | above zero | 5/7/0 |
| LivenessNet | I | -0.20 [-0.48, -0.01] | below zero | -0.86 [-1.33, -0.39] | below zero | 0.46 [0.02, 0.76] | above zero | 5/7/0 |
| ResNet-18 | A | -2.37 [-5.71, 2.44] | contains zero | 5.07 [3.15, 7.50] | above zero | -9.81 [-16.89, -0.21] | below zero | 6/6/0 |
| ResNet-18 | D | 0.00 [0.00, 0.00] | identically zero | 0.00 [0.00, 0.00] | identically zero | 0.00 [0.00, 0.00] | identically zero | 0/0/12 |
| ResNet-18 | I | 0.00 [0.00, 0.00] | identically zero | 0.00 [0.00, 0.00] | identically zero | 0.00 [0.00, 0.00] | identically zero | 0/0/12 |

### Effects, patience 12 (descriptive)

| network | effect | ACER mean [95% interval] | vs zero | APCER mean [95% interval] | vs zero | BPCER mean [95% interval] | vs zero | ACER units +/-/0 |
|---|---|---|---|---|---|---|---|---|
| LivenessNet | A | -1.02 [-1.82, 0.07] | contains zero | -0.56 [-1.97, 1.32] | contains zero | -1.49 [-2.13, -0.33] | below zero | 2/10/0 |
| LivenessNet | D | -0.48 [-0.99, 0.04] | contains zero | -1.53 [-2.37, -0.56] | below zero | 0.57 [0.23, 0.77] | above zero | 5/7/0 |
| LivenessNet | I | 0.29 [0.04, 0.44] | above zero | 0.09 [-0.31, 0.42] | contains zero | 0.49 [0.12, 0.70] | above zero | 7/5/0 |
| ResNet-18 | A | -1.64 [-4.02, 2.00] | contains zero | 4.35 [1.89, 7.47] | above zero | -7.63 [-12.61, -0.21] | below zero | 4/8/0 |
| ResNet-18 | D | 0.00 [0.00, 0.00] | identically zero | 0.00 [0.00, 0.00] | identically zero | 0.00 [0.00, 0.00] | identically zero | 0/0/12 |
| ResNet-18 | I | 0.00 [0.00, 0.00] | identically zero | 0.00 [0.00, 0.00] | identically zero | 0.00 [0.00, 0.00] | identically zero | 0/0/12 |

### Gap ResNet-18 minus LivenessNet and differences of the gaps (registered §6.2)

G(cell) = m_ResNet-18(cell) - m_LivenessNet(cell) on the same unit; the three differences of the gaps are the effects of
ResNet-18 minus those of LivenessNet. The interval of G(cell) is a choice of the author (§6.2 does not state one).

Patience 4 (primary):

| network | quantity | ACER mean [95% interval] | vs zero | APCER mean [95% interval] | vs zero | BPCER mean [95% interval] | vs zero |
|---|---|---|---|---|---|---|---|
| ResNet-18 | G(E00) | -6.07 [-12.61, 5.33] | contains zero | 15.56 [5.02, 33.20] | above zero | -27.71 [-43.53, -8.65] | below zero |
| ResNet-18 | G(E10) | -6.55 [-14.36, 7.68] | contains zero | 22.29 [11.36, 40.34] | above zero | -35.40 [-55.54, -11.31] | below zero |
| ResNet-18 | G(E01) | -6.40 [-12.98, 5.16] | contains zero | 15.77 [5.26, 33.29] | above zero | -28.56 [-44.53, -9.06] | below zero |
| ResNet-18 | G(E11) | -6.67 [-14.39, 7.70] | contains zero | 23.36 [12.49, 41.14] | above zero | -36.70 [-56.86, -12.04] | below zero |
| ResNet-18 | augmentation difference of the gaps | -0.48 [-4.59, 4.95] | contains zero | 6.73 [4.59, 9.40] | above zero | -7.69 [-15.29, 3.22] | contains zero |
| ResNet-18 | dropout difference of the gaps | -0.32 [-0.85, 0.25] | contains zero | 0.20 [-0.56, 1.03] | contains zero | -0.85 [-1.58, -0.24] | below zero |
| ResNet-18 | interaction difference of the gaps | 0.20 [0.01, 0.48] | above zero | 0.86 [0.39, 1.33] | above zero | -0.46 [-0.76, -0.02] | below zero |

Patience 12 (descriptive):

| network | quantity | ACER mean [95% interval] | vs zero | APCER mean [95% interval] | vs zero | BPCER mean [95% interval] | vs zero |
|---|---|---|---|---|---|---|---|
| ResNet-18 | G(E00) | -3.60 [-10.13, 6.93] | contains zero | 16.80 [7.47, 33.81] | above zero | -24.01 [-39.59, -8.61] | below zero |
| ResNet-18 | G(E10) | -4.22 [-11.79, 8.21] | contains zero | 21.72 [11.58, 39.06] | above zero | -30.16 [-49.01, -10.26] | below zero |
| ResNet-18 | G(E01) | -3.12 [-9.64, 7.29] | contains zero | 18.34 [9.22, 34.76] | above zero | -24.58 [-40.19, -9.04] | below zero |
| ResNet-18 | G(E11) | -4.03 [-11.59, 8.31] | contains zero | 23.16 [13.31, 39.89] | above zero | -31.22 [-50.20, -10.78] | below zero |
| ResNet-18 | augmentation difference of the gaps | -0.62 [-3.53, 3.00] | contains zero | 4.91 [2.00, 8.33] | above zero | -6.15 [-10.77, 0.36] | contains zero |
| ResNet-18 | dropout difference of the gaps | 0.48 [-0.04, 0.99] | contains zero | 1.53 [0.56, 2.37] | above zero | -0.57 [-0.77, -0.23] | below zero |
| ResNet-18 | interaction difference of the gaps | -0.29 [-0.44, -0.04] | below zero | -0.09 [-0.42, 0.31] | contains zero | -0.49 [-0.70, -0.12] | below zero |

### Means per cell (descriptive)

Means of the cell metrics over the twelve units, without intervals (choice of the author; the analysis registers the
effects and the gaps). E00 is the re-estimated state already evaluated in 20261121-ARCHEVAL-332fbdf (equal, unit by unit, to the rows of
`units.csv` of 20261124-ANETEVAL-7c22b1a; `derived/derive.log.txt` line 11).

Patience 4:

| network | cell | APCER | BPCER | ACER |
|---|---|---|---|---|
| LivenessNet | E00 | 21.15 | 39.40 | 30.28 |
| LivenessNet | E10 | 19.49 | 37.27 | 28.38 |
| LivenessNet | E01 | 20.95 | 40.24 | 30.60 |
| LivenessNet | E11 | 18.43 | 38.58 | 28.50 |
| ResNet-18 | E00 | 36.72 | 11.69 | 24.20 |
| ResNet-18 | E10 | 41.78 | 1.88 | 21.83 |
| ResNet-18 | E01 | 36.72 | 11.69 | 24.20 |
| ResNet-18 | E11 | 41.78 | 1.88 | 21.83 |

Patience 12:

| network | cell | APCER | BPCER | ACER |
|---|---|---|---|---|
| LivenessNet | E00 | 18.12 | 36.94 | 27.53 |
| LivenessNet | E10 | 17.55 | 35.45 | 26.50 |
| LivenessNet | E01 | 16.58 | 37.51 | 27.05 |
| LivenessNet | E11 | 16.11 | 36.51 | 26.31 |
| ResNet-18 | E00 | 34.92 | 12.93 | 23.92 |
| ResNet-18 | E10 | 39.27 | 5.29 | 22.28 |
| ResNet-18 | E01 | 34.92 | 12.93 | 23.92 |
| ResNet-18 | E11 | 39.27 | 5.29 | 22.28 |

### Monte Carlo comparison (patience 4; a comparison across partitions, descriptive only)

Each mean test effect next to the development s_MC (not reduced for the mean) and |H-bar|/2 of the 2x2 run `p4-24`
(registered §1 and §6.4; `dev_s_mc_pp` and `dev_abs_h_bar_half_pp`): ratio = |mean test effect| / s_MC; "mean within" is
1 when |mean test effect| <= 2 s_MC and 0 otherwise; with s_MC = 0 the ratio is NA and the label is 1 for a zero effect,
NA otherwise. "Units within / not / NA" counts the labels of the twelve unit rows. The test and the development are
different partitions of the data. s_MC and |H-bar|/2 are shown to 4 decimals, the other values to 2 (Python formatting
of the values stored in the CSV files; the full values are in `derived/montecarlo_test_summary_*.csv`).

| network | metric | effect | mean test effect | dev s_MC | dev abs(H-bar)/2 | ratio | mean within | units within / not / NA |
|---|---|---|---|---|---|---|---|---|
| LivenessNet | ACER | A | -1.89 | 0.0625 | 0.0104 | 30.28 | 0 | 1/11/0 |
| LivenessNet | ACER | D | 0.32 | 0.0722 | 0.0208 | 4.47 | 0 | 1/11/0 |
| LivenessNet | ACER | I | -0.20 | 0.0807 | 0.0104 | 2.50 | 0 | 4/8/0 |
| LivenessNet | APCER | A | -1.66 | 0.1021 | 0.0000 | 16.29 | 0 | 1/11/0 |
| LivenessNet | APCER | D | -0.20 | 0.1443 | 0.0417 | 1.40 | 1 | 1/11/0 |
| LivenessNet | APCER | I | -0.86 | 0.1614 | 0.0208 | 5.34 | 0 | 4/8/0 |
| LivenessNet | BPCER | A | -2.12 | 0.0722 | 0.0208 | 29.41 | 0 | 3/9/0 |
| LivenessNet | BPCER | D | 0.85 | 0.0000 | 0.0000 | NA | NA | 2/0/10 |
| LivenessNet | BPCER | I | 0.46 | 0.0000 | 0.0000 | NA | NA | 1/0/11 |
| ResNet-18 | ACER | A | -2.37 | 0.0000 | 0.0000 | NA | NA | 0/0/12 |
| ResNet-18 | ACER | D | 0.00 | 0.0000 | 0.0000 | NA | 1 | 12/0/0 |
| ResNet-18 | ACER | I | 0.00 | 0.0000 | 0.0000 | NA | 1 | 12/0/0 |
| ResNet-18 | APCER | A | 5.07 | 0.0000 | 0.0000 | NA | NA | 0/0/12 |
| ResNet-18 | APCER | D | 0.00 | 0.0000 | 0.0000 | NA | 1 | 12/0/0 |
| ResNet-18 | APCER | I | 0.00 | 0.0000 | 0.0000 | NA | 1 | 12/0/0 |
| ResNet-18 | BPCER | A | -9.81 | 0.0000 | 0.0000 | NA | NA | 6/0/6 |
| ResNet-18 | BPCER | D | 0.00 | 0.0000 | 0.0000 | NA | 1 | 12/0/0 |
| ResNet-18 | BPCER | I | 0.00 | 0.0000 | 0.0000 | NA | 1 | 12/0/0 |

## Results: the three AttackNets (pull request #44)

Same definitions. Gaps are each AttackNet minus LivenessNet on the same unit (extension note §5 point 1); there is no
gap against ResNet-18 and none between two AttackNets. No CSV file written by the evaluation or by `derive.py` holds
result rows of networks of both registrations (`_arch` and `_anet` files); `controls.csv` and
`derived/controls_summary.csv` hold the eight controls of the whole evaluation, with no network rows; `results.json` has
one section per registration besides the fields of the whole evaluation, and `report.md` one table per registration.
The input copy of `units.csv` of 20261124-ANETEVAL-7c22b1a (`inputs/`) is a byte copy of an earlier publication with
the five networks.

### Effects, patience 4 (primary)

| network | effect | ACER mean [95% interval] | vs zero | APCER mean [95% interval] | vs zero | BPCER mean [95% interval] | vs zero | ACER units +/-/0 |
|---|---|---|---|---|---|---|---|---|
| AttackNetV1 | A | -4.72 [-6.95, -0.52] | below zero | -2.51 [-4.55, -0.27] | below zero | -6.94 [-11.15, 0.95] | contains zero | 4/8/0 |
| AttackNetV1 | D | -0.90 [-2.87, 2.37] | contains zero | -1.25 [-1.91, -0.49] | below zero | -0.56 [-4.44, 5.85] | contains zero | 4/8/0 |
| AttackNetV1 | I | 1.01 [-1.41, 2.61] | contains zero | 0.17 [-0.66, 0.81] | contains zero | 1.85 [-3.01, 5.16] | contains zero | 5/7/0 |
| AttackNetV2_1 | A | -4.53 [-7.77, -0.69] | below zero | 2.05 [-0.45, 5.60] | contains zero | -11.11 [-16.74, -4.64] | below zero | 1/11/0 |
| AttackNetV2_1 | D | 0.86 [-1.82, 3.04] | contains zero | -6.84 [-10.28, -4.33] | below zero | 8.56 [3.31, 12.06] | above zero | 7/5/0 |
| AttackNetV2_1 | I | 2.63 [-0.24, 4.98] | contains zero | -2.21 [-4.89, 0.19] | contains zero | 7.48 [1.49, 12.37] | above zero | 9/3/0 |
| AttackNetV2_2 | A | -4.22 [-8.49, -1.03] | below zero | -1.67 [-4.14, -0.40] | below zero | -6.78 [-15.84, -0.18] | below zero | 2/10/0 |
| AttackNetV2_2 | D | -0.67 [-1.75, 1.37] | contains zero | -0.35 [-1.28, 1.26] | contains zero | -0.99 [-3.87, 3.42] | contains zero | 6/6/0 |
| AttackNetV2_2 | I | 2.05 [0.47, 3.66] | above zero | 1.31 [0.62, 2.04] | above zero | 2.79 [-0.04, 5.77] | contains zero | 9/3/0 |

### Effects, patience 12 (descriptive)

| network | effect | ACER mean [95% interval] | vs zero | APCER mean [95% interval] | vs zero | BPCER mean [95% interval] | vs zero | ACER units +/-/0 |
|---|---|---|---|---|---|---|---|---|
| AttackNetV1 | A | -5.16 [-8.13, -0.91] | below zero | -3.06 [-4.98, -1.08] | below zero | -7.27 [-12.74, 0.80] | contains zero | 3/9/0 |
| AttackNetV1 | D | -1.84 [-3.47, 0.37] | contains zero | -0.30 [-0.75, 0.08] | contains zero | -3.38 [-6.43, 0.87] | contains zero | 4/8/0 |
| AttackNetV1 | I | 1.85 [-0.40, 3.84] | contains zero | -0.03 [-0.28, 0.22] | contains zero | 3.74 [-0.75, 7.79] | contains zero | 7/5/0 |
| AttackNetV2_1 | A | -3.43 [-6.54, -0.41] | below zero | 1.31 [-0.64, 4.45] | contains zero | -8.16 [-13.70, -2.79] | below zero | 2/10/0 |
| AttackNetV2_1 | D | 0.74 [-2.12, 2.99] | contains zero | -6.49 [-9.71, -4.08] | below zero | 7.98 [2.37, 11.61] | above zero | 7/5/0 |
| AttackNetV2_1 | I | 1.96 [-0.47, 4.25] | contains zero | -1.67 [-4.04, 0.41] | contains zero | 5.59 [-0.0038, 10.53] | contains zero | 8/4/0 |
| AttackNetV2_2 | A | -5.60 [-10.81, -1.61] | below zero | -0.94 [-1.79, 0.03] | contains zero | -10.26 [-21.37, -1.91] | below zero | 0/12/0 |
| AttackNetV2_2 | D | 0.28 [-0.67, 0.90] | contains zero | 0.38 [0.15, 0.83] | above zero | 0.19 [-1.85, 1.53] | contains zero | 7/5/0 |
| AttackNetV2_2 | I | 1.20 [-0.28, 3.35] | contains zero | -0.33 [-1.01, 0.10] | contains zero | 2.74 [-0.14, 7.09] | contains zero | 8/4/0 |

### Gaps against LivenessNet and differences of the gaps

Patience 4 (primary):

| network | quantity | ACER mean [95% interval] | vs zero | APCER mean [95% interval] | vs zero | BPCER mean [95% interval] | vs zero |
|---|---|---|---|---|---|---|---|
| AttackNetV1 | G(E00) | 11.39 [4.62, 17.60] | above zero | 29.87 [21.15, 40.00] | above zero | -7.08 [-19.91, 1.97] | contains zero |
| AttackNetV1 | G(E10) | 8.56 [2.05, 15.38] | above zero | 29.02 [20.99, 38.49] | above zero | -11.89 [-24.53, -2.08] | below zero |
| AttackNetV1 | G(E01) | 10.17 [4.01, 17.25] | above zero | 28.83 [20.27, 38.74] | above zero | -8.49 [-17.59, -0.03] | below zero |
| AttackNetV1 | G(E11) | 8.55 [2.62, 15.23] | above zero | 29.01 [20.57, 38.34] | above zero | -11.91 [-22.23, -2.88] | below zero |
| AttackNetV1 | augmentation difference of the gaps | -2.83 [-4.85, 1.12] | contains zero | -0.85 [-2.38, 0.53] | contains zero | -4.81 [-8.51, 2.72] | contains zero |
| AttackNetV1 | dropout difference of the gaps | -1.22 [-3.20, 2.18] | contains zero | -1.04 [-2.02, -0.01] | below zero | -1.41 [-5.35, 5.15] | contains zero |
| AttackNetV1 | interaction difference of the gaps | 1.21 [-1.22, 2.92] | contains zero | 1.03 [0.03, 1.73] | above zero | 1.39 [-3.44, 4.84] | contains zero |
| AttackNetV2_1 | G(E00) | 12.73 [8.89, 16.77] | above zero | 31.20 [25.35, 37.70] | above zero | -5.75 [-13.53, 0.64] | contains zero |
| AttackNetV2_1 | G(E10) | 10.09 [4.55, 15.61] | above zero | 34.91 [30.07, 40.57] | above zero | -14.74 [-26.93, -4.39] | below zero |
| AttackNetV2_1 | G(E01) | 13.26 [8.11, 17.66] | above zero | 24.56 [18.90, 29.70] | above zero | 1.96 [-6.19, 8.60] | contains zero |
| AttackNetV2_1 | G(E11) | 13.46 [8.75, 17.25] | above zero | 26.93 [21.83, 31.87] | above zero | -0.01 [-8.40, 5.80] | contains zero |
| AttackNetV2_1 | augmentation difference of the gaps | -2.64 [-5.73, 1.01] | contains zero | 3.71 [0.98, 7.53] | above zero | -8.99 [-14.16, -3.16] | below zero |
| AttackNetV2_1 | dropout difference of the gaps | 0.54 [-2.05, 2.63] | contains zero | -6.64 [-10.46, -3.98] | below zero | 7.71 [2.84, 10.63] | above zero |
| AttackNetV2_1 | interaction difference of the gaps | 2.84 [0.0017, 5.22] | above zero | -1.35 [-3.92, 0.96] | contains zero | 7.02 [1.33, 11.83] | above zero |
| AttackNetV2_2 | G(E00) | 6.22 [1.49, 11.27] | above zero | 21.31 [15.82, 27.73] | above zero | -8.87 [-19.06, -1.20] | below zero |
| AttackNetV2_2 | G(E10) | 3.89 [-3.73, 10.18] | contains zero | 21.31 [14.35, 27.93] | above zero | -13.52 [-30.97, -2.77] | below zero |
| AttackNetV2_2 | G(E01) | 5.23 [0.08, 11.49] | above zero | 21.16 [15.51, 27.68] | above zero | -10.71 [-21.18, -0.16] | below zero |
| AttackNetV2_2 | G(E11) | 5.15 [-1.10, 11.13] | contains zero | 23.33 [17.30, 29.33] | above zero | -13.03 [-27.08, -2.82] | below zero |
| AttackNetV2_2 | augmentation difference of the gaps | -2.33 [-6.51, 0.31] | contains zero | -0.0048 [-3.68, 1.86] | contains zero | -4.65 [-12.98, 0.80] | contains zero |
| AttackNetV2_2 | dropout difference of the gaps | -0.99 [-2.01, 1.00] | contains zero | -0.15 [-1.40, 1.65] | contains zero | -1.84 [-4.68, 2.59] | contains zero |
| AttackNetV2_2 | interaction difference of the gaps | 2.25 [0.74, 3.86] | above zero | 2.18 [1.32, 2.98] | above zero | 2.33 [-0.31, 5.29] | contains zero |

Patience 12 (descriptive):

| network | quantity | ACER mean [95% interval] | vs zero | APCER mean [95% interval] | vs zero | BPCER mean [95% interval] | vs zero |
|---|---|---|---|---|---|---|---|
| AttackNetV1 | G(E00) | 11.71 [3.63, 20.06] | above zero | 31.69 [23.83, 41.11] | above zero | -8.26 [-23.29, 6.15] | contains zero |
| AttackNetV1 | G(E10) | 7.57 [-0.03, 15.83] | contains zero | 29.19 [21.63, 38.18] | above zero | -14.05 [-27.98, -1.84] | below zero |
| AttackNetV1 | G(E01) | 10.35 [1.97, 19.62] | above zero | 32.91 [24.95, 42.28] | above zero | -12.21 [-26.83, 2.32] | contains zero |
| AttackNetV1 | G(E11) | 7.77 [-0.04, 16.35] | contains zero | 30.30 [22.67, 39.09] | above zero | -14.75 [-29.00, -1.26] | below zero |
| AttackNetV1 | augmentation difference of the gaps | -4.14 [-6.93, -0.08] | below zero | -2.49 [-3.51, -1.61] | below zero | -5.78 [-11.56, 2.21] | contains zero |
| AttackNetV1 | dropout difference of the gaps | -1.36 [-3.10, 0.88] | contains zero | 1.23 [0.28, 2.15] | above zero | -3.95 [-7.01, 0.35] | contains zero |
| AttackNetV1 | interaction difference of the gaps | 1.56 [-0.67, 3.65] | contains zero | -0.12 [-0.58, 0.31] | contains zero | 3.25 [-1.22, 7.42] | contains zero |
| AttackNetV2_1 | G(E00) | 13.69 [10.09, 17.24] | above zero | 32.88 [27.10, 38.67] | above zero | -5.50 [-12.65, -0.22] | below zero |
| AttackNetV2_1 | G(E10) | 11.29 [5.30, 16.68] | above zero | 34.75 [30.09, 39.23] | above zero | -12.17 [-24.75, -2.25] | below zero |
| AttackNetV2_1 | G(E01) | 14.91 [9.69, 19.38] | above zero | 27.92 [21.45, 33.56] | above zero | 1.91 [-6.07, 8.07] | contains zero |
| AttackNetV2_1 | G(E11) | 14.18 [9.18, 17.75] | above zero | 28.02 [22.57, 32.98] | above zero | 0.34 [-8.15, 5.79] | contains zero |
| AttackNetV2_1 | augmentation difference of the gaps | -2.40 [-6.22, 1.13] | contains zero | 1.87 [-1.05, 6.09] | contains zero | -6.67 [-12.55, -1.68] | below zero |
| AttackNetV2_1 | dropout difference of the gaps | 1.22 [-1.81, 3.63] | contains zero | -4.96 [-8.72, -2.19] | below zero | 7.41 [1.89, 11.28] | above zero |
| AttackNetV2_1 | interaction difference of the gaps | 1.67 [-0.70, 4.03] | contains zero | -1.77 [-3.84, 0.10] | contains zero | 5.10 [-0.28, 10.00] | contains zero |
| AttackNetV2_2 | G(E00) | 8.82 [4.89, 12.84] | above zero | 22.55 [17.13, 28.30] | above zero | -4.90 [-12.50, 2.13] | contains zero |
| AttackNetV2_2 | G(E10) | 4.25 [-3.33, 10.37] | contains zero | 22.17 [15.58, 28.10] | above zero | -13.67 [-29.66, -3.47] | below zero |
| AttackNetV2_2 | G(E01) | 9.59 [5.22, 13.89] | above zero | 24.46 [19.04, 30.09] | above zero | -5.29 [-13.99, 2.41] | contains zero |
| AttackNetV2_2 | G(E11) | 5.93 [-0.63, 11.45] | contains zero | 23.66 [17.06, 29.43] | above zero | -11.81 [-24.86, -3.16] | below zero |
| AttackNetV2_2 | augmentation difference of the gaps | -4.57 [-10.30, -0.44] | below zero | -0.38 [-2.22, 0.94] | contains zero | -8.77 [-20.44, -0.21] | below zero |
| AttackNetV2_2 | dropout difference of the gaps | 0.76 [-0.41, 1.65] | contains zero | 1.91 [0.90, 2.81] | above zero | -0.39 [-2.46, 1.13] | contains zero |
| AttackNetV2_2 | interaction difference of the gaps | 0.91 [-0.53, 3.16] | contains zero | -0.42 [-1.14, 0.01] | contains zero | 2.25 [-0.62, 6.73] | contains zero |

### Means per cell (descriptive)

Patience 4:

| network | cell | APCER | BPCER | ACER |
|---|---|---|---|---|
| AttackNetV1 | E00 | 51.02 | 32.32 | 41.67 |
| AttackNetV1 | E10 | 48.51 | 25.38 | 36.95 |
| AttackNetV1 | E01 | 49.78 | 31.76 | 40.77 |
| AttackNetV1 | E11 | 47.44 | 26.67 | 37.06 |
| AttackNetV2_1 | E00 | 52.35 | 33.65 | 43.00 |
| AttackNetV2_1 | E10 | 54.40 | 22.54 | 38.47 |
| AttackNetV2_1 | E01 | 45.51 | 42.21 | 43.86 |
| AttackNetV2_1 | E11 | 45.35 | 38.57 | 41.96 |
| AttackNetV2_2 | E00 | 42.46 | 30.53 | 36.50 |
| AttackNetV2_2 | E10 | 40.80 | 23.76 | 32.28 |
| AttackNetV2_2 | E01 | 42.11 | 29.54 | 35.82 |
| AttackNetV2_2 | E11 | 41.76 | 25.55 | 33.66 |

Patience 12:

| network | cell | APCER | BPCER | ACER |
|---|---|---|---|---|
| AttackNetV1 | E00 | 49.80 | 28.67 | 39.24 |
| AttackNetV1 | E10 | 46.74 | 21.40 | 34.07 |
| AttackNetV1 | E01 | 49.50 | 25.30 | 37.40 |
| AttackNetV1 | E11 | 46.41 | 21.76 | 34.09 |
| AttackNetV2_1 | E00 | 50.99 | 31.44 | 41.21 |
| AttackNetV2_1 | E10 | 52.30 | 23.28 | 37.79 |
| AttackNetV2_1 | E01 | 44.50 | 39.42 | 41.96 |
| AttackNetV2_1 | E11 | 44.14 | 36.85 | 40.49 |
| AttackNetV2_2 | E00 | 40.66 | 32.03 | 36.35 |
| AttackNetV2_2 | E10 | 39.72 | 21.78 | 30.75 |
| AttackNetV2_2 | E01 | 41.04 | 32.22 | 36.63 |
| AttackNetV2_2 | E11 | 39.77 | 24.71 | 32.24 |

### Monte Carlo comparison (patience 4; development s_MC of the 2x2 run `p4-36`; descriptive only)

| network | metric | effect | mean test effect | dev s_MC | dev abs(H-bar)/2 | ratio | mean within | units within / not / NA |
|---|---|---|---|---|---|---|---|---|
| AttackNetV1 | ACER | A | -4.72 | 0.0722 | 0.0208 | 65.45 | 0 | 0/12/0 |
| AttackNetV1 | ACER | D | -0.90 | 0.0000 | 0.0000 | NA | NA | 0/0/12 |
| AttackNetV1 | ACER | I | 1.01 | 0.0955 | 0.0104 | 10.60 | 0 | 2/10/0 |
| AttackNetV1 | APCER | A | -2.51 | 0.1443 | 0.0417 | 17.39 | 0 | 1/11/0 |
| AttackNetV1 | APCER | D | -1.25 | 0.0000 | 0.0000 | NA | NA | 0/0/12 |
| AttackNetV1 | APCER | I | 0.17 | 0.1768 | 0.0417 | 0.97 | 1 | 5/7/0 |
| AttackNetV1 | BPCER | A | -6.94 | 0.0000 | 0.0000 | NA | NA | 0/0/12 |
| AttackNetV1 | BPCER | D | -0.56 | 0.0000 | 0.0000 | NA | NA | 2/0/10 |
| AttackNetV1 | BPCER | I | 1.85 | 0.0722 | 0.0208 | 25.67 | 0 | 2/10/0 |
| AttackNetV2_1 | ACER | A | -4.53 | 0.0807 | 0.0313 | 56.18 | 0 | 0/12/0 |
| AttackNetV2_1 | ACER | D | 0.86 | 0.0884 | 0.0417 | 9.72 | 0 | 0/12/0 |
| AttackNetV2_1 | ACER | I | 2.63 | 1.1637 | 0.3125 | 2.26 | 0 | 4/8/0 |
| AttackNetV2_1 | APCER | A | 2.05 | 0.1614 | 0.0625 | 12.69 | 0 | 1/11/0 |
| AttackNetV2_1 | APCER | D | -6.84 | 0.0000 | 0.0000 | NA | NA | 0/0/12 |
| AttackNetV2_1 | APCER | I | -2.21 | 0.1021 | 0.0417 | 21.63 | 0 | 0/12/0 |
| AttackNetV2_1 | BPCER | A | -11.11 | 0.0000 | 0.0000 | NA | NA | 1/0/11 |
| AttackNetV2_1 | BPCER | D | 8.56 | 0.1768 | 0.0833 | 48.41 | 0 | 4/8/0 |
| AttackNetV2_1 | BPCER | I | 7.48 | 2.3251 | 0.5833 | 3.22 | 0 | 6/6/0 |
| AttackNetV2_2 | ACER | A | -4.22 | 0.0884 | 0.0208 | 47.76 | 0 | 0/12/0 |
| AttackNetV2_2 | ACER | D | -0.67 | 0.0000 | 0.0000 | NA | NA | 0/0/12 |
| AttackNetV2_2 | ACER | I | 2.05 | 0.3853 | 0.0625 | 5.33 | 0 | 2/10/0 |
| AttackNetV2_2 | APCER | A | -1.67 | 0.1768 | 0.0417 | 9.43 | 0 | 4/8/0 |
| AttackNetV2_2 | APCER | D | -0.35 | 0.0000 | 0.0000 | NA | NA | 0/0/12 |
| AttackNetV2_2 | APCER | I | 1.31 | 0.7430 | 0.1667 | 1.77 | 1 | 9/3/0 |
| AttackNetV2_2 | BPCER | A | -6.78 | 0.0000 | 0.0000 | NA | NA | 0/0/12 |
| AttackNetV2_2 | BPCER | D | -0.99 | 0.0000 | 0.0000 | NA | NA | 0/0/12 |
| AttackNetV2_2 | BPCER | I | 2.79 | 0.1768 | 0.0417 | 15.79 | 0 | 2/10/0 |

## Invalid draws

The same 10,000 draws serve every network, cell, effect, gap and patience. A draw is valid for a metric when the
weighted denominators it needs are positive in every one of the twelve units (ACER: both classes, the registered rule;
APCER: attack; BPCER: bona fide, the variant of the registered note). Invalid draws, the same in every row of a metric:
ACER 924 (valid 9,076), APCER 654 (valid 9,346), BPCER 693 (valid 9,307) (`valid_draws`, `invalid_draws` of
`derived/effects_summary_*.csv` and `derived/gaps_summary_*.csv`). No estimate lies outside its own interval (258 mean rows;
`derived/derive.log.txt` line 13).

## Figure (registered §6.5)

`figures/figure_arch.png` and `.pdf` (LivenessNet, ResNet-18) and `figures/figure_anet.png` and `.pdf` (the three
AttackNets), drawn by `make_figure.py` only from `figure_data_arch.csv` and `figure_data_anet.csv`: per unit, A, D and
E11 - E00 in ACER against the restored epoch, patience 4 filled, patience 12 open; where the two patiences give the same
value the filled marker sits inside the open one. The three series are drawn at epoch - 0.18 (A), at the epoch (D) and at
epoch + 0.18 (E11 - E00), for legibility only. In 15 of the 24 network-unit pairs of `figure_data_arch.csv` and in 27
of the 36 of `figure_data_anet.csv` the two patiences have the same restored epoch and the same three values. The
coefficient 0.99^(88 e) is written as the labels of a secondary horizontal axis on top (choice of the author; there is
one vertical axis). The per-layer moment discrepancies of §6.5 are development quantities already public in
`layers.csv` of the 2x2 runs and are not drawn again.

![LivenessNet and ResNet-18](figures/figure_arch.png)

![The three AttackNets](figures/figure_anet.png)

## Recomputation from the public files

`derive.py` (Python standard library and NumPy) reads `runs/20261202-BN2X2EVAL-e695eba/` and `inputs/` (byte copies of
seven files of three published folders, each checked against its SHA-256: the `cells.csv` of the four complete 2x2 runs
and the `montecarlo.csv` of the two at patience 4, from `research/pad-arch-bn-factorial-results/` and
`research/pad-anet-bn-factorial-results/`, pull requests #45 and #46 at commits `fcb0ec3` and `56d8080`; `units.csv`
of 20261124-ANETEVAL-7c22b1a from `research/pad-attacknet-eval-results/`, pull request #41 at commit `3602353`). The
three pull requests are open, not merged: `research/pad-2026` at `78f2bc4` does not contain these three folders. It recomputes from the error counts and denominators of `units_*.csv` every
metric, every effect and gap per unit, every mean, the one-class counts, the figure data and the Monte Carlo comparison,
and compares them with the evaluation files, `results.json` and `report.md`: 6,681 numeric values, all bit-identical,
and 813 NA fields NA in both (`derived/derive.log.txt` line 20). It writes the nine tables of `derived/`: `effects_summary`, `gaps_summary`, `cell_means` and
`montecarlo_test_summary`, each in one file per registration (`_arch`, `_anet`), and `controls_summary.csv`. Any difference
stops it with a message beginning "STOP:".

The bootstrap intervals are not recomputed here: they need the per-frame test scores and the identifiers, which are
restricted. Of the intervals `derive.py` checks the form (valid + invalid = 10,000, low <= high, the same invalid counts
per metric in every row, [0, 0] where the quantity is zero by construction) and the equality of every file that repeats
them.

Tests (outputs in `test_logs/`):

- `check_derive.py`: 72 tests on a synthetic fixture with three units (so that a mean differs from a median), whose
  expected values are written in the test and not imported from `derive.py`; besides one test per stop condition, the
  clauses of the compound conditions on the draws, the interval, the mean rows, the reproduction rows and
  `conditions.txt` have tests of their own, and the outputs (one file per registration, counts by sign, counts of the
  Monte Carlo labels per block, interval labels at the boundaries, the count of bit-identical values, line endings) are
  checked against values computed in the test;
  `RESULT: PASS`.
- `check_derive_stops.py`: disables, one at a time, each of the 54 stop conditions of `derive.py` (53 calls of `stop()`
  and the usage message) and runs `check_derive.py` on the copy; 54 of 54 make the suite fail, `RESULT: PASS`.
- `check_make_figure.py`: 7 tests (the four files with PNG and PDF signatures and no date or software name in the
  metadata, the same bytes twice, a stop for a missing column, an unexpected network, a wrong number of rows, a
  non-finite value, and the usage message), `RESULT: PASS`.
- `make_figure.txt`: the run of `make_figure.py` that wrote `figures/`.

Commands, from this folder (Python 3.11, NumPy; matplotlib for the figure):

```
python -I -B derive.py runs inputs <output folder>
python -I -B check_derive.py
python -I -B check_derive_stops.py
python -I -B check_make_figure.py
python -I -B make_figure.py runs/20261202-BN2X2EVAL-e695eba/public <output folder>
shasum -a 256 -c SHA256SUMS
```

## Limits

- E00 and the new states were scored by two different processes: the E00 test scores are those of the earlier
  evaluations 20261121-ARCHEVAL-332fbdf (LivenessNet, ResNet-18) and 20261124-ANETEVAL-7c22b1a (AttackNets), read from
  their files; the new states were scored by this command. Continuity rests on the dev reproduction (312 of 312), on the
  equality of the test frame identifiers, labels and group identifiers (`subject_id`) with every E00 file of the fold, and on the checkpoint
  SHA-256 (`delivery/bn2x2eval/NOTE.md` §1 of pull request #47).
- Groups: 16 identifiers, the "no answer" branch of PROTOCOL §1 and §6.3, with its declared limitation
  (`delivery/bn2x2eval/NOTE.md` §2 of pull request #47).
- The intervals are individual, with no correction for multiplicity and no simultaneous coverage.
- Patience 12 is descriptive. Its rows are not independent of the patience-4 rows (see Figure).
- The Monte Carlo comparison sets a test effect against a development scale: a comparison across partitions,
  descriptive only.
- Other processes were running at the launch (load averages above); the load during the evaluation was not recorded.
  This may affect the measured time; the dev reproduction (312 of 312, maximum absolute difference 0.0) was obtained
  in the same run.
- One execution of the command; nothing was repeated.

## Not verified

- On Linux: everything here ran on macOS (Apple M5 Pro, Python 3.11.16, NumPy 1.26.4, TensorFlow 2.15.0 for the
  evaluation, `status.json` `machine_rule`); `derive.py`, the tests and the figure were not run on another system.
- The bootstrap intervals (restricted inputs; only their form and their consistency across files are checked).
- `derive.py` checks the SHA-256 recorded for `units.csv` of 20261124-ANETEVAL-7c22b1a against its copy in `inputs/`;
  the SHA-256 recorded for `units.csv` of 20261121-ARCHEVAL-332fbdf (`677f9ec8...`) is not checked by `derive.py` (the
  file is not copied here). It is listed in `research/pad-arch-eval-results/runs/20261121-ARCHEVAL-332fbdf/public/SHA256SUMS`
  of `research/pad-2026` at `78f2bc4`, a check made with `git grep`, outside `derive.py`.
- The bytes of the figures were reproduced twice on the same machine with matplotlib 3.11.2; other versions of
  matplotlib may give other bytes.
- `privacy_scan.txt`: the reference sets of subject and frame identifiers are read from the frame manifests of the
  official NUAA split (train and test, 12,614 frames, 16 subjects), not from the restricted score files of this
  evaluation.

## Files

56 files, 55 of them listed in `SHA256SUMS` (all except `SHA256SUMS` itself).

| path | files | content |
|---|---|---|
| `RESULTS.md` | 1 | this text |
| `runs/20261202-BN2X2EVAL-e695eba/` | 5 | `status.json`, `run.log` (byte copies of the record); `conditions.txt` and `console.log` (written by the launch script of pull request #47; `console.log` equals `run.log` without its first line); `registration_record.json` (byte copy of the record checked by the command) |
| `runs/20261202-BN2X2EVAL-e695eba/public/` | 18 | byte copies of the public files of the evaluation, with its `SHA256SUMS` (17 files) |
| `inputs/` | 7 | byte copies of published files read by `derive.py` (paths as in their folders) |
| `derive.py`, `check_derive.py`, `check_derive_stops.py` | 3 | recomputation and its tests |
| `make_figure.py`, `check_make_figure.py` | 2 | figure and its test |
| `derived/` | 10 | the nine tables written by `derive.py` (four per registration, `_arch` and `_anet`, and `controls_summary.csv`) and its output `derive.log.txt` |
| `figures/` | 4 | `figure_arch.png`, `figure_arch.pdf`, `figure_anet.png`, `figure_anet.pdf` |
| `test_logs/` | 4 | outputs of the three test scripts and of `make_figure.py` |
| `privacy_scan.txt` | 1 | counts of matches with subject and frame identifiers and of absolute paths, per file |
| `SHA256SUMS` | 1 | SHA-256 of the other 55 files |

Not in this folder: the restricted files of the evaluation (per-frame test scores, identifier counts, their
`SHA256SUMS`) and any checkpoint.
