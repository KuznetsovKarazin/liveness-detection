# The 2x2 BN re-estimation on fitting/dev, complete runs at patience 4 and 12 (LivenessNet and ResNet-18 on NUAA): results

Card C2. Runs `20261127-ARCHBN2X2-p4-24-c9f9d70` (scope `p4-24`, the 24 checkpoints at patience 4) and
`20261128-ARCHBN2X2-p12-24-19bcaef` (scope `p12-24`, the 24 checkpoints at patience 12). Code, configuration rules and
analysis are those registered in `research/pad-arch-bn-factorial/` with pull request #43 (commit
`6695b29919d4400acd004193915d5cfaf62a0036`; the pull request is still open). In this file `NOTE.md` is
`research/pad-arch-bn-factorial/livenesslab/delivery/archbn2x2/NOTE.md`, `make_config.py` is the file next to it, and
`PROTOCOL.md` is `research/pad-arch-score-followup/PROTOCOL.md`; paths that start with `scripts/`, `delivery/` or
`results/` inside the recorded command lines are paths of the author's repository. `scripts/pad_arch_bn_factorial.py`,
`delivery/archbn2x2/make_config.py` and `NOTE.md` are published byte for byte under
`research/pad-arch-bn-factorial/livenesslab/`; the `delivery/archbn2x2/pad_arch_bn_factorial.json` published there is
the configuration of the pilot, not the one of these runs (see "Runs"). The sequence is the one of `NOTE.md` §1: "The
trial; then the public registration of code, configuration and measured time (wall and CPU); then the complete runs on
fitting/dev; then the test, with both options off in the final evaluation."

**Fitting/dev only.** No test frame was assembled or evaluated and no test score or metric was read by either run
(`public/report.md` of each run). Every number below is a fitting or development number, and the development frames
were also the early-stopping set of the checkpoints: **every development number is in-sample** (`NOTE.md` §4). The
quantities of `NOTE.md` §6.1-§6.3 and the first part of §6.5 (the figure of the test changes) are defined on the test
and are not computed here. Defined on development and reported below: §6.4, the Monte Carlo comparison, and the second
part of §6.5, the per-layer moment discrepancies. The effects table below applies the definitions of §6.1 (A, D, I per
unit, unweighted mean over the units) to the development metrics, descriptively; it is not the analysis of §6.1.

| what | where |
|---|---|
| the record of each run: `status.json`, `run.log`, `public/` (byte-for-byte copies; nothing of `restricted/`), the conditions file and the console of the launch | `runs/<run>/` |
| the summaries below and the reproduction checks | `derive.py`, its output in `derived/` (log: `derived/derive.log.txt`) |
| the synthetic checks of `derive.py` | `check_derive.py`, log `test_logs/check_derive.txt` |

## Runs

Both runs: one execution each, attempt 1 with no previous attempt, status PASS, 24 of 24 units complete, no stop
(`status.json`; `derived/runs_summary.csv`). Command line recorded by the trial in `command_line` of `status.json`, the
same in both runs: `python -I -B scripts/pad_arch_bn_factorial.py trial --config
delivery/archbn2x2/pad_arch_bn_factorial.json --out-root results/archbn2x2 --attempt 1 --i-am-authorized`. Command run
by the registered launch script, recorded in the section "command" of `conditions.txt`, the same in both runs:
`caffeinate -dims .venv/bin/python -I -B scripts/pad_arch_bn_factorial.py trial --attempt 1 --i-am-authorized` (exit 0).
Machine, versions and threads equal to the official trial `20261119-ARCHTRIAL-b8f7cca` (`machine_rule` and
`threads_rule` of `status.json`, `equal` true): Apple M5 Pro, macOS 27.2.1, Python 3.11.16, NumPy 1.26.4, TensorFlow
2.15.0, Keras 2.15.0; 10 intra-op and 10 inter-op threads, both environment variables absent.

| | `p4-24` | `p12-24` |
|---|---|---|
| started / finished | 2026-11-27T15:26:13+0100 / 2026-11-28T07:13:54+0100 | 2026-11-28T07:16:11+0100 / 2026-11-28T16:12:17+0100 |
| commit of the author's repository, work tree | `c9f9d70`, clean | `19bcaef`, clean |
| configuration SHA-256 (`config_sha256`) | `f7a501e15d0508ab44d028e997d0b60afb26929812c4201d9cbdddce6bfc82e4` | `ab7ab177f92379a369d5df5815df3aea10a414271297e78efe949ff3e199211e` |
| generated with | `make_config.py --scope p4-24 --note delivery/archbn2x2/NOTE.md` | `make_config.py --scope p12-24 --note delivery/archbn2x2/NOTE.md` |
| wall time / process CPU time (all threads) | 56,861.3 s / 344,198.9 s | 32,166.2 s / 188,830.2 s |
| peak resident memory (limit 18 GB) | 6.048 GB | 6.861 GB |
| cap (`NOTE.md` §1); wall / cap | 1,500 min; 0.632 | 820 min; 0.654 |
| updated estimate of the registration (`research/pad-arch-bn-factorial/estimate/estimate_full_runs.txt`, not in this folder; typed in `derive.py`); wall / estimate | 55,364.1 s; 1.027 | 30,205.7 s; 1.065 |

Both configurations carry in `analysis.sha256` the SHA-256 of the registered `NOTE.md`,
`3b27c4995c0218910123dad2233b499331df2e97c8929de2333623d68b78c153`: the note, §6 included, has not changed since the
registration. Against the registered configuration of the trial (scope `pilot`), each differs only in the scope (name,
rule, units, explicit duplicates on the first unit of each network, Monte Carlo halves at patience 4 only) and in the
cap, as `NOTE.md` §1 fixes them. The configurations are not copied here. Regenerating them on 30 November 2026 in the
author's repository with `make_config.py` (SHA-256 `dd44652d27e0e90c52695024b3e08aefb9d3344cfe0d0c78f4503bb474391727`,
equal to the registered file), `--scope p4-24` and `--scope p12-24` with `--note delivery/archbn2x2/NOTE.md` and an
output file outside the repository, gives the two SHA-256 above.

## Conditions of the measurement

From `conditions.txt` of each run, written by the launch script before and after the command: power adapter, powermode
0 at the start and at the end, nice value 0, no `TF_NUM_` variable set, the default temporary folder of macOS, no views
folder left before or after, clean work tree, `check-inputs` PASS immediately before the trial (24 units).

| | `p4-24` | `p12-24` |
|---|---|---|
| before: time, load averages, CPU idle, memory free | 2026-11-27 15:26:09; 1.74 1.51 1.41; 86.53%; 51% | 2026-11-28 07:16:07; 3.65 7.84 9.48; 83.77%; 57% |
| free space in the temporary folder | 380 GB | 377 GB |
| after: time, load averages, CPU idle, memory free | 2026-11-28 07:13:55; 9.25 10.58 10.59; 82.85%; 52% | 2026-11-28 16:12:18; 7.60 8.07 8.17; 87.89%; 61% |

The load at the start of `p12-24` includes the end of `p4-24`, which had finished at 07:13:54. For `p4-24` a separate
`check-inputs` was also run through the launch script on 25 November 2026 at 09:39:16, at the commit that added its
configuration (`check_inputs_20261125_093916_conditions.txt`: configuration `f7a501e15d05`, PASS).

Declared by the author (not recorded by the launch script):
- during `p4-24`, a virtualisation application was open and not in use for the whole run;
- during `p12-24`, the same application was open and not in use until 09:30, closed until 09:54, then open and in use by
  other work from 09:54 until shortly before 16:01 on 28 November, and closed from then until the end of the run
  (16:12:17); a system virtualisation process, not of that application, started at 12:32 and stayed almost idle.

The measured times include the effect of these conditions, if any. The controls and the outputs are not expected to
depend on the load: every random draw is a pure function of frame, view and operation (`NOTE.md` §2, S4, and §3). The
15 units whose rows are identical in the two runs (below, "The same units in the two runs"), executed under different
loads, agree with this.

## Controls

Every control row passed in both runs (`public/controls.csv`: 185 rows in `p4-24`, 137 in `p12-24`, every `pass` 1;
counts and maxima in `derived/controls_summary.csv`).

| control | `p4-24` rows | `p12-24` rows | units |
|---|---:|---:|---|
| `structure`, `baseline`, `E00`, `weights` | 24 each | 24 each | every unit |
| `E00_chain` | 12 | 12 | every LivenessNet unit |
| `masks_E01_*`, `masks_E11_*` | 36 each | 12 each | every LivenessNet unit; views `all`, and at patience 4 the two halves |
| `duplicates_E01`, `duplicates_E11` | 2 each | 2 each | the first unit of each network (fold 1, seed 42) |
| `determinism` | 1 | 1 | the first LivenessNet unit (fold 1, seed 42) |

What reproduced, on all 24 units of each run: the ordinary dev reproduced the saved scores (`baseline`: maximum absolute
difference 0.0, identical in 24 of 24, 0 discordant decisions at 0.5 and at the saved dev EER threshold, threshold
difference 0.0) and E00 reproduced the saved statistics and dev scores (`E00`: statistics identical in 24 of 24 with
maximum absolute difference 0.0 and 0 values outside the tolerance, stored statistics identical in 24 of 24, dev
identical in 24 of 24 with maximum absolute difference 0.0, 0 discordant decisions at 0.5 and at the EER threshold); for
every LivenessNet unit E00 through the layer-by-layer chain reproduced E00 with the same maxima (`E00_chain`). The
`weights` rows carry no `pass` field in `detail` (the writer records 1 by default) but `unchanged` true in 24 of 24 and
the two SHA-256 (trainable weights, checkpoint file); the check itself is a stop of the command, which ends as FAIL if
the weights of the model or the SHA-256 of the checkpoint file change during a unit, and both runs ended PASS. On the
first unit of each network the explicit duplicates E01 and E11 were identical to the reference statistics (maximum
absolute difference 0.0; for ResNet-18 also the dev, identical); on the first LivenessNet unit the repetition of E11 was
bit-identical in statistics, dev probabilities and regenerated views (`determinism`). The largest deviation of the
dropout mask zeros from their rate is 0.3245 (`p4-24`) and 0.3149 (`p12-24`) of the band of `NOTE.md` §4 (|zeros − rate
× values| divided by 5 binomial standard deviations, `mask_frequency_sigma` 5.0 in the configuration registered with
pull request #43). The `run.log` of each run ends with `RESULT: PASS (trial)`.

**Reproduction by `derive.py`** (`derived/derive.log.txt`, exit 0): for each run, `public/SHA256SUMS` and the SHA-256 of
`public/SHA256SUMS` and `run.log` recorded in `status.json`; status PASS at attempt 1 with 24 complete units equal to
the scope; the expected number of rows of every table and every cell of every unit present; every control row passed;
`effects.csv` (views `all` and, at patience 4, both halves) recomputed from `cells.csv` (E10 − E00, E01 − E00, E11 − E10
− E01 + E00); every row of `montecarlo.csv` recomputed from `effects.csv` with the rules of `NOTE.md` §6.4 (H_u, s_MC,
H̄, |H̄|/2, ratio, label and the NA rules); for ResNet-18 E01 equal to E00 and E11 equal to E10 in every metric column
of `cells.csv`, and the dropout and interaction effects 0.0 in every row; and, across the two runs, no unit with the
same recorded hash of the trainable weights and different rows. Tolerance 1e-12 absolute: two different values of a
metric or of an effect differ by at least one decision, 0.0025; |H̄|/2 is a multiple of 0.0025/24; s_MC is 0 or at least
6.25e-4; the recorded ratios are 0 (52 rows), between 0.577 and 48.5 (38 rows), or 5.0e-17 in one row, the mean of
LivenessNet APCER dropout, whose recorded effect is 7.2e-20, zero up to floating-point rounding. Except for that
rounding residue, the tolerance is many orders of magnitude below every non-zero value and only absorbs the order of the
floating-point operations. Result: 1,675 numeric values recomputed, all bit-identical, and 359 fields that are NA both
as recorded and as recomputed (216 `abs_h_bar_half` of the unit rows, 143 ratios with s_MC = 0). `derive.py` has 26 stop
conditions; `check_derive.py` builds synthetic runs and has 37 tests: one or more for each stop condition, each checking
its message (32 tests; the row count once per table), and 5 others: known aggregates, the label at exactly 2 × s_MC, the
summary of the controls, the table across the runs and the two typed estimates (`test_logs/check_derive.txt`: 37 tests,
0 failures, `RESULT: PASS`).

## Development metrics per cell (in-sample)

Development frames in every row of `cells.csv`: 400 per fold, 200 attack and 200 bona fide. Threshold 0.5 (attack if
the score is above 0.5; a tie is bona fide). Unweighted mean over the twelve fold-seed units of each network, in
percentage points (`derived/dev_cells_mean.csv`, rows with views `all`); "changed" is the number of development
decisions at 0.5 that differ from E00, summed over the twelve units, with the number of units where at least one
changed; "reused" is `layers_reused`, the BN layers that take the statistics of the reference cell.

| network | cell | reused | p4 APCER | p4 BPCER | p4 ACER | p4 changed (units) | p12 APCER | p12 BPCER | p12 ACER | p12 changed (units) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| LivenessNet | E00 | 0 | 0.792 | 0.208 | 0.500 | 0 (0) | 0.750 | 0.167 | 0.458 | 0 (0) |
| LivenessNet | E10 | 0 | 0.417 | 0.417 | 0.417 | 18 (6) | 0.333 | 0.167 | 0.250 | 12 (5) |
| LivenessNet | E01 | 2 | 0.792 | 0.292 | 0.542 | 18 (4) | 0.625 | 0.208 | 0.417 | 12 (2) |
| LivenessNet | E11 | 2 | 0.542 | 0.708 | 0.625 | 36 (6) | 0.250 | 0.250 | 0.250 | 20 (7) |
| ResNet-18 | E00 | 0 | 2.542 | 0.250 | 1.396 | 0 (0) | 2.000 | 0.250 | 1.125 | 0 (0) |
| ResNet-18 | E10 | 0 | 2.333 | 0.042 | 1.188 | 36 (8) | 1.917 | 0.042 | 0.979 | 29 (6) |
| ResNet-18 | E01 | 20 | 2.542 | 0.250 | 1.396 | 0 (0) | 2.000 | 0.250 | 1.125 | 0 (0) |
| ResNet-18 | E11 | 20 | 2.333 | 0.042 | 1.188 | 36 (8) | 1.917 | 0.042 | 0.979 | 29 (6) |

The values per unit, with AUROC, `val_loss`, accuracy, dev EER threshold, score differences from E00, fitting metrics,
restored epoch and EMA coefficient, are in `public/cells.csv` of each run.

**The same units in the two runs.** For 15 of the 24 network-fold-seed units (7 LivenessNet, 8 ResNet-18) the four
cell rows and the layer rows (views `all`) are identical in every column except `run` in `p4-24` and `p12-24`
(`derived/units_across_runs.csv`, from `public/cells.csv` and `public/layers.csv` of the two runs). In each of these
15 units the restored epoch is the same at patience 4 and at patience 12, and the SHA-256 of the trainable weights
recorded by the `weights` control (`public/controls.csv`, `trainable_sha256`) is the same in the two runs; the recorded
SHA-256 of the checkpoint file differs in all 24 units. In the other 9 units (5 LivenessNet, 4 ResNet-18) the restored
epoch, the recorded weight hash and the rows differ. On those 15 units the two runs, two separate executions, gave the
same recorded values bit for bit. ResNet-18 units with identical rows: fold 1 seeds 42 and 44, fold 2 seed 42, fold 3
seeds 42, 43 and 44, fold 4 seeds 42 and 44; LivenessNet: fold 1 seed 43, fold 2 seeds 42, 43 and 44, fold 3 seeds 42
and 43, fold 4 seed 42.

## Effects on development (in-sample)

Within each unit: augmentation A = m(E10) − m(E00), dropout D = m(E01) − m(E00), interaction
I = m(E11) − m(E10) − m(E01) + m(E00), at 0.5 (`public/effects.csv`, views `all`). Unweighted mean over the twelve
units, with the minimum and maximum over the units, in percentage points, and the number of units with a non-zero
value as positive / negative (`derived/dev_effects.csv`).

| network | metric | effect | p4 mean | p4 min to max | p4 non-zero (+/−) | p12 mean | p12 min to max | p12 non-zero (+/−) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| LivenessNet | ACER | A | −0.083 | −1.50 to +1.75 | 6 (1/5) | −0.208 | −1.50 to +0.25 | 5 (1/4) |
| LivenessNet | ACER | D | +0.042 | −1.50 to +1.25 | 4 (2/2) | −0.042 | −1.50 to +1.00 | 2 (1/1) |
| LivenessNet | ACER | I | +0.167 | −0.75 to +1.75 | 6 (5/1) | +0.042 | −0.75 to +0.25 | 6 (5/1) |
| LivenessNet | APCER | A | −0.375 | −3.00 to 0.00 | 4 (0/4) | −0.417 | −3.00 to 0.00 | 4 (0/4) |
| LivenessNet | APCER | D | 0.000 | −3.00 to +2.00 | 4 (2/2) | −0.125 | −3.00 to +1.50 | 2 (1/1) |
| LivenessNet | APCER | I | +0.125 | −1.50 to +1.50 | 5 (4/1) | +0.042 | −1.50 to +0.50 | 5 (4/1) |
| LivenessNet | BPCER | A | +0.208 | −0.50 to +3.50 | 3 (1/2) | 0.000 | −0.50 to +0.50 | 2 (1/1) |
| LivenessNet | BPCER | D | +0.083 | 0.00 to +0.50 | 2 (2/0) | +0.042 | 0.00 to +0.50 | 1 (1/0) |
| LivenessNet | BPCER | I | +0.208 | 0.00 to +2.00 | 2 (2/0) | +0.042 | 0.00 to +0.50 | 1 (1/0) |
| ResNet-18 | ACER | A | −0.208 | −3.25 to +2.25 | 8 (2/6) | −0.146 | −3.25 to +2.25 | 6 (2/4) |
| ResNet-18 | APCER | A | −0.208 | −6.50 to +4.50 | 4 (2/2) | −0.083 | −6.50 to +4.50 | 3 (2/1) |
| ResNet-18 | BPCER | A | −0.208 | −1.00 to 0.00 | 4 (0/4) | −0.208 | −1.00 to 0.00 | 3 (0/3) |

The minimum and maximum of the ResNet-18 augmentation effects are the same in the two runs: the ACER and APCER minima
are reached at fold 3, seed 43 and the maxima at fold 2, seed 42 in both runs, units identical in the two runs
(`derived/units_across_runs.csv`); the BPCER minimum (−1.00) is reached at fold 1, seed 42 in both runs (an identical
unit) and, at patience 12, also at fold 4, seed 43, a unit that differs between the runs (`public/effects.csv`).

**ResNet-18: D = I = 0 by construction.** In the words of `NOTE.md`: "A layer whose set of active stochastic operations
upstream is the same as in the reference cell (E01 -> E00, E11 -> E10) takes the reference statistics: `bn1_1` and
`bn1_2` of LivenessNet in E01 and E11, every layer of ResNet-18 in E01 and E11 (a fully reusable cell is the reference
cell)" (§4), and "For ResNet-18 E01 = E00 and E11 = E10 by construction (no dropout), so D_u = I_u = 0" (§6.1). In both
runs ResNet-18 has no active Dropout layer (`controls.csv`, `structure`: `active_dropout` empty), its E01 and E11 take
all 20 layers from the reference cell (`layers_reused` 20), the explicit duplicates of its first unit were identical,
and its dropout and interaction effects are 0.0 in every unit and metric (checked by `derive.py`).

## Monte Carlo comparison (patience 4)

The rule of `NOTE.md` §6.4, on development, from the effects per view half (views 101-104 and 105-108; E00 is the same
clean estimate in both halves): H_u = X_u(101-104) − X_u(105-108); s_MC = sqrt(mean over the twelve units of H_u²) / 2,
the scale of an eight-view effect of a single unit, **not reduced** for the mean over the units (the units share views
and masks through common fitting frames); H̄ = mean of H_u. An effect with magnitude at most 2 × s_MC is described as
within the view-sampling variability (label 1; 0 otherwise); if s_MC = 0 the ratio is NA and the label is NA for a
non-zero effect and 1 for a zero effect. `p12-24` has no halves by registration (`NOTE.md` §1): its `montecarlo.csv`
holds the header only.

The mean over the twelve units, in percentage points except the ratio (`derived/montecarlo_summary.csv`, from the rows
`mean` of `public/montecarlo.csv`), with the labels of the twelve single units:

| network | metric | effect | mean effect | H̄ | abs(H̄)/2 | s_MC | ratio abs(mean)/s_MC | label of the mean | units within / not within / NA |
|---|---|---|---:|---:|---:|---:|---:|---|---|
| LivenessNet | ACER | A | −0.0833 | +0.0208 | 0.0104 | 0.0625 | 1.3333 | within | 6 / 6 / 0 |
| LivenessNet | ACER | D | +0.0417 | −0.0417 | 0.0208 | 0.0722 | 0.5774 | within | 8 / 4 / 0 |
| LivenessNet | ACER | I | +0.1667 | +0.0208 | 0.0104 | 0.0807 | 2.0656 | not within | 6 / 6 / 0 |
| LivenessNet | APCER | A | −0.3750 | 0.0000 | 0.0000 | 0.1021 | 3.6742 | not within | 8 / 4 / 0 |
| LivenessNet | APCER | D | 0.0000 | −0.0833 | 0.0417 | 0.1443 | 0.0000 | within | 8 / 4 / 0 |
| LivenessNet | APCER | I | +0.1250 | +0.0417 | 0.0208 | 0.1614 | 0.7746 | within | 7 / 5 / 0 |
| LivenessNet | BPCER | A | +0.2083 | +0.0417 | 0.0208 | 0.0722 | 2.8868 | not within | 9 / 3 / 0 |
| LivenessNet | BPCER | D | +0.0833 | 0.0000 | 0.0000 | 0.0000 | NA | NA | 10 / 0 / 2 |
| LivenessNet | BPCER | I | +0.2083 | 0.0000 | 0.0000 | 0.0000 | NA | NA | 10 / 0 / 2 |
| ResNet-18 | ACER | A | −0.2083 | 0.0000 | 0.0000 | 0.0000 | NA | NA | 4 / 0 / 8 |
| ResNet-18 | APCER | A | −0.2083 | 0.0000 | 0.0000 | 0.0000 | NA | NA | 8 / 0 / 4 |
| ResNet-18 | BPCER | A | −0.2083 | 0.0000 | 0.0000 | 0.0000 | NA | NA | 8 / 0 / 4 |

ResNet-18, D and I, every metric: effect, H̄ and s_MC 0.0000, ratio NA, label within (zero effect), 12 / 0 / 0. For
ResNet-18 augmentation and for LivenessNet BPCER dropout and interaction, the two halves gave the same effect in every
unit (s_MC = 0), so no view-sampling scale is observed there and the label of every non-zero effect is NA. The values
per unit (effect, H_u, ratio, label) are in `public/montecarlo.csv`. `NOTE.md` §6.4 also states that the relation
Var ∝ 1/views holds to first order only, because the metric at 0.5 is a count of decisions.

## Per-layer moment discrepancies

Meaning of the columns of `public/layers.csv`, from the code that writes them (`rows_for` and
`nuaa_bn_recalibration.change_summary`): for each BN layer of a cell, over its channels, `var_ratio_*` is the minimum,
median and maximum of new moving variance / stored moving variance, and `mean_shift_*` of
|new moving mean − stored moving mean| / sqrt(stored moving variance + epsilon), where "stored" is the moving statistic
of the layer in the checkpoint before any re-estimation, "new" is the value installed by the cell (float32) and epsilon
is the BatchNormalization epsilon pinned by the command; `vs_e00_var_ratio_median` and `vs_e00_mean_shift_median` are the
same medians with the E00 statistics of the same unit in place of the stored ones; `reused` is 1 when the layer takes
the statistics of the reference cell. In the public files `vs_e00_var_ratio_median` is `nan` in exactly the rows where
both the cell and E00 of the same unit have `var_ratio_min` 0.0, a channel with zero variance (122 rows of `p4-24`, 49
of `p12-24`, all views; `derived/derive.log.txt`): this is what a 0/0 in the ratio gives, and the median of NumPy
propagates `nan`. A channel with zero variance in E00 only gives +inf, which the median does not propagate: the 28
rows of `p4-24` and 11 of `p12-24` where only E00 has `var_ratio_min` 0.0 are finite (for example `bn1_1` of
LivenessNet at patience 4: E00 has such a channel in 4 units, and E10 against E00 is finite in all 12).
`derived/layers_summary.csv` gives, per run, network, cell and layer (views `all`), the median over the twelve units of
each median, over the units where it is
finite, with the number of units where `vs_e00_var_ratio_median` is `nan`.

LivenessNet, patience 4 (median over the units; "n finite" where fewer than twelve units are finite):

| layer | E00 vs stored: variance ratio, mean shift | E10 vs E00 | E01 vs E00 | E11 vs E00 |
|---|---|---|---|---|
| `bn1_1` | 0.319, 0.0096 | 0.978, 0.0040 | reused from E00 | reused from E10: 0.978, 0.0040 |
| `bn1_2` | 1.022, 0.0500 | 0.979, 0.0081 | reused from E00 | reused from E10: 0.979, 0.0081 |
| `bn2_1` | 0.812, 0.0993 | 0.991, 0.0603 | 1.234, 0.0476 | 1.236, 0.1099 |
| `bn2_2` | 1.141, 0.0424 | 0.995, 0.0205 | 0.912, 0.0365 | 0.907, 0.0265 |
| `bn_dense` | 0.958, 0.1112 | 0.999 (3 finite), 0.0706 | 1.107 (1 finite), 0.0958 | 1.106 (1 finite), 0.0846 |

ResNet-18, over its 20 layers (medians over the units): E00 against the stored moments, variance ratio 0.975 to 1.099
and mean shift 0.017 to 0.154 at patience 4, 0.960 to 1.035 and 0.011 to 0.083 at patience 12; E10 against E00,
variance ratio 0.979 to 1.029 and mean shift 0.0038 to 0.0234 at patience 4, 0.976 to 1.034 and 0.0048 to 0.0243 at
patience 12; E01 and E11 take all 20 layers from E00 and E10 in every unit. Patience 12 for LivenessNet, the minima and
maxima over the channels and the values of the halves are in `derived/layers_summary.csv` and `public/layers.csv`.

## What is not in this folder

- No test evaluation. The command that scores the test with the new states will be published in a separate pull
  request before any test score of the new states is produced; the effects of `NOTE.md` §6.1, the architecture gaps of
  §6.2 and the intervals of §6.3 are computed only there.
- The figure of `NOTE.md` §6.5 needs the test changes in ACER and comes with that evaluation.
- The three AttackNets, registered in pull request #44, are reported separately.
- No per-frame value, no frame or subject identifier, no checkpoint and no file of `restricted/`.

## Limits

- Every development number is in-sample: the development frames were the early-stopping set of the checkpoints.
- The error rates on development are close to zero, so each effect is a small number of decisions. With 200 attack and
  200 bona fide development frames per fold, one decision is 0.5 pp of APCER or BPCER and 0.25 pp of ACER for one unit,
  and moves a mean over twelve units by 0.0417 pp (APCER, BPCER) or 0.0208 pp (ACER).
- One execution per scope; the times hold for the conditions above.
- The patience-12 rows are not independent of the patience-4 rows: 15 of the 24 units are identical in the two runs
  (same restored epoch and same recorded hash of the trainable weights).
- All mechanistic comparisons are exploratory (`PROTOCOL.md` r.48); patience 12 is descriptive (`NOTE.md` §6).
