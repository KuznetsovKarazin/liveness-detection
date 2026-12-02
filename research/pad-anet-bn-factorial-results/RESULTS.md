# The 2x2 BN re-estimation on fitting/dev extended to the three AttackNets, complete runs at patience 4 and 12 (NUAA): results

Card C2. Runs `20261128-ANETBN2X2-p4-36-1ad187d` (scope `p4-36`, the 36 checkpoints at patience 4) and
`20261129-ANETBN2X2-p12-36-25abf8f` (scope `p12-36`, the 36 checkpoints at patience 12) of AttackNetV1, AttackNetV2_1
and AttackNetV2_2. Code, configuration rules and analysis are those of the declared modification registered in
`research/pad-anet-bn-factorial/` with pull request #44 (fork commit
`cca92eb7fd4d7b5b3049eacb35c544e9c4e2f8df`; the pull request is still open), read together with the note
registered with pull request #43. In this file `NOTE.md` is the note of the extension,
`research/pad-anet-bn-factorial/livenesslab/delivery/anetbn2x2/NOTE.md`; "the registered note" is
`research/pad-arch-bn-factorial/livenesslab/delivery/archbn2x2/NOTE.md`, published byte for byte also as
`research/pad-anet-bn-factorial/livenesslab/delivery/archbn2x2/NOTE.md`; `make_config.py` is the file next to
`NOTE.md`; `PROTOCOL.md` is `research/pad-arch-score-followup/PROTOCOL.md`. Paths that start with `scripts/`,
`delivery/` or `results/` inside the recorded command lines are paths of the author's repository.
`scripts/pad_anet_bn_factorial.py`, the registered engine `scripts/pad_arch_bn_factorial.py`, `scripts/pad_anet_run.py`
(the three files of the repository whose SHA-256 the runs record in `public/summary.json`, `code_sha256`),
`delivery/anetbn2x2/NOTE.md`, `delivery/anetbn2x2/make_config.py` and `delivery/anetbn2x2/launch.zsh` are published
byte for byte under
`research/pad-anet-bn-factorial/livenesslab/`; the `delivery/anetbn2x2/pad_anet_bn_factorial.json` published there is
the configuration of the pilot, not the one of these runs (see "Runs"). The sequence is the one of `NOTE.md` §1: "the
pilot below; then the separate registration of code, configuration and measured times; then the complete runs `p4-36`
and `p12-36` on fitting/dev; then the test."

**Fitting/dev only.** No test frame was assembled or evaluated and no test score or metric was read by either run
(`public/report.md` of each run). Every number below is a fitting or development number, and the development frames
were also the early-stopping set of the checkpoints: **every development number is in-sample** (registered note §4).
The quantities of the registered note §6.1-§6.3, the gaps against LivenessNet of `NOTE.md` §5 point 1 and the first
part of §6.5 (the figure of the test changes) are defined on the test and are not computed here. Defined on development
and reported below: §6.4, the Monte Carlo comparison, and the second part of §6.5, the per-layer moment discrepancies.
The effects table below applies the definitions of §6.1 (A, D, I per unit, unweighted mean over the units) to the
development metrics, descriptively; it is not the analysis of §6.1.

| what | where |
|---|---|
| the record of each run: `status.json`, `run.log`, `public/` (byte-for-byte copies; nothing of `restricted/`), the conditions file and the console of the launch | `runs/<run>/` |
| the summaries below and the reproduction checks | `derive.py`, its output in `derived/` (log: `derived/derive.log.txt`) |
| the synthetic checks of `derive.py` | `check_derive.py`, log `test_logs/check_derive.txt` |

## Runs

Both runs: one execution each, attempt 1 with no previous attempt, status PASS, 36 of 36 units complete, no stop
(`status.json`; `derived/runs_summary.csv`). Command line recorded by the trial in `command_line` of `status.json`, the
same in both runs: `python -I -B scripts/pad_anet_bn_factorial.py trial --config
delivery/anetbn2x2/pad_anet_bn_factorial.json --out-root results/anetbn2x2 --attempt 1 --i-am-authorized`. Command run
by the registered launch script, recorded in the section "command" of `conditions.txt`, the same in both runs:
`caffeinate -dims .venv/bin/python -I -B scripts/pad_anet_bn_factorial.py trial --attempt 1 --i-am-authorized` (exit 0).
Machine, versions and threads equal to the official C5 trial `20261122-ANETTRIAL-a951ed0` (`machine_rule` and
`threads_rule` of `status.json`, `equal` true): Apple M5 Pro, macOS 27.2.1, Python 3.11.16, NumPy 1.26.4, TensorFlow
2.15.0, Keras 2.15.0; 10 intra-op and 10 inter-op threads, both environment variables absent.

| | `p4-36` | `p12-36` |
|---|---|---|
| launched by the launch script (`conditions.txt`) | 2026-11-28 19:08:18 +0100 | 2026-11-29 16:44:20 +0100 |
| started / finished (`status.json`) | 2026-11-28T19:08:23+0100 / 2026-11-29T16:42:34+0100 | 2026-11-29T16:44:24+0100 / 2026-11-30T04:21:50+0100 |
| commit of the author's repository, work tree | `1ad187d`, clean | `25abf8f`, clean |
| configuration SHA-256 (`config_sha256`) | `8f221e6c7647c4439e99b96bc9ea58640306be411bad8838fbe11ed5660bbc2b` | `8ba08266bdd0b5acf19ad5f82ecc98fcc1533bce119dcb30a63886b2e6979e24` |
| generated with | `make_config.py --scope p4-36 --note delivery/anetbn2x2/NOTE.md` | `make_config.py --scope p12-36 --note delivery/anetbn2x2/NOTE.md` |
| wall time / process CPU time (all threads) | 77,651.8 s / 405,485.3 s | 41,845.1 s / 209,729.8 s |
| peak resident memory (limit 18 GB) | 7.356 GB | 6.993 GB |
| cap (`NOTE.md` §2); wall / cap | 2,180 min; 0.594 | 1,140 min; 0.612 |
| updated estimate of the registration (`research/pad-anet-bn-factorial/estimate/estimate_full_runs.txt`, not in this folder; typed in `derive.py`); wall / estimate | 77,886.8 s; 0.997 | 42,311.6 s; 0.989 |

Both configurations carry in `analysis.sha256` the SHA-256 of `NOTE.md`,
`57bb9b1005cf01ac3ca48c588c6cf454dae1e987a4ee71d39a24b1624307137c`, the file registered with pull request #44: the note
has not changed since the registration. The configurations are not copied here. Regenerating them on 30 November 2026
in the author's repository with `make_config.py` (SHA-256
`f3f6ce0057fe01d0587bc817522a378d9547eb30a06f7b238b9d092ed35de2ce`, equal to the registered file), `--scope p4-36` and
`--scope p12-36` with `--note delivery/anetbn2x2/NOTE.md` and an output file outside the repository, gives the two
SHA-256 above.

**Sequence.** Facts declared by the author, with the times of the files where they exist. Pull request #44, the
registration of the extension, was opened on 28 November 2026 at 19:03:22 (+0100) and linked on the card. `p4-36` was
started by the launch script at 19:08:18 (`conditions.txt`; `started` 19:08:23 in `status.json`), after the
registration was public and before any review of it. `p12-36` was started on 29 November at 16:44:20 (`started`
16:44:24), after `p4-36` had ended PASS at 16:42:34 (`finished` in `status.json`). Both starts were earlier than the
dates given on the card on 28 November (`p4-36` on 29 November, `p12-36` on the evening of 30 November); the actual
starts were reported on the card (comments of 29 and 30 November). No change to code, configuration or note was
requested after the registration, so both runs stand as attempt 1.

## Conditions of the measurement

From `conditions.txt` of each run, written by the launch script before and after the command: power adapter, powermode
0 at the start and at the end, nice value 0, no `TF_NUM_` variable set, the default temporary folder of macOS, no views
folder left before or after, clean work tree, `check-inputs` PASS immediately before the trial (36 units, read guard
with 8 forbidden folders).

| | `p4-36` | `p12-36` |
|---|---|---|
| before: time, load averages, CPU idle, memory free | 2026-11-28 19:08:18; 3.74 3.28 3.02; 83.24%; 68% | 2026-11-29 16:44:20; 3.28 5.65 6.51; 89.92%; 59% |
| free space in the temporary folder | 375 GB | 376 GB |
| after: time, load averages, CPU idle, memory free | 2026-11-29 16:42:35; 6.37 7.13 7.10; 90.9%; 56% | 2026-11-30 04:21:50; 10.11 9.40 8.76; 76.80%; 57% |

The load at the start of `p12-36` includes the end of `p4-36`, which had finished at 16:42:34.

Declared by the author (not recorded by the launch script):
- during both runs, the virtualisation application that had been open during the runs of LivenessNet and ResNet-18 was
  closed; a system virtualisation process stayed on, idle, and the background services of a second virtualisation
  application were running, with its virtual machines suspended or stopped, as declared for the pilot of the
  extension;
- during `p12-36`, a media-analysis service of the operating system started at 02:53:09 on 30 November; at 04:23,
  right after the end of the run (04:21:50), it was using about two cores and had accumulated about 50 minutes of CPU
  time.

The measured times include the effect of these conditions, if any. The controls and the outputs are not expected to
depend on the load: every random draw is a pure function of frame, view and operation (registered note §2, S4, and
§3). The 27 units whose rows are identical in the two runs (below, "The same units in the two runs"), executed under
different loads, agree with this.

## Controls

Every control row passed in both runs (`public/controls.csv`: 405 rows in `p4-36`, 261 in `p12-36`, every `pass` 1;
counts and maxima in `derived/controls_summary.csv`).

| control | `p4-36` rows | `p12-36` rows | units |
|---|---:|---:|---|
| `structure`, `baseline`, `E00`, `E00_chain`, `weights` | 36 each | 36 each | every unit |
| `masks_E01_*`, `masks_E11_*` | 108 each | 36 each | every unit; views `all`, and at patience 4 the two halves |
| `duplicates_E01`, `duplicates_E11` | 3 each | 3 each | the first unit of each network (fold 1, seed 42) |
| `determinism` | 3 | 3 | the first unit of each network (fold 1, seed 42) |

What reproduced, on all 36 units of each run: the ordinary dev reproduced the saved scores (`baseline`: maximum absolute
difference 0.0, identical in 36 of 36, 0 discordant decisions at 0.5 and at the saved dev EER threshold, threshold
difference 0.0) and E00 reproduced the saved statistics and dev scores (`E00`: statistics identical in 36 of 36 with
maximum absolute difference 0.0 and 0 values outside the tolerance, stored statistics identical in 36 of 36, dev
identical in 36 of 36 with maximum absolute difference 0.0, 0 discordant decisions at 0.5 and at the EER threshold);
for every unit E00 through the layer-by-layer pass along the graph reproduced E00 with the same maxima (`E00_chain`).
The `structure` rows record the active Dropout layers: `dropout1` and `dropout2`, rate 0.25 for AttackNetV1 and
AttackNetV2_2 and 0.5 for AttackNetV2_1. The `weights` rows carry no `pass` field in `detail` (the writer records 1 by
default) but `unchanged` true in 36 of 36 and the two SHA-256 (trainable weights, checkpoint file); the check itself is
a stop of the command, which ends as FAIL if the weights of the model or the SHA-256 of the checkpoint file change
during a unit, and both runs ended PASS. On the first unit of each network the explicit duplicates E01 and E11 of the
reused layers `bn1_1` and `bn1_final` were identical to the reference statistics (maximum absolute difference 0.0) and
the repetition of E11 was bit-identical in statistics, dev probabilities and regenerated views (`determinism`). The
largest deviation of the dropout mask zeros from their rate is 0.4676 (`p4-36`) and 0.3699 (`p12-36`) of the band of the
registered note §4 (|zeros − rate × values| divided by 5 binomial standard deviations). The `run.log` of each run ends
with `RESULT: PASS (trial)`.

**Reproduction by `derive.py`** (`derived/derive.log.txt`, exit 0): for each run, `public/SHA256SUMS` and the SHA-256 of
`public/SHA256SUMS` and `run.log` recorded in `status.json`; status PASS at attempt 1 with 36 complete units equal to
the scope; the expected number of rows of every table and every cell of every unit present; every control row passed;
`effects.csv` (views `all` and, at patience 4, both halves) recomputed from `cells.csv` (E10 − E00, E01 − E00, E11 − E10
− E01 + E00); every row of `montecarlo.csv` recomputed from `effects.csv` with the rules of the registered note §6.4
(H_u, s_MC, H̄, |H̄|/2, ratio, label and the NA rules); the reused layers of `NOTE.md` §2 ("`bn1_1`, `bn1_final` of
each AttackNet in E01 and E11; no network is fully reusable"): `layers_reused` 2 in every E01 and E11 row and 0 in every
E00 and E10 row of `cells.csv`, `reused` 1 in `layers.csv` exactly on those two layers of E01 and E11, and each of those
rows equal to the row of its reference cell (E00 for E01; E10 of the same views for E11) in the ten columns that the
writer copies with the statistics (`count`, `views_used`, the `var_ratio_*`, `mean_shift_*` and `vs_e00_*` columns; the
two consistency columns come from the pass of the cell itself); and, across the two runs, no unit with the same
recorded hash of the trainable weights and different rows. Tolerance 1e-12 absolute: two different values of a metric
or of an effect differ by at least one decision, 0.0025; 9 recorded effects of `p4-36` and 2 of `p12-36` are not 0 but
at most 2.78e-17 (interactions whose exact value is 0, a floating-point residue; counted as 0 in
`derived/dev_effects.csv`); |H̄|/2 is a multiple of 0.0025/24; s_MC is 0 or at least 7.217e-4; of the 351 recorded
ratios 130 are NA, 64 are 0, 154 are between 0.215 and 423, and 3 are between 2.4e-15 and 1.6e-14 (unit rows whose
effect is one of those residues; labelled within, as an effect of 0). Except for these residues, the tolerance is many
orders of magnitude below every non-zero value and only absorbs the order of the floating-point operations. Result:
2,597 numeric values recomputed, all bit-identical, and 454 fields that are NA both as recorded and as recomputed
(`abs_h_bar_half` of the 324 unit rows and the 130 NA ratios). `derive.py` has 27 stop conditions; `check_derive.py`
builds synthetic runs and has 40 tests: one or more for each stop condition, each checking its message (35 tests; the
row count once per table, the copied `vs_e00_*` columns of a reused layer once each), and 5 others: known aggregates,
with the counts that the log prints (recomputed values, NA pairs, residues of rounding, ratios on both sides of 1e-9),
the label at exactly 2 × s_MC, the summary of the controls, the table across the runs and the two typed estimates; the
view halves of the fixture have their own layer values, so that a reused E11 row taken from E10 of the wrong views
stops (`test_logs/check_derive.txt`: 40 tests, 0 failures, `RESULT: PASS`).

## Development metrics per cell (in-sample)

Development frames in every row of `cells.csv`: 400 per fold, 200 attack and 200 bona fide. Threshold 0.5 (attack if
the score is above 0.5; a tie is bona fide). Unweighted mean over the twelve fold-seed units of each network, in
percentage points (`derived/dev_cells_mean.csv`, rows with views `all`); "changed" is the number of development
decisions at 0.5 that differ from E00, summed over the twelve units, with the number of units where at least one
changed; "reused" is `layers_reused`, the BN layers that take the statistics of the reference cell.

| network | cell | reused | p4 APCER | p4 BPCER | p4 ACER | p4 changed (units) | p12 APCER | p12 BPCER | p12 ACER | p12 changed (units) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AttackNetV1 | E00 | 0 | 7.958 | 0.667 | 4.312 | 0 (0) | 7.958 | 0.667 | 4.312 | 0 (0) |
| AttackNetV1 | E10 | 0 | 6.875 | 0.167 | 3.521 | 40 (8) | 6.833 | 0.208 | 3.521 | 38 (8) |
| AttackNetV1 | E01 | 2 | 7.917 | 3.583 | 5.750 | 93 (9) | 7.750 | 0.417 | 4.083 | 23 (8) |
| AttackNetV1 | E11 | 2 | 6.917 | 0.625 | 3.771 | 50 (10) | 6.917 | 0.250 | 3.583 | 39 (10) |
| AttackNetV2_1 | E00 | 0 | 9.417 | 4.458 | 6.938 | 0 (0) | 7.292 | 4.333 | 5.812 | 0 (0) |
| AttackNetV2_1 | E10 | 0 | 9.292 | 0.875 | 5.083 | 107 (11) | 7.083 | 0.875 | 3.979 | 102 (10) |
| AttackNetV2_1 | E01 | 2 | 9.208 | 12.167 | 10.688 | 234 (11) | 7.208 | 12.000 | 9.604 | 230 (11) |
| AttackNetV2_1 | E11 | 2 | 8.875 | 5.333 | 7.104 | 122 (12) | 6.875 | 5.208 | 6.042 | 119 (12) |
| AttackNetV2_2 | E00 | 0 | 6.917 | 1.042 | 3.979 | 0 (0) | 5.500 | 0.333 | 2.917 | 0 (0) |
| AttackNetV2_2 | E10 | 0 | 6.375 | 0.292 | 3.333 | 49 (12) | 5.500 | 0.292 | 2.896 | 21 (9) |
| AttackNetV2_2 | E01 | 2 | 7.542 | 1.625 | 4.583 | 45 (10) | 6.125 | 0.500 | 3.312 | 29 (7) |
| AttackNetV2_2 | E11 | 2 | 6.625 | 0.417 | 3.521 | 48 (10) | 5.667 | 0.458 | 3.062 | 25 (7) |

The values per unit, with AUROC, `val_loss`, accuracy, dev EER threshold, score differences from E00, fitting metrics,
restored epoch and EMA coefficient, are in `public/cells.csv` of each run.

**The same units in the two runs.** For 27 of the 36 network-fold-seed units (10 AttackNetV1, 11 AttackNetV2_1, 6
AttackNetV2_2) the four cell rows and the layer rows (views `all`) are identical in every column except `run` in
`p4-36` and `p12-36` (`derived/units_across_runs.csv`, from `public/cells.csv` and `public/layers.csv` of the two runs).
In each of these 27 units the restored epoch is the same at patience 4 and at patience 12, and the SHA-256 of the
trainable weights recorded by the `weights` control (`public/controls.csv`, `trainable_sha256`) is the same in the two
runs; the recorded SHA-256 of the checkpoint file differs in all 36 units. In the other 9 units the restored epoch, the
recorded weight hash and the rows differ: AttackNetV1 fold 3 seed 42 and fold 4 seed 44; AttackNetV2_1 fold 2 seed 43;
AttackNetV2_2 fold 1 seed 42, fold 2 seeds 43 and 44, fold 3 seed 44, fold 4 seeds 42 and 44. On the 27 identical units
the two runs, two separate executions, gave the same recorded values bit for bit.

## Effects on development (in-sample)

Within each unit: augmentation A = m(E10) − m(E00), dropout D = m(E01) − m(E00), interaction
I = m(E11) − m(E10) − m(E01) + m(E00), at 0.5 (`public/effects.csv`, views `all`). D and I are computed for all three
networks: `NOTE.md` §5 point 2, "every AttackNet has upstream dropout, so D_u and I_u are not zero by construction and
are computed and reported for each of the three." Unweighted mean over the twelve units, with the minimum and maximum
over the units, in percentage points, and the number of units with a non-zero value as positive / negative
(`derived/dev_effects.csv`).

| network | metric | effect | p4 mean | p4 min to max | p4 non-zero (+/−) | p12 mean | p12 min to max | p12 non-zero (+/−) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| AttackNetV1 | ACER | A | −0.792 | −2.75 to 0.00 | 8 (0/8) | −0.792 | −2.75 to 0.00 | 8 (0/8) |
| AttackNetV1 | ACER | D | +1.438 | −1.75 to +18.50 | 8 (4/4) | −0.229 | −1.75 to +0.50 | 7 (2/5) |
| AttackNetV1 | ACER | I | −1.188 | −16.00 to +2.00 | 8 (4/4) | +0.292 | −0.50 to +2.00 | 8 (6/2) |
| AttackNetV1 | APCER | A | −1.083 | −5.00 to 0.00 | 7 (0/7) | −1.125 | −5.00 to 0.00 | 6 (0/6) |
| AttackNetV1 | APCER | D | −0.042 | −3.50 to +1.50 | 8 (5/3) | −0.208 | −3.50 to +1.00 | 6 (3/3) |
| AttackNetV1 | APCER | I | +0.083 | −1.50 to +3.50 | 5 (2/3) | +0.292 | −1.00 to +3.50 | 4 (3/1) |
| AttackNetV1 | BPCER | A | −0.500 | −4.50 to 0.00 | 3 (0/3) | −0.458 | −4.00 to 0.00 | 3 (0/3) |
| AttackNetV1 | BPCER | D | +2.917 | −0.50 to +35.50 | 4 (2/2) | −0.250 | −2.50 to +0.50 | 4 (1/3) |
| AttackNetV1 | BPCER | I | −2.458 | −30.50 to +0.50 | 5 (3/2) | +0.292 | −0.50 to +2.50 | 5 (4/1) |
| AttackNetV2_1 | ACER | A | −1.854 | −9.00 to 0.00 | 10 (0/10) | −1.833 | −9.00 to 0.00 | 9 (0/9) |
| AttackNetV2_1 | ACER | D | +3.750 | −1.25 to +32.50 | 11 (7/4) | +3.792 | −0.75 to +32.50 | 11 (7/4) |
| AttackNetV2_1 | ACER | I | −1.729 | −25.00 to +5.00 | 8 (3/5) | −1.729 | −25.00 to +5.00 | 8 (3/5) |
| AttackNetV2_1 | APCER | A | −0.125 | −1.00 to +1.00 | 5 (1/4) | −0.208 | −1.00 to 0.00 | 4 (0/4) |
| AttackNetV2_1 | APCER | D | −0.208 | −3.00 to +1.00 | 9 (4/5) | −0.083 | −1.50 to +1.00 | 9 (4/5) |
| AttackNetV2_1 | APCER | I | −0.208 | −1.00 to +1.00 | 6 (2/4) | −0.125 | −1.00 to +1.00 | 5 (2/3) |
| AttackNetV2_1 | BPCER | A | −3.583 | −18.00 to 0.00 | 8 (0/8) | −3.458 | −18.00 to 0.00 | 7 (0/7) |
| AttackNetV2_1 | BPCER | D | +7.708 | −1.50 to +64.00 | 9 (7/2) | +7.667 | −1.50 to +64.00 | 8 (6/2) |
| AttackNetV2_1 | BPCER | I | −3.250 | −49.00 to +10.00 | 9 (5/4) | −3.333 | −49.00 to +10.00 | 8 (4/4) |
| AttackNetV2_2 | ACER | A | −0.646 | −3.75 to +0.50 | 12 (4/8) | −0.021 | −0.75 to +1.50 | 9 (3/6) |
| AttackNetV2_2 | ACER | D | +0.604 | −1.00 to +5.50 | 9 (5/4) | +0.396 | −0.50 to +5.50 | 7 (3/4) |
| AttackNetV2_2 | ACER | I | −0.417 | −3.25 to +1.00 | 11 (4/7) | −0.229 | −3.25 to +0.50 | 7 (3/4) |
| AttackNetV2_2 | APCER | A | −0.542 | −5.00 to +0.50 | 8 (3/5) | 0.000 | −1.50 to +3.00 | 6 (2/4) |
| AttackNetV2_2 | APCER | D | +0.625 | −2.00 to +9.00 | 7 (4/3) | +0.625 | −1.00 to +9.00 | 5 (2/3) |
| AttackNetV2_2 | APCER | I | −0.375 | −6.00 to +2.50 | 9 (3/6) | −0.458 | −6.00 to +1.00 | 5 (2/3) |
| AttackNetV2_2 | BPCER | A | −0.750 | −6.50 to +0.50 | 6 (2/4) | −0.042 | −0.50 to +0.50 | 3 (1/2) |
| AttackNetV2_2 | BPCER | D | +0.583 | −0.50 to +4.50 | 5 (4/1) | +0.167 | −0.50 to +2.00 | 3 (2/1) |
| AttackNetV2_2 | BPCER | I | −0.458 | −4.50 to +1.00 | 6 (1/5) | 0.000 | −0.50 to +1.00 | 3 (1/2) |

Several minima and maxima are the same in the two runs; 27 of the 36 units are identical in the two runs
(`derived/units_across_runs.csv`), and the unit that gives each extreme can be read in `public/effects.csv`.

## Monte Carlo comparison (patience 4)

The rule of the registered note §6.4, on development, from the effects per view half (views 101-104 and 105-108; E00 is
the same clean estimate in both halves): H_u = X_u(101-104) − X_u(105-108); s_MC = sqrt(mean over the twelve units of
H_u²) / 2, the scale of an eight-view effect of a single unit, **not reduced** for the mean over the units (the units
share views and masks through common fitting frames); H̄ = mean of H_u. An effect with magnitude at most 2 × s_MC is
described as within the view-sampling variability (label 1; 0 otherwise); if s_MC = 0 the ratio is NA and the label is
NA for a non-zero effect and 1 for a zero effect. `p12-36` has no halves by registration (`NOTE.md` §2): its
`montecarlo.csv` holds the header only.

The mean over the twelve units, in percentage points except the ratio (`derived/montecarlo_summary.csv`, from the rows
`mean` of `public/montecarlo.csv`), with the labels of the twelve single units:

| network | metric | effect | mean effect | H̄ | abs(H̄)/2 | s_MC | ratio abs(mean)/s_MC | label of the mean | units within / not within / NA |
|---|---|---|---:|---:|---:|---:|---:|---|---|
| AttackNetV1 | ACER | A | −0.7917 | +0.0417 | 0.0208 | 0.0722 | 10.9697 | not within | 4 / 8 / 0 |
| AttackNetV1 | ACER | D | +1.4375 | 0.0000 | 0.0000 | 0.0000 | NA | NA | 4 / 0 / 8 |
| AttackNetV1 | ACER | I | −1.1875 | −0.0208 | 0.0104 | 0.0955 | 12.4384 | not within | 4 / 8 / 0 |
| AttackNetV1 | APCER | A | −1.0833 | +0.0833 | 0.0417 | 0.1443 | 7.5056 | not within | 5 / 7 / 0 |
| AttackNetV1 | APCER | D | −0.0417 | 0.0000 | 0.0000 | 0.0000 | NA | NA | 4 / 0 / 8 |
| AttackNetV1 | APCER | I | +0.0833 | −0.0833 | 0.0417 | 0.1768 | 0.4714 | within | 7 / 5 / 0 |
| AttackNetV1 | BPCER | A | −0.5000 | 0.0000 | 0.0000 | 0.0000 | NA | NA | 9 / 0 / 3 |
| AttackNetV1 | BPCER | D | +2.9167 | 0.0000 | 0.0000 | 0.0000 | NA | NA | 8 / 0 / 4 |
| AttackNetV1 | BPCER | I | −2.4583 | +0.0417 | 0.0208 | 0.0722 | 34.0637 | not within | 7 / 5 / 0 |
| AttackNetV2_1 | ACER | A | −1.8542 | +0.0625 | 0.0312 | 0.0807 | 22.9797 | not within | 2 / 10 / 0 |
| AttackNetV2_1 | ACER | D | +3.7500 | +0.0833 | 0.0417 | 0.0884 | 42.4264 | not within | 1 / 11 / 0 |
| AttackNetV2_1 | ACER | I | −1.7292 | −0.6250 | 0.3125 | 1.1637 | 1.4859 | within | 8 / 4 / 0 |
| AttackNetV2_1 | APCER | A | −0.1250 | +0.1250 | 0.0625 | 0.1614 | 0.7746 | within | 7 / 5 / 0 |
| AttackNetV2_1 | APCER | D | −0.2083 | 0.0000 | 0.0000 | 0.0000 | NA | NA | 3 / 0 / 9 |
| AttackNetV2_1 | APCER | I | −0.2083 | −0.0833 | 0.0417 | 0.1021 | 2.0412 | not within | 6 / 6 / 0 |
| AttackNetV2_1 | BPCER | A | −3.5833 | 0.0000 | 0.0000 | 0.0000 | NA | NA | 4 / 0 / 8 |
| AttackNetV2_1 | BPCER | D | +7.7083 | +0.1667 | 0.0833 | 0.1768 | 43.6049 | not within | 3 / 9 / 0 |
| AttackNetV2_1 | BPCER | I | −3.2500 | −1.1667 | 0.5833 | 2.3251 | 1.3978 | within | 8 / 4 / 0 |
| AttackNetV2_2 | ACER | A | −0.6458 | −0.0417 | 0.0208 | 0.0884 | 7.3068 | not within | 0 / 12 / 0 |
| AttackNetV2_2 | ACER | D | +0.6042 | 0.0000 | 0.0000 | 0.0000 | NA | NA | 3 / 0 / 9 |
| AttackNetV2_2 | ACER | I | −0.4167 | −0.1250 | 0.0625 | 0.3853 | 1.0815 | within | 9 / 3 / 0 |
| AttackNetV2_2 | APCER | A | −0.5417 | −0.0833 | 0.0417 | 0.1768 | 3.0641 | not within | 4 / 8 / 0 |
| AttackNetV2_2 | APCER | D | +0.6250 | 0.0000 | 0.0000 | 0.0000 | NA | NA | 5 / 0 / 7 |
| AttackNetV2_2 | APCER | I | −0.3750 | −0.3333 | 0.1667 | 0.7430 | 0.5047 | within | 9 / 3 / 0 |
| AttackNetV2_2 | BPCER | A | −0.7500 | 0.0000 | 0.0000 | 0.0000 | NA | NA | 6 / 0 / 6 |
| AttackNetV2_2 | BPCER | D | +0.5833 | 0.0000 | 0.0000 | 0.0000 | NA | NA | 7 / 0 / 5 |
| AttackNetV2_2 | BPCER | I | −0.4583 | +0.0833 | 0.0417 | 0.1768 | 2.5927 | not within | 6 / 6 / 0 |

Where s_MC = 0 the two halves gave the same effect in every unit, so no view-sampling scale is observed there and the
label of every non-zero effect is NA. The values per unit (effect, H_u, ratio, label) are in `public/montecarlo.csv`.
The registered note §6.4 also states that the relation Var ∝ 1/views holds to first order only, because the metric at
0.5 is a count of decisions.

## Per-layer moment discrepancies

Meaning of the columns of `public/layers.csv`, from the code that writes them (`rows_for` of the registered engine and
`nuaa_bn_recalibration.change_summary`): for each BN layer of a cell, over its channels, `var_ratio_*` is the minimum,
median and maximum of new moving variance / stored moving variance, and `mean_shift_*` of
|new moving mean − stored moving mean| / sqrt(stored moving variance + epsilon), where "stored" is the moving statistic
of the layer in the checkpoint before any re-estimation, "new" is the value installed by the cell (float32) and epsilon
is the BatchNormalization epsilon pinned by the command; `vs_e00_var_ratio_median` and `vs_e00_mean_shift_median` are
the same medians with the E00 statistics of the same unit in place of the stored ones; `reused` is 1 when the layer
takes the statistics of the reference cell. In the public files `vs_e00_var_ratio_median` is `nan` only in rows where
both the cell and E00 of the same unit have `var_ratio_min` 0.0, a channel with zero variance: 261 of the 263 such rows
of `p4-36` and 107 of the 108 of `p12-36`, all views (`derived/derive.log.txt`; the files do not show whether the zero
is in the same channel); a 0/0 in the ratio gives `nan`, and the median of NumPy propagates it. The rows where only E00
has `var_ratio_min` 0.0 are all finite (87 in `p4-36`, 36 in `p12-36`): a zero E00 variance with a non-zero cell
variance gives +inf, which the median does not propagate. `derived/layers_summary.csv` gives, per run, network, cell
and layer (views `all`), the median over the twelve units of each median, over the units where it is finite, with the
number of units where `vs_e00_var_ratio_median` is `nan`.

Patience 4 (median over the units; "n finite" where fewer than twelve units are finite):

| network | layer | E00 vs stored: variance ratio, mean shift | E10 vs E00 | E01 vs E00 | E11 vs E00 |
|---|---|---|---|---|---|
| AttackNetV1 | `bn1_1` | 0.770, 0.0984 | 1.013, 0.0177 | reused from E00 | reused from E10: 1.013, 0.0177 |
| AttackNetV1 | `bn1_final` | 0.987, 0.1029 | 1.015, 0.0146 | reused from E00 | reused from E10: 1.015, 0.0146 |
| AttackNetV1 | `bn2_1` | 0.969, 0.0442 | 1.014, 0.0175 | 1.041, 0.0046 | 1.067, 0.0183 |
| AttackNetV1 | `bn2_final` | 1.074, 0.0364 | 1.010, 0.0113 | 0.992, 0.0005 | 1.014, 0.0153 |
| AttackNetV1 | `bn_dense` | 1.029, 0.1247 | 1.048 (10 finite), 0.0774 | NA (12 nan), 0.0181 | 1.001 (1 finite), 0.0688 |
| AttackNetV2_1 | `bn1_1` | 0.247, 0.0800 | 1.005, 0.0161 | reused from E00 | reused from E10: 1.005, 0.0161 |
| AttackNetV2_1 | `bn1_final` | 0.885, 0.1101 | 1.007, 0.0136 | reused from E00 | reused from E10: 1.007, 0.0136 |
| AttackNetV2_1 | `bn2_1` | 0.964, 0.0445 | 1.018, 0.0174 | 1.156, 0.0161 | 1.158, 0.0258 |
| AttackNetV2_1 | `bn2_final` | 1.048, 0.0362 | 1.011, 0.0124 | 1.001, 0.0037 | 1.031, 0.0295 |
| AttackNetV2_1 | `bn_dense` | 1.071, 0.1738 | 1.097 (9 finite), 0.0909 | NA (12 nan), 0.0317 | NA (12 nan), 0.0522 |
| AttackNetV2_2 | `bn1_1` | 0.565, 0.0845 | 1.012, 0.0160 | reused from E00 | reused from E10: 1.012, 0.0160 |
| AttackNetV2_2 | `bn1_final` | 0.976, 0.0730 | 1.018, 0.0068 | reused from E00 | reused from E10: 1.018, 0.0068 |
| AttackNetV2_2 | `bn2_1` | 0.958, 0.0442 | 1.021, 0.0076 | 1.095, 0.0088 | 1.126, 0.0109 |
| AttackNetV2_2 | `bn2_final` | 1.104, 0.0636 | 1.012, 0.0073 | 0.973, 0.0111 | 0.994, 0.0140 |
| AttackNetV2_2 | `bn_dense` | 1.023, 0.1341 | 1.072 (11 finite), 0.0814 | 0.973 (1 finite), 0.0199 | 1.002 (6 finite), 0.0580 |

Patience 12, the minima and maxima over the channels and the values of the halves are in `derived/layers_summary.csv`
and `public/layers.csv`.

## What is not in this folder

- No test evaluation. The gaps of each AttackNet against LivenessNet (`NOTE.md` §5 point 1) are defined with the
  registered §6.2 on the test and are computed with the test evaluation, together with §6.1-§6.3 and the figure of §6.5.
  The command that scores the test with the new states will be published in a separate pull request before any test
  score of the new states is produced (`NOTE.md` §5 point 4).
- LivenessNet and ResNet-18 are reported in pull request #45 (`research/pad-arch-bn-factorial-results/`); no common
  table of the five networks is given (`NOTE.md` §5 point 3).
- No per-frame value, no frame or subject identifier, no checkpoint and no file of `restricted/`.

## Limits

- Every development number is in-sample: the development frames were the early-stopping set of the checkpoints.
- Each effect is a difference of counts of decisions divided by the class size. With 200 attack and 200 bona fide
  development frames per fold, one decision is 0.5 pp of APCER or BPCER and 0.25 pp of ACER for one unit, and moves a
  mean over twelve units by 0.0417 pp (APCER, BPCER) or 0.0208 pp (ACER).
- One execution per scope; the times hold for the conditions above.
- The patience-12 rows are not independent of the patience-4 rows: 27 of the 36 units are identical in the two runs
  (same restored epoch and same recorded hash of the trainable weights).
- All mechanistic comparisons are exploratory (`PROTOCOL.md` r.48); patience 12 is descriptive (registered note §6).
