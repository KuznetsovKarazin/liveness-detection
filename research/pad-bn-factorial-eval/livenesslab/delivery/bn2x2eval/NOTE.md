# Test evaluation of the three new BN states of the 2x2 (E10, E01, E11): choices fixed before any test score

Command `scripts/pad_bn_factorial_eval.py` (sub-commands `check-inputs`, `evaluate`), definitions
`scripts/pad_bn_factorial_definitions.py`, configuration `pad_bn_factorial_eval.json` (written by `make_config.py`),
registration record written by `make_record.py`, launcher `launch.zsh`, suite `scripts/check_pad_bn_factorial_eval.py`.
Sources: the registered note `delivery/archbn2x2/NOTE.md` (PR #43; §1, §5 last point, §6), the extension note
`delivery/anetbn2x2/NOTE.md` (PR #44; §4, §5 points 1-4). Rule: this note and the command must be published before
any test score of the new states is computed. `evaluate` has not been run.

## 1. What is computed on the test

| Choice | Value | Status |
|---|---|---|
| One file, one evaluation for the five networks | the file written for the two networks, extended to the AttackNets (extension note §5 point 4 leaves the form open) | choice of the author |
| States scored on the test | E10, E01, E11 of LivenessNet and of the three AttackNets (24 checkpoints x 3 each); E10 only for ResNet-18, since E01 = E00 and E11 = E10 by construction (registered §4, §6.1): 312 states | choice of the author (ResNet-18 identity: registered) |
| ResNet-18 copies | the installed float32 statistics of E01 and E11 saved by the 2x2 are checked byte-identical to those of E00 and E10 | choice of the author |
| E00 on the test | not recomputed: the per-frame scores of the re-estimated state of `20261121-ARCHEVAL-332fbdf` (48 files) and `20261124-ANETEVAL-7c22b1a` (72 files), read from their restricted files anchored to their restricted `SHA256SUMS` | choice of the author |
| Gate before the test | the public `units.csv` of both evaluations recomputed from those 120 files (C2: `pad_anet_eval.c2_conditions`, `pad_arch_definitions.compare_condition`, `pad_arch_eval.unit_rows`; C5: the same units with the AttackNets added, `pad_anet_eval.unit_rows`) and compared byte for byte | choice of the author |
| E00 checkpoint | the checkpoint SHA-256 of each E00 file equals that of the 2x2 statistics of the same unit | choice of the author |
| State statistics | read from the restricted `<unit>_<cell>_all_bn.json` of the four complete runs (`p4-24`, `p12-24`, `p4-36`, `p12-36`), each anchored to its `status.json` (pinned by SHA-256) and its two `SHA256SUMS`; each run an official PASS at attempt 1 from a clean tree, with the pinned 2x2 command in its `summary.json` | choice of the author |
| Application | a copy of the parent checkpoint (`.keras` listed in the parent restricted `SHA256SUMS` with the SHA-256 of the statistics, checked when loaded and at the end); only the moving BN tensors change (`nuaa_bn_recalibration.tensor_problems`); every call with `training=False` | registered (§4, §5) |
| Dev reproduction before the test | each new state scored on the dev of its fold and compared with the dev scores saved by the 2x2: frame identifiers equal row by row, max abs difference <= 1e-5, 0 discordant decisions at 0.5; one difference: MISMATCH, the test is not read | registered tolerance S9, its parts at 1e-5 and at 0.5 only: the dev score files of the 2x2 hold no EER threshold, so the part at the saved dev EER threshold does not apply; the comparison is a choice of the author |
| Bit identity of E00 | reported, not a gate: from the rows with `control` = `E00` of the public `controls.csv` of the four runs, the fields `statistics.identical`, `stored_statistics_identical` and `dev.identical` of `detail`; read for this note: true in 120 of 120 units for each of the three fields | choice of the author |

Limit: E00 and the new states are scored by two different processes. Continuity rests on the dev reproduction, on the
equality row by row of the test frame identifiers, labels and identifiers with every E00 file of the fold, and on the
checkpoint SHA-256.

## 2. Analysis (registered, without additions)

- Effects A_u, D_u, I_u per unit and network for ACER, APCER, BPCER at 0.5; unweighted mean over the twelve fold-seed
  units; all twelve reported (registered §6.1). For ResNet-18 D_u = I_u = 0 by construction.
- Gaps: ResNet-18 minus LivenessNet (registered §6.2) and each AttackNet minus LivenessNet on the same unit (extension
  note §5 point 1), G(cell) and the three differences of the gaps, each with its own 95% interval from the same draws
  and statistic; no gap against ResNet-18 for the AttackNets and none between two AttackNets; individual intervals, no
  correction for multiplicity. The interval of G(cell) is the rule of the extension note §5 point 1 for the AttackNets;
  for ResNet-18 minus LivenessNet it is a choice of the author (§6.2 does not state an interval for G(cell)).
- Groups and intervals (registered §6.3): the 16 identifiers (`subject_id` of the score rows) in sorted order, each in
  the test of one fold (otherwise FAIL); `numpy.random.default_rng(20261122)`, `multinomial(16, [1/16]*16, size=10000)`,
  the same draws for every network, cell, effect and class; valid draw metric by metric (ACER: the registered rule;
  APCER, BPCER: the variant of the registered note); 95% percentile interval with `numpy.quantile`; invalid draws
  counted. The suite compares the draws, the valid and invalid counts, the estimate and the interval with
  `score_analysis.bootstrap` ("pooled") on a synthetic fixture with invalid draws (equal to 9 decimal places); the test
  imports the registered script, which needs SciPy, and is skipped (declared) without it. In the author's runs of the
  suite SciPy was installed and the test was executed.
- Group policy: the configuration implements the "no answer" branch of PROTOCOL §1 and §6.3 (16 identifiers and the
  declared limitation), because the question to the maintainers is still open. An answer received before `evaluate`
  would need a declared modification of this command (the "corrected" branch of §6.3, intervals for both groupings),
  published before its use.
- Monte Carlo (registered §1 and §6.4, last sentence: the view halves exist at patience 4 only): at patience 4, each test effect next to the development s_MC and
  |H-bar| / 2 of the public `montecarlo.csv` of `p4-24` and `p4-36` (s_MC recomputed from the unit rows and checked),
  with the ratio and the label of the registered rule (s_MC = 0: ratio NA; label NA for a non-zero effect). Labelled as a
  comparison across partitions, descriptive only.
- Figure data (registered §6.5): per unit the restored epoch and 0.99^(88e) (from the public `cells.csv`, checked
  against the EMA fields of the 2x2 configuration), A_u, D_u and E11 - E00 in ACER. The per-layer moment discrepancies of
  §6.5 are dev quantities already in the public `layers.csv` of the 2x2 runs and are not repeated.
- Subsets: the same quantities, with the same 10,000 draws and the same intervals, at patience 4 (labelled `primary`)
  and at patience 12 (labelled `descriptive`); registered §6.1-§6.3 applied to each subset.
- Ties at 0.5 are bona fide; a missing class gives NA, never zero; one-class predictions are kept and counted
  (registered §6.6): `one_class_*.csv`, per network x patience x cell, the units whose decisions at 0.5 on the test are
  all bona fide or all attack.
- Files: one file per registration and output (`_arch`: LivenessNet and ResNet-18, PR #43; `_anet`: the three
  AttackNets and their gaps against LivenessNet, PR #44); no public CSV holds rows of both (extension note §5 point 3);
  `results.json` has one section per registration.

Choices of the author in the analysis: a unit not evaluable for a metric is left out of that metric's mean and validity
rule and counted (with both classes present in every fold, as in the NUAA test, the rule is the registered one); fewer
than two valid draws give an interval NA (the registered script stops).

Missing units. What the command does is the first sentence of registered §6.6 ("A unit failing a control stops the
command ... a new attempt repeats every unit in a new folder"): any failed control, the guardian included (twelve units
for every network, patience and cell), stops `evaluate`. The four complete runs are PASS with 24 of 24 (`p4-24`,
`p12-24`) and 36 of 36 (`p4-36`, `p12-36`) units in `complete_units` of their `status.json`, so the case of a "unit
that cannot be reproduced at all" does not arise in the inputs. The command has no option to proceed without a unit;
applying the second sentence of §6.6 would need a declared modification of this command, published before its use.

## 3. Guardian, outcomes, attempts (as in C5)

Before the analysis: threshold 0.5 for every network; the twelve units for every network, patience and cell; equal
frame identifiers between cells, between networks of a fold and with E00; class counts equal to E00. Non-finite test
scores: `NON_FINITE_TEST` with the counts, no analysis. Outcomes PASS 0, FAIL 1, INCOMPLETE 2, MISMATCH 4,
NON_FINITE_TEST 6; `--attempt N --i-am-authorized`; `test_read_started` in `status.json`; no automatic resume; a new
attempt after a reading is refused unless `--second-reading`. Cap (choice of the author): about twice an estimate from
the `status.json` of the two earlier evaluations: 1,847.6 s for 96 model-states (`20261121-ARCHEVAL-332fbdf`,
1,847.6 / 96 s each) and 2,259.2 s for 144 model-states (`20261124-ANETEVAL-7c22b1a`, 2,259.2 / 144 s each;
model-states = rows of `dev_reproduction`), so 96 x 1,847.6 / 96 + 216 x 2,259.2 / 144 = 1,847.6 + 3,388.8 = 5,236.4 s
(1.455 h); cap 3.0 hours of wall time (twice the estimate rounded up to 0.5 h; the values are in `cap.estimate` of the
configuration). The estimate is not a measurement of this command.

Launch: `launch.zsh` refuses as the 2x2 launcher does (nice, power adapter, powermode, low power mode, git work tree,
`check-inputs`) and never passes `--second-reading`. A refusal before the launch leaves a "not launched" conditions file
and does not use the attempt; so does an `evaluate` that exits with an error without printing its start line. As in the
registered note §1, an error between the creation of the evaluation folder and the start line would give the conditions
file the "not started" names although the folder exists: the next attempt number is then required.

## 4. Registration record

`evaluate` refuses to start, before creating any folder, without `registration_record.json` (closed schema: branch, and
for PR #43 and PR #44 merged commit, head commit, SHA-256 of the registered configuration, trial run id, status and
SHA-256, registered files with their SHA-256, all equal to the configuration; the head equal to the head pinned in the
configuration; the two merged commits distinct from each other and from both heads). `evaluate` verifies of the record
only its form and its coherence with the configuration; the merge itself is verified by `make_record.py` on a clone of
the public repository. The heads are pinned in the configuration (PR #43 `6695b29919d4400acd004193915d5cfaf62a0036`,
PR #44 `cca92eb7fd4d7b5b3049eacb35c544e9c4e2f8df`, read by `make_config.py` from `RESULTS.md` of
`delivery/pad-arch-bn-factorial-results/` and `delivery/pad-anet-bn-factorial-results/`). `make_record.py` finds the
merge commit on the first-parent chain of the branch whose second parent is the pinned head and whose subject names
`#<n>`, requires the two merged commits to be distinct, and checks the SHA-256 of the registered files at that commit;
otherwise (not merged, squash or another form, a subject without `#<n>`, the same merge for both) it stops, says so and
writes nothing (tested on synthetic git repositories). `check-inputs` without the record runs every other check and
prints `REGISTRATION_PENDING`. The pinned heads are those of the two pull requests at the date of this configuration,
both still open. As a consequence of the code, if a pull request receives further commits before its merge, its merge
commit no longer has the pinned head as its second parent and `make_record.py` refuses; the configuration must then be
regenerated and published again before `evaluate`.

## 5. Read guard

The rules of the guard of the 2x2 command (`pad_arch_bn_factorial.guard_problem` and its state, an audit hook on every
Python open, comparison by file identity), with this command's declared set: under `results/` and `data/` only the
declared inputs of the two 2x2 commands, the listed files of the four runs and of the two evaluations, and the
evaluation folder; the folders of `read_guard.forbidden_paths` refused; the four forbidden names of the 2x2
(`fold[0-9]*_test.csv`, `*_test_scores.csv`, `*scores_test*`, `*test*_scores*`) before `test_read_started`, the last
three after it, when the fold schema folder and the schema configuration are added. Exception to the forbidden names,
and only this one: (a) the 120 declared E00 files, each recognised by its declared resolved path and its file identity
(device and inode), not by its folder; (b) in `restricted/` of the command's own evaluation folder, recognised by the identity of that folder, the
files that the command writes there (`<unit>_test_scores.csv`, `identifier_counts.csv`, `SHA256SUMS`) and the temporary
files of `m2_writers.write_all` with those names (`.<name>.*.tmp`). The exception lifts the forbidden names only: every
other rule (forbidden folders, more than one hard link outside the Python installation and the system folders, the zones
`results/` and `data/`, the places outside the repository) still applies to these files (`guard_problem_except_names`,
a declared copy of the 2x2 `guard_problem` without the name check). It holds only when the path resolved by the system
is the declared one and the file identity is the declared one: a hard link to a declared file from another place is not
exempted. Tested: an undeclared test score file inside a declared folder is refused (forbidden name); a declared E00
file with a second hard link is refused (hard link); a symbolic link to a declared E00 file from a forbidden folder is
refused (forbidden folder); a hard link with an allowed name in the command's own `restricted/` is refused (hard link);
a declared E00 file opened under its name in another case, on a file system that does not distinguish case, is
refused (forbidden name; the test is skipped, with its declared reason, where the file system distinguishes case); a
declared regular E00 file opens. The hook is this command's adapted copy of the 2x2 hook; the hook of the 2x2 is not
installed. Reads outside Python (TensorFlow's C++ code, `git`) are not audited.

## 6. Relation to `scripts/pad_anet_eval.py`

Reuse by import of its reading, assembly and checking functions; its `evaluate` is not called or re-run; of the earlier
evaluations only files already written are read. Declared copies with substitutions, compared with their source by the
suite: `previous_attempts`, `run_dir_problem`, `official_root` (identical), `attempt_rule` (C5 card -> C2 card),
`check_hooks` (module name). `load_e00_file` is adapted from `load_c2_scores` (one file, the expected cell from the
unit, the checkpoint compared later) and tested by behaviour.

## 7. What has been verified and what has not

- Verified: the suite on synthetic data only (temporary folders, a tiny Keras model), with and without TensorFlow, on
  the machine of the author (macOS). Not run on Linux.
- The mutation check of the suite (`scripts/check_pad_bn_factorial_eval_mutations.py`): 100 mutations, 100 killed, the
  control mutation survived, none declared equivalent (log `test_logs/check_pad_bn_factorial_eval_mutations.txt` of the
  published package).
- `check-inputs` was run once on the real inputs on 30 November 2026 (log `test_logs/check_inputs_20261130.txt` of the
  published package): `RESULT: PASS (check-inputs, REGISTRATION_PENDING)`. It verified (1) the byte-for-byte
  reproduction of the two real `units.csv` from the 120 E00 files and (2) the equality, required by the command, of the
  pre-registration, run configuration and PR #27 configuration pinned by the two 2x2 branches. `evaluate` has never been
  run; (3) that the declared read set is enough for TensorFlow and for the real fold schema (which only `evaluate`
  reads) remains not verified.
- Configurations of the complete runs: each is identified by `config_sha256` of the run's `status.json` (pinned through
  the SHA-256 of that `status.json`). `make_config.py` regenerated each of the four with the registered `make_config.py`
  of its 2x2 (`--scope p4-24`, `p12-24`, `p4-36`, `p12-36`, `--note` the registered note) and found the four SHA-256
  equal to those of the `status.json`; it also requires each `status.json` to be equal to the published record of the
  run (`delivery/pad-arch-bn-factorial-results/runs/`, `delivery/pad-anet-bn-factorial-results/runs/`) and stops if that
  record is missing. The patience-12 configurations are the files pinned in `trials.*.configuration`.
