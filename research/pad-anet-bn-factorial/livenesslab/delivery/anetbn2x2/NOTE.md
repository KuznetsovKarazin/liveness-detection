# PROTOCOL.md §4, the 2x2 BN re-estimation extended to the three AttackNets: declared modification

This note extends the registered note `delivery/archbn2x2/NOTE.md` (PR #43, "the registered note") and is read with it.
It was written with the implementation (`scripts/pad_anet_bn_factorial.py`), before any real checkpoint, frame or score
was read by it (§5 was written later: see there). It is fixed in the same way as the registered note: committed
privately before the trial, its SHA-256 written in `analysis.sha256` of the configuration; `trial` refuses to start
while that field is null. Every later change is listed as a deviation, with a reason that does not depend on
development outcomes.

## 1. The modification and its source

- The registered note (§1) provides: "If the coordinator asks for a different scope, the change is registered as a
  declared modification; it is not chosen from the numbers of the trial."
- On 25 November 2026 the coordinator agreed to start on 27 November with the code and the short trial, and asked to
  register the extension separately, with configuration and measured times, before the complete runs on the three
  networks. This note is that declared modification. Its scope follows from the request, not from the numbers of the
  registered pilot (`20261124-ARCHBN2X2-pilot-6c4d6d8`).
- Sequence: the pilot below; then the separate registration of code, configuration and measured times; then the
  complete runs `p4-36` and `p12-36` on fitting/dev; then the test. The registered runs `p4-24` and `p12-24` of
  LivenessNet and ResNet-18 are not affected: they use the registered files unchanged.

## 2. What differs from the registered note

Everything not listed here is unchanged.

| Item | Registered (PR #43) | This extension |
|---|---|---|
| Networks | LivenessNet, ResNet-18 | AttackNetV1, AttackNetV2_1, AttackNetV2_2 (`src/livedetection/src/architectures.py`, registry `scripts/pad_anet_models.py`) |
| Parent runs | two ARCHRUN runs, 48 checkpoints | six ANETRUN runs, 72 checkpoints: `20261122-ANETRUN-{v1-p4-b8e0b3c, v2_1-p4-9dfca6b, v2_2-p4-bd28e4b}`, `20261123-ANETRUN-{v1-p12-1ef418b, v2_1-p12-903e3c9, v2_2-p12-b5c214a}`, configuration `delivery/anetrun/pad_anet_run.json`; all six PASS with no model not evaluable |
| Checkpoint check | `pad_arch_run.check_loaded` | `pad_anet_comparison.check_loaded` (registry and PR A configuration) |
| Files pinned with the parents | `pad_arch_run.load_pins` | the checks of `pad_anet_run.load_pins` that this command needs, none of which reads a test result: PR A configuration, code, C5 trial record with the PR A package `SHA256SUMS`, the three plan files by SHA-256 anchored in that `SHA256SUMS`, run order, PR #27 configuration, estimator batch against PR #27, orders of the three AttackNets against PR A; every unit must be a position of its run in `run_matrix.csv`. Not repeated: (a) the regeneration of the three plan files (`load_c2_results`, `plan_texts`), because it reads the public files of the C2 evaluation, whose `results.json` holds test metrics; (b) the pinned read of the PR #28 configuration and `estimator_check.cap_minutes` against the PR #27 cap, used only by `check-estimator` of `pad_anet_run`; (c) `estimator.batch` of the ANETRUN configuration against `trial.estimator_batch` of PR A, and the LivenessNet order against PR #27, which concern the re-estimation of the ANETRUN runs: this command re-estimates with its own `estimator.batch` (16) and `estimator.orders` (`pad_anet_models.bn_order`) and not LivenessNet; (d) the caps of `run_caps.csv`, which are those of the ANETRUN runs: this command has its own cap, and `run_caps.csv` is checked by SHA-256 only |
| Recipe source (S3) | `pad_arch_comparison.trial_trainer` | `pad_anet_comparison.anet_trainer` (the same seven operations, checked with the AST against the same `RECIPE`) |
| Dropout layers (S5) | LivenessNet `dropout1`, `dropout2` 0.25, `dropout_dense` 0.5; ResNet-18 none | AttackNetV1 and AttackNetV2_2: `dropout1`, `dropout2` 0.25, `dropout_dense` 0.5; AttackNetV2_1: all three 0.5. Active: `dropout1` (upstream of `bn2_1`, `bn2_final`, `bn_dense`) and `dropout2` (upstream of `bn_dense`); `dropout_dense` never active. Rates read from the checkpoint and compared with the configuration and the registry |
| Topology | LivenessNet a chain; ResNet-18 without Dropout | each AttackNet has branches (`conv<k>_1` feeds the LeakyReLU and the merge) and a `Concatenate` (V1, V2_1) or `Add` (V2_2). Checked: layer classes, graph equal to the registry topology for the input shape of the model, `model.layers` a topological order, Dropout layers, rates, `noise_shape` None, active layers. "Upstream" means ancestor in the graph |
| Layer-by-layer pass | along the chain | along the graph: each layer receives the outputs of its inbound layers (a list in call order for the merge), `training=False` for every layer; on a chain it is the registered computation, bit for bit (tested on LivenessNet with the same masks). The control "E00 through the chain" (`E00_chain`) runs on this pass |
| Reused layers (§4) | `bn1_1`, `bn1_2` of LivenessNet; every layer of ResNet-18 | `bn1_1`, `bn1_final` of each AttackNet in E01 and E11; no network is fully reusable |
| Determinism (S10) | E11 repeated on the first LivenessNet unit (the network with upstream dropout) | E11 repeated on the first unit of each AttackNet (all three have upstream dropout); see §5 |
| Scopes (§1) | `pilot` 2 checkpoints, `p4-24`, `p12-24` | `pilot`: patience 4, fold 1, seed 42, one per network (the first position of each of the three runs at patience 4 in `plan/run_order.csv` and `plan/run_matrix.csv`, the same neutral rule); `p4-36`, `p12-36`: the 36 checkpoints of each patience, one process each |
| Monte Carlo, duplicates | pilot and `p4-24`; every unit / first unit of each network | pilot and `p4-36` (the three runs at patience 4); every unit in the pilot, first unit of each network in the complete runs |
| Caps (S11) | 200, 1,500, 820 min | `pilot` 220 min, `p4-36` 2,180 min, `p12-36` 1,140 min (about twice the synthetic estimate of §3) |
| Read guard | `results/archeval` forbidden | `results/archeval` and `results/aneteval` forbidden (required by the command); `make_config.py` also forbids the `delivery/` folders that hold test metrics or tables: `pad-arch-eval-results`, `pad-attacknet-eval-results`, `pad-arch-score-results`, `pad-arch-session-results`, `pad-arch-eval-paper`, `pad-attacknet-eval-paper`; no input of the command is under them |
| Outputs | `results/archbn2x2/<date>-ARCHBN2X2-<scope>-<commit>` | `results/anetbn2x2/<date>-ANETBN2X2-<scope>-<commit>`; same files |
| Code | `scripts/pad_arch_bn_factorial.py` | `scripts/pad_anet_bn_factorial.py`: it runs the registered file (SHA-256 `17412b40…`, pinned) with the substitutions declared in `SUBSTITUTIONS` and redefines only the network-dependent functions (its docstring lists them); launcher `delivery/anetbn2x2/launch.zsh`, the registered launcher with the names of this command |

Kept on purpose: the views folder prefix `archbn2x2-views-` (a folder left by either trial stops the start of the
other, so the two commands never run together) and the seed namespace `pad-arch-bn-factorial/1` (a frame has the same
views in both trials, and the same mask draws for a Dropout layer of the same name).

## 3. Time and memory (synthetic measurement)

`pad_anet_bn_factorial.py measure`, run once on 27 November 2026: random uint8 arrays 256x256x3 and random weights (no
data read), batch 16, CPU, 10 + 10 threads; minimum of two calls after a warm-up; the composition of the estimate is
that of LivenessNet in the registered note §8, with `bn1_1` and `bn1_final` as the reusable layers.

- Per batch of 16: one augmented view batch 0.026 s; evaluation 0.065 s (V1), 0.064 s (V2_1), 0.057 s (V2_2); estimator
  passes summed over the 5 layers 0.284 s, 0.283 s, 0.250 s (sub-model) and 0.340 s, 0.340 s, 0.276 s (graph with
  masks); masks of a batch 15 ms (`dropout1`) and 8 ms (`dropout2`) for V1 and V2_1, 8 ms and 4 ms for V2_2. The
  measurement took 9.7 s wall and 52.1 s CPU; the measuring process peaked at 2.4 GB.
- Cross-check: E00 per checkpoint from these costs is 39.0 s (V1), 38.9 s (V2_1), 33.5 s (V2_2), against 43.6-45.1 s,
  42.9-44.1 s and 36.5-38.1 s of `phase_2_seconds` in the ANETRUN runs at patience 4, which include the same
  re-estimation plus loading and writing.
- Estimates: `pilot` 6,552 s (1.82 h; 2,329 s V1, 2,321 s V2_1, 1,885 s V2_2); `p4-36` 65,218 s (18.12 h); `p12-36`
  34,024 s (9.45 h). The caps of §2 are about twice these.
- Fact from the registered trial: its pilot measured 7,054.9 s wall against a synthetic estimate of 6,009 s, 1.17
  times the estimate.
- Memory: as in the registered note §8 (frame store, fitting part, views of a fold as memmap pages); the limit stays
  18 GB. The registered pilot peaked at 5.4 GB.

## 4. Everything else

All other choices of the registered note (§2 S1-S12 apart from the rows of §2 above, §3, §4, §5, §7) and the analysis
of its §6 hold unchanged, with the three AttackNets in place of the two networks: twelve fold-seed units per network at
patience 4 (primary), patience 12 descriptive, threshold 0.5 only, the effects A_u, D_u, I_u of §6.1 per network, the
groups, draws and intervals of §6.3 (the same 10,000 draws for every network), the Monte Carlo comparison of §6.4 on
`p4-36`, the figure of §6.5 with one panel per network, the rules of §6.6.

## 5. Points of the registered note that do not transfer as they are: choices of the author

Written on 27 November 2026 and confirmed by the author on 28 November 2026, after the tests of the code and one run
of `check-inputs` on the real inputs (it checks the declared files by SHA-256, the frame files hashed and loaded whole
as in every earlier run, and the identifying fields of the parent cards, statistics and dev score files; it does not
import TensorFlow: no checkpoint loaded, no frame assembled, no score value used), and before `trial` was run on any
real checkpoint. None of these choices depends on a number of the registered pilot or of any run of this command, nor
on a result of the registered runs `p4-24` and `p12-24`: they were formulated before `p4-24` was started (27 November
2026, 15:26) and confirmed unchanged while `p12-24` was running, when only the status, the controls, the times and
the checksums of `p4-24` had been read. Each transposes a rule of the registered note or of the registered C5
comparison; no other analysis is added.

1. **Architecture gaps (registered §6.2).** One gap per AttackNet k, against LivenessNet on the same fold-seed unit u:
   G_u^k(cell) = m_k(cell) − m_LivenessNet(cell). The AttackNet value comes from `p4-36` (primary subset) or `p12-36`
   (descriptive), the LivenessNet value of the same cell from the registered `p4-24` or `p12-24`; the two trials give a
   frame the same views (§2, seed namespace). The differences of the gaps are those of the registered §6.2,
   G_u^k(E10) − G_u^k(E00), G_u^k(E01) − G_u^k(E00) and G_u^k(E11) − G_u^k(E10) − G_u^k(E01) + G_u^k(E00), with the
   unweighted mean over the twelve units. For each AttackNet these are the counterpart of the registered C5 contrast
   with LivenessNet (same twelve fold-seed units, same subjects): each quantity has its own individual 95% interval
   from the draws of the registered §6.3, with no correction for multiplicity and no simultaneous coverage. No gap
   against ResNet-18 and no gap between two AttackNets is defined.
2. **Registered §6.1, last sentence.** "For ResNet-18 E01 = E00 and E11 = E10 by construction" has no counterpart:
   every AttackNet has upstream dropout, so D_u and I_u are not zero by construction and are computed and reported for
   each of the three.
3. **Reporting.** The 2x2 results of the AttackNets, with the gaps of point 1, are reported in their own tables and
   figure (one panel per network, §4), separately from those of LivenessNet and ResNet-18. No common table of the five
   networks is part of this registration.
4. **Test evaluation.** As for the two networks (the deviation declared with PR #43; nothing else of the registered §5
   changes): the command that applies the new states of the AttackNets to the held-out data is written after the trial
   and registered in a separate pull request before any test score of the new states is computed, and it refuses to
   start without the registration record of this extension (pull request, merged commit, SHA-256 of the registered
   configuration, status and SHA-256 of the trial in PASS). Whether it is the file written for the two networks or a
   file of its own is fixed in that pull request; in both cases its relation to the registered C5 evaluation
   (`scripts/pad_anet_eval.py`) is declared there, before any test score.
5. **Determinism (S10).** E11 is repeated on the first unit of each of the three AttackNets (§2): all three have
   upstream dropout, as LivenessNet has, the network of the registered rule. The cost is in the estimates of §3.
