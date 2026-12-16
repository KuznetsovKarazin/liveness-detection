# 3DMAD: RGB, measured depth and their fusion on the same recordings (protocol, draft v0.3)

Card C3, 16 December 2026. From the public documentation only (web pages, including source code shown online, and
the two papers of the dataset's authors): no dataset file opened, no image downloaded, nothing trained. Sources and
open checks: `SOURCES.md`. Structure check, manifest check and fold table on invented data: `README.md`.

**Question.** On the same 3DMAD recordings, in groups with no bona fide subject or mask in common, how do APCER and
BPCER, at a threshold fixed on development data, differ between a detector on RGB, one on measured depth and their
score fusion? Depth estimated from RGB is a separate experiment.

**Data as documented** (D1, D2, D5). 17 subjects, 3 sessions each: sessions 1 and 2 bona fide, two weeks apart;
session 3 mask attacks "performed by a single operator (attacker)", with one hard resin mask per subject. Per
subject and session 5 videos of 10 seconds: 255 colour and depth videos of 300 frames (derived: 170 bona fide, 85
attack). Kinect, 30 frames per second: depth 640×480, 11 bit, and RGB 640×480, 3×8 bit; eye positions relative to
RGB.

**Unit and pairing.** Before the manifest is built, the inventory of the files must pass `check_structure.py`, run
with `--subjects` and the 17 identifiers (its line "expected recordings" must read 255): 17 subjects × 3 sessions ×
5 recordings, one file per recording with both streams of 300 frames, the files of a subject and session in one
folder (with `--layout`, once the real layout of the folders is known, in the folder the layout gives). Once the
manifest is built, the check is run again with `--recordings` on it, to compare the complete recordings of each
subject with the manifest; with `--recordings` alone a subject missing from both would not be seen. The program that
reads the real files and writes that inventory is not written yet. The unit is the recording (per video also in D5);
its score is the mean of its frame scores (probability of attack; label 0 bona fide, 1 attack). A recording enters
only with both modalities and the same subject, session, label and frame count in the two. Frames are paired by
index; both detectors see the same frames and the same face region, located from the eye positions as in D5 (if
depth is not registered to RGB, the protocol is amended before any training). Failing recordings are listed and
removed for all three systems. On the remaining manifest `check_manifest.py` must report no problem (also: fold set
complete, train/dev balanced per subject, equal group sizes per fold, cyclic rule), its summary counts are compared
with the documented ones (17 subjects; 255 recordings, 170 bona fide and 85 attack), and the SHA-256 of manifest and
fold table are recorded before training.

**Groups.** The leave-one-out protocol of D6: 17 folds, one per subject. In fold *k* subject *k* is the test group
(10 bona fide and 5 attack recordings); the other 16 form training and development groups of 8 (80 bona fide and 40
attack recordings each). D6 does not say how "the first 8" are counted; the authors' scripts (D9) take the 16 in
identifier order, the first 8 for training and the last 8 for development, so subjects 1–8 are never in development
and 10–17 never in training (subject 9: 8 and 8). The protocol uses instead the cyclic rule the supervisor asked for
on 12 December 2026, if no official lists were available (none was found, `SOURCES.md`), and confirmed on 15
December 2026, which gives every subject every role: subjects in numeric identifier order (1, 2, …, 17) on a circle;
in fold *k* the 8 that follow subject *k* (after the last, the first) are training, the other 8 development. Each
subject is 8 times in training, 8 in development, once in test (`make_folds.py`); only the folds of subjects 1 and
17 coincide under the two rules, so the folds are not the authors'. An attack recording goes with the subject whose
mask is worn.

**Systems.** RGB and depth: the same architecture (only the input channels differ), training recipe, budget, seeds
and folds; no pretrained weights, which would favour RGB; depth scaled by a rule fixed after the file check and
before any training. Fusion: the mean of the two recording scores of the same fold and seed, no fitted parameter.

**Thresholds and metrics.** For every fold, seed and system, fusion included: the EER threshold on the development
recordings, with the project rule (`eer_threshold`, as in the C2 protocol; attack if score > threshold), frozen
before the test group is scored; the test group is scored once. APCER (attack presentations classified as bona fide
/ attack presentations; one PAI species) and BPCER (bona fide presentations classified as attacks / bona fide
presentations) are pooled over the 17 folds and given per seed with counts (85 and 170), then as mean and range over
seeds; ACER is their mean; development values alongside. Paired differences (depth − RGB, fusion − RGB, fusion −
depth): the subject bootstrap of the project (1,000 resamples of the 17 test subjects, seed 0, percentiles
2.5–97.5), the same resamples for all systems; descriptive, because the folds share training and development
subjects. Also reported: the distribution of attack errors over the 17 masks (counts, no per-subject table) and the
number of fold × seed units in which the fusion ACER is not lower than the lower single-modality ACER (ties counted
apart).

**Limits known in advance.** The attacks are performed by a single operator wearing the masks (D5), so the attacker
is in every group: the split separates bona fide subjects and masks, not the attacker. 17 subjects, one sensor, one
PAI species, controlled conditions. The cyclic training and development groups are runs of consecutive identifiers:
two neighbours share the training group in 7 folds and the development group in 7 more; two subjects 8 apart never
share a group. Per-fold results (15 test recordings) are read only pooled. With regular block-based LBP and LDA on
their leave-one-out folds, which differ from these except those of subjects 1 and 17, the authors report HTERs of
0.12 ± 0.47% (colour) and 3.91 ± 6.04% (depth), mean ± standard deviation over the folds (D6, submitted version,
does not say whether on test or development; the authors' countermeasure script computes the test HTER at the
development EER threshold, D9; 0.95% and 1.27% over the random splits of D5): if RGB is as accurate here, very few
errors are left for depth or fusion to remove.

**Confirmed and open.** Confirmed by the supervisor on 12 December 2026: LivenessNet of C2 trained from scratch; the
leave-one-out above; the simple mean of the two scores. Confirmed on 15 December 2026: the cyclic fold rule with 8
training, 8 development and 1 test subject per fold, documented as different from the rule of the authors' scripts
(D9), whose folds differ from these except those of subjects 1 and 17. Open: the budget (proposed: three seeds,
17 × 2 × 3 = 102 trainings), to be defined after the trial on one fold, which waits for the data (the authorisations
are pending). No training for now. Alternatives set aside: `SOURCES.md`.
