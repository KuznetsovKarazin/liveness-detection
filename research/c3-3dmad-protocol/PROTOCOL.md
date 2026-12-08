# 3DMAD: RGB, measured depth and their fusion on the same recordings (protocol, draft v0.1)

Card C3, 8 December 2026. From the public documentation only (web pages and the two papers of the dataset's
authors): no dataset file opened, no image downloaded, nothing trained. Sources and open checks: `SOURCES.md`.
Manifest check on invented data: `README.md`.

**Question.** On the same 3DMAD recordings, in groups with no bona fide subject or mask in common, how do APCER and
BPCER, at a threshold fixed on development data, differ between a detector on RGB, one on measured depth and their
score fusion? Depth estimated from RGB is a separate experiment.

**Data as documented** (D1, D2, D5). 17 subjects, 3 sessions each: sessions 1 and 2 bona fide, two weeks apart;
session 3 mask attacks "performed by a single operator (attacker)", with one hard resin mask per subject. Per
subject and session 5 videos of 10 seconds: 255 colour and depth videos of 300 frames (derived: 170 bona fide, 85
attack). Kinect, 30 frames per second: depth 640×480, 11 bit, and RGB 640×480, 3×8 bit; eye positions relative to
RGB.

**Unit and pairing.** The unit is the recording (per video also in D5); its score is the mean of its frame scores
(probability of attack; label 0 bona fide, 1 attack). A recording enters only with both modalities and the same
subject, session, label and frame count in the two. Frames are paired by index; both detectors see the same frames
and the same face region, located from the eye positions as in D5 (if depth is not registered to RGB, the protocol
is amended before any training). Failing recordings are listed and removed for all three systems. On the remaining
manifest `check_manifest.py` must report no problem, the counts are compared with the documented ones, and the
SHA-256 of manifest and fold table are recorded before training.

**Groups.** The leave-one-out protocol of D6: 17 folds, one per subject. In fold *k* subject *k* is the test group
(10 bona fide and 5 attack recordings); of the other 16, the first 8 are the training group and the last 8 the
development group (80 and 40 each); D6 does not define the order: identifier order here, to be checked. An attack
recording goes with the subject whose mask is worn.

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
PAI species, controlled conditions. Per-fold results (15 test recordings) are read only pooled. With regular
block-based LBP and LDA on this split, the authors report HTERs of 0.12 ± 0.47% (colour) and 3.91 ± 6.04% (depth),
mean ± standard deviation over the folds, test or development not stated (D6, submitted version; 0.95% and 1.27%
over the random splits of D5): if RGB is as accurate here, very few errors are left for depth or fusion to remove.

**Open points for the supervisor.** (1) Model and budget: proposal, LivenessNet of C2, trained from scratch, three
seeds: 17 × 2 × 3 = 102 trainings, cost measured on one fold first. (2) Split: the leave-one-out above (D6), or the
protocol defined in D5: one random split of 7, 5 and 5 subjects (presumably the `world`, `dev` and `test` sets of
D3; lists not read), repeated in D5 over 1000 random assignments. (3) Fusion: the fixed mean, or a weight chosen on
development data from a grid fixed in advance (D5 and D6 report no colour–depth fusion on 3DMAD).
