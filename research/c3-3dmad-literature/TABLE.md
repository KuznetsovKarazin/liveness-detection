# 3DMAD: works comparing RGB, depth and their fusion

Literature summary for the 3DMAD part of the study, 16 December 2026; row W8 added on 17 December 2026 at the
supervisor's request. No data opened, nothing trained. Every number and quotation has a note letter, (a)–(i),
pointing to its source in `NOTES.md` (section or table, page of the PDF); references in `REFERENCES.md`. W1–W4 and W8
were read in full, W5–W7 only as abstracts; "not read" marks information behind a paywall. A personal consideration
on the possible original contribution is in `CONSIDERATION.md`.

Abbreviations: HTER = half total error rate; EER = equal error rate; FFR/FLR = false fake / false living rate (bona
fide rejected / attacks accepted); TDR/FDR = true / false discovery rate (W3); LOO = leave one out; dev = development
set; BSIF = binarized statistical image features; SVM = support vector machine.

## Table

| # | Work | Modalities on 3DMAD | Protocol | Subject separation | Threshold | Metrics | Main results per modality | Code / fold lists | Reproducible? |
|---|---|---|---|---|---|---|---|---|---|
| W1 | Erdogmus and Marcel, BTAS 2013 | grey level and Kinect depth, separately; no fusion | 7/5/5 subjects (train/dev/test), 1000 random splits, errors averaged | yes, non-overlapping sets | EER on dev; HTER on dev and test (Figure 5) | HTER | block LBP + LDA, described as the general best: grey level 0.95%, depth 1.27% (a) | scripts published (`maskattack.lbp`); LDA and SVM splits unseeded (a) | partially: the rule, not the 1000 splits; numbers not labelled dev or test |
| W2 | Erdogmus and Marcel, IEEE TIFS 2014 | grey level ("2D") and Kinect depth ("2.5D", accumulated over 30 frames), separately; fusion only on Morpho (b) | LOO, 17 folds (one per mask); the other 16 halved into train and dev | yes | FFR = FLR on dev, HTER on dev and test | HTER, mean ± sd over folds | best (regular block LBP + LDA): grey level 0.12 ± 0.47%, depth 3.91 ± 6.04% (b) | scripts published (`maskattack.study`): fixed order, no randomness (b) | largely: rule in the paper, order in the code |
| W3 | Te et al., ICME 2020 (numbers from the preprint: Hu et al., arXiv 1811.11594 v2) | RGB and depth, two-branch fusion; ablation without depth (RGB only); no depth-only model | ablation: LOOCV (unit not stated); comparison: "8 subjects for training, 5 for validation, and 5 for test" (c) | fold lists not given | not stated | TDR at FDR; HTER | TDR at FDR 1%: RGB only 75.7%, RGB + depth 97.8%; HTER of the full model 0% (c) | none found | no: 18-subject split on 17 subjects, no threshold, no code |
| W4 | Haider and Hel-Or, Sensors 2022 | depth only: per-pixel temporal variance over 10 frames (no depth values, no RGB) | 14 + 14 sessions for training, 3 + 3 for test (subjects "not seen in the training"), one split; one bona fide session per subject (derived) (d) | yes, by the authors' statement | SVM decision; no development set described | accuracy | 95.11% per noise image, 96.67% per video by vote (d) | no code; split subjects not listed | no: one unlisted 3-subject test split |
| W5 | Sun, Huang and Liu, ICPR 2018 | RGB and Kinect-type depth, correlation and fusion (abstract) (e) | intra- and cross-dataset with own data and 3DMAD (abstract) | not read | not read | not read | not read | none found | not assessable |
| W6 | Teng et al., CCBR 2024 | RGB and depth scores, quality-weighted fusion (abstract) (e) | not read | not read | not read | not read | not read | none found | not assessable |
| W7 | Chen et al., FG 2020 | RGB and geometry "delivered by depth sensors or reconstructed from RGB images"; which one on 3DMAD not stated (e) | not read | not read | not read | not read | not read | none found | not assessable |
| W8 | Raghavendra and Busch, ICIP 2014 | colour ("RGB Image" in Figure 2) and Kinect depth: periocular spectrogram and global BSIF on both, nose-region area on colour only; four linear SVMs, weighted score fusion; no colour-only or depth-only result (i) | 5/5/7 subjects (train/dev/test), partition repeated 10 times, results averaged; how subjects are drawn, and which sessions and frames are used for detection, not stated (i) | stated ("independent (non-overlapping)" groups); subjects not listed, not verifiable | EER on dev ("EERd"), HTER on test; fusion weights set on dev | HTER (FFR and FLR defined, not reported); no spread over the 10 runs | fused system only: HTER 0.03%; the authors' reimplementations of LBP-SVM 8.14% and of W1's LBP-LDA 9.16% on their protocol (i) | no code, no subject lists, no seed; BSIF filter size, SVM settings and fusion weights not given (i) | no: 10 unlisted splits, unit (frame or video) not stated |

Reference point, not a row: two recent works read in full use only the RGB stream of 3DMAD, although the dataset
also has depth; the survey by Jia, Guo and Xu makes the same observation for the methods it lists (f).

## What is actually reproducible

- Among the works read in full, only W1 and W2 (the dataset's authors) give grey-level and depth results with a
  protocol whose rule can be rebuilt: subject-disjoint groups, threshold on dev, code published. W2 is the closer one,
  but its numbers are not labelled dev or test and its published version was not read (b). W1's LDA script draws its
  1000 splits without a seed, so they cannot be rebuilt (a).
- The official access package `bob.db.maskattack` fixes one public split: subjects 1–7 for training, 8–12 dev, 13–17
  test; sessions 1–2 bona fide and session 3 mask (h). Its sizes and session roles match the protocol defined in W1
  (§5.1), which W1 uses for its verification experiment but not for its anti-spoofing results (1000 random splits);
  W1 does not list the subjects, and no work read in full reports anti-spoofing results on this fixed split (a); W8
  uses 5/5/7 subjects repeated 10 times (i).
- Among the works read in full, none gives colour, depth and fusion on 3DMAD under one protocol: W1 and W2 lack
  fusion, W3 lacks depth alone, W4 has depth noise only, W8 reports only the fused result. W5–W7 claim fusion in
  their abstracts.
- No work read in full publishes its fold lists (none were found for W5–W7); only W2's can be derived. The
  leave-one-out protocols differ (W2: first 8 / last 8; (f): 8/8 and 10/6 random over 20 rounds; W3: unspecified),
  and W8 uses its own 5/5/7 split repeated 10 times, so rows are not comparable. No code was found for W3–W8.

## What remains open

- A paired colour / depth / fusion comparison on the same folds, frames and face region, threshold fixed on dev,
  with error counts on the 85 attack and 170 bona fide recordings (derived from W1, (a)). Colour or grey level is
  already near zero error in W1, W2 and (f), so differences are counts with uncertainty, not rankings.
- What depth contributes on 3DMAD. In W2 the best depth result is worse and far more variable than the best
  grey-level one (3.91 ± 6.04% against 0.12 ± 0.47%; per-image LBP is the exception), and the authors see a "serious
  generalization problem", especially for depth (b). W2 accumulates and smooths depth over 30 frames (at least for
  verification); W1 crops and normalizes each frame, with no accumulation described (a). In W4 the temporal variance
  of depth alone separates masks from faces on 3 held-out subjects (95.11% per noise image), "most likely" through
  material and reflectivity (d). W8 fuses colour and depth but reports no result for depth alone (i). No work read
  in full separates facial shape from sensor and material effects.
- Confounds that none of the works read in full controls: all attacks are worn by a single operator, attacks come
  from a different session than bona fide recordings, one mask supplier and material, one sensor, controlled
  conditions (a).
- Cross-dataset results involving 3DMAD, among the works read in full: RGB towards 3DMAD (f) and one RGB + depth
  model (W3: HTER 34.0% towards 3DMAD, 48.1% from 3DMAD (c)); none for depth alone. W5 reports such tests in its
  abstract (e).
- The full texts of W5–W7 and the published versions of W2 and W3 are needed to complete or confirm their rows.

## Identified, full text not read

The survey of Jia, Guo and Xu lists three more works on 3DMAD as using 2D and 2.5D images. One of them, Raghavendra
and Busch, ICIP 2014, has since been read in full and is row W8. The full texts of the other two are closed and their
abstracts do not mention depth, so they are not rows. Figures as reported by the survey, not verified at the source
(g):

- Raghavendra and Busch, FUSION 2014 (IEEE Xplore 6916069): ACER 4.78%, protocol not given.
- Naveen, Fathima and Moni, ComNet 2016 (DOI 10.1109/CSN.2016.7823994): HTER 7.65%, random partition.
