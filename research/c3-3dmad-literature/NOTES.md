# Notes to `TABLE.md`: source of every number

The letters match the note letters in `TABLE.md`. Page numbers are those of the PDF named for each work (full
references, addresses and dates read in `REFERENCES.md`). Quotations are verbatim; everything else is paraphrase.
"Derived" marks a value computed by us from the source, not printed in it.

## (a) W1. Erdogmus and Marcel, BTAS 2013

PDF of the version on the Idiap publications site.

- Data, §3.2 (p. 3): three sessions, two bona fide and a third "in which mask attacks are performed by a single
  operator"; "5 videos of 10 seconds length" per person and session; "255 color and depth videos". Derived: 85
  attack videos (17 × 5) and 170 bona fide videos (17 × 2 × 5).
- Masks and conditions, §3.1–3.2 (pp. 2–3): 17 wearable masks from one supplier ("ThatsMyFace.com", "hard resin
  composite"); "all recordings are done using Microsoft Kinect for Xbox 360"; "The recording conditions for all three
  sessions are well-controlled".
- Features, §4 (p. 3): LBP histograms per frame; "means of all histograms from each video are computed".
- Preprocessing, §5 (p. 4): "all color and depth frames in the database are pre-processed; i.e. converted to
  gray-scale, then cropped and normalized to 64 × 64" using the eye positions. No accumulation of depth frames is
  described.
- Protocol of the database, §5.1 (p. 4): subjects "divided into 3 randomly chosen non-overlapping sets"; "7, 5 and
  5"; training "is done with training and development sets, if needed. The test set should be solely used to report
  performances." For spoofing vulnerability the dev and test sets are divided into enrolment and probe partitions:
  "the first sessions are assigned as enrolled gallery samples, the second and third sessions are used for real and
  mask probing, respectively". §5.2 (p. 4) uses this protocol for a verification experiment ("65.70% of the mask
  attack attempts in the test set" accepted). The subjects of each set are not listed. These sizes and session roles
  match the fixed split of `bob.db.maskattack` (h); only the anti-spoofing experiments (§5.3) use 1000 random splits.
- §5.3 (p. 5): "1000-fold cross validation method is adopted"; client identifiers "randomly assigned … respecting
  their initial sizes"; "a random seed is used to initialize the pseudo-random number generator" (no value given);
  "the scores are computed for both development and test sets"; "HTERs are calculated at the EER threshold computed
  on the development set"; "a general trend that classification
  of block-based LBP features with LDA gives best results with both color and depth images, for which HTER values are
  found to be 0.95% and 1.27%, respectively". Figure 5 (p. 5) gives the HTERs "for both development and test sets";
  the sentence with the two numbers does not say which.
- Code: package `maskattack.lbp` (cited in the paper, footnote 2, p. 2). Source read as text on 16 December 2026,
  GitLab master branch: `ldatrain_lbp.py` and `svmtrain_lbp.py` set `fold_num = 1000`, take `id_list =
  range(1,18)`, call `random.shuffle(id_list)` in every fold and use `id_list[0:7]`, `[7:12]`, `[12:17]`; neither
  sets a seed. Only `cmphistmodels.py` (χ² distance) calls `random.seed(42)`, once before the fold loop. Whether the
  PyPI release matches the master branch was not checked.

## (b) W2. Erdogmus and Marcel, IEEE TIFS 2014

PDF of the submitted manuscript ("journal submission under review, September 2013"); the published version was not
read.

- Modality: footnote 1 (p. 3): "we will refer to grayscale texture images as 2D and to depth maps as 2.5D"; §VI-A.3
  (p. 8): the 2D images of 3DMAD are "cropped, geometrically normalized using the eye positions … and converted to
  grayscale".
- Depth preprocessing, §VI-A.3 (verification experiments, p. 8): raw depth converted to world coordinates; "every 30
  frames are accumulated into one model, resulting in 10 face models per video"; "holes are filled via linear
  interpolation and then bilateral smoothing is applied"; the 2.5D depth maps are taken from these models; "every
  30th frame is used for the experiments in 2D". The anti-spoofing section (§VI-B.3, p. 11) speaks of LBP features
  "extracted from both 2D and 2.5D data" and does not say whether the same preprocessing is used there.
- Folds: §VI-A.3 (p. 8): "From the remaining 16 clients, the first 8 is assigned to the training and the rest to the
  development set"; §VI-B.3 (p. 11) refers back to it ("Similar to face verification experiments") and states that
  "the remaining 16 clients are divided in non-overlapping equal partitions for training and development". Code
  (`maskattack.study`, `antispoof/lbp.py`, GitLab master branch, read as text on 16 December 2026): `id_list =
  range(1,18)`, `id_list.remove(mask)`, `train_list = id_list[0:8]`, `dev_list = id_list[8:16]`; no random element.
- Threshold, §VI-B.3 (p. 11): "the operating point where FFR is equal to FLR in the development set and HTERs are
  calculated for both sets".
- Results, §VI-B.5 Discussion (p. 12), all with LDA: grey level, regular block-based LBP "0.12 ± 0.47%", modified
  block-based LBP "0.50 ± 0.95%"; depth, regular block-based "3.91 ± 6.04%", multi-scale "5.0 ± 8.61%". Depth is not
  worse in every setting: "For block-based and multi-scale LBP approaches, performance of 2D images are again higher
  than the 2.5D images, on the other hand for LBP features extracted per-image, 2.5D images are observed to provide
  better results." The text does not say whether the numbers are dev or test; deviations "are observed to be larger
  for test sets", pointing to "a serious generalization problem for most of the tested counter measures, especially
  when the 2.5D depth maps are utilized" (pp. 12–13).
- Fusion: on Morpho only (§VI-B.4, Table II, p. 11): "The fusion in fact influenced the success rates negatively."
- Other metrics: ROC curves for 3DMAD, computed by merging dev and test (Figure 8, p. 12).
- Reproducibility caveats: numbers not labelled dev or test; published version not read; fold order taken from the
  code, not the paper.

## (c) W3. Te, Hu and Guo, ICME 2020; numbers from the preprint

PDF of arXiv 1811.11594 v2 (13 December 2018; five authors: Hu, Te, He, Chen, Guo). The ICME version (three authors)
was not read; all numbers below come from the preprint.

- Input, §4.4 (p. 5): "color and depth channels are fed into two similar branches without weight sharing"; the
  hypergraph is built from 68 landmarks detected on the RGB image (§4.2, p. 4).
- Metrics, §6.1 (p. 6): "False Discovery Rate (FDR), True Discovery Rate (TDR)", HTER among others.
- Ablation, §6.2.1 (p. 7): "Model 2 is our model with the depth channel removed, i.e., only the RGB cue is taken as
  the input"; "Model 4 is the proposed complete model"; since the "documentation doesn't define the index of
  validation", the authors "follow the leave-one-out-cross-validation (LOOCV) settings and calculate the average
  value" (the unit left out is not stated). Table 1 (p. 7), TDR at FDR = 1%, 5%, 10%, 20%: Model 2 75.7, 80.5, 84.6,
  93.3%; Model 4 97.8, 100, 100, 100% (text, p. 7: 100% TDR "when FDR is beyond 5%").
- Comparison, §6.2.2 (p. 7): "selecting 8 subjects for training, 5 for validation, and 5 for test", citing W1 as
  the protocol (8 + 5 + 5 = 18; the dataset has 17; W1 says 7/5/5). Table 2 (p. 7): HTER 0% for the full model.
- Cross-dataset, §6.2.3 (p. 7) and Table 5 (p. 8), with the authors' FA3D set reduced to mask attacks: HTER 34.0%
  (column "FA3D-3DMAD", towards 3DMAD) and 48.1% (column "3DMAD-FA3D", from 3DMAD); the text gives "49%" for the
  latter.
- No threshold rule is given (the word "threshold" does not occur); no code address.

## (d) W4. Haider and Hel-Or, Sensors 2022

Publisher PDF (open access), §5 "Distinguishing Real from Fake Faces Using Sensor Noise", pp. 7–8.

- Data (p. 7): "17 real face sessions and 17 mask sessions"; "Each session consists of five videos of 300 frames
  each". Noise image (p. 7): "variance of depth values at each pixel across the 10 consecutive depth images".
- Split (p. 8): "The training set consisted of 14 real sessions, and 14 mask sessions resulting in a total of 4200
  noise images"; "The test set consisted of the remaining subjects not seen in the training and included 3 real and 3
  fake sessions totaling in 900 noise images".
- Classifier and results (p. 8): "coarse Gaussian SVM (kernel scale 390, 5-fold cross validation)" (on which data
  not stated; no development set is described); "95.11% success rate in determining real from fake on the test set"; "increases the accuracy to 96.67%
  by voting on the 30 noise images associated with each video". Derived: 30 test videos (6 sessions × 5), so one
  video misclassified.
- Explanations by the authors: for the noise plots (p. 7), "most likely due to the difference in material and
  temperature between skin and mask"; for the result (p. 8), "most likely due to the difference in material and
  reflectivity between skin and mask". The variance map is a spatial map of the face: it does not contain the depth
  values, but the paper does not show that it carries no shape information.
- Derived: 17 bona fide sessions means one of the two bona fide sessions per subject, which one not stated; 4200 = 28
  sessions × 5 videos × 30 noise images; 900 = 6 × 5 × 30. No code address; data statement only (p. 14).

## (e) W5–W7, abstracts only

- W5 (OpenAlex record, paraphrased): RGB-D images from low-cost sensors such as Kinect, colour–depth feature
  correlation and fusion, own data and 3DMAD, intra- and cross-dataset tests.
- W6 (abstract on the publisher page, read in a browser on 16 December 2026; a later automatic check reached only a
  login page): "an adaptive fusion strategy for RGB and depth scores considering image quality", tested "on the
  CASIA-SURF, and 3DMAD datasets".
- W7 (abstract on the IEEE Xplore page, read 16 December 2026): geometry "delivered by depth sensors or reconstructed
  from RGB images"; "evaluated on three public benchmarks, i.e. 3DMAD, HKBU-MARs V1 and SMAD", with results described
  as state of the art; the abstract does not say which geometry source is used on 3DMAD.
- No number is taken from W5–W7.

## (f) Reference point: RGB-only works

- Jiang et al., PDF of arXiv 2505.03610 v1 (numbering as in this version). Section 4.1 (pp. 7–8): "Note that only
  RGB images are used in our experiments"; "One subject is randomly selected as the test set", eight random subjects
  for training and the remaining eight for development, results "averaged over 20 rounds"; "Note that EER is
  calculated based on the development set"; "HTER is computed using thresholds derived from the development set"
  (the type of threshold is not stated). Table 2 (p. 9, intra-3DMAD), their method: HTER 0.33 ± 0.56% (test,
  threshold from development data), EER 0.11% (development set), AUC 100.00%. Table 3 (p. 10): HTER 2.13 ± 2.14%
  (HKBU-MARs V1+ → 3DMAD). Table 4 (p. 10): HTER 1.04% (HiFiMask → 3DMAD). Section 2.1.2 (p. 3) describes its
  reference [39], Raghavendra and Busch, ICIP 2014 (now W8, see (i)).
- Jia et al. (TCSVT), PDF of arXiv 2005.06514 v3 (13 December 2020). Inputs in RGB and YCbCr colour spaces (§IV,
  p. 5). §V-A (p. 6): "20 rounds of LOOCV with each round randomly selecting 10 subjects for training and 6 for
  validation". Table VIII (p. 10): APCER, BPCER and ACER 0.00 ± 0.0 for MC FBC-VGG-16 and MC FBC-ResNet-50.
- Jia, Guo and Xu (survey, Pattern Recognition 98, 107032, PDF), p. 9: "although the 3DMAD database provides both 2D
  color images and 2.5D depth maps, most algorithms only extract features from 2D color images".

## (g) Identified works, as reported by the survey

Jia, Guo and Xu, Pattern Recognition 98 (2020) 107032, PDF. These values are second-hand and were not verified at
the source, except those of ICIP 2014, later checked against the full text (i).

- Raghavendra and Busch, ICIP 2014 (survey reference [30], p. 12): text, p. 5, features "extracted from both 2D color
  and depth images on 3DMAD", HTER 0.03% with linear SVM; the publisher abstract itself reports "HTER = 0.03%" on
  3DMAD; Jiang et al. (Section 2.1.2, p. 3, their reference [39]) also describe it as using depth maps; Table 3 (p. 5): "Local features + global BSIF on 2D and
  2.5D images", "HTER = 0.03% (SVM)"; Table 11 (p. 10): images "2D+2.5D", protocol "RP" (random partition), HTER
  0.03. This work was later read in full and is row W8 (see (i)); the full text agrees on depth, linear SVM and HTER
  0.03%, while "random partition" is the survey's wording: the paper says the partition is repeated 10 times, without
  saying how the subjects are drawn.
- Raghavendra and Busch, FUSION 2014 (survey reference [31], p. 12): Table 3 (p. 5): "Local and global LBP + BSIF on
  2D and 2.5D images", 3DMAD, "ACER = 4.78% (SVM)"; not in Table 11; protocol not given.
- Naveen, Fathima and Moni, ComNet 2016 (survey reference [33], p. 12): Table 3 (p. 5): "Local and global LBP + BSIF
  on 2D and 2.5D images", 3DMAD, "HTER = 7.65% (Euclidean distance)"; Table 11 (p. 10): "2D+2.5D", "RP", 7.65.
- The abstracts on the publisher pages (IEEE Xplore, read 16 December 2026) of the three works do not mention depth,
  Kinect or 2.5D; the FUSION 2014 abstract speaks of 2D and 3D masks (attack types), not of depth data.
- Full texts: closed access for all three (IEEE Xplore sign-in; OpenAlex status "closed"), checked 16 December 2026.
  The ICIP 2014 full text was later obtained as a conference proceedings copy (see (i)).

## (h) Official split: `bob.db.maskattack`

Package page https://pypi.org/project/bob.db.maskattack/ (version 0.0.5, released 2 October 2020) and source file
`bob/db/maskattack/create.py` (GitLab master branch), both read on 16 December 2026. The clients are `range(1,18)`;
`if id < 8` → "world" (training), `elif id < 13` → "dev", otherwise "test": subjects 1–7, 8–12, 13–17. Protocols
"verification" and "classification"; in "classification" each group takes sessions [1, 2] for the bona fide purposes
("trainReal", "classifyReal") and session [3] for the mask purposes ("trainMask", "classifyMask"). The session roles
are inferred from these purpose names; the code does not label the sessions.

## (i) W8. Raghavendra and Busch, ICIP 2014

Conference proceedings copy, PDF of five pages (printed pages 323–327; PDF p. 1 = printed p. 323). Added at the
supervisor's request on 17 December 2026.

- Data, §3 (p. 3): 3DMAD as in W1 (17 subjects, Kinect, masks from one supplier, three sessions, 5 videos per subject
  and session, "255 color and depth videos with 300 frames each").
- Modalities, Figure 2 (p. 2): the Kinect capture feeds an "RGB Image" branch and a "Depth Image" branch, each with
  local and global features and one SVM per feature type. Whether the colour image is converted to grey level before
  feature extraction is not stated (§2.1.1 and §2.1.2 speak of the "2D image").
- Local features, §2.1.1 (p. 2): periocular region found with a Haar cascade detector; spectrogram by STFT of the
  region turned into a vector (Hamming window, "25msec" with 50% overlap; the meaning of a time duration on an image
  vector is not explained); ratio of low- to high-frequency power, computed on the 2D image and on the depth image;
  nose region found with a Haar cascade, its area used as a feature on the 2D image only ("only from the 2D image").
- Global features, §2.1.2 (pp. 2–3): BSIF histograms with open-source filters, on the 2D image and on the depth image.
  Filter size and number of bits are not given.
- Fusion, §2.1.3 (p. 3): four linear SVMs (2D local, depth local, 2D global, depth global), combined by a weighted sum
  (Equation 6); weights from the individual performance of each classifier "on the development database". The
  weight values and the SVM settings are not given.
- Protocol, §3.1 (p. 3): three "independent (non-overlapping)" groups: 5 subjects for training (SVMs only), 5 for
  development (parameters such as fusion weights), 7 for testing ("solely used to report the performance"); "We
  repeat this data partition for 10 times" and average over the runs. How the subjects are assigned in each
  repetition (random or not, seed) is not stated; no subject lists. For the vulnerability of the face recognition
  baseline, dev and test are split into reference (session 1) and probes (session 2 bona fide, session 3 mask); which
  sessions and frames are used to train and score the detector is not stated. The sizes 5/5/7 differ from the 7/5/5
  of W1 (a), which W8 cites for the dataset. §3.2 (p. 3) adds that the results are presented "assuming the
  verification protocol", without saying which protocol this is; these sizes differ from those of the
  fixed split of `bob.db.maskattack` (7/5/5), which also has a protocol named "verification" (h).
- Metrics and threshold, §3.2 (pp. 3–4): FFR (bona fide classified as mask; NPCER in the ISO/IEC working draft
  30107-3:2014 cited by the authors) and FLR (mask classified as bona fide; APCER); HTER = (FFR + FLR)/2 on the test
  set at the dev EER threshold ("EERd"). For the detector, only HTER is reported numerically; no spread over the 10
  runs.
- Results, Table 1 (p. 4), HTER (%): "Proposed scheme" 0.03; LBP-SVM (their reference [4]) 8.14; LBP-LDA (W1's method)
  9.16, both marked as reimplemented in Matlab and computed on the authors' protocol. Abstract (p. 1) and conclusion
  (p. 4) repeat 0.03%. No result is given for colour alone, depth alone or a single feature type, so the paper does
  not show what depth adds. The paper does not say on which image (colour, depth or both) the two reimplementations
  are run. The 9.16% for W1's method is far from W1's own figures (0.95% grey level and 1.27% depth, (a)); the paper
  does not discuss this.
- Vulnerability, §3.2 (p. 4): at the dev threshold the baseline face recognition system accepts "84.12%" of mask
  attacks in the test set (Figure 5); Figure 6 shows verification curves with and without the detector.
- Unit of evaluation: features are computed per "face image"; whether errors are counted per frame or per video,
  and how many frames per video are used, is not stated. Derived: with 7 test subjects there are 35 mask videos
  and at most 70 bona fide videos per run, so one misclassified video in a single run, averaged over 10 runs, would
  already give an HTER of at least about 0.07%; a mean of 0.03% therefore suggests counting on frames or on some
  other unit finer than the video, if the runs are averaged with equal weight.
- Code and data: no code address, no subject lists, no seed; the paper points to a video for "additional
  comprehensive results" (p. 4), which was not viewed.
- Internal inconsistencies, not resolved: §2.1.3 (p. 3) says the "comparison scores" are combined, while the sentence
  introducing Equation 6 speaks of combining the "decision" of the four classifiers; the legend of Figure 6 (p. 4)
  lists three curves, but the dashed curve of the baseline with the detector lies on the baseline curve, so only two
  curves can be told apart; the caption of Figure 6 mentions "different FFR" while its axes are FAR and FRR of the
  verification system; one sentence (p. 4) says the detector should reduce the spoof false acceptance rate "to make
  the overall system vulnerable to the attacks"; the abstract (p. 1) describes one linear
  SVM per feature type (local, global), while §2.1.3 (p. 3) uses four, one per feature type and image.
- Not stated: frames used per video, face detection and cropping of the whole face, image size, normalisation of depth,
  BSIF parameters, SVM cost, fusion weights, subject assignment per run.
