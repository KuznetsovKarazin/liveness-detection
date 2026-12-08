# Sources of `PROTOCOL.md` and checks still open

Public documentation only, read on 8 December 2026: four web pages and the two papers of the dataset's authors. No
file of the dataset and no protocol archive was opened.

## Sources

- D1: Idiap, 3DMAD dataset page, https://www.idiap.ch/en/scientific-research/data/3dmad
- D2: Zenodo, 3D Mask Attack Dataset (3DMAD), v1 (public description; the files are under restricted access),
  https://zenodo.org/records/4068477
- D3: `bob.db.maskattack` 0.0.4, source of `models.py`,
  https://www.idiap.ch/software/bob/docs/bob/bob.db.maskattack/v0.0.4/_modules/bob/db/maskattack/models.html
- D4: `maskattack.lbp` 1.0.4, package description on PyPI, https://pypi.org/project/maskattack.lbp/
- D5: N. Erdogmus and S. Marcel, "Spoofing in 2D Face Recognition with 3D Masks and Anti-spoofing with Kinect",
  BTAS 2013, DOI 10.1109/BTAS.2013.6712688 (the citation requested by D1 and D2); copy of the Idiap publications
  site, https://publications.idiap.ch/attachments/papers/2013/Erdogmus_BTAS_2013.pdf
- D6: N. Erdogmus and S. Marcel, "Spoofing Face Recognition with 3D Masks", IEEE TIFS, 2014; copy of the Idiap
  publications site (the submitted manuscript, dated September 2013),
  https://publications.idiap.ch/attachments/papers/2014/Erdogmus_IEEETIFS_2014.pdf

## Facts used by the protocol, with background

| Statement | Source | Status |
|---|---|---|
| 17 subjects; three sessions; two real-access sessions two weeks apart; third session with mask attacks "performed by a single operator (attacker)" | D5 §3.2; D1, D2 | documented |
| In the attack session "an attacker is wearing the subject's mask" | D5, caption of Figure 2 | documented; the subject of an attack recording is therefore the subject of the mask |
| One life-size wearable mask (hard resin) and one paper-cut mask ordered for each of the 17 subjects from one service; the paper-cut masks are distributed with the database but not used in D5 | D5 §3.1 | documented; "one PAI species" is derived |
| 5 videos of 10 seconds per session and person; 255 colour and depth videos of 300 frames | D5 §3.2 | documented |
| 170 bona fide and 85 attack recordings | 17 × 2 × 5 and 17 × 5 | derived |
| Kinect for Xbox 360, 30 frames per second; depth 640×480, 11 bit; RGB 640×480, 8 bit per channel | D5 §3.2; D1 | documented |
| Eye positions relative to the RGB image (D1), labelled by hand at every 60th frame and linearly interpolated | D1; D5 §3.2 | documented |
| Well-controlled recording conditions: uniform background, adjusted lighting | D5 §3.2; D1 | documented |
| The authors' countermeasure analysis is per video, on LBP histograms averaged over the frames of the video; colour and depth frames are cropped to 64×64 using the annotated eye positions | D5 §4, §5 | documented |
| Protocol defined by the authors: one random split of 7, 5 and 5 subjects for training, development and test; the test set "should be solely used to report performances" | D5 §5.1 | documented |
| In the countermeasure analysis the split is repeated over 1000 random assignments keeping the sizes, and the error rates are averaged; HTER at the EER threshold computed on the development set | D5 §5.3; D4 | documented |
| Reported with block-based LBP and LDA over the 1000 random splits: HTER 0.95% (colour) and 1.27% (depth) | D5 §5.3 | documented; the text does not say whether on development or test |
| Reported with regular block-based LBP and LDA in the leave-one-out protocol: 0.12 ± 0.47% (colour) and 3.91 ± 6.04% (depth) | D6 §VI-B.5 | documented in the submitted version of D6; mean ± standard deviation over the 17 folds; the text does not say whether on development or test |
| Leave-one-out protocol: 17 folds, one per mask; the subject of the mask is the test set; of the remaining 16, "the first 8" are training and the rest development (verification experiments), "non-overlapping equal partitions" (countermeasure experiments); threshold where the two error rates are equal on development; HTER on development and test; mean and standard deviation over the folds | D6 §VI-A.3, §VI-B.3 | documented; the order behind "the first 8" is not defined |
| Fusion of colour and depth scores: only on another database, with fixed weights (0.6 and 0.4) and no normalisation; weights tuned on the test set are criticised | D6 §VI-B.2 | documented; no fusion on 3DMAD in D5 or D6 |
| Colour, depth and eye positions are read from one HDF5 file per recording; subject sets `world`, `dev`, `test` in the database interface | D3 (source code) | read in the code; the subject lists were not read |

## Not documented in the sources read (to be checked on the files, before anything is trained)

1. Whether depth is registered pixel by pixel to RGB (the authors crop both with the same eye positions).
2. The stored depth values: range, invalid values, and whether they are raw sensor values (D6 §VI-A.3 converts "the
   raw depth data" to world coordinates with the calibration of the device, and fills holes); whether the calibration
   parameters are distributed.
3. Whether the operator is one of the 17 subjects.
4. The identifier order of the subjects used by D6 for "the first 8", the naming scheme of the files and the subject
   lists of the distributed protocols.
5. Whether every file holds 300 frames in both streams.
6. Whether the `world`, `dev` and `test` sets of D3 are the split of 7, 5 and 5 subjects of D5 §5.1, and which
   subjects they hold.

## Not read

The licence text and the dataset files (restricted on D2).
