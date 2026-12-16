# Sources of `PROTOCOL.md` and checks still open

Public documentation only, read on 8 and 13 December 2026: web pages (dataset pages, package descriptions, package
documentation and source code shown online) and the two papers of the dataset's authors. No file of the dataset and
no protocol archive was opened.

## Sources

- D1: Idiap, 3DMAD dataset page, https://www.idiap.ch/en/scientific-research/data/3dmad
- D2: Zenodo, 3D Mask Attack Dataset (3DMAD), v1 (public description; the files are under restricted access),
  https://zenodo.org/records/4068477
- D3: `bob.db.maskattack` 0.0.4, documentation site: source of `models.py`,
  https://www.idiap.ch/software/bob/docs/bob/bob.db.maskattack/v0.0.4/_modules/bob/db/maskattack/models.html
  (and, in the same site, the source of `query.py`, the API page and the user guide)
- D4: `maskattack.lbp` 1.0.4, package description on PyPI, https://pypi.org/project/maskattack.lbp/
- D5: N. Erdogmus and S. Marcel, "Spoofing in 2D Face Recognition with 3D Masks and Anti-spoofing with Kinect",
  BTAS 2013, DOI 10.1109/BTAS.2013.6712688 (the citation requested by D1 and D2); copy of the Idiap publications
  site, https://publications.idiap.ch/attachments/papers/2013/Erdogmus_BTAS_2013.pdf
- D6: N. Erdogmus and S. Marcel, "Spoofing Face Recognition with 3D Masks", IEEE TIFS, 2014; copy of the Idiap
  publications site (the submitted manuscript, dated September 2013),
  https://publications.idiap.ch/attachments/papers/2014/Erdogmus_IEEETIFS_2014.pdf
- D7: `bob.db.maskattack`, source of `create.py` on the `master` branch of the package repository,
  https://gitlab.idiap.ch/bob/bob.db.maskattack/-/raw/master/bob/db/maskattack/create.py
- D8: `maskattack.study` 1.0.0, package description on PyPI, https://pypi.org/project/maskattack.study/
- D9: `maskattack.study`, source of `analyze/lbp.py`, `antispoof/lbp.py` and `antispoof/plot.py` on the `master`
  branch of the package repository, https://gitlab.idiap.ch/bob/maskattack.study (read as web pages on 13 December
  2026)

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
| Leave-one-out protocol: 17 folds, one per mask; the subject of the mask is the test set; of the remaining 16, "the first 8" are training and the rest development (verification experiments), "non-overlapping equal partitions" (countermeasure experiments); threshold where the two error rates are equal on development; HTER on development and test; mean and standard deviation over the folds | D6 §VI-A.3, §VI-B.3 | documented; D6 does not say how "the first 8" are counted; the authors' scripts (D9, row below) take the other subjects in identifier order; `PROTOCOL.md` uses instead the cyclic rule (each subject 8 times in training, 8 in development, once in test), for its balanced roles, as the supervisor asked on 12 December 2026 if no official lists were available (none was found: last row of this table); confirmed by the supervisor on 15 December 2026; the folds are therefore not the authors' |
| Fusion of colour and depth scores: only on another database, with fixed weights (0.6 and 0.4) and no normalisation; weights tuned on the test set are criticised | D6 §VI-B.2 | documented; no fusion on 3DMAD in D5 or D6 |
| Colour, depth and eye positions are read from one HDF5 file per recording; subject sets `world`, `dev`, `test` in the database interface | D3 (source code) | read in the code |
| The database interface assigns subjects 1–7 to `world`, 8–12 to `dev` and 13–17 to `test`, by identifier, and reads client, session and shot from the first three `_`-separated fields of the `.hdf5` file names | D7 (source code) | read in the code of the `master` branch, not checked on the files; the sizes are the 7, 5 and 5 of D5 §5.1 |
| Leave-one-out folds in the authors' scripts (verification, `analyze/lbp.py`, and countermeasure, `antispoof/lbp.py`, the same lines): for each mask, the other 16 subjects in identifier order (1–17), the first 8 training and the last 8 development; so subjects 1–8 are in training in all their 16 folds and never in development, subject 9 is 8 times in each, subjects 10–17 are never in training | D9 (source code) | read in the code, not run; the counts are derived; the other verification scripts of D9 were not read |
| The countermeasure script takes the EER threshold on the development scores and computes the HTER on the test group at that threshold; the plotting script prints mean and standard deviation over the folds of the development EER and of the test HTER | D9 (source code) | read in the code, not run |
| No published list of the folds and no option that selects a fold | D3 (`models.py`, `query.py`, API page, user guide), D4, D7, D8 | searched on 13 December 2026 |

## Not documented in the sources read (to be checked on the files, before anything is trained)

1. Whether depth is registered pixel by pixel to RGB (the authors crop both with the same eye positions).
2. The stored depth values: range, invalid values, and whether they are raw sensor values (D6 §VI-A.3 converts "the
   raw depth data" to world coordinates with the calibration of the device, and fills holes); whether the calibration
   parameters are distributed.
3. Whether the operator is one of the 17 subjects.
4. Whether the subject identifiers of the files follow the order 1–17 that the authors' scripts (D9) use for "the
   first 8": the naming scheme of the files is read only in the code of D7.
5. Whether every file holds 300 frames in both streams.
6. Whether the `world`, `dev` and `test` sets of D7 (subjects 1–7, 8–12 and 13–17) are the split of 7, 5 and 5
   subjects of D5 §5.1.
7. What the program that writes the inventory for `check_structure.py` needs from the files: the layout of the
   folders (to be given to its option `--layout`), whether the file names follow `<subject>_<session>_<shot>.hdf5`
   with these three fields only (and with or without leading zeros), and the names of the datasets inside each HDF5
   file for colour, depth and eye positions.

## Alternatives set aside

Confirmed by the supervisor on 12 December 2026 (`PROTOCOL.md`): the leave-one-out split is used instead of the
protocol of D5 §5.1 (one random split of 7, 5 and 5 subjects, repeated in D5 over 1000 random assignments; the
`world`, `dev` and `test` sets of D7 have these sizes), and the fixed mean of the two scores instead of a fusion
weight chosen on development data.

Confirmed by the supervisor on 15 December 2026 (`PROTOCOL.md`): the cyclic rule instead of the fold rule of the
authors' scripts (D9), with 8, 8 and 1 subjects per fold. With the authors' rule the training and development roles
are not balanced: subjects 1–8 are never in development and subjects 10–17 never in training. With the cyclic rule
the folds are not the authors': only those of subjects 1 and 17 coincide. The manifest check rejects the authors'
rule by design (its balance checks); keeping it would change the check.

## Not read

The licence text and the dataset files (restricted on D2).
