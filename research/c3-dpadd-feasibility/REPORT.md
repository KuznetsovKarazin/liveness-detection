# DPADD feasibility check: technical report

Dataset: Depth Presentation Attack Detection Dataset (DPADD), repository `vicanfed/depth-pad-dataset`. Paper:
Tarasov, Denisova, Fedoseev, "Detection of Presentation Attacks on Facial Authentication Systems Using Intel
RealSense Depth Cameras", *Hybrid Intelligent Systems* (LNNS), Springer, 2023, pp. 1303–1314,
DOI 10.1007/978-3-031-27409-1_119; full text not accessible.

Points 1–6 follow the supervisor's numbering. No model was trained and no image was viewed. Measured numbers come
from `tables/` (file in brackets), methods from `README.md` (section Methods), documented figures from the dataset
README; 480 is the paper's figure as quoted in the request. Labels: **measured**, **observed**, **documented**,
**hypothesis**; scenarios are marked as such.

## 1. Access and conditions of use

- **Observed (16 December 2026).** The three archives download from public MEGA links without account or form.
  **Measured:** intact, no encryption, no sub-folder; 798 files, **399** pairs, 108/48/243 in folders 1/2/3 as in the
  README [`archives.csv`].

- **Documented.** The README restricts use to non-commercial research with citation; no agreement, registration
  or signature. An MIT `LICENSE` file (2022) in the repository would allow commercial use; whether it
  covers the data is unstated; conservatively, non-commercial research until the authors confirm.

## 2. RGB–depth pairs and file structure

- **Measured.** 399 complete pairs; every name follows the documented scheme; no unpaired, extra or duplicate file
  [`structure_issues.csv`, `duplicate_content.csv`, both empty]. RGB: PNG 1920×1080 RGBA 8-bit, fully opaque. Depth:
  `.npy` `uint16`, also **1920×1080** (README: 1280×720) [`formats.csv`]. Names repeat across folders (86 of 305)
  [`name_overlap.csv`], so a sample is identified by (folder, name).
- **Measured; hypothesis.** No sensor settings are stored; every PNG names Matplotlib 3.3.4 as writer
  [`file_metadata.csv`]. Hypothesis: the RGB files were saved by a script, which may also have resized or cropped them.

## 3. Distribution of the samples

Codes (documented): distance a/b/c = 1/1.5/2 m; attack a/b/c = bona fide, printed photo, cut photo with eye
holes. Dates are ZIP timestamps: three, as the README's three dates, but folder 1 spans two and shares one with
folder 2. That they are capture dates is a **hypothesis** (persons follow one another without overlap, 4.2–58.9 min
each [`zip_time_ranges.csv`]; they could be save times).

| Folder-person | Pairs each | Attacks a/b/c each | ZIP date |
|---|---:|---|---|
| 1-a, 1-b | 54 | 27/27/0 | 2021-05-27 (1-a at 1 m: 2021-05-20) |
| 2-a, 2-b, 2-c, 2-d | 12 | 4/4/4 | 2021-05-27 |
| 3-b, 3-c, 3-d | 81 | 27/27/27 | 2021-11-30 |
| total | 399 | 151/151/97 | |

Sources: `counts_*.csv`, `design_completeness.csv`.

- **Measured.** 4 person letters (README: 5), 2 backgrounds (README: 3): background b only for label 1-a at 1 m on
  2021-05-20 (18 pairs) [`counts_folderperson_distance_background_zipdate.csv`]. Distances 141/141/117 pairs; folder
  2 has no 2 m and only 2 of 9 positions; folder 3 is a complete 3×3×9×3 design.
- **Measured.** Depth inside the labelled sector agrees with the distance labels and the left/right column letter
  [`labelled_sector_*.csv`].

## 4. Spatial correspondence between RGB and depth

- **Measured.** Depth is stored on the 1920×1080 colour grid, not as a plain nearest-neighbour upscaling
  [`upsampling_signature_by_folder.csv`]. The modal spacing between depth value changes is **3 px in all 156 pairs of
  folders 1–2 and 2 px in all 243 pairs of folder 3**, horizontally and vertically
  [`depth_value_change_spacing.csv`], i.e. one source depth sample spans about 3 or 2 px.
- **Hypothesis.** Capture at 1280×720 (folder 3) and 848×480 (folders 1–2), then reprojection onto the colour
  camera (expected blocks 2.07 and 3.13 px [`nominal_geometry.csv`]); decimation or other filters could do the same.
- **Measured.** Depth edges matched to RGB edges over shifts and scales, against a mirrored control (the same edges
  flipped left–right; side columns: positions a and c, where the flip moves the face; reliable: ≥ 0.02 % edge
  pixels) [`alignment_summary.csv`]:

| Folder, distance | Reliable pairs | Within ±8 px (%) | Best scale ≥ 1.25 (%) | Peak above control, side columns (%) |
|---|---:|---:|---:|---:|
| 1, 1 m; 2, 1 m | 35; 24 | 63; 58 | 20; 25 | 79; 67 |
| 3, 1 m | 81 | 94 | 12 | 96 |
| 3, 1.5 m; 3, 2 m | 80; 81 | 63; 57 | 14; 25 | 52; 41 |
| 1, 1.5 m; 1, 2 m; 2, 1.5 m | 33; 34; 21 | 33; 12; 29 | 30; 44; 48 | 38; 17; 0 |

- **Measured.** Folder 3 at 1 m: within a few pixels in most pairs, with a systematic offset (median 2 px
  left, 6 px up; folders 1–2: 4 px left, 4 px up). Folders 1–2 at 1 m: 37–42 % of pairs lie outside ±8 px and
  20–25 % prefer a scale ≥ 1.25, near the 1.38 of an unregistered map
  [`nominal_geometry.csv`]. At 1.5–2 m registration is **not demonstrated**: in folder 3 at 1.5 m the median peak
  (0.1974) is over twice the control (0.0825), but only 52 % of side-column pairs beat it individually.

## 5. Missing or invalid depth values

- **Measured.** Zero is the only out-of-range value; no 65535 [`invalid_depth_by_folder.csv`]. Zero is the
  RealSense convention for missing depth (not in the dataset README); shares below are of the whole frame, not
  the face. Valid values lie between 348 and 6,305 mm, except 245 pixels in 2 maps of folder 3 at 2 m with printed
  photo (149 px at 7.2–7.6 m, 96 px at 21.9–22.8 m)
  [`depth_value_bands_by_folder.csv`, `far_depth_values_by_stratum.csv`].

| Group | Pairs | Mean zero % | Median zero % | Max zero % |
|---|---:|---:|---:|---:|
| all | 399 | 1.38 | 1.16 | 5.28 |
| folder 1/2/3 | 108/48/243 | 1.95/0.85/1.23 | 1.79/0.81/1.09 | 5.28/1.51/3.97 |
| 1 m/1.5 m/2 m | 141/141/117 | 1.21/1.27/1.72 | 1.11/0.88/1.56 | 3.91/5.11/5.28 |

Sources: `invalid_depth_by_folder.csv`, `invalid_depth_by_distance.csv`.

- **Measured.** Mean zeros by attack (bona fide/printed/cut 1.36/1.55/1.14 %) are confounded with folder; within
  folder 3 the order changes with distance (1 m: 0.95/1.42/1.18 %; 2 m:
  1.44/1.36/1.36 %) [`invalid_depth_by_attack.csv`, `invalid_depth_by_folder_distance_attack.csv`].
- **Measured.** Runs of zeros between surfaces are one-sided: 62.0/71.5/61.6 % (folders 1/2/3) lie left of the
  nearer surface [`invalid_depth_borders_by_folder.csv`]. **Hypothesis:** stereo occlusion (left imager as
  reference); holes next to a face contour would then carry geometric information.

## 6. Subject-disjoint training, development and test

- **Measured.** 9 folder-local labels, 4 letters [`counts_folder_person.csv`]. With at most 5 persons (README),
  **at least 5 labels** belong to a person who also appears under another label (at least 6 if different letters
  within a folder are different persons); letters are global identities only if just 4 persons were released.
- **Possible now, under two assumptions.** Folder 3 alone (3 labels × 81 pairs): leave-one-subject-out
  or one label each for train/dev/test (81/81/81). Subject-disjoint only if (i) the three letters are three persons
  and (ii) each attack shows the person named in the file; neither is checkable without viewing images or asking the
  authors.
- **If letters are global identities:** 36 subject-disjoint assignments, e.g. train b+c (240), dev a (66), test
  d (93); person a has only 4 cut-photo attacks [`split_scenarios_letters_as_identities.csv`,
  `counts_person_attack.csv`].

## The 480 vs 399 question

**Hypothesis.** 480 − 399 = 81 = 3 distances × 9 positions × 3 attacks, one person's block in folder 3; with 5
persons and 3 backgrounds documented but 4 and 2 present, one session may be unpublished. Other gaps (54
cut photos in folder 1, 24 pairs at 2 m in folder 2 [`counts_folder_attack.csv`, `counts_folder_distance.csv`]) do
not sum to 81; the 480 may also be counted differently. **Not verified:** the paper could not be read.

## Issues, in order of importance

1. **Identity** across folders unknown; folder 3 usable only under the assumptions of point 6.
2. **Session confound:** 3 px vs 2 px depth blocks, confounded with date, with persons c and d (81 of their 93 pairs
   in folder 3 [`counts_folder_person.csv`]) and with the cut-photo attack (81 of 97 in folder 3, none in folder 1
   [`counts_folder_attack.csv`]): a classifier could learn the session, not geometry.
3. **Registration** shown only at 1 m.
4. **Imbalance:** background b only for label 1-a on one date; no 2 m in folder 2.
5. **Documentation inconsistencies:** depth resolution, persons, backgrounds, dates per folder, 480, licence.
6. **Small data:** one image per condition; with leave-one-subject-out in folder 3 every test fold is one person (81
   pairs).
7. **Depth quality:** 0.02–5.3 % zeros [`invalid_depth_by_folder.csv`], one-sided holes, two far-value patches.

## Feasibility verdict

DPADD is openly accessible and complete as published. It supports now a study within folder 3 (complete design,
uniform sampling) if the two identity assumptions hold, and a descriptive study of sensor artefacts; without the
authors, not a subject-disjoint protocol on all data, comparisons across sessions, or claims at 1.5–2 m needing
pixel-level registration. Next step, without training: ask the authors for identities, whose face each attack
shows, the 480, the licence and camera settings.

Reproduction: see `README.md`.
