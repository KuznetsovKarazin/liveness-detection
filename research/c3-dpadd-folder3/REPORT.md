# DPADD folder 3: descriptive analysis of missing depth values

Based only on aggregate tables of the feasibility package `c3-dpadd-feasibility` (copied into `input_tables/`); no
image or depth map was read. Missing depth = zero-valued pixels (the RealSense convention, not stated in the dataset
README; no other out-of-range value occurs [`invalid_depth_by_folder.csv`, `pairs_with_65535` = 0]), as a percentage
of the whole 1920×1080 frame. Codes: distance a/b/c = 1/1.5/2 m (nominal); presentation a/b/c = bona fide, printed
photo, cut photo with eye holes. Percentages are rounded to 2 decimals; the tables keep up to 4.

## Missing depth by distance and presentation type

Each cell aggregates 27 pairs: 3 person labels × 9 positions (complete design, feasibility report, point 3). Values:
mean (median; minimum–maximum) of the per-pair percentage of zeros
[`tables/missing_depth_folder3_by_distance_attack.csv`, copied without changes from
`input_tables/invalid_depth_by_folder_distance_attack.csv`].

| Distance | Bona fide | Printed photo | Cut photo with eye holes |
|---|---|---|---|
| 1 m | 0.95 (0.86; 0.13–1.98) | 1.42 (1.36; 0.46–2.53) | 1.18 (1.22; 0.22–2.42) |
| 1.5 m | 1.08 (0.84; 0.11–3.17) | 1.18 (0.91; 0.31–2.58) | 1.10 (0.79; 0.13–3.01) |
| 2 m | 1.44 (1.40; 0.10–3.97) | 1.36 (1.21; 0.15–3.10) | 1.36 (1.28; 0.15–2.97) |

Figure: `figures/missing_depth_folder3.png` (mean: open marker and line; bar: minimum–maximum; median: cross just
right of the mean; at each distance, left to right: bona fide, printed photo, cut photo).

- At 1 m the three means differ most: bona fide 0.95 %, cut photo 1.18 %, printed photo 1.42 %. The three
  minimum–maximum ranges share 0.46–1.98 %.
- At 1.5 m the means lie within 0.10 percentage points (1.08–1.18 %); the medians are lower (0.79–0.91 %).
- At 2 m the bona fide mean is the highest (1.44 %, against 1.36 % for both photo types); the largest per-pair value
  in folder 3 (3.97 % [`invalid_depth_by_folder.csv`]) is in this cell.
- The order of the three means is the same at 1 m and 1.5 m (printed photo, cut photo, bona fide, from highest) and
  changes at 2 m. Pooling the types, the means are 1.18 / 1.12 / 1.39 % at 1 / 1.5 / 2 m
  [`invalid_depth_by_folder_distance.csv`]: they do not increase steadily with distance.
- In 8 of 9 cells the mean is above the median (the exception is the cut photo at 1 m). The narrowest range spans
  1.86 percentage points (bona fide, 1 m); the largest difference between means at one distance is 0.47 points (1
  m).

## Other tables on the same folder

- **Frame borders** (whole folder, all distances and types) [`invalid_depth_borders_by_folder.csv`]: no pair has a
  fully empty row or column; the outer 1 % bands contain on average 0.95 % (left), 0.93 % (right), 0.28 % (top) and
  3.60 % (bottom) zeros.
- **One-sided runs of zeros** (whole folder) [same table; definitions in the feasibility README, Methods]: 114,256
  runs lie left and 71,145 right of the nearer surface (61.6 % left).
- **Far values** [`far_depth_values_by_stratum.csv`; `invalid_depth_by_folder_distance_attack.csv`, column
  `pairs_with_values_ge_7000mm`]: 2 maps, both at 2 m with a printed photo, contain valid values at or above 7 m
  (149 pixels at 7,187–7,557 mm; 96 pixels at 21,866–22,838 mm); being non-zero, they do not enter the percentages.
- **Depth of the labelled sector** [`labelled_sector_depth_by_folder_distance.csv`]: median of the per-pair 10th
  percentile of valid depth in the labelled 3×3 position sector 948 / 1,338 / 1,787 mm at 1 / 1.5 / 2 m, consistent
  with the nominal distances; ranges 743–1,156, 1,023–1,629 and 1,536–2,137 mm, so adjacent distances overlap at the
  level of single pairs.

## Limits

- Only aggregates are available (mean, median, minimum, maximum per cell). The 27 pairs of a cell are 3 person
  labels × 9 positions, not 27 independent subjects; position and person are mixed within each cell. Quartiles,
  per-pair or per-person values and statistical tests cannot be derived from these tables.
- The percentages count zeros anywhere in the frame, not only on the face.
- Three person labels (3-b, 3-c, 3-d), one background, one ZIP date (2021-11-30)
  [`counts_folderperson_distance_background_zipdate.csv`]: other persons, sessions or scenes are not represented.
- Associations, not causes: with these tables, a difference between presentation types cannot be attributed to the
  material or to the geometry of the presented object.
