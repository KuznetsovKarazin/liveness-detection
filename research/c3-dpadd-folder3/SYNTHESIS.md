# DPADD folder 3: possible scientific conclusions and limits of the method

Question (from the supervisor): how much would a detector use the geometry of the face, and how much sensor artefacts?
Status: a protocol (`PROTOCOL.md`, `PROTOCOL_ADDENDUM.md`), not results; no model trained. Files in brackets: `tables/`.

## 1. What is already established, and from what

- **Data** (`PROTOCOL.md` §1): 243 pairs, 3 person labels, one ZIP date, one background, 27 pairs per type × distance.
- **Missing depth** (zeros, % of the whole frame; mean per cell [`missing_depth_folder3_by_distance_attack.csv`]): bona
  fide / printed / cut photo 0.95 / 1.42 / 1.18 at 1 m, 1.08 / 1.18 / 1.10 at 1.5 m, 1.44 / 1.36 / 1.36 at 2 m. The
  order changes at 2 m, but per-pair ranges overlap widely (at 1 m the three share 0.46–1.98) and only aggregates exist:
  no test, no per-person value, zeros on the whole frame, not only the face (`REPORT.md`).
- **On synthetic maps** (illustrative noise and geometry, not measurements):
  - M1 precision: 95 % half-width 9.9 / 7.0 / 4.9 % with 200 / 400 / 800 independent samples; with correlated neighbours
    400 count as about 191 [`synthetic_threshold_precision.csv`];
  - a window 20 or 40 mm lower raises the face's M1 by 16 or 17 % [`synthetic_window_shift.csv`]; missing hair moves the
    window down by a median of 15.2 / 9.8 / 21.6 mm at 1 / 1.5 / 2 m [`synthetic_region_summary.csv`];
  - decimating 2 px maps to 3 or 4 px leaves M1 unchanged (ratios 0.997–1.006); averaging 2 × 2 samples lowers it by a
    factor that depends on noise, hence on distance (sheet 0.52 / 0.50 / 0.50, face 0.94 / 0.84 / 0.71
    [`synthetic_m1_spacing.csv`]): sensor processing alone can change apparent relief.

## 2. Possible conclusions, by outcome of the controls (`PROTOCOL.md` §5)

- **Geometry** could be concluded, for these images only, if the bona fide coarse relief stays above the printed-photo
  floor at every distance (control 1), the bona fide–printed difference stays similar across distances (2), it lies in
  the coarse rather than the fine scale (3), the background sector does not separate the types (5), the matched
  differences fall outside the permutation range (7), and the direction is the same at thresholds 200, 400 and 800 and
  with the window moved 20 mm (addendum), provided the types do not form separate acquisition runs (control 9).
- **Geometry at near distances only** if these conditions hold at 1 m but not at 2 m: expected if noise grows with
  distance (with fixed synthetic geometry the face-to-sheet ratio falls from 2.7 to 1.2 [`synthetic_m1_spacing.csv`]),
  so the reading is limited to the distances where it holds, not reversed.
- **Sensor or material** (not separable here) if bona fide relief falls within the printed range, type differences
  change with distance together with the fine scale and the zeros, lie in the fine scale, or the background sector
  separates the types (then acquisition time or a scene-wide sensor state); bona fide relief within the printed range
  can also come from bent or hand-held sheets, which raise the printed floor (limit of control 1).
- **Undetermined** if the controls disagree, the direction changes with the threshold or the window, exclusions differ
  strongly by type × distance (they can select on missing values), or the types were acquired in separate runs (control
  9). The change with distance of the missing-depth difference fits both readings until control 4 (contour against
  interior zeros) is measured.
- **How much:** the protocol gives no share: at most, per distance, how large the bona fide–printed difference is in the
  coarse and in the fine part (control 3), with its permutation range (control 7). A geometric outcome would say these
  maps carry face shape a detector could use, a sensor outcome that it could separate the types without it; neither says
  what a trained model uses (`PROTOCOL.md` §6).

## 3. Limits of the method

- One session and one sensor configuration: sensor and material cannot be separated, nothing extends to other sessions,
  persons, backgrounds, sensors or attack materials (`PROTOCOL.md` §5, §7), and across folders block size goes with
  date, persons and the cut-photo attack (§3).
- 27 pairs per cell (3 person labels × 9 positions), one image per condition: no independent subjects; associations.
- The face is found from depth only (RGB registration shown only at 1 m), with a nominal focal length; the rule is shown
  on synthetic scenes, not on the real maps.
- M1 mixes face curvature and noise and depends on window placement, hair and posture; real noise, its correlation and
  block geometry are unknown: the synthetic figures fix rules and precision, not the size of any effect.

## 4. What would be needed to go further

- One run on folder 3 (exclusion counts first) once the authors confirm identities (needed only for within-person
  readings, `PROTOCOL.md` §2); a second session with the same sensor configuration, repeated captures or a second sensor
  (sensor against material); a reference 3D shape, a calibrated focal length, registered RGB at every distance.
