# DPADD folder 3: separating geometric from sensor effects in depth (proposal)

## 1. Scope and status

A proposal, not results: nothing trained, nothing new measured. Figures come from the feasibility report
(`../c3-dpadd-feasibility/REPORT.md`), with the table in brackets, or are our own arithmetic on the design (marked †).

Folder 3 holds 243 RGB–depth pairs, one ZIP date, one background; labels b, c, d with 81 pairs each (27 bona fide,
27 printed photo, 27 cut photo with eye holes); 3 distances (1, 1.5, 2 m) × 9 positions, one pair per condition;
depth blocks of about 2 px (modal spacing) in every map [`depth_value_change_spacing.csv`].

## 2. Assumptions to confirm

Readings by person assume, pending the authors' answer, that (i) the three letters are three persons and (ii) each
attack shows the person named in the file. Statistics by type and distance do not depend on them; within-person
readings of matched differences need (ii).

## 3. Question

How much of the depth difference between bona fide, printed and cut presentations comes from the shape of the scene
(geometry), and how much from the sensor's response and processing? In folder 3 the sensor configuration appears
constant, so sensor effects can show only as its response to different surfaces: sensor and material cannot be
separated here. Across folders, block size is confounded with date, persons and the cut-photo attack, so a detector
could learn acquisition conditions, not faces.

## 4. Measurements

Depth only, one value per pair, aggregated per type × distance (27 pairs per cell†).

- **Region.** (Replaced by `PROTOCOL_ADDENDUM.md`, point 1.)
  The 3×3 sector named by the position label (640×360 px†); the depth data confirm its column, not its
  row. Foreground: valid pixels within N mm of the sector's 10th depth percentile, i.e. the nearest object (possibly
  neck, hands or the sheet); two more values of N fixed in advance. The sector is not the nearest in 38, 49, 54 of
  81 pairs at 1, 1.5, 2 m (†, from [`labelled_sector_vs_other_sectors.csv`]): the subject often extends beyond it.
- **M1, plane residual.** (Replaced by `PROTOCOL_ADDENDUM.md`, point 3.)
  Least-squares plane on the foreground; root-mean-square and interquartile range (mm).
- **M2, fine and coarse scale.** After removing the plane: *fine* = mean absolute difference between valid samples
  2 px apart (median only if not stuck at 0–1 mm on synthetic tests); *coarse* = interquartile range of the
  residual smoothed over a fixed physical window, scaled with the measured foreground depth (focal length 1,396.8 px
  [`nominal_geometry.csv`] from the datasheet field of view, not calibrated, assuming an uncropped frame: 1 cm ≈
  14 px at 1 m, ≈ 7 px at 2 m†).
- **M3, missing values.** Zeros enclosed by foreground (*interior*); runs of zeros up to 200 px next to a step of
  at least 50 mm (*contour*, report rules), with their side; shares of the foreground area including its zeros.
- **M4, distance trend.** M1–M3 on the 81 triplets† (same label, position and type).

Aggregates: median and interquartile range per cell; matched differences within the 81 sets† (one pair per type,
same label, distance and position); direction per label. Rules fixed on synthetic maps first; one run; aggregate
tables only.

**Addendum:** `PROTOCOL_ADDENDUM.md` replaces the *Region* and *M1* items and fixes the minimum number of samples.

## 5. Controls

1. **Plane reference.** The nearly flat printed photo gives, through M1 and M2 fine, the sensor's response on
   paper at each distance, a floor that includes the material. *Geometry:* bona fide coarse relief above it at
   every distance. *Sensor:* bona fide relief within the printed range (or too few data). *Limit:* bending and
   hands inflate it; possible filters may smooth it.
2. **Distance triplets.** Shape is fixed; stereo error is expected to grow with distance (a general property, not
   measured here); mean zeros differ across distances (1.18/1.12/1.39 %, not monotonic
   [`invalid_depth_by_folder_distance.csv`]). *Geometry:* the bona fide–printed coarse-relief difference stays
   similar. *Sensor:* type differences change with distance together with fine scale and zeros. *Limit:* at 2 m
   fewer samples smooth the relief too; distance is also taken as measured depth; capture order: control 9.
3. **Scale separation.** M2 fine against coarse. *Geometry:* differences in the coarse part. *Sensor or material:*
   in the fine part. *Limit:* fine facial relief falls between scales.
4. **Location of missing values.** 61.6 % of zero runs between surfaces in the whole frame lie left of the nearer one
   [`invalid_depth_borders_by_folder.csv`]; stereo occlusion is the report's hypothesis, unverified. *Geometry:*
   one-sided contour zeros, tied to the step between the subject and what lies behind it, not necessarily to facial
   relief. *Sensor or material:* interior zeros on bona fide and printed presentations (reflections, filters); on the
   cut photo they may also come from the eye holes (geometry, control 8).
5. **Background negative control.** The same statistics on the sector mirrored from the labelled one, side columns
   only (54 pairs per distance, 18 per type†; farther than the labelled sector in all 54
   [`labelled_sector_vs_other_sectors.csv`]); not yet measured by type. *If they separate the types:*
   acquisition time or a scene-wide sensor state, not the face. *If not:* no evidence either way. *Limit:* the
   subject may reach it.
6. **Position in the frame.** Per position (3 pairs per cell†), only to flag strong effects: off axis both
   viewing angle and sensor response may change.
7. **Label permutation.** Types shuffled within each matched set (10,000 permutations, fixed seed) for the median
   matched difference; differences inside the central 95 % support neither reading. Primary measures named in
   advance, the rest descriptive; valid for these images only.
8. **Cut photo as a mixed case.** Presumably the printed photo's material, with the real face behind the eye holes.
   Against printed: *geometry* appears as interior contours and local relief; a whole-surface change would point to
   something else (paper, print, bending, handling). *Limit:* hole resolution in depth not measured; the 50 mm rule
   may miss holes held close to the face; eyes cannot be located without RGB.
9. **Acquisition order.** From per-file ZIP times, whether types form separate runs within each person's block.
   Times following file-name order suggest save times: then the check is uninformative. If capture times show
   separate runs, type and time are confounded in folder 3 too, and control 5 is also read against time.

**Not possible with these data:** a second sensor; known settings; another 2 px session (folder 3 is the only
one: sensor configuration and session stay confounded); attack materials other than paper photos; other
backgrounds; repeated captures or time-averaged depth (one image per condition); reference 3D shape; RGB controls
at 1.5–2 m (registration shown only at 1 m).

## 6. If a model is trained later (only if the supervisor agrees)

One label each for training, development and test, rotated (subject-disjoint only under section 2): training on
one person; for BPCER or the APCER of one attack type one error is 3.7 points per fold (1/27†). EER threshold
frozen on development, test read once, APCER per attack type and BPCER with counts, ACER to be defined. Model-only
controls: fine component or smoothed shape alone as input; a model on background sectors.

## 7. What cannot be concluded

Nothing about other sessions, persons, backgrounds, sensors or materials; sensor and material effects not
separated; associations, not causes.
