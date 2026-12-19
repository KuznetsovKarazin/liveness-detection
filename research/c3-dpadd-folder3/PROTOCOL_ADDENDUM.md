# DPADD folder 3: addendum to the protocol (face region, minimum number of samples, M1)

Answers the supervisor's three points, same numbering: rules **defined** here, shown on **synthetic** maps
(`synthetic_region_m1.py`, tables in brackets; illustrative noise and geometry). No dataset map read, no model trained.

## Parameters (defined)

| Parameter | Value | Reason |
|---|---|---|
| Focal length *f* | 1,396.8 px | nominal, not calibrated [`nominal_geometry.csv`]; principal point at the frame centre |
| Block spacing *s* | 2 px (folder 3), 3 px (folders 1–2) | modal spacing [`depth_value_change_spacing.csv`] |
| Search area | labelled column third ± half a third, all rows | the depth data confirm the column, not the row (PROTOCOL.md §4) |
| Reference depth *Z*ref | 10th percentile of valid depth in the search area | as in PROTOCOL.md §4, on the search area |
| Band *N* | 200 mm (alternatives 150, 300) | head relief plus a sheet held in front of the body |
| Window | 80 × 100 mm, 60–160 mm below the top | inside a head of 150 × 230 mm (assumed, no anthropometric source) |
| Phases of M1 | each used if ≥ 50 samples, spread ratio ≥ 0.001 and fitted 1/*Z* positive; at least half of the *k*² used | point 3 |

Lengths become pixels as *L* · *f* / *Z*. At the folder-3 medians of the labelled sector's 10th percentile (948 /
1,338 / 1,787 mm [`labelled_sector_depth_by_folder_distance.csv`]) the window is 118 × 147, 84 × 104 and 63 × 78 px.

## 1. Face region and cases to exclude

**Already in PROTOCOL.md:** §4 *Region* (foreground within *N* mm of the labelled sector's 10th percentile: the nearest
object, not necessarily the face); §5 control 8 (eyes cannot be located without RGB). **Added here (defined; replaces
*Region*).** Depth only: RGB registration is shown only at 1 m [`alignment_summary.csv`]. The labelled sector is the
nearest of nine only in 43, 32, 27 of 81 pairs [`labelled_sector_vs_other_sectors.csv`], so the search area is the
labelled column widened. Distance check: *Z*ref within 0.65–1.35 × nominal (650–1,350; 975–2,025; 1,300–2,700 mm), which
contains the per-pair ranges of the labelled sector's 10th percentile (743–1,156; 1,023–1,629; 1,536–2,137 mm).
Plausible width: 110–320 mm (a head, or a sheet up to A4 landscape, 297 mm).

1. Foreground: valid pixels with |*Z* − *Z*ref| ≤ *N*; candidate: the largest 4-connected foreground component.
2. Top: first row with at least 30 mm of candidate pixels; *Z*head: median candidate depth from the top to 160 mm below
   (these two lengths and the window size of the `no_component` check at *Z*ref, all later ones at *Z*head).
3. Window rows 60–160 mm below the top; centre column: median over these rows of the midpoint between the leftmost and
   rightmost candidate pixel; width: median over these rows of that extent (0 for a row without candidate pixels).
4. M1 and M2 use the candidate's valid pixels in the window; M3 uses the candidate component and its contour.

Same rule for all types: on a sheet covering the head the window falls on the sheet (control 1); on the cut photo it
includes the eye holes if printed there (control 8). In §4 *M2* and §5 control 2 depth is *Z*head and the plane is M1's;
control 5 uses the window mirrored about the frame centre, without the component rule.

**Exclusions (defined)**, checked in this order; the first that fails is recorded:

| Reason | Condition | Synthetic scene (at 1, 1.5 and 2 m) |
|---|---|---|
| `no_component` | no valid depth in the search area | — |
| `depth_out_of_range` | *Z*ref outside the distance check | subject at twice the labelled distance |
| `no_component` | largest foreground component smaller than the window | half of the subject's samples and all of the background missing |
| `ambiguous` | second component ≥ 0.5 × the largest | two persons side by side |
| `implausible_width` | no row 30 mm wide | — |
| `head_cut_by_frame` | candidate in the top frame row, or window below the frame | head top 50 mm above the frame |
| `implausible_width` | no candidate pixel in the window rows | — |
| `head_cut_by_frame` | candidate at the side of the search area in the window rows, or window outside the search area | — |
| `implausible_width` | width outside 110–320 mm | flat object 500 mm wide at the face; raised arm (80 mm) |
| `two_surfaces` | \|median(upper half) − median(lower half)\| > 40 mm; not checked if a half has no valid sample | sheet held low: window on forehead and sheet (step 61–62 mm) |
| `too_few_phases` | fewer than half of the *k*² phases usable for M1 (point 3) | — |
| `too_few_samples` | fewer samples than the threshold (point 2) | missing depth over most of the window (288 / 176 / 98 samples) |

—: tested on hand-made maps. A window is included only if M1 is a finite number (checked again at the decision).
Exclusions are counted per type × distance and never recovered by hand; at the first run on the real maps these counts
are examined before any M1. A matched set (one pair per type) or a distance triplet with an excluded member is dropped
from the matched analyses and from control 7; the numbers of complete sets and triplets are reported per distance, and
per-cell medians use all included pairs.

**Synthetic** [`synthetic_region_scenes.csv`, `synthetic_region_summary.csv`]. At the threshold of 400 every exclusion
scene fails for its intended reason at all distances. In 81 localisation scenes (9 placements per type and distance; 1 %
isolated missing samples; 0–40 mm of hair without depth on bona fide heads) none is excluded and every window lies on
the intended surface. Centre errors: ≤ 1.4 mm horizontally, ≤ 1.6 mm vertically on sheets; on bona fide heads about the
missing hair, downwards (median 15.2 / 9.8 / 21.6 mm, maximum 37.4 mm). On the synthetic face a window 20 or 40 mm lower
raises M1 by 16 or 17 % [`synthetic_window_shift.csv`]; as a sensitivity check M1 is also computed with the window moved
20 mm down on all types (`head_cut_by_frame`, `two_surfaces` and the sample threshold rechecked on the moved window; a
pair enters this check only if included with both windows, the others are reported), and type differences are reported
with both windows. *N* = 150, 200 and 300 mm give identical windows (100 mm misplaced or excluded sheet windows at 2 m).
These scenes show that the rules do what they state, not that they find the face in the real maps.

**Assumptions not verifiable now:** heads upright; one person in the search area; the sheet covers the head top within
*N* of *Z*ref; sheet size (A4 assumed) and where the eyes are printed; how much hair returns depth, including a fringe
over the forehead; hands raised above the head; whether the distance check, set on the labelled sector, also holds on
the wider search area.

## 2. Minimum number of valid points and two alternatives

**Already in PROTOCOL.md:** no number (control 1 says only "too few data"). **Added here (defined).** Count in distinct
samples: *n* = valid candidate pixels in the window / *s*² (if the maps were captured at 1280 and 848 columns and
reprojected, as the feasibility report hypothesises, blocks are 2.07 and 3.13 px [`nominal_geometry.csv`] and *n*
overestimates distinct samples by about 7 and 9 %; plain upscalings by 1.5, 2 or 3 are excluded
[`upsampling_signature_by_folder.csv`]; the synthetic maps use integer blocks). *n* ≥ **400**; alternatives **200** and
**800**: exclusion counts, per-cell medians and matched differences are reported for all three, and a conclusion is
called robust only if its direction is the same at all three. The 95 % interval of a root-mean-square with *n* − 3
degrees of freedom has relative half-width about 1.96 / √(2(*n* − 3)): 9.9, 7.0, 4.9 % (Gaussian residuals; heavy tails
at edges make it optimistic). The threshold is itself a minimum coverage that grows with distance (9.2, 18.3 and 32.6 %
of a complete window at 1, 1.5 and 2 m), and missing values differ by type and distance
[`invalid_depth_by_folder_distance_attack.csv`], so `too_few_samples` can select on M3: its counts are reported per type
× distance, and M3 for all pairs, excluded ones included.

**Synthetic** [`synthetic_threshold_precision.csv`, 4,000 replicates; noise with slightly lighter tails than a
Gaussian]: 9.7, 7.0, 4.9 %; with noise correlated between neighbours (2 × 2 moving average), 400 samples give 10.1 %,
as about 191 independent samples. Samples in a complete window, no missing values [`synthetic_window_samples.csv`]:

| Distance (depth) | Window (px) | *s* = 2 px | *s* = 3 px | *s* = 4 px |
|---|---|---:|---:|---:|
| 1 m (948 mm) | 118 × 147 | 4,336.5 | 1,927.3 | 1,084.1 |
| 1.5 m (1,338 mm) | 84 × 104 | 2,184.0 | 970.7 | 546.0 (< 800) |
| 2 m (1,787 mm) | 63 × 78 | 1,228.5 | 546.0 (< 800) | 307.1 (< 400) |

A complete window has 8,000 *f*²/(*s*²*Z*²) samples: at 4 px fewer than 400 at the median depth at 2 m (400 only up to
*Z* = 1,562 mm) and fewer than 800 at 1.5–2 m (800 only up to 1,104 mm); at 3 px fewer than 800 at 2 m. The labelled
sector's 10th percentile goes down to 1,536 mm at 2 m and 1,023 mm at 1.5 m, so a few near pairs may reach these counts.

## 3. M1 and sampling at 2 and 4 px

**Already in PROTOCOL.md:** §4 *M1* (least-squares plane; root-mean-square and interquartile range, mm); §3: block size
is confounded with folder, date, persons and the cut-photo attack. **Added here (defined; replaces *M1*).** The window
pixels of point 1 are taken at stride *k* = *s* in both directions, one set per phase (*k*² sets). For each set a plane
is fitted by least squares to 1/*Z* as an affine function of the pixel coordinates: for an ideal pinhole camera with *Z*
along the optical axis, 1/*Z* of a plane is exactly affine in *u*, *v*, so no focal length or principal point is needed
(lens distortion and a depth–colour rotation are ignored). Residual *r* = *Z* − *Ẑ* (mm, along the axis: the relief of a
surface tilted by θ is enlarged by 1/cos θ); M1 = √(Σ*r*² / (*n* − 3)), with the interquartile range of *r*; both are
medians over the phases used (with non-integer blocks the phases differ slightly). On a face M1 is dominated by the
curvature of forehead and cheeks in the window (4.6 mm on the synthetic face without noise), so it depends on where the
window falls; fine relief is measured by M2.

**Degenerate and thin phases (defined).** A phase is used only if it has at least 50 samples (95 % half-width of its M1
about 20 %; a choice, not derived from the simulation below) and its plane is determined: the spread ratio of its sample
positions (smallest over largest eigenvalue of their centred 2 × 2 scatter matrix: 0 on a line, about 0.64 for a
complete window) is at least 0.001, i.e. the condition number of that matrix is at most 1000, and the fitted 1/*Z* is
positive; depth inside the window must lie in 0 < *Z* ≤ 65,535 mm, the range of a uint16 map (an input error otherwise).
The threshold is a safety margin, not the limit of floating-point precision: samples on a line give ratios below 10⁻¹⁶,
and on a thin rotated rectangle with ratio 8 × 10⁻⁶ (a test of the package) the fit still matches exact rational
arithmetic to a few units in the last place (below 10⁻¹² on values near 1000). M1 and the interquartile range are
defined only if at least half of the *k*² phases are used; otherwise the window is excluded as `too_few_phases` (point
1). For each window the number of phases used out of *k*² and the smallest spread ratio among them are reported, and the
distribution of the latter per type × distance with the exclusion counts (a diagnostic, with no further threshold);
since `too_few_phases` is checked before the sample threshold, the exclusion counts by reason are reported for each
threshold. The spread ratio decides whether the plane is determined, not whether the samples represent the window, which
is left to the sample threshold. With every threshold and stride of this protocol the mean number of samples per phase
is at least 200, but the threshold does not imply the rule: a window with 200 samples at stride 4, all in 7 of the 16
phases, fails it, and so does a diagonal strip about 5.5 px wide (7 px along the rows) at 1 m with 241.5 samples at
stride 2 (spread ratio below 0.001 in every phase). In the same construction at 400, the thinnest strip that reaches the
threshold (12 px along the rows, about 9.4 px wide, ratio 0.0028) meets the rule.

**Synthetic** [`synthetic_degenerate_phases.csv`]: in the supervisor's case (constant 1000 mm, 128 × 128, phase (0, 0)
only on row 0) M1 and the interquartile range were NaN and the window could be included; now that phase is not used and
both are 0 from 3 of 4 (*k* = 2) and 15 of 16 (*k* = 4) phases. At *k* = 2 the phase on row 0 (64 samples on a line) is
removed by the spread ratio, at *k* = 4 (32 samples) by the minimum of 50; on 256 × 256 at *k* = 4 (64 samples) by the
spread ratio, with the same result. Edge: 2 × 54 samples (ratio 0.001029) are used, 2 × 55 (0.000992) are not. The
defect is not limited to hand-made masks: with phases reduced to 4 random samples, up to 8 of 200 windows had a phase on
a line or nearly so. Thin phases (flat window 64 × 80 px, unit noise, 200 windows; 2.5 and 97.5 % points uncertain by up
to about 0.1): with fewer than half of the phases thin, the 95 % range of M1/σ is 0.97–1.03 with or without the
50-sample minimum; with half or more thin phases of 4 samples it widens without the minimum (2 of 4: 0.62–1.28; 3 of 4:
0.29–1.37; 15 of 16: 0.43–1.05), and its median falls to 0.80 (3 of 4) and 0.73 (15 of 16): M1 is underestimated, not
only scattered. With the rule they are dropped (2 of 4: 0.97–1.03) or M1 is not defined; phases of 50 samples are kept
(worst case, 3 of 4: 0.91–1.08). This matters because mean missing depth differs between presentation types (at 1 m,
mean 1.42 % of the frame on printed photos against 0.95 % on bona fide
[`missing_depth_folder3_by_distance_attack.csv`]): an underestimate tied to missing values could then be read as a
difference in geometry. Limit: in the exclusion scene with missing depth over most of the window the valid samples form
a vertical strip about 6 mm wide (5–8 px; smallest ratios 0.0020–0.0030): the plane is determined and M1 is defined, but
a strip does not measure the flatness of the window; at 400 it is excluded for too few samples at all distances, at the
alternative 200 it would be included at 1 m (288 samples).

**Synthetic** [`synthetic_plane_fit.csv`]: on planes tilted by 27° and 45° about the vertical axis M1 is 0.000 mm before
and 0.23–0.32 mm after rounding to 1 mm (about 1/√12 = 0.29 mm; disparity quantisation, growing with *Z*², not
modelled). A plane fitted in *Z* gives 0.07–0.50 mm with the window on the optical axis and 1.2–2.2 mm with it centred
at column 1500.

**Comparison of spacings (synthetic)** [`synthetic_m1_spacing.csv`]. 4 px is not the modal spacing of any folder (2 px
in folder 3, 3 px in folders 1–2 [`depth_value_change_spacing.csv`]), so 3 px is shown as well. A sheet tilted by 14°
about both axes and the synthetic face turned by 14°, at the three depths above; noise 2 mm × (*Z* / 1 m)², i.e. 1.8 /
3.6 / 6.4 mm (illustrative); 200 replicates; ratio of median M1 to 2 px:

| Case | Sheet, 1 / 1.5 / 2 m | Synthetic face, 1 / 1.5 / 2 m |
|---|---|---|
| (i) 3 px and 4 px blocks of the same surface | 0.998–1.002 | 0.994–1.006 |
| (ii) 2 px decimated to 3 and 4 px density (all phases) | 0.998–1.004 | 0.997–1.006 |
| (iii) 4 px blocks as the mean of 2 × 2 samples of 2 px | 0.52 / 0.50 / 0.50 | 0.94 / 0.84 / 0.71 |
| (iv) all pixels at 2 and 4 px, *n* = pixels / *s*² | 0.999–1.007 | 0.995–1.006 |

In (i) and (ii) only the number of samples changes, so the expected ratio is 1 at any noise level (simulation error
below 1 %); density changes precision (sheet at 2 m, 2.5–97.5 %: 6.15–6.59 mm at 2 px, 5.94–6.93 mm at 4 px). (iv) also
counts the plane's change inside each block, which inflates M1 on tilted surfaces at low noise (plane tilted by 45°, no
noise: 0.34–0.64 mm at 2 px, 0.76–1.43 mm at 4 px [`synthetic_plane_fit.csv`]): hence one pixel per block. In (iii)
noise halves while relief stays, so the ratio depends on the noise level and hence on distance. Separately, with the
illustrative noise and face (not measurements), the face-to-sheet M1 ratio at 2 px falls from 2.7 at 1 m to 1.2 at 2 m
with no change in geometry: a change with distance does not alone separate geometry from sensor without control 1.

**Rule for comparisons across spacings (defined).** (a) Within folder 3, M1 is computed at stride 2 and on the same maps
decimated to stride 4 (16 phases, median), and the type and distance comparisons are repeated as a density check, the
only comparison of spacings not confounded with session. Samples are counted at stride 4 (valid pixels / 16) and a pair
is kept if it has at least 200 (a complete window has about 307 at 2 m; half-width about 9.9 %); the same pairs are used
at both strides (200 at stride 4 equals 800 at stride 2, i.e. at least 65 % valid in a complete window at 2 m, so this
check selects more strongly on missing values: its exclusion counts are reported per type × distance); the other
folder-3 analyses keep the threshold of 400 at stride 2. (b) Across folders, the denser map is decimated to the coarser
density (all phases), the same threshold in samples is applied, and the result is reported as confounded with sensor
processing, session, persons and the cut-photo attack (§3).

**What remains unknown:** whether the rule finds the face on the real maps (exclusion counts, *Z*ref, widths, window
positions); real noise, its tails, its spatial correlation and the exact block geometry (the spatial autocorrelation of
the plane residual on printed photos is reported at the first run); hair (and whether its shift differs between types),
posture and how the sheets were held; the calibrated focal length.
