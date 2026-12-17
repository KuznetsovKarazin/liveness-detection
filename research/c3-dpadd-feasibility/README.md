# DPADD feasibility check

Feasibility check of the Depth Presentation Attack Detection Dataset (DPADD), public repository
`vicanfed/depth-pad-dataset`. Report: `REPORT.md`; method details: section Methods below. No model is trained; no
image, crop, thumbnail or depth map is written or shared, only code, counts and aggregate statistics. Every row of the
shared tables aggregates a group of pairs, except a few cells of `depth_value_bands_by_folder.csv` and
`far_depth_values_by_stratum.csv` that count a single map (the far-value patches): they give folder, distance,
attack, pixel count and value range, never a file name or a person letter. `duplicate_content.csv` would list file
names of identical files; on the real data it is empty.

## Files

| File | Content |
|---|---|
| `inspect_dpadd.py` | Reads the three archives (or extracted folders) and writes all tables |
| `test_inspect_dpadd.py` | Unit tests on synthetic data generated in the test (the real dataset is not used) |
| `REPORT.md` | Technical report: the six points of the request, 480 vs 399, issues |
| `tables/*.csv` | Aggregate tables produced on the real data (37 files, listed below) |
| `SHA256SUMS` | SHA-256 of the files of this package |

## Requirements

Python and numpy; the script and the tests were run only with Python 3.11 and 3.12 (other versions have not been
tried). Pillow is needed only for the RGB–depth correspondence analysis (point 4); without it, use
`--skip-alignment`. Tested with numpy 1.26.4 and 2.5.5 and Pillow 11.3.0 and 13.0.0, on macOS, Linux and Windows
(details under Portability).

## Commands

```
python -B inspect_dpadd.py DATA_DIR --out tables
python -B inspect_dpadd.py DATA_DIR --out tables_quick --skip-alignment   # no Pillow, about 30 seconds
python -B test_inspect_dpadd.py -v
sha256sum -c SHA256SUMS        # on macOS: shasum -a 256 -c SHA256SUMS
```

`DATA_DIR` contains `1.ZIP`, `2.ZIP`, `3.ZIP` as downloaded from the links in the dataset README (names are matched
case-insensitively; two names differing only in case are an error), or the folders `1/`, `2/`, `3/` with the
extracted files. The archives are read directly, without extracting them; members with absolute paths or `..` and
encrypted members are reported and never read; members in sub-folders, damaged members and unreadable files are
reported in `structure_issues.csv`. There is no protection against archives built to exhaust memory ("ZIP bombs"):
use the archives from the dataset links.

Options:

- `--skip-alignment`: no RGB decoding, no `alignment_summary.csv`, empty `min_alpha` in `formats.csv`; all other
  tables are identical (an RGB file that cannot be decoded is reported, and its depth map is still counted).
- `--limit N`: first N pairs only (quick check); `archives.csv` (column `files`) and `zip_time_ranges.csv` still
  count all files of the archives.
- `--per-pair-table`: also writes `per_pair_measurements.csv`, one row of scalar measurements per pair (no pixel
  data). Off by default. That file stays on the local machine and is not to be shared; it is not part of this
  package.
- `--quiet`: no progress output.

Exit codes: 0 success; 1 unexpected error; 2 invalid arguments or missing or ambiguous input; 3 tables written but
structural problems found (listed in `structure_issues.csv`); 4 Pillow missing for the alignment analysis (checked
before any file is read).

## Expected output

On the three archives (SHA-256 in `tables/archives.csv`) the run takes about 2 minutes, prints

```
pairs: 399; structural issues: 0; tables in tables
```

and exits with 0. The tests print `Ran 59 tests` and `OK`.

## Portability

CSV files are written as UTF-8 with `\n` line endings on every system, rows are sorted explicitly, and numbers are
formatted without locale settings (at most 4 decimals). Image and depth arithmetic uses integers and averages use
exact summation (`math.fsum`). The RGB–depth correlation is an integer by construction (sum of doubled gradient ranks
under binary edges); it is computed with an FFT and then rounded to that integer, after checking that the FFT
round-off is below 0.25 (it is many orders of magnitude smaller), so last-bit differences between numpy builds
cannot change it. Every maximum within a scale is taken on these integers; comparisons across scales and with the
control use their ratio to the edge count, a correctly rounded division, so they are deterministic too. Ties are
broken in a fixed order (first maximum in row-major order over shifts; smallest scale first). The tables were produced on macOS (arm64)
with Python 3.11, numpy 1.26.4 and Pillow 11.3.0. The real dataset was then processed again on Linux (Ubuntu 24.04,
aarch64, Python 3.12.3), with numpy 1.26.4 and Pillow 11.3.0 and with numpy 2.5.5 and Pillow 13.0.0: in both runs the
37 tables are byte-identical to the ones of this package. On a generated dataset of 18 full-size synthetic pairs (no
real data) the script was also run on the same two Linux configurations and on Windows 11 (ARM64, Python 3.12.10,
numpy 2.5.5, Pillow 11.3.0): every table is byte-identical to the macOS one, with the default options, with
`--skip-alignment` and with `--per-pair-table`, and the tests pass on the three systems. The real dataset was not
processed on Windows.

## Methods

Details behind the statements of `REPORT.md`; measured values cite their table.

- **Source of the paper.** Bibliographic data from Crossref: *Hybrid Intelligent Systems* (HIS 2022,
  13–15 December 2022), LNNS, pp. 1303–1314. The dataset README names IAS 2022, held on the same dates. The
  publisher page requires a login: abstract and full text were not read.
- **Rounding.** Percentages in `REPORT.md` are rounded to the nearest integer (halves up) or to the decimals shown;
  tables keep 4 decimals.
- **Distance and position labels.** For each pair, the 10th percentile of valid depth inside the 3×3 sector named
  by the position label. Medians per folder and distance: 924–966.5 mm (1 m), 1,338–1,378.5 mm (1.5 m),
  1,787–1,808.5 mm (2 m); single pairs overlap (1 m up to 1,156 mm, 1.5 m from 1,023 mm)
  [`labelled_sector_depth_by_folder_distance.csv`]. In all 258 pairs with position column a or c the labelled sector
  is nearer than the mirrored one; it is the nearest of the nine sectors in 163 of 399 pairs
  [`labelled_sector_vs_other_sectors.csv`]. This confirms the distance labels and the left/right convention of the
  column letter, not row labels, identities or attack labels.
- **Resampling signature.** A nearest-neighbour upscaling by an integer or half-integer factor makes some column
  (row) phases repeat their neighbour in almost every line. The spread between phases is at most 0.018 for periods 2
  and 3 in every file [`upsampling_signature_by_folder.csv`], which excludes plain upscalings by 1.5 (1280 → 1920),
  2 (960 → 1920) and 3 (640 → 1920). The block size is the modal spacing between value changes of valid pixels
  [`depth_value_change_spacing.csv`].
- **Nominal geometry.** D435 datasheet values: depth field of view 87°, colour 69° (horizontal), depth–colour
  baseline about 15 mm. Derived figures (block sizes 2.07 / 3.13 px after reprojection from 1280 / 848 columns, 1.5 /
  2.26 px after a plain resize, scale 1.38 of an unregistered map, parallax 21 px at 1 m) are in
  [`nominal_geometry.csv`].
- **Edge correspondence.** Depth discontinuities: jump larger than max(100 mm, 5 %) between pixels 6 px apart, both
  valid. They are matched to the rank of the RGB gradient magnitude by cross-correlation on a 960×540 grid (2 px
  steps), over shifts of ±48 px and scales 0.80–1.50 in steps of 0.05; pairs with fewer than 0.02 % edge pixels are
  not reliable (389 of 399 are) [`alignment_summary.csv`]. The correlation is circular (FFT); edges within 48 px of
  the frame border can wrap around. Shift (dx, dy) is how far the depth edges must move to fall
  on the RGB edges (negative = left, up); it is measured in 2 px steps, and a systematic vertical offset of 4–6 px
  remains at 1 m. Control: the same edges mirrored left–right; it is conservative for subjects in the central column,
  whose mirror image falls almost in the same place, hence the comparison on the side columns. Limits: the method
  needs strong discontinuities (small silhouettes at 1.5–2 m); one-sided holes next to edges may bias the offset;
  whether eye holes and cut edges are resolved in depth was not measured.
- **Borders.** No pair has a fully empty row or column; the outer 1 % bands contain on average 0.2–3.6 % zeros
  [`invalid_depth_borders_by_folder.csv`], as expected if the wider depth field of view covers the colour frame.
- **Missing values.** Fractions refer to the whole frame; a face-level figure would need a face box computed locally.
  Runs of zeros longer than 200 px or touching the frame border, and steps below 50 mm, are not counted as one-sided
  holes. The 99th percentile of every map is at most 4,894 mm [`invalid_depth_by_folder.csv`].

## Tables

| Table | Content |
|---|---|
| `archives.csv`, `formats.csv`, `file_metadata.csv`, `structure_issues.csv` | Archive size, SHA-256, integrity; files and pairs; formats and minimum alpha; PNG chunks and `.npy` header; problems |
| `counts_folder_*.csv`, `counts_folderperson_*.csv`, `counts_person_attack.csv`, `counts_distance_attack.csv` | Crosstabs of folder, person, distance, position, background, attack and ZIP date |
| `counts_folderperson_distance_background_zipdate.csv` | Pairs per folder-person, distance, background and ZIP date |
| `design_completeness.csv` | Levels present per folder, full-factorial vs observed cells |
| `zip_time_ranges.csv`, `rgb_depth_zip_time_difference.csv` | First and last ZIP timestamp and duration per folder, person and date; RGB vs depth timestamp difference |
| `name_overlap.csv`, `duplicate_content.csv` | File names shared by folders; files with identical content |
| `invalid_depth_*.csv` | Share of zero (missing) depth, valid range and largest 99th percentile in mm, by folder, distance, attack and strata; border bands and one-sided holes |
| `depth_value_bands_by_folder.csv`, `far_depth_values_by_stratum.csv` | Valid depth values per 1 m band (maps, pixels, range); strata with values at or above 7 m |
| `labelled_sector_depth_by_folder_distance.csv`, `labelled_sector_vs_other_sectors.csv` | Depth inside the labelled position sector vs nominal distance; labelled vs mirrored and other sectors |
| `upsampling_signature_by_folder.csv`, `depth_value_change_spacing.csv` | Resampling signatures of the depth maps (phase spread for periods 2 and 3, block size) |
| `nominal_geometry.csv` | Expected block sizes, scale and parallax from the nominal D435 geometry (no data) |
| `alignment_summary.csv` | RGB–depth edge correspondence: shift, scale, mirrored control (all pairs and side columns) |
| `split_scenarios_letters_as_identities.csv` | Subject-disjoint train/dev/test assignments if letters were global identities |
