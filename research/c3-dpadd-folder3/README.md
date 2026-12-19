# DPADD folder 3: missing depth by distance and presentation type

Short descriptive analysis of folder 3 of the Depth Presentation Attack Detection Dataset (DPADD), requested by the
supervisor: share of missing depth values as a function of nominal distance and presentation type. It uses only
aggregate tables already produced by the feasibility package `c3-dpadd-feasibility`; no image, depth map or other
dataset file is read, and no model is trained. Results: `REPORT.md`; protocol: `PROTOCOL.md`, with the addendum
`PROTOCOL_ADDENDUM.md` (face region, minimum number of samples, M1), whose examples use only synthetic depth maps;
short synthesis of possible conclusions and limits: `SYNTHESIS.md`.

## Files

| File | Content |
|---|---|
| `REPORT.md` | Descriptive report on folder 3 (missing depth by distance and presentation type; other tables; limits) |
| `PROTOCOL.md` | Proposal of an experimental protocol for folder 3, with controls to separate geometric from sensor effects (no results) |
| `PROTOCOL_ADDENDUM.md` | Addendum to the protocol: face region and exclusions, minimum number of valid samples, definition of M1 and comparison of block spacings (synthetic examples only) |
| `SYNTHESIS.md` | Possible scientific conclusions and limits of the method (one page; no new measurement) |
| `plot_missing_depth.py` | Checks the input tables, writes the derived table and the figure |
| `test_plot_missing_depth.py` | Unit tests on synthetic tables created in a temporary folder |
| `synthetic_region_m1.py` | Builds synthetic depth maps, applies the rules of the addendum, writes the eight `tables/synthetic_*.csv` |
| `test_synthetic_region_m1.py` | Unit tests of the addendum's rules, with hand-computed and closed-form values; regenerates the eight tables and compares them with the shipped ones; three tests compare the script's constants with the feasibility tables when that package is in the parent folder |
| `input_tables/*.csv` | Byte-identical copies of the 7 feasibility-package tables used here (copied so that this package is self-contained) |
| `tables/missing_depth_folder3_by_distance_attack.csv` | Derived table: 9 rows (3 distances × 3 presentation types) of folder 3 |
| `tables/synthetic_region_scenes.csv`, `tables/synthetic_region_summary.csv` | Point 1: one row per synthetic scene (81 localisation scenes, 8 exclusion scenes × 3 distances); summary per band, distance and presentation type |
| `tables/synthetic_window_samples.csv`, `tables/synthetic_threshold_precision.csv` | Point 2: samples in a complete face window by distance and spacing; precision of M1 against the number of samples (formula and simulation) |
| `tables/synthetic_window_shift.csv` | Point 1: M1 of the synthetic face with the window moved 0–40 mm down |
| `tables/synthetic_plane_fit.csv`, `tables/synthetic_m1_spacing.csv` | Point 3: plane fitted in 1/Z or in Z, and on all pixels; M1 for 2, 3 and 4 px blocks, decimation and averaging |
| `tables/synthetic_degenerate_phases.csv` | Point 3: phases of M1 (the regression case with a phase on one row, 128 × 128 at *k* = 2 and 4 and 256 × 256 at *k* = 4; edges of the spread criterion, the strip window, simulation of thin phases) |
| `figures/missing_depth_folder3.png` | Figure: zero-valued depth pixels (% of frame) vs nominal distance, one series per presentation type |
| `SHA256SUMS` | SHA-256 of the files of this package |

Input tables: `invalid_depth_by_folder_distance_attack.csv` (source of the derived table and of the figure);
`invalid_depth_by_folder_distance.csv`, `invalid_depth_by_folder.csv`, `invalid_depth_borders_by_folder.csv`,
`far_depth_values_by_stratum.csv`, `labelled_sector_depth_by_folder_distance.csv`,
`counts_folderperson_distance_background_zipdate.csv` (cited in `REPORT.md`). Columns and definitions are described
in the README of the feasibility package.

Codes (as documented in the dataset README): distance a/b/c = 1/1.5/2 m; attack a/b/c = bona fide, printed photo,
cut photo with eye holes.

## Requirements

Python 3 with matplotlib (and numpy, which matplotlib requires); only the standard library otherwise. Paths are
handled with `pathlib`, CSV files are read as UTF-8 (a byte-order mark is accepted) and written as UTF-8 with `\n`
line endings, matplotlib uses the `Agg` backend; no network access.

Tried with:

- macOS (arm64): Python 3.11.16, numpy 1.26.4, matplotlib 3.11.2; tests pass, derived table and figure as shipped.
- Linux (Ubuntu 24.04, aarch64): Python 3.12.3 with numpy 1.26.4 and with numpy 2.5.5, matplotlib 3.11.2; tests pass,
  derived table byte-identical to the shipped one.
- Windows 11 (ARM64): Python 3.12.10, numpy 2.5.5, matplotlib 3.11.2; tests pass, derived table byte-identical to the
  shipped one.
- On Linux and Windows the regenerated figure has the same pixels as the shipped one (1280×880) but different file
  bytes. Other Python or matplotlib versions have not been tried.

`synthetic_region_m1.py` and its tests need only numpy and the standard library (no matplotlib, no SciPy); the script
reads no file and writes only `tables/synthetic_*.csv`. The addendum also cites feasibility-package tables that are
not copied here (`nominal_geometry.csv`, `depth_value_change_spacing.csv`, `labelled_sector_vs_other_sectors.csv`,
`alignment_summary.csv`, `upsampling_signature_by_folder.csv`): `input_tables/` holds exactly the tables whose SHA-256
`plot_missing_depth.py` checks. Tried with:

- macOS (arm64): Python 3.11.16, numpy 1.26.4; tests pass, tables as shipped; the script runs in about 16 s.
- Linux (Ubuntu 24.04, aarch64): Python 3.12.3 with numpy 1.26.4 and with numpy 2.5.5; tests pass, the eight tables
  byte-identical to the shipped ones.
- Windows 11 (ARM64): Python 3.12.10, numpy 2.5.5; tests pass (three skipped: the two on POSIX permission bits and the
  one with a symbolic link), the eight tables byte-identical to the shipped ones.
- Not tried on x86-64.

## Commands

From this folder:

```
python -B plot_missing_depth.py
python -B test_plot_missing_depth.py -v
python -B synthetic_region_m1.py
python -B test_synthetic_region_m1.py -v
sha256sum -c SHA256SUMS        # on macOS: shasum -a 256 -c SHA256SUMS
```

The script verifies the SHA-256 of every file in `input_tables/` against constants written in the script and stops
if one differs or is missing. It then reads the folder-3 rows of `invalid_depth_by_folder_distance_attack.csv` and
writes `tables/` and `figures/` next to the script. Options: `--input-dir DIR`, `--out-dir DIR`, and
`--skip-checksum` (no SHA-256 check; used by the tests on synthetic tables).

Expected output (paths relative to the output folder): `rows: 9; wrote
tables/missing_depth_folder3_by_distance_attack.csv and figures/missing_depth_folder3.png`, exit code 0. The tests
print `Ran 38 tests` and `OK`.

Exit codes: 0 success; 1 unexpected error; 2 invalid arguments, missing input folder or table, or matplotlib not
installed (checked before any file is written); 3 invalid table content (not valid UTF-8, missing columns, a row with
more fields than the header, a number of folder-3 rows other than 9, unknown or duplicate codes, non-numeric values,
percentages outside 0–100, mean or median outside the minimum–maximum range, pairs not a positive integer); 4 SHA-256
mismatch. Errors are printed on stderr.

`synthetic_region_m1.py` builds the synthetic depth maps with a fixed seed, applies the rules of `PROTOCOL_ADDENDUM.md`
and writes the eight tables in `tables/` next to the script; option `--out-dir DIR` (an existing folder; `tables/` is
created inside it). Expected output: `tables: 8; wrote tables/synthetic_region_scenes.csv, ...` (the eight names), exit
code 0. Exit codes: 0 success; 1 unexpected error (including a plane that is not determined in a table computation,
which does not happen with the built-in maps: the fit raises an error instead of returning NaN); 2 invalid arguments,
output folder missing, `tables/` not writable, or an output table that exists but is not a writable regular file (all
checked before any computation); 3 a value within 1e-5 of a rounding boundary of its last printed digit (the table would
not be portable). Tables are written only after all values are computed, each to a temporary file in `tables/` with the
permissions of a new file, and renamed at the end; if writing a table fails, the temporary files are removed and the old
tables stay. The tests print `Ran 89 tests` and `OK` (about 18 s: one test runs the whole script). Some tests are
skipped, and `OK (skipped=N)` is printed: the three tests on the feasibility tables if `c3-dpadd-feasibility` is not in
the parent folder; on Windows, the two tests on POSIX permission bits, and the test with a symbolic link if symbolic
links are not permitted; when run as root, the two tests on read-only files.

## Figure

Mean: open marker joined by a line; minimum–maximum range: vertical bar; median: cross drawn just right of the mean,
so that the two do not hide each other. Series differ in colour (Okabe–Ito palette), marker and line style; at each
distance they are drawn left to right as bona fide, printed photo, cut photo, as also written in the note at the
bottom of the figure, together with the number of pairs per point.

## Reproducibility

The derived table repeats the source values as text, without recomputation or rounding, so it does not depend on
the matplotlib version. The figure is drawn with matplotlib's default style, so a user `matplotlibrc` does not
change it, at a fixed size (6.4 × 4.4 in) and resolution (200 dpi, 1280 × 880 px) and without a software tag;
regenerated with another matplotlib version or other fonts, it may differ in its bytes (and in small rendering
details) while showing the same values.

The synthetic tables are meant to be byte-identical across platforms and numpy versions: random numbers come from the
raw 64-bit stream of numpy's PCG64 generator (fixed seed), turned into uniform values by integer shifts; normal noise is
the sum of 12 uniform values minus 6 (an approximation with excess kurtosis −0.1); the maps use only arithmetic and
square roots; planes are fitted with closed-form normal equations (no LAPACK), and the spread ratio that decides whether
a phase's plane is determined uses only arithmetic and one square root; random subsets of samples are drawn by a stable
sort of uniform values. Values are written with fixed decimals, and the script stops (exit code 3) rather than print a
value within 1e-5 of a half unit of its last digit, where a difference in the last bits between platforms could change
the printed digit.
