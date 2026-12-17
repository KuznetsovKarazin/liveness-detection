# DPADD folder 3: missing depth by distance and presentation type

Short descriptive analysis of folder 3 of the Depth Presentation Attack Detection Dataset (DPADD), requested by the
supervisor: share of missing depth values as a function of nominal distance and presentation type. It uses only
aggregate tables already produced by the feasibility package `c3-dpadd-feasibility`; no image, depth map or other
dataset file is read, and no model is trained. Results: `REPORT.md`; protocol: `PROTOCOL.md`.

## Files

| File | Content |
|---|---|
| `REPORT.md` | Descriptive report on folder 3 (missing depth by distance and presentation type; other tables; limits) |
| `PROTOCOL.md` | Proposal of an experimental protocol for folder 3, with controls to separate geometric from sensor effects (no results) |
| `plot_missing_depth.py` | Checks the input tables, writes the derived table and the figure |
| `test_plot_missing_depth.py` | Unit tests on synthetic tables created in a temporary folder |
| `input_tables/*.csv` | Byte-identical copies of the 7 feasibility-package tables used here (copied so that this package is self-contained) |
| `tables/missing_depth_folder3_by_distance_attack.csv` | Derived table: 9 rows (3 distances × 3 presentation types) of folder 3 |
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

## Commands

From this folder:

```
python -B plot_missing_depth.py
python -B test_plot_missing_depth.py -v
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
