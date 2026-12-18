"""Missing depth values in DPADD folder 3 by nominal distance and presentation type.

Reads only aggregate tables (no image or depth map): the folder-3 rows of
input_tables/invalid_depth_by_folder_distance_attack.csv. Writes
tables/missing_depth_folder3_by_distance_attack.csv (9 rows) and
figures/missing_depth_folder3.png.

Exit codes: 0 success; 1 unexpected error; 2 invalid arguments, missing input folder or table,
or matplotlib not installed; 3 invalid table content; 4 checksum mismatch of an input table.
"""

import argparse
import csv
import hashlib
import math
import sys
from pathlib import Path

SOURCE_TABLE = "invalid_depth_by_folder_distance_attack.csv"

# SHA-256 of the input tables, as shipped in input_tables/ (copies of the tables of the
# feasibility package c3-dpadd-feasibility/tables/).
INPUT_SHA256 = {
    "counts_folderperson_distance_background_zipdate.csv":
        "f40c64d611a9cd6fdc831766c79bc6cbee5a5b58b00bded866aa63ef683668ed",
    "far_depth_values_by_stratum.csv":
        "5bcaa5e145215eaef264a6a10a03fed171e4787834a955ebf6c59a7bcf2534cd",
    "invalid_depth_borders_by_folder.csv":
        "41eaf0df8187144f4ea7da643c8aa430bda923257ff894839bafd72a282c89f2",
    "invalid_depth_by_folder.csv":
        "3bc9e9fccff60cf693e35c80115f43715ba00e20180d7b3b4adffc7ba0446de0",
    "invalid_depth_by_folder_distance.csv":
        "c75e095d280f4303066d3e144559ba82d16e150ecf1383aace10b80c10f52ac0",
    "invalid_depth_by_folder_distance_attack.csv":
        "bca09d0e3b28b984b9877ebad7ab55eb66602531f1fd47c8a51ff1929cfd7249",
    "labelled_sector_depth_by_folder_distance.csv":
        "cf613e343067b640181d874743142b19fedd49930c2a106dce6728a95ff462df",
}

FOLDER = "3"
# Codes as documented in the dataset README (see the feasibility package).
DISTANCES = (("a", "1"), ("b", "1.5"), ("c", "2"))
PRESENTATIONS = (
    ("a", "bona fide"),
    ("b", "printed photo"),
    ("c", "cut photo with eye holes"),
)
REQUIRED_COLUMNS = (
    "folder", "distance", "attack", "pairs",
    "mean_zero_pct", "median_zero_pct", "min_zero_pct", "max_zero_pct",
)
PCT_COLUMNS = ("mean_zero_pct", "median_zero_pct", "min_zero_pct", "max_zero_pct")
OUT_COLUMNS = (
    "distance_code", "distance_m", "attack_code", "presentation", "pairs",
    "mean_zero_pct", "median_zero_pct", "min_zero_pct", "max_zero_pct",
)
OUT_TABLE = Path("tables") / "missing_depth_folder3_by_distance_attack.csv"
OUT_FIGURE = Path("figures") / "missing_depth_folder3.png"

FIG_SIZE_IN = (6.4, 4.4)
FIG_DPI = 200
# Okabe-Ito palette (distinguishable with common colour-vision deficiencies), plus
# different markers and line styles per series.
STYLES = {
    "a": {"color": "#0072B2", "marker": "o", "linestyle": "-"},
    "b": {"color": "#D55E00", "marker": "s", "linestyle": "--"},
    "c": {"color": "#009E73", "marker": "^", "linestyle": ":"},
}
X_OFFSET_M = {"a": -0.05, "b": 0.0, "c": 0.05}
# The median cross is drawn just right of its mean marker, so that the two never overlap.
MEDIAN_DX_M = 0.025
MEAN_LABEL = "mean (bar: min\u2013max)"
MEDIAN_LABEL = "median"


class InputError(Exception):
    """Missing input file or invalid arguments (exit code 2)."""


class ContentError(Exception):
    """Invalid table content (exit code 3)."""


class ChecksumError(Exception):
    """Input table differs from the expected SHA-256 (exit code 4)."""


def sha256_of(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 16), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_checksums(input_dir):
    for name in sorted(INPUT_SHA256):
        path = input_dir / name
        if not path.is_file():
            raise InputError(f"missing input table: {name}")
        actual = sha256_of(path)
        if actual != INPUT_SHA256[name]:
            raise ChecksumError(
                f"SHA-256 mismatch for {name}: expected {INPUT_SHA256[name]}, found {actual}"
            )


def parse_number(text, column, where):
    try:
        value = float(text)
    except (TypeError, ValueError):
        raise ContentError(f"{where}: non-numeric value {text!r} in column {column}") from None
    if not math.isfinite(value):
        raise ContentError(f"{where}: non-finite value {text!r} in column {column}")
    return value


def read_folder3_rows(table_path):
    """Return the 9 folder-3 rows, ordered by distance then presentation, as dicts.

    Numeric fields keep the source text, so the derived table repeats the source values exactly.
    """
    if not table_path.is_file():
        raise InputError(f"missing input table: {table_path.name}")
    try:
        with table_path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            header = reader.fieldnames or []
            missing = [c for c in REQUIRED_COLUMNS if c not in header]
            if missing:
                raise ContentError(f"{table_path.name}: missing columns: {', '.join(missing)}")
            rows = [row for row in reader if (row.get("folder") or "").strip() == FOLDER]
    except UnicodeDecodeError:
        raise ContentError(f"{table_path.name}: not valid UTF-8") from None

    if len(rows) != 9:
        raise ContentError(f"{table_path.name}: expected 9 rows for folder {FOLDER}, found {len(rows)}")

    distance_codes = {code for code, _ in DISTANCES}
    attack_codes = {code for code, _ in PRESENTATIONS}
    cells = {}
    for index, row in enumerate(rows, start=1):
        where = f"{table_path.name}, folder-{FOLDER} row {index}"
        if None in row:
            raise ContentError(f"{where}: more fields than the header")
        distance = (row["distance"] or "").strip()
        attack = (row["attack"] or "").strip()
        if distance not in distance_codes:
            raise ContentError(f"{where}: unknown distance code {distance!r}")
        if attack not in attack_codes:
            raise ContentError(f"{where}: unknown attack code {attack!r}")
        if (distance, attack) in cells:
            raise ContentError(f"{where}: duplicate cell distance {distance}, attack {attack}")

        pairs_text = (row["pairs"] or "").strip()
        pairs = parse_number(pairs_text, "pairs", where)
        if pairs != int(pairs) or pairs <= 0:
            raise ContentError(f"{where}: pairs must be a positive integer, found {pairs_text!r}")

        values = {}
        for column in PCT_COLUMNS:
            text = (row[column] or "").strip()
            value = parse_number(text, column, where)
            if not 0.0 <= value <= 100.0:
                raise ContentError(f"{where}: {column} = {text} is outside 0-100")
            values[column] = (text, value)
        lo = values["min_zero_pct"][1]
        hi = values["max_zero_pct"][1]
        if not (lo <= values["mean_zero_pct"][1] <= hi and lo <= values["median_zero_pct"][1] <= hi):
            raise ContentError(f"{where}: mean or median outside the min-max range")

        cells[(distance, attack)] = {
            "pairs": (pairs_text, int(pairs)),
            **values,
        }

    ordered = []
    for d_code, d_m in DISTANCES:
        for a_code, a_name in PRESENTATIONS:
            cell = cells[(d_code, a_code)]
            ordered.append({
                "distance_code": d_code,
                "distance_m": d_m,
                "attack_code": a_code,
                "presentation": a_name,
                "pairs": cell["pairs"],
                **{c: cell[c] for c in PCT_COLUMNS},
            })
    return ordered


def write_table(rows, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(OUT_COLUMNS)
        for row in rows:
            writer.writerow([
                row["distance_code"], row["distance_m"], row["attack_code"], row["presentation"],
                row["pairs"][0], *(row[c][0] for c in PCT_COLUMNS),
            ])


def figure_series(rows):
    """Per presentation code: x positions of means and medians, means, medians, bar ends."""
    series = {}
    for a_code, _ in PRESENTATIONS:
        sel = [r for r in rows if r["attack_code"] == a_code]
        xs = [float(r["distance_m"]) + X_OFFSET_M[a_code] for r in sel]
        series[a_code] = {
            "x": xs,
            "x_median": [x + MEDIAN_DX_M for x in xs],
            "mean": [r["mean_zero_pct"][1] for r in sel],
            "median": [r["median_zero_pct"][1] for r in sel],
            "min": [r["min_zero_pct"][1] for r in sel],
            "max": [r["max_zero_pct"][1] for r in sel],
        }
    return series


def figure_note(rows):
    counts = {r["pairs"][1] for r in rows}
    order = "At each distance, left to right: bona fide, printed photo, cut photo"
    if len(counts) == 1:
        return (f"DPADD folder 3; n = {counts.pop()} pairs per point (3 person labels \u00d7 9 positions); "
                f"whole frame, not the face.\n{order}.")
    return f"DPADD folder 3; n per point as labelled; whole frame, not the face.\n{order}."


def draw_figure(rows):
    """Draw the figure; return (fig, ax, artists), artists[code] = mean line, bar segments, median line.

    Must be called inside matplotlib.style.context("default") (see write_figure).
    """
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D

    fig, ax = plt.subplots(figsize=FIG_SIZE_IN, dpi=FIG_DPI)
    artists = {}
    handles = []
    all_series = figure_series(rows)
    for a_code, a_name in PRESENTATIONS:
        s = all_series[a_code]
        style = STYLES[a_code]
        lower = [m - lo for m, lo in zip(s["mean"], s["min"])]
        upper = [hi - m for m, hi in zip(s["mean"], s["max"])]
        container = ax.errorbar(
            s["x"], s["mean"], yerr=[lower, upper], color=style["color"], marker=style["marker"],
            markerfacecolor="white", markeredgewidth=1.4, linestyle=style["linestyle"],
            linewidth=1.4, markersize=6, capsize=3, elinewidth=1.0, zorder=3,
        )
        (median_line,) = ax.plot(s["x_median"], s["median"], linestyle="none", marker="x",
                                 markersize=6, markeredgewidth=1.6, color=style["color"], zorder=4)
        artists[a_code] = {
            "mean": container.lines[0],
            "bars": container.lines[2][0],
            "median": median_line,
        }
        handles.append(Line2D([], [], color=style["color"], marker=style["marker"],
                              markerfacecolor="white", markeredgewidth=1.4,
                              linestyle=style["linestyle"], label=a_name))
    handles.append(Line2D([], [], color="0.3", marker="o", markerfacecolor="white",
                          markeredgewidth=1.4, linestyle="none", label=MEAN_LABEL))
    handles.append(Line2D([], [], color="0.3", marker="x", markeredgewidth=1.6,
                          linestyle="none", label=MEDIAN_LABEL))

    ax.set_xticks([float(d_m) for _, d_m in DISTANCES])
    ax.set_xticklabels([d_m for _, d_m in DISTANCES])
    ax.set_xlim(0.8, 2.2)
    top = max(r["max_zero_pct"][1] for r in rows)
    ax.set_ylim(0.0, max(top * 1.12, 0.5))
    ax.set_xlabel("Nominal distance (m)")
    ax.set_ylabel("Missing depth: zero pixels (% of frame)")
    ax.grid(axis="y", color="0.88", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(handles=handles, loc="upper left", fontsize=8, frameon=False, ncol=2)

    if len({r["pairs"][1] for r in rows}) > 1:
        for r in rows:
            ax.annotate(f"n={r['pairs'][1]}",
                        (float(r["distance_m"]) + X_OFFSET_M[r["attack_code"]], r["max_zero_pct"][1]),
                        textcoords="offset points", xytext=(0, 4), ha="center", fontsize=6)
    fig.text(0.01, 0.01, figure_note(rows), fontsize=7, ha="left", va="bottom", color="0.25")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    return fig, ax, artists


def write_figure(rows, path):
    """Write the PNG with matplotlib's default style; return the y-axis limits."""
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    with matplotlib.style.context("default"):
        fig, ax, _ = draw_figure(rows)
        ylim = ax.get_ylim()
        fig.savefig(path, dpi=FIG_DPI, format="png", metadata={"Software": None})
        plt.close(fig)
    return ylim


def build_parser():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input-dir", type=Path, default=here / "input_tables",
                        help="folder with the input tables (default: input_tables next to this script)")
    parser.add_argument("--out-dir", type=Path, default=here,
                        help="folder where tables/ and figures/ are written (default: this script's folder)")
    parser.add_argument("--skip-checksum", action="store_true",
                        help="do not verify the SHA-256 of the input tables (for tests on other tables)")
    return parser


def main(argv=None):
    try:
        args = build_parser().parse_args(argv)
    except SystemExit as exc:
        return 0 if exc.code == 0 else 2
    try:
        if not args.input_dir.is_dir():
            raise InputError(f"input folder not found: {args.input_dir}")
        try:
            import matplotlib  # noqa: F401
        except ImportError:
            raise InputError("matplotlib is required (see README, Requirements)") from None
        if not args.skip_checksum:
            verify_checksums(args.input_dir)
        rows = read_folder3_rows(args.input_dir / SOURCE_TABLE)
        write_table(rows, args.out_dir / OUT_TABLE)
        write_figure(rows, args.out_dir / OUT_FIGURE)
    except InputError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except ContentError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 3
    except ChecksumError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 4
    except Exception as exc:  # noqa: BLE001
        print(f"unexpected error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(f"rows: {len(rows)}; wrote {OUT_TABLE.as_posix()} and {OUT_FIGURE.as_posix()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
