#!/usr/bin/env python3
"""Feasibility inspection of the Depth Presentation Attack Detection Dataset (DPADD).

The script reads the three DPADD archives (``1.ZIP``, ``2.ZIP``, ``3.ZIP``) or the
three extracted folders (``1/``, ``2/``, ``3/``) and writes aggregate CSV tables:
file structure, sample distributions, depth statistics, RGB-depth spatial
correspondence, duplicate content and subject-split scenarios.

No image, crop, thumbnail or depth map is ever written. By default every table
is an aggregate over groups of pairs. The optional ``--per-pair-table`` adds
``per_pair_measurements.csv`` (one row of scalar measurements per pair, no pixel
data) for local checks only: that file is not part of the shared package.

Dependencies: Python standard library and numpy. Pillow is needed only to decode
the RGB PNG files for the spatial-correspondence analysis (point 4); with
``--skip-alignment`` the script runs without Pillow (PNG sizes are then read
from the PNG header).

Portability: CSV files are UTF-8 with "\\n" line endings; every table is sorted
explicitly; image and depth arithmetic is done on integers and averages use
math.fsum; the RGB-depth correlation is an integer by construction and the FFT
result is rounded to that integer before any maximum or comparison, with ties
broken in a fixed order, so the chosen shifts, scales and peaks do not depend on
the platform's floating-point round-off. Linux and Windows runs have not been
compared yet.

Exit codes:
    0  success, no structural problem found
    1  unexpected internal error
    2  invalid arguments or input folder not found / incomplete / ambiguous
    3  tables written, but structural problems were found (see structure_issues.csv)
    4  an optional dependency (Pillow) is missing for the requested analysis
"""

from __future__ import annotations

import argparse
import collections
import csv
import datetime
import hashlib
import io
import itertools
import math
import os
import re
import struct
import sys
import zipfile
import zlib

import numpy as np

FOLDERS = ("1", "2", "3")
NAME_RE = re.compile(
    r"^(?P<person>[a-z])_(?P<distance>[abc])_(?P<position>[123][abc])_"
    r"(?P<background>[a-z])_(?P<attack>[abc])_(?P<channel>[cd])\.(?P<ext>png|npy)$"
)
DISTANCE_MM = {"a": 1000, "b": 1500, "c": 2000}
EXPECTED_EXT = {"c": "png", "d": "npy"}
MIRROR_COLUMN = {"a": "c", "b": "b", "c": "a"}

# Spatial-correspondence analysis parameters (see REPORT.md, point 4).
ALIGN_DOWNSAMPLE = 2          # analysis grid: 960 x 540 for 1920 x 1080 inputs
ALIGN_MAX_SHIFT = 24          # search window in analysis pixels (= +-48 full-resolution px)
ALIGN_SCALES = tuple(round(0.80 + 0.05 * k, 2) for k in range(15))  # 0.80 .. 1.50
CORR_TOLERANCE = 0.25         # largest accepted distance of the FFT result from an integer
EDGE_SPAN = 3                 # depth difference between x - SPAN and x + SPAN (full res)
EDGE_MIN_JUMP_MM = 100        # depth discontinuity threshold, absolute part
EDGE_REL_JUMP_DIV = 20        # depth discontinuity threshold, relative part (1/20 = 5 %)
MIN_EDGE_FRACTION = 0.0002    # fewer depth-edge pixels: alignment estimate flagged unreliable
MAX_GAP = 8                   # longest spacing counted in the value-change histogram
PHASE_PERIODS = (2, 3)        # nearest-neighbour upscaling x2 and x1.5 signatures

# Valid depth value bands (mm, lower bound inclusive, upper bound exclusive).
DEPTH_BANDS = [(1, 1000, "0-1 m"), (1000, 2000, "1-2 m"), (2000, 3000, "2-3 m"),
               (3000, 4000, "3-4 m"), (4000, 5000, "4-5 m"), (5000, 6000, "5-6 m"),
               (6000, 7000, "6-7 m"), (7000, 10000, "7-10 m"), (10000, 65536, "10 m or more")]
FAR_MM = 7000                 # values at or above this are listed by stratum

# Nominal Intel RealSense D435 geometry (datasheet values), used only for expected figures.
NOMINAL_DEPTH_HFOV_DEG = 87.0
NOMINAL_COLOUR_HFOV_DEG = 69.0
NOMINAL_DEPTH_COLOUR_BASELINE_MM = 15.0
COLOUR_WIDTH_PX = 1920


class InputError(Exception):
    """Raised for missing, ambiguous or unusable input (exit code 2)."""


# --------------------------------------------------------------------------- input


class Member:
    """One file of the dataset, from an archive or from a folder."""

    def __init__(self, folder, name, reader, size, date, time="n/a"):
        self.folder = folder
        self.name = name
        self._reader = reader
        self.size = size
        self.date = date  # "YYYY-MM-DD" from the ZIP metadata, or "n/a"
        self.time = time  # "HH:MM:SS" from the ZIP metadata (local time, no zone), or "n/a"

    def read(self):
        return self._reader()

    def timestamp(self):
        if self.date == "n/a" or self.time == "n/a":
            return None
        return datetime.datetime.strptime(f"{self.date} {self.time}", "%Y-%m-%d %H:%M:%S")


def _find_case_insensitive(directory, wanted):
    """Path of the entry whose name equals ``wanted`` ignoring case; error if ambiguous."""
    try:
        entries = sorted(os.listdir(directory))
    except OSError:
        return None
    matches = [entry for entry in entries if entry.lower() == wanted.lower()]
    if len(matches) > 1:
        raise InputError(f"ambiguous input: {', '.join(matches)} in the same folder")
    return os.path.join(directory, matches[0]) if matches else None


def safe_member_name(name):
    """False for absolute paths, drive letters and parent-directory components."""
    normalised = name.replace("\\", "/")
    if normalised.startswith("/") or re.match(r"^[A-Za-z]:", normalised):
        return False
    return ".." not in normalised.split("/")


def _read_file(path):
    with open(path, "rb") as handle:
        return handle.read()


def _test_archive(zf):
    """Name of the first damaged member (CRC or decompression error), or None.

    Encrypted members are skipped here (they are reported separately and never read).
    """
    for info in zf.infolist():
        if info.is_dir() or info.flag_bits & 0x1:
            continue
        try:
            with zf.open(info) as handle:
                while handle.read(1 << 20):
                    pass
        except (zlib.error, zipfile.BadZipFile, EOFError, NotImplementedError, RuntimeError):
            return info.filename
    return None


def open_sources(data_dir):
    """Return (members, archive_info, issues). Archives are preferred to folders."""
    if not os.path.isdir(data_dir):
        raise InputError(f"input folder not found: {data_dir}")
    members, archive_info, issues, opened = [], [], [], []
    try:
        _read_sources(data_dir, members, archive_info, issues, opened)
    except BaseException:
        for zf in opened:  # close what was opened before the error (matters on Windows)
            zf.close()
        raise
    return members, archive_info, issues


def _read_sources(data_dir, members, archive_info, issues, opened):
    for folder in FOLDERS:
        archive = _find_case_insensitive(data_dir, f"{folder}.zip")
        directory = os.path.join(data_dir, folder)
        if archive and os.path.isfile(archive):
            zf = zipfile.ZipFile(archive)
            opened.append(zf)
            digest = hashlib.sha256()
            with open(archive, "rb") as handle:
                for block in iter(lambda: handle.read(1 << 20), b""):
                    digest.update(block)
            bad = _test_archive(zf)
            infos = [i for i in zf.infolist() if not i.is_dir()]
            in_subfolders = [i for i in infos if "/" in i.filename.replace("\\", "/").strip("/")]
            archive_info.append({
                "folder": folder, "source": "zip", "bytes": os.path.getsize(archive),
                "sha256": digest.hexdigest(), "crc_ok": bad is None,
                "encrypted_members": sum(1 for i in infos if i.flag_bits & 0x1),
                "members_in_subfolders": len(in_subfolders), "handle": zf,
            })
            if bad is not None:
                issues.append((folder, bad, "crc_error"))
            for info in infos:
                if not safe_member_name(info.filename):
                    issues.append((folder, info.filename, "unsafe_member_name"))
                    continue
                if info.flag_bits & 0x1:
                    issues.append((folder, info.filename, "encrypted_member"))
                    continue
                if info in in_subfolders:
                    issues.append((folder, info.filename, "member_in_subfolder"))
                date = "%04d-%02d-%02d" % info.date_time[:3]
                time = "%02d:%02d:%02d" % info.date_time[3:6]
                base = info.filename.replace("\\", "/").rsplit("/", 1)[-1]
                members.append(Member(
                    folder, base, (lambda zf=zf, n=info.filename: zf.read(n)),
                    info.file_size, date, time))
        elif os.path.isdir(directory):
            archive_info.append({
                "folder": folder, "source": "directory", "bytes": "", "sha256": "",
                "crc_ok": "", "encrypted_members": "", "members_in_subfolders": "",
            })
            for entry in sorted(os.listdir(directory)):
                path = os.path.join(directory, entry)
                if os.path.isfile(path):
                    members.append(Member(folder, entry, (lambda p=path: _read_file(p)),
                                          os.path.getsize(path), "n/a"))
        else:
            raise InputError(f"neither {folder}.ZIP nor folder {folder}/ found in {data_dir}")


# --------------------------------------------------------------------------- parsing


def parse_name(name):
    match = NAME_RE.match(name)
    if not match:
        return None
    fields = match.groupdict()
    if EXPECTED_EXT[fields["channel"]] != fields["ext"]:
        return None
    return fields


def png_header(data):
    """Width, height, bit depth and colour mode from the IHDR chunk."""
    if data[:8] != b"\x89PNG\r\n\x1a\n" or data[12:16] != b"IHDR":
        raise ValueError("not a PNG file")
    width, height, bit_depth, colour_type = struct.unpack(">IIBB", data[16:26])
    mode = {0: "L", 2: "RGB", 3: "P", 4: "LA", 6: "RGBA"}.get(colour_type, str(colour_type))
    return width, height, bit_depth, mode


def png_metadata(data):
    """Chunk types present and keywords of the text chunks (tEXt, zTXt, iTXt).

    For uncompressed tEXt chunks the keyword is returned with its value
    (``keyword=value``, at most 60 characters of value).
    """
    chunks, keywords = set(), set()
    pos = 8
    while pos + 8 <= len(data):
        length, kind = struct.unpack(">I4s", data[pos:pos + 8])
        kind = kind.decode("latin-1")
        chunks.add(kind)
        if kind in ("tEXt", "zTXt", "iTXt"):
            body = data[pos + 8:pos + 8 + length]
            keyword, _, value = body.partition(b"\x00")
            text = keyword.decode("latin-1")
            if kind == "tEXt":
                text += "=" + value[:60].decode("latin-1")
            keywords.add(text)
        pos += 12 + length
        if kind == "IEND":
            break
    return sorted(chunks), sorted(keywords)


def npy_metadata(data):
    """Format version and memory order from the .npy header."""
    handle = io.BytesIO(data)
    major, minor = np.lib.format.read_magic(handle)
    if (major, minor) == (1, 0):
        _, fortran, _ = np.lib.format.read_array_header_1_0(handle)
    else:
        _, fortran, _ = np.lib.format.read_array_header_2_0(handle)
    return f"{major}.{minor}", str(bool(fortran))


def load_npy(data):
    return np.load(io.BytesIO(data), allow_pickle=False)


def decode_png_rgb(data):
    """RGB array and the minimum alpha value (None without alpha). Needs Pillow."""
    from PIL import Image  # optional dependency, imported only when needed

    with Image.open(io.BytesIO(data)) as image:
        array = np.asarray(image)
    if array.ndim == 2:
        return np.repeat(array[..., None], 3, axis=2), None
    alpha_min = int(array[..., 3].min()) if array.shape[2] == 4 else None
    return array[..., :3], alpha_min


# --------------------------------------------------------------------------- depth statistics


def _mean(values):
    values = list(values)
    return math.fsum(values) / len(values) if values else ""


def change_spacing_histogram(depth, axis):
    """Histogram (1..MAX_GAP) of the spacing between consecutive value changes.

    Only changes between two valid (non-zero) pixels are counted. On a depth map
    reprojected onto a finer grid each source depth pixel covers a small block of
    output pixels, so the most frequent spacing estimates that block size.
    """
    a = depth if axis == 1 else depth.T
    change = (a[:, 1:] != a[:, :-1]) & (a[:, 1:] > 0) & (a[:, :-1] > 0)
    hist = np.zeros(MAX_GAP + 1, dtype=np.int64)
    for row in change:
        positions = np.flatnonzero(row)
        if positions.size > 1:
            gaps = np.diff(positions)
            hist += np.bincount(gaps[gaps <= MAX_GAP], minlength=MAX_GAP + 1)[:MAX_GAP + 1]
    return hist[1:]


def phase_spread(equal_counts, period, lines=1):
    """Spread between phases of the share of positions equal to their neighbour.

    ``equal_counts[i]`` counts, over ``lines`` rows (or columns), the positions where
    column (row) i + 1 equals column (row) i.
    """
    shares = []
    for k in range(period):
        part = equal_counts[k::period]
        shares.append(int(part.sum()) / (part.size * lines))
    return max(shares) - min(shares)


def depth_value_bands(values):
    """{band label: (pixels, min_mm, max_mm)} for the valid values of one map."""
    out = {}
    for low, high, label in DEPTH_BANDS:
        inside = values[(values >= low) & (values < high)]
        out[label] = (int(inside.size), int(inside.min()) if inside.size else "",
                      int(inside.max()) if inside.size else "")
    return out


def depth_statistics(depth):
    """Scalar statistics of one depth map (values in millimetres, 0 = no data).

    For signed types negative values would also count as missing ("zero_fraction"
    is then the share of non-positive values); DPADD maps are uint16.
    """
    valid = depth > 0
    values = depth[valid]
    zeros = ~valid
    n_pixels = depth.size
    stats = {
        "dtype": str(depth.dtype),
        "shape": "x".join(str(s) for s in depth.shape),
        "zero_fraction": int(zeros.sum()) / n_pixels,
        "dtype_max_fraction": int((depth == np.iinfo(depth.dtype).max).sum()) / n_pixels
        if depth.dtype.kind in "ui" else 0.0,
        "distinct_values": int(np.unique(depth).size),
    }
    if values.size:
        p01, p50, p99 = np.percentile(values, [1, 50, 99])
        stats.update(min_mm=int(values.min()), p01_mm=float(p01), median_mm=float(p50),
                     p99_mm=float(p99), max_mm=int(values.max()))
    else:
        stats.update(min_mm="", p01_mm="", median_mm="", p99_mm="", max_mm="")
    stats["bands"] = depth_value_bands(values)
    band = max(1, depth.shape[1] // 100)
    stats["zero_cols_full"] = int(zeros.all(axis=0).sum())
    stats["zero_rows_full"] = int(zeros.all(axis=1).sum())
    stats["zero_frac_left_band"] = int(zeros[:, :band].sum()) / zeros[:, :band].size
    stats["zero_frac_right_band"] = int(zeros[:, -band:].sum()) / zeros[:, -band:].size
    stats["zero_frac_top_band"] = int(zeros[:band, :].sum()) / zeros[:band, :].size
    stats["zero_frac_bottom_band"] = int(zeros[-band:, :].sum()) / zeros[-band:, :].size
    # A plain nearest-neighbour upscaling by 1.5 (1280 -> 1920) or by 2 (960 -> 1920) would
    # make one column (row) phase out of three (two) systematically more often equal to its
    # neighbour.
    eq_cols = (depth[:, 1:] == depth[:, :-1]).sum(axis=0)
    eq_rows = (depth[1:, :] == depth[:-1, :]).sum(axis=1)
    for period in PHASE_PERIODS:
        stats[f"col_phase_spread_p{period}"] = phase_spread(eq_cols, period, depth.shape[0])
        stats[f"row_phase_spread_p{period}"] = phase_spread(eq_rows, period, depth.shape[1])
    for axis, label in ((1, "h"), (0, "v")):
        hist = change_spacing_histogram(depth, axis)
        total = max(1, int(hist.sum()))
        stats[f"modal_spacing_{label}"] = int(np.argmax(hist)) + 1
        for k in range(MAX_GAP):
            stats[f"spacing_{label}{k + 1}"] = int(hist[k]) / total
    stats.update(hole_side_statistics(depth))
    return stats


def hole_side_statistics(depth, max_run=200, min_gap_mm=50):
    """Horizontal runs of zeros bounded by valid pixels, by their side of the nearer surface.

    A run whose right neighbour is nearer (smaller depth) lies on the left of the
    nearer surface; a run whose left neighbour is nearer lies on its right.
    """
    left_of_nearer = right_of_nearer = 0
    for row in depth:
        zero = row == 0
        if not zero.any():
            continue
        padded = np.concatenate(([0], zero.astype(np.int8), [0]))
        starts = np.flatnonzero(np.diff(padded) == 1)
        ends = np.flatnonzero(np.diff(padded) == -1)
        for start, end in zip(starts, ends):
            if start == 0 or end >= row.size or end - start > max_run:
                continue
            left, right = int(row[start - 1]), int(row[end])
            if right + min_gap_mm < left:
                left_of_nearer += 1
            elif left + min_gap_mm < right:
                right_of_nearer += 1
    return {"holes_left_of_nearer_surface": left_of_nearer,
            "holes_right_of_nearer_surface": right_of_nearer}


def sector_depths(depth):
    """10th percentile of valid depth in each sector of a 3x3 grid, keyed '1a'..'3c'."""
    h, w = depth.shape
    out = {}
    for row in range(3):
        for col in range(3):
            sector = depth[row * h // 3:(row + 1) * h // 3, col * w // 3:(col + 1) * w // 3]
            values = sector[sector > 0]
            out[f"{row + 1}{'abc'[col]}"] = float(np.percentile(values, 10)) if values.size else None
    return out


def labelled_sector_depth(depth, position):
    """10th percentile of valid depth inside the 3x3 sector named by the position label."""
    value = sector_depths(depth)[position]
    return "" if value is None else value


def sector_checks(depth, position):
    """Labelled-sector depth, comparison with the mirrored sector and with all nine sectors."""
    sectors = sector_depths(depth)
    labelled = sectors[position]
    mirrored_key = position[0] + MIRROR_COLUMN[position[1]]
    mirrored = sectors[mirrored_key] if mirrored_key != position else None
    present = [v for v in sectors.values() if v is not None]
    return {
        "sector_p10_mm": "" if labelled is None else labelled,
        "sector_side_column": int(position[1] in "ac"),
        "sector_nearer_than_mirrored": int(labelled is not None and mirrored is not None
                                           and labelled < mirrored),
        "sector_nearest_of_nine": int(labelled is not None and labelled <= min(present)),
    }


# --------------------------------------------------------------------------- alignment


def _downsample_sum(image, factor):
    h, w = image.shape[0] // factor * factor, image.shape[1] // factor * factor
    image = image[:h, :w]
    return image.reshape(h // factor, factor, w // factor, factor).sum(axis=(1, 3))


def _box_sum(image, radius=1):
    out = image.astype(np.int64)
    for axis in (0, 1):
        acc = np.zeros_like(out)
        for offset in range(-radius, radius + 1):
            acc += np.roll(out, offset, axis=axis)
        out = acc
    return out


def rgb_gradient(rgb, factor=ALIGN_DOWNSAMPLE):
    """Rank-transformed gradient magnitude of the grey image, centred on zero (-0.5..0.5).

    Integer sums and a squared magnitude keep the result exact, hence identical
    on every platform (the ranks do not depend on the scale of the grey image).
    """
    gray = _downsample_sum(rgb.astype(np.int64).sum(axis=2), factor)
    gy, gx = np.gradient(_box_sum(gray))
    magnitude = (gx * gx + gy * gy).ravel()
    ranks = np.empty(magnitude.size)
    ranks[np.argsort(magnitude, kind="stable")] = np.arange(magnitude.size)
    return (ranks / magnitude.size - 0.5).reshape(gray.shape)


def depth_edges(depth, factor=ALIGN_DOWNSAMPLE, span=EDGE_SPAN):
    """Binary map of depth discontinuities between valid pixels (max-pooled, integer test)."""
    d = depth.astype(np.int64)
    valid = depth > 0
    edges = np.zeros(depth.shape, dtype=bool)
    for axis in (0, 1):
        before = np.roll(d, span, axis=axis)
        after = np.roll(d, -span, axis=axis)
        ok = np.roll(valid, span, axis=axis) & np.roll(valid, -span, axis=axis)
        # |after - before| > max(100 mm, 5 % of the nearer value), in integers
        threshold = np.maximum(EDGE_MIN_JUMP_MM * EDGE_REL_JUMP_DIV, np.minimum(before, after))
        jump = ok & (np.abs(after - before) * EDGE_REL_JUMP_DIV > threshold)
        if axis == 0:
            jump[:span, :] = False
            jump[-span:, :] = False
        else:
            jump[:, :span] = False
            jump[:, -span:] = False
        edges |= jump
    h, w = depth.shape[0] // factor * factor, depth.shape[1] // factor * factor
    pooled = edges[:h, :w].reshape(h // factor, factor, w // factor, factor).any(axis=(1, 3))
    return pooled.astype(np.float64)


def rescale_about_centre(image, scale):
    """Nearest-neighbour rescaling of a 2-D map about its centre (same output size)."""
    if scale == 1.0:
        return image
    h, w = image.shape
    src_y = (np.arange(h) - (h - 1) / 2) / scale + (h - 1) / 2
    src_x = (np.arange(w) - (w - 1) / 2) / scale + (w - 1) / 2
    ys = np.clip(np.round(src_y), 0, h - 1).astype(int)
    xs = np.clip(np.round(src_x), 0, w - 1).astype(int)
    inside = np.outer((src_y >= 0) & (src_y <= h - 1), (src_x >= 0) & (src_x <= w - 1))
    return image[np.ix_(ys, xs)] * inside


def correlation_peak(gradient, edges, max_shift=ALIGN_MAX_SHIFT):
    """Best (dx, dy): edges moved by (dx, dy) lie on the strongest RGB gradients.

    Returns (dx, dy, peak, z): peak is the mean centred gradient rank under the
    moved edges (0 for edges placed independently of the image, 0.5 = maximum),
    z its z-score inside the search window (not used in the shared tables).

    ``gradient`` holds centred ranks r / n - 0.5 and ``edges`` is binary, so the
    correlation computed on 2 r - n is an integer. The FFT result is rounded to
    that integer (FFT round-off is many orders of magnitude below 0.5; checked),
    which makes the choice of the maximum identical on every platform. Ties are
    resolved by the first maximum in row-major order (most negative dy, then dx).
    """
    total = int(edges.sum())
    if total == 0:
        return 0, 0, 0.0, 0.0
    n = gradient.size
    doubled_ranks = np.rint(gradient * (2 * n))           # 2 r - n, exact integers
    spectrum = np.fft.rfft2(doubled_ranks) * np.conj(np.fft.rfft2(edges))
    raw = np.fft.fftshift(np.fft.irfft2(spectrum, s=gradient.shape))
    corr = np.rint(raw)
    if np.max(np.abs(raw - corr)) > CORR_TOLERANCE:
        raise ArithmeticError("FFT round-off too large for an exact integer correlation")
    cy, cx = gradient.shape[0] // 2, gradient.shape[1] // 2
    window = corr[cy - max_shift:cy + max_shift + 1, cx - max_shift:cx + max_shift + 1]
    iy, ix = np.unravel_index(int(np.argmax(window)), window.shape)
    peak = float(window[iy, ix]) / (2 * n * total)
    z = float((window[iy, ix] - window.mean()) / (window.std() + 1e-12))
    return int(ix - max_shift), int(iy - max_shift), peak, z


def estimate_alignment(rgb, depth, scales=ALIGN_SCALES):
    """Shift and scale that best map depth discontinuities onto RGB edges."""
    gradient = rgb_gradient(rgb)
    edges = depth_edges(depth)
    f = ALIGN_DOWNSAMPLE
    dx1, dy1, peak1, z1 = correlation_peak(gradient, edges)
    best = None
    for scale in scales:
        dx, dy, peak, _ = correlation_peak(gradient, rescale_about_centre(edges, scale))
        if best is None or peak > best[3]:
            best = (scale, dx, dy, peak)
    # Control: the same edges mirrored left-right keep their amount and texture but
    # lose their position (except for content near the vertical centre line).
    flip = correlation_peak(gradient, edges[:, ::-1])
    edge_fraction = float(edges.mean())
    return {
        "edge_fraction": edge_fraction,
        "reliable": int(edge_fraction >= MIN_EDGE_FRACTION),
        "dx_px": dx1 * f, "dy_px": dy1 * f, "peak": peak1, "z": z1,
        "best_scale": best[0], "dx_px_best_scale": best[1] * f,
        "dy_px_best_scale": best[2] * f, "peak_best_scale": best[3],
        "peak_mirrored_control": flip[2],
    }


# --------------------------------------------------------------------------- tables


def write_csv(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(header)
        for row in rows:
            writer.writerow([_fmt(v) for v in row])


def _fmt(value):
    if isinstance(value, (float, np.floating)):
        value = float(value)
        if value != value:
            return "nan"
        text = f"{value:.4f}".rstrip("0").rstrip(".")
        return "0" if text in ("-0", "") else text
    return value


def crosstab(records, row_key, col_key):
    rows = sorted({r[row_key] for r in records})
    cols = sorted({r[col_key] for r in records})
    counts = collections.Counter((r[row_key], r[col_key]) for r in records)
    table = [[row] + [counts[(row, col)] for col in cols] + [sum(counts[(row, c)] for c in cols)]
             for row in rows]
    total = ["total"] + [sum(counts[(r, col)] for r in rows) for col in cols] + [len(records)]
    return [f"{row_key}\\{col_key}"] + cols + ["total"], table + [total]


def _invalid_row(key, items):
    z = [r["zero_fraction"] * 100 for r in items]
    mins = [r["min_mm"] for r in items if r["min_mm"] != ""]
    maxs = [r["max_mm"] for r in items if r["max_mm"] != ""]
    meds = [r["median_mm"] for r in items if r["median_mm"] != ""]
    p99s = [r["p99_mm"] for r in items if r["p99_mm"] != ""]
    far = [r for r in items if any(r["bands"][label][0] for low, _, label in DEPTH_BANDS
                                   if low >= FAR_MM)]
    return list(key) + [
        len(items), _mean(z), float(np.median(z)), min(z), max(z),
        sum(r["dtype_max_fraction"] > 0 for r in items),
        min(mins) if mins else "", float(np.median(meds)) if meds else "",
        max(p99s) if p99s else "", max(maxs) if maxs else "", len(far)]


def invalid_depth_summary(records, keys, total_row=False):
    groups = collections.defaultdict(list)
    for r in records:
        groups[tuple(r[k] for k in keys)].append(r)
    rows = [_invalid_row(key, groups[key]) for key in sorted(groups)]
    if total_row and records:
        rows.append(_invalid_row(["all"] * len(keys), records))
    header = list(keys) + ["pairs", "mean_zero_pct", "median_zero_pct", "min_zero_pct",
                           "max_zero_pct", "pairs_with_65535", "min_valid_mm",
                           "median_of_median_mm", "max_p99_mm", "max_valid_mm",
                           f"pairs_with_values_ge_{FAR_MM}mm"]
    return header, rows


def depth_band_summary(records):
    """Valid depth values per band and folder: maps with values in the band, pixels, range."""
    groups = collections.defaultdict(list)
    for r in records:
        groups[r["folder"]].append(r)
        groups["all"].append(r)
    rows = []
    for folder in sorted(groups):
        items = groups[folder]
        for low, high, label in DEPTH_BANDS:
            hits = [r["bands"][label] for r in items if r["bands"][label][0]]
            rows.append([folder, label, len(items), len(hits), sum(h[0] for h in hits),
                         min(h[1] for h in hits) if hits else "",
                         max(h[2] for h in hits) if hits else ""])
        far_maps = sum(1 for r in items
                       if any(r["bands"][label][0] for low, _, label in DEPTH_BANDS
                              if low >= FAR_MM))
        far_pixels = sum(r["bands"][label][0] for r in items
                         for low, _, label in DEPTH_BANDS if low >= FAR_MM)
        rows.append([folder, f"{FAR_MM // 1000} m or more (any band)", len(items), far_maps,
                     far_pixels, "", ""])
    header = ["folder", "band", "pairs", "maps_with_values_in_band", "pixels_in_band",
              "min_mm_in_band", "max_mm_in_band"]
    return header, rows


def far_values_by_stratum(records):
    """Strata (folder, distance, attack) with valid depth values at or above FAR_MM."""
    groups = collections.defaultdict(list)
    for r in records:
        groups[(r["folder"], r["distance"], r["attack"])].append(r)
    rows = []
    for key in sorted(groups):
        items = groups[key]
        for low, _, label in DEPTH_BANDS:
            if low < FAR_MM:
                continue
            hits = [r["bands"][label] for r in items if r["bands"][label][0]]
            if hits:
                rows.append(list(key) + [len(items), label, len(hits), sum(h[0] for h in hits),
                                         min(h[1] for h in hits), max(h[2] for h in hits)])
    header = ["folder", "distance", "attack", "pairs_in_stratum", "band",
              "maps_with_values_in_band", "pixels_in_band", "min_mm_in_band", "max_mm_in_band"]
    return header, rows


def split_scenarios(records):
    """Subject-disjoint train/dev/test assignments if person letters were global identities."""
    counts = collections.Counter(r["person"] for r in records)
    attacks = collections.defaultdict(collections.Counter)
    for r in records:
        attacks[r["person"]][r["attack"]] += 1
    people = sorted(counts)
    rows = []
    for assignment in itertools.product(("train", "dev", "test"), repeat=len(people)):
        parts = {part: [q for q, a in zip(people, assignment) if a == part]
                 for part in ("train", "dev", "test")}
        if not all(parts.values()):
            continue
        row = []
        for part in ("train", "dev", "test"):
            att = collections.Counter()
            for member in parts[part]:
                att.update(attacks[member])
            row += ["+".join(parts[part]), sum(counts[m] for m in parts[part]),
                    att["a"], att["b"], att["c"]]
        rows.append(row)
    header = []
    for part in ("train", "dev", "test"):
        header += [f"{part}_persons", f"{part}_pairs", f"{part}_bona_fide",
                   f"{part}_printed_photo", f"{part}_cut_photo"]
    rows.sort(key=lambda r: (-r[1], r[0], r[5], r[10]))
    return header, rows


def completeness(records):
    groups = collections.defaultdict(list)
    for r in records:
        groups[r["folder"]].append(r)
    groups["all"] = list(records)
    factors = ("person", "distance", "position", "background", "attack")
    rows = []
    for folder in sorted(groups):
        items = groups[folder]
        levels = [sorted({r[k] for r in items}) for k in factors]
        cells = collections.Counter(tuple(r[k] for k in factors) for r in items)
        full = int(np.prod([len(level) for level in levels]))
        rows.append([folder] + [" ".join(level) for level in levels]
                    + [full, len(cells), len(items), max(cells.values())])
    header = ["folder"] + [f"{k}_levels" for k in factors] + [
        "full_factorial_cells", "observed_cells", "pairs", "max_pairs_per_cell"]
    return header, rows


def _pct(flags):
    flags = list(flags)
    return 100 * sum(1 for f in flags if f) / len(flags) if flags else ""


def alignment_summary(records):
    groups = collections.defaultdict(list)
    for r in records:
        if r.get("best_scale", "") != "":
            groups[(r["folder"], r["distance"])].append(r)
            groups[(r["folder"], "all")].append(r)
            groups[("all", "all")].append(r)
    rows = []
    for key in sorted(groups):
        items = groups[key]
        good = [r for r in items if r["reliable"]]
        side = [r for r in good if r["position"][1] in "ac"]
        row = list(key) + [len(items), len(good)]
        if good:
            dx = np.array([r["dx_px"] for r in good])
            dy = np.array([r["dy_px"] for r in good])
            scale = [r["best_scale"] for r in good]
            row += [float(np.median(dx)), float(np.percentile(dx, 25)),
                    float(np.percentile(dx, 75)), float(np.median(dy)),
                    float(np.percentile(dy, 25)), float(np.percentile(dy, 75)),
                    _pct(abs(r["dx_px"]) <= 8 and abs(r["dy_px"]) <= 8 for r in good),
                    _pct(0.95 <= s <= 1.05 for s in scale),
                    _pct(s >= 1.25 for s in scale), float(np.median(scale)),
                    float(np.median([r["peak"] for r in good])),
                    float(np.median([r["peak_mirrored_control"] for r in good])),
                    _pct(r["peak"] > r["peak_mirrored_control"] for r in good),
                    len(side),
                    _pct(r["peak"] > r["peak_mirrored_control"] for r in side)]
        else:
            row += [""] * 15
        rows.append(row)
    header = ["folder", "distance", "pairs", "reliable_pairs", "median_dx_px", "q25_dx_px",
              "q75_dx_px", "median_dy_px", "q25_dy_px", "q75_dy_px", "pct_within_8px",
              "pct_best_scale_0.95_to_1.05", "pct_best_scale_ge_1.25", "median_best_scale",
              "median_peak", "median_peak_mirrored_control", "pct_peak_above_control",
              "reliable_pairs_side_columns", "pct_peak_above_control_side_columns"]
    return header, rows


def spacing_summary(records):
    groups = collections.defaultdict(list)
    for r in records:
        groups[r["folder"]].append(r)
        groups["all"].append(r)
    rows = []
    for folder in sorted(groups):
        items = groups[folder]
        for label in ("h", "v"):
            shares = [100 * _mean(r[f"spacing_{label}{k + 1}"] for r in items)
                      for k in range(MAX_GAP)]
            modes = collections.Counter(r[f"modal_spacing_{label}"] for r in items)
            rows.append([folder, {"h": "horizontal", "v": "vertical"}[label], len(items),
                         " ".join(f"{m}:{n}" for m, n in sorted(modes.items()))] + shares)
    header = ["folder", "direction", "pairs", "modal_spacing_counts"] + [
        f"pct_spacing_{k + 1}" for k in range(MAX_GAP)]
    return header, rows


def nominal_geometry():
    """Expected figures from the nominal D435 geometry (no data involved)."""
    t_depth = math.tan(math.radians(NOMINAL_DEPTH_HFOV_DEG / 2))
    t_colour = math.tan(math.radians(NOMINAL_COLOUR_HFOV_DEG / 2))
    focal = (COLOUR_WIDTH_PX / 2) / t_colour
    rows = [
        ["colour_focal_length_px", focal, "960 / tan(69 deg / 2)"],
        ["depth_to_colour_field_ratio", t_depth / t_colour,
         "tan(87 deg / 2) / tan(69 deg / 2); scale of an unregistered depth map stretched "
         "to the colour frame"],
    ]
    for width in (1280, 848):
        rows.append([f"block_px_reprojected_from_{width}", COLOUR_WIDTH_PX / width * t_depth / t_colour,
                     f"1920 / {width} * tan(87 deg / 2) / tan(69 deg / 2)"])
        rows.append([f"block_px_resized_from_{width}", COLOUR_WIDTH_PX / width, f"1920 / {width}"])
    rows.append(["parallax_px_at_1000mm", focal * NOMINAL_DEPTH_COLOUR_BASELINE_MM / 1000,
                 "colour focal length * 15 mm / 1000 mm"])
    return ["quantity", "value", "formula"], rows


# --------------------------------------------------------------------------- main


def collect_pairs(members, issues):
    by_key = collections.defaultdict(dict)
    for m in members:
        fields = parse_name(m.name)
        if fields is None:
            issues.append((m.folder, m.name, "name_not_matching_scheme"))
            continue
        stem = m.name[:-len("_c.png")]
        if fields["channel"] in by_key[(m.folder, stem)]:
            issues.append((m.folder, m.name, "duplicate_member"))
        by_key[(m.folder, stem)][fields["channel"]] = (m, fields)
    pairs = []
    for (folder, stem), channels in sorted(by_key.items()):
        if set(channels) != {"c", "d"}:
            for m, _ in channels.values():
                issues.append((folder, m.name, "unpaired"))
            continue
        pairs.append((folder, stem, channels["c"][0], channels["d"][0], channels["c"][1]))
    return pairs


def _have_pillow():
    try:
        import PIL  # noqa: F401
    except ImportError:
        return False
    return True


def run(data_dir, out_dir, skip_alignment=False, limit=None, quiet=False, per_pair=False):
    if not skip_alignment and not _have_pillow():
        print("error: Pillow is required for the alignment analysis "
              "(install it or pass --skip-alignment)", file=sys.stderr)
        return 4
    members, archive_info, issues = open_sources(data_dir)
    try:
        return _analyse(members, archive_info, issues, out_dir, skip_alignment, limit, quiet,
                        per_pair)
    finally:
        for info in archive_info:
            if info.get("handle") is not None:
                info["handle"].close()


def _analyse(members, archive_info, issues, out_dir, skip_alignment, limit, quiet, per_pair):
    os.makedirs(out_dir, exist_ok=True)
    pairs = collect_pairs(members, issues)
    if limit:
        pairs = pairs[:limit]

    records, formats, alpha = [], collections.Counter(), {}
    metadata = collections.Counter()
    content_hashes = collections.defaultdict(list)
    for index, (folder, stem, rgb_member, depth_member, fields) in enumerate(pairs):
        try:
            rgb_bytes = rgb_member.read()
            depth_bytes = depth_member.read()
            width, height, bit_depth, mode = png_header(rgb_bytes)
            depth = load_npy(depth_bytes)
            chunks, keywords = png_metadata(rgb_bytes)
            npy_version, fortran = npy_metadata(depth_bytes)
        except (ValueError, OSError, EOFError, zlib.error, zipfile.BadZipFile, struct.error,
                NotImplementedError, RuntimeError) as error:
            issues.append((folder, stem, f"unreadable_pair ({type(error).__name__})"))
            continue
        content_hashes[hashlib.sha256(rgb_bytes).hexdigest()].append((folder, rgb_member.name))
        content_hashes[hashlib.sha256(depth_bytes).hexdigest()].append(
            (folder, depth_member.name))
        rgb_key = ("rgb", "png", f"{width}x{height}", f"{mode} {bit_depth}-bit")
        formats[rgb_key] += 1
        shape = f"{depth.shape[1]}x{depth.shape[0]}" if depth.ndim == 2 else str(depth.shape)
        formats[("depth", "npy", shape, str(depth.dtype))] += 1
        for chunk in chunks:
            metadata[("rgb", "png_chunk_type", chunk)] += 1
        for keyword in keywords:
            metadata[("rgb", "png_text_keyword", keyword)] += 1
        metadata[("depth", "npy_format_version", npy_version)] += 1
        metadata[("depth", "npy_fortran_order", fortran)] += 1
        t_rgb, t_depth = rgb_member.timestamp(), depth_member.timestamp()
        record = {
            "folder": folder, "stem": stem, "person": fields["person"],
            "folder_person": f"{folder}-{fields['person']}",
            "distance": fields["distance"], "position": fields["position"],
            "background": fields["background"], "attack": fields["attack"],
            "date_rgb": rgb_member.date, "date_depth": depth_member.date,
            "time_difference_s": "" if t_rgb is None or t_depth is None
            else abs(int((t_rgb - t_depth).total_seconds())),
            "rgb_size": f"{width}x{height}",
        }
        if depth.ndim != 2 or depth.dtype.kind not in "ui":
            issues.append((folder, depth_member.name, "depth_not_2d_integer"))
            continue
        if depth.size == 0:
            issues.append((folder, depth_member.name, "depth_empty"))
            continue
        record.update(depth_statistics(depth))
        record.update(sector_checks(depth, fields["position"]))
        if not skip_alignment:
            try:
                rgb, alpha_min = decode_png_rgb(rgb_bytes)
            except (ValueError, OSError, zlib.error) as error:
                # the depth record is kept, so depth tables do not depend on the mode
                issues.append((folder, rgb_member.name,
                               f"unreadable_png ({type(error).__name__})"))
                rgb = None
            if rgb is not None:
                record["alpha_min"] = "" if alpha_min is None else alpha_min
                if alpha_min is not None:
                    alpha[rgb_key] = min(alpha.get(rgb_key, 255), alpha_min)
                if rgb.shape[:2] != depth.shape:
                    issues.append((folder, stem, "rgb_depth_shape_differs"))
                else:
                    record.update(estimate_alignment(rgb, depth))
        records.append(record)
        if not quiet and (index + 1) % 25 == 0:
            print(f"  processed {index + 1}/{len(pairs)} pairs", file=sys.stderr)

    write_tables(out_dir, archive_info, members, records, formats, alpha, metadata,
                 content_hashes, issues, skip_alignment, per_pair)
    if not quiet:
        print(f"pairs: {len(records)}; structural issues: {len(issues)}; tables in {out_dir}")
    return 3 if issues else 0


def write_tables(out_dir, archive_info, members, records, formats, alpha, metadata,
                 content_hashes, issues, skip_alignment, per_pair=False):
    def path(name):
        return os.path.join(out_dir, name)

    member_counts = collections.Counter(m.folder for m in members)
    times = collections.defaultdict(list)
    for m in members:
        fields = parse_name(m.name)
        if fields is not None and m.timestamp() is not None:
            times[(m.folder, fields["person"], m.date)].append(m.timestamp())
    write_csv(path("zip_time_ranges.csv"),
              ["folder", "person", "zip_date", "first_time", "last_time", "minutes", "files"],
              [list(k) + [min(v).strftime("%H:%M:%S"), max(v).strftime("%H:%M:%S"),
                          (max(v) - min(v)).total_seconds() / 60, len(v)]
               for k, v in sorted(times.items())])
    pair_counts = collections.Counter(r["folder"] for r in records)
    write_csv(path("archives.csv"),
              ["folder", "source", "bytes", "sha256", "crc_ok", "encrypted_members",
               "members_in_subfolders", "files", "pairs"],
              [[a["folder"], a["source"], a["bytes"], a["sha256"], a["crc_ok"],
                a["encrypted_members"], a["members_in_subfolders"], member_counts[a["folder"]],
                pair_counts[a["folder"]]] for a in archive_info]
              + [["total", "", sum(a["bytes"] or 0 for a in archive_info), "", "", "", "",
                  len(members), len(records)]])
    write_csv(path("formats.csv"),
              ["channel", "container", "width_x_height", "type", "files", "min_alpha"],
              [list(k) + [v, alpha.get(k, "")] for k, v in sorted(formats.items())])
    write_csv(path("file_metadata.csv"), ["channel", "item", "value", "files"],
              [list(k) + [v] for k, v in sorted(metadata.items())])
    write_csv(path("structure_issues.csv"), ["folder", "file", "issue"], sorted(issues))

    crosstabs = {
        "counts_folder_person.csv": ("folder", "person"),
        "counts_folder_distance.csv": ("folder", "distance"),
        "counts_folder_position.csv": ("folder", "position"),
        "counts_folder_background.csv": ("folder", "background"),
        "counts_folder_attack.csv": ("folder", "attack"),
        "counts_folder_zipdate.csv": ("folder", "date_rgb"),
        "counts_folderperson_attack.csv": ("folder_person", "attack"),
        "counts_folderperson_distance.csv": ("folder_person", "distance"),
        "counts_folderperson_background.csv": ("folder_person", "background"),
        "counts_folderperson_zipdate.csv": ("folder_person", "date_rgb"),
        "counts_person_attack.csv": ("person", "attack"),
        "counts_distance_attack.csv": ("distance", "attack"),
    }
    for name, (row_key, col_key) in crosstabs.items():
        write_csv(path(name), *crosstab(records, row_key, col_key))
    combos = collections.Counter((r["folder_person"], r["distance"], r["background"],
                                  r["date_rgb"]) for r in records)
    write_csv(path("counts_folderperson_distance_background_zipdate.csv"),
              ["folder_person", "distance", "background", "zip_date", "pairs"],
              [list(k) + [v] for k, v in sorted(combos.items())])
    write_csv(path("design_completeness.csv"), *completeness(records))

    folders_by_stem = collections.defaultdict(set)
    for r in records:
        folders_by_stem[r["stem"]].add(r["folder"])
    overlap = collections.Counter("+".join(sorted(f)) for f in folders_by_stem.values())
    write_csv(path("name_overlap.csv"), ["folders_sharing_name", "distinct_names"],
              sorted(overlap.items())
              + [["in more than one folder", sum(v for k, v in overlap.items() if "+" in k)],
                 ["total", len(folders_by_stem)]])

    sync = collections.defaultdict(list)
    for r in records:
        sync[r["folder"]].append(r)
        sync["all"].append(r)
    sync_rows = []
    for folder in sorted(sync):
        items = sync[folder]
        diffs = [r["time_difference_s"] for r in items if r["time_difference_s"] != ""]
        sync_rows.append([folder, len(items), sum(r["date_rgb"] != r["date_depth"] for r in items),
                          len(diffs), float(np.median(diffs)) if diffs else "",
                          max(diffs) if diffs else ""])
    write_csv(path("rgb_depth_zip_time_difference.csv"),
              ["folder", "pairs", "pairs_with_different_zip_date", "pairs_with_zip_time",
               "median_abs_difference_s", "max_abs_difference_s"], sync_rows)

    duplicates = [(h[:16], len(v), ";".join(f"{f}/{n}" for f, n in sorted(v)))
                  for h, v in content_hashes.items() if len(v) > 1]
    write_csv(path("duplicate_content.csv"), ["sha256_prefix", "copies", "files"],
              sorted(duplicates))

    if per_pair:
        spacing_fields = [f"spacing_{label}{k + 1}" for label in ("h", "v")
                          for k in range(MAX_GAP)]
        phase_fields = [f"{axis}_phase_spread_p{p}" for p in PHASE_PERIODS
                        for axis in ("col", "row")]
        depth_fields = ["zero_fraction", "dtype_max_fraction", "distinct_values", "min_mm",
                        "p01_mm", "median_mm", "p99_mm", "max_mm", "zero_cols_full",
                        "zero_rows_full", "zero_frac_left_band", "zero_frac_right_band",
                        "zero_frac_top_band", "zero_frac_bottom_band"] + phase_fields + [
                        "modal_spacing_h", "modal_spacing_v"] + spacing_fields + [
                        "holes_left_of_nearer_surface", "holes_right_of_nearer_surface",
                        "sector_p10_mm", "sector_nearer_than_mirrored", "sector_nearest_of_nine"]
        align_fields = [] if skip_alignment else [
            "alpha_min", "edge_fraction", "reliable", "dx_px", "dy_px", "peak", "z",
            "best_scale", "dx_px_best_scale", "dy_px_best_scale", "peak_best_scale",
            "peak_mirrored_control"]
        key_fields = ["folder", "stem", "person", "distance", "position", "background",
                      "attack", "date_rgb", "date_depth", "time_difference_s", "rgb_size",
                      "dtype", "shape"]
        fields = key_fields + depth_fields + align_fields
        write_csv(path("per_pair_measurements.csv"), fields,
                  [[r.get(k, "") for k in fields] for r in records])

    for name, keys in {
        "invalid_depth_by_folder.csv": ["folder"],
        "invalid_depth_by_distance.csv": ["distance"],
        "invalid_depth_by_attack.csv": ["attack"],
        "invalid_depth_by_folder_distance.csv": ["folder", "distance"],
        "invalid_depth_by_folder_distance_attack.csv": ["folder", "distance", "attack"],
    }.items():
        write_csv(path(name), *invalid_depth_summary(records, keys, total_row=len(keys) == 1))
    write_csv(path("depth_value_bands_by_folder.csv"), *depth_band_summary(records))
    write_csv(path("far_depth_values_by_stratum.csv"), *far_values_by_stratum(records))

    border = collections.defaultdict(list)
    for r in records:
        border[r["folder"]].append(r)
        border["all"].append(r)
    border_rows = []
    for f in sorted(border):
        v = border[f]
        left = sum(r["holes_left_of_nearer_surface"] for r in v)
        right = sum(r["holes_right_of_nearer_surface"] for r in v)
        border_rows.append(
            [f, len(v), sum(r["zero_cols_full"] > 0 for r in v),
             sum(r["zero_rows_full"] > 0 for r in v)]
            + [100 * _mean(r[k] for r in v) for k in (
                "zero_frac_left_band", "zero_frac_right_band", "zero_frac_top_band",
                "zero_frac_bottom_band")]
            + [left, right, 100 * left / (left + right) if left + right else ""])
    write_csv(path("invalid_depth_borders_by_folder.csv"),
              ["folder", "pairs", "pairs_with_full_zero_columns", "pairs_with_full_zero_rows",
               "mean_zero_pct_left_band", "mean_zero_pct_right_band", "mean_zero_pct_top_band",
               "mean_zero_pct_bottom_band", "zero_runs_left_of_nearer_surface",
               "zero_runs_right_of_nearer_surface", "pct_zero_runs_left_of_nearer_surface"],
              border_rows)

    sector = collections.defaultdict(list)
    for r in records:
        if r["sector_p10_mm"] != "":
            sector[(r["folder"], r["distance"])].append(r)
    write_csv(path("labelled_sector_depth_by_folder_distance.csv"),
              ["folder", "distance", "nominal_mm", "pairs", "median_sector_p10_mm",
               "min_sector_p10_mm", "max_sector_p10_mm"],
              [[f, d, DISTANCE_MM[d], len(v), float(np.median([r["sector_p10_mm"] for r in v])),
                min(r["sector_p10_mm"] for r in v), max(r["sector_p10_mm"] for r in v)]
               for (f, d), v in sorted(sector.items())])
    groups = collections.defaultdict(list)
    for r in records:
        groups[(r["folder"], r["distance"])].append(r)
        groups[("all", "all")].append(r)
    write_csv(path("labelled_sector_vs_other_sectors.csv"),
              ["folder", "distance", "pairs", "pairs_side_column",
               "side_column_labelled_nearer_than_mirrored", "labelled_sector_nearest_of_nine"],
              [list(k) + [len(v), sum(r["sector_side_column"] for r in v),
                          sum(r["sector_nearer_than_mirrored"] for r in v),
                          sum(r["sector_nearest_of_nine"] for r in v)]
               for k, v in sorted(groups.items())])

    write_csv(path("upsampling_signature_by_folder.csv"),
              ["folder", "pairs"] + [f"max_{axis}_phase_spread_p{p}" for p in PHASE_PERIODS
                                     for axis in ("col", "row")],
              [[f, len(v)] + [max(r[f"{axis}_phase_spread_p{p}"] for r in v)
                              for p in PHASE_PERIODS for axis in ("col", "row")]
               for f, v in sorted(border.items())])
    write_csv(path("depth_value_change_spacing.csv"), *spacing_summary(records))
    write_csv(path("nominal_geometry.csv"), *nominal_geometry())

    if not skip_alignment:
        write_csv(path("alignment_summary.csv"), *alignment_summary(records))
    write_csv(path("split_scenarios_letters_as_identities.csv"), *split_scenarios(records))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("data_dir",
                        help="folder with 1.ZIP, 2.ZIP, 3.ZIP or with the folders 1/, 2/, 3/")
    parser.add_argument("--out", default="tables", help="output folder for the CSV tables")
    parser.add_argument("--skip-alignment", action="store_true",
                        help="skip the RGB-depth correspondence analysis (no Pillow needed)")
    parser.add_argument("--limit", type=int, default=None,
                        help="process only the first N pairs (quick check; archives.csv and "
                             "zip_time_ranges.csv still count all files)")
    parser.add_argument("--per-pair-table", action="store_true",
                        help="also write per_pair_measurements.csv (one row per pair, scalar "
                             "values only); for local checks, not to be shared")
    parser.add_argument("--quiet", action="store_true", help="no progress output")
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be a positive integer")
    try:
        return run(args.data_dir, args.out, args.skip_alignment, args.limit, args.quiet,
                   args.per_pair_table)
    except InputError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    except zipfile.BadZipFile as error:
        print(f"error: unreadable archive: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
