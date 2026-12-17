"""Unit tests for inspect_dpadd.py on synthetic data only (no real dataset needed).

Run with:  python -B test_inspect_dpadd.py -v
"""

import csv
import io
import os
import struct
import sys
import tempfile
import unittest
import warnings
import zipfile
import zlib
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import inspect_dpadd as dp  # noqa: E402

try:
    import PIL  # noqa: F401
    HAVE_PIL = True
except ImportError:
    HAVE_PIL = False

H, W = 108, 192  # small synthetic frames
DATE = (2021, 5, 20)


def png_bytes(rgb, alpha=True, alpha_value=255):
    """Minimal PNG encoder (filter type 0) so the tests do not need Pillow to write."""
    h, w, _ = rgb.shape
    pixels = (np.concatenate([rgb, np.full((h, w, 1), alpha_value, np.uint8)], axis=2)
              if alpha else rgb)
    raw = b"".join(b"\x00" + pixels[y].tobytes() for y in range(h))

    def chunk(kind, data):
        return (struct.pack(">I", len(data)) + kind + data
                + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF))

    header = struct.pack(">IIBBBBB", w, h, 8, 6 if alpha else 2, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
            + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


def npy_bytes(array):
    buffer = io.BytesIO()
    np.save(buffer, array)
    return buffer.getvalue()


def synthetic_scene(shift=(0, 0), box=(30, 60, 50, 110), near=1000, far=2500, hole=False):
    """Depth with a near rectangle on a far wall; RGB with the same rectangle moved by shift."""
    depth = np.full((H, W), far, np.uint16)
    y0, y1, x0, x1 = box
    depth[y0:y1, x0:x1] = near
    if hole:
        depth[y0:y1, x0 - 2:x0] = 0
    rng = np.random.default_rng(0)
    rgb = (rng.integers(0, 6, (H, W, 3)) + 100).astype(np.uint8)
    dx, dy = shift
    rgb[y0 + dy:y1 + dy, x0 + dx:x1 + dx] = 200
    return rgb, depth


def write_zip(path, files, compression=zipfile.ZIP_DEFLATED):
    """files: list of (name, bytes), (name, bytes, (h, m, s)) or (name, bytes, (Y, M, D, h, m, s))."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # duplicate names are wanted in one test
        with zipfile.ZipFile(path, "w", compression) as zf:
            for item in files:
                name, data = item[:2]
                stamp = item[2] if len(item) > 2 else (12, 0, 0)
                stamp = stamp if len(stamp) == 6 else DATE + stamp
                zf.writestr(zipfile.ZipInfo(name, date_time=stamp), data)


def build_dataset(root, layout, as_zip=True, extra=None, alpha=None):
    """layout: {folder: [stem, ...]}; extra: {folder: {name: bytes}}; alpha: {stem: value}."""
    for folder, stems in layout.items():
        files = {}
        for i, stem in enumerate(stems):
            rgb, depth = synthetic_scene()
            depth = depth + np.uint16(i)
            files[f"{stem}_c.png"] = png_bytes(rgb, alpha_value=(alpha or {}).get(stem, 255))
            files[f"{stem}_d.npy"] = npy_bytes(depth)
        files.update((extra or {}).get(folder, {}))
        if as_zip:
            write_zip(os.path.join(root, f"{folder}.ZIP"), list(files.items()))
        else:
            os.makedirs(os.path.join(root, folder))
            for name, data in files.items():
                with open(os.path.join(root, folder, name), "wb") as handle:
                    handle.write(data)


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.reader(handle))


def read_dicts(path):
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


LAYOUT = {
    "1": ["a_a_1a_b_a", "a_a_1a_b_b", "b_b_2b_a_a"],
    "2": ["a_a_2b_a_a", "c_a_3c_a_c"],
    "3": ["b_c_1c_a_a", "d_b_2a_a_b", "a_a_1a_b_a"],
}


# Small hand-made depth maps (6 x 9) whose aggregate values are computed by hand below.
def aggregate_maps():
    m1 = np.full((6, 9), 1500, np.uint16)          # folder 1, a_a_1a_a_a
    m1[0, 3:6] = 0                                 # 3 zeros, top row, equal neighbours
    m2 = np.full((6, 9), 2500, np.uint16)          # folder 1, a_b_2b_a_b
    m2[5, 8] = 8000                                # one value in the 7-10 m band
    m2[5, 7] = 12000                               # one value in the 10 m or more band
    m3 = np.full((6, 9), 1000, np.uint16)          # folder 2, b_a_1c_b_a
    m3[1] = [1000, 0, 3000, 3000, 0, 0, 3000, 0, 1000]
    m3[3] = [5000, 0, 1000, 1000, 1000, 1000, 1000, 1000, 1000]
    m4 = np.full((6, 9), 3000, np.uint16)          # folder 3, c_c_3a_a_c
    m4[4:6, 0:3] = 2000                            # labelled sector 3a nearer than 3c
    return {"1": [("a_a_1a_a_a", m1, (10, 0, 0), (10, 0, 4)),
                  ("a_b_2b_a_b", m2, (10, 30, 0), (10, 30, 0))],
            "2": [("b_a_1c_b_a", m3, (11, 0, 0), (11, 0, 0))],
            "3": [("c_c_3a_a_c", m4, (12, 0, 0), (12, 0, 0))]}


def aggregate_rgb(stem):
    """Distinct RGB frames, except that the two pairs of folder 1 share one (2 copies)."""
    value = {"a_a_1a_a_a": 100, "a_b_2b_a_b": 100, "b_a_1c_b_a": 110, "c_c_3a_a_c": 120}[stem]
    return np.full((6, 9, 3), value, np.uint8)


def build_aggregate_dataset(root):
    for folder, items in aggregate_maps().items():
        files = []
        for stem, depth, t_rgb, t_depth in items:
            files.append((f"{stem}_c.png", png_bytes(aggregate_rgb(stem)), t_rgb))
            files.append((f"{stem}_d.npy", npy_bytes(depth), t_depth))
        write_zip(os.path.join(root, f"{folder}.ZIP"), files)


class NameParsing(unittest.TestCase):
    def test_valid_names(self):
        fields = dp.parse_name("b_c_3a_a_c_d.npy")
        self.assertEqual((fields["person"], fields["distance"], fields["position"],
                          fields["background"], fields["attack"], fields["channel"]),
                         ("b", "c", "3a", "a", "c", "d"))
        self.assertIsNotNone(dp.parse_name("a_a_1a_b_a_c.png"))

    def test_invalid_names(self):
        for name in ("a_d_1a_a_a_c.png", "a_a_4a_a_a_c.png", "a_a_1a_a_d_c.png",
                     "a_a_1a_a_a_c.npy", "a_a_1a_a_a_d.png", "readme.txt", "A_a_1a_a_a_c.png"):
            self.assertIsNone(dp.parse_name(name), name)

    def test_unsafe_member_names(self):
        for name in ("/etc/x_c.png", "../x_c.png", "a/../../x", "C:/x", "..\\x"):
            self.assertFalse(dp.safe_member_name(name), name)
        self.assertTrue(dp.safe_member_name("a_a_1a_a_a_c.png"))

    def test_png_header(self):
        rgb, _ = synthetic_scene()
        self.assertEqual(dp.png_header(png_bytes(rgb)), (W, H, 8, "RGBA"))
        self.assertEqual(dp.png_header(png_bytes(rgb, alpha=False)), (W, H, 8, "RGB"))
        with self.assertRaises(ValueError):
            dp.png_header(b"not a png at all, definitely not")

    def test_png_and_npy_metadata(self):
        rgb, depth = synthetic_scene()
        self.assertEqual(dp.png_metadata(png_bytes(rgb)), (["IDAT", "IEND", "IHDR"], []))
        self.assertEqual(dp.npy_metadata(npy_bytes(depth)), ("1.0", "False"))
        data = png_bytes(rgb)
        body = b"Software\x00test writer"
        text = (struct.pack(">I", len(body)) + b"tEXt" + body
                + struct.pack(">I", zlib.crc32(b"tEXt" + body) & 0xFFFFFFFF))
        data = data[:33] + text + data[33:]  # after signature (8) and IHDR (25)
        self.assertEqual(dp.png_metadata(data),
                         (["IDAT", "IEND", "IHDR", "tEXt"], ["Software=test writer"]))

    def test_ambiguous_archive_names(self):
        with mock.patch.object(dp.os, "listdir", return_value=["1.zip", "1.ZIP"]):
            with self.assertRaises(dp.InputError):
                dp._find_case_insensitive(".", "1.zip")


class DepthStatistics(unittest.TestCase):
    def test_zero_fraction_and_range(self):
        depth = np.full((10, 20), 1500, np.uint16)
        depth[:, :2] = 0
        depth[5, 10] = 900
        stats = dp.depth_statistics(depth)
        self.assertAlmostEqual(stats["zero_fraction"], 0.1)
        self.assertEqual(stats["min_mm"], 900)
        self.assertEqual(stats["max_mm"], 1500)
        self.assertEqual(stats["zero_cols_full"], 2)
        self.assertEqual(stats["zero_rows_full"], 0)
        self.assertEqual(stats["dtype_max_fraction"], 0.0)
        self.assertEqual(stats["bands"]["0-1 m"], (1, 900, 900))
        self.assertEqual(stats["bands"]["1-2 m"], (179, 1500, 1500))

    def test_all_zero_map(self):
        stats = dp.depth_statistics(np.zeros((6, 9), np.uint16))
        self.assertEqual(stats["zero_fraction"], 1.0)
        self.assertEqual(stats["min_mm"], "")

    def test_nearest_upscaling_signature(self):
        rng = np.random.default_rng(1)
        source = rng.integers(500, 3000, (40, 64)).astype(np.uint16)
        cols = (np.arange(96) / 1.5).astype(int)
        rows = (np.arange(60) / 1.5).astype(int)
        upscaled = source[np.ix_(rows, cols)]
        self.assertGreater(dp.depth_statistics(upscaled)["col_phase_spread_p3"], 0.3)
        self.assertLess(dp.depth_statistics(source)["col_phase_spread_p3"], 0.05)
        doubled = np.repeat(np.repeat(source, 2, axis=0), 2, axis=1)
        self.assertGreater(dp.depth_statistics(doubled)["col_phase_spread_p2"], 0.9)
        self.assertGreater(dp.depth_statistics(doubled)["row_phase_spread_p2"], 0.9)
        self.assertLess(dp.depth_statistics(source)["col_phase_spread_p2"], 0.05)

    def test_phase_spread_by_hand(self):
        # equal-neighbour counts per column over 4 lines; period 3: (4+2)/8, (0+0)/8, (0+3)/8
        counts = np.array([4, 0, 0, 2, 0, 3])
        self.assertEqual(dp.phase_spread(counts, 3, lines=4), 0.75)
        # period 2: (4+0+0)/12 vs (0+2+3)/12
        self.assertAlmostEqual(dp.phase_spread(counts, 2, lines=4), 1 / 12)

    def test_change_spacing_ignores_changes_next_to_zeros(self):
        # value changes between valid pixels at 4|5 (7->9) and 6|7 (9->4): one spacing of 2;
        # the step 0|7 next to a missing pixel is not a change between valid pixels
        row = np.array([[5, 5, 0, 7, 7, 9, 9, 4, 4]], np.uint16)
        self.assertEqual(dp.change_spacing_histogram(row, 1).tolist(), [0, 1, 0, 0, 0, 0, 0, 0])
        row = np.array([[5, 5, 6, 0, 7, 7, 9, 9, 4]], np.uint16)
        # valid changes at 1|2 (5->6), 5|6 (7->9), 7|8 (9->4): spacings 4 and 2
        self.assertEqual(dp.change_spacing_histogram(row, 1).tolist(), [0, 1, 0, 1, 0, 0, 0, 0])

    def test_change_spacing_block_size(self):
        rng = np.random.default_rng(2)
        source = rng.integers(500, 3000, (20, 30)).astype(np.uint16)
        blocks = np.repeat(np.repeat(source, 3, axis=0), 3, axis=1)
        self.assertEqual(dp.depth_statistics(blocks)["modal_spacing_h"], 3)
        self.assertEqual(dp.depth_statistics(blocks)["modal_spacing_v"], 3)
        blocks2 = np.repeat(np.repeat(source, 2, axis=0), 2, axis=1)
        self.assertEqual(dp.depth_statistics(blocks2)["modal_spacing_h"], 2)

    def test_hole_side_is_asymmetric(self):
        # runs: col 1 (right neighbour nearer), cols 4-5 (left nearer), col 8 (right nearer)
        row = np.array([[2000, 0, 1000, 1000, 0, 0, 2000, 3000, 0, 1000, 1000]], np.uint16)
        stats = dp.hole_side_statistics(row)
        self.assertEqual(stats, {"holes_left_of_nearer_surface": 2,
                                 "holes_right_of_nearer_surface": 1})

    def test_hole_side_run_length_limit(self):
        def row(length):
            return np.array([[1000] + [0] * length + [3000]], np.uint16)
        for length, counted in ((1, 1), (3, 1), (5, 1), (200, 1), (201, 0)):
            stats = dp.hole_side_statistics(row(length))
            self.assertEqual(stats["holes_right_of_nearer_surface"], counted, length)

    def test_hole_side_ignores_border_runs_and_small_steps(self):
        row = np.array([[0, 1000, 0, 1020, 3000, 0]], np.uint16)
        self.assertEqual(dp.hole_side_statistics(row),
                         {"holes_left_of_nearer_surface": 0, "holes_right_of_nearer_surface": 0})

    def test_labelled_sector(self):
        depth = np.full((90, 90), 2500, np.uint16)
        depth[0:30, 60:90] = 1000
        self.assertEqual(dp.labelled_sector_depth(depth, "1c"), 1000.0)
        self.assertEqual(dp.labelled_sector_depth(depth, "3a"), 2500.0)
        checks = dp.sector_checks(depth, "1c")
        self.assertEqual((checks["sector_side_column"], checks["sector_nearer_than_mirrored"],
                          checks["sector_nearest_of_nine"]), (1, 1, 1))
        checks = dp.sector_checks(depth, "1a")
        self.assertEqual((checks["sector_nearer_than_mirrored"],
                          checks["sector_nearest_of_nine"]), (0, 0))
        # 10th vs 20th percentile: 180 of the 900 values of sector 1a are 1000, the rest 2000
        depth = np.full((90, 90), 2000, np.uint16)
        depth[0:6, 0:30] = 1000
        self.assertEqual(dp.labelled_sector_depth(depth, "1a"), 1000.0)   # index 89.9 of 900
        self.assertEqual(dp.sector_depths(depth)["1b"], 2000.0)
        depth[0:3, 0:30] = 1000
        depth[3:6, 0:30] = 1500                                          # 90 at 1000, 90 at 1500
        self.assertAlmostEqual(dp.labelled_sector_depth(depth, "1a"), 1450.0)   # 1000 + 0.9 * 500
        checks = dp.sector_checks(depth, "2b")
        self.assertEqual((checks["sector_side_column"], checks["sector_nearer_than_mirrored"]),
                         (0, 0))


class Alignment(unittest.TestCase):
    def test_depth_edges_follow_discontinuity(self):
        _, depth = synthetic_scene()
        edges = dp.depth_edges(depth)
        self.assertGreater(edges.sum(), 0)
        self.assertEqual(edges[:10, :].sum(), 0)  # flat wall: no edges

    def test_depth_edge_threshold(self):
        # jump of exactly 100 mm is not an edge, 101 mm is; at 4000 mm 5 % = 200 mm applies
        for near, far, expected in ((1000, 1100, 0), (1000, 1101, 1), (4000, 4150, 0),
                                    (4000, 4201, 1)):
            depth = np.full((20, 20), near, np.uint16)
            depth[:, 10:] = far
            self.assertEqual(int(dp.depth_edges(depth, factor=1).any()), expected,
                             (near, far))

    def test_recovers_known_shift(self):
        for shift in ((0, 0), (6, -4), (-10, 8)):
            rgb, depth = synthetic_scene(shift=shift)
            dx, dy, peak, _ = dp.correlation_peak(dp.rgb_gradient(rgb), dp.depth_edges(depth))
            self.assertEqual((dx * dp.ALIGN_DOWNSAMPLE, dy * dp.ALIGN_DOWNSAMPLE), shift)
            self.assertGreater(peak, 0.3)

    def test_no_bias_with_one_sided_holes(self):
        rgb, depth = synthetic_scene(hole=True)
        result = dp.estimate_alignment(rgb, depth)
        self.assertLessEqual(abs(result["dx_px"]), 2)
        self.assertLessEqual(abs(result["dy_px"]), 2)

    def test_scale_search_prefers_one_and_detects_mismatch(self):
        rgb, depth = synthetic_scene(box=(30, 70, 120, 170))
        self.assertEqual(dp.estimate_alignment(rgb, depth)["best_scale"], 1.0)
        small = dp.rescale_about_centre(depth.astype(np.float64), 1 / 1.3).astype(np.uint16)
        small[small == 0] = 2500
        self.assertGreaterEqual(dp.estimate_alignment(rgb, small)["best_scale"], 1.2)

    def test_scale_grid_reaches_1_5(self):
        self.assertEqual(dp.ALIGN_SCALES, (0.8, 0.85, 0.9, 0.95, 1.0, 1.05, 1.1, 1.15, 1.2,
                                           1.25, 1.3, 1.35, 1.4, 1.45, 1.5))
        rgb, depth = synthetic_scene(box=(30, 70, 120, 170))
        small = dp.rescale_about_centre(depth.astype(np.float64), 1 / 1.4).astype(np.uint16)
        small[small == 0] = 2500
        self.assertEqual(dp.estimate_alignment(rgb, small)["best_scale"], 1.4)

    def test_correlation_is_exact_mean_rank_and_window_maximum(self):
        rng = np.random.default_rng(5)
        rgb = rng.integers(0, 256, (60, 80, 3)).astype(np.uint8)
        gradient = dp.rgb_gradient(rgb)                      # 30 x 40 analysis grid
        edges = (rng.random(gradient.shape) < 0.1).astype(np.float64)
        dx, dy, peak, _ = dp.correlation_peak(gradient, edges, max_shift=4)
        best = None
        for sy in range(-4, 5):                              # brute force, row-major order
            for sx in range(-4, 5):
                moved = np.roll(edges, (sy, sx), axis=(0, 1))
                value = round(float((gradient * moved).sum() / edges.sum()), 12)
                if best is None or value > best[0]:
                    best = (value, sx, sy)
        self.assertEqual((dx, dy), (best[1], best[2]))
        self.assertAlmostEqual(peak, best[0], places=12)

    def test_correlation_values_are_integers_and_tolerance_enforced(self):
        rgb, depth = synthetic_scene()
        gradient, edges = dp.rgb_gradient(rgb), dp.depth_edges(depth)
        dx, dy, peak, _ = dp.correlation_peak(gradient, edges)
        value = peak * 2 * gradient.size * edges.sum()
        self.assertAlmostEqual(value, round(value), places=6)
        real_irfft2 = np.fft.irfft2
        with mock.patch.object(dp.np.fft, "irfft2", lambda *a, **k: real_irfft2(*a, **k) + 0.3):
            with self.assertRaises(ArithmeticError):
                dp.correlation_peak(gradient, edges)

    def test_scale_ties_keep_smallest_scale(self):
        rgb, depth = synthetic_scene()
        with mock.patch.object(dp, "correlation_peak", return_value=(0, 0, 0.25, 0.0)):
            self.assertEqual(dp.estimate_alignment(rgb, depth)["best_scale"], 0.8)

    def test_mirrored_control_is_lower(self):
        rgb, depth = synthetic_scene(box=(30, 70, 120, 170))
        result = dp.estimate_alignment(rgb, depth)
        self.assertGreater(result["peak"], result["peak_mirrored_control"])


class AggregateFunctions(unittest.TestCase):
    """Summary functions on hand-made records, expected values computed by hand."""

    def test_alignment_summary(self):
        def rec(folder, position, dx, dy, scale, peak, control, reliable=1):
            return {"folder": folder, "distance": "a", "position": position, "dx_px": dx,
                    "dy_px": dy, "best_scale": scale, "peak": peak,
                    "peak_mirrored_control": control, "reliable": reliable}
        records = [rec("1", "1a", -8, 8, 1.0, 0.30, 0.10),   # within 8 px (boundary)
                   rec("1", "2b", 10, 0, 1.25, 0.20, 0.25),  # outside, scale >= 1.25
                   rec("1", "3c", -2, -4, 0.95, 0.40, 0.10),  # within, scale 0.95
                   rec("1", "1b", -4, -6, 1.10, 0.25, 0.05),  # within, scale neither
                   rec("1", "1a", 40, 40, 1.5, 0.0, 0.5, reliable=0)]  # not reliable
        header, rows = dp.alignment_summary(records)
        row = dict(zip(header, rows[0]))
        self.assertEqual((row["folder"], row["distance"], row["pairs"], row["reliable_pairs"]),
                         ("1", "a", 5, 4))
        self.assertEqual(row["median_dx_px"], -3.0)        # -8 -4 -2 10
        self.assertEqual(row["q25_dx_px"], -5.0)           # -8 + 0.75 * 4
        self.assertEqual(row["q75_dx_px"], 1.0)            # -2 + 0.25 * 12
        self.assertEqual(row["median_dy_px"], -2.0)        # -6 -4 0 8
        self.assertEqual(row["pct_within_8px"], 75.0)
        self.assertEqual(row["pct_best_scale_0.95_to_1.05"], 50.0)
        self.assertEqual(row["pct_best_scale_ge_1.25"], 25.0)
        self.assertAlmostEqual(row["median_best_scale"], 1.05)   # 0.95 1.0 1.10 1.25
        self.assertAlmostEqual(row["median_peak"], 0.275)
        self.assertAlmostEqual(row["median_peak_mirrored_control"], 0.10)
        self.assertEqual(row["pct_peak_above_control"], 75.0)
        self.assertEqual(row["reliable_pairs_side_columns"], 2)
        self.assertEqual(row["pct_peak_above_control_side_columns"], 100.0)
        self.assertEqual([r[:2] for r in rows], [["1", "a"], ["1", "all"], ["all", "all"]])

    def test_spacing_summary(self):
        def rec(folder, h1, h2, mode):
            spacing = {f"spacing_{lab}{k + 1}": 0.0 for lab in "hv" for k in range(dp.MAX_GAP)}
            spacing.update(spacing_h1=h1, spacing_h2=h2, modal_spacing_h=mode, modal_spacing_v=1)
            return dict(spacing, folder=folder)
        header, rows = dp.spacing_summary([rec("1", 0.2, 0.8, 2), rec("1", 0.6, 0.4, 1)])
        first = dict(zip(header, rows[0]))
        self.assertEqual((first["folder"], first["direction"], first["pairs"],
                          first["modal_spacing_counts"]), ("1", "horizontal", 2, "1:1 2:1"))
        self.assertAlmostEqual(first["pct_spacing_1"], 40.0)
        self.assertAlmostEqual(first["pct_spacing_2"], 60.0)

    def test_nominal_geometry(self):
        values = {q: v for q, v, _ in dp.nominal_geometry()[1]}
        self.assertAlmostEqual(values["colour_focal_length_px"], 1396.8, places=1)
        self.assertAlmostEqual(values["depth_to_colour_field_ratio"], 1.381, places=3)
        self.assertAlmostEqual(values["block_px_reprojected_from_1280"], 2.071, places=3)
        self.assertAlmostEqual(values["block_px_reprojected_from_848"], 3.126, places=3)
        self.assertAlmostEqual(values["block_px_resized_from_848"], 2.264, places=3)
        self.assertAlmostEqual(values["parallax_px_at_1000mm"], 20.95, places=2)


class AggregateTables(unittest.TestCase):
    """End-to-end on four hand-made 6 x 9 maps; every expected value computed by hand."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = cls.tmp.name
        build_aggregate_dataset(root)
        cls.out = os.path.join(root, "out")
        cls.code = dp.main([root, "--out", cls.out, "--quiet", "--skip-alignment"])

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def table(self, name):
        return read_dicts(os.path.join(self.out, name))

    def test_exit_code(self):
        self.assertEqual(self.code, 0)

    def test_invalid_depth_by_folder(self):
        rows = {r["folder"]: r for r in self.table("invalid_depth_by_folder.csv")}
        self.assertEqual(list(rows), ["1", "2", "3", "all"])
        self.assertEqual(rows["1"], {
            "folder": "1", "pairs": "2", "mean_zero_pct": "2.7778", "median_zero_pct": "2.7778",
            "min_zero_pct": "0", "max_zero_pct": "5.5556", "pairs_with_65535": "0",
            "min_valid_mm": "1500", "median_of_median_mm": "2000", "max_p99_mm": "9880",
            "max_valid_mm": "12000", "pairs_with_values_ge_7000mm": "1"})
        self.assertEqual(rows["2"]["max_p99_mm"], "4040")
        self.assertEqual(rows["2"]["max_zero_pct"], "9.2593")
        self.assertEqual(rows["all"], {
            "folder": "all", "pairs": "4", "mean_zero_pct": "3.7037",
            "median_zero_pct": "2.7778", "min_zero_pct": "0", "max_zero_pct": "9.2593",
            "pairs_with_65535": "0", "min_valid_mm": "1000", "median_of_median_mm": "2000",
            "max_p99_mm": "9880", "max_valid_mm": "12000", "pairs_with_values_ge_7000mm": "1"})

    def test_depth_value_bands(self):
        rows = {(r["folder"], r["band"]): r for r in self.table("depth_value_bands_by_folder.csv")}
        def cells(folder, band):
            r = rows[(folder, band)]
            return (r["pairs"], r["maps_with_values_in_band"], r["pixels_in_band"],
                    r["min_mm_in_band"], r["max_mm_in_band"])
        self.assertEqual(cells("all", "1-2 m"), ("4", "2", "96", "1000", "1500"))
        self.assertEqual(cells("all", "2-3 m"), ("4", "2", "58", "2000", "2500"))
        self.assertEqual(cells("all", "3-4 m"), ("4", "2", "51", "3000", "3000"))
        self.assertEqual(cells("all", "5-6 m"), ("4", "1", "1", "5000", "5000"))
        self.assertEqual(cells("all", "6-7 m"), ("4", "0", "0", "", ""))
        self.assertEqual(cells("all", "7-10 m"), ("4", "1", "1", "8000", "8000"))
        self.assertEqual(cells("all", "10 m or more"), ("4", "1", "1", "12000", "12000"))
        self.assertEqual(cells("all", "7 m or more (any band)"), ("4", "1", "2", "", ""))
        self.assertEqual(cells("2", "0-1 m"), ("1", "0", "0", "", ""))

    def test_far_values_by_stratum(self):
        self.assertEqual(read_csv(os.path.join(self.out, "far_depth_values_by_stratum.csv"))[1:],
                         [["1", "b", "b", "1", "7-10 m", "1", "1", "8000", "8000"],
                          ["1", "b", "b", "1", "10 m or more", "1", "1", "12000", "12000"]])

    def test_borders_and_hole_sides(self):
        rows = {r["folder"]: r for r in self.table("invalid_depth_borders_by_folder.csv")}
        self.assertEqual((rows["2"]["zero_runs_left_of_nearer_surface"],
                          rows["2"]["zero_runs_right_of_nearer_surface"],
                          rows["2"]["pct_zero_runs_left_of_nearer_surface"]), ("2", "1", "66.6667"))
        self.assertEqual(rows["1"]["pct_zero_runs_left_of_nearer_surface"], "")
        self.assertEqual(rows["1"]["mean_zero_pct_top_band"], "16.6667")
        self.assertEqual(rows["1"]["mean_zero_pct_left_band"], "0")
        self.assertEqual(rows["all"]["zero_runs_left_of_nearer_surface"], "2")
        self.assertEqual(rows["all"]["pairs_with_full_zero_columns"], "0")

    def test_sector_tables(self):
        rows = {(r["folder"], r["distance"]): r
                for r in self.table("labelled_sector_vs_other_sectors.csv")}
        self.assertEqual((rows[("all", "all")]["pairs"], rows[("all", "all")]["pairs_side_column"],
                          rows[("all", "all")]["side_column_labelled_nearer_than_mirrored"],
                          rows[("all", "all")]["labelled_sector_nearest_of_nine"]),
                         ("4", "3", "1", "4"))
        sector = {(r["folder"], r["distance"]): r
                  for r in self.table("labelled_sector_depth_by_folder_distance.csv")}
        self.assertEqual((sector[("3", "c")]["median_sector_p10_mm"],
                          sector[("3", "c")]["nominal_mm"]), ("2000", "2000"))
        self.assertEqual(sector[("1", "a")]["median_sector_p10_mm"], "1500")

    def test_time_tables(self):
        sync = {r["folder"]: r for r in self.table("rgb_depth_zip_time_difference.csv")}
        self.assertEqual((sync["1"]["median_abs_difference_s"], sync["1"]["max_abs_difference_s"],
                          sync["1"]["pairs_with_different_zip_date"]), ("2", "4", "0"))
        self.assertEqual((sync["all"]["median_abs_difference_s"],
                          sync["all"]["max_abs_difference_s"]), ("0", "4"))
        times = read_csv(os.path.join(self.out, "zip_time_ranges.csv"))
        self.assertEqual(times[1], ["1", "a", "2021-05-20", "10:00:00", "10:30:00", "30", "4"])

    def test_counts_and_overlap(self):
        self.assertEqual(
            read_csv(os.path.join(self.out,
                                  "counts_folderperson_distance_background_zipdate.csv"))[1:],
            [["1-a", "a", "a", "2021-05-20", "1"], ["1-a", "b", "a", "2021-05-20", "1"],
             ["2-b", "a", "b", "2021-05-20", "1"], ["3-c", "c", "a", "2021-05-20", "1"]])
        overlap = read_csv(os.path.join(self.out, "name_overlap.csv"))
        self.assertEqual(overlap[-2:], [["in more than one folder", "0"], ["total", "4"]])

    def test_formats_metadata_and_upsampling(self):
        formats = self.table("formats.csv")
        self.assertEqual([(r["channel"], r["width_x_height"], r["files"]) for r in formats],
                         [("depth", "9x6", "4"), ("rgb", "9x6", "4")])
        metadata = read_csv(os.path.join(self.out, "file_metadata.csv"))[1:]
        self.assertIn(["depth", "npy_format_version", "1.0", "4"], metadata)
        self.assertIn(["rgb", "png_chunk_type", "IDAT", "4"], metadata)
        self.assertFalse([r for r in metadata if r[1] == "png_text_keyword"])
        up = {r["folder"]: r for r in self.table("upsampling_signature_by_folder.csv")}
        self.assertEqual(list(up), ["1", "2", "3", "all"])
        # folder 3 map: equal-neighbour counts per column pair 6 6 4 6 6 6 6 6 over 6 rows
        # -> phase shares 1, 1, 5/6
        self.assertEqual(up["3"]["max_col_phase_spread_p3"], "0.1667")

    def test_duplicate_content_lists_pairs_of_copies(self):
        import hashlib
        digest = hashlib.sha256(png_bytes(aggregate_rgb("a_a_1a_a_a"))).hexdigest()[:16]
        self.assertEqual(read_csv(os.path.join(self.out, "duplicate_content.csv"))[1:],
                         [[digest, "2", "1/a_a_1a_a_a_c.png;1/a_b_2b_a_b_c.png"]])

    def test_every_output_is_aggregate(self):
        for name in os.listdir(self.out):
            self.assertTrue(name.endswith(".csv"), name)
            header = read_csv(os.path.join(self.out, name))[0]
            self.assertNotIn("stem", header, name)
        self.assertFalse(os.path.exists(os.path.join(self.out, "per_pair_measurements.csv")))


class EndToEnd(unittest.TestCase):
    def run_tool(self, root, *extra):
        out = os.path.join(root, "out")
        code = dp.main([root, "--out", out, "--quiet", *extra])
        return code, out

    def test_zip_input(self):
        with tempfile.TemporaryDirectory() as root:
            build_dataset(root, LAYOUT)
            code, out = self.run_tool(root, "--skip-alignment")
            self.assertEqual(code, 0)
            archives = read_csv(os.path.join(out, "archives.csv"))
            self.assertEqual(archives[-1][-1], "8")
            self.assertEqual(archives[-1][-2], "16")
            person = read_csv(os.path.join(out, "counts_folder_person.csv"))
            self.assertEqual(person[0], ["folder\\person", "a", "b", "c", "d", "total"])
            self.assertEqual(person[-1], ["total", "4", "2", "1", "1", "8"])
            overlap = dict((r[0], r[1]) for r in read_csv(os.path.join(out, "name_overlap.csv"))[1:])
            self.assertEqual(overlap["1+3"], "1")
            self.assertEqual(read_csv(os.path.join(out, "structure_issues.csv")),
                             [["folder", "file", "issue"]])
            times = read_csv(os.path.join(out, "zip_time_ranges.csv"))
            self.assertEqual(sum(int(r[-1]) for r in times[1:]), 16)
            duplicates = read_csv(os.path.join(out, "duplicate_content.csv"))
            self.assertGreater(len(duplicates), 1)  # identical synthetic RGB frames
            splits = read_csv(os.path.join(out, "split_scenarios_letters_as_identities.csv"))
            self.assertEqual(len(splits) - 1, 36)  # 4 persons into 3 non-empty parts
            for row in splits[1:]:
                persons = row[0].split("+") + row[5].split("+") + row[10].split("+")
                self.assertEqual(sorted(persons), ["a", "b", "c", "d"])
                self.assertEqual(int(row[1]) + int(row[6]) + int(row[11]), 8)

    def test_directory_input_and_no_image_outputs(self):
        with tempfile.TemporaryDirectory() as root:
            build_dataset(root, LAYOUT, as_zip=False)
            args = ("--skip-alignment",) if not HAVE_PIL else ()
            code, out = self.run_tool(root, *args)
            self.assertEqual(code, 0)
            for name in os.listdir(out):
                self.assertTrue(name.endswith(".csv"), name)

    def test_per_pair_table_only_on_request(self):
        with tempfile.TemporaryDirectory() as root:
            build_dataset(root, LAYOUT)
            code, out = self.run_tool(root, "--skip-alignment")
            self.assertEqual(code, 0)
            self.assertFalse(os.path.exists(os.path.join(out, "per_pair_measurements.csv")))
            code, out = self.run_tool(root, "--skip-alignment", "--per-pair-table")
            self.assertEqual(code, 0)
            rows = read_csv(os.path.join(out, "per_pair_measurements.csv"))
            self.assertEqual(len(rows) - 1, 8)
            self.assertEqual(rows[0][:2], ["folder", "stem"])

    @unittest.skipUnless(HAVE_PIL, "Pillow not installed")
    def test_alignment_tables(self):
        with tempfile.TemporaryDirectory() as root:
            build_dataset(root, LAYOUT, alpha={"b_b_2b_a_a": 254})
            code, out = self.run_tool(root)
            self.assertEqual(code, 0)
            summary = read_csv(os.path.join(out, "alignment_summary.csv"))
            last = dict(zip(summary[0], summary[-1]))
            self.assertEqual(last["folder"], "all")
            self.assertEqual(last["reliable_pairs"], "8")
            self.assertEqual(last["median_dx_px"], "0")
            self.assertEqual(last["median_dy_px"], "0")
            self.assertEqual(last["pct_within_8px"], "100")
            formats = {r["channel"]: r for r in read_dicts(os.path.join(out, "formats.csv"))}
            self.assertEqual(formats["rgb"]["min_alpha"], "254")
            self.assertEqual(formats["depth"]["min_alpha"], "")

    @unittest.skipUnless(HAVE_PIL, "Pillow not installed")
    def test_rgb_depth_shape_differs(self):
        with tempfile.TemporaryDirectory() as root:
            build_dataset(root, LAYOUT,
                          extra={"2": {"c_a_3c_a_c_d.npy": npy_bytes(np.ones((10, 10), np.uint16))}})
            code, out = self.run_tool(root)
            self.assertEqual(code, 3)
            issues = read_csv(os.path.join(out, "structure_issues.csv"))[1:]
            self.assertIn(["2", "c_a_3c_a_c", "rgb_depth_shape_differs"], issues)

    @unittest.skipUnless(HAVE_PIL, "Pillow not installed")
    def test_undecodable_png_keeps_depth_record(self):
        with tempfile.TemporaryDirectory() as root:
            rgb, _ = synthetic_scene()
            good = png_bytes(rgb)
            broken = good[:41] + bytes(b ^ 0x55 for b in good[41:-12]) + good[-12:]
            build_dataset(root, LAYOUT, extra={"1": {"b_b_2b_a_a_c.png": broken}})
            code, out = self.run_tool(root)
            self.assertEqual(code, 3)
            issues = read_csv(os.path.join(out, "structure_issues.csv"))[1:]
            self.assertTrue([i for i in issues if i[1] == "b_b_2b_a_a_c.png"
                             and i[2].startswith("unreadable_png")], issues)
            depth_rows = read_dicts(os.path.join(out, "invalid_depth_by_folder.csv"))
            self.assertEqual(depth_rows[-1]["pairs"], "8")
            summary = read_dicts(os.path.join(out, "alignment_summary.csv"))
            self.assertEqual(summary[-1]["pairs"], "7")

    def test_unsupported_compression_is_reported(self):
        with tempfile.TemporaryDirectory() as root:
            build_dataset(root, LAYOUT)
            path = os.path.join(root, "2.ZIP")
            with open(path, "rb") as handle:
                data = bytearray(handle.read())
            for signature, offset in ((b"PK\x03\x04", 8), (b"PK\x01\x02", 10)):
                pos = data.find(signature)  # first member only: method 9 (Deflate64)
                data[pos + offset:pos + offset + 2] = (9).to_bytes(2, "little")
            with open(path, "wb") as handle:
                handle.write(bytes(data))
            code, out = self.run_tool(root, "--skip-alignment")
            self.assertEqual(code, 3)
            issues = read_csv(os.path.join(out, "structure_issues.csv"))[1:]
            self.assertIn(["2", "a_a_2b_a_a_c.png", "crc_error"], issues)
            self.assertIn(["2", "a_a_2b_a_a", "unreadable_pair (NotImplementedError)"], issues)

    def test_pillow_missing_is_checked_before_reading(self):
        with tempfile.TemporaryDirectory() as root:
            with mock.patch.dict(sys.modules, {"PIL": None}):
                code, out = self.run_tool(os.path.join(root, "nope"))
            self.assertEqual(code, 4)
            self.assertFalse(os.path.exists(out))

    def test_structure_issues_exit_code(self):
        with tempfile.TemporaryDirectory() as root:
            build_dataset(root, LAYOUT, extra={"2": {"x_a_1a_a_a_c.png": b"x",
                                                     "notes.txt": b"x"}})
            code, out = self.run_tool(root, "--skip-alignment")
            self.assertEqual(code, 3)
            issues = read_csv(os.path.join(out, "structure_issues.csv"))[1:]
            self.assertIn(["2", "notes.txt", "name_not_matching_scheme"], issues)
            self.assertIn(["2", "x_a_1a_a_a_c.png", "unpaired"], issues)

    def test_empty_depth_map_is_reported(self):
        with tempfile.TemporaryDirectory() as root:
            build_dataset(root, LAYOUT,
                          extra={"2": {"c_a_3c_a_c_d.npy": npy_bytes(np.zeros((0, 0), np.uint16))}})
            code, out = self.run_tool(root, "--skip-alignment")
            self.assertEqual(code, 3)
            issues = read_csv(os.path.join(out, "structure_issues.csv"))[1:]
            self.assertIn(["2", "c_a_3c_a_c_d.npy", "depth_empty"], issues)
            self.assertEqual(read_csv(os.path.join(out, "archives.csv"))[-1][-1], "7")

    def test_zip_date_columns_use_the_rgb_file(self):
        with tempfile.TemporaryDirectory() as root:
            build_dataset(root, LAYOUT)
            rgb, depth = synthetic_scene()
            write_zip(os.path.join(root, "2.ZIP"), [
                ("a_a_2b_a_a_c.png", png_bytes(rgb), (2021, 5, 27, 10, 0, 0)),
                ("a_a_2b_a_a_d.npy", npy_bytes(depth), (2021, 6, 1, 10, 0, 0))])
            code, out = self.run_tool(root, "--skip-alignment")
            self.assertEqual(code, 0)
            dates = read_csv(os.path.join(out, "counts_folder_zipdate.csv"))
            self.assertEqual(dates[0], ["folder\\date_rgb", "2021-05-20", "2021-05-27", "total"])
            self.assertEqual(dates[2], ["2", "0", "1", "1"])
            sync = read_dicts(os.path.join(out, "rgb_depth_zip_time_difference.csv"))
            self.assertEqual(sync[1]["pairs_with_different_zip_date"], "1")

    def test_archives_are_closed(self):
        created, real = [], zipfile.ZipFile

        class Tracking(real):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                created.append(self)  # keeps the object alive: no close by garbage collection

        with tempfile.TemporaryDirectory() as root:
            build_dataset(root, LAYOUT)
            with mock.patch.object(dp.zipfile, "ZipFile", Tracking):
                self.assertEqual(self.run_tool(root, "--skip-alignment")[0], 0)
                self.assertEqual(len(created), 3)
                self.assertTrue(all(z.fp is None for z in created))
                created.clear()
                os.remove(os.path.join(root, "3.ZIP"))
                self.assertEqual(self.run_tool(root, "--skip-alignment")[0], 2)
                self.assertEqual(len(created), 2)
                self.assertTrue(all(z.fp is None for z in created))

    def test_unreadable_and_malformed_members(self):
        with tempfile.TemporaryDirectory() as root:
            build_dataset(root, LAYOUT, extra={
                "1": {"b_b_2b_a_a_d.npy": b"not an npy file"},
                "3": {"d_b_2a_a_b_d.npy": npy_bytes(np.ones((2, 3, 4), np.uint16))}})
            code, out = self.run_tool(root, "--skip-alignment")
            self.assertEqual(code, 3)
            issues = read_csv(os.path.join(out, "structure_issues.csv"))[1:]
            self.assertIn(["1", "b_b_2b_a_a", "unreadable_pair (ValueError)"], issues)
            self.assertIn(["3", "d_b_2a_a_b_d.npy", "depth_not_2d_integer"], issues)
            self.assertEqual(read_csv(os.path.join(out, "archives.csv"))[-1][-1], "6")

    def test_duplicate_and_subfolder_members(self):
        with tempfile.TemporaryDirectory() as root:
            build_dataset(root, LAYOUT)
            rgb, depth = synthetic_scene()
            write_zip(os.path.join(root, "2.ZIP"), [
                ("a_a_2b_a_a_c.png", png_bytes(rgb)), ("a_a_2b_a_a_d.npy", npy_bytes(depth)),
                ("a_a_2b_a_a_d.npy", npy_bytes(depth)),
                ("sub/c_a_3c_a_c_c.png", png_bytes(rgb)), ("sub/c_a_3c_a_c_d.npy", npy_bytes(depth))])
            code, out = self.run_tool(root, "--skip-alignment")
            self.assertEqual(code, 3)
            issues = read_csv(os.path.join(out, "structure_issues.csv"))[1:]
            self.assertIn(["2", "a_a_2b_a_a_d.npy", "duplicate_member"], issues)
            self.assertIn(["2", "sub/c_a_3c_a_c_c.png", "member_in_subfolder"], issues)
            archives = {r["folder"]: r for r in read_dicts(os.path.join(out, "archives.csv"))}
            self.assertEqual(archives["2"]["members_in_subfolders"], "2")
            self.assertEqual(archives["2"]["pairs"], "2")

    def test_crc_error_is_reported(self):
        with tempfile.TemporaryDirectory() as root:
            build_dataset(root, LAYOUT)
            rgb, depth = synthetic_scene()
            path = os.path.join(root, "2.ZIP")
            write_zip(path, [("a_a_2b_a_a_c.png", png_bytes(rgb)),
                             ("a_a_2b_a_a_d.npy", npy_bytes(depth))], zipfile.ZIP_STORED)
            with open(path, "rb") as handle:
                data = bytearray(handle.read())
            data[-200] ^= 0xFF  # inside the stored .npy data, before the central directory
            with open(path, "wb") as handle:
                handle.write(bytes(data))
            code, out = self.run_tool(root, "--skip-alignment")
            self.assertEqual(code, 3)
            issues = read_csv(os.path.join(out, "structure_issues.csv"))[1:]
            self.assertIn(["2", "a_a_2b_a_a_d.npy", "crc_error"], issues)
            self.assertIn(["2", "a_a_2b_a_a", "unreadable_pair (BadZipFile)"], issues)
            archives = {r["folder"]: r for r in read_dicts(os.path.join(out, "archives.csv"))}
            self.assertEqual(archives["2"]["crc_ok"], "False")

    def test_encrypted_member_is_reported(self):
        with tempfile.TemporaryDirectory() as root:
            build_dataset(root, LAYOUT)
            path = os.path.join(root, "3.ZIP")
            with open(path, "rb") as handle:
                data = bytearray(handle.read())
            for signature, offset in ((b"PK\x03\x04", 6), (b"PK\x01\x02", 8)):
                pos = data.find(signature)  # first member only
                data[pos + offset] |= 0x1
            with open(path, "wb") as handle:
                handle.write(bytes(data))
            code, out = self.run_tool(root, "--skip-alignment")
            self.assertEqual(code, 3)
            archives = {r["folder"]: r for r in read_dicts(os.path.join(out, "archives.csv"))}
            self.assertEqual(archives["3"]["encrypted_members"], "1")
            issues = read_csv(os.path.join(out, "structure_issues.csv"))[1:]
            self.assertIn(["3", "b_c_1c_a_a_c.png", "encrypted_member"], issues)

    def test_unsafe_zip_member_is_reported(self):
        with tempfile.TemporaryDirectory() as root:
            build_dataset(root, LAYOUT, extra={"3": {"../evil_c.png": b"x"}})
            code, out = self.run_tool(root, "--skip-alignment")
            self.assertEqual(code, 3)
            issues = read_csv(os.path.join(out, "structure_issues.csv"))[1:]
            self.assertIn(["3", "../evil_c.png", "unsafe_member_name"], issues)

    def test_missing_input(self):
        with tempfile.TemporaryDirectory() as root:
            self.assertEqual(self.run_tool(os.path.join(root, "nope"), "--skip-alignment")[0], 2)
            build_dataset(root, LAYOUT)
            os.remove(os.path.join(root, "3.ZIP"))
            self.assertEqual(self.run_tool(root, "--skip-alignment")[0], 2)

    def test_bad_limit(self):
        with self.assertRaises(SystemExit) as context:
            dp.main([".", "--limit", "0"])
        self.assertEqual(context.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
