"""Unit tests for synthetic_region_m1.py.

Expected values are computed by hand (arithmetic in the comments) or in closed form, not copied from the
script's output. One test regenerates all seven tables in a temporary folder and compares them with the shipped
ones (tables/synthetic_*.csv); every rule is also tested without that comparison. Three tests compare the script's
constants with the feasibility tables and are skipped if that package is not in the parent folder.
"""

import contextlib
import csv
import io
import math
import os
import stat
import sys
import tempfile
import unittest
import warnings
from fractions import Fraction
from pathlib import Path
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import synthetic_region_m1 as srm  # noqa: E402

F = 1396.8087   # nominal colour focal length (px), c3-dpadd-feasibility/tables/nominal_geometry.csv


def run_main(*argv):
    stdout, stderr = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        code = srm.main(list(argv))
    return code, stdout.getvalue(), stderr.getvalue()


def read_table(folder, name):
    with (Path(folder) / "tables" / name).open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        return reader.fieldnames, list(reader)


def blank_map():
    return np.zeros((1080, 1920), np.uint16)


def put_rect(depth, row0, row1, col0, col1, z):
    depth[row0:row1, col0:col1] = z
    return depth


# A 150 mm x 300 mm flat "head" at 1000 mm: 150 * 1396.8087 / 1000 = 209.52 -> 210 px wide (columns 855-1064,
# centre 959.5); 300 mm -> 419 px tall, top at row 200.
HEAD = (200, 619, 855, 1065)


def head_map(z=1000):
    return put_rect(blank_map(), *HEAD, z)


class FullRunTests(unittest.TestCase):
    """One complete run in a temporary folder, shared by the tests of this class."""

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.out = Path(cls._tmp.name)
        cls.code, cls.stdout, cls.stderr = run_main("--out-dir", str(cls.out))

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_run_succeeds_and_reports(self):
        self.assertEqual(self.code, 0, self.stderr)
        self.assertEqual(self.stderr, "")
        self.assertIn("tables: 8;", self.stdout)
        self.assertEqual(sorted(p.name for p in (self.out / "tables").iterdir()), sorted(srm.TABLE_NAMES))
        for name in srm.TABLE_NAMES:
            raw = (self.out / "tables" / name).read_bytes()
            self.assertNotIn(b"\r", raw, name)
            self.assertTrue(raw.endswith(b"\n"), name)

    def test_regenerated_tables_match_shipped(self):
        for name in srm.TABLE_NAMES:
            self.assertEqual((self.out / "tables" / name).read_bytes(),
                             (HERE / "tables" / name).read_bytes(), name)

    def test_headers_and_row_counts(self):
        expected_rows = {
            "synthetic_region_scenes.csv": 3 * 3 * 9 + 8 * 3,   # 81 localisation + 8 exclusion scenes x 3
            "synthetic_region_summary.csv": 4 * 3 * 3,          # 4 bands x 3 distances x 3 types
            "synthetic_window_samples.csv": 3 * 3,              # 3 distances x 3 spacings
            "synthetic_threshold_precision.csv": 4,
            "synthetic_plane_fit.csv": 3 * 4,
            "synthetic_window_shift.csv": 3 * 4,
            "synthetic_m1_spacing.csv": 3 * 2 * 8,              # distances x surfaces x configurations
            "synthetic_degenerate_phases.csv": 3 + 2 + 3 + 7 * 2 * 2,   # regression, edge, strip, thin phases
        }
        for name, count in expected_rows.items():
            header, rows = read_table(self.out, name)
            self.assertEqual(header, srm.HEADERS[name], name)
            self.assertEqual(len(rows), count, name)

    def test_window_samples_by_hand(self):
        # Window 80 x 100 mm at the median labelled-sector depth:
        # 948 mm: 80*F/948 = 117.87 -> 118, 100*F/948 = 147.34 -> 147 px; 1338 mm: 83.52 -> 84, 104.40 -> 104;
        # 1787 mm: 62.53 -> 63, 78.16 -> 78.
        sizes = {"948": (118, 147), "1338": (84, 104), "1787": (63, 78)}
        _, rows = read_table(self.out, "synthetic_window_samples.csv")
        for row in rows:
            w, h = sizes[row["z_mm"]]
            s = int(row["spacing_px"])
            self.assertEqual((int(row["window_w_px"]), int(row["window_h_px"])), (w, h))
            n_eff = w * h / s ** 2
            self.assertAlmostEqual(float(row["n_eff"]), n_eff, delta=0.05)
            for t in (200, 400, 800):
                self.assertEqual(row[f"meets_{t}"], "yes" if n_eff >= t else "no")
        by_key = {(r["z_mm"], r["spacing_px"]): r for r in rows}
        # 63 * 78 / 16 = 307.1 < 400; 84 * 104 / 16 = 546 < 800; 63 * 78 / 9 = 546 < 800.
        self.assertEqual(by_key[("1787", "4")]["meets_400"], "no")
        self.assertEqual(by_key[("1338", "4")]["meets_800"], "no")
        self.assertEqual(by_key[("1787", "3")]["meets_800"], "no")
        self.assertEqual(by_key[("1787", "2")]["meets_800"], "yes")

    def test_threshold_precision_against_formula(self):
        _, rows = read_table(self.out, "synthetic_threshold_precision.csv")
        for row in rows:
            n = int(row["samples"])
            formula = 100 * 1.96 / math.sqrt(2 * (n - 3))   # 200: 9.87; 400: 6.96; 800: 4.91
            self.assertAlmostEqual(float(row["formula_halfwidth_pct"]), formula, delta=0.006)
            p2, p50, p97 = (float(row[k]) for k in ("m1_over_sigma_p2_5", "m1_over_sigma_p50",
                                                     "m1_over_sigma_p97_5"))
            self.assertLess(p2, p50)
            self.assertLess(p50, p97)
            empirical = float(row["empirical_halfwidth_pct"])
            if row["noise"] == "independent":
                self.assertAlmostEqual(p50, 1.0, delta=0.01)
                self.assertLess(abs(empirical / formula - 1), 0.1)
            else:
                self.assertGreater(empirical, 1.2 * formula)
                self.assertLess(int(row["equivalent_independent_samples"]), n)

    def test_plane_fit_table(self):
        _, rows = read_table(self.out, "synthetic_plane_fit.csv")
        for row in rows:
            if row["surface"].startswith("plane"):
                # 1/Z is affine in (u, v) for a plane: residual zero before rounding.
                self.assertEqual(row["m1_inverse_exact_mm"], "0.000")
                # Rounding to 1 mm: close to 1/sqrt(12) = 0.289 mm.
                self.assertGreater(float(row["m1_inverse_rounded_mm"]), 0.2)
                self.assertLess(float(row["m1_inverse_rounded_mm"]), 0.32)
                self.assertGreater(float(row["m1_z_exact_mm"]), 0.0)
        # Plane in Z on a plane of slope 1 at 948 mm: Z = Z0 / (1 - x) ~ Z0 (1 + x + x^2), x = (u - cx) / F;
        # residual of the quadratic term after a linear fit = Z0 * sd(x^2) on the sampled columns.
        wpx, _ = 118, 147
        u0 = round(960 - wpx / 2)
        x = (u0 + np.arange(0, wpx, 2) + 0.5 - 960) / F
        expected = 948 * float(np.std(x * x))
        surface = "plane tilted 45 deg about the vertical axis"
        row = next(r for r in rows if r["z_mm"] == "948" and r["surface"] == surface)
        self.assertLess(abs(float(row["m1_z_exact_mm"]) / expected - 1), 0.05)

    def test_plane_in_z_off_axis(self):
        # Plane of slope 1 seen with the window centred at column 1500: Z = Z0 / (1 - x), x = (u - 960) / F, at the
        # centres of 2 px blocks. Independent computation: least-squares fit of Z on (1, u, v) with numpy's lstsq,
        # M1 = sqrt(sum r^2 / (n - 3)) over the block centres seen by each of the 4 pixel phases (a phase starting at
        # the second pixel loses a cut last block when the window size is odd), median over the phases. Off axis
        # the curvature term is larger than on the axis.
        _, rows = read_table(self.out, "synthetic_plane_fit.csv")
        for z0 in (948, 1338, 1787):
            wpx, hpx = round(80 * F / z0), round(100 * F / z0)
            values = []
            for a in (0, 1):
                for b in (0, 1):
                    ncol, nrow = (wpx - b + 1) // 2, (hpx - a + 1) // 2
                    u = round(1500 - wpx / 2) + 2 * np.arange(ncol) + 0.5
                    uu, vv = np.meshgrid(u, 2 * np.arange(nrow) + 0.5)
                    z = (z0 / (1 - (uu - 960) / F)).ravel()
                    design = np.column_stack([np.ones(z.size), uu.ravel(), vv.ravel()])
                    r = z - design @ np.linalg.lstsq(design, z, rcond=None)[0]
                    values.append(math.sqrt(float(r @ r) / (z.size - 3)))
            expected = float(np.median(values))
            side = next(row for row in rows if row["z_mm"] == str(z0) and "column 1500" in row["surface"])
            axis = next(row for row in rows if row["z_mm"] == str(z0)
                        and row["surface"] == "plane tilted 45 deg about the vertical axis")
            self.assertLess(abs(float(side["m1_z_exact_mm"]) / expected - 1), 0.005, z0)
            self.assertGreater(float(side["m1_z_exact_mm"]), 3 * float(axis["m1_z_exact_mm"]))
            self.assertEqual(side["m1_inverse_exact_mm"], "0.000")

    def test_all_pixels_staircase_closed_form(self):
        # A block holds the depth of its centre; on all pixels the residual adds the plane's change inside the block:
        # per axis, offsets uniform over s pixel positions have variance (s^2 - 1) / 12, so for a plane tilted about
        # the vertical axis with slope a, M1 = (a * Z / F) * sqrt((s^2 - 1) / 12) on the optical axis.
        _, rows = read_table(self.out, "synthetic_plane_fit.csv")
        for row in rows:
            if row["surface"].startswith("plane tilted") and "column 1500" not in row["surface"]:
                slope = 0.5 if "27 deg" in row["surface"] else 1.0
                grad = slope * float(row["z_mm"]) / F
                for s in (2, 4):
                    expected = grad * math.sqrt((s * s - 1) / 12)
                    got = float(row[f"m1_all_pixels_{s}px_exact_mm"])
                    self.assertLess(abs(got / expected - 1), 0.03, (row["surface"], s))

    def test_window_shift_raises_face_m1(self):
        _, rows = read_table(self.out, "synthetic_window_shift.csv")
        _, fits = read_table(self.out, "synthetic_plane_fit.csv")
        for d in ("948", "1338", "1787"):
            shift = {int(r["shift_down_mm"]): float(r["m1_rounded_mm"]) for r in rows if r["z_mm"] == d}
            face = next(r for r in fits if r["z_mm"] == d and r["surface"] == "synthetic face")
            self.assertEqual(shift[0], float(face["m1_inverse_rounded_mm"]))   # same window, same map
            self.assertGreater(shift[10], shift[0])
            self.assertGreater(shift[20] / shift[0], 1.05)

    def test_m1_spacing_ratios(self):
        _, rows = read_table(self.out, "synthetic_m1_spacing.csv")
        for row in rows:
            self.assertLessEqual(float(row["m1_p2_5_mm"]), float(row["m1_median_mm"]))
            self.assertLessEqual(float(row["m1_median_mm"]), float(row["m1_p97_5_mm"]))
            ratio = float(row["ratio_to_2px_native"])
            config = row["configuration"]
            if row["surface"] == "sheet":
                sigma = float(row["noise_sd_mm"])
                if config.startswith("4 px as mean"):
                    # Averaging 4 independent samples halves the noise; rounding adds 1/12 mm^2 before and after.
                    expected = math.sqrt((sigma ** 2 / 4 + 1 / 12) / (sigma ** 2 + 1 / 12))
                    self.assertAlmostEqual(ratio, expected, delta=0.03)
                else:
                    self.assertAlmostEqual(ratio, 1.0, delta=0.02)
            elif not config.startswith("4 px as mean"):
                self.assertAlmostEqual(ratio, 1.0, delta=0.02)
            else:
                self.assertLess(ratio, 1.0)

    def test_bona_fide_vertical_error_follows_missing_hair(self):
        _, rows = read_table(self.out, "synthetic_region_scenes.csv")
        bona = [r for r in rows if r["group"] == "localisation" and r["presentation"] == "bona fide"]
        self.assertEqual(len(bona), 27)
        for r in bona:
            self.assertLessEqual(abs(float(r["centre_error_y_mm"]) - float(r["hair_missing_mm"])), 2.5, r)
        self.assertGreater(max(float(r["hair_missing_mm"]) for r in bona), 30.0)

    def test_band_100_misplaces_photo_windows(self):
        _, rows = read_table(self.out, "synthetic_region_summary.csv")
        by_key = {(r["band_mm"], r["distance_m"], r["presentation"]): r for r in rows}
        self.assertGreater(float(by_key[("100", "2", "printed photo")]["max_abs_error_y_mm"]), 50.0)
        for band in ("150", "300"):
            for key, row in by_key.items():
                if key[0] == band:
                    ref = by_key[("200", key[1], key[2])]
                    self.assertEqual(row["max_abs_error_y_mm"], ref["max_abs_error_y_mm"])

    def test_degenerate_phase_table(self):
        _, rows = read_table(self.out, "synthetic_degenerate_phases.csv")
        by_group = {}
        for row in rows:
            by_group.setdefault(row["group"], []).append(row)
        self.assertEqual([(r["k"], r["phases_used"], r["m1_mm"]) for r in by_group["regression"]],
                         [("2", "3", "0.000"), ("4", "15", "0.000"), ("4", "15", "0.000")])
        self.assertEqual([r["phases_used"] for r in by_group["spread edge"]], ["1", "0"])
        self.assertEqual(by_group["spread edge"][0]["spread_ratio_min"], "0.001029")
        # The strip windows keep a defined M1 (ratio between 0.001 and 0.01), equal to the scenes table.
        _, scenes = read_table(self.out, "synthetic_region_scenes.csv")
        strip_scenes = [r for r in scenes if r["scene"].startswith("missing")]
        self.assertEqual([r["m1_mm"] for r in by_group["strip"]], [r["m1_mm"] for r in strip_scenes])
        for r in by_group["strip"]:
            self.assertTrue(0.001 <= float(r["spread_ratio_min"]) < 0.01)
        thin = {r["case"]: r for r in by_group["thin phases"]}
        for k, total in ((2, 4), (4, 16)):
            for thinned in range(1, total):
                key = f"{thinned} of {total} phases with 4 samples, rule"
                if key in thin:
                    defined = int(thin[key]["windows_m1_defined"])
                    self.assertEqual(defined, 200 if total - thinned >= total / 2 else 0, key)
        # Without the minimum, half or more thin phases widen the range; with the rule they do not.
        wide = thin["2 of 4 phases with 4 samples, no minimum"]
        narrow = thin["2 of 4 phases with 4 samples, rule"]
        self.assertGreater(float(wide["m1_over_sigma_p97_5"]) - float(wide["m1_over_sigma_p2_5"]),
                           3 * (float(narrow["m1_over_sigma_p97_5"]) - float(narrow["m1_over_sigma_p2_5"])))
        for row in by_group["thin phases"]:
            if row["windows_m1_defined"] != "0":
                self.assertLess(abs(float(row["m1_over_sigma_p50"]) - 1), 0.3, row["case"])

    def test_region_scenes_decisions(self):
        _, rows = read_table(self.out, "synthetic_region_scenes.csv")
        for row in rows:
            if row["group"] == "localisation":
                self.assertEqual(row["decision_t400"], "included", row)
                self.assertEqual(float(row["window_on_target_pct"]), 100.0)
                limit = 40.0 + 2.0 if row["presentation"] == "bona fide" else 2.0
                self.assertLessEqual(abs(float(row["centre_error_y_mm"])), limit)
                self.assertLessEqual(abs(float(row["centre_error_x_mm"])), 2.0)
            else:
                self.assertEqual(row["decision_t400"], row["expected"], row)
        reasons = {r["expected"] for r in rows if r["group"] == "exclusion"}
        self.assertEqual(reasons, {"depth_out_of_range", "no_component", "ambiguous", "head_cut_by_frame",
                                   "implausible_width", "two_surfaces", "too_few_samples"})


class ArgumentAndOutputTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_invalid_argument(self):
        code, _, _ = run_main("--no-such-option")
        self.assertEqual(code, 2)

    def test_help(self):
        code, out, _ = run_main("--help")
        self.assertEqual(code, 0)
        self.assertIn("--out-dir", out)

    def test_missing_output_folder(self):
        code, _, err = run_main("--out-dir", str(self.root / "missing"))
        self.assertEqual(code, 2)
        self.assertIn("output folder not found", err)

    def test_output_folder_is_a_file(self):
        target = self.root / "file"
        target.write_text("x")
        code, _, err = run_main("--out-dir", str(target))
        self.assertEqual(code, 2)
        self.assertIn("output folder not found", err)

    def test_tables_path_is_a_file(self):
        (self.root / "tables").write_text("x")
        code, _, err = run_main("--out-dir", str(self.root))
        self.assertEqual(code, 2)
        self.assertIn("not writable", err)

    @unittest.skipIf(os.name == "nt" or (hasattr(os, "geteuid") and os.geteuid() == 0),
                     "permissions not enforced")
    def test_read_only_tables_folder(self):
        tables = self.root / "tables"
        tables.mkdir()
        tables.chmod(0o500)
        try:
            code, _, err = run_main("--out-dir", str(self.root))
        finally:
            tables.chmod(0o700)
        self.assertEqual(code, 2)
        self.assertIn("not writable", err)

    @unittest.skipIf(hasattr(os, "geteuid") and os.geteuid() == 0, "permissions not enforced for root")
    def test_read_only_output_table(self):
        tables = self.root / "tables"
        tables.mkdir()
        target = tables / "synthetic_plane_fit.csv"
        target.write_text("old\n")
        target.chmod(0o444)
        try:
            with mock.patch.object(srm, "build_tables", side_effect=AssertionError("must not compute")):
                code, _, err = run_main("--out-dir", str(self.root))
        finally:
            target.chmod(0o644)
        self.assertEqual(code, 2)
        self.assertIn("not a writable regular file: tables/synthetic_plane_fit.csv", err)
        self.assertEqual(target.read_text(), "old\n")
        self.assertEqual(sorted(p.name for p in tables.iterdir()), ["synthetic_plane_fit.csv"])

    def test_symbolic_link_in_place_of_a_table(self):
        tables = self.root / "tables"
        tables.mkdir()
        elsewhere = self.root / "elsewhere.csv"
        elsewhere.write_text("old\n")
        try:
            os.symlink(elsewhere, tables / "synthetic_window_shift.csv")
        except (OSError, NotImplementedError):
            self.skipTest("symbolic links not permitted here")
        with mock.patch.object(srm, "build_tables", side_effect=AssertionError("must not compute")):
            code, _, err = run_main("--out-dir", str(self.root))
        self.assertEqual(code, 2)
        self.assertIn("not a writable regular file: tables/synthetic_window_shift.csv", err)
        self.assertEqual(elsewhere.read_text(), "old\n")

    @unittest.skipIf(os.name == "nt", "POSIX permission bits only")
    def test_tables_have_the_permissions_of_a_new_file(self):
        fake = {name: [["1"]] for name in srm.TABLE_NAMES}
        with mock.patch.object(srm, "build_tables", return_value=fake):
            code, _, _ = run_main("--out-dir", str(self.root))
        self.assertEqual(code, 0)
        reference = self.root / "tables" / "reference"
        with open(reference, "w", encoding="utf-8"):
            pass
        expected = stat.S_IMODE(reference.stat().st_mode)
        reference.unlink()
        for name in srm.TABLE_NAMES:
            self.assertEqual(stat.S_IMODE((self.root / "tables" / name).stat().st_mode), expected, name)
        self.assertEqual(sorted(p.name for p in (self.root / "tables").iterdir()), sorted(srm.TABLE_NAMES))

    def test_folder_in_place_of_a_table(self):
        tables = self.root / "tables"
        (tables / "synthetic_m1_spacing.csv").mkdir(parents=True)
        code, _, err = run_main("--out-dir", str(self.root))
        self.assertEqual(code, 2)
        self.assertIn("not a writable regular file: tables/synthetic_m1_spacing.csv", err)

    def test_failure_while_writing_leaves_old_tables(self):
        tables = self.root / "tables"
        tables.mkdir()
        for name in srm.TABLE_NAMES:
            (tables / name).write_text("old\n")
        fake = {name: [["1"]] for name in srm.TABLE_NAMES}
        original = srm.write_csv
        calls = []

        def failing(handle, header, rows):
            calls.append(1)
            if len(calls) == 4:
                raise OSError("disk full")
            original(handle, header, rows)

        with mock.patch.object(srm, "build_tables", return_value=fake), \
                mock.patch.object(srm, "write_csv", side_effect=failing):
            code, _, err = run_main("--out-dir", str(self.root))
        self.assertEqual(code, 1)
        self.assertIn("disk full", err)
        self.assertEqual(sorted(p.name for p in tables.iterdir()), sorted(srm.TABLE_NAMES))
        for name in srm.TABLE_NAMES:
            self.assertEqual((tables / name).read_text(), "old\n")

    def test_rounding_error_exit_code_and_nothing_written(self):
        with mock.patch.object(srm, "build_tables", side_effect=srm.RoundingError("too close")):
            code, _, err = run_main("--out-dir", str(self.root))
        self.assertEqual(code, 3)
        self.assertIn("too close", err)
        self.assertEqual(sorted(p.name for p in (self.root / "tables").iterdir()), [])

    def test_unexpected_error_exit_code(self):
        with mock.patch.object(srm, "build_tables", side_effect=RuntimeError("boom")):
            code, _, err = run_main("--out-dir", str(self.root))
        self.assertEqual(code, 1)
        self.assertIn("RuntimeError: boom", err)


class NumberTests(unittest.TestCase):
    def test_fmt_rounds_and_avoids_negative_zero(self):
        self.assertEqual(srm.fmt(1.23449, 3), "1.234")
        self.assertEqual(srm.fmt(1.2346, 3), "1.235")
        self.assertEqual(srm.fmt(-0.0001, 3), "0.000")
        self.assertEqual(srm.fmt(4336.5, 1), "4336.5")

    def test_fmt_refuses_boundaries_and_non_finite(self):
        for value, decimals in ((2.5, 0), (0.1255, 3), (1.05, 1)):
            with self.assertRaises(srm.RoundingError):
                srm.fmt(value, decimals)
        with self.assertRaises(srm.RoundingError):
            srm.fmt(float("nan"), 2)

    def test_random_streams(self):
        a = srm.uniform(srm.generator(7), (1000,))
        b = srm.uniform(srm.generator(7), (1000,))
        c = srm.uniform(srm.generator(8), (1000,))
        self.assertTrue(np.array_equal(a, b))
        self.assertFalse(np.array_equal(a, c))
        self.assertTrue(((a >= 0) & (a < 1)).all())
        z = srm.normal(srm.generator(9), (200000,))
        self.assertLess(abs(z.mean()), 0.01)
        self.assertLess(abs(z.var() - 1.0), 0.01)
        self.assertLessEqual(np.abs(z).max(), 6.0)

    def test_ci_halfwidth(self):
        self.assertAlmostEqual(srm.ci_halfwidth(400), 1.96 / math.sqrt(794), places=12)


class FitTests(unittest.TestCase):
    def grid(self, w=40, h=30):
        rows, cols = np.meshgrid(np.arange(h, dtype=float), np.arange(w, dtype=float), indexing="ij")
        return cols.ravel() + 700.0, rows.ravel() + 400.0

    def test_affine_fit_matches_least_squares(self):
        u, v = self.grid()
        y = np.random.default_rng(1).normal(size=u.size) + 0.3 * u - 0.2 * v
        design = np.column_stack([np.ones_like(u), u, v])
        coef = np.linalg.lstsq(design, y, rcond=None)[0]
        self.assertTrue(np.allclose(srm.affine_fit(u, v, y), design @ coef, atol=1e-9))

    def test_inverse_depth_fit_is_exact_on_tilted_plane(self):
        u, v = self.grid()
        x, y = (u - 960) / F, (v - 540) / F
        z = 1000.0 / (1.0 - 0.8 * x - 0.3 * y)       # perspective view of a tilted plane
        self.assertLess(np.abs(srm.plane_residual(u, v, z, "inverse")).max(), 1e-9)
        self.assertLess(np.abs(srm.plane_residual(u, v, z, "refined")).max(), 1e-9)
        self.assertGreater(np.abs(srm.plane_residual(u, v, z, "z")).max(), 1e-3)

    def test_m1_degrees_of_freedom(self):
        # A checkerboard of +-e on an even grid is orthogonal to 1, u and v, so a plane fit in Z leaves it
        # unchanged: M1 = e * sqrt(n / (n - 3)), n = 1200.
        u, v = self.grid()
        sign = np.where(((u - 700) + (v - 400)) % 2 == 0, 1.0, -1.0)
        e = 0.7
        z = 1500.0 + 0.1 * u + e * sign
        n = u.size
        self.assertAlmostEqual(float(srm.m1_from_samples(u, v, z, "z")), e * math.sqrt(n / (n - 3)), places=9)
        self.assertAlmostEqual(float(srm.m1_from_samples(u, v, z, "inverse")), e * math.sqrt(n / (n - 3)),
                               places=4)

    def test_rounding_floor_on_tilted_plane(self):
        u, v = self.grid(120, 120)
        z = np.rint(1000.0 / (1.0 - 0.5 * (u - 960) / F))
        m1 = float(srm.m1_from_samples(u, v, z))
        self.assertGreater(m1, 0.2)
        self.assertLess(m1, 0.35)

    def test_pixels_and_samples_agree(self):
        # Samples on a 4 px grid replicated into 4 x 4 blocks: stride 4 recovers the samples exactly (constant
        # offset of the coordinates), and all pixels with n_eff = pixels / 16 agree within 1 %.
        s = 4
        gh, gw = 30, 25
        noise = np.random.default_rng(3).normal(size=(gh, gw))
        rows, cols = np.meshgrid(np.arange(gh) * s + 1.5, np.arange(gw) * s + 1.5, indexing="ij")
        z = 1200.0 + 0.2 * cols + 2.0 * noise
        full = np.repeat(np.repeat(z, s, axis=0), s, axis=1)[None]
        m1_samples = float(srm.m1_from_samples(cols.ravel(), rows.ravel(), z.ravel()))
        m1_stride, count = srm.m1_strided(full, s)
        self.assertEqual(count, gh * gw)
        self.assertAlmostEqual(float(m1_stride[0]), m1_samples, places=9)
        self.assertLess(abs(float(srm.m1_pixels(full, s)[0]) / m1_samples - 1), 0.01)

    def test_m1_pixels_count_correction(self):
        # Checkerboard of +-e per 2 px block on a 10 x 10 sample grid, replicated to pixels: a plane fitted in Z
        # leaves +-e on every pixel, and M1 = e * sqrt(n / (n - 3)) with n = pixels / 4 = 100.
        e = 0.8
        ii, jj = np.meshgrid(np.arange(10), np.arange(10), indexing="ij")
        samples = 1000.0 + np.where((ii + jj) % 2 == 0, e, -e)
        full = np.repeat(np.repeat(samples, 2, axis=0), 2, axis=1)[None]
        self.assertAlmostEqual(float(srm.m1_pixels(full, 2, "z")[0]), e * math.sqrt(100 / 97), places=9)

    def test_m1_window_ignores_masked_pixels(self):
        win = np.full((40, 40), 1000, np.uint16)
        mask = np.ones((40, 40), bool)
        win[:5, :5] = 1300
        mask[:5, :5] = False
        self.assertEqual(srm.m1_window(win, mask, 2)[:3], (0.0, 0.0, 4))

    def test_m1_window_is_median_over_phases(self):
        # Only phase (0, 0) carries a checkerboard of +-3 mm (in its own sample grid): its M1 is positive, the other
        # three phases are flat (M1 = 0). Median over the four phases = 0; a mean would give a quarter of it.
        win = np.full((40, 40), 1000.0)
        sub = win[0::2, 0::2]
        ii, jj = np.meshgrid(np.arange(20), np.arange(20), indexing="ij")
        sub += np.where((ii + jj) % 2 == 0, 3.0, -3.0)
        win[0::2, 0::2] = sub
        mask = np.ones((40, 40), bool)
        m1, iqr, _, _ = srm.m1_window(win, mask, 2)
        self.assertEqual(m1, 0.0)
        self.assertEqual(iqr, 0.0)
        # Three phases with the checkerboard: median = their value; IQR of +-3 mm residuals = 6 mm.
        for a, b in ((0, 1), (1, 0)):
            win[a::2, b::2] = sub
        m1, iqr, _, _ = srm.m1_window(win, mask, 2)
        self.assertAlmostEqual(m1, 3.0 * math.sqrt(400 / 397), places=3)
        self.assertAlmostEqual(iqr, 6.0, places=3)

    def test_m1_window_iqr_uses_quartiles(self):
        # One phase (stride 1), plane fitted in Z, residuals not symmetric: values (7 i + 3 j) mod 10 mm on a 20 x 20
        # window. Expected values come from an independent least-squares fit (numpy lstsq) and numpy percentiles;
        # the 20th/80th percentiles differ from the quartiles by more than 0.2 mm, so the test fixes 25/75.
        i, j = np.meshgrid(np.arange(20), np.arange(20), indexing="ij")
        win = 1000.0 + (7 * i + 3 * j) % 10
        design = np.column_stack([np.ones(400), j.ravel(), i.ravel()])
        z = win.ravel()
        r = z - design @ np.linalg.lstsq(design, z, rcond=None)[0]
        q1, q3 = np.percentile(r, [25, 75])
        p20, p80 = np.percentile(r, [20, 80])
        self.assertGreater(abs((p80 - p20) - (q3 - q1)), 0.2)
        m1, iqr, used, _ = srm.m1_window(win, np.ones((20, 20), bool), 1, "z")
        self.assertEqual(used, 1)
        self.assertAlmostEqual(iqr, q3 - q1, places=6)
        self.assertAlmostEqual(m1, math.sqrt(float(r @ r) / 397), places=6)

    def test_phase_minimum_samples(self):
        # 6 x 6 window at stride 2: 9 samples per phase. With the minimum of 4 every phase is used; with the rule's
        # minimum of 50 none is, and M1 is not defined. 14 x 16 window: 7 x 8 = 56 samples per phase (>= 50), used;
        # 14 x 14: 49 samples per phase (< 50), not used.
        win = np.full((6, 6), 1000.0)
        for a, b in ((0, 0), (1, 1), (0, 1)):
            win[a::2, b::2] += np.array([[1, -1, 1], [-1, 1, -1], [1, -1, 1]], float)
        m1, _, used, _ = srm.m1_window(win, np.ones((6, 6), bool), 2, min_samples=4)
        self.assertEqual(used, 4)
        self.assertGreater(m1, 0.5)
        m1, iqr, used, spread = srm.m1_window(win, np.ones((6, 6), bool), 2)
        self.assertEqual(used, 0)
        self.assertTrue(math.isnan(m1) and math.isnan(iqr) and math.isnan(spread))
        self.assertEqual(srm.m1_window(np.full((14, 16), 1000.0), np.ones((14, 16), bool), 2)[2], 4)
        self.assertEqual(srm.m1_window(np.full((14, 14), 1000.0), np.ones((14, 14), bool), 2)[2], 0)
        # Exactly 50 samples per phase (10 x 5): used.
        self.assertEqual(srm.m1_window(np.full((20, 10), 1000.0), np.ones((20, 10), bool), 2)[2], 4)

    def test_phase_fraction(self):
        # At least ceil(k^2 / 2) phases: 2 of 4 at k = 2, 5 of 9 at k = 3, 8 of 16 at k = 4.
        for k, needed in ((2, 2), (3, 5), (4, 8)):
            size = 20 * k
            win = np.full((size, size), 1000.0)
            for kept in (needed - 1, needed):
                mask = np.zeros((size, size), bool)
                for index in range(kept):
                    a, b = divmod(index, k)
                    mask[a::k, b::k] = True
                m1, _, used, _ = srm.m1_window(win, mask, k)
                self.assertEqual(used, kept)
                self.assertEqual(math.isfinite(m1), kept >= needed, (k, kept))

    def test_regression_case_of_the_supervisor(self):
        # Constant 1000 mm, 128 x 128; phase (0, 0) keeps only row 0 (64 or 32 samples on one line): not used, the
        # other phases give M1 = IQR = 0 exactly. The previous version returned (nan, nan).
        for k, used in ((2, 3), (4, 15)):
            win = np.full((128, 128), 1000.0)
            mask = srm.supervisor_mask(k)
            self.assertEqual(int(mask[::k, ::k].sum()), 128 // k)
            self.assertEqual(srm.m1_window(win, mask, k), (0.0, 0.0, used, 1.0))
            # At k = 4 the line has 32 samples and the minimum of 50 removes it; at k = 2 (64) the spread ratio does.
            # The line alone (only phase (0, 0) present): no phase used, M1 not defined.
            alone = np.zeros_like(mask)
            alone[0, ::k] = True
            m1, iqr, n_used, _ = srm.m1_window(win, alone, k, min_samples=4, min_fraction=0.0)
            self.assertEqual(n_used, 0)
            self.assertTrue(math.isnan(m1) and math.isnan(iqr))

    def test_regression_case_256_spread_decides(self):
        # 256 x 256 at k = 4: the phase on row 0 has 64 samples (above 50), so here the spread ratio removes it.
        mask = srm.supervisor_mask(4, 256)
        self.assertEqual(int(mask[::4, ::4].sum()), 64)
        self.assertEqual(srm.m1_window(np.full((256, 256), 1000.0), mask, 4), (0.0, 0.0, 15, 1.0))
        self.assertEqual(srm.phase_spread(np.arange(0.0, 256, 4), np.zeros(64)), 0.0)
        # With the minimum lowered to 32 the 128 x 128 case is decided by the spread ratio as well: same result.
        mask128 = srm.supervisor_mask(4)
        self.assertEqual(srm.m1_window(np.full((128, 128), 1000.0), mask128, 4, min_samples=32), (0.0, 0.0, 15, 1.0))

    def test_overflowing_phase_is_not_used(self):
        # Depth above 65535 mm is refused at the input, so an overflowing phase is forced here: the first phase's
        # residuals are 1e200 (r^2 overflows). That phase is not used (3 of 4); the median comes from the others, 0.
        real = srm.plane_residual
        calls = []

        def fake(u, v, z, fit="inverse"):
            calls.append(1)
            r = real(u, v, z, fit)
            return r + 1e200 if len(calls) == 1 else r

        with mock.patch.object(srm, "plane_residual", side_effect=fake), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m1, iqr, used, _ = srm.m1_window(np.full((40, 40), 1000.0), np.ones((40, 40), bool), 2)
        self.assertEqual((m1, iqr, used), (0.0, 0.0, 3))

    def test_mask_all_false(self):
        m1, iqr, used, spread = srm.m1_window(np.full((20, 20), 1000.0), np.zeros((20, 20), bool), 2)
        self.assertEqual(used, 0)
        self.assertTrue(all(math.isnan(x) for x in (m1, iqr, spread)))

    def test_invalid_depth_inside_the_mask(self):
        # 65535 mm, the largest uint16 value, is still valid depth.
        self.assertEqual(srm.m1_window(np.full((20, 20), 65535.0), np.ones((20, 20), bool), 2, "z")[2], 4)
        for bad in (0.0, -5.0, float("nan"), float("inf"), 65536.0, 1.0e160):
            win = np.full((20, 20), 1000.0)
            win[3, 3] = bad
            with self.assertRaises(ValueError):
                srm.m1_window(win, np.ones((20, 20), bool), 2)
            if bad > 65535:
                continue    # plane_residual itself accepts any finite positive depth
            with self.assertRaises(ValueError):
                srm.plane_residual(np.arange(4.0), np.array([0.0, 1, 0, 1]), np.array([1000.0, bad, 1000, 1000]))
        win = np.full((20, 20), 1000.0)
        win[3, 3] = 0.0
        mask = np.ones((20, 20), bool)
        mask[3, 3] = False
        self.assertEqual(srm.m1_window(win, mask, 1, min_samples=4)[:3], (0.0, 0.0, 1))

    def test_reweighting_needs_a_positive_first_fit(self):
        # 'refined' reweights by the first Z_hat: if the first fit gives a non-positive 1/Z, the weights would come
        # from an invalid Z_hat, so it stops there, even if the reweighted fit happened to be positive.
        u, v = np.array([0.0, 1, 0, 1, 2]), np.array([0.0, 0, 1, 1, 2])
        z = np.full(5, 1000.0)
        calls = []

        def fake(u_, v_, y, w=None):
            calls.append(w is None)
            return np.array([1.0, 1, 1, 1, -1.0]) if w is None else np.full(5, 1.0)

        with mock.patch.object(srm, "affine_fit", side_effect=fake):
            with self.assertRaises(srm.DegenerateFitError):
                srm.plane_residual(u, v, z, "refined")
        self.assertEqual(calls, [True])

    def test_invalid_depth_in_a_phase_too_small_to_be_used(self):
        # 6 x 6 window at stride 2 (9 samples per phase, below 50): an invalid depth inside the mask is still an
        # input error, whether or not its phase would be used.
        win = np.full((6, 6), 1000.0)
        win[1, 1] = 0.0
        with self.assertRaises(ValueError):
            srm.m1_window(win, np.ones((6, 6), bool), 2)

    def test_smallest_spread_among_used_phases(self):
        # 40 x 40 window at stride 2: phase (0, 0) loses its last 14 rows (6 x 20 samples left, ratio
        # (6^2 - 1) / (20^2 - 1)); the other phases keep 20 x 20 (ratio 1). Reported: the smallest, 35 / 399.
        win = np.full((40, 40), 1000.0)
        mask = np.ones((40, 40), bool)
        mask[12::2, 0::2] = False
        m1, _, used, spread = srm.m1_window(win, mask, 2)
        self.assertEqual(used, 4)
        self.assertAlmostEqual(spread, 35 / 399, places=12)

    def test_fitted_inverse_depth_not_positive(self):
        # One sample at 1 mm (1/Z = 10^6 / 1) and nine at 65,535 mm on two rows: the plane in 1/Z, pulled by the
        # first sample, falls below zero at the far end, so Z_hat would be negative: DegenerateFitError, never a
        # negative or infinite Z_hat. The plane in Z has no such step.
        u = np.arange(10.0)
        v = np.array([0.0, 1] * 5)
        z = np.array([1.0] + [65535.0] * 9)
        q = 1.0e6 / z
        design = np.column_stack([np.ones(10), u, v])
        self.assertLess(float((design @ np.linalg.lstsq(design, q, rcond=None)[0]).min()), 0.0)
        with self.assertRaises(srm.DegenerateFitError):
            srm.plane_residual(u, v, z)
        with self.assertRaises(srm.DegenerateFitError):
            srm.plane_residual(u, v, z, "refined")
        self.assertTrue(np.all(np.isfinite(srm.plane_residual(u, v, z, "z"))))


class DegenerateFitTests(unittest.TestCase):
    def test_lines_and_coincident_points(self):
        n = np.arange(10.0)
        y = 1000.0 + n
        cases = {
            "horizontal": (n, np.zeros(10)),
            "vertical": (np.zeros(10), n),
            "diagonal": (n, n),
            "diagonal 3:7": (3 * n, 7 * n + 2),
            "coincident": (np.full(10, 4.0), np.full(10, 9.0)),
            "one point": (n[:1], n[:1]),
            "two points": (n[:2], n[1:3]),
        }
        for name, (u, v) in cases.items():
            with self.assertRaises(srm.DegenerateFitError, msg=name):
                srm.affine_fit(u, v, y[: u.size])
            self.assertEqual(srm.phase_spread(u, v), 0.0, name)

    def test_spread_ratio_closed_form_and_edge(self):
        # R x C samples at stride 1: variances (R^2 - 1) / 12 and (C^2 - 1) / 12, no covariance, ratio
        # (R^2 - 1) / (C^2 - 1). R = 2: C = 54 gives 3 / 2915 = 0.001029 >= 0.001, C = 55 gives 3 / 3024 = 0.000992.
        for cols, used in ((54, 1), (55, 0)):
            ii, jj = np.meshgrid(np.arange(2), np.arange(cols), indexing="ij")
            ratio = srm.phase_spread(jj.ravel() + 0.0, ii.ravel() + 0.0)
            self.assertAlmostEqual(ratio, 3 / (cols * cols - 1), places=12)
            self.assertEqual(srm.m1_window(1000.0 + (ii + jj) % 2, np.ones((2, cols), bool), 1)[2], used)
        # Exact tie: 8 x 251 gives (64 - 1) / (251^2 - 1) = 63 / 63000 = 0.001, computed exactly; a tie is used.
        ii, jj = np.meshgrid(np.arange(8), np.arange(251), indexing="ij")
        self.assertEqual(srm.phase_spread(jj.ravel() + 0.0, ii.ravel() + 0.0), 0.001)
        self.assertEqual(srm.m1_window(1000.0 + (ii + jj) % 2, np.ones((8, 251), bool), 1)[2], 1)
        self.assertAlmostEqual(srm.phase_spread(np.array([0.0, 1, 0, 1]), np.array([0.0, 0, 1, 1])), 1.0, places=15)
        # Rotation does not change it: the same rectangle tilted by a 3-4-5 rotation.
        ii, jj = np.meshgrid(np.arange(2.0), np.arange(54.0), indexing="ij")
        u, v = 0.8 * jj - 0.6 * ii, 0.6 * jj + 0.8 * ii
        self.assertAlmostEqual(srm.phase_spread(u.ravel(), v.ravel()), 3 / 2915, places=10)

    def test_too_few_samples_for_m1(self):
        u, v = np.array([0.0, 1, 0]), np.array([0.0, 0, 1])
        with self.assertRaises(srm.DegenerateFitError):
            srm.m1_from_samples(u, v, np.array([1000.0, 1001, 1002]))
        u4, v4 = np.array([0.0, 1, 0, 1]), np.array([0.0, 0, 1, 1])
        # Four corners, values 0, 0, 0, 4 above 1000: the plane leaves +-1 at every corner, M1 = sqrt(4 / 1) = 2.
        self.assertAlmostEqual(float(srm.m1_from_samples(u4, v4, np.array([1000.0, 1000, 1000, 1004]), "z")), 2.0)
        with self.assertRaises(srm.DegenerateFitError):
            srm.m1_pixels(np.full((1, 3, 2), 1000.0), 2)       # 6 pixels / 4 = 1.5 samples
        with self.assertRaises(srm.DegenerateFitError):
            srm.m1_pixels(np.full((1, 4, 3), 1000.0), 2)       # 12 pixels / 4 = 3 samples: n - 3 = 0
        with self.assertRaises(ValueError):
            srm.ci_halfwidth(3)
        self.assertAlmostEqual(srm.ci_halfwidth(4), 1.96 / math.sqrt(2.0))

    def test_zero_weight_and_vectorised_fit(self):
        u, v = np.array([0.0, 1, 0, 1]), np.array([0.0, 0, 1, 1])
        # Checked before any division: no 0/0 warning, an explicit error naming the cause.
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            with self.assertRaisesRegex(srm.DegenerateFitError, "total weight"):
                srm.affine_fit(u, v, np.full(4, 1000.0), np.zeros(4))
        # Two maps fitted together: if one is degenerate (weights on a line), the whole call raises, no NaN row.
        y = np.full((2, 4), 1000.0)
        w = np.array([[1.0, 1, 1, 1], [1.0, 1, 0, 0]])
        with self.assertRaises(srm.DegenerateFitError):
            srm.affine_fit(u, v, y, w)
        self.assertTrue(np.all(srm.affine_fit(u, v, y) == 1000.0))

    def test_negative_weights_and_overflow(self):
        u, v = np.array([0.0, 1, 0, 1, 2]), np.array([0.0, 0, 1, 1, 2])
        y = np.arange(1.0, 6.0)
        for bad in (np.array([1.0, 1, 1, 1, -0.5]), np.array([1.0, 1, 1, 1, np.nan])):
            with self.assertRaisesRegex(ValueError, "non-negative"):
                srm.affine_fit(u, v, y, bad)
        # Overflow is reported as overflow, not as samples on a line.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for args in ((u * 1e160, v * 1e160, y), (u, v, y, np.array([1.0, 1, 1, 1, np.inf])),
                         (u, v, y, np.full(5, 1e308))):    # total weight 5e308 overflows
                with self.assertRaisesRegex(srm.DegenerateFitError, "non-finite sums"):
                    srm.affine_fit(*args)
            with self.assertRaisesRegex(srm.DegenerateFitError, r"non-finite sums \(NaN"):
                srm.affine_fit(u, v, np.array([1.0, 2, np.nan, 4, 5]))
            # Sums finite (values 1e302, positions up to 200) but svv * suy overflows: the slope, and so the fitted
            # values, are not finite.
            with self.assertRaisesRegex(srm.DegenerateFitError, "fitted values"):
                srm.affine_fit(u * 100, v * 100, np.array([0.0, 1, 0, 1, 4]) * 1e302)

    def test_thin_phase_matches_exact_arithmetic(self):
        # 2 x 600 samples rotated by a 3-4-5 rotation (spread ratio 8.3e-6, far below SPREAD_MIN, which is set to 0
        # here): the closed-form fit agrees with exact rational arithmetic (fractions) on the same floating-point
        # inputs to a few units in the last place: below 1e-12 on values near 1000 (one unit is 1.1e-13).
        ii, jj = np.meshgrid(np.arange(2), np.arange(600), indexing="ij")
        ii, jj = ii.ravel(), jj.ravel()
        u, v = 0.8 * jj - 0.6 * ii, 0.6 * jj + 0.8 * ii
        y = 1000.0 + (ii * 7 + jj * 3) % 5
        self.assertAlmostEqual(srm.phase_spread(u, v), 3 / (600 * 600 - 1), delta=1e-9)
        with mock.patch.object(srm, "SPREAD_MIN", 0.0):
            fit = srm.affine_fit(u, v, y)
        U, V, Y = ([Fraction(x) for x in a] for a in (u, v, y))
        n = len(U)
        mu, mv, my = sum(U) / n, sum(V) / n, sum(Y) / n
        uc, vc, yc = [a - mu for a in U], [a - mv for a in V], [a - my for a in Y]
        suu, svv = sum(a * a for a in uc), sum(a * a for a in vc)
        suv = sum(a * b for a, b in zip(uc, vc))
        suy, svy = sum(a * b for a, b in zip(uc, yc)), sum(a * b for a, b in zip(vc, yc))
        det = suu * svv - suv * suv
        b, c = (svv * suy - suv * svy) / det, (suu * svy - suv * suy) / det
        error = max(abs(float(Fraction(f) - (my + b * p + c * q))) for f, p, q in zip(fit, uc, vc))
        self.assertLess(error, 1e-12)

    def test_constant_values_give_zero_exactly(self):
        # 1/Z = 1000 exactly at 1000 mm: the centred values are 0, the slopes 0, the residual exactly 0. At 1500 mm
        # 1/Z is not a binary fraction, so the plane in 1/Z leaves rounding noise; the plane in Z leaves exactly 0.
        maps = np.full((1, 12, 10), 1000.0)
        self.assertEqual(float(srm.m1_strided(maps, 2)[0][0]), 0.0)
        self.assertEqual(float(srm.m1_pixels(maps, 2)[0]), 0.0)
        self.assertEqual(float(srm.m1_strided(np.full((1, 12, 10), 1500.0), 2, "z")[0][0]), 0.0)
        self.assertLess(float(srm.m1_strided(np.full((1, 12, 10), 1500.0), 2)[0][0]), 1e-9)

    def test_quartiles_on_the_smallest_phase(self):
        # Four samples (the smallest allowed with min_samples=4), plane in Z: residuals +-e, IQR from numpy's
        # percentile of the independently computed residuals.
        win = np.array([[1000.0, 1001.0], [1003.0, 1000.0]])
        design = np.column_stack([np.ones(4), [0.0, 1, 0, 1], [0.0, 0, 1, 1]])
        z = win.ravel()
        r = z - design @ np.linalg.lstsq(design, z, rcond=None)[0]
        q1, q3 = np.percentile(r, [25, 75])
        m1, iqr, used, _ = srm.m1_window(win, np.ones((2, 2), bool), 1, "z", min_samples=4)
        self.assertEqual(used, 1)
        self.assertAlmostEqual(iqr, q3 - q1, places=9)
        self.assertAlmostEqual(m1, math.sqrt(float(r @ r)), places=9)

    def test_decision_rejects_non_finite_m1(self):
        base = {"reason": None, "n_eff": 1000.0, "m1_mm": 2.0}
        self.assertEqual(srm.decision(base, 400), "included")
        for bad in (float("nan"), float("inf"), -float("inf"), None, "2.0", True):
            self.assertEqual(srm.decision(dict(base, m1_mm=bad), 400), "m1_not_finite", repr(bad))
            self.assertEqual(srm.decision(dict(base, m1_mm=bad), 200), "m1_not_finite", repr(bad))
        no_key = {"reason": None, "n_eff": 1000.0}
        self.assertEqual(srm.decision(no_key, 400), "m1_not_finite")
        self.assertEqual(srm.decision(dict(base, m1_mm=np.float64(2.0)), 400), "included")
        self.assertEqual(srm.decision(dict(base, n_eff=10.0), 400), "too_few_samples")


class ComponentTests(unittest.TestCase):
    def test_four_connectivity(self):
        mask = np.array([
            [1, 1, 0, 0, 1],
            [0, 1, 0, 1, 0],   # (1,3) touches (0,4) only diagonally
            [0, 1, 1, 1, 0],
            [0, 0, 0, 0, 0],
            [1, 0, 1, 0, 1],
        ], bool)
        runs, roots, sizes = srm.components(mask)
        sizes = sorted(int(s) for s in sizes if s > 0)
        # {(0,0),(0,1),(1,1),(2,1),(2,2),(2,3),(1,3)} = 7; (0,4), (4,0), (4,2), (4,4) single.
        self.assertEqual(sizes, [1, 1, 1, 1, 7])

    def test_u_shape_merges(self):
        mask = np.zeros((5, 7), bool)
        mask[:, 0] = mask[:, 6] = mask[4, :] = True
        _, roots, sizes = srm.components(mask)
        self.assertEqual(int(sizes.max()), 5 + 5 + 5)

    def test_empty_mask(self):
        _, roots, sizes = srm.components(np.zeros((4, 4), bool))
        self.assertEqual(sizes.size, 0)


class RegionRuleTests(unittest.TestCase):
    def locate(self, depth, column=1, nominal=1000, spacing=2):
        return srm.locate_face_window(depth, column, nominal, spacing)

    def test_window_by_hand(self):
        res = self.locate(head_map())
        self.assertIsNone(res["reason"])
        self.assertEqual(res["z_ref"], 1000.0)
        self.assertEqual(res["z_head"], 1000.0)
        # 80 mm -> 111.74 -> 112 px; 100 mm -> 139.68 -> 140 px; 60 mm -> 83.81 -> 84 px: r0 = 200 + 84.
        # Centre column 959.5; c0 = floor(959.5 - 55.5 + 0.5) = 904.
        self.assertEqual(res["window"], (284, 904, 140, 112))
        self.assertAlmostEqual(res["width_mm"], 210 * 1000 / F, places=9)
        self.assertEqual(res["n_eff"], 112 * 140 / 4)
        self.assertEqual(res["m1_mm"], 0.0)
        self.assertEqual(srm.decision(res, 400), "included")

    def test_reference_depth_is_10th_percentile(self):
        # Search area of the central column: columns 320-1599, all rows valid. 75 of 1080 rows (6.9 %) at 900 mm:
        # the 10th percentile is 1000 (the 5th would be 900); 162 rows (15 %): 900.
        for rows, expected in ((75, 1000.0), (162, 900.0)):
            depth = put_rect(blank_map(), 0, 1080, 0, 1920, 1000)
            depth[:rows, :] = 900
            self.assertEqual(self.locate(depth)["z_ref"], expected)

    def test_no_valid_depth_is_checked_first(self):
        self.assertEqual(self.locate(blank_map(), nominal=5000)["reason"], "no_component")

    def test_top_needs_30_mm(self):
        # 30 mm at 1000 mm = 41.9 -> 42 px. Rows 180-189: 35 px (25 mm); rows 190-199: 49 px (35 mm): top = 190.
        depth = head_map()
        depth[180:190, 943:978] = 1000
        depth[190:200, 936:985] = 1000
        res = self.locate(depth)
        self.assertEqual(res["window"][0], 190 + 84)

    def test_no_wide_row_or_no_pixel_in_window_rows(self):
        narrow = put_rect(blank_map(), 50, 1050, 940, 980, 1000)    # 40 px = 28.6 mm wide, 40,000 px
        res = self.locate(narrow)
        self.assertEqual((res["reason"], res["width_mm"]), ("implausible_width", 0.0))
        short = put_rect(blank_map(), 200, 280, 855, 1065, 1000)    # ends before the window rows (284-423)
        res = self.locate(short)
        self.assertEqual((res["reason"], res["width_mm"]), ("implausible_width", 0.0))

    def test_width_counts_rows_without_pixels(self):
        # Candidate rows 200-329: in the window rows 284-423 only 46 of 140 rows have pixels, so the median extent
        # is 0 (a median over the rows with pixels only would give 210 px = 150 mm).
        res = self.locate(put_rect(blank_map(), 200, 330, 855, 1065, 1000))
        self.assertEqual((res["reason"], res["width_mm"]), ("implausible_width", 0.0))

    def test_head_depth_is_median(self):
        # Right 40 % of the head at 1100 mm: median depth 1000 (mean 1040) sets the window size.
        depth = head_map()
        depth[200:619, 981:1065] = 1100
        res = self.locate(depth)
        self.assertEqual(res["z_head"], 1000.0)
        self.assertEqual(res["window"][2:], (140, 112))

    def test_step_uses_medians(self):
        # Rows 354-385 (32 of the 70 rows of the lower half) at 900 mm: medians equal (step 0), means differ by
        # 46 mm. The 900 mm rows are 7.6 % of the head, so the reference depth stays 1000.
        depth = head_map()
        depth[354:386, 855:1065] = 900
        res = self.locate(depth)
        self.assertIsNone(res["reason"])
        self.assertEqual(res["step_mm"], 0.0)

    def test_step_not_checked_with_an_empty_half(self):
        depth = head_map()
        depth[354:424, 904:1016] = 0        # lower half of the window empty, head edges kept
        res = self.locate(depth)
        self.assertIsNone(res["reason"])
        self.assertTrue(math.isnan(res["step_mm"]))
        self.assertEqual(res["n_eff"], 112 * 70 / 4)

    def test_samples_count_only_the_candidate(self):
        # A 20 x 20 px patch at 1300 mm inside the window is valid but outside the band: not counted.
        depth = head_map()
        depth[300:320, 950:970] = 1300
        res = self.locate(depth)
        self.assertEqual(res["n_eff"], (112 * 140 - 400) / 4)
        self.assertEqual(res["m1_mm"], 0.0)

    def test_exclusion_order_range_before_component_size(self):
        # One 50 x 50 px patch at 2000 mm with nominal 1000: the reference depth is checked before the component
        # size, so the reason is depth_out_of_range, not no_component.
        depth = put_rect(blank_map(), 500, 550, 900, 950, 2000)
        self.assertEqual(self.locate(depth)["reason"], "depth_out_of_range")

    def test_exclusion_order_top_row_before_window_rows(self):
        # Candidate in rows 0-79 at 1000 mm (210 px wide, larger than the window): it touches the top frame row and
        # has no pixel in the window rows (84-223). The top-row check comes first: head_cut_by_frame.
        depth = put_rect(blank_map(), 0, 80, 855, 1065, 1000)
        self.assertEqual(self.locate(depth)["reason"], "head_cut_by_frame")

    def test_window_without_usable_phases_is_excluded(self):
        # Head of head_map with the window columns emptied except the two head edges (855, 1064; outside the window
        # 904-1015) and, in a second map, also column 960 (inside, one column = samples on a vertical line): the
        # component and its width are unchanged (210 px), but no phase is usable: too_few_phases, never included.
        for keep_middle in (False, True):
            depth = head_map()
            depth[284:424, 856:1064] = 0
            if keep_middle:
                depth[284:424, 960] = 1000
            res = self.locate(depth)
            self.assertEqual(res["reason"], "too_few_phases", keep_middle)
            self.assertEqual(res["phases_used"], 0)
            self.assertTrue(math.isnan(res["m1_mm"]))
            for t in (200, 400, 800):
                self.assertEqual(srm.decision(res, t), "too_few_phases")

    def test_diagonal_strip_and_threshold(self):
        # head_map with the window emptied and a diagonal strip of valid depth from its top-left to its bottom-right
        # corner (w px along the rows). 7 px: 966 pixels, n_eff 241.5 >= 200, but every phase has spread ratio below
        # 0.001: too_few_phases at every threshold. 12 px: n_eff 409.25, ratio 0.0028: included at 200 and 400.
        def strip(width):
            depth = head_map()
            depth[284:424, 856:1064] = 0
            for i in range(140):
                c = 904 + int(round(i * 111 / 139))
                depth[284 + i, max(904, c - width // 2): min(1016, c - width // 2 + width)] = 1000
            return self.locate(depth)

        res = strip(7)
        self.assertEqual(res["n_eff"], 241.5)
        self.assertEqual((res["reason"], res["phases_used"]), ("too_few_phases", 0))
        self.assertEqual(srm.decision(res, 200), "too_few_phases")
        res = strip(12)
        self.assertEqual(res["n_eff"], 409.25)
        self.assertIsNone(res["reason"])
        self.assertTrue(0.001 <= res["spread_min"] < 0.003)
        self.assertEqual([srm.decision(res, t) for t in (200, 400, 800)], ["included", "included", "too_few_samples"])

    def test_locate_reports_phase_diagnostics(self):
        res = self.locate(head_map())
        self.assertEqual(res["phases_used"], 4)
        # Complete window 112 x 140 px at stride 2: 56 x 70 samples per phase, ratio (56^2 - 1) / (70^2 - 1).
        self.assertAlmostEqual(res["spread_min"], (56 * 56 - 1) / (70 * 70 - 1), places=12)
        for m1 in (float("nan"), float("inf")):
            with mock.patch.object(srm, "m1_window", return_value=(m1, float("nan"), 1, 0.5)):
                res = self.locate(head_map())
                self.assertEqual(res["reason"], "too_few_phases")
                self.assertEqual(srm.decision(res, 200), "too_few_phases")

    def test_depth_out_of_range(self):
        self.assertEqual(self.locate(head_map(2000))["reason"], "depth_out_of_range")
        self.assertEqual(self.locate(head_map(600))["reason"], "depth_out_of_range")
        self.assertIsNone(self.locate(head_map(1300))["reason"])

    def test_no_component(self):
        self.assertEqual(self.locate(blank_map())["reason"], "no_component")
        small = put_rect(blank_map(), 200, 250, 900, 950, 1000)   # 50 x 50 px, window needs 112 x 140
        self.assertEqual(self.locate(small)["reason"], "no_component")

    def test_ambiguous(self):
        depth = head_map()
        put_rect(depth, 200, 619, 1200, 1410, 1000)              # same size, 135 px to the right
        self.assertEqual(self.locate(depth)["reason"], "ambiguous")
        depth = head_map()
        put_rect(depth, 200, 360, 1200, 1410, 1000)              # 160 / 419 of the first: below one half
        self.assertIsNone(self.locate(depth)["reason"])
        depth = head_map()
        put_rect(depth, 200, 619, 1200, 1305, 1000)              # 105 x 419 = exactly half of 210 x 419
        self.assertEqual(self.locate(depth)["reason"], "ambiguous")

    def test_head_cut_by_frame(self):
        depth = put_rect(blank_map(), 0, 419, 855, 1065, 1000)
        self.assertEqual(self.locate(depth)["reason"], "head_cut_by_frame")
        depth = put_rect(blank_map(), 200, 619, 0, 210, 1000)    # touches the left border (column 0 third)
        self.assertEqual(self.locate(depth, column=0)["reason"], "head_cut_by_frame")
        depth = put_rect(blank_map(), 900, 1080, 855, 1065, 1000)   # window would end below the frame
        self.assertEqual(self.locate(depth)["reason"], "head_cut_by_frame")

    def test_implausible_width(self):
        wide = put_rect(blank_map(), 200, 619, 680, 1240, 1000)   # 560 px = 400.9 mm
        res = self.locate(wide)
        self.assertEqual(res["reason"], "implausible_width")
        self.assertAlmostEqual(res["width_mm"], 560 * 1000 / F, places=9)
        narrow = put_rect(blank_map(), 200, 619, 900, 1026, 1000)  # 126 px = 90.2 mm
        self.assertEqual(self.locate(narrow)["reason"], "implausible_width")

    def test_two_surfaces(self):
        depth = head_map()
        depth[284 + 70:619, 855:1065] = 950                       # lower half 50 mm nearer
        res = self.locate(depth)
        self.assertEqual(res["reason"], "two_surfaces")
        self.assertEqual(res["step_mm"], 50.0)
        depth = head_map()
        depth[284 + 70:619, 855:1065] = 970                       # 30 mm: kept
        self.assertIsNone(self.locate(depth)["reason"])

    def threshold_map(self, kept):
        # Window rows 284-423, columns 904-1015; keep `kept` window pixels, connected to the head on the left.
        depth = head_map()
        depth[284:424, 904:1016] = 0
        full_cols, extra = divmod(kept, 140)
        depth[284:424, 904:904 + full_cols] = 1000
        depth[284:284 + extra, 904 + full_cols] = 1000
        return depth

    def test_threshold_is_inclusive(self):
        res = self.locate(self.threshold_map(1600))               # 1600 px / 2^2 = 400 samples
        self.assertEqual(res["window"], (284, 904, 140, 112))
        self.assertEqual(res["n_eff"], 400.0)
        self.assertEqual(srm.decision(res, 400), "included")
        res = self.locate(self.threshold_map(1599))
        self.assertEqual(res["n_eff"], 399.75)
        self.assertEqual(srm.decision(res, 400), "too_few_samples")
        self.assertEqual(srm.decision(res, 200), "included")

    def test_spacing_changes_samples_not_window(self):
        res2 = self.locate(head_map(), spacing=2)
        res3 = self.locate(head_map(), spacing=3)
        self.assertEqual(res2["window"], res3["window"])
        self.assertEqual(res3["n_eff"], 112 * 140 / 9)


FEASIBILITY = HERE.parent / "c3-dpadd-feasibility" / "tables"


@unittest.skipUnless(FEASIBILITY.is_dir(), "feasibility package not next to this one")
class SourceConstantTests(unittest.TestCase):
    """The constants written in the script agree with the feasibility tables they come from."""

    def rows(self, name):
        with (FEASIBILITY / name).open(encoding="utf-8", newline="") as handle:
            return list(csv.DictReader(handle))

    def test_focal_length(self):
        row = next(r for r in self.rows("nominal_geometry.csv") if r["quantity"] == "colour_focal_length_px")
        self.assertEqual(float(row["value"]), srm.F_PX)

    def test_distances(self):
        rows = {r["distance"]: r for r in self.rows("labelled_sector_depth_by_folder_distance.csv")
                if r["folder"] == "3"}
        for code, (_, nominal, median) in zip("abc", srm.DISTANCES):
            self.assertEqual(float(rows[code]["nominal_mm"]), nominal)
            self.assertEqual(float(rows[code]["median_sector_p10_mm"]), median)
            lo, hi = float(rows[code]["min_sector_p10_mm"]), float(rows[code]["max_sector_p10_mm"])
            self.assertTrue((1 - srm.RANGE_FRAC) * nominal <= lo and hi <= (1 + srm.RANGE_FRAC) * nominal)

    def test_spacings(self):
        modal = {(r["folder"], r["direction"]): r["modal_spacing_counts"]
                 for r in self.rows("depth_value_change_spacing.csv")}
        for direction in ("horizontal", "vertical"):
            self.assertEqual(modal[("3", direction)], "2:243")
            self.assertEqual(modal[("1", direction)], "3:108")
            self.assertEqual(modal[("2", direction)], "3:48")


if __name__ == "__main__":
    unittest.main()
