"""Unit tests for plot_missing_depth.py on synthetic tables written to a temporary folder.

Three tests read the shipped files (input_tables/ and tables/): the checksum constants, the
reproduction of the derived table, and the checksum mismatch on the source table.
"""

import contextlib
import csv
import hashlib
import io
import struct
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import plot_missing_depth as pmd  # noqa: E402

HEADER = ["folder", "distance", "attack", "pairs", "mean_zero_pct", "median_zero_pct",
          "min_zero_pct", "max_zero_pct", "pairs_with_65535"]


def synthetic_rows():
    """Folder 3 complete plus rows of other folders.

    Folder-3 cells are shuffled, have asymmetric min-max ranges, and one folder code has spaces.
    """
    rows = []
    for d_index, distance in enumerate("cab"):
        for a_index, attack in enumerate("bca"):
            base = 1 + d_index + a_index / 10
            rows.append(["3", distance, attack, "27", f"{base:.4f}", f"{base - 0.1:.4f}",
                         f"{base - 0.5:.4f}", f"{base + 0.7:.4f}", "0"])
    rows[4][0] = " 3 "
    rows.insert(0, ["1", "a", "a", "18", "2.5", "2.0", "0.5", "9.0", "0"])
    rows.append(["2", "b", "c", "8", "0.7", "0.6", "0.1", "1.0", "0"])
    return rows


def write_table(folder, rows, header=HEADER):
    path = Path(folder) / pmd.SOURCE_TABLE
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)
    return path


def png_size(path):
    data = path.read_bytes()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise AssertionError("not a PNG file")
    return struct.unpack(">II", data[16:24])


class PlotMissingDepthTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.inp = self.root / "in"
        self.out = self.root / "out"
        self.inp.mkdir()

    def tearDown(self):
        self._tmp.cleanup()

    def run_main(self, *extra, skip_checksum=True):
        argv = ["--input-dir", str(self.inp), "--out-dir", str(self.out), *extra]
        if skip_checksum:
            argv.append("--skip-checksum")
        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = pmd.main(argv)
        return code, stdout.getvalue(), stderr.getvalue()

    def assert_fails(self, rows, expected_code, fragment, header=HEADER):
        write_table(self.inp, rows, header)
        code, _, err = self.run_main()
        self.assertEqual(code, expected_code, err)
        self.assertIn(fragment, err)
        self.assertFalse((self.out / pmd.OUT_TABLE).exists())
        self.assertFalse((self.out / pmd.OUT_FIGURE).exists())

    # normal case and derived content

    def test_normal_case_writes_table_and_figure(self):
        write_table(self.inp, synthetic_rows())
        code, out, err = self.run_main()
        self.assertEqual(code, 0, err)
        self.assertEqual(err, "")
        self.assertIn("rows: 9", out)
        self.assertTrue((self.out / pmd.OUT_TABLE).is_file())
        self.assertTrue((self.out / pmd.OUT_FIGURE).is_file())

    def test_derived_table_content_and_order(self):
        rows = synthetic_rows()
        write_table(self.inp, rows)
        self.assertEqual(self.run_main()[0], 0)
        raw = (self.out / pmd.OUT_TABLE).read_bytes()
        self.assertNotIn(b"\r", raw)
        with (self.out / pmd.OUT_TABLE).open(encoding="utf-8", newline="") as handle:
            reader = csv.reader(handle)
            header = next(reader)
            body = list(reader)
        self.assertEqual(header, list(pmd.OUT_COLUMNS))
        self.assertEqual(len(body), 9)
        self.assertEqual([(r[0], r[2]) for r in body],
                         [(d, a) for d in "abc" for a in "abc"])
        self.assertEqual([r[1] for r in body], ["1"] * 3 + ["1.5"] * 3 + ["2"] * 3)
        self.assertEqual([r[3] for r in body[:3]],
                         ["bona fide", "printed photo", "cut photo with eye holes"])
        source = {(r[1], r[2]): r for r in rows if r[0].strip() == "3"}
        for r in body:
            s = source[(r[0], r[2])]
            self.assertEqual(r[4:9], s[3:8])

    def test_derived_table_is_deterministic(self):
        write_table(self.inp, synthetic_rows())
        self.assertEqual(self.run_main()[0], 0)
        first = (self.out / pmd.OUT_TABLE).read_bytes()
        self.assertEqual(self.run_main()[0], 0)
        self.assertEqual((self.out / pmd.OUT_TABLE).read_bytes(), first)

    def test_figure_size(self):
        write_table(self.inp, synthetic_rows())
        self.assertEqual(self.run_main()[0], 0)
        width, height = png_size(self.out / pmd.OUT_FIGURE)
        self.assertEqual((width, height), (round(pmd.FIG_SIZE_IN[0] * pmd.FIG_DPI),
                                           round(pmd.FIG_SIZE_IN[1] * pmd.FIG_DPI)))

    def test_unequal_counts_are_accepted(self):
        rows = synthetic_rows()
        rows[1][3] = "26"
        write_table(self.inp, rows)
        code, _, err = self.run_main()
        self.assertEqual(code, 0, err)
        self.assertTrue((self.out / pmd.OUT_FIGURE).is_file())

    # error paths

    def test_missing_input_folder(self):
        self.inp.rmdir()
        code, _, err = self.run_main()
        self.assertEqual(code, 2)
        self.assertIn("input folder not found", err)

    def test_missing_source_table(self):
        code, _, err = self.run_main()
        self.assertEqual(code, 2)
        self.assertIn("missing input table", err)

    def test_missing_columns(self):
        header = [c for c in HEADER if c != "median_zero_pct"]
        rows = [[v for i, v in enumerate(r) if i != 5] for r in synthetic_rows()]
        self.assert_fails(rows, 3, "missing columns: median_zero_pct", header)

    def test_too_few_folder3_rows(self):
        rows = [r for r in synthetic_rows() if not (r[0].strip() == "3" and r[1] == "a" and r[2] == "a")]
        self.assert_fails(rows, 3, "expected 9 rows for folder 3, found 8")

    def test_too_many_folder3_rows(self):
        rows = synthetic_rows() + [["3", "a", "a", "27", "1", "1", "0.5", "1.5", "0"]]
        self.assert_fails(rows, 3, "expected 9 rows for folder 3, found 10")

    def test_duplicate_cell(self):
        rows = synthetic_rows()
        folder3 = [r for r in rows if r[0].strip() == "3"]
        folder3[0][1], folder3[0][2] = folder3[1][1], folder3[1][2]
        self.assert_fails(rows, 3, "duplicate cell")

    def test_unknown_code(self):
        rows = synthetic_rows()
        next(r for r in rows if r[0].strip() == "3")[2] = "d"
        self.assert_fails(rows, 3, "unknown attack code")

    def test_non_numeric_value(self):
        rows = synthetic_rows()
        next(r for r in rows if r[0].strip() == "3")[4] = "n/a"
        self.assert_fails(rows, 3, "non-numeric value")

    def test_non_finite_value(self):
        rows = synthetic_rows()
        next(r for r in rows if r[0].strip() == "3")[6] = "nan"
        self.assert_fails(rows, 3, "non-finite value")

    def test_percentage_above_100(self):
        rows = synthetic_rows()
        next(r for r in rows if r[0].strip() == "3")[7] = "100.5"
        self.assert_fails(rows, 3, "outside 0-100")

    def test_negative_percentage(self):
        rows = synthetic_rows()
        next(r for r in rows if r[0].strip() == "3")[6] = "-0.1"
        self.assert_fails(rows, 3, "outside 0-100")

    def test_mean_outside_range(self):
        rows = synthetic_rows()
        row = next(r for r in rows if r[0].strip() == "3")
        row[4] = row[7] + "1"
        self.assert_fails(rows, 3, "outside the min-max range")

    def test_zero_pairs(self):
        rows = synthetic_rows()
        next(r for r in rows if r[0].strip() == "3")[3] = "0"
        self.assert_fails(rows, 3, "pairs must be a positive integer")

    def test_negative_pairs(self):
        rows = synthetic_rows()
        next(r for r in rows if r[0].strip() == "3")[3] = "-27"
        self.assert_fails(rows, 3, "pairs must be a positive integer")

    def test_fractional_pairs(self):
        rows = synthetic_rows()
        next(r for r in rows if r[0].strip() == "3")[3] = "26.5"
        self.assert_fails(rows, 3, "pairs must be a positive integer")

    def test_checksum_mismatch(self):
        write_table(self.inp, synthetic_rows())
        for name in pmd.INPUT_SHA256:
            if name != pmd.SOURCE_TABLE:
                (self.inp / name).write_bytes(b"x\n")
        code, _, err = self.run_main(skip_checksum=False)
        self.assertEqual(code, 4)
        self.assertIn("SHA-256 mismatch", err)
        self.assertFalse((self.out / pmd.OUT_TABLE).exists())

    def test_checksum_missing_file(self):
        write_table(self.inp, synthetic_rows())
        code, _, err = self.run_main(skip_checksum=False)
        self.assertEqual(code, 2)
        self.assertIn("missing input table", err)

    def test_matplotlib_missing(self):
        from unittest import mock
        write_table(self.inp, synthetic_rows())
        with mock.patch.dict(sys.modules, {"matplotlib": None}):
            code, _, err = self.run_main()
        self.assertEqual(code, 2)
        self.assertIn("matplotlib is required", err)
        self.assertFalse((self.out / pmd.OUT_TABLE).exists())

    def test_invalid_argument(self):
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            code = pmd.main(["--no-such-option"])
        self.assertEqual(code, 2)

    def test_median_outside_range(self):
        rows = synthetic_rows()
        row = next(r for r in rows if r[0].strip() == "3")
        row[5] = row[7] + "1"
        self.assert_fails(rows, 3, "outside the min-max range")

    def test_boundary_percentages_accepted(self):
        rows = synthetic_rows()
        row = next(r for r in rows if r[0].strip() == "3")
        row[4:8] = ["50", "50", "0", "100"]
        write_table(self.inp, rows)
        code, _, err = self.run_main()
        self.assertEqual(code, 0, err)

    def test_extra_field(self):
        rows = synthetic_rows()
        row = next(r for r in rows if r[0].strip() == "3")
        row[4:5] = ["0", "9539"]
        self.assert_fails(rows, 3, "more fields than the header")

    def test_not_utf8(self):
        path = write_table(self.inp, synthetic_rows())
        path.write_bytes(path.read_bytes() + b"3,a,a,27,\xff\n")
        code, _, err = self.run_main()
        self.assertEqual(code, 3, err)
        self.assertIn("not valid UTF-8", err)

    def test_byte_order_mark_accepted(self):
        path = write_table(self.inp, synthetic_rows())
        path.write_bytes(b"\xef\xbb\xbf" + path.read_bytes())
        code, _, err = self.run_main()
        self.assertEqual(code, 0, err)

    def test_crlf_accepted(self):
        path = write_table(self.inp, synthetic_rows())
        path.write_bytes(path.read_bytes().replace(b"\n", b"\r\n"))
        code, _, err = self.run_main()
        self.assertEqual(code, 0, err)

    # figure content

    def read_rows(self, rows=None):
        write_table(self.inp, rows or synthetic_rows())
        return pmd.read_folder3_rows(self.inp / pmd.SOURCE_TABLE)

    def test_figure_series(self):
        rows = self.read_rows()
        series = pmd.figure_series(rows)
        self.assertEqual(sorted(series), ["a", "b", "c"])
        for i, distance in enumerate((1.0, 1.5, 2.0)):
            xa, xb, xc = (series[c]["x"][i] for c in "abc")
            self.assertTrue(xa < xb < xc, distance)
            self.assertLess(abs(xa - distance), 0.1)
            self.assertLess(abs(xc - distance), 0.1)
        for code, ser in series.items():
            cells = [r for r in rows if r["attack_code"] == code]
            self.assertEqual([r["distance_m"] for r in cells], ["1", "1.5", "2"])
            for i, r in enumerate(cells):
                self.assertEqual(ser["mean"][i], r["mean_zero_pct"][1])
                self.assertEqual(ser["median"][i], r["median_zero_pct"][1])
                self.assertEqual(ser["min"][i], r["min_zero_pct"][1])
                self.assertEqual(ser["max"][i], r["max_zero_pct"][1])
                self.assertGreater(ser["x_median"][i], ser["x"][i])

    def test_drawn_artists_match_table(self):
        import matplotlib
        matplotlib.use("Agg")
        from matplotlib import pyplot as plt
        rows = self.read_rows()
        with matplotlib.style.context("default"):
            fig, ax, artists = pmd.draw_figure(rows)
        try:
            self.assertEqual(sorted(artists), ["a", "b", "c"])
            for code, art in artists.items():
                cells = [r for r in rows if r["attack_code"] == code]
                xs = [float(r["distance_m"]) + pmd.X_OFFSET_M[code] for r in cells]
                self.assertEqual(list(art["mean"].get_xdata()), xs)
                self.assertEqual(list(art["mean"].get_ydata()), [r["mean_zero_pct"][1] for r in cells])
                self.assertEqual(list(art["median"].get_ydata()),
                                 [r["median_zero_pct"][1] for r in cells])
                for x_med, x in zip(art["median"].get_xdata(), xs):
                    self.assertGreater(x_med, x)
                segments = art["bars"].get_segments()
                self.assertEqual(len(segments), 3)
                for seg, x, r in zip(segments, xs, cells):
                    (x0, y0), (x1, y1) = seg
                    self.assertAlmostEqual(x0, x)
                    self.assertAlmostEqual(x1, x)
                    self.assertAlmostEqual(min(y0, y1), r["min_zero_pct"][1])
                    self.assertAlmostEqual(max(y0, y1), r["max_zero_pct"][1])
                self.assertEqual(art["mean"].get_marker(), pmd.STYLES[code]["marker"])
                self.assertEqual(art["mean"].get_markerfacecolor(), "white")
                self.assertGreater(art["median"].get_zorder(), art["mean"].get_zorder())
                self.assertEqual(art["mean"].get_linestyle(), pmd.STYLES[code]["linestyle"])
            labels = [text.get_text() for text in ax.get_legend().get_texts()]
            self.assertEqual(labels, ["bona fide", "printed photo", "cut photo with eye holes",
                                      "mean (bar: min\u2013max)", "median"])
            self.assertEqual(ax.get_ylim()[0], 0.0)
            self.assertGreaterEqual(ax.get_ylim()[1], max(r["max_zero_pct"][1] for r in rows))
            texts = [t.get_text() for t in fig.texts]
            self.assertEqual(texts, [pmd.figure_note(rows)])
        finally:
            plt.close(fig)

    def test_figure_note_and_ylim(self):
        rows = self.read_rows()
        note = pmd.figure_note(rows)
        self.assertIn("n = 27 pairs per point", note)
        self.assertIn("left to right: bona fide, printed photo, cut photo", note)
        bottom, top = pmd.write_figure(rows, self.root / "f.png")
        self.assertEqual(bottom, 0.0)
        self.assertGreaterEqual(top, max(r["max_zero_pct"][1] for r in rows))
        rows[0]["pairs"] = ("26", 26)
        self.assertIn("n per point as labelled", pmd.figure_note(rows))

    def test_styles_distinct(self):
        for key in ("marker", "linestyle", "color"):
            self.assertEqual(len({pmd.STYLES[c][key] for c in "abc"}), 3, key)

    def test_figure_ignores_user_style(self):
        import matplotlib
        rows = self.read_rows()
        first = self.root / "plain.png"
        second = self.root / "styled.png"
        pmd.write_figure(rows, first)
        with matplotlib.rc_context({"font.size": 20, "lines.linewidth": 4, "axes.grid": True}):
            pmd.write_figure(rows, second)
        self.assertEqual(first.read_bytes(), second.read_bytes())

    # shipped tables

    def test_shipped_tables_reproduce_derived_table(self):
        rows = pmd.read_folder3_rows(HERE / "input_tables" / pmd.SOURCE_TABLE)
        out = self.root / "derived.csv"
        pmd.write_table(rows, out)
        self.assertEqual(out.read_bytes(), (HERE / pmd.OUT_TABLE).read_bytes())

    def test_checksum_mismatch_source_only(self):
        shipped = HERE / "input_tables"
        for name in pmd.INPUT_SHA256:
            (self.inp / name).write_bytes((shipped / name).read_bytes())
        with (self.inp / pmd.SOURCE_TABLE).open("ab") as handle:
            handle.write(b"\n")
        code, _, err = self.run_main(skip_checksum=False)
        self.assertEqual(code, 4)
        self.assertIn(pmd.SOURCE_TABLE, err)

    def test_checksum_constants_match_shipped_tables(self):
        shipped = HERE / "input_tables"
        names = sorted(p.name for p in shipped.glob("*.csv"))
        self.assertEqual(names, sorted(pmd.INPUT_SHA256))
        for name in names:
            digest = hashlib.sha256((shipped / name).read_bytes()).hexdigest()
            self.assertEqual(digest, pmd.INPUT_SHA256[name], name)


if __name__ == "__main__":
    unittest.main()
