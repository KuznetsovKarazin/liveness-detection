"""Minimal test of make_figure.py on synthetic data: with valid files it writes the four figures (correct PNG and PDF
signatures, no date or software name in the metadata); it stops with "STOP:" if a column is missing, if an unexpected
network appears, if the number of rows is wrong, if a value is not finite; without arguments it prints the usage message.
Requires matplotlib and NumPy. Usage: python check_make_figure.py
"""
import csv
import io
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import make_figure  # noqa: E402


def write_data(folder, reg, nets=None, rows=None, drop=None, value="1.0"):
    """A synthetic figure_data_<reg>.csv: networks x 2 patiences x 12 units, epochs 1..12."""
    nets = nets or make_figure.NETWORKS[reg]
    cols = [c for c in make_figure.COLUMNS if c != drop]
    out = []
    for net in nets:
        for patience in ("4", "12"):
            for u in range(make_figure.UNITS):
                e = u + 1
                r = {"network": net, "patience": patience, "fold": str(u // 3 + 1), "seed": str(42 + u % 3),
                     "restored_epoch": str(e), "ema_coefficient": repr(0.99 ** (88 * e)),
                     "augmentation_acer_pp": str(-u * 0.5), "dropout_acer_pp": value,
                     "e11_minus_e00_acer_pp": str(u * 0.25)}
                out.append({c: r[c] for c in cols})
    if rows is not None:
        out = out[:rows]
    with (folder / f"figure_data_{reg}.csv").open("w", newline="", encoding="utf-8") as h:
        w = csv.DictWriter(h, fieldnames=cols)
        w.writeheader()
        w.writerows(out)


class MakeFigureTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.pub = Path(self.tmp.name, "public")
        self.out = Path(self.tmp.name, "out")
        self.pub.mkdir()
        for reg in make_figure.NETWORKS:
            write_data(self.pub, reg)

    def tearDown(self):
        self.tmp.cleanup()

    def run_main(self, argv):
        with redirect_stdout(io.StringIO()) as buf:
            make_figure.main(argv)
        return buf.getvalue()

    def assert_stop(self, fragment):
        with self.assertRaises(SystemExit) as ctx:
            self.run_main([str(self.pub), str(self.out)])
        self.assertIn("STOP:", str(ctx.exception.code))
        self.assertIn(fragment, str(ctx.exception.code))

    def test_valid_data_writes_four_files(self):
        text = self.run_main([str(self.pub), str(self.out)])
        self.assertIn("(48 rows)", text)
        self.assertIn("(72 rows)", text)
        for reg in make_figure.NETWORKS:
            png = (self.out / f"figure_{reg}.png").read_bytes()
            pdf = (self.out / f"figure_{reg}.pdf").read_bytes()
            self.assertTrue(png.startswith(b"\x89PNG\r\n\x1a\n"))
            self.assertTrue(pdf.startswith(b"%PDF-"))
            self.assertNotIn(b"matplotlib", png.lower())
            self.assertNotIn(b"CreationDate", pdf)
            self.assertNotIn(b"matplotlib", pdf.lower())

    def test_same_input_same_bytes(self):
        self.run_main([str(self.pub), str(self.out)])
        first = {p.name: p.read_bytes() for p in self.out.iterdir()}
        self.run_main([str(self.pub), str(self.out)])
        second = {p.name: p.read_bytes() for p in self.out.iterdir()}
        self.assertEqual(first, second)

    def test_stop_missing_column(self):
        write_data(self.pub, "arch", drop="dropout_acer_pp")
        self.assert_stop("missing columns")

    def test_stop_unexpected_network(self):
        write_data(self.pub, "arch", nets=("LivenessNet", "AttackNetV1"))
        self.assert_stop("not in this registration")

    def test_stop_row_count(self):
        write_data(self.pub, "anet", rows=71)
        self.assert_stop("71 rows, expected 72")

    def test_stop_non_finite(self):
        write_data(self.pub, "arch", value="nan")
        self.assert_stop("non-finite")

    def test_usage(self):
        with self.assertRaises(SystemExit) as ctx:
            self.run_main([])
        self.assertIn("usage:", str(ctx.exception.code))


def main():
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(MakeFigureTest)
    result = unittest.TextTestRunner(stream=sys.stdout, verbosity=2).run(suite)
    print(f"tests run: {result.testsRun}, failures: {len(result.failures)}, errors: {len(result.errors)}, "
          f"skipped: {len(result.skipped)}")
    ok = result.wasSuccessful() and not result.skipped
    print("RESULT: PASS" if ok else "RESULT: FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
