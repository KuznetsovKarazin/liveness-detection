"""Synthetic checks of derive.py: known aggregates on a small fixture, and a test for each of its 27 stop conditions
showing that it fires with its own message (35 tests), and of the counts that the log prints.

The fixture is written in a temporary folder: two runs in the layout of runs/<run>/ (scopes p4-36 with the Monte Carlo
halves and p12-36 without), three units for each of the three networks, every file built from a few hand-chosen
proportions; no real data is read. The scopes of derive.py are replaced by a small version (9 units; 108 and 72 control
rows) for the duration of each test. The AttackNetV2_2 proportions are binary fractions, so that one effect is exactly
twice its s_MC and the label boundary of the registered NOTE.md section 6.4 (at most 2 x s_MC is within) is tested
without rounding. Each view set has its own layer values (a reused E11 row must come from E10 of the same views), and
a few effects are of rounding size, with ratios to s_MC on both sides of the 1e-9 threshold of the log.
Standard library only. Usage: python check_derive.py
"""
import contextlib
import csv
import hashlib
import io
import json
import math
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import derive  # noqa: E402

TINY = {"p4-36": {"patience": 4, "halves": True, "units": 9, "controls": 108},
        "p12-36": {"patience": 12, "halves": False, "units": 9, "controls": 72}}
UNITS = [(net, fold, "42") for fold in ("1", "2", "3") for net in derive.NETWORKS]
LAYER_NAMES = ("bn1_1", "bn1_final", "bn2_1", "bn2_final", "bn_dense")
# (APCER, BPCER) at 0.5 per unit index and cell, views all, for AttackNetV1 and AttackNetV2_1.
SMALL = [{"E00": (0.01, 0.0), "E10": (0.0, 0.0), "E01": (0.01, 0.005), "E11": (0.005, 0.005)},
         {"E00": (0.02, 0.01), "E10": (0.02, 0.0), "E01": (0.02, 0.01), "E11": (0.01, 0.0)},
         {"E00": (0.0, 0.0), "E10": (0.0, 0.0), "E01": (0.0, 0.0), "E11": (0.0, 0.005)}]
BINARY = {"E00": (0.5, 0.0), "E10": (0.5, 0.25), "E01": (0.5, 0.0), "E11": (0.5, 0.25)}
MASKS = (260, 245, 250)                         # zeros of 1000 values at rate 0.25, band 40: deviations 0.25, 0.125, 0
BASELINE_DIFF = (0.0, 1e-07, 0.0)
VIEW_SHIFT = {"all": 0.0, "101-104": 0.001, "105-108": 0.002}


def cell_text(v):
    if v is None:
        return "NA"
    if isinstance(v, bool):
        return "1" if v else "0"
    return repr(v) if isinstance(v, float) else str(v)


def values_for(net, i, cell, views):
    if net == "AttackNetV2_2":
        a, b = BINARY[cell]
        if cell in ("E10", "E11") and views == "105-108":
            b = 0.0                                          # H_u = 0.25 = 2 x s_MC in every unit (BPCER)
        return a, b
    a, b = SMALL[i][cell]
    if (net, i) == ("AttackNetV1", 2) and cell != "E11":
        a = {"E00": 0.005, "E10": 0.005, "E01": 0.015}[cell]     # with E11 below: an interaction of 0 computed as -8.7e-19
    if (net, i, cell) == ("AttackNetV1", 2, "E11"):
        a = 0.015
    if (net, i, cell) == ("AttackNetV2_1", 2, "E10"):
        # effects of 3e-18 (APCER) and 5e-19 (BPCER) against an s_MC of about 1.2e-9: ratios on both sides of 1e-9, the
        # threshold of the log (2.6e-9 and 4.3e-10 for the unit)
        a = 3e-18 + (4e-9 if views == "101-104" else 0.0)
        b = 5e-19 + (4e-9 if views == "101-104" else 0.0)
    if (net, i, cell, views) == ("AttackNetV1", 0, "E10", "101-104"):
        a = 0.005                                            # the one half that differs
    return a, b


def write_csv(path, header, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def weights_hash(scope, unit):
    """The same trainable weights in the two runs, except AttackNetV1 fold 2 at patience 12 (a different restored epoch)."""
    other = scope == "p12-36" and unit[:2] == ("AttackNetV1", "2")
    return f"trainable-{'-'.join(unit)}" + ("-p12" if other else "")


def control_rows(scope, patience, halves, units):
    rows = []
    firsts = {}
    for unit in units:
        net, i = unit[0], int(unit[1]) - 1
        run = derive.run_name(net, patience)
        firsts.setdefault(net, unit)
        rows.append([run, *unit, "structure", "1", json.dumps({"pass": True, "chain": False})])
        rows.append([run, *unit, "baseline", "1", json.dumps({"pass": True, "max_abs_diff": BASELINE_DIFF[i],
                                                              "identical": BASELINE_DIFF[i] == 0.0, "discordant_05": 0})])
        rows.append([run, *unit, "E00", "1", json.dumps({"statistics": {"identical": True, "max_abs_diff": 0.0, "outside": 0},
                                                         "pass": True})])
        rows.append([run, *unit, "E00_chain", "1", json.dumps({"pass": True})])
        rows.append([run, *unit, "weights", "1", json.dumps({"trainable_sha256": weights_hash(scope, unit), "unchanged": True,
                                                             "checkpoint_sha256": f"checkpoint-{scope}-{'-'.join(unit)}"})])
        mask = {"dropout1": {"zeros": MASKS[i], "values": 1000, "rate": 0.25, "band": 40.0, "pass": True}}
        for c in ("E01", "E11"):
            for v in ["all"] + (list(derive.HALVES) if halves else []):
                rows.append([run, *unit, f"masks_{c}_{v}", "1", json.dumps(mask)])
    for net, unit in firsts.items():
        run = derive.run_name(net, patience)
        for c in ("E01", "E11"):
            rows.append([run, *unit, f"duplicates_{c}", "1", json.dumps({"statistics": {"identical": True, "max_abs_diff": 0.0},
                                                                         "pass": True})])
        rows.append([run, *unit, "determinism", "1", json.dumps({"statistics_identical": True, "pass": True})])
    return rows


def build_run(folder, scope, halves, units=UNITS):
    patience = TINY[scope]["patience"]
    public = folder / "public"
    public.mkdir(parents=True)
    views_all = ["all"] + (list(derive.HALVES) if halves else [])
    cells, metric = [], {}
    for net, fold, seed in units:
        i = int(fold) - 1
        other = scope == "p12-36" and (net, fold) == ("AttackNetV1", "2")
        for c in derive.CELLS:
            for v in (["all"] if c == "E00" else views_all):
                a, b = values_for(net, i, c, v)
                e00 = values_for(net, i, "E00", "all")
                changed = round(abs(a - e00[0]) * 200 + abs(b - e00[1]) * 200)
                metric[(net, fold, seed, c, v)] = {"apcer_05": a, "bpcer_05": b, "acer_05": (a + b) / 2}
                reused = 2 if c in ("E01", "E11") else 0
                cells.append([derive.run_name(net, patience), net, fold, seed, c, v, 400, 200, 200, a, b, (a + b) / 2, 200,
                              0.98 if other else 0.99, 0.1, 0.98, 0.5, 0.0, 0.0, changed, 0.99, 0.01, reused,
                              7 if other else 3, 0.4])
    write_csv(public / "cells.csv", ["run", "network", "fold", "seed", "cell", "views", *derive.CELL_METRIC_COLUMNS,
                                     "layers_reused", "restored_epoch", "ema_coefficient"],
              [[cell_text(x) for x in r] for r in cells])
    effects, numeric = [], {}
    for net, fold, seed in units:
        for v in views_all:
            for m in derive.METRICS:
                x = {c: metric[(net, fold, seed, c, "all" if c == "E00" else v)][m] for c in derive.CELLS}
                eff = [x["E10"] - x["E00"], x["E01"] - x["E00"], x["E11"] - x["E10"] - x["E01"] + x["E00"]]
                numeric[(net, fold, seed, v, m)] = eff
                effects.append([cell_text(y) for y in [derive.run_name(net, patience), net, fold, seed, v, m, *eff]])
    write_csv(public / "effects.csv", ["run", "network", "fold", "seed", "views", "metric", *derive.EFFECT_COLUMNS.values()],
              effects)
    mc = []
    if halves:
        for net in derive.NETWORKS:
            group = [u for u in units if u[0] == net]
            for m in sorted(derive.METRICS):
                for j, e in sorted(enumerate(derive.EFFECTS), key=lambda t: t[1]):
                    xs = [numeric[(*u, "all", m)][j] for u in group]
                    hs = [numeric[(*u, "101-104", m)][j] - numeric[(*u, "105-108", m)][j] for u in group]
                    s = math.sqrt(sum(h * h for h in hs) / len(hs)) / 2

                    def judge(x):
                        if s == 0:
                            return None, (True if x == 0 else None)
                        return abs(x) / s, abs(x) <= 2 * s
                    run = derive.run_name(net, patience)
                    for u, x, h in zip(group, xs, hs):
                        mc.append([run, net, m, e, derive.level_label(u, patience), 1, x, h, None, s, *judge(x)])
                    mean, hbar = sum(xs) / len(xs), sum(hs) / len(hs)
                    mc.append([run, net, m, e, "mean", len(group), mean, hbar, abs(hbar) / 2, s, *judge(mean)])
    write_csv(public / "montecarlo.csv", ["run", "network", "metric", "effect", "level", "units", "effect_value", "h_halves",
                                          "abs_h_bar_half", "s_mc", "ratio_to_s_mc", "within_view_variability"],
              [[cell_text(x) for x in r] for r in mc])
    layers = []
    for net, fold, seed in units:
        other = scope == "p12-36" and (net, fold) == ("AttackNetV1", "2")
        for c in derive.CELLS:
            for v in (["all"] if c == "E00" else views_all):
                for k, name in enumerate(LAYER_NAMES):
                    reused = c in ("E01", "E11") and name in derive.REUSED
                    zero = name == "bn_dense"                         # a zero-variance channel in every cell: 0/0 is nan
                    vs = float("nan") if zero else 1.0 + k / 10
                    # each view set has its own values; a reused row carries those of its reference (E00 all for E01)
                    shift = 0.0 if (reused and c == "E01") else VIEW_SHIFT[v]
                    layers.append([derive.run_name(net, patience), net, fold, seed, c, v, name, reused,
                                   101 if other else 100, 8, 0.0 if zero else 0.5, 0.9 + k / 100 + shift, 2.0, 0.0,
                                   0.05 * int(fold) ** 2, 0.3, vs, 0.01 * k, 0.0, 0.0])
    write_csv(public / "layers.csv", ["run", "network", "fold", "seed", "cell", "views", "layer", "reused", "count",
                                      "views_used", "var_ratio_min", "var_ratio_median", "var_ratio_max", "mean_shift_min",
                                      "mean_shift_median", "mean_shift_max", "vs_e00_var_ratio_median",
                                      "vs_e00_mean_shift_median", "consistency_max_abs_diff_mean",
                                      "consistency_max_abs_diff_var"],
              [[cell_text(x) for x in r] for r in layers])
    write_csv(public / "controls.csv", ["run", "network", "fold", "seed", "control", "pass", "detail"],
              control_rows(scope, patience, halves, units))
    (folder / "run.log").write_text("RESULT: PASS (trial)\n", encoding="utf-8")
    labels = [derive.level_label(u, patience) for u in units]
    status = {"status": "PASS", "passed": True, "attempt": {"attempt": 1, "previous": []}, "stopped": None,
              "scope": {"name": scope, "units": labels}, "complete_units": list(labels), "started": "start",
              "finished": "end", "commit": "0000000", "config_sha256": "0" * 64, "wall_seconds": 100.0,
              "process_cpu_seconds": 400.0, "peak_rss_gb": 1.0, "cap_minutes": 10}
    (folder / "status.json").write_text(json.dumps(status), encoding="utf-8")
    seal(folder)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def seal(folder):
    """Rewrites public/SHA256SUMS and the two SHA-256 of status.json, so that only the condition under test can fire."""
    public = folder / "public"
    names = sorted(p.name for p in public.iterdir() if p.name != "SHA256SUMS")
    (public / "SHA256SUMS").write_text("".join(f"{sha(public / n)}  {n}\n" for n in names), encoding="utf-8")
    status = json.loads((folder / "status.json").read_text(encoding="utf-8"))
    status["public_sha256sums_sha256"] = sha(public / "SHA256SUMS")
    status["run_log_sha256"] = sha(folder / "run.log")
    (folder / "status.json").write_text(json.dumps(status), encoding="utf-8")


class DeriveTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.runs = self.root / "runs"
        self.p4, self.p12 = self.runs / "A-p4-36", self.runs / "B-p12-36"
        build_run(self.p4, "p4-36", True)
        build_run(self.p12, "p12-36", False)
        self.saved = derive.SCOPES
        derive.SCOPES = TINY

    def tearDown(self):
        derive.SCOPES = self.saved
        self.tmp.cleanup()

    def run_derive(self):
        with contextlib.redirect_stdout(io.StringIO()) as out:
            derive.main([str(self.runs), str(self.root / "derived")])
        return out.getvalue()

    def assert_stops(self, text, argv=None):
        with self.assertRaises(SystemExit) as caught, contextlib.redirect_stdout(io.StringIO()):
            derive.main([str(self.runs), str(self.root / "derived")] if argv is None else argv)
        self.assertIn(text, str(caught.exception))

    def edit(self, folder, name, change, reseal=True):
        path = folder / "public" / name
        rows = read_csv(path)
        header = list(rows[0].keys())
        rows = change(rows)
        write_csv(path, header, [[r[h] for h in header] for r in rows])
        if reseal:
            seal(folder)

    def edit_status(self, folder, change):
        path = folder / "status.json"
        status = json.loads(path.read_text(encoding="utf-8"))
        change(status)
        path.write_text(json.dumps(status), encoding="utf-8")

    def derived(self, name):
        return read_csv(self.root / "derived" / name)

    # known aggregates

    def test_known_aggregates(self):
        log = self.run_derive()
        self.assertIn("bit-identical", log)
        cells = {(r["scope"], r["network"], r["cell"]): r for r in self.derived("dev_cells_mean.csv")}
        r = cells[("p4-36", "AttackNetV1", "E00")]
        self.assertEqual((r["apcer_05_mean_pp"], r["bpcer_05_mean_pp"], r["acer_05_mean_pp"]), ("1.166667", "0.333333", "0.750000"))
        r = cells[("p4-36", "AttackNetV1", "E10")]                   # changes 2, 2 and 0: two units of three
        self.assertEqual((r["decisions_changed_05_vs_e00_total"], r["units_with_decisions_changed"]), ("4", "2"))
        self.assertEqual(cells[("p4-36", "AttackNetV2_2", "E01")]["layers_reused"], "2")
        effects = {(r["scope"], r["network"], r["metric"], r["effect"]): r for r in self.derived("dev_effects.csv")}
        r = effects[("p4-36", "AttackNetV1", "apcer_05", "augmentation")]
        self.assertEqual((r["mean_pp"], r["min_pp"], r["max_pp"], r["units_nonzero"], r["units_positive"], r["units_negative"]),
                         ("-0.333333", "-1.000000", "0.000000", "1", "0", "1"))
        r = effects[("p4-36", "AttackNetV2_2", "acer_05", "interaction")]
        self.assertEqual((r["mean_pp"], r["units_nonzero"]), ("0.000000", "0"))
        mc = {(r["network"], r["metric"], r["effect"]): r for r in self.derived("montecarlo_summary.csv")}
        r = mc[("AttackNetV1", "apcer_05", "augmentation")]
        self.assertEqual((r["mean_effect_pp"], r["h_bar_pp"], r["abs_h_bar_half_pp"], r["s_mc_pp"], r["ratio_abs_mean_to_s_mc"],
                          r["mean_within_view_variability"], r["units_within"], r["units_not_within"], r["units_na"]),
                         ("-0.333333", "0.166667", "0.083333", "0.144338", "2.3094", "0", "2", "1", "0"))
        r = mc[("AttackNetV1", "bpcer_05", "dropout")]
        self.assertEqual((r["s_mc_pp"], r["ratio_abs_mean_to_s_mc"], r["mean_within_view_variability"], r["units_within"],
                          r["units_na"]), ("0.000000", "NA", "NA", "2", "1"))
        r = mc[("AttackNetV2_1", "apcer_05", "augmentation")]           # s_MC about 1.2e-9: 0.000000 pp, not NA
        self.assertEqual((r["s_mc_pp"], r["ratio_abs_mean_to_s_mc"] == "NA", r["mean_within_view_variability"],
                          r["units_within"], r["units_not_within"], r["units_na"]), ("0.000000", False, "0", "2", "1", "0"))
        self.assertEqual(len(self.derived("montecarlo_summary.csv")), 27)
        layers = {(r["scope"], r["network"], r["cell"], r["layer"]): r for r in self.derived("layers_summary.csv")}
        r = layers[("p4-36", "AttackNetV1", "E01", "bn1_1")]          # median of 0.05, 0.2 and 0.45 (the mean is 0.2333)
        self.assertEqual((r["units"], r["units_reused"], r["median_var_ratio_median"], r["median_mean_shift_median"]),
                         ("3", "3", "0.9", "0.2"))
        self.assertEqual(layers[("p4-36", "AttackNetV1", "E01", "bn2_1")]["units_reused"], "0")
        r = layers[("p12-36", "AttackNetV1", "E00", "bn_dense")]
        self.assertEqual((r["median_vs_e00_var_ratio_median"], r["units_nan_vs_e00_var_ratio_median"]), ("NA", "3"))
        self.assertIn("rows where the cell and E00 both have var_ratio_min 0.0: 90, of which nan: 90", log)
        self.assertIn("reused exactly on bn1_1 and bn1_final of E01 and E11 in layers.csv (108 rows)", log)
        # the log-only counters: values bit for bit, NA pairs, residues of rounding and ratios below 1e-9
        self.assertIn("recomputed numeric values: 723, all within 1e-12 absolute, bit-identical: 723; fields NA as recorded "
                      "and as recomputed: 141", log)
        self.assertIn("(243 values); recorded effects different from 0 but within 1e-12 of it: 12 (largest 3e-18)", log)
        self.assertIn("(81 values); recorded effects different from 0 but within 1e-12 of it: 5 (largest 3e-18)", log)
        self.assertIn("recorded ratios: NA 60, 0 7, non-zero 41; above 1e-9: 37, from 1.52e-09 to 8.66e+06; below 1e-9: 4 "
                      "(AttackNetV1 acer_05 interaction mean: ratio 2.0030861316495462e-16", log)
        self.assertIn("(AttackNetV2_1 acer_05 interaction mean: ratio 6.259644161306272e-10, effect -7.228014483236697e-19) "
                      "(AttackNetV2_1 bpcer_05 augmentation v2_1-p4_AttackNetV2_1_fold3_seed42: ratio 4.3301270189221936e-10, "
                      "effect 5e-19); smallest non-zero s_MC 1.155e-09", log)
        runs = {r["scope"]: r for r in self.derived("runs_summary.csv")}
        self.assertEqual((runs["p4-36"]["wall_over_cap"], runs["p12-36"]["status"]), ("0.167", "PASS"))

    def test_label_boundary_is_within(self):
        self.run_derive()
        rows = read_csv(self.p4 / "public" / "montecarlo.csv")
        unit = [r for r in rows if (r["network"], r["metric"], r["effect"], r["level"])
                == ("AttackNetV2_2", "bpcer_05", "augmentation", "v2_2-p4_AttackNetV2_2_fold1_seed42")][0]
        self.assertEqual((unit["effect_value"], unit["s_mc"], unit["ratio_to_s_mc"], unit["within_view_variability"]),
                         ("0.25", "0.125", "2.0", "1"))
        mc = {(r["network"], r["metric"], r["effect"]): r for r in self.derived("montecarlo_summary.csv")}
        r = mc[("AttackNetV2_2", "bpcer_05", "augmentation")]
        self.assertEqual((r["ratio_abs_mean_to_s_mc"], r["mean_within_view_variability"], r["units_within"]), ("2.0000", "1", "3"))

    def test_controls_summary(self):
        self.run_derive()
        rows = {(r["scope"], r["control"], r["field"]): r for r in self.derived("controls_summary.csv")}
        self.assertEqual(rows[("p4-36", "masks_E01", "max_deviation_over_band (maximum)")]["value"], "0.2500")
        self.assertEqual(rows[("p4-36", "masks_E01", "pass")]["rows"], "27")
        self.assertEqual(rows[("p12-36", "masks_E11", "pass")]["rows"], "9")
        self.assertEqual(rows[("p4-36", "baseline", "max_abs_diff (maximum)")]["value"], "1e-07")
        self.assertEqual(rows[("p4-36", "baseline", "identical (rows true)")]["value"], "6")
        self.assertEqual(rows[("p12-36", "weights", "unchanged (rows true)")]["value"], "9")
        self.assertEqual(rows[("p4-36", "determinism", "pass")]["rows_passed"], "3")

    def test_units_across_runs(self):
        log = self.run_derive()
        rows = {(r["network"], r["fold"], r["seed"]): r for r in self.derived("units_across_runs.csv")}
        self.assertEqual(len(rows), 9)
        cols = ("restored_epoch_p4-36", "restored_epoch_p12-36", "same_restored_epoch", "same_cell_rows_except_run",
                "same_layer_rows_except_run", "same_trainable_sha256", "same_checkpoint_sha256")
        self.assertEqual([rows[("AttackNetV1", "1", "42")][c] for c in cols], ["3", "3", "1", "1", "1", "1", "0"])
        self.assertEqual([rows[("AttackNetV1", "2", "42")][c] for c in cols], ["3", "7", "0", "0", "0", "0", "0"])
        self.assertEqual([rows[("AttackNetV2_2", "2", "42")][c] for c in cols], ["3", "3", "1", "1", "1", "1", "0"])
        self.assertIn("AttackNetV1: 3 units; equal restored epoch 2; cell rows identical 2", log)

    def test_registered_estimates(self):
        self.assertEqual(derive.ESTIMATE, {"p4-36": 77886.8, "p12-36": 42311.6})

    # the 27 stop conditions, in the order of derive.py

    def test_stop_01_recomputed_effect_not_matching(self):
        col = derive.EFFECT_COLUMNS["augmentation"]
        self.edit(self.p4, "effects.csv", lambda rows: [{**r, col: "-0.0075"} if i == 4 else r for i, r in enumerate(rows)])
        self.assert_stops("effects.csv ('AttackNetV1', '1', '42') 101-104 apcer_05 augmentation: recorded")

    def test_stop_01_recomputed_montecarlo_not_matching(self):
        self.edit(self.p4, "montecarlo.csv",
                  lambda rows: [{**r, "s_mc": repr(float(r["s_mc"]) + 1e-6)} if r["level"] == "mean" and r["network"] == "AttackNetV1"
                                and r["metric"] == "apcer_05" and r["effect"] == "augmentation" else r for r in rows])
        self.assert_stops("montecarlo.csv AttackNetV1 apcer_05 augmentation mean s_mc")

    def test_stop_02_scope_not_registered(self):
        self.edit_status(self.p12, lambda s: s["scope"].update(name="p8-36"))
        self.assert_stops("scope 'p8-36' is not one of")

    def test_stop_03_file_not_matching_sha256sums(self):
        (self.p4 / "public" / "cells.csv").write_text("changed\n", encoding="utf-8")
        self.assert_stops("public/cells.csv does not match public/SHA256SUMS")

    def test_stop_04_sha256sums_not_matching_status(self):
        self.edit_status(self.p4, lambda s: s.update(public_sha256sums_sha256="0" * 64))
        self.assert_stops("public/SHA256SUMS does not match public_sha256sums_sha256 of status.json")

    def test_stop_05_run_log_not_matching_status(self):
        (self.p12 / "run.log").write_text("RESULT: PASS (trial)\nchanged\n", encoding="utf-8")
        self.assert_stops("run.log does not match run_log_sha256 of status.json")

    def test_stop_06_status_not_pass_at_attempt_1(self):
        self.edit_status(self.p12, lambda s: s.update(attempt={"attempt": 2, "previous": ["x"]}))
        self.assert_stops("not PASS at attempt 1")

    def test_stop_07_missing_complete_unit(self):
        self.edit_status(self.p4, lambda s: s.update(complete_units=s["complete_units"][:-1]))
        self.assert_stops("8 complete units of 9")

    def test_stop_08_unit_label(self):
        def change(s):
            s["scope"]["units"][0] = s["scope"]["units"][0].replace("v1-p4_", "v2_1-p4_")
            s["complete_units"] = list(s["scope"]["units"])
        self.edit_status(self.p4, change)
        self.assert_stops("unexpected unit label v2_1-p4_AttackNetV1_fold1_seed42")

    def row_count(self, folder, name, text):
        self.edit(folder, name, lambda rows: rows[:-1])
        self.assert_stops(f"{name} has {text}")

    def test_stop_09_row_count_cells(self):
        self.row_count(self.p4, "cells.csv", "89 rows, expected 90")

    def test_stop_09_row_count_effects(self):
        self.row_count(self.p4, "effects.csv", "80 rows, expected 81")

    def test_stop_09_row_count_montecarlo(self):
        self.row_count(self.p4, "montecarlo.csv", "107 rows, expected 108")

    def test_stop_09_row_count_layers(self):
        self.row_count(self.p12, "layers.csv", "179 rows, expected 180")

    def test_stop_09_row_count_controls(self):
        self.row_count(self.p12, "controls.csv", "71 rows, expected 72")

    def test_stop_10_units_of_status_and_tables(self):
        def change(s):
            s["scope"]["units"][-1] = "v2_2-p12_AttackNetV2_2_fold4_seed42"
            s["complete_units"] = list(s["scope"]["units"])
        self.edit_status(self.p12, change)
        self.assert_stops("the units of cells.csv are not the 9 units of the scope")

    def test_stop_10_run_column(self):
        self.edit(self.p4, "layers.csv", lambda rows: [{**r, "run": "anet_v1_p9"} if i == 0 else r for i, r in enumerate(rows)])
        self.assert_stops("the units of layers.csv are not the 9 units of the scope")

    def test_stop_11_missing_cell_row(self):
        def change(rows):
            key = ("AttackNetV1", "1", "E10")
            first = [r for r in rows if (r["network"], r["fold"], r["cell"]) == key and r["views"] == "all"][0]
            return [dict(first) if (r["network"], r["fold"], r["cell"]) == key and r["views"] == "101-104" else r for r in rows]
        self.edit(self.p4, "cells.csv", change)
        self.assert_stops("unit ('AttackNetV1', '1', '42') has no row E10 101-104 in cells.csv")

    def test_stop_12_development_frames(self):
        self.edit(self.p12, "cells.csv", lambda rows: [{**r, "n_attack": "199"} if i == 3 else r for i, r in enumerate(rows)])
        self.assert_stops("development frames per row")

    def test_stop_13_failed_control(self):
        self.edit(self.p12, "controls.csv", lambda rows: [{**r, "pass": "0"} if i == 1 else r for i, r in enumerate(rows)])
        self.assert_stops("1 control rows not passed, first baseline")

    def test_stop_14_duplicate_effects_row(self):
        self.edit(self.p4, "effects.csv", lambda rows: [dict(rows[0]) if i == 1 else r for i, r in enumerate(rows)])
        self.assert_stops("duplicate row ('AttackNetV1', '1', '42', 'all', 'acer_05') in effects.csv")

    def test_stop_15_missing_effects_row(self):
        self.edit(self.p4, "effects.csv", lambda rows: [{**r, "views": "101-108"} if i == 4 else r for i, r in enumerate(rows)])
        self.assert_stops("no row 101-104 apcer_05 for unit ('AttackNetV1', '1', '42') in effects.csv")

    def test_stop_16_duplicate_montecarlo_row(self):
        self.edit(self.p4, "montecarlo.csv", lambda rows: [dict(rows[0]) if i == 1 else r for i, r in enumerate(rows)])
        self.assert_stops("duplicate rows in montecarlo.csv")

    def test_stop_17_missing_montecarlo_row(self):
        self.edit(self.p4, "montecarlo.csv", lambda rows: [{**r, "level": "average"} if r["level"] == "mean" else r for r in rows])
        self.assert_stops("no montecarlo.csv row AttackNetV1 acer_05 augmentation mean")

    def test_stop_18_montecarlo_units_field(self):
        self.edit(self.p4, "montecarlo.csv", lambda rows: [{**r, "units": "2"} if r["level"] == "mean" else r for r in rows])
        self.assert_stops("montecarlo.csv AttackNetV1 acer_05 augmentation mean: units 2, expected 3")

    def test_stop_19_montecarlo_label(self):
        self.edit(self.p4, "montecarlo.csv",
                  lambda rows: [{**r, "within_view_variability": "1"} if r["level"] == "mean" and r["network"] == "AttackNetV1"
                                and r["metric"] == "bpcer_05" and r["effect"] == "dropout" else r for r in rows])
        self.assert_stops("label 1, recomputed NA")

    def test_stop_20_layers_reused_in_cells(self):
        self.edit(self.p12, "cells.csv", lambda rows: [{**r, "layers_reused": "1"} if r["cell"] == "E01" else r for r in rows])
        self.assert_stops("AttackNetV1 fold 1 seed 42 E01 all: layers_reused 1, expected 2")

    def test_stop_21_reused_flag_in_layers(self):
        self.edit(self.p12, "layers.csv", lambda rows: [{**r, "reused": "1"} if (r["cell"], r["layer"]) == ("E01", "bn2_1")
                                                        else r for r in rows])
        self.assert_stops("AttackNetV1 fold 1 seed 42 E01 all bn2_1: reused 1, expected 0")

    def test_stop_22_reused_row_not_equal_to_reference(self):
        self.edit(self.p4, "layers.csv",
                  lambda rows: [{**r, "var_ratio_median": "0.95"} if (r["network"], r["fold"], r["cell"], r["views"], r["layer"])
                                == ("AttackNetV2_1", "1", "E11", "105-108", "bn1_final") else r for r in rows])
        self.assert_stops("AttackNetV2_1 fold 1 seed 42 E11 105-108 bn1_final differs from its reference cell E10 in "
                          "var_ratio_median")

    def test_stop_22_reused_row_vs_e00_var_ratio(self):
        self.edit(self.p4, "layers.csv",
                  lambda rows: [{**r, "vs_e00_var_ratio_median": "1.5"} if (r["network"], r["fold"], r["cell"], r["views"], r["layer"])
                                == ("AttackNetV1", "2", "E11", "101-104", "bn1_1") else r for r in rows])
        self.assert_stops("AttackNetV1 fold 2 seed 42 E11 101-104 bn1_1 differs from its reference cell E10 in "
                          "vs_e00_var_ratio_median")

    def test_stop_22_reused_row_vs_e00_mean_shift(self):
        self.edit(self.p12, "layers.csv",
                  lambda rows: [{**r, "vs_e00_mean_shift_median": "0.5"} if (r["network"], r["fold"], r["cell"], r["views"], r["layer"])
                                == ("AttackNetV2_2", "3", "E01", "all", "bn1_final") else r for r in rows])
        self.assert_stops("AttackNetV2_2 fold 3 seed 42 E01 all bn1_final differs from its reference cell E00 in "
                          "vs_e00_mean_shift_median")

    def test_stop_23_non_finite_layer_value(self):
        self.edit(self.p4, "layers.csv", lambda rows: [{**r, "mean_shift_median": "nan"} if i == 2 else r for i, r in enumerate(rows)])
        self.assert_stops("non-finite mean_shift_median in layers.csv for ('AttackNetV1', 'E00', 'bn2_1')")

    def test_stop_24_different_units_in_the_two_runs(self):
        shutil.rmtree(self.p12)
        build_run(self.p12, "p12-36", False, UNITS[:-1] + [("AttackNetV2_2", "3", "43")])
        self.assert_stops("the two runs do not have the same network, fold and seed units")

    def test_stop_25_same_trainable_hash_with_different_rows(self):
        def same_hash(rows):
            for r in rows:
                if r["control"] == "weights" and (r["network"], r["fold"]) == ("AttackNetV1", "2"):
                    d = json.loads(r["detail"])
                    d["trainable_sha256"] = weights_hash("p4-36", (r["network"], r["fold"], r["seed"]))
                    r["detail"] = json.dumps(d)
            return rows
        self.edit(self.p12, "controls.csv", same_hash)
        self.assert_stops("same recorded SHA-256 of the trainable weights in the two runs, but different rows")

    def test_stop_26_not_one_run_per_scope(self):
        shutil.rmtree(self.p12)
        self.assert_stops("expected one run per scope ['p12-36', 'p4-36'], found ['p4-36']")

    def test_stop_27_usage(self):
        self.assert_stops("usage: python derive.py <runs folder> <output folder>", argv=[str(self.runs)])


if __name__ == "__main__":
    result = unittest.main(exit=False, verbosity=2).result
    print(f"tests run: {result.testsRun}, failures: {len(result.failures)}, errors: {len(result.errors)}, "
          f"skipped: {len(result.skipped)}")
    print("RESULT: " + ("PASS" if result.wasSuccessful() else "FAIL"))
    sys.exit(0 if result.wasSuccessful() else 1)
