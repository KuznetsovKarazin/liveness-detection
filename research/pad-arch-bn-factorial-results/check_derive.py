"""Synthetic checks of derive.py: known aggregates on a small fixture, and a test for each of its 26 stop conditions
showing that it fires with its own message.

The fixture is written in a temporary folder: two runs in the layout of runs/<run>/ (scopes p4-24 with the Monte Carlo
halves and p12-24 without), three units per network, every file built from a few hand-chosen proportions; no real data
is read. The scopes of derive.py are replaced by a small version (6 units; 50 and 38 control rows) for the duration of
each test. The ResNet-18 proportions are binary fractions, so that one effect is exactly twice its s_MC and the label
boundary of NOTE.md section 6.4 (at most 2 x s_MC is within) is tested without rounding.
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

TINY = {"p4-24": {"patience": 4, "halves": True, "units": 6, "controls": 50},
        "p12-24": {"patience": 12, "halves": False, "units": 6, "controls": 38}}
UNITS = [("LivenessNet", "1", "42"), ("ResNet-18", "1", "42"), ("LivenessNet", "2", "42"), ("ResNet-18", "2", "42"),
         ("LivenessNet", "3", "42"), ("ResNet-18", "3", "42")]
# (APCER, BPCER) at 0.5 per network, unit index and cell, views all; ResNet-18 E01 and E11 are copies of E00 and E10.
LIVENESSNET = [{"E00": (0.01, 0.0), "E10": (0.0, 0.0), "E01": (0.01, 0.005), "E11": (0.005, 0.005)},
               {"E00": (0.02, 0.01), "E10": (0.02, 0.0), "E01": (0.02, 0.01), "E11": (0.01, 0.0)},
               {"E00": (0.0, 0.0), "E10": (0.0, 0.0), "E01": (0.0, 0.0), "E11": (0.0, 0.005)}]
RESNET = {"E00": (0.5, 0.0), "E10": (0.5, 0.25)}
MASKS = (260, 245, 250)                         # zeros of 1000 values at rate 0.25, band 40: deviations 0.25, 0.125, 0
BASELINE_DIFF = (0.0, 1e-07, 0.0)


def cell_text(v):
    if v is None:
        return "NA"
    if isinstance(v, bool):
        return "1" if v else "0"
    return repr(v) if isinstance(v, float) else str(v)


def values_for(net, i, cell, views):
    if net == "ResNet-18":
        a, b = RESNET["E10" if cell in ("E10", "E11") else "E00"]
        if cell in ("E10", "E11") and views == "105-108":
            b = 0.0                                          # H_u = 0.25 = 2 x s_MC in every unit (BPCER)
        return a, b
    a, b = LIVENESSNET[i][cell]
    if (i, cell, views) == (0, "E10", "101-104"):
        a = 0.005                                            # the one LivenessNet half that differs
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
    """The same trainable weights in the two runs, except LivenessNet fold 2 at patience 12 (a different restored epoch)."""
    other = scope == "p12-24" and unit[:2] == ("LivenessNet", "2")
    return f"trainable-{'-'.join(unit)}" + ("-p12" if other else "")


def control_rows(run, scope, halves, units):
    rows = []
    firsts = {}
    for unit in units:
        net, i = unit[0], int(unit[1]) - 1
        firsts.setdefault(net, unit)
        rows.append([run, *unit, "structure", "1", json.dumps({"pass": True, "chain": net == "LivenessNet"})])
        rows.append([run, *unit, "baseline", "1", json.dumps({"pass": True, "max_abs_diff": BASELINE_DIFF[i],
                                                              "identical": BASELINE_DIFF[i] == 0.0, "discordant_05": 0})])
        rows.append([run, *unit, "E00", "1", json.dumps({"statistics": {"identical": True, "max_abs_diff": 0.0, "outside": 0},
                                                         "pass": True})])
        rows.append([run, *unit, "weights", "1", json.dumps({"trainable_sha256": weights_hash(scope, unit), "unchanged": True,
                                                             "checkpoint_sha256": f"checkpoint-{scope}-{'-'.join(unit)}"})])
        if net == "LivenessNet":
            rows.append([run, *unit, "E00_chain", "1", json.dumps({"pass": True})])
            mask = {"dropout1": {"zeros": MASKS[i], "values": 1000, "rate": 0.25, "band": 40.0, "pass": True}}
            for c in ("E01", "E11"):
                for v in ["all"] + (list(derive.HALVES) if halves else []):
                    rows.append([run, *unit, f"masks_{c}_{v}", "1", json.dumps(mask)])
    for net, unit in firsts.items():
        for c in ("E01", "E11"):
            rows.append([run, *unit, f"duplicates_{c}", "1", json.dumps({"statistics": {"identical": True, "max_abs_diff": 0.0},
                                                                         "pass": True})])
    rows.append([run, *firsts["LivenessNet"], "determinism", "1", json.dumps({"statistics_identical": True, "pass": True})])
    return rows


def build_run(folder, scope, halves, units=UNITS):
    patience = TINY[scope]["patience"]
    run = f"nuaa_patience_{patience}"
    public = folder / "public"
    public.mkdir(parents=True)
    views_all = ["all"] + (list(derive.HALVES) if halves else [])
    cells, metric = [], {}
    for net, fold, seed in units:
        i = int(fold) - 1
        other = scope == "p12-24" and (net, fold) == ("LivenessNet", "2")
        for c in derive.CELLS:
            for v in (["all"] if c == "E00" else views_all):
                a, b = values_for(net, i, c, v)
                e00 = values_for(net, i, "E00", "all")
                changed = round(abs(a - e00[0]) * 200 + abs(b - e00[1]) * 200)
                metric[(net, fold, seed, c, v)] = {"apcer_05": a, "bpcer_05": b, "acer_05": (a + b) / 2}
                reused = 0 if c in ("E00", "E10") else derive.LAYERS[net] if net == "ResNet-18" else 2
                cells.append([run, net, fold, seed, c, v, 400, 200, 200, a, b, (a + b) / 2, 200, 0.98 if other else 0.99,
                              0.1, 0.98, 0.5, 0.0, 0.0, changed, 0.99, 0.01, reused, 7 if other else 3, 0.4])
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
                effects.append([cell_text(y) for y in [run, net, fold, seed, v, m, *eff]])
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
                    for u, x, h in zip(group, xs, hs):
                        mc.append([run, net, m, e, f"p{patience}_{u[0]}_fold{u[1]}_seed{u[2]}", 1, x, h, None, s, *judge(x)])
                    mean, hbar = sum(xs) / len(xs), sum(hs) / len(hs)
                    mc.append([run, net, m, e, "mean", len(group), mean, hbar, abs(hbar) / 2, s, *judge(mean)])
    write_csv(public / "montecarlo.csv", ["run", "network", "metric", "effect", "level", "units", "effect_value", "h_halves",
                                          "abs_h_bar_half", "s_mc", "ratio_to_s_mc", "within_view_variability"],
              [[cell_text(x) for x in r] for r in mc])
    layers = []
    for net, fold, seed in units:
        other = scope == "p12-24" and (net, fold) == ("LivenessNet", "2")
        for c in derive.CELLS:
            for v in (["all"] if c == "E00" else views_all):
                for k in range(derive.LAYERS[net]):
                    reused = c in ("E01", "E11") and (net == "ResNet-18" or k < 2)
                    zero = (net, k) == ("LivenessNet", 4)            # a zero-variance channel in every cell: 0/0 is nan
                    vs = float("nan") if zero else 1.0 + k / 10
                    layers.append([run, net, fold, seed, c, v, f"bn{k}", reused, 101 if other else 100, 8,
                                   0.0 if zero else 0.5, 0.9 + k / 100, 2.0, 0.0, 0.05 * int(fold) ** 2, 0.3, vs, 0.01 * k,
                                   0.0, 0.0])
    write_csv(public / "layers.csv", ["run", "network", "fold", "seed", "cell", "views", "layer", "reused", "count",
                                      "views_used", "var_ratio_min", "var_ratio_median", "var_ratio_max", "mean_shift_min",
                                      "mean_shift_median", "mean_shift_max", "vs_e00_var_ratio_median",
                                      "vs_e00_mean_shift_median", "consistency_max_abs_diff_mean",
                                      "consistency_max_abs_diff_var"],
              [[cell_text(x) for x in r] for r in layers])
    write_csv(public / "controls.csv", ["run", "network", "fold", "seed", "control", "pass", "detail"],
              control_rows(run, scope, halves, units))
    (folder / "run.log").write_text("RESULT: PASS (trial)\n", encoding="utf-8")
    labels = [f"p{patience}_{n}_fold{f}_seed{s}" for n, f, s in units]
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
        self.p4, self.p12 = self.runs / "A-p4-24", self.runs / "B-p12-24"
        build_run(self.p4, "p4-24", True)
        build_run(self.p12, "p12-24", False)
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
        r = cells[("p4-24", "LivenessNet", "E00")]
        self.assertEqual((r["apcer_05_mean_pp"], r["bpcer_05_mean_pp"], r["acer_05_mean_pp"]), ("1.000000", "0.333333", "0.666667"))
        r = cells[("p4-24", "LivenessNet", "E10")]                   # changes 2, 2 and 0: two units of three
        self.assertEqual((r["decisions_changed_05_vs_e00_total"], r["units_with_decisions_changed"]), ("4", "2"))
        self.assertEqual(cells[("p4-24", "ResNet-18", "E01")]["layers_reused"], "20")
        effects = {(r["scope"], r["network"], r["metric"], r["effect"]): r for r in self.derived("dev_effects.csv")}
        r = effects[("p4-24", "LivenessNet", "apcer_05", "augmentation")]
        self.assertEqual((r["mean_pp"], r["min_pp"], r["max_pp"], r["units_nonzero"], r["units_positive"], r["units_negative"]),
                         ("-0.333333", "-1.000000", "0.000000", "1", "0", "1"))
        r = effects[("p4-24", "ResNet-18", "acer_05", "interaction")]
        self.assertEqual((r["mean_pp"], r["units_nonzero"]), ("0.000000", "0"))
        mc = {(r["network"], r["metric"], r["effect"]): r for r in self.derived("montecarlo_summary.csv")}
        r = mc[("LivenessNet", "apcer_05", "augmentation")]
        self.assertEqual((r["mean_effect_pp"], r["h_bar_pp"], r["abs_h_bar_half_pp"], r["s_mc_pp"], r["ratio_abs_mean_to_s_mc"],
                          r["mean_within_view_variability"], r["units_within"], r["units_not_within"], r["units_na"]),
                         ("-0.333333", "0.166667", "0.083333", "0.144338", "2.3094", "0", "2", "1", "0"))
        r = mc[("LivenessNet", "bpcer_05", "dropout")]
        self.assertEqual((r["s_mc_pp"], r["ratio_abs_mean_to_s_mc"], r["mean_within_view_variability"], r["units_within"],
                          r["units_na"]), ("0.000000", "NA", "NA", "2", "1"))
        self.assertEqual(len(self.derived("montecarlo_summary.csv")), 18)
        layers = {(r["scope"], r["network"], r["cell"], r["layer"]): r for r in self.derived("layers_summary.csv")}
        r = layers[("p4-24", "LivenessNet", "E01", "bn1")]          # median of 0.05, 0.2 and 0.45 (the mean is 0.2333)
        self.assertEqual((r["units"], r["units_reused"], r["median_var_ratio_median"], r["median_mean_shift_median"]),
                         ("3", "3", "0.91", "0.2"))
        r = layers[("p12-24", "LivenessNet", "E00", "bn4")]
        self.assertEqual((r["median_vs_e00_var_ratio_median"], r["units_nan_vs_e00_var_ratio_median"]), ("NA", "3"))
        self.assertIn("rows where the cell and E00 both have var_ratio_min 0.0: 30, of which nan: 30", log)
        runs = {r["scope"]: r for r in self.derived("runs_summary.csv")}
        self.assertEqual((runs["p4-24"]["wall_over_cap"], runs["p12-24"]["status"]), ("0.167", "PASS"))

    def test_label_boundary_is_within(self):
        self.run_derive()
        rows = read_csv(self.p4 / "public" / "montecarlo.csv")
        unit = [r for r in rows if (r["network"], r["metric"], r["effect"], r["level"])
                == ("ResNet-18", "bpcer_05", "augmentation", "p4_ResNet-18_fold1_seed42")][0]
        self.assertEqual((unit["effect_value"], unit["s_mc"], unit["ratio_to_s_mc"], unit["within_view_variability"]),
                         ("0.25", "0.125", "2.0", "1"))
        mc = {(r["network"], r["metric"], r["effect"]): r for r in self.derived("montecarlo_summary.csv")}
        r = mc[("ResNet-18", "bpcer_05", "augmentation")]
        self.assertEqual((r["ratio_abs_mean_to_s_mc"], r["mean_within_view_variability"], r["units_within"]), ("2.0000", "1", "3"))

    def test_controls_summary(self):
        self.run_derive()
        rows = {(r["scope"], r["control"], r["field"]): r for r in self.derived("controls_summary.csv")}
        self.assertEqual(rows[("p4-24", "masks_E01", "max_deviation_over_band (maximum)")]["value"], "0.2500")
        self.assertEqual(rows[("p4-24", "masks_E01", "pass")]["rows"], "9")
        self.assertEqual(rows[("p12-24", "masks_E11", "pass")]["rows"], "3")
        self.assertEqual(rows[("p4-24", "baseline", "max_abs_diff (maximum)")]["value"], "1e-07")
        self.assertEqual(rows[("p4-24", "baseline", "identical (rows true)")]["value"], "4")
        self.assertEqual(rows[("p12-24", "weights", "unchanged (rows true)")]["value"], "6")
        self.assertEqual(rows[("p4-24", "determinism", "pass")]["rows_passed"], "1")

    def test_units_across_runs(self):
        log = self.run_derive()
        rows = {(r["network"], r["fold"], r["seed"]): r for r in self.derived("units_across_runs.csv")}
        self.assertEqual(len(rows), 6)
        cols = ("restored_epoch_p4-24", "restored_epoch_p12-24", "same_restored_epoch", "same_cell_rows_except_run",
                "same_layer_rows_except_run", "same_trainable_sha256", "same_checkpoint_sha256")
        self.assertEqual([rows[("LivenessNet", "1", "42")][c] for c in cols], ["3", "3", "1", "1", "1", "1", "0"])
        self.assertEqual([rows[("LivenessNet", "2", "42")][c] for c in cols], ["3", "7", "0", "0", "0", "0", "0"])
        self.assertEqual([rows[("ResNet-18", "2", "42")][c] for c in cols], ["3", "3", "1", "1", "1", "1", "0"])
        self.assertIn("LivenessNet: 3 units; equal restored epoch 2; cell rows identical 2", log)

    def test_registered_estimates(self):
        self.assertEqual(derive.ESTIMATE, {"p4-24": 55364.1, "p12-24": 30205.7})

    # the 26 stop conditions, in the order of derive.py

    def test_stop_01_recomputed_effect_not_matching(self):
        col = derive.EFFECT_COLUMNS["augmentation"]
        self.edit(self.p4, "effects.csv", lambda rows: [{**r, col: "-0.0075"} if i == 4 else r for i, r in enumerate(rows)])
        self.assert_stops("effects.csv ('LivenessNet', '1', '42') 101-104 apcer_05 augmentation: recorded")

    def test_stop_01_recomputed_montecarlo_not_matching(self):
        self.edit(self.p4, "montecarlo.csv",
                  lambda rows: [{**r, "s_mc": repr(float(r["s_mc"]) + 1e-6)} if r["level"] == "mean" and r["network"] == "LivenessNet"
                                and r["metric"] == "apcer_05" and r["effect"] == "augmentation" else r for r in rows])
        self.assert_stops("montecarlo.csv LivenessNet apcer_05 augmentation mean s_mc")

    def test_stop_02_scope_not_registered(self):
        self.edit_status(self.p12, lambda s: s["scope"].update(name="p8-24"))
        self.assert_stops("scope 'p8-24' is not one of")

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
        self.assert_stops("5 complete units of 6")

    def test_stop_08_unit_label_prefix(self):
        def change(s):
            s["scope"]["units"][0] = s["scope"]["units"][0].replace("p4_", "p5_")
            s["complete_units"] = list(s["scope"]["units"])
        self.edit_status(self.p4, change)
        self.assert_stops("unexpected unit label p5_LivenessNet_fold1_seed42")

    def row_count(self, folder, name, scope_text):
        self.edit(folder, name, lambda rows: rows[:-1])
        self.assert_stops(f"{name} has {scope_text}")

    def test_stop_09_row_count_cells(self):
        self.row_count(self.p4, "cells.csv", "59 rows, expected 60")

    def test_stop_09_row_count_effects(self):
        self.row_count(self.p4, "effects.csv", "53 rows, expected 54")

    def test_stop_09_row_count_montecarlo(self):
        self.row_count(self.p4, "montecarlo.csv", "71 rows, expected 72")

    def test_stop_09_row_count_layers(self):
        self.row_count(self.p12, "layers.csv", "299 rows, expected 300")

    def test_stop_09_row_count_controls(self):
        self.row_count(self.p12, "controls.csv", "37 rows, expected 38")

    def test_stop_10_units_of_status_and_tables(self):
        def change(s):
            s["scope"]["units"][-1] = "p12_ResNet-18_fold4_seed42"
            s["complete_units"] = list(s["scope"]["units"])
        self.edit_status(self.p12, change)
        self.assert_stops("the units of cells.csv are not the 6 units of the scope")

    def test_stop_10_run_column(self):
        self.edit(self.p4, "layers.csv", lambda rows: [{**r, "run": "nuaa_patience_9"} if i == 0 else r for i, r in enumerate(rows)])
        self.assert_stops("the units of layers.csv are not the 6 units of the scope")

    def test_stop_11_missing_cell_row(self):
        def change(rows):
            first = [r for r in rows if (r["network"], r["fold"], r["cell"], r["views"]) == ("LivenessNet", "1", "E10", "all")][0]
            return [dict(first) if (r["network"], r["fold"], r["cell"], r["views"]) == ("LivenessNet", "1", "E10", "101-104")
                    else r for r in rows]
        self.edit(self.p4, "cells.csv", change)
        self.assert_stops("unit ('LivenessNet', '1', '42') has no row E10 101-104 in cells.csv")

    def test_stop_12_development_frames(self):
        self.edit(self.p12, "cells.csv", lambda rows: [{**r, "n_attack": "199"} if i == 3 else r for i, r in enumerate(rows)])
        self.assert_stops("development frames per row")

    def test_stop_13_failed_control(self):
        self.edit(self.p12, "controls.csv", lambda rows: [{**r, "pass": "0"} if i == 1 else r for i, r in enumerate(rows)])
        self.assert_stops("1 control rows not passed, first baseline")

    def test_stop_14_duplicate_effects_row(self):
        self.edit(self.p4, "effects.csv", lambda rows: [dict(rows[0]) if i == 1 else r for i, r in enumerate(rows)])
        self.assert_stops("duplicate row ('LivenessNet', '1', '42', 'all', 'acer_05') in effects.csv")

    def test_stop_15_missing_effects_row(self):
        self.edit(self.p4, "effects.csv", lambda rows: [{**r, "views": "101-108"} if i == 4 else r for i, r in enumerate(rows)])
        self.assert_stops("no row 101-104 apcer_05 for unit ('LivenessNet', '1', '42') in effects.csv")

    def test_stop_16_duplicate_montecarlo_row(self):
        self.edit(self.p4, "montecarlo.csv", lambda rows: [dict(rows[0]) if i == 1 else r for i, r in enumerate(rows)])
        self.assert_stops("duplicate rows in montecarlo.csv")

    def test_stop_17_missing_montecarlo_row(self):
        self.edit(self.p4, "montecarlo.csv", lambda rows: [{**r, "level": "average"} if r["level"] == "mean" else r for r in rows])
        self.assert_stops("no montecarlo.csv row LivenessNet acer_05 augmentation mean")

    def test_stop_18_montecarlo_units_field(self):
        self.edit(self.p4, "montecarlo.csv", lambda rows: [{**r, "units": "2"} if r["level"] == "mean" else r for r in rows])
        self.assert_stops("montecarlo.csv LivenessNet acer_05 augmentation mean: units 2, expected 3")

    def test_stop_19_montecarlo_label(self):
        self.edit(self.p4, "montecarlo.csv",
                  lambda rows: [{**r, "within_view_variability": "1"} if r["level"] == "mean" and r["network"] == "LivenessNet"
                                and r["metric"] == "bpcer_05" and r["effect"] == "dropout" else r for r in rows])
        self.assert_stops("label 1, recomputed NA")

    def test_stop_20_resnet_e01_not_equal_to_e00(self):
        self.edit(self.p12, "cells.csv", lambda rows: [{**r, "auroc": "0.5"} if (r["network"], r["cell"]) == ("ResNet-18", "E01")
                                                       else r for r in rows])
        self.assert_stops("ResNet-18 ('ResNet-18', '1', '42') E01 all differs from E00 all in auroc")

    def test_stop_21_resnet_dropout_effect_not_zero(self):
        col = derive.EFFECT_COLUMNS["dropout"]
        self.edit(self.p4, "effects.csv", lambda rows: [{**r, col: "-0.0"} if r["network"] == "ResNet-18" else r for r in rows])
        self.assert_stops("ResNet-18 1 42 all acer_05: dropout or interaction not 0")

    def test_stop_22_non_finite_layer_value(self):
        self.edit(self.p4, "layers.csv", lambda rows: [{**r, "mean_shift_median": "nan"} if i == 0 else r for i, r in enumerate(rows)])
        self.assert_stops("non-finite mean_shift_median in layers.csv for ('LivenessNet', 'E00', 'bn0')")

    def test_stop_23_different_units_in_the_two_runs(self):
        shutil.rmtree(self.p12)
        build_run(self.p12, "p12-24", False, UNITS[:-1] + [("ResNet-18", "3", "43")])
        self.assert_stops("the two runs do not have the same network, fold and seed units")

    def test_stop_24_same_trainable_hash_with_different_rows(self):
        def same_hash(rows):
            for r in rows:
                if r["control"] == "weights" and (r["network"], r["fold"]) == ("LivenessNet", "2"):
                    d = json.loads(r["detail"])
                    d["trainable_sha256"] = weights_hash("p4-24", (r["network"], r["fold"], r["seed"]))
                    r["detail"] = json.dumps(d)
            return rows
        self.edit(self.p12, "controls.csv", same_hash)
        self.assert_stops("same recorded SHA-256 of the trainable weights in the two runs, but different rows")

    def test_stop_25_not_one_run_per_scope(self):
        shutil.rmtree(self.p12)
        self.assert_stops("expected one run per scope ['p12-24', 'p4-24'], found ['p4-24']")

    def test_stop_26_usage(self):
        self.assert_stops("usage: python derive.py <runs folder> <output folder>", argv=[str(self.runs)])


if __name__ == "__main__":
    result = unittest.main(exit=False, verbosity=2).result
    print(f"tests run: {result.testsRun}, failures: {len(result.failures)}, errors: {len(result.errors)}, "
          f"skipped: {len(result.skipped)}")
    print("RESULT: " + ("PASS" if result.wasSuccessful() else "FAIL"))
    sys.exit(0 if result.wasSuccessful() else 1)
