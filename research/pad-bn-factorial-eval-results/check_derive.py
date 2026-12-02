"""Synthetic checks of derive.py: known aggregates on a small fixture, one test for each stop condition, showing that
it fires with its own message (and not with the message of an earlier check), separate tests for the clauses of the
compound conditions, and checks of the written tables (one file per registration, counts by sign and by Monte Carlo
label, interval labels at the boundaries, the count of bit-identical values, line endings).

The fixture is written in a temporary folder: a record of the evaluation in the layout of runs/<id>/ and the copies of
the inputs in the layout of inputs/, with three units (folds 1, 2 and 3, seed 42) instead of twelve, so that a mean
differs from a median; the expected values (terms of the effects, subsets, draws, labels) are written here and not
imported from derive.py; one Monte Carlo block sits exactly on the boundary |x| = 2 s_MC. The constants FOLDS, SEEDS
and INPUTS of derive.py are replaced for the duration of each test. No real data is read. Each test breaks a single
field and, where needed, recomputes the hashes (public/SHA256SUMS, status.json, INPUTS), so that the rule fires and not
the integrity check. The tests look in the messages only for phrases of the code of derive.py.
NumPy and standard library. Usage: python check_derive.py
"""
import contextlib
import copy
import csv
import hashlib
import io
import json
import math
import shutil
import sys
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import derive  # noqa: E402

FOLDS, SEEDS = ("1", "2", "3"), ("42",)
UNITS = [(f, s) for f in FOLDS for s in SEEDS]
NETS = {"arch": ("LivenessNet", "ResNet-18"), "anet": ("AttackNetV1", "AttackNetV2_1", "AttackNetV2_2")}
ALL = NETS["arch"] + NETS["anet"]
FRAMES = {"1": (6, 4), "2": (5, 5), "3": (7, 3)}           # (attack, bona fide) per fold
# expected values written here, not imported from derive.py, so that a change there cannot move the fixture with it
CELLS = ("E00", "E10", "E01", "E11")
METRICS = ("acer", "apcer", "bpcer")
EFFECTS = ("augmentation", "dropout", "interaction")
TERMS = {"augmentation": (("E10", 1), ("E00", -1)), "dropout": (("E01", 1), ("E00", -1)),
         "interaction": (("E11", 1), ("E10", -1), ("E01", -1), ("E00", 1))}
QUANTITIES = ("G(E00)", "G(E10)", "G(E01)", "G(E11)", "augmentation difference of the gaps",
              "dropout difference of the gaps", "interaction difference of the gaps")
SUBSET = {"4": "primary", "12": "descriptive"}
DRAWS = 10000
COPY_OF = {("ResNet-18", "E01"): "E00", ("ResNet-18", "E11"): "E10"}
LABELS = {"arch": ("PR #43, NOTE.md §6.1", "PR #43, NOTE.md §6.2", "PR #43 (LivenessNet, ResNet-18)"),
          "anet": ("PR #44, extension note §4", "PR #44, extension note §5 point 1",
                   "PR #44 (AttackNetV1, AttackNetV2_1, AttackNetV2_2)")}
GAP_NETS = {"arch": ("ResNet-18",), "anet": NETS["anet"]}
COMPARISON = "test effect against the development scale: a comparison across partitions, descriptive only"
# Monte Carlo block whose development s_MC is set to half of |effect| of the first unit: that unit sits exactly on
# the boundary |x| = 2 s_MC of the registered rule (label 1)
BOUNDARY = ("AttackNetV2_1", "acer", "augmentation")
INVALID = {"acer": 120, "apcer": 70, "bpcer": 80}
STARTED, FINISHED = "2026-12-02T12:44:06+0100", "2026-12-02T14:01:54+0100"
RECORD_PAIRS = {"43": {"merged_commit": "a" * 40, "head_commit": "b" * 40},
                "44": {"merged_commit": "c" * 40, "head_commit": "d" * 40}}
EPOCH = {"4": 2, "12": 5}
H = {"LivenessNet": 0.0025, "AttackNetV1": 0.0, "AttackNetV2_1": 0.005, "AttackNetV2_2": -0.0025, "ResNet-18": 0.0}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_csv(path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as h:
        w = csv.writer(h, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as h:
        return list(csv.DictReader(h))


def text(v):
    return "NA" if v is None else repr(v) if isinstance(v, float) else str(v)


def errors(net, p, fold, cell):
    """Errors (attack, bona fide) chosen by hand; ResNet-18 E01 = E00 and E11 = E10; LivenessNet p4 fold 1 E00 decides
    every frame bona fide (a one-class case)."""
    if net == "ResNet-18" and cell in ("E01", "E11"):
        cell = {"E01": "E00", "E11": "E10"}[cell]
    if (net, p, fold, cell) == ("LivenessNet", "4", "1", "E00"):
        return FRAMES["1"][0], 0
    k = ALL.index(net) + {"4": 0, "12": 1}[p] + int(fold) + CELLS.index(cell)
    na, nb = FRAMES[fold]
    return k % (na + 1), (2 * k + 1) % (nb + 1)


def metric(net, p, u, cell, m):
    na, nb = FRAMES[u[0]]
    ea, eb = errors(net, p, u[0], cell)
    return {"apcer": ea / na, "bpcer": eb / nb, "acer": (ea / na + eb / nb) / 2}[m]


def combo(terms, p, u, m):
    val = 0.0
    for c, net, cell in terms:
        val = val + c * metric(net, p, u, cell, m)
    return 100.0 * val


def eterms(net, e):
    return tuple((c, net, cell) for cell, c in TERMS[e])


def gterms(net, q):
    if q.startswith("G("):
        return ((1, net, q[2:5]), (-1, "LivenessNet", q[2:5]))
    e = q.split(" ")[0]
    return eterms(net, e) + tuple((-c, "LivenessNet", cell) for c, _, cell in eterms(net, e))


def dev_scale(net, m, e):
    """(s_MC written in montecarlo_test, half-difference h of every development unit): h the same in every unit, so
    s_MC = 100 |h| / 2; for BOUNDARY, s_MC = |x| / 2 of the first unit and h = 2 s_MC / 100."""
    if (net, m, e) == BOUNDARY:
        s = abs(combo(eterms(net, e), "4", UNITS[0], m)) / 2
        return s, 2 * s / 100.0
    h = H[net] if e != "dropout" else 0.0
    return 100.0 * abs(h) / 2, h


def mean_rows(net, p, m, label, q, terms, extra=()):
    rows, vals = [], []
    for u in UNITS:
        v = combo(terms, p, u, m)
        vals.append(v)
        rows.append([net, *extra, label, p, SUBSET[p], f"fold{u[0]}_seed{u[1]}", m, q, text(v), 1, 0, 0,
                     "NA", "NA", "NA", "NA"])
    mean = float(np.mean(vals))
    is_zero = net == "ResNet-18" and q in ("dropout", "interaction")
    lo, hi = (0.0, 0.0) if is_zero else (mean - 1.0, mean + 1.0)
    rows.append([net, *extra, label, p, SUBSET[p], "mean", m, q, text(mean), len(UNITS), 0, 0, text(lo), text(hi),
                 DRAWS - INVALID[m], INVALID[m]])
    return rows, {"estimate": mean, "low": lo, "high": hi, "valid": DRAWS - INVALID[m], "invalid": INVALID[m],
                  "units": len(UNITS)}


def build(root):
    """Writes runs/<id>/ and inputs/ under root; returns (runs, inputs, out)."""
    runs, inputs = root / "runs", root / "inputs"
    run = runs / derive.RUN_ID
    pub = run / "public"
    pub.mkdir(parents=True)
    results_effects = {}
    # units, effects, gaps, figure, one class, reproduction, Monte Carlo
    for reg, nets in NETS.items():
        spec = derive.REGISTRATIONS[reg]
        urows, erows, grows, frows, orows, rrows, mrows = [], [], [], [], [], [], []
        for net in nets:
            for p in ("4", "12"):
                for u in UNITS:
                    na, nb = FRAMES[u[0]]
                    for c in CELLS:
                        ea, eb = errors(net, p, u[0], c)
                        src = ("E00 file" if c == "E00" else f"equal to {COPY_OF[(net, c)]} by construction"
                               if (net, c) in COPY_OF else "scored")
                        urows.append([net, p, *u, c, src, na + nb, f"ids{u[0]}", na, nb, ea, eb,
                                      text(ea / na), text(eb / nb), text((ea / na + eb / nb) / 2)])
                    for c in ("E10",) if net == "ResNet-18" else ("E10", "E01", "E11"):
                        rrows.append([net, p, *u, c, 400, 1, 0.0, 0, 1e-05, 0, 1e-07, 1])
                    frows.append([net, p, *u, EPOCH[p], text(float(np.float64(0.99) ** (88 * EPOCH[p]))),
                                  text(combo(eterms(net, "augmentation"), p, u, "acer")),
                                  text(combo(eterms(net, "dropout"), p, u, "acer")),
                                  text(combo(((1, net, "E11"), (-1, net, "E00")), p, u, "acer"))])
                for c in CELLS:
                    bf = sum(errors(net, p, u[0], c) == (FRAMES[u[0]][0], 0) for u in UNITS)
                    orows.append([net, p, c, len(UNITS), bf, bf, 0])
                for m in METRICS:
                    for e in EFFECTS:
                        rows, j = mean_rows(net, p, m, LABELS[reg][0], e, eterms(net, e))
                        erows += rows
                        if p == "4" and m == "acer":
                            results_effects.setdefault(reg, {}).setdefault(net, {})[e] = j
                    if net in GAP_NETS[reg]:
                        for q in QUANTITIES:
                            rows, _ = mean_rows(net, p, m, LABELS[reg][1], q, gterms(net, q), ("LivenessNet",))
                            grows += rows
            for m in METRICS:
                for e in EFFECTS:
                    s = dev_scale(net, m, e)[0]
                    for lv in [f"fold{u[0]}_seed{u[1]}" for u in UNITS] + ["mean"]:
                        x = (combo(eterms(net, e), "4", (lv[4], lv[-2:]), m) if lv != "mean"
                             else float(np.mean([combo(eterms(net, e), "4", u, m) for u in UNITS])))
                        ratio, label = (None, "1" if x == 0 else "NA") if s == 0 else (abs(x) / s, "1" if abs(x) <= 2 * s else "0")
                        half = (s if lv == "mean" else None)
                        mrows.append([net, m, e, lv, len(UNITS) if lv == "mean" else 1, text(x), text(s), text(half),
                                      text(ratio), label, COMPARISON])
        write_csv(pub / f"units_{reg}.csv", ["network", "patience", "fold", "seed", "cell", "source", "n_frames",
                                             "frame_ids_sha256", "n_attack", "n_bona_fide", "errors_attack",
                                             "errors_bona_fide", "apcer", "bpcer", "acer"], urows)
        write_csv(pub / f"effects_{reg}.csv", ["network", "registration", "patience", "subset", "level", "metric", "effect",
                                               "value_pp", "units", "missing_units", "not_evaluable_units", "low_pp",
                                               "high_pp", "valid_draws", "invalid_draws"], erows)
        write_csv(pub / f"gaps_{reg}.csv", ["network", "reference", "registration", "patience", "subset", "level", "metric",
                                            "quantity", "value_pp", "units", "missing_units", "not_evaluable_units",
                                            "low_pp", "high_pp", "valid_draws", "invalid_draws"], grows)
        write_csv(pub / f"figure_data_{reg}.csv", ["network", "patience", "fold", "seed", "restored_epoch",
                                                   "ema_coefficient", "augmentation_acer_pp", "dropout_acer_pp",
                                                   "e11_minus_e00_acer_pp"], frows)
        write_csv(pub / f"one_class_{reg}.csv", ["network", "patience", "cell", "units", "one_class", "all_bona_fide",
                                                 "all_attack"], orows)
        write_csv(pub / f"reproduction_{reg}.csv", ["network", "patience", "fold", "seed", "cell", "n_dev", "ids_equal",
                                                    "max_abs_diff", "discordant_05", "tolerance", "discordant_tolerance",
                                                    "softmax_gap", "pass"], rrows)
        write_csv(pub / f"montecarlo_test_{reg}.csv", ["network", "metric", "effect", "level", "units", "test_effect_pp",
                                                       "dev_s_mc_pp", "dev_abs_h_bar_half_pp", "ratio_to_dev_s_mc",
                                                       "within_view_variability", "comparison"], mrows)
        # inputs: cells.csv per patience, development montecarlo.csv at patience 4
        for p in ("4", "12"):
            write_csv(inputs / spec["dev_cells"][p], ["run", "network", "fold", "seed", "cell", "views", "restored_epoch",
                                                      "ema_coefficient"],
                      [[f"r{p}", n, *u, c, v, EPOCH[p], text(float(np.float64(0.99) ** (88 * EPOCH[p])))]
                       for n in nets for u in UNITS for c in CELLS for v in ("all",)])
        mc = []
        for n in nets:
            for m in METRICS:
                for e in EFFECTS:
                    h = dev_scale(n, m, e)[1]
                    for u in UNITS:
                        mc.append(["r4", n, f"{m}_05", e, f"x_fold{u[0]}", 1, 0.0, text(h), "NA", 0.0, "NA", "NA"])
                    mc.append(["r4", n, f"{m}_05", e, "mean", len(UNITS), 0.0, text(h), text(abs(h) / 2), 0.0, "NA", "NA"])
        write_csv(inputs / spec["dev_montecarlo"], ["run", "network", "metric", "effect", "level", "units", "effect_value",
                                                    "h_halves", "abs_h_bar_half", "s_mc", "ratio_to_s_mc",
                                                    "within_view_variability"], mc)
    # units.csv of the earlier evaluation (E00 = re-estimated BN at 0.5), plus rows of another state to be ignored
    ev = []
    for net in ALL:
        for p in ("4", "12"):
            for u in UNITS:
                na, nb = FRAMES[u[0]]
                ea, eb = errors(net, p, u[0], "E00")
                fr = (Fraction(ea, na), Fraction(eb, nb))
                ev.append([p, "re-estimated", "fixed_0.5", *u, net, str(fr[0]), str(fr[1]), str((fr[0] + fr[1]) / 2)])
                ev.append([p, "ordinary", "fixed_0.5", *u, net, "9/9", "9/9", "9/9"])
    write_csv(inputs / derive.E00_EVAL, ["patience", "bn_state", "threshold", "fold", "seed", "network", "apcer", "bpcer",
                                         "acer"], ev)
    n_units = len(ALL) * 2 * len(UNITS)
    states = sum(1 if n == "ResNet-18" else 3 for n in ALL) * 2 * len(UNITS)
    bit = {"units": n_units, "statistics_identical": n_units, "stored_statistics_identical": n_units,
           "dev_scores_identical": n_units}
    checks = {"configuration_unchanged": True, "code_unchanged": 20, "trial_runs_unchanged": 4, "evaluations_unchanged": 2}
    guardian = {"threshold": 0.5, "units": n_units, "cells": 4, "networks": 5}
    reproduced = {"archeval": {"units_csv_sha256": "e" * 64, "exact": True},
                  "aneteval": {"units_csv_sha256": sha(inputs / derive.E00_EVAL), "exact": True}}
    write_csv(pub / "controls.csv", ["control", "pass", "detail"],
              [["registration_record", 1, json.dumps(RECORD_PAIRS)], ["e00_units_reproduced", 1, json.dumps(reproduced)],
               ["e00_checkpoints_equal_to_the_2x2", 1, json.dumps({"units": n_units})],
               ["e00_statistics_bit_identical_to_the_parents", 1, json.dumps(bit)],
               ["resnet18_copies_identical", 1, json.dumps({"units": 2 * len(UNITS)})],
               ["monte_carlo_scale_rows", 1, json.dumps({"quantities": 45})], ["guardian", 1, json.dumps(guardian)],
               ["checks_before_results", 1, json.dumps(checks)]])
    record = {"schema": "x", "branch": "b", "pull_requests": {k: {**v, "trial": {"run_id": "t", "status": "PASS"}}
                                                              for k, v in RECORD_PAIRS.items()}}
    (run / "registration_record.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
    lines = [f"===== {STARTED} run =====", "== evaluation x (attempt 1)"]
    order = [(p, n, u) for u in UNITS for p in ("4", "12") for n in ALL]
    for p, n, u in order:
        lines.append(f"   dev reproduced p{p}_{n}_fold{u[0]}_seed{u[1]}: "
                     + ("E10 yes" if n == "ResNet-18" else "E10 yes, E01 yes, E11 yes"))
    for p, n, u in order:
        lines.append(f"   test scored p{p}_{n}_fold{u[0]}_seed{u[1]} ({1 if n == 'ResNet-18' else 3} new states)")
    lines += ["evaluation folder: x", "RESULT: PASS (evaluate)"]
    (run / "run.log").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (run / "console.log").write_text("\n".join(lines[1:]) + "\n", encoding="utf-8")
    (run / "conditions.txt").write_text("\n".join([
        "Conditions of evaluate, attempt 1.", "== conditions before", "2026-12-02 12:43:52 +0100",
        "load averages: 10.50 9.60 8.49", "Now drawing from 'AC Power'", "== power", "Now drawing from 'AC Power'",
        "== nice of the launching shell", "0", "== git (commit, lines of git status --porcelain)", "e695eba", "0",
        "== check-inputs", "CHECK-INPUTS: registration record present and equal to the pinned values; nothing written",
        "RESULT: PASS (check-inputs)", "check-inputs exit 0", "== command",
        "caffeinate -dims .venv/bin/python -I -B scripts/pad_bn_factorial_eval.py evaluate --attempt 1 --i-am-authorized",
        "evaluate exit 0", "== conditions after", "2026-12-02 14:01:55 +0100", "load averages: 9.29 10.32 11.19",
        "Now drawing from 'AC Power'"]) + "\n", encoding="utf-8")
    status = {"run_id": derive.RUN_ID, "commit": "e695eba", "dirty": False, "config_sha256": "f" * 64, "command": "evaluate",
              "command_line": "python evaluate", "official": True,
              "attempt": {"attempt": 1, "previous": [], "second_reading": False, "earlier_readings": []},
              "second_reading": False, "hooks": {"official_configuration": True, "set": [], "changed": []},
              "registration": RECORD_PAIRS, "registration_record_sha256": sha(run / "registration_record.json"),
              "status": "PASS", "passed": True, "started": STARTED, "finished": FINISHED, "wall_seconds": 4668.5,
              "process_cpu_seconds": 40127.0, "machine_rule": {"equal": True}, "threads": {"intra_op": 10},
              "cap_hours": 3.0, "test_read_started": True, "e00_bit_identity": bit, "checks_before_test": checks,
              "dev_reproduction": {"checked": states, "passed": states, "failed": []}, "non_finite_test": [],
              "stopped": None}
    results = {k: status[k] for k in ("run_id", "commit", "dirty", "config_sha256", "command", "command_line", "official",
                                      "attempt", "registration", "registration_record_sha256", "status", "started",
                                      "finished", "wall_seconds", "process_cpu_seconds", "e00_bit_identity",
                                      "machine_rule", "threads")}
    results.update({"guardian": guardian, "identifiers": 16, "draws": {"seed": 20261122, "size": 10000},
                    "registrations": {reg: {"registration": LABELS[reg][2],
                                            "effects_acer_patience_4": results_effects[reg]} for reg in NETS},
                    "e00_units_reproduced": reproduced, "dev_reproduction": {"checked": states, "passed": states},
                    "test_frames_per_fold": [sum(FRAMES[f]) for f in FOLDS],
                    "test_frame_ids_sha256": {f: f"ids{f}" for f in FOLDS}, "checks": checks})
    (pub / "results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    rep = ["# Evaluation", ""]
    for reg in NETS:
        rep += ["| network | augmentation | dropout | interaction |", "|---|---|---|---|"]
        for net, d in results_effects[reg].items():
            rep.append(f"| {net} | " + " | ".join(f"{v['estimate']:.2f} [{v['low']:.2f}, {v['high']:.2f}]"
                                                  for v in (d[e] for e in EFFECTS)) + " |")
        rep.append("")
    (pub / "report.md").write_text("\n".join(rep) + "\n", encoding="utf-8")
    (run / "status.json").write_text(json.dumps(status, indent=1), encoding="utf-8")
    rehash(run)
    return runs, inputs, root / "out"


def rehash(run):
    """Rewrites public/SHA256SUMS and the hashes in status.json after a change."""
    pub = run / "public"
    names = sorted(p.name for p in pub.iterdir() if p.name != "SHA256SUMS")
    (pub / "SHA256SUMS").write_text("".join(f"{sha(pub / n)}  {n}\n" for n in names), encoding="utf-8")
    st = json.loads((run / "status.json").read_text(encoding="utf-8"))
    st["public_sha256sums_sha256"] = sha(pub / "SHA256SUMS")
    st["run_log_sha256"] = sha(run / "run.log")
    (run / "status.json").write_text(json.dumps(st, indent=1), encoding="utf-8")


class DeriveTest(unittest.TestCase):
    def setUp(self):
        self.saved = (derive.FOLDS, derive.SEEDS, dict(derive.INPUTS))
        derive.FOLDS, derive.SEEDS = FOLDS, SEEDS
        self.tmp = Path(tempfile.mkdtemp())
        self.runs, self.inputs, self.out = build(self.tmp)
        self.run_dir = self.runs / derive.RUN_ID
        self.pub = self.run_dir / "public"
        self.pin_inputs()

    def tearDown(self):
        derive.FOLDS, derive.SEEDS = self.saved[0], self.saved[1]
        derive.INPUTS.clear()
        derive.INPUTS.update(self.saved[2])
        shutil.rmtree(self.tmp)

    def pin_inputs(self):
        for rel in list(derive.INPUTS):
            derive.INPUTS[rel] = sha(self.inputs / rel)

    def main(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            derive.main([str(self.runs), str(self.inputs), str(self.out)])
        return buf.getvalue()

    def stops(self, fragment):
        with self.assertRaises(SystemExit) as cm, contextlib.redirect_stdout(io.StringIO()):
            derive.main([str(self.runs), str(self.inputs), str(self.out)])
        self.assertIn(fragment, str(cm.exception))

    # --- tools to change the fixture
    def edit_csv(self, name, change, where=None):
        path = self.pub / name if where is None else where
        rows = read_csv(path)
        header = list(rows[0])
        change(rows)
        write_csv(path, header, [[r[c] for c in header] for r in rows])
        if where is None:
            rehash(self.run_dir)
        else:
            self.pin_inputs()

    def edit_json(self, name, change, public=True):
        path = (self.pub if public else self.run_dir) / name
        data = json.loads(path.read_text(encoding="utf-8"))
        change(data)
        path.write_text(json.dumps(data, indent=1), encoding="utf-8")
        rehash(self.run_dir)

    def edit_text(self, name, old, new, public=False, count=1):
        path = (self.pub if public else self.run_dir) / name
        t = path.read_text(encoding="utf-8")
        self.assertIn(old, t)
        path.write_text(t.replace(old, new, count), encoding="utf-8")
        rehash(self.run_dir)

    @staticmethod
    def first(rows, **kw):
        for r in rows:
            if all(r[k] == v for k, v in kw.items()):
                return r
        raise AssertionError(kw)

    # ============================================================ passing run and known aggregates
    def test_pass_and_known_values(self):
        log = self.main()
        self.assertIn("estimate outside its own percentile interval: 0", log)
        self.assertIn("one_class: recomputed from the counts; units deciding every test frame bona fide or every frame "
                      "attack at 0.5: 1", log)
        rows = read_csv(self.out / "effects_summary_arch.csv")
        r = self.first(rows, network="LivenessNet", patience="4", metric="apcer", effect="augmentation")
        # fold 1: E10 2/6 against E00 6/6 -> -66.67 pp; fold 2: E10 3/5 against E00 2/5 -> +20 pp;
        # fold 3: E10 4/7 against E00 3/7 -> +14.29 pp; mean -680/63 = -10.793651 pp (median +14.29 pp)
        self.assertEqual([errors("LivenessNet", "4", f, c)[0] for f in FOLDS for c in ("E00", "E10")], [6, 2, 2, 3, 3, 4])
        self.assertEqual((r["mean_pp"], r["units_positive"], r["units_negative"], r["units_zero"], r["interval_vs_zero"],
                          r["min_unit_pp"], r["max_unit_pp"]),
                         ("-10.793651", "2", "1", "0", "below zero", "-66.666667", "20.000000"))
        z = self.first(read_csv(self.out / "effects_summary_arch.csv"), network="ResNet-18", patience="12", metric="acer",
                       effect="dropout")
        self.assertEqual((z["interval_vs_zero"], z["units_zero"]), ("identically zero", "3"))
        cm = self.first(read_csv(self.out / "cell_means_arch.csv"), network="LivenessNet", patience="4", cell="E00")
        # APCER of E00: 6/6, 2/5, 3/7 -> mean 60.952381 pp; frames 6 + 5 + 7 attack, 4 + 5 + 3 bona fide
        self.assertEqual((cm["apcer_mean_pp"], cm["attack_frames_summed"], cm["bona_fide_frames_summed"]),
                         ("60.952381", "18", "12"))
        values, exact = self.counts(log)
        self.assertEqual(values, exact)
        self.assertGreater(values, 0)

    @staticmethod
    def counts(log):
        line = next(x for x in log.splitlines() if x.startswith("recomputed numeric values: "))
        return int(line.split("values: ")[1].split(",")[0]), int(line.split("bit-identical: ")[1].split(";")[0])

    def test_outputs_one_registration_per_file(self):
        self.main()
        rows = {"effects_summary_arch": 36, "effects_summary_anet": 54, "gaps_summary_arch": 42, "gaps_summary_anet": 126,
                "cell_means_arch": 16, "cell_means_anet": 24, "montecarlo_test_summary_arch": 18,
                "montecarlo_test_summary_anet": 27, "controls_summary": 8}
        self.assertEqual(sorted(p.name for p in self.out.iterdir()), sorted(f"{n}.csv" for n in rows))
        for name, n in rows.items():
            got = read_csv(self.out / f"{name}.csv")
            self.assertEqual(len(got), n, name)
            if name != "controls_summary":
                reg = name.rsplit("_", 1)[1]
                self.assertEqual({r["registration"] for r in got}, {reg}, name)
                self.assertTrue({r["network"] for r in got} <= set(NETS[reg]), name)

    def test_summary_counts_and_sides(self):
        self.main()
        some_zero = 0
        for reg in NETS:
            for base, col, terms_of in (("effects_summary", "effect", eterms), ("gaps_summary", "quantity", gterms)):
                for r in read_csv(self.out / f"{base}_{reg}.csv"):
                    xs = [combo(terms_of(r["network"], r[col]), r["patience"], u, r["metric"]) for u in UNITS]
                    pos, neg, zero = sum(x > 0 for x in xs), sum(x < 0 for x in xs), sum(x == 0 for x in xs)
                    self.assertEqual((r["units_positive"], r["units_negative"], r["units_zero"]),
                                     (str(pos), str(neg), str(zero)), (reg, base, r["network"], r[col]))
                    self.assertEqual((r["min_unit_pp"], r["max_unit_pp"]), (f"{min(xs):.6f}", f"{max(xs):.6f}"))
                    mean = sum(xs) / len(xs)
                    if r["interval_vs_zero"] != "identically zero":
                        self.assertEqual(r["interval_vs_zero"], "above zero" if mean - 1.0 > 0 else
                                         "below zero" if mean + 1.0 < 0 else "contains zero")
                        some_zero += zero > 0
        self.assertGreater(some_zero, 0)          # the fixture has zero unit values outside the identically zero rows

    def test_side_boundaries(self):
        for low, high in (("0.0", "5.0"), ("-5.0", "0.0")):
            with self.subTest(low=low, high=high):
                self.tearDown()
                self.setUp()
                self.edit_csv("effects_anet.csv", lambda rows: self.first(
                    rows, level="mean", network="AttackNetV1", patience="12", metric="apcer",
                    effect="augmentation").update(low_pp=low, high_pp=high))
                self.main()
                r = self.first(read_csv(self.out / "effects_summary_anet.csv"), network="AttackNetV1", patience="12",
                               metric="apcer", effect="augmentation")
                self.assertEqual(r["interval_vs_zero"], "contains zero")

    def test_exact_counter(self):
        def change(rows):
            # patience 12: the value is not repeated in montecarlo_test (patience 4 only)
            r = next(x for x in rows if x["level"] != "mean" and x["patience"] == "12" and float(x["value_pp"]) != 0)
            r.update(value_pp=repr(math.nextafter(float(r["value_pp"]), math.inf)))
        self.edit_csv("effects_anet.csv", change)
        values, exact = self.counts(self.main())
        self.assertEqual(exact, values - 1)

    def test_montecarlo_summary_counts(self):
        self.main()
        some_na = 0
        for reg, nets in NETS.items():
            rows = read_csv(self.out / f"montecarlo_test_summary_{reg}.csv")
            self.assertEqual(len(rows), len(nets) * 9)
            for r in rows:
                s = dev_scale(r["network"], r["metric"], r["effect"])[0]
                labels = []
                for u in UNITS:
                    x = combo(eterms(r["network"], r["effect"]), "4", u, r["metric"])
                    labels.append(("1" if x == 0 else "NA") if s == 0 else ("1" if abs(x) <= 2 * s else "0"))
                self.assertEqual((r["units_within"], r["units_not_within"], r["units_na"]),
                                 tuple(str(labels.count(k)) for k in ("1", "0", "NA")), (reg, r["network"], r["metric"],
                                                                                         r["effect"]))
                some_na += labels.count("NA") > 0 and labels.count("0") != labels.count("NA")
        self.assertGreater(some_na, 0)            # the fixture has blocks where the NA and the 0 counts differ

    def test_line_endings(self):
        self.main()
        for path in sorted(self.out.glob("*.csv")):
            data = path.read_bytes()
            self.assertNotIn(b"\r", data, path.name)
            self.assertTrue(data.endswith(b"\n"), path.name)

    def test_montecarlo_boundary(self):
        rows = read_csv(self.pub / "montecarlo_test_anet.csv")
        r = self.first(rows, network=BOUNDARY[0], metric=BOUNDARY[1], effect=BOUNDARY[2], level="fold1_seed42")
        self.assertNotEqual(float(r["test_effect_pp"]), 0.0)
        self.assertEqual(abs(float(r["test_effect_pp"])), 2 * float(r["dev_s_mc_pp"]))
        self.assertEqual(r["within_view_variability"], "1")
        self.main()

    def test_usage(self):
        with self.assertRaises(SystemExit) as cm:
            derive.main([str(self.runs)])
        self.assertIn("usage:", str(cm.exception))

    # ============================================================ inputs and record
    def test_input_hash(self):
        p = self.inputs / derive.E00_EVAL
        p.write_text(p.read_text(encoding="utf-8") + "\n", encoding="utf-8")
        self.stops("does not match its published SHA-256")

    def test_runs_folder(self):
        (self.runs / "other").mkdir()
        self.stops("the runs folder must hold exactly the evaluation")

    def test_public_listing(self):
        (self.pub / "extra.csv").write_text("a\n", encoding="utf-8")
        rehash(self.run_dir)
        self.stops("expected the 17 public files")

    def test_public_file_hash(self):
        p = self.pub / "report.md"
        p.write_text(p.read_text(encoding="utf-8") + "x", encoding="utf-8")
        self.stops("public/report.md does not match public/SHA256SUMS")

    def test_sha256sums_vs_status(self):
        st = self.run_dir / "status.json"
        s = json.loads(st.read_text(encoding="utf-8"))
        s["public_sha256sums_sha256"] = "0" * 64
        st.write_text(json.dumps(s), encoding="utf-8")
        self.stops("does not match public_sha256sums_sha256")

    def test_run_log_vs_status(self):
        st = self.run_dir / "status.json"
        s = json.loads(st.read_text(encoding="utf-8"))
        s["run_log_sha256"] = "0" * 64
        st.write_text(json.dumps(s), encoding="utf-8")
        self.stops("run.log does not match run_log_sha256")

    def test_status_fields(self):
        for field, value in (("status", "FAIL"), ("stopped", {"x": 1}), ("second_reading", True),
                             ("attempt", {"attempt": 2, "previous": [1], "second_reading": False, "earlier_readings": []}),
                             ("non_finite_test", [1]), ("test_read_started", False)):
            with self.subTest(field=field):
                self.tearDown()
                self.setUp()
                self.edit_json("status.json", lambda s: s.update({field: value}), public=False)
                self.stops(f"fields ['{field}']")

    def test_times(self):
        self.edit_json("status.json", lambda s: s.update(wall_seconds=4700.0), public=False)
        self.stops("not within 1 s of finished - started")

    def test_console(self):
        p = self.run_dir / "console.log"
        p.write_text(p.read_text(encoding="utf-8") + "extra\n", encoding="utf-8")
        self.stops("console.log is not run.log without its first line")

    def test_run_log_ends(self):
        for name in ("run.log", "console.log"):
            p = self.run_dir / name
            p.write_text(p.read_text(encoding="utf-8").replace("RESULT: PASS (evaluate)", "RESULT: FAIL"), encoding="utf-8")
        rehash(self.run_dir)
        self.stops("does not end with RESULT: PASS (evaluate)")

    def test_run_log_order(self):
        for name in ("run.log", "console.log"):
            p = self.run_dir / name
            lines = p.read_text(encoding="utf-8").splitlines()
            i = next(k for k, x in enumerate(lines) if "test scored" in x)
            lines.insert(i + 1, lines.pop(i - 1))          # a dev line after the first test line
            p.write_text("\n".join(lines) + "\n", encoding="utf-8")
        rehash(self.run_dir)
        self.stops("every dev line before the first test line")

    def test_run_log_not_reproduced(self):
        for name in ("run.log", "console.log"):
            p = self.run_dir / name
            p.write_text(p.read_text(encoding="utf-8").replace("E01 yes", "E01 no", 1), encoding="utf-8")
        rehash(self.run_dir)
        self.stops("every state reproduced")

    def test_conditions_section(self):
        self.edit_text("conditions.txt", "== conditions after", "== after")
        self.stops("conditions.txt has no section")

    def test_conditions_content(self):
        for old, new in (("evaluate exit 0", "evaluate exit 1"), ("e695eba", "1234567"),
                         ("2026-12-02 14:01:55 +0100", "2026-12-02 14:01:00 +0100"),
                         ("registration record present", "registration record absent")):
            with self.subTest(old=old):
                self.tearDown()
                self.setUp()
                self.edit_text("conditions.txt", old, new)
                self.stops("conditions.txt: launch")

    def test_registration_hash(self):
        p = self.run_dir / "registration_record.json"
        p.write_text(p.read_text(encoding="utf-8") + " ", encoding="utf-8")
        self.stops("registration_record.json does not match")

    def test_registration_pairs(self):
        p = self.run_dir / "registration_record.json"
        d = json.loads(p.read_text(encoding="utf-8"))
        d["pull_requests"]["44"]["trial"]["status"] = "FAIL"
        p.write_text(json.dumps(d), encoding="utf-8")
        self.edit_json("status.json", lambda s: s.update(registration_record_sha256=sha(p)), public=False)
        self.stops("a trial is not PASS")

    def test_results_header(self):
        self.edit_json("results.json", lambda r: r.update(wall_seconds=1.0))
        self.stops("results.json differs from status.json in ['wall_seconds']")

    def test_row_count(self):
        self.edit_csv("one_class_anet.csv", lambda rows: rows.pop())
        self.stops("one_class_anet.csv has 23 rows, expected 24")

    def test_controls_count(self):
        self.edit_csv("controls.csv", lambda rows: rows.pop())
        self.stops("controls.csv has 7 rows, expected 8")

    def test_controls_pass(self):
        self.edit_csv("controls.csv", lambda rows: rows[0].update({"pass": "0"}))
        self.stops("the eight controls are not all present and passed")

    def test_controls_detail(self):
        self.edit_csv("controls.csv", lambda rows: self.first(rows, control="guardian").update(
            detail=json.dumps({"threshold": 0.6, "units": 20, "cells": 4, "networks": 5})))
        self.stops("controls.csv: details differ")

    # ============================================================ counts
    def test_duplicate_row(self):
        def dup(rows):
            rows[1] = dict(rows[0])
        self.edit_csv("units_arch.csv", dup)
        self.stops("units_arch.csv: duplicate row")

    def test_units_missing_row(self):
        self.edit_csv("units_arch.csv", lambda rows: rows[0].update(cell="E99"))
        self.stops("units_arch.csv has no row")

    def test_units_counts(self):
        self.edit_csv("units_anet.csv", lambda rows: rows[0].update(errors_attack="99"))
        self.stops("counts not coherent")

    def test_units_source(self):
        self.edit_csv("units_arch.csv", lambda rows: self.first(rows, network="ResNet-18", cell="E01").update(source="scored"))
        self.stops("source 'scored'")

    def test_units_fold_frames(self):
        self.edit_csv("units_anet.csv", lambda rows: rows[-1].update(frame_ids_sha256="other"))
        self.stops("frames or frame identifiers differ")

    def test_units_metric(self):
        self.edit_csv("units_anet.csv", lambda rows: rows[0].update(apcer="0.123"))
        self.stops("units_anet.csv ('AttackNetV1', '4', '1', '42', 'E00') apcer: recorded 0.123")

    def test_resnet_by_construction(self):
        def change(rows):
            r = self.first(rows, network="ResNet-18", patience="4", fold="1", cell="E11")
            na, nb = int(r["n_attack"]), int(r["n_bona_fide"])
            ea = (int(r["errors_attack"]) + 1) % (na + 1)
            r.update(errors_attack=str(ea), apcer=text(ea / na), acer=text((ea / na + int(r["errors_bona_fide"]) / nb) / 2))
        self.edit_csv("units_arch.csv", change)
        self.stops("counts differ from E10, equal by construction")

    def test_results_frames(self):
        self.edit_json("results.json", lambda r: r.update(test_frames_per_fold=[1, 2]))
        self.stops("test frames per fold")

    def test_e00_against_earlier_evaluation(self):
        self.edit_csv(None, lambda rows: self.first(rows, bn_state="re-estimated", network="AttackNetV2_2").update(apcer="1/7"),
                      where=self.inputs / derive.E00_EVAL)
        self.stops("differs from the re-estimated state at 0.5")

    def test_e00_hash_in_controls(self):
        p = self.inputs / derive.E00_EVAL
        p.write_text(p.read_text(encoding="utf-8").replace("\n", "\r\n"), encoding="utf-8")
        self.pin_inputs()
        self.stops("in controls.csv differs from the published file")

    # ============================================================ effects and gaps
    def test_label(self):
        self.edit_csv("gaps_anet.csv", lambda rows: rows[3].update(reference="ResNet-18"))
        self.stops("gaps_anet.csv: 1 rows with a registration, subset or reference label")

    def test_unit_row_missing(self):
        self.edit_csv("effects_arch.csv", lambda rows: rows[0].update(level="fold9_seed42"))
        self.stops("effects_arch.csv: no row ('LivenessNet', '4', 'acer', 'augmentation') fold1_seed42")

    def test_unit_row_fields(self):
        self.edit_csv("effects_arch.csv", lambda rows: rows[0].update(low_pp="0.0"))
        self.stops("with units/missing/not evaluable or interval fields")

    def test_unit_value(self):
        self.edit_csv("gaps_arch.csv", lambda rows: rows[0].update(value_pp=text(float(rows[0]["value_pp"]) + 1e-6)))
        self.stops("gaps_arch.csv ('ResNet-18', '4', 'acer', 'G(E00)') fold1_seed42: recorded")

    def test_na_against_value(self):
        self.edit_csv("effects_anet.csv", lambda rows: rows[0].update(value_pp="NA"))
        self.stops("recorded None, recomputed")

    def test_mean_row_missing(self):
        self.edit_csv("effects_anet.csv", lambda rows: self.first(rows, level="mean").update(level="average"))
        self.stops("no row ('AttackNetV1', '4', 'acer', 'augmentation') mean")

    def test_mean_row_units(self):
        self.edit_csv("effects_anet.csv", lambda rows: self.first(rows, level="mean").update(missing_units="1"))
        self.stops("missing 1")

    def test_mean_value(self):
        self.edit_csv("effects_arch.csv", lambda rows: self.first(rows, level="mean", metric="bpcer").update(value_pp="1.5"))
        self.stops("mean: recorded 1.5")

    def test_interval_form(self):
        for field, value in (("low_pp", "1e9"), ("valid_draws", "9999"), ("valid_draws", "1")):
            with self.subTest(field=field, value=value):
                self.tearDown()
                self.setUp()
                self.edit_csv("gaps_anet.csv", lambda rows: self.first(rows, level="mean").update({field: value}))
                self.stops("interval [")

    def test_invalid_draws(self):
        def change(rows):
            r = self.first(rows, level="mean", network="AttackNetV2_1", metric="apcer")
            r.update(valid_draws=str(int(r["valid_draws"]) + 1), invalid_draws=str(int(r["invalid_draws"]) - 1))
        self.edit_csv("effects_anet.csv", change)
        self.stops("other rows of apcer have")

    def test_identically_zero(self):
        self.edit_csv("effects_arch.csv", lambda rows: self.first(rows, level="mean", network="ResNet-18",
                                                                  effect="dropout").update(high_pp="0.5"))
        self.stops("is identically 0 for every weight")

    def test_results_section(self):
        self.edit_json("results.json", lambda r: r["registrations"]["anet"].update(registration="other"))
        self.stops("results.json: section anet")

    def test_results_effect(self):
        self.edit_json("results.json", lambda r: r["registrations"]["arch"]["effects_acer_patience_4"]["LivenessNet"]
                       ["dropout"].update(invalid=1))
        self.stops("results.json arch LivenessNet dropout differs")

    def test_report_row_missing(self):
        self.edit_text("report.md", "| AttackNetV2_2 |", "| AttackNetV2-2 |", public=True)
        self.stops("report.md has no row for AttackNetV2_2")

    def test_report_cell(self):
        p = self.pub / "report.md"
        t = p.read_text(encoding="utf-8").splitlines()
        i = next(k for k, x in enumerate(t) if x.startswith("| ResNet-18 |"))
        cells = t[i].split(" | ")
        cells[1] = "9.99 [0.00, 0.00]"
        t[i] = " | ".join(cells)
        p.write_text("\n".join(t) + "\n", encoding="utf-8")
        rehash(self.run_dir)
        self.stops("report.md ResNet-18 augmentation")

    def test_report_extra_row(self):
        self.edit_text("report.md", "| ResNet-18 |", "| Other | 1 | 2 | 3 |\n| ResNet-18 |", public=True)
        self.stops("report.md has 6 network rows, expected 5")

    # ============================================================ Monte Carlo, figure, one class, reproduction
    def test_dev_montecarlo_rows(self):
        self.edit_csv(None, lambda rows: rows.pop(0), where=self.inputs / derive.REGISTRATIONS["arch"]["dev_montecarlo"])
        self.stops("development montecarlo.csv of arch: 2 unit rows")

    def test_montecarlo_row(self):
        self.edit_csv("montecarlo_test_anet.csv", lambda rows: rows[0].update(comparison="same partition"))
        self.stops("missing, or units or comparison label")

    def test_montecarlo_scale(self):
        self.edit_csv("montecarlo_test_arch.csv", lambda rows: rows[0].update(dev_s_mc_pp="0.5"))
        self.stops("dev_s_mc_pp: recorded 0.5")

    def test_montecarlo_label(self):
        def change(rows):
            r = self.first(rows, network="AttackNetV2_1", level="mean", effect="augmentation", metric="acer")
            r.update(within_view_variability="1" if r["within_view_variability"] == "0" else "0")
        self.edit_csv("montecarlo_test_anet.csv", change)
        self.stops("augmentation mean: label")

    def test_figure_row(self):
        self.edit_csv("figure_data_arch.csv", lambda rows: rows[0].update(seed="49"))
        self.stops("no row in the figure data or in the development cells.csv")

    def test_figure_epoch(self):
        self.edit_csv("figure_data_anet.csv", lambda rows: rows[0].update(restored_epoch="3"))
        self.stops("restored epoch or EMA coefficient differs")

    def test_figure_ema_formula(self):
        self.edit_csv("figure_data_arch.csv", lambda rows: [r.update(ema_coefficient="0.5") for r in rows])
        for p in ("4", "12"):
            self.edit_csv(None, lambda rows: [r.update(ema_coefficient="0.5") for r in rows],
                          where=self.inputs / derive.REGISTRATIONS["arch"]["dev_cells"][p])
        self.stops("is not 0.99^(88 x")

    def test_figure_value(self):
        self.edit_csv("figure_data_anet.csv", lambda rows: rows[0].update(dropout_acer_pp="7.0"))
        self.stops("dropout_acer_pp: recorded 7.0")

    def test_one_class(self):
        self.edit_csv("one_class_arch.csv", lambda rows: rows[0].update(one_class="0", all_bona_fide="0"))
        self.stops("one_class_arch.csv LivenessNet 4 E00")

    def test_reproduction_row(self):
        for field, value in (("pass", "0"), ("max_abs_diff", "2e-05"), ("discordant_05", "1"), ("ids_equal", "0")):
            with self.subTest(field=field):
                self.tearDown()
                self.setUp()
                self.edit_csv("reproduction_anet.csv", lambda rows: rows[0].update({field: value}))
                self.stops("not a reproduction within 1e-5")

    def test_reproduction_clauses(self):
        for field, value in (("tolerance", "0.0001"), ("n_dev", "399"), ("discordant_tolerance", "1")):
            with self.subTest(field=field):
                self.tearDown()
                self.setUp()
                self.edit_csv("reproduction_arch.csv", lambda rows: rows[0].update({field: value}))
                self.stops("not a reproduction within 1e-5")

    def test_draws_clauses(self):
        def edit(valid, invalid):
            return lambda rows: self.first(rows, level="mean", network="AttackNetV2_2", metric="bpcer").update(
                valid_draws=valid, invalid_draws=invalid)
        for valid, invalid in ((str(DRAWS - INVALID["bpcer"] - 1), str(INVALID["bpcer"])), ("1", str(DRAWS - 1))):
            with self.subTest(valid=valid):
                self.tearDown()
                self.setUp()
                self.edit_csv("gaps_anet.csv", edit(valid, invalid))
                self.stops("interval [")

    def test_interval_na(self):
        self.edit_csv("effects_arch.csv", lambda rows: self.first(rows, level="mean", metric="apcer").update(high_pp="NA"))
        self.stops("interval [")

    def test_mean_row_clauses(self):
        for field, value in (("units", "5"), ("not_evaluable_units", "1")):
            with self.subTest(field=field):
                self.tearDown()
                self.setUp()
                self.edit_csv("gaps_arch.csv", lambda rows: self.first(rows, level="mean").update({field: value}))
                self.stops("mean row ('ResNet-18', '4', 'acer', 'G(E00)'): units")

    def test_conditions_clauses(self):
        for old, new in (("Now drawing from 'AC Power'\n== power", "Now drawing from 'Battery Power'\n== power"),
                         ("== nice of the launching shell\n0", "== nice of the launching shell\n5"),
                         ("2026-12-02 12:43:52 +0100", "2026-12-02 12:45:00 +0100"),
                         ("evaluate exit 0", "evaluate exit 0 (other)")):
            with self.subTest(old=old):
                self.tearDown()
                self.setUp()
                self.edit_text("conditions.txt", old, new)
                self.stops("conditions.txt: launch")

    def test_reproduction_status(self):
        self.edit_json("status.json", lambda s: s["dev_reproduction"].update(failed=["x"]), public=False)
        self.stops("dev reproduction:")


class Result(unittest.TextTestResult):
    pass


if __name__ == "__main__":
    runner = unittest.TextTestRunner(stream=sys.stdout, verbosity=2, resultclass=Result)
    result = runner.run(unittest.defaultTestLoader.loadTestsFromTestCase(DeriveTest))
    print(f"tests run: {result.testsRun}, failures: {len(result.failures)}, errors: {len(result.errors)}, "
          f"skipped: {len(result.skipped)}")
    ok = result.wasSuccessful() and not result.skipped
    print("RESULT: PASS" if ok else "RESULT: FAIL")
    sys.exit(0 if ok else 1)
