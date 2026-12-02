"""Summaries and reproduction checks of the test evaluation of the three new BN states of the 2x2
(20261202-BN2X2EVAL-e695eba), from the public files of the record only and from byte copies of public files of folders
already published (folder inputs/).

Reads, in <runs>/20261202-BN2X2EVAL-e695eba/: status.json, run.log, console.log, conditions.txt,
registration_record.json and public/ (SHA256SUMS and the 17 files it lists); in <inputs>/: cells.csv of the four complete
2x2 runs and montecarlo.csv of the two runs at patience 4 (folders research/pad-arch-bn-factorial-results/ and
research/pad-anet-bn-factorial-results/), units.csv of the evaluation 20261124-ANETEVAL-7c22b1a
(research/pad-attacknet-eval-results/), each checked against the SHA-256 written below (INPUTS), equal to the one listed
in the SHA256SUMS of the folder it comes from.

Recomputes from units_*.csv (errors and denominators per unit, cell and network) every metric, every effect and every
gap per unit, every mean over the twelve units, the one-class cases, the figure data (with epoch and coefficient from
cells.csv), the Monte Carlo comparison (with s_MC and |H-bar|/2 recomputed from the unit rows of the development
montecarlo.csv), and compares them with the files of the evaluation, with results.json and with report.md. The bootstrap
intervals are NOT recomputed: they need the per-frame scores and the identifiers, which are restricted; of them only the
form is checked (valid + invalid draws = 10,000, low <= high, the same counts of invalid draws per metric in every row,
interval [0, 0] where the quantity is zero by construction for any weight) and the equality across the files that
repeat them.

Writes, in the output folder, one file per registration (suffix _arch: LivenessNet and ResNet-18, PR #43; suffix
_anet: the three AttackNets, PR #44) for each of effects_summary, gaps_summary, cell_means and
montecarlo_test_summary, and controls_summary.csv (the eight controls of the whole evaluation, no network rows); the log is saved to derive.log.txt by whoever runs it (one line printed per check passed).
Every check that fails stops the script with SystemExit and a message beginning with "STOP:" (the stop conditions are
the 53 calls of stop() and the usage message, 54 in all; check_derive.py has 72 tests and check_derive_stops.py shows
that the suite fails when any one of the 54 is disabled).

Tolerance of the recomputations: 1e-9 absolute percentage points (TOL); the log counts the bit-identical values.
Two different values of a unit metric differ by at least 100 / 3,439 pp (one frame of the largest fold), far above the
tolerance. NumPy is used only for the mean (numpy.mean, as in the command) and for 0.99 ** (88 e).
Usage: python derive.py <runs folder> <inputs folder> <output folder>
"""
import csv
import hashlib
import json
import math
import re
import sys
from datetime import datetime
from fractions import Fraction
from pathlib import Path

import numpy as np

TOL = 1e-9
RUN_ID = "20261202-BN2X2EVAL-e695eba"
FOLDS = ("1", "2", "3", "4")
SEEDS = ("42", "43", "44")
PATIENCES = ("4", "12")
SUBSET = {"4": "primary", "12": "descriptive"}
CELLS = ("E00", "E10", "E01", "E11")
METRICS = ("acer", "apcer", "bpcer")
EFFECTS = ("augmentation", "dropout", "interaction")
# the terms (cell, coefficient) of each effect, in the order of pad_bn_factorial_definitions.EFFECT_TERMS
EFFECT_TERMS = {"augmentation": (("E10", 1), ("E00", -1)), "dropout": (("E01", 1), ("E00", -1)),
                "interaction": (("E11", 1), ("E10", -1), ("E01", -1), ("E00", 1))}
QUANTITIES = ("G(E00)", "G(E10)", "G(E01)", "G(E11)", "augmentation difference of the gaps",
              "dropout difference of the gaps", "interaction difference of the gaps")
REFERENCE = "LivenessNet"
DRAWS = 10000
DRAW_SEED = 20261122
IDENTIFIERS = 16
WITHIN = 2.0
# the two registrations: networks, labels written in the files, new states evaluated per network, 2x2 runs giving
# the epoch, the coefficient and the development Monte Carlo scale
REGISTRATIONS = {
    "arch": {"networks": ("LivenessNet", "ResNet-18"), "gap_networks": ("ResNet-18",),
             "effects_label": "PR #43, NOTE.md §6.1", "gaps_label": "PR #43, NOTE.md §6.2",
             "results_label": "PR #43 (LivenessNet, ResNet-18)",
             "dev_cells": {"4": "pad-arch-bn-factorial-results/runs/20261127-ARCHBN2X2-p4-24-c9f9d70/public/cells.csv",
                           "12": "pad-arch-bn-factorial-results/runs/20261128-ARCHBN2X2-p12-24-19bcaef/public/cells.csv"},
             "dev_montecarlo": "pad-arch-bn-factorial-results/runs/20261127-ARCHBN2X2-p4-24-c9f9d70/public/montecarlo.csv"},
    "anet": {"networks": ("AttackNetV1", "AttackNetV2_1", "AttackNetV2_2"),
             "gap_networks": ("AttackNetV1", "AttackNetV2_1", "AttackNetV2_2"),
             "effects_label": "PR #44, extension note §4", "gaps_label": "PR #44, extension note §5 point 1",
             "results_label": "PR #44 (AttackNetV1, AttackNetV2_1, AttackNetV2_2)",
             "dev_cells": {"4": "pad-anet-bn-factorial-results/runs/20261128-ANETBN2X2-p4-36-1ad187d/public/cells.csv",
                           "12": "pad-anet-bn-factorial-results/runs/20261129-ANETBN2X2-p12-36-25abf8f/public/cells.csv"},
             "dev_montecarlo": "pad-anet-bn-factorial-results/runs/20261128-ANETBN2X2-p4-36-1ad187d/public/montecarlo.csv"}}
# ResNet-18 has no dropout: E01 = E00 and E11 = E10 by construction (registered note §6.1); only E10 is evaluated
BY_CONSTRUCTION = {("ResNet-18", "E01"): "E00", ("ResNet-18", "E11"): "E10"}
E00_EVAL = "pad-attacknet-eval-results/runs/20261124-ANETEVAL-7c22b1a/public/units.csv"
# SHA-256 of the copies in inputs/, equal to the lines of the SHA256SUMS of the published folders (PR #45, #46, #41)
INPUTS = {
    "pad-arch-bn-factorial-results/runs/20261127-ARCHBN2X2-p4-24-c9f9d70/public/cells.csv":
        "5c149a0762751bd6ca1231207fd2976cedc84b8428591d235d345533e7254234",
    "pad-arch-bn-factorial-results/runs/20261127-ARCHBN2X2-p4-24-c9f9d70/public/montecarlo.csv":
        "ba5e0492bd469adcfe2ba44dbd1da823b0756192ab20e6cbad9bcb1d8b16d982",
    "pad-arch-bn-factorial-results/runs/20261128-ARCHBN2X2-p12-24-19bcaef/public/cells.csv":
        "fc8f6781f04e96284c46dc1862182f2e269a7769d27094b7a6c3642f12b1410c",
    "pad-anet-bn-factorial-results/runs/20261128-ANETBN2X2-p4-36-1ad187d/public/cells.csv":
        "9132498ff88d3dc49d9650fe37fce86ef898fc53bedff07cbbb92b508d912261",
    "pad-anet-bn-factorial-results/runs/20261128-ANETBN2X2-p4-36-1ad187d/public/montecarlo.csv":
        "25f625ac10b03c5e36e17114de1651dd8a6c9f521ab227bbc1dd4733bc2bce4b",
    "pad-anet-bn-factorial-results/runs/20261129-ANETBN2X2-p12-36-25abf8f/public/cells.csv":
        "13f0bd7951a83d68787aa2f9a8c276a70f8170b628c74581dd014da941ce68d8",
    E00_EVAL: "33a648f46d91d717f0f2a848f97c1981307085bb0f920e98b596235b6ffbce62"}
PUBLIC_FILES = ("controls.csv", "report.md", "results.json") + tuple(
    f"{b}_{r}.csv" for b in ("effects", "figure_data", "gaps", "montecarlo_test", "one_class", "reproduction", "units")
    for r in REGISTRATIONS)
CONTROLS = ("registration_record", "e00_units_reproduced", "e00_checkpoints_equal_to_the_2x2",
            "e00_statistics_bit_identical_to_the_parents", "resnet18_copies_identical", "monte_carlo_scale_rows",
            "guardian", "checks_before_results")
MC_COMPARISON = "test effect against the development scale: a comparison across partitions, descriptive only"


# ============================================================================ tools

def stop(message):
    raise SystemExit("STOP: " + message)


def read(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write(path, header, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def num(text):
    return None if text == "NA" else float(text)


def units():
    return [(f, s) for f in FOLDS for s in SEEDS]


def level(unit):
    return f"fold{unit[0]}_seed{unit[1]}"


class Counter:
    """Counts the recomputed values, those bit-identical to the recorded ones and the fields NA in both."""

    def __init__(self):
        self.values, self.exact, self.na = 0, 0, 0

    def compare(self, recorded, recomputed, what):
        if recorded is None or recomputed is None:
            if not (recorded is None and recomputed is None):
                stop(f"{what}: recorded {recorded!r}, recomputed {recomputed!r}")
            self.na += 1
            return
        if not abs(recorded - recomputed) <= TOL:
            stop(f"{what}: recorded {recorded!r}, recomputed {recomputed!r}")
        self.values += 1
        self.exact += int(recorded == recomputed)


def index(rows, keys, what):
    out = {}
    for r in rows:
        k = tuple(r[c] for c in keys)
        if k in out:
            stop(f"{what}: duplicate row {k}")
        out[k] = r
    return out


# ============================================================================ record of the evaluation

def load_record(runs):
    folders = sorted(p.name for p in runs.iterdir() if p.is_dir())
    if folders != [RUN_ID]:
        stop(f"the runs folder must hold exactly the evaluation {RUN_ID}, found {folders}")
    run = runs / RUN_ID
    public = run / "public"
    status = json.loads((run / "status.json").read_text(encoding="utf-8"))
    listed = {}
    for line in (public / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        listed[name] = digest
    if sorted(listed) != sorted(PUBLIC_FILES):
        stop(f"public/SHA256SUMS lists {sorted(listed)}, expected the {len(PUBLIC_FILES)} public files")
    for name, digest in listed.items():
        if sha256(public / name) != digest:
            stop(f"public/{name} does not match public/SHA256SUMS")
    if sha256(public / "SHA256SUMS") != status.get("public_sha256sums_sha256"):
        stop("public/SHA256SUMS does not match public_sha256sums_sha256 of status.json")
    if sha256(run / "run.log") != status.get("run_log_sha256"):
        stop("run.log does not match run_log_sha256 of status.json")
    expected = {"run_id": RUN_ID, "status": "PASS", "passed": True, "official": True, "dirty": False,
                "second_reading": False, "test_read_started": True, "stopped": None, "non_finite_test": [],
                "command": "evaluate",
                "attempt": {"attempt": 1, "previous": [], "second_reading": False, "earlier_readings": []},
                "hooks": {"official_configuration": True, "set": [], "changed": []}}
    wrong = [k for k, v in expected.items() if status.get(k, "<missing>") != v]
    if wrong:
        stop(f"status.json is not an official PASS at attempt 1 with no previous attempt, no stop and the test read "
             f"once: fields {wrong}")
    print(f"{RUN_ID}: public/SHA256SUMS ({len(listed)} files) and the SHA-256 of public/SHA256SUMS and run.log recorded "
          f"in status.json verified; status PASS, official, attempt 1 with no previous attempt and no second reading, "
          f"stopped null, no non-finite test score, test_read_started true, work tree clean")
    tables = {name[:-4]: read(public / name) for name in PUBLIC_FILES if name.endswith(".csv")}
    results = json.loads((public / "results.json").read_text(encoding="utf-8"))
    report = (public / "report.md").read_text(encoding="utf-8")
    return {"dir": run, "status": status, "results": results, "report": report, **tables}


def check_times(rec):
    s = rec["status"]
    fmt = "%Y-%m-%dT%H:%M:%S%z"
    started, finished = datetime.strptime(s["started"], fmt), datetime.strptime(s["finished"], fmt)
    elapsed = (finished - started).total_seconds()
    if not abs(elapsed - s["wall_seconds"]) <= 1.0 or not s["wall_seconds"] <= s["cap_hours"] * 3600:
        stop(f"wall_seconds {s['wall_seconds']} not within 1 s of finished - started ({elapsed} s) or above the cap "
             f"of {s['cap_hours']} hours")
    print(f"times: started {s['started']}, finished {s['finished']} ({elapsed:.0f} s between them), wall "
          f"{s['wall_seconds']} s, process CPU {s['process_cpu_seconds']} s, cap {s['cap_hours']} hours "
          f"(wall / cap {s['wall_seconds'] / (s['cap_hours'] * 3600):.3f})")
    return started, finished


def check_logs(rec):
    run = rec["dir"]
    log = (run / "run.log").read_text(encoding="utf-8").splitlines()
    console = (run / "console.log").read_text(encoding="utf-8").splitlines()
    if console != log[1:]:
        stop("console.log is not run.log without its first line")
    if log[0] != f"===== {rec['status']['started']} run =====" or log[-1] != "RESULT: PASS (evaluate)":
        stop("run.log does not start with the start line of the evaluation or does not end with RESULT: PASS (evaluate)")
    dev = [i for i, line in enumerate(log) if line.strip().startswith("dev reproduced ")]
    test = [i for i, line in enumerate(log) if line.strip().startswith("test scored ")]
    dev_states = sum(len(re.findall(r"E\d\d yes", log[i])) for i in dev)
    not_yes = [log[i] for i in dev if re.search(r"E\d\d (?!yes)", log[i])]
    test_states = sum(int(re.search(r"\((\d+) new states\)", log[i]).group(1)) for i in test)
    n_units = sum(len(REGISTRATIONS[r]["networks"]) for r in REGISTRATIONS) * len(PATIENCES) * len(units())
    if (not dev or not test or max(dev) > min(test) or len(dev) != n_units or len(test) != n_units or not_yes
            or dev_states != rec["status"]["dev_reproduction"]["checked"] or test_states != dev_states):
        stop(f"run.log: {len(dev)} dev lines with {dev_states} states, {len(test)} test lines with {test_states} states, "
             f"expected {n_units} units each, every dev line before the first test line and every state reproduced")
    print(f"run.log: {len(dev)} 'dev reproduced' lines ({dev_states} states, all 'yes') before the first of {len(test)} "
          f"'test scored' lines ({test_states} states); console.log equal to run.log without its first line")


def check_conditions(rec, started, finished):
    text = (rec["dir"] / "conditions.txt").read_text(encoding="utf-8")
    lines = text.splitlines()

    def after(header, k=1):
        if header not in lines:
            stop(f"conditions.txt has no section {header!r}")
        return lines[lines.index(header) + k]
    fmt = "%Y-%m-%d %H:%M:%S %z"
    before, end = datetime.strptime(after("== conditions before"), fmt), datetime.strptime(after("== conditions after"), fmt)
    git = (after("== git (commit, lines of git status --porcelain)"), after("== git (commit, lines of git status --porcelain)", 2))
    required = ("RESULT: PASS (check-inputs)", "check-inputs exit 0", "evaluate exit 0",
                "caffeinate -dims .venv/bin/python -I -B scripts/pad_bn_factorial_eval.py evaluate --attempt 1 --i-am-authorized")
    missing = [x for x in required if x not in lines]
    if (missing or not before <= started or not finished <= end or git != (rec["status"]["commit"], "0")
            or "registration record present and equal to the pinned values" not in text
            or text.count("Now drawing from 'AC Power'") != 3 or after("== nice of the launching shell") != "0"):
        stop(f"conditions.txt: launch {before} / start {started}, end {finished} / after {end}, git {git}, missing "
             f"{missing}, or the record, power adapter or nice line not as expected")
    loads = re.findall(r"load averages: ([\d.]+) ([\d.]+) ([\d.]+)", text)
    print(f"conditions.txt: launched {before:%Y-%m-%d %H:%M:%S %z} (load averages {' '.join(loads[0])}), after "
          f"{end:%Y-%m-%d %H:%M:%S %z} (load averages {' '.join(loads[1])}); check-inputs PASS with the registration "
          f"record present, evaluate exit 0, commit {git[0]}, 0 lines of git status, power adapter, nice 0")
    return loads


def check_registration(rec):
    path = rec["dir"] / "registration_record.json"
    if sha256(path) != rec["status"]["registration_record_sha256"]:
        stop("registration_record.json does not match registration_record_sha256 of status.json")
    record = json.loads(path.read_text(encoding="utf-8"))
    pairs = {k: {"merged_commit": v["merged_commit"], "head_commit": v["head_commit"]}
             for k, v in record["pull_requests"].items()}
    if pairs != rec["status"]["registration"] or any(v["trial"]["status"] != "PASS" for v in record["pull_requests"].values()):
        stop("registration_record.json: merged and head commits differ from status.json, or a trial is not PASS")
    print("registration_record.json: SHA-256 equal to status.json; " + "; ".join(
        f"PR #{k} merged {v['merged_commit'][:7]} (head {v['head_commit'][:7]})" for k, v in sorted(pairs.items())))


def check_results_header(rec):
    s, r = rec["status"], rec["results"]
    same = ("run_id", "commit", "dirty", "config_sha256", "command", "command_line", "official", "attempt", "registration",
            "registration_record_sha256", "status", "started", "finished", "wall_seconds", "process_cpu_seconds",
            "e00_bit_identity", "machine_rule", "threads")
    wrong = [k for k in same if r.get(k, "<missing>") != s.get(k, "<other>")]
    n_units = len(units()) * len(PATIENCES) * sum(len(REGISTRATIONS[x]["networks"]) for x in REGISTRATIONS)
    networks = sum(len(REGISTRATIONS[x]["networks"]) for x in REGISTRATIONS)
    if (wrong or r.get("identifiers") != IDENTIFIERS or r.get("draws") != {"seed": DRAW_SEED, "size": DRAWS}
            or r.get("guardian") != {"threshold": 0.5, "units": n_units, "cells": len(CELLS), "networks": networks}
            or r.get("checks") != s.get("checks_before_test")):
        stop(f"results.json differs from status.json in {wrong}, or identifiers, draws, guardian or checks not as expected")
    print(f"results.json: {len(same)} fields equal to status.json; identifiers {IDENTIFIERS}, draws seed {DRAW_SEED} size "
          f"{DRAWS}, guardian threshold 0.5 on {n_units} network-patience units and {len(CELLS)} cells")


# ============================================================================ counts per unit

def expected_rows(reg):
    nets = len(REGISTRATIONS[reg]["networks"])
    gap_nets = len(REGISTRATIONS[reg]["gap_networks"])
    u, p = len(units()), len(PATIENCES)
    states = sum(1 if (n, "E01") in BY_CONSTRUCTION else 3 for n in REGISTRATIONS[reg]["networks"])
    return {"units": nets * p * u * len(CELLS), "effects": nets * p * (u + 1) * 9, "gaps": gap_nets * p * (u + 1) * 3 * 7,
            "montecarlo_test": nets * (u + 1) * 9, "figure_data": nets * p * u, "one_class": nets * p * len(CELLS),
            "reproduction": states * p * u}


def check_counts(rec):
    for reg in REGISTRATIONS:
        for base, n in expected_rows(reg).items():
            if len(rec[f"{base}_{reg}"]) != n:
                stop(f"{base}_{reg}.csv has {len(rec[f'{base}_{reg}'])} rows, expected {n}")
    if len(rec["controls"]) != len(CONTROLS):
        stop(f"controls.csv has {len(rec['controls'])} rows, expected {len(CONTROLS)}")
    print("rows as expected: " + ", ".join(f"{b}_{r} {n}" for r in REGISTRATIONS for b, n in expected_rows(r).items())
          + f", controls {len(CONTROLS)}")


def load_units(rec):
    """The rows of units_*.csv by (network, patience, fold, seed, cell), with the metrics recomputed from the counts."""
    out = {}
    folds = {}
    counter = Counter()
    for reg, spec in REGISTRATIONS.items():
        rows = index(rec[f"units_{reg}"], ("network", "patience", "fold", "seed", "cell"), f"units_{reg}.csv")
        for net in spec["networks"]:
            for p in PATIENCES:
                for u in units():
                    for c in CELLS:
                        key = (net, p, *u, c)
                        if key not in rows:
                            stop(f"units_{reg}.csv has no row {key}")
                        r = rows[key]
                        n, na, nb = int(r["n_frames"]), int(r["n_attack"]), int(r["n_bona_fide"])
                        ea, eb = int(r["errors_attack"]), int(r["errors_bona_fide"])
                        if na + nb != n or not 0 <= ea <= na or not 0 <= eb <= nb or na == 0 or nb == 0:
                            stop(f"units_{reg}.csv {key}: counts not coherent (frames {n}, attack {na}, bona fide {nb}, "
                                 f"errors {ea}, {eb})")
                        source = ("E00 file" if c == "E00" else
                                  f"equal to {BY_CONSTRUCTION[(net, c)]} by construction" if (net, c) in BY_CONSTRUCTION
                                  else "scored")
                        if r["source"] != source:
                            stop(f"units_{reg}.csv {key}: source {r['source']!r}, expected {source!r}")
                        fold = folds.setdefault(u[0], (n, na, nb, r["frame_ids_sha256"]))
                        if fold != (n, na, nb, r["frame_ids_sha256"]):
                            stop(f"units_{reg}.csv {key}: frames or frame identifiers differ from the other rows of fold {u[0]}")
                        ap, bp = ea / na, eb / nb
                        again = {"apcer": ap, "bpcer": bp, "acer": (ap + bp) / 2}
                        for m in METRICS:
                            counter.compare(float(r[m]), again[m], f"units_{reg}.csv {key} {m}")
                        out[key] = {"n": (na, nb), "e": (ea, eb), **again}
    for (net, c), ref in BY_CONSTRUCTION.items():
        for p in PATIENCES:
            for u in units():
                if out[(net, p, *u, c)]["e"] != out[(net, p, *u, ref)]["e"]:
                    stop(f"{net} {p} {u} {c}: counts differ from {ref}, equal by construction")
    r = rec["results"]
    per_fold = [folds[f][0] for f in FOLDS]
    if r["test_frames_per_fold"] != per_fold or r["test_frame_ids_sha256"] != {f: folds[f][3] for f in FOLDS}:
        stop(f"test frames per fold {per_fold} or frame identifier hashes differ from results.json")
    print(f"units: {len(out)} rows; APCER, BPCER, ACER recomputed from the counts ({counter.values} values, "
          f"{counter.exact} bit-identical); test frames per fold {per_fold} (total {sum(per_fold)}), attack "
          f"{[folds[f][1] for f in FOLDS]}, bona fide {[folds[f][2] for f in FOLDS]}, equal in every row of the fold and to "
          f"results.json; E01 and E11 of ResNet-18 equal to E00 and E10")
    return out, folds, counter


def check_e00(rec, unit_rows, inputs):
    """The E00 rows are the scores of the re-estimated BN of the earlier evaluations: comparison with units.csv of the
    evaluation 20261124-ANETEVAL-7c22b1a (reduced fractions, fixed threshold 0.5)."""
    rows = index([r for r in read(inputs / E00_EVAL) if r["bn_state"] == "re-estimated" and r["threshold"] == "fixed_0.5"],
                 ("network", "patience", "fold", "seed"), "units.csv of 20261124-ANETEVAL-7c22b1a")
    n = 0
    for (net, p, f, s, c), v in unit_rows.items():
        if c != "E00":
            continue
        r = rows.get((net, p, f, s))
        if (r is None or Fraction(r["apcer"]) != Fraction(v["e"][0], v["n"][0])
                or Fraction(r["bpcer"]) != Fraction(v["e"][1], v["n"][1])
                or Fraction(r["acer"]) != (Fraction(v["e"][0], v["n"][0]) + Fraction(v["e"][1], v["n"][1])) / 2):
            stop(f"E00 of {net} patience {p} fold {f} seed {s} differs from the re-estimated state at 0.5 of "
                 f"20261124-ANETEVAL-7c22b1a")
        n += 1
    sha = rec["controls_index"]["e00_units_reproduced"]["aneteval"]["units_csv_sha256"]
    if sha != INPUTS[E00_EVAL]:
        stop("the SHA-256 of units.csv of 20261124-ANETEVAL-7c22b1a in controls.csv differs from the published file")
    print(f"E00: {n} unit rows equal, as exact fractions, to APCER, BPCER and ACER of the re-estimated state at 0.5 in "
          f"the published units.csv of 20261124-ANETEVAL-7c22b1a, whose SHA-256 is the one recorded in controls.csv")


# ============================================================================ quantities per unit and means

def combination(unit_rows, terms, p, u, m):
    """Value (pp) of a combination of cells for one unit, in the order of the terms of the command."""
    val = 0.0
    for c, net, cell in terms:
        val = val + c * unit_rows[(net, p, *u, cell)][m]
    return 100.0 * val


def effect_terms(net, effect):
    return tuple((c, net, cell) for cell, c in EFFECT_TERMS[effect])


def gap_terms(net, what):
    if what.startswith("G("):
        cell = what[2:5]
        return ((1, net, cell), (-1, REFERENCE, cell))
    effect = what.split(" ")[0]
    return effect_terms(net, effect) + tuple((-c, REFERENCE, cell) for c, _, cell in effect_terms(net, effect))


def identically_zero(unit_rows, terms, p):
    """True if, in every unit, the errors and the denominators of each class cancel term by term: the quantity is 0
    for any weight of the identifiers (e.g. dropout and interaction of ResNet-18)."""
    for u in units():
        for k in (0, 1):
            total = {}
            for c, net, cell in terms:
                v = unit_rows[(net, p, *u, cell)]
                total[(v["e"][k], v["n"][k])] = total.get((v["e"][k], v["n"][k]), 0) + c
            if any(total.values()):
                return False
    return True


def check_mean_block(rows, key_of, terms_of, unit_rows, counter, what, invalid, intervals):
    """Unit rows and "mean" row of effects_* or gaps_*: recomputed values, form of the interval, draws."""
    for key, terms in terms_of.items():
        net, p, m = key[0], key[1], key[2]
        vals = []
        for u in units():
            r = rows.get(key_of(key, level(u)))
            if r is None:
                stop(f"{what}: no row {key} {level(u)}")
            if (r["units"], r["missing_units"], r["not_evaluable_units"]) != ("1", "0", "0") or any(
                    r[c] != "NA" for c in ("low_pp", "high_pp", "valid_draws", "invalid_draws")):
                stop(f"{what}: unit row {key} {level(u)} with units/missing/not evaluable or interval fields not as expected")
            v = combination(unit_rows, terms, p, u, m)
            counter.compare(num(r["value_pp"]), v, f"{what} {key} {level(u)}")
            vals.append(float(r["value_pp"]))
        r = rows.get(key_of(key, "mean"))
        if r is None:
            stop(f"{what}: no row {key} mean")
        if (r["units"], r["missing_units"], r["not_evaluable_units"]) != (str(len(units())), "0", "0"):
            stop(f"{what}: mean row {key}: units {r['units']}, missing {r['missing_units']}, not evaluable "
                 f"{r['not_evaluable_units']}")
        again = [combination(unit_rows, terms, p, u, m) for u in units()]
        counter.compare(num(r["value_pp"]), float(np.mean(again)), f"{what} {key} mean")
        lo, hi, valid, bad = num(r["low_pp"]), num(r["high_pp"]), int(r["valid_draws"]), int(r["invalid_draws"])
        if lo is None or hi is None or lo > hi or valid + bad != DRAWS or valid < 2:
            stop(f"{what}: mean row {key}: interval [{lo}, {hi}] or draws {valid} + {bad} not as expected")
        if invalid.setdefault(m, bad) != bad:
            stop(f"{what}: mean row {key}: {bad} invalid draws, other rows of {m} have {invalid[m]}")
        if identically_zero(unit_rows, terms, p) and (lo, hi, float(r["value_pp"])) != (0.0, 0.0, 0.0):
            stop(f"{what}: mean row {key} is identically 0 for every weight, but its interval is [{lo}, {hi}]")
        intervals[(what.split(".")[0], *key)] = {"mean": float(r["value_pp"]), "low": lo, "high": hi, "valid": valid,
                                                 "invalid": bad, "units": vals,
                                                 "zero": identically_zero(unit_rows, terms, p)}


def check_effects_and_gaps(rec, unit_rows, counter):
    invalid, intervals = {}, {}
    for reg, spec in REGISTRATIONS.items():
        for base, label, keys, terms_of in (
                ("effects", spec["effects_label"], ("network", "patience", "metric", "effect"),
                 {(n, p, m, e): effect_terms(n, e) for n in spec["networks"] for p in PATIENCES for m in METRICS
                  for e in EFFECTS}),
                ("gaps", spec["gaps_label"], ("network", "patience", "metric", "quantity"),
                 {(n, p, m, q): gap_terms(n, q) for n in spec["gap_networks"] for p in PATIENCES for m in METRICS
                  for q in QUANTITIES})):
            rows = rec[f"{base}_{reg}"]
            wrong = [r for r in rows if r["registration"] != label or r["subset"] != SUBSET.get(r["patience"])
                     or (base == "gaps" and r["reference"] != REFERENCE)]
            if wrong:
                stop(f"{base}_{reg}.csv: {len(wrong)} rows with a registration, subset or reference label not as expected")
            idx = index(rows, keys + ("level",), f"{base}_{reg}.csv")
            check_mean_block(idx, lambda k, lv: (*k, lv), terms_of, unit_rows, counter, f"{base}_{reg}.csv", invalid,
                             intervals)
    print(f"effects and gaps: every unit value and every mean over the {len(units())} units recomputed from the counts "
          f"(cumulative: {counter.values} values, {counter.exact} bit-identical); every mean row with valid + invalid "
          f"draws = {DRAWS} and low <= high; invalid draws per metric, the same in every row: "
          + ", ".join(f"{m} {invalid[m]}" for m in METRICS)
          + f"; {sum(v['zero'] for v in intervals.values())} quantities identically 0 by construction, interval [0, 0]")
    # descriptive fact: a percentile interval does not necessarily contain the estimate on the original weights
    outside = [k for k, v in intervals.items() if not v["low"] <= v["mean"] <= v["high"]]
    print(f"mean rows: {len(intervals)}; estimate outside its own percentile interval: {len(outside)}"
          + "".join(f" ({' '.join(k)})" for k in outside))
    return intervals, invalid


def check_results_effects(rec, intervals):
    n = 0
    for reg, spec in REGISTRATIONS.items():
        sec = rec["results"]["registrations"].get(reg, {})
        if sec.get("registration") != spec["results_label"] or sorted(sec.get("effects_acer_patience_4", {})) != sorted(spec["networks"]):
            stop(f"results.json: section {reg} not as expected")
        for net in spec["networks"]:
            for e in EFFECTS:
                j = sec["effects_acer_patience_4"][net][e]
                v = intervals[(f"effects_{reg}", net, "4", "acer", e)]
                if (j["estimate"], j["low"], j["high"], j["valid"], j["invalid"], j["units"]) != (
                        v["mean"], v["low"], v["high"], v["valid"], v["invalid"], len(units())):
                    stop(f"results.json {reg} {net} {e} differs from the mean row of effects_{reg}.csv")
                n += 1
    print(f"results.json: the {n} ACER effects at patience 4 equal, field by field, the mean rows of effects_*.csv")


def check_report(rec, intervals):
    found = re.findall(r"^\| (\S+) \| (.+) \| (.+) \| (.+) \|$", rec["report"], re.M)
    rows = {r[0]: r[1:] for r in found if r[0] not in ("network", "---")}
    n = 0
    for reg, spec in REGISTRATIONS.items():
        for net in spec["networks"]:
            if net not in rows:
                stop(f"report.md has no row for {net}")
            for e, cell in zip(EFFECTS, rows[net]):
                v = intervals[(f"effects_{reg}", net, "4", "acer", e)]
                text = f"{v['mean']:.2f} [{v['low']:.2f}, {v['high']:.2f}]"
                if cell.strip() != text:
                    stop(f"report.md {net} {e}: {cell.strip()!r}, expected {text!r}")
                n += 1
    if len(rows) != n // len(EFFECTS):
        stop(f"report.md has {len(rows)} network rows, expected {n // len(EFFECTS)}")
    print(f"report.md: the {n} cells of its two tables equal the means and intervals of effects_*.csv rounded to 2 "
          f"decimals")


# ============================================================================ Monte Carlo, figure, one class, controls

def dev_scale(inputs, reg, net, m, e):
    """s_MC (pp) and |H-bar|/2 (pp) from the unit rows of the development montecarlo.csv (§6.4)."""
    rows = [r for r in read(inputs / REGISTRATIONS[reg]["dev_montecarlo"])
            if (r["network"], r["metric"], r["effect"]) == (net, f"{m}_05", e) and r["level"] != "mean"]
    if len(rows) != len(units()):
        stop(f"development montecarlo.csv of {reg}: {len(rows)} unit rows for {net} {m} {e}, expected {len(units())}")
    hs = [float(r["h_halves"]) for r in rows]
    return 100.0 * math.sqrt(sum(h ** 2 for h in hs) / len(hs)) / 2, 100.0 * abs(sum(hs) / len(hs)) / 2


def check_montecarlo(rec, inputs, counter):
    summary = []
    for reg, spec in REGISTRATIONS.items():
        rows = index(rec[f"montecarlo_test_{reg}"], ("network", "metric", "effect", "level"), f"montecarlo_test_{reg}.csv")
        eff = index(rec[f"effects_{reg}"], ("network", "patience", "metric", "effect", "level"), f"effects_{reg}.csv")
        for net in spec["networks"]:
            for m in METRICS:
                for e in EFFECTS:
                    s, half = dev_scale(inputs, reg, net, m, e)
                    labels = []
                    for lv in [level(u) for u in units()] + ["mean"]:
                        r = rows.get((net, m, e, lv))
                        what = f"montecarlo_test_{reg}.csv {net} {m} {e} {lv}"
                        if r is None or r["comparison"] != MC_COMPARISON or r["units"] != (
                                str(len(units())) if lv == "mean" else "1"):
                            stop(f"{what}: missing, or units or comparison label not as expected")
                        x = float(eff[(net, "4", m, e, lv)]["value_pp"])
                        counter.compare(num(r["test_effect_pp"]), x, f"{what} test_effect_pp")
                        recorded_s = num(r["dev_s_mc_pp"])
                        counter.compare(recorded_s, s, f"{what} dev_s_mc_pp")
                        counter.compare(num(r["dev_abs_h_bar_half_pp"]), half if lv == "mean" else None,
                                        f"{what} dev_abs_h_bar_half_pp")
                        # the registered rule, applied to the recorded s_MC (equal to the recomputed one within TOL)
                        if recorded_s == 0:
                            ratio, label = None, ("1" if x == 0 else "NA")
                        else:
                            ratio, label = abs(x) / recorded_s, ("1" if abs(x) <= WITHIN * recorded_s else "0")
                        counter.compare(num(r["ratio_to_dev_s_mc"]), ratio, f"{what} ratio_to_dev_s_mc")
                        if r["within_view_variability"] != label:
                            stop(f"{what}: label {r['within_view_variability']}, recomputed {label}")
                        if lv != "mean":
                            labels.append(label)
                    mean = rows[(net, m, e, "mean")]
                    summary.append([reg, net, m, e, mean["test_effect_pp"], mean["dev_s_mc_pp"], mean["dev_abs_h_bar_half_pp"],
                                    mean["ratio_to_dev_s_mc"], mean["within_view_variability"], labels.count("1"),
                                    labels.count("0"), labels.count("NA")])
    print(f"montecarlo_test: every row recomputed (test effect from effects_*.csv; s_MC and |H-bar|/2 from the unit rows "
          f"of the development montecarlo.csv at patience 4; ratio and label with the rule of the registered §6.4); "
          f"{len(summary)} network-metric-effect blocks; cumulative {counter.values} values, {counter.exact} bit-identical, "
          f"{counter.na} fields NA in both")
    return summary


def check_figure(rec, inputs, unit_rows, counter):
    n = 0
    for reg, spec in REGISTRATIONS.items():
        rows = index(rec[f"figure_data_{reg}"], ("network", "patience", "fold", "seed"), f"figure_data_{reg}.csv")
        for p in PATIENCES:
            cells = index([r for r in read(inputs / spec["dev_cells"][p]) if r["cell"] == "E00" and r["views"] == "all"],
                          ("network", "fold", "seed"), f"development cells.csv {reg} {p}")
            for net in spec["networks"]:
                for u in units():
                    r, c = rows.get((net, p, *u)), cells.get((net, *u))
                    what = f"figure_data_{reg}.csv {net} {p} {level(u)}"
                    if r is None or c is None:
                        stop(f"{what}: no row in the figure data or in the development cells.csv")
                    epoch = int(r["restored_epoch"])
                    if r["restored_epoch"] != c["restored_epoch"] or r["ema_coefficient"] != c["ema_coefficient"]:
                        stop(f"{what}: restored epoch or EMA coefficient differs from the development cells.csv")
                    if not abs(float(r["ema_coefficient"]) - float(np.float64(0.99) ** (88 * epoch))) <= 1e-12:
                        stop(f"{what}: EMA coefficient {r['ema_coefficient']} is not 0.99^(88 x {epoch})")
                    for col, terms in (("augmentation_acer_pp", effect_terms(net, "augmentation")),
                                       ("dropout_acer_pp", effect_terms(net, "dropout")),
                                       ("e11_minus_e00_acer_pp", ((1, net, "E11"), (-1, net, "E00")))):
                        counter.compare(num(r[col]), combination(unit_rows, terms, p, u, "acer"), f"{what} {col}")
                    n += 1
    print(f"figure_data: {n} rows; restored epoch and EMA coefficient equal to the development cells.csv and the "
          f"coefficient equal to 0.99^(88 e); A, D and E11 - E00 in ACER recomputed from the counts")


def check_one_class(rec, unit_rows):
    total = 0
    for reg, spec in REGISTRATIONS.items():
        rows = index(rec[f"one_class_{reg}"], ("network", "patience", "cell"), f"one_class_{reg}.csv")
        for net in spec["networks"]:
            for p in PATIENCES:
                for c in CELLS:
                    vs = [unit_rows[(net, p, *u, c)] for u in units()]
                    bf = sum(v["e"][0] == v["n"][0] and v["e"][1] == 0 for v in vs)
                    att = sum(v["e"][0] == 0 and v["e"][1] == v["n"][1] for v in vs)
                    r = rows.get((net, p, c))
                    if r is None or (r["units"], r["one_class"], r["all_bona_fide"], r["all_attack"]) != (
                            str(len(units())), str(bf + att), str(bf), str(att)):
                        stop(f"one_class_{reg}.csv {net} {p} {c}: recorded {r and dict(r)}, recomputed {bf} all bona fide, "
                             f"{att} all attack")
                    total += bf + att
    print(f"one_class: recomputed from the counts; units deciding every test frame bona fide or every frame attack at "
          f"0.5: {total}")
    return total


def check_reproduction(rec):
    n, worst, gap = 0, 0.0, 0.0
    for reg, spec in REGISTRATIONS.items():
        rows = index(rec[f"reproduction_{reg}"], ("network", "patience", "fold", "seed", "cell"), f"reproduction_{reg}.csv")
        for net in spec["networks"]:
            for p in PATIENCES:
                for u in units():
                    for c in ("E10",) if (net, "E01") in BY_CONSTRUCTION else ("E10", "E01", "E11"):
                        r = rows.get((net, p, *u, c))
                        if (r is None or r["pass"] != "1" or r["ids_equal"] != "1" or r["n_dev"] != "400"
                                or not float(r["max_abs_diff"]) <= float(r["tolerance"]) or float(r["tolerance"]) != 1e-5
                                or int(r["discordant_05"]) > int(r["discordant_tolerance"]) or r["discordant_tolerance"] != "0"):
                            stop(f"reproduction_{reg}.csv {net} {p} {u} {c}: missing or not a reproduction within 1e-5 "
                                 f"with 0 discordant decisions")
                        worst, gap = max(worst, float(r["max_abs_diff"])), max(gap, float(r["softmax_gap"]))
                        n += 1
    d = rec["status"]["dev_reproduction"]
    if (d["checked"], d["passed"], d["failed"]) != (n, n, []) or rec["results"]["dev_reproduction"] != {"checked": n, "passed": n}:
        stop(f"dev reproduction: {n} rows against status.json {d} and results.json {rec['results']['dev_reproduction']}")
    print(f"reproduction: {n} new states reproduced on the dev, identifiers equal, maximum absolute difference {worst!r} "
          f"(tolerance 1e-05), 0 discordant decisions at 0.5, largest softmax gap {gap:.3g}; equal to status.json and "
          f"results.json")
    return n


def check_controls(rec):
    rows = index(rec["controls"], ("control",), "controls.csv")
    if sorted(k[0] for k in rows) != sorted(CONTROLS) or any(r["pass"] != "1" for r in rows.values()):
        stop("controls.csv: the eight controls are not all present and passed")
    detail = {k[0]: json.loads(r["detail"]) for k, r in rows.items()}
    s = rec["status"]
    nets = sum(len(REGISTRATIONS[x]["networks"]) for x in REGISTRATIONS)
    if (detail["registration_record"] != s["registration"]
            or detail["e00_statistics_bit_identical_to_the_parents"] != s["e00_bit_identity"]
            or detail["checks_before_results"] != s["checks_before_test"]
            or detail["e00_units_reproduced"] != rec["results"]["e00_units_reproduced"]
            or not all(v["exact"] for v in detail["e00_units_reproduced"].values())
            or detail["guardian"] != rec["results"]["guardian"]
            or detail["monte_carlo_scale_rows"] != {"quantities": nets * 9}):
        stop("controls.csv: details differ from status.json or results.json")
    rec["controls_index"] = detail
    print(f"controls.csv: {len(CONTROLS)} controls, all pass 1; details equal to status.json and results.json "
          f"(E00 statistics bit-identical in {s['e00_bit_identity']['statistics_identical']} of "
          f"{s['e00_bit_identity']['units']} units; units.csv of the two earlier evaluations reproduced exactly)")
    return [[k, r["pass"], r["detail"]] for k, r in ((k[0], r) for k, r in rows.items())]


def check_inputs(inputs):
    for rel, digest in INPUTS.items():
        if not (inputs / rel).is_file() or sha256(inputs / rel) != digest:
            stop(f"inputs/{rel} is missing or does not match its published SHA-256")
    print(f"inputs: {len(INPUTS)} copies of published files, SHA-256 equal to the published SHA256SUMS")


# ============================================================================ summaries

def side(v):
    if v["zero"]:
        return "identically zero"
    if v["low"] > 0:
        return "above zero"
    if v["high"] < 0:
        return "below zero"
    return "contains zero"


def summaries(intervals):
    effects, gaps = [], []
    for key, v in intervals.items():
        what, net, p, m, q = key
        xs = v["units"]
        row = [net, p, SUBSET[p], m, q, f"{v['mean']:.6f}", f"{v['low']:.6f}", f"{v['high']:.6f}", side(v), v["valid"],
               v["invalid"], sum(x > 0 for x in xs), sum(x < 0 for x in xs), sum(x == 0 for x in xs),
               f"{min(xs):.6f}", f"{max(xs):.6f}"]
        (effects if what.startswith("effects") else gaps).append([what.split("_")[1].split(".")[0], *row])
    return effects, gaps


def cell_means(unit_rows):
    rows = []
    for reg, spec in REGISTRATIONS.items():
        for net in spec["networks"]:
            for p in PATIENCES:
                for c in CELLS:
                    vs = [unit_rows[(net, p, *u, c)] for u in units()]
                    rows.append([reg, net, p, c, len(vs)] + [f"{100.0 * float(np.mean([v[m] for v in vs])):.6f}"
                                                             for m in ("apcer", "bpcer", "acer")]
                                + [sum(v["n"][0] for v in vs), sum(v["n"][1] for v in vs)])
    return rows


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 3:
        raise SystemExit("usage: python derive.py <runs folder> <inputs folder> <output folder>")
    runs, inputs, out = (Path(a) for a in argv)
    check_inputs(inputs)
    rec = load_record(runs)
    started, finished = check_times(rec)
    check_logs(rec)
    check_conditions(rec, started, finished)
    check_registration(rec)
    check_results_header(rec)
    check_counts(rec)
    controls = check_controls(rec)
    unit_rows, folds, counter = load_units(rec)
    check_e00(rec, unit_rows, inputs)
    intervals, invalid = check_effects_and_gaps(rec, unit_rows, counter)
    check_results_effects(rec, intervals)
    check_report(rec, intervals)
    mc = check_montecarlo(rec, inputs, counter)
    check_figure(rec, inputs, unit_rows, counter)
    check_one_class(rec, unit_rows)
    check_reproduction(rec)
    print(f"recomputed numeric values: {counter.values}, all within {TOL:g} pp absolute, bit-identical: {counter.exact}; "
          f"fields NA as recorded and as recomputed: {counter.na}")
    effects, gaps = summaries(intervals)
    head = ["registration", "network", "patience", "subset", "metric"]
    tail = ["mean_pp", "low_pp", "high_pp", "interval_vs_zero", "valid_draws", "invalid_draws", "units_positive",
            "units_negative", "units_zero", "min_unit_pp", "max_unit_pp"]
    out.mkdir(parents=True, exist_ok=True)
    per_registration = {
        "effects_summary": (head + ["effect"] + tail, effects),
        "gaps_summary": (head + ["quantity"] + tail, gaps),
        "cell_means": (["registration", "network", "patience", "cell", "units", "apcer_mean_pp", "bpcer_mean_pp",
                        "acer_mean_pp", "attack_frames_summed", "bona_fide_frames_summed"], cell_means(unit_rows)),
        "montecarlo_test_summary": (["registration", "network", "metric", "effect", "mean_test_effect_pp",
                                     "dev_s_mc_pp", "dev_abs_h_bar_half_pp", "ratio_to_dev_s_mc",
                                     "mean_within_view_variability", "units_within", "units_not_within",
                                     "units_na"], mc)}
    # one file per registration and table (extension note §5 point 3: no common table of the five networks); the
    # controls are those of the whole evaluation and have no network rows
    written = {f"{name}_{reg}": (header, [r for r in rows if r[0] == reg])
               for name, (header, rows) in per_registration.items() for reg in REGISTRATIONS}
    written["controls_summary"] = (["control", "pass", "detail"], controls)
    for name, (header, rows) in written.items():
        write(out / f"{name}.csv", header, rows)
    print("written: " + "; ".join(f"{name}.csv {len(rows)} rows" for name, (_, rows) in written.items()))


if __name__ == "__main__":
    main()
