"""Summaries of the two complete runs of the 2x2 BN re-estimation on fitting/dev extended to the three AttackNets
(scopes p4-36 and p12-36), derived from the public outputs and status.json of each run only, with the reproduction
checks that this folder relies on.

Reads, for each run folder <runs>/<run>/: status.json, run.log and public/ (SHA256SUMS, cells.csv, controls.csv,
effects.csv, montecarlo.csv, layers.csv). Writes, in the output folder:
  runs_summary.csv       per run: outcome, attempt, times, peak memory, cap and the updated estimate of the
                         registration;
  controls_summary.csv   per run and control: rows, rows passed, and the maxima or counts of the recorded fields;
  dev_cells_mean.csv     per run, network and cell (views all): unweighted means over the twelve fold-seed units of
                         APCER, BPCER and ACER at 0.5 (percentage points), decisions at 0.5 changed from E00,
                         layers_reused;
  dev_effects.csv        per run, network, metric and effect (views all): mean, minimum, maximum (percentage points) and
                         the number of units with a non-zero, positive and negative value (non-zero: above 1e-12);
  montecarlo_summary.csv p4-36 only: per network, metric and effect, the row "mean" of montecarlo.csv and the number of
                         unit rows labelled within, not within and NA;
  layers_summary.csv     per run, network, cell and layer (views all): units, units with the layer reused, the median
                         over the units of var_ratio_median, mean_shift_median, vs_e00_var_ratio_median and
                         vs_e00_mean_shift_median (over the units where the value is finite), and the number of units
                         where vs_e00_var_ratio_median is nan;
  units_across_runs.csv  per network, fold and seed: restored epoch in each run, whether the cell rows and the layer
                         rows (views all) are identical in the two runs except the column run, and whether the SHA-256
                         of the trainable weights and of the checkpoint file recorded by the weights control are equal.
There are 27 stop conditions, each a call of stop() or the usage message; a failed check stops with SystemExit and its
message, and each passed check prints one line. check_derive.py has a test for each of them.

Numeric tolerance of the recomputations: 1e-12 absolute. The metrics are proportions with denominators 200 (APCER,
BPCER) or 400 (ACER) frames, so two different values of a metric, or of an effect, differ by at least 0.0025; in these
runs 9 recorded effects of p4-36 and 2 of p12-36 are not 0 but at most 2.78e-17, the interaction computed as a sum of
four terms whose exact value is 0, a floating-point residue. The Monte Carlo quantities are not on that grid:
|H-bar|/2 is a multiple of 0.0025 / 24, s_MC is 0 or at least 7.2e-4 in p4-36, and of the recorded ratios
|effect| / s_MC 130 are NA, 64 are 0, 154 are between 0.215 and 423, and 3 are between 2.4e-15 and 1.6e-14 (unit
rows whose effect is one of those residues; their label is within, as for an effect of 0). Except for these residues,
1e-12 is many orders of magnitude below every non-zero value and only absorbs a different order of the floating-point
operations (relative error of order 1e-16); the log prints the counts. It also gives the number of numeric values
reproduced bit for bit and, separately, the number of fields that are NA both as recorded and as recomputed.
Standard library only. Usage: python derive.py <runs folder> <output folder>
"""
import csv
import hashlib
import json
import math
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

TOL = 1e-12
NETWORKS = ("AttackNetV1", "AttackNetV2_1", "AttackNetV2_2")
# The tag of each network in the unit labels and in the column run (anet_<tag>_p<patience>).
TAGS = {"AttackNetV1": "v1", "AttackNetV2_1": "v2_1", "AttackNetV2_2": "v2_2"}
# The layers that take the statistics of the reference cell in E01 and E11 (NOTE.md of the extension, section 2).
REUSED = ("bn1_1", "bn1_final")
REFERENCE = {"E01": "E00", "E11": "E10"}
# Columns of layers.csv that a reused layer copies from its reference cell (the writer copies the statistics; reused and
# the two consistency columns come from the pass of the cell itself).
LAYER_COPIED = ("count", "views_used", "var_ratio_min", "var_ratio_median", "var_ratio_max", "mean_shift_min",
                "mean_shift_median", "mean_shift_max", "vs_e00_var_ratio_median", "vs_e00_mean_shift_median")
CELLS = ("E00", "E10", "E01", "E11")
HALVES = ("101-104", "105-108")
METRICS = ("acer_05", "apcer_05", "bpcer_05")
EFFECTS = ("augmentation", "dropout", "interaction")
EFFECT_COLUMNS = {"augmentation": "augmentation_E10_minus_E00", "dropout": "dropout_E01_minus_E00",
                  "interaction": "interaction_E11_minus_E10_minus_E01_plus_E00"}
LAYERS = {"AttackNetV1": 5, "AttackNetV2_1": 5, "AttackNetV2_2": 5}
# Columns of cells.csv computed from the development scores and the fitting pass of a cell (layers_reused excluded).
CELL_METRIC_COLUMNS = ("n", "n_attack", "n_bona_fide", "apcer_05", "bpcer_05", "acer_05", "decided_attack_05", "auroc",
                       "val_loss", "accuracy", "eer_threshold", "max_abs_dp_vs_e00", "mean_abs_dp_vs_e00",
                       "decisions_changed_05_vs_e00", "fitting_accuracy", "fitting_loss")
# The registered scopes: patience, Monte Carlo halves, units and rows of controls.csv of the run.
SCOPES = {"p4-36": {"patience": 4, "halves": True, "units": 36, "controls": 405},
          "p12-36": {"patience": 12, "halves": False, "units": 36, "controls": 261}}
# Updated estimate of the complete runs, wall seconds, typed from estimate/estimate_full_runs.txt of the registration
# folder research/pad-anet-bn-factorial/ (that file is not part of this folder); check_derive.py pins the two values.
ESTIMATE = {"p4-36": 77886.8, "p12-36": 42311.6}
EXPECTED_DEV = (400, 200, 200)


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


def stop(message):
    raise SystemExit("STOP: " + message)


def pp(value):
    text = f"{value * 100:.6f}"
    return "0.000000" if text in ("-0.000000",) else text


def num(text):
    return None if text == "NA" else float(text)


def close(a, b):
    if a is None or b is None:
        return a is None and b is None
    return abs(a - b) <= TOL


class Counter:
    """Counts the numeric values recomputed, those equal bit for bit to the recorded ones, and the fields NA in both."""

    def __init__(self):
        self.values, self.exact, self.na = 0, 0, 0

    def compare(self, recorded, recomputed, what):
        if not close(recorded, recomputed):
            stop(f"{what}: recorded {recorded!r}, recomputed {recomputed!r}")
        if recorded is None:
            self.na += 1
            return
        self.values += 1
        self.exact += int(recorded == recomputed)


def load_run(folder):
    status = json.loads((folder / "status.json").read_text(encoding="utf-8"))
    scope = status.get("scope", {}).get("name")
    if scope not in SCOPES:
        stop(f"{folder.name}: scope {scope!r} is not one of {sorted(SCOPES)}")
    spec = SCOPES[scope]
    public = folder / "public"
    for line in (public / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        if sha256(public / name) != digest:
            stop(f"{folder.name}: public/{name} does not match public/SHA256SUMS")
    if sha256(public / "SHA256SUMS") != status.get("public_sha256sums_sha256"):
        stop(f"{folder.name}: public/SHA256SUMS does not match public_sha256sums_sha256 of status.json")
    if sha256(folder / "run.log") != status.get("run_log_sha256"):
        stop(f"{folder.name}: run.log does not match run_log_sha256 of status.json")
    units = status["scope"]["units"]
    if (status.get("status") != "PASS" or status.get("passed") is not True or status.get("attempt") != {"attempt": 1, "previous": []}
            or status.get("stopped") is not None):
        stop(f"{folder.name}: status.json is not PASS at attempt 1 with no previous attempt and no stop")
    if len(units) != spec["units"] or status.get("complete_units") != units:
        stop(f"{folder.name}: {len(status.get('complete_units') or [])} complete units of {len(units)}, "
             f"expected {spec['units']} complete units equal to the scope")
    tables = {name: read(public / f"{name}.csv") for name in ("cells", "controls", "effects", "montecarlo", "layers")}
    print(f"{folder.name}: public/SHA256SUMS ({len((public / 'SHA256SUMS').read_text().splitlines())} files) and the two "
          f"SHA-256 of status.json verified; status PASS, attempt 1, {len(units)} of {spec['units']} units complete")
    return {"id": folder.name, "scope": scope, "spec": spec, "status": status, "units": units, **tables}


def unit_keys(run):
    """(network, fold, seed) of each unit of the scope, from the labels of status.json, in the order of the run."""
    out = []
    for label in run["units"]:
        m = re.fullmatch(r"(v1|v2_1|v2_2)-p(\d+)_(\w+?)_fold(\d+)_seed(\d+)", label)
        if (m is None or m.group(3) not in NETWORKS or TAGS[m.group(3)] != m.group(1)
                or m.group(2) != str(run["spec"]["patience"])):
            stop(f"{run['id']}: unexpected unit label {label}")
        out.append((m.group(3), m.group(4), m.group(5)))
    return out


def run_name(network, patience):
    return f"anet_{TAGS[network]}_p{patience}"


def level_label(unit, patience):
    return f"{TAGS[unit[0]]}-p{patience}_{unit[0]}_fold{unit[1]}_seed{unit[2]}"


def check_counts(run):
    keys, spec = unit_keys(run), run["spec"]
    views = ["all"] + (list(HALVES) if spec["halves"] else [])
    per_unit = 4 + (6 if spec["halves"] else 0)
    expected = {"cells": len(keys) * per_unit, "effects": len(keys) * 3 * len(views),
                "montecarlo": (sum(1 for n in NETWORKS if any(k[0] == n for k in keys)) * 9
                               + len(keys) * 9) if spec["halves"] else 0,
                "layers": sum(LAYERS[k[0]] * per_unit for k in keys), "controls": spec["controls"]}
    for name, n in expected.items():
        if len(run[name]) != n:
            stop(f"{run['id']}: {name}.csv has {len(run[name])} rows, expected {n}")
    for name in ("cells", "controls", "effects", "layers"):
        found = {(r["network"], r["fold"], r["seed"]) for r in run[name]}
        if found != set(keys) or any(r["run"] != run_name(r["network"], spec["patience"]) for r in run[name]):
            stop(f"{run['id']}: the units of {name}.csv are not the {len(keys)} units of the scope")
    cells = {(r["network"], r["fold"], r["seed"], r["cell"], r["views"]) for r in run["cells"]}
    for k in keys:
        for c in CELLS:
            for v in ["all"] + (list(HALVES) if spec["halves"] and c != "E00" else []):
                if (*k, c, v) not in cells:
                    stop(f"{run['id']}: unit {k} has no row {c} {v} in cells.csv")
    dev = {(int(r["n"]), int(r["n_attack"]), int(r["n_bona_fide"])) for r in run["cells"]}
    if dev != {EXPECTED_DEV}:
        stop(f"{run['id']}: development frames per row {sorted(dev)}, expected {EXPECTED_DEV}")
    print(f"{run['id']}: rows as expected ({', '.join(f'{k} {v}' for k, v in expected.items())}); every unit has its "
          f"cells; development frames in every row: {EXPECTED_DEV[0]} ({EXPECTED_DEV[1]} attack, {EXPECTED_DEV[2]} bona fide)")
    return keys


def check_controls(run):
    failed = [r for r in run["controls"] if r["pass"] != "1"]
    if failed:
        stop(f"{run['id']}: {len(failed)} control rows not passed, first {failed[0]['control']} of "
             f"{failed[0]['network']} fold {failed[0]['fold']} seed {failed[0]['seed']}")
    print(f"{run['id']}: {len(run['controls'])} control rows, all pass = 1")


def cell_index(run):
    return {(r["network"], r["fold"], r["seed"], r["cell"], r["views"]): r for r in run["cells"]}


def check_effects(run, keys, counter):
    cells = cell_index(run)
    views = ["all"] + (list(HALVES) if run["spec"]["halves"] else [])
    recorded = {}
    for r in run["effects"]:
        key = (r["network"], r["fold"], r["seed"], r["views"], r["metric"])
        if key in recorded:
            stop(f"{run['id']}: duplicate row {key} in effects.csv")
        recorded[key] = r
    for k in keys:
        for v in views:
            for m in METRICS:
                if (*k, v, m) not in recorded:
                    stop(f"{run['id']}: no row {v} {m} for unit {k} in effects.csv")
                x = {c: float(cells[(*k, c, "all" if c == "E00" else v)][m]) for c in CELLS}
                again = {"augmentation": x["E10"] - x["E00"], "dropout": x["E01"] - x["E00"],
                         "interaction": x["E11"] - x["E10"] - x["E01"] + x["E00"]}
                for e in EFFECTS:
                    counter.compare(num(recorded[(*k, v, m)][EFFECT_COLUMNS[e]]), again[e],
                                    f"{run['id']}: effects.csv {k} {v} {m} {e}")
    residues = [float(r[col]) for r in recorded.values() for col in EFFECT_COLUMNS.values()
                if r[col] != "NA" and 0 < abs(float(r[col])) <= TOL]
    print(f"{run['id']}: effects.csv recomputed from cells.csv for views {', '.join(views)} "
          f"({len(recorded) * 3} values); recorded effects different from 0 but within {TOL:g} of it: {len(residues)}"
          + (f" (largest {max(abs(x) for x in residues):.3g})" if residues else ""))
    return recorded


def check_montecarlo(run, keys, effects, counter):
    if not run["spec"]["halves"]:
        print(f"{run['id']}: montecarlo.csv has the header only, as registered for a scope without halves")
        return
    patience = run["spec"]["patience"]
    rows = {(r["network"], r["metric"], r["effect"], r["level"]): r for r in run["montecarlo"]}
    if len(rows) != len(run["montecarlo"]):
        stop(f"{run['id']}: duplicate rows in montecarlo.csv")
    checked = 0
    for net in NETWORKS:
        units = [k for k in keys if k[0] == net]
        for m in METRICS:
            for e in EFFECTS:
                col = EFFECT_COLUMNS[e]
                values, hs = [], []
                for k in units:
                    values.append(float(effects[(*k, "all", m)][col]))
                    hs.append(float(effects[(*k, HALVES[0], m)][col]) - float(effects[(*k, HALVES[1], m)][col]))
                s = math.sqrt(sum(h ** 2 for h in hs) / len(hs)) / 2
                levels = [(level_label(k, patience), 1, x, h, None) for k, x, h in zip(units, values, hs)]
                hbar = sum(hs) / len(hs)
                levels.append(("mean", len(units), sum(values) / len(values), hbar, abs(hbar) / 2))
                for level, n, x, h, half in levels:
                    r = rows.get((net, m, e, level))
                    if r is None:
                        stop(f"{run['id']}: no montecarlo.csv row {net} {m} {e} {level}")
                    if s == 0:
                        ratio, label = None, ("1" if x == 0 else "NA")
                    else:
                        ratio, label = abs(x) / s, ("1" if abs(x) <= 2 * s else "0")
                    what = f"{run['id']}: montecarlo.csv {net} {m} {e} {level}"
                    if r["units"] != str(n):
                        stop(f"{what}: units {r['units']}, expected {n}")
                    for field, again in (("effect_value", x), ("h_halves", h), ("abs_h_bar_half", half), ("s_mc", s),
                                         ("ratio_to_s_mc", ratio)):
                        counter.compare(num(r[field]), again, f"{what} {field}")
                    if r["within_view_variability"] != label:
                        stop(f"{what}: label {r['within_view_variability']}, recomputed {label}")
                    checked += 1
    print(f"{run['id']}: montecarlo.csv recomputed from effects.csv per NOTE.md section 6.4 ({checked} rows: H_u, "
          f"s_MC, H-bar, |H-bar|/2, ratio, label and the NA rules)")
    # the recorded values on which the tolerance is judged (docstring): ratios, s_MC and the residues of rounding
    ratios = [num(r["ratio_to_s_mc"]) for r in run["montecarlo"]]
    nonzero = [x for x in ratios if x]
    residues = [r for r in run["montecarlo"] if num(r["ratio_to_s_mc"]) and num(r["ratio_to_s_mc"]) < 1e-9]
    s_values = sorted({float(r["s_mc"]) for r in run["montecarlo"]} - {0.0})
    print(f"{run['id']}: recorded ratios: NA {ratios.count(None)}, 0 {ratios.count(0.0)}, non-zero {len(nonzero)}"
          + (f"; above 1e-9: {len([x for x in nonzero if x >= 1e-9])}, from {min(x for x in nonzero if x >= 1e-9):.3g} to "
             f"{max(nonzero):.3g}" if any(x >= 1e-9 for x in nonzero) else "")
          + f"; below 1e-9: {len(residues)}"
          + "".join(f" ({r['network']} {r['metric']} {r['effect']} {r['level']}: ratio {r['ratio_to_s_mc']}, effect "
                    f"{r['effect_value']})" for r in residues)
          + (f"; smallest non-zero s_MC {min(s_values):.4g}" if s_values else "; s_MC 0 in every row"))


def check_reuse(run, keys):
    """NOTE.md of the extension, section 2, "Reused layers": in E01 and E11 the layers bn1_1 and bn1_final take the
    statistics of the reference cell (E00 for E01, E10 for E11; for a view half, E00 of all views or E10 of the same
    half), and no other layer and no other cell does. Checked in cells.csv (layers_reused 2 in E01 and E11, 0 in E00 and
    E10) and in layers.csv (reused 1 exactly on those layers, and their row equal to the row of the reference cell in
    every column that the writer copies)."""
    for r in run["cells"]:
        expected = str(len(REUSED)) if r["cell"] in REFERENCE else "0"
        if r["layers_reused"] != expected:
            stop(f"{run['id']}: {r['network']} fold {r['fold']} seed {r['seed']} {r['cell']} {r['views']}: layers_reused "
                 f"{r['layers_reused']}, expected {expected}")
    index = {(r["network"], r["fold"], r["seed"], r["cell"], r["views"], r["layer"]): r for r in run["layers"]}
    rows = 0
    for (net, fold, seed, c, v, layer), r in index.items():
        expected = "1" if c in REFERENCE and layer in REUSED else "0"
        if r["reused"] != expected:
            stop(f"{run['id']}: {net} fold {fold} seed {seed} {c} {v} {layer}: reused {r['reused']}, expected {expected}")
        if expected == "1":
            ref = index[(net, fold, seed, REFERENCE[c], "all" if REFERENCE[c] == "E00" else v, layer)]
            diff = [col for col in LAYER_COPIED if r[col] != ref[col]]
            if diff:
                stop(f"{run['id']}: {net} fold {fold} seed {seed} {c} {v} {layer} differs from its reference cell "
                     f"{REFERENCE[c]} in {', '.join(diff)}")
            rows += 1
    print(f"{run['id']}: layers_reused 2 in every E01 and E11 row and 0 in every E00 and E10 row of cells.csv; reused "
          f"exactly on {' and '.join(REUSED)} of E01 and E11 in layers.csv ({rows} rows), each equal to the row of its "
          f"reference cell in the {len(LAYER_COPIED)} copied columns")


def runs_summary(runs):
    rows = []
    for run in runs:
        s = run["status"]
        rows.append([run["scope"], run["id"], s["status"], s["attempt"]["attempt"], len(s["attempt"]["previous"]),
                     s["started"], s["finished"], len(s["complete_units"]), s["commit"], s["config_sha256"],
                     s["wall_seconds"], s["process_cpu_seconds"], s["peak_rss_gb"], s["cap_minutes"],
                     f"{s['wall_seconds'] / (s['cap_minutes'] * 60):.3f}", ESTIMATE[run["scope"]],
                     f"{s['wall_seconds'] / ESTIMATE[run['scope']]:.3f}"])
    return rows


def flatten(detail, prefix=""):
    for k, v in detail.items():
        if isinstance(v, dict):
            yield from flatten(v, f"{prefix}{k}.")
        else:
            yield prefix + k, v


def controls_summary(run):
    """Per control name: rows, rows passed, and for each recorded field the maximum (numbers that measure a difference
    or a count of discordant decisions) or the number of rows where it is true (booleans). For the mask controls the
    largest |zeros - rate x values| / band over the layers, where band is the binomial band of NOTE.md section 4."""
    groups = defaultdict(list)
    for r in run["controls"]:
        name = "masks_" + r["control"].split("_", 2)[1] if r["control"].startswith("masks_") else r["control"]
        groups[name].append(r)
    measured = ("max_abs_diff", "discordant_05", "discordant_eer", "threshold_abs_diff", "outside")
    out = []
    for name, rs in groups.items():
        fields = defaultdict(list)
        for r in rs:
            detail = json.loads(r["detail"])
            if name.startswith("masks_"):
                fields["max_deviation_over_band"].extend(
                    abs(d["zeros"] - d["rate"] * d["values"]) / d["band"] for d in detail.values())
                continue
            for path, v in flatten(detail):
                if path == "pass":
                    continue
                if isinstance(v, bool):
                    fields[path].append(v)
                elif isinstance(v, (int, float)) and path.split(".")[-1] in measured:
                    fields[path].append(abs(v))
        out.append([run["scope"], name, len(rs), sum(r["pass"] == "1" for r in rs), "pass", sum(r["pass"] == "1" for r in rs)])
        for path, vs in fields.items():
            if all(isinstance(v, bool) for v in vs):
                out.append([run["scope"], name, len(rs), sum(r["pass"] == "1" for r in rs), f"{path} (rows true)", sum(vs)])
            else:
                out.append([run["scope"], name, len(rs), sum(r["pass"] == "1" for r in rs), f"{path} (maximum)",
                            f"{max(vs):.4f}" if name.startswith("masks_") else repr(max(vs))])
    return out


def dev_cells_mean(run, keys):
    cells = cell_index(run)
    rows = []
    for net in NETWORKS:
        units = [k for k in keys if k[0] == net]
        for c in CELLS:
            rs = [cells[(*k, c, "all")] for k in units]
            changed = [int(r["decisions_changed_05_vs_e00"]) for r in rs]
            reused = sorted({int(r["layers_reused"]) for r in rs})
            rows.append([run["scope"], net, c, len(rs)]
                        + [pp(statistics.fmean(float(r[m]) for r in rs)) for m in ("apcer_05", "bpcer_05", "acer_05")]
                        + [sum(changed), sum(1 for x in changed if x > 0), "-".join(map(str, (reused[0], reused[-1])))
                           if len(reused) > 1 else reused[0]])
    return rows


def dev_effects(run, keys, effects):
    rows = []
    for net in NETWORKS:
        units = [k for k in keys if k[0] == net]
        for m in METRICS:
            for e in EFFECTS:
                xs = [float(effects[(*k, "all", m)][EFFECT_COLUMNS[e]]) for k in units]
                # a value is non-zero when it exceeds TOL: a true difference is at least one decision (0.0025)
                rows.append([run["scope"], net, m, e, len(xs), pp(statistics.fmean(xs)), pp(min(xs)), pp(max(xs)),
                             sum(abs(x) > TOL for x in xs), sum(x > TOL for x in xs), sum(x < -TOL for x in xs)])
    return rows


def montecarlo_summary(run):
    rows = []
    for net in NETWORKS:
        for m in METRICS:
            for e in EFFECTS:
                rs = [r for r in run["montecarlo"] if (r["network"], r["metric"], r["effect"]) == (net, m, e)]
                mean = [r for r in rs if r["level"] == "mean"][0]
                units = [r["within_view_variability"] for r in rs if r["level"] != "mean"]
                ratio = num(mean["ratio_to_s_mc"])
                rows.append([net, m, e, mean["units"], pp(float(mean["effect_value"])), pp(float(mean["h_halves"])),
                             pp(float(mean["abs_h_bar_half"])), pp(float(mean["s_mc"])),
                             "NA" if ratio is None else f"{ratio:.4f}", mean["within_view_variability"],
                             units.count("1"), units.count("0"), units.count("NA")])
    return rows


def layers_summary(run):
    groups, order = defaultdict(list), []
    for r in run["layers"]:
        if r["views"] != "all":
            continue
        key = (r["network"], r["cell"], r["layer"])
        if key not in groups:
            order.append(key)
        groups[key].append(r)
    cols = ("var_ratio_median", "mean_shift_median", "vs_e00_var_ratio_median", "vs_e00_mean_shift_median")
    rows = []
    for key in order:
        rs = groups[key]
        row = [run["scope"], *key, len(rs), sum(r["reused"] == "1" for r in rs)]
        for c in cols:
            values = [float(r[c]) for r in rs]
            finite = [v for v in values if math.isfinite(v)]
            # vs_e00_var_ratio_median can be nan in layers.csv (0/0 in a channel; the median of NumPy propagates nan):
            # the median here is over the finite units, and the units with nan are counted
            if len(finite) != len(values) and c != "vs_e00_var_ratio_median":
                stop(f"{run['id']}: non-finite {c} in layers.csv for {key}")
            row.append(f"{statistics.median(finite):.6g}" if finite else "NA")
        rows.append(row + [len(rs) - sum(math.isfinite(float(r["vs_e00_var_ratio_median"])) for r in rs)])
    # where the nan values are: rows (all views) whose cell and whose E00 of the same unit both have var_ratio_min 0.0,
    # that is a channel with zero variance, against rows where only E00 has it
    e00 = {(r["network"], r["fold"], r["seed"], r["layer"]): r for r in run["layers"] if r["cell"] == "E00"}
    nan, both, both_nan, e00_only, e00_only_finite = 0, 0, 0, 0, 0
    for r in run["layers"]:
        zero_cell = float(r["var_ratio_min"]) == 0.0
        zero_e00 = float(e00[(r["network"], r["fold"], r["seed"], r["layer"])]["var_ratio_min"]) == 0.0
        is_nan = math.isnan(float(r["vs_e00_var_ratio_median"]))
        nan += is_nan
        both += zero_cell and zero_e00
        both_nan += zero_cell and zero_e00 and is_nan
        e00_only += zero_e00 and not zero_cell
        e00_only_finite += zero_e00 and not zero_cell and not is_nan
    print(f"{run['id']}: layers.csv rows with vs_e00_var_ratio_median nan: {nan}; rows where the cell and E00 both have "
          f"var_ratio_min 0.0: {both}, of which nan: {both_nan}; rows where only E00 has var_ratio_min 0.0, finite: "
          f"{e00_only_finite} of {e00_only}")
    return rows


def units_across_runs(runs):
    """Per network, fold and seed: the restored epoch in each run, whether its four cell rows and its layer rows (views
    all) are identical in the two runs in every column except run, and whether the two SHA-256 that the weights control
    records (trainable weights, checkpoint file) are equal. A unit whose trainable weights have the same recorded
    SHA-256 in the two runs while its rows differ stops the script: the cells are a function of the weights, the fixed
    views and the fixed draws (NOTE.md section 2, S4)."""
    def without_run(row):
        return tuple(v for k, v in row.items() if k != "run")

    def by_unit(run):
        cells, layers, weights = defaultdict(list), defaultdict(list), {}
        for r in run["cells"]:
            if r["views"] == "all":
                cells[(r["network"], r["fold"], r["seed"])].append(without_run(r))
        for r in run["layers"]:
            if r["views"] == "all":
                layers[(r["network"], r["fold"], r["seed"])].append(without_run(r))
        for r in run["controls"]:
            if r["control"] == "weights":
                weights[(r["network"], r["fold"], r["seed"])] = json.loads(r["detail"])
        epochs = {(r["network"], r["fold"], r["seed"]): r["restored_epoch"] for r in run["cells"]}
        return cells, layers, weights, epochs
    a, b = (by_unit(run) for run in runs)
    if set(a[0]) != set(b[0]):
        stop("the two runs do not have the same network, fold and seed units")
    rows = []
    for key in sorted(a[0], key=lambda k: (NETWORKS.index(k[0]), int(k[1]), int(k[2]))):
        same_cells = sorted(a[0][key]) == sorted(b[0][key])
        same_layers = sorted(a[1][key]) == sorted(b[1][key])
        same_trainable = a[2][key]["trainable_sha256"] == b[2][key]["trainable_sha256"]
        same_checkpoint = a[2][key]["checkpoint_sha256"] == b[2][key]["checkpoint_sha256"]
        if same_trainable and not (same_cells and same_layers):
            stop(f"unit {key}: same recorded SHA-256 of the trainable weights in the two runs, but different rows")
        rows.append([*key, a[3][key], b[3][key], int(a[3][key] == b[3][key]), int(same_cells), int(same_layers),
                     int(same_trainable), int(same_checkpoint)])
    for net in NETWORKS:
        rs = [r for r in rows if r[0] == net]
        print(f"units across {runs[0]['scope']} and {runs[1]['scope']}, {net}: {len(rs)} units; equal restored epoch "
              f"{sum(r[5] for r in rs)}; cell rows identical {sum(r[6] for r in rs)} (among those with equal epoch "
              f"{sum(r[6] for r in rs if r[5])}); layer rows identical {sum(r[7] for r in rs)}; equal recorded SHA-256 of "
              f"the trainable weights {sum(r[8] for r in rs)}; equal recorded SHA-256 of the checkpoint file "
              f"{sum(r[9] for r in rs)}")
    return rows


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 2:
        raise SystemExit("usage: python derive.py <runs folder> <output folder>")
    source, out = Path(argv[0]), Path(argv[1])
    runs = [load_run(p) for p in sorted(source.iterdir()) if p.is_dir()]
    if sorted(r["scope"] for r in runs) != sorted(SCOPES):
        stop(f"expected one run per scope {sorted(SCOPES)}, found {sorted(r['scope'] for r in runs)}")
    runs.sort(key=lambda r: SCOPES[r["scope"]]["patience"])
    counter = Counter()
    derived = {"runs_summary": [], "controls_summary": [], "dev_cells_mean": [], "dev_effects": [],
               "montecarlo_summary": [], "layers_summary": []}
    for run in runs:
        keys = check_counts(run)
        check_controls(run)
        effects = check_effects(run, keys, counter)
        check_montecarlo(run, keys, effects, counter)
        check_reuse(run, keys)
        derived["controls_summary"] += controls_summary(run)
        derived["dev_cells_mean"] += dev_cells_mean(run, keys)
        derived["dev_effects"] += dev_effects(run, keys, effects)
        derived["layers_summary"] += layers_summary(run)
        if run["spec"]["halves"]:
            derived["montecarlo_summary"] += montecarlo_summary(run)
    derived["runs_summary"] = runs_summary(runs)
    derived["units_across_runs"] = units_across_runs(runs)
    print(f"recomputed numeric values: {counter.values}, all within {TOL:g} absolute, bit-identical: {counter.exact}; "
          f"fields NA as recorded and as recomputed: {counter.na}")
    out.mkdir(parents=True, exist_ok=True)
    headers = {
        "runs_summary": ["scope", "run", "status", "attempt", "previous_attempts", "started", "finished", "complete_units",
                         "commit", "config_sha256", "wall_seconds", "process_cpu_seconds", "peak_rss_gb", "cap_minutes",
                         "wall_over_cap", "registered_estimate_wall_seconds", "wall_over_estimate"],
        "controls_summary": ["scope", "control", "rows", "rows_passed", "field", "value"],
        "dev_cells_mean": ["scope", "network", "cell", "units", "apcer_05_mean_pp", "bpcer_05_mean_pp", "acer_05_mean_pp",
                           "decisions_changed_05_vs_e00_total", "units_with_decisions_changed", "layers_reused"],
        "dev_effects": ["scope", "network", "metric", "effect", "units", "mean_pp", "min_pp", "max_pp", "units_nonzero",
                        "units_positive", "units_negative"],
        "montecarlo_summary": ["network", "metric", "effect", "units", "mean_effect_pp", "h_bar_pp", "abs_h_bar_half_pp",
                               "s_mc_pp", "ratio_abs_mean_to_s_mc", "mean_within_view_variability", "units_within",
                               "units_not_within", "units_na"],
        "layers_summary": ["scope", "network", "cell", "layer", "units", "units_reused", "median_var_ratio_median",
                           "median_mean_shift_median", "median_vs_e00_var_ratio_median", "median_vs_e00_mean_shift_median",
                           "units_nan_vs_e00_var_ratio_median"],
        "units_across_runs": ["network", "fold", "seed", f"restored_epoch_{runs[0]['scope']}",
                              f"restored_epoch_{runs[1]['scope']}", "same_restored_epoch", "same_cell_rows_except_run",
                              "same_layer_rows_except_run", "same_trainable_sha256", "same_checkpoint_sha256"]}
    for name, rows in derived.items():
        write(out / f"{name}.csv", headers[name], rows)
    print("written: " + "; ".join(f"{name}.csv {len(rows)} rows" for name, rows in derived.items()))


if __name__ == "__main__":
    main()
