"""
Stima dei due run completi su fitting/dev delle tre AttackNet (p4-36 e p12-36) dai tempi misurati nella prova pilot
20261128-ANETBN2X2-pilot-33d5d8e, con la stessa composizione della stima sintetica (pad_arch_bn_factorial.estimate_scope
ed estimate_unit, usate da pad_anet_bn_factorial measure) e con la stessa regola della stima registrata con la PR #43
(estimate/estimate_full_runs.py di research/pad-arch-bn-factorial/): le viste di ogni fold, più, per ogni unità, i passi
che la configurazione dell'ambito prevede (le quattro celle sempre; i duplicati espliciti solo sulla prima unità di ogni
rete; le metà Monte Carlo solo a patience 4; la ripetizione di E11 sulla prima unità di ciascuna delle tre reti, come
DETERMINISM di pad_anet_bn_factorial e flags_for del motore registrato).

Ingressi, solo file pubblici della cartella del pacchetto: runs/<prova>/public/timing.csv e runs/<prova>/status.json.
Nessun dato, nessun frame, nessun punteggio, nessun TensorFlow. Nessuna scrittura: stampa la stima.

Regola (scelta dell'autore della registrazione, la stessa della PR #43): una unità del run completo costa come l'unità
della stessa rete nella prova, meno gli intervalli misurati dei passi che il run completo non fa («(control)» dei
duplicati espliciti, «(cell)» delle sei metà Monte Carlo, «(cell)» della ripetizione); tutto il resto dell'unità
(caricamento, baseline, E00, copie dei modelli, confronti) resta. Le copie e i confronti dei passi tolti cadono fuori
da quegli intervalli e restano quindi nella stima, che per questo è leggermente per eccesso. Le unità a patience 12
costano come quelle a patience 4 della prova (stessi frame di fitting e di sviluppo, stessa rete). Le viste costano per
fold quanto il fold 1 della prova; il tempo del processo fuori dalle unità e dalle viste (avvio e chiusura) è contato
una volta per run.

Nella prova ogni rete fa tutti i passi (duplicate_check «all», Monte Carlo sui tre run a patience 4, ripetizione sulle
tre reti): ogni riga cercata deve esserci una sola volta, altrimenti lo script si ferma.

  python -I -B estimate/estimate_full_runs.py          # dalla radice della cartella del pacchetto
"""
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
RUN = "20261128-ANETBN2X2-pilot-33d5d8e"
NETWORKS = ("AttackNetV1", "AttackNetV2_1", "AttackNetV2_2")
# i passi facoltativi di un'unità e le righe di timing.csv che li misurano (cella, strato)
STEPS = {"duplicates": [("E01 explicit", "(control)"), ("E11 explicit", "(control)")],
         "halves": [(f"{c} {h}", "(cell)") for c in ("E10", "E01", "E11") for h in ("101-104", "105-108")],
         "repeat": [("E11 repeat", "(cell)")]}
SYNTHETIC = {"pilot": 6552.0, "p4-36": 65218.0, "p12-36": 34024.0}     # delivery/anetbn2x2/NOTE.md §3
CAPS_MIN = {"pilot": 220, "p4-36": 2180, "p12-36": 1140}              # delivery/anetbn2x2/NOTE.md §2 (S11), make_config.py
FOLDS, SEEDS = (1, 2, 3, 4), (42, 43, 44)
# come make_config.py: duplicate_check «all» nel pilot e «first» nei run completi; Monte Carlo solo a patience 4;
# determinismo: E11, le tre reti, prima unità di ciascuna
SCOPES = {"pilot": {"units": [(1, 42)], "duplicates": "all", "halves": True},
          "p4-36": {"units": [(f, s) for f in FOLDS for s in SEEDS], "duplicates": "first", "halves": True},
          "p12-36": {"units": [(f, s) for f in FOLDS for s in SEEDS], "duplicates": "first", "halves": False}}


def load():
    rows = list(csv.DictReader((HERE / "runs" / RUN / "public" / "timing.csv").open(encoding="utf-8")))
    status = json.loads((HERE / "runs" / RUN / "status.json").read_text(encoding="utf-8"))
    return rows, status


def unit_of(rows, net):
    """L'etichetta dell'unità della rete nella prova (la riga «(unit)» che finisce con _<rete>_fold1_seed42)."""
    got = sorted({r["unit"] for r in rows if r["cell"] == "(unit)" and r["unit"].endswith(f"_{net}_fold1_seed42")})
    if len(got) != 1:
        raise SystemExit(f"timing.csv: expected one unit of {net} (fold 1, seed 42), found {got}")
    return got[0]


def pick(rows, unit, cell, layer, col):
    got = [float(r[col]) for r in rows if r["unit"] == unit and r["cell"] == cell and r["layer"] == layer]
    if len(got) != 1:
        raise SystemExit(f"timing.csv: expected one row for {unit} / {cell} / {layer}, found {len(got)}")
    return got[0]


def measured(rows, status, col, status_key):
    """I tempi misurati della prova (colonna wall_seconds o process_cpu_seconds)."""
    m = {"views_per_fold": pick(rows, "fold1", "views", "(views)", col), "units": {}}
    for net in NETWORKS:
        u = unit_of(rows, net)
        steps = {k: sum(pick(rows, u, c, la, col) for c, la in v) for k, v in STEPS.items()}
        m["units"][net] = {"label": u, "total": pick(rows, u, "(unit)", "(unit)", col), **steps}
    m["run_total"] = float(status[status_key])
    m["outside"] = m["run_total"] - m["views_per_fold"] - sum(x["total"] for x in m["units"].values())
    return m


def unit_cost(m, net, dup, halves, repeat):
    u = m["units"][net]
    return u["total"] - (0 if dup else u["duplicates"]) - (0 if halves else u["halves"]) - (0 if repeat else u["repeat"])


def estimate(m, scope):
    sc = SCOPES[scope]
    folds = {f for f, _ in sc["units"]}
    total = len(folds) * m["views_per_fold"] + m["outside"]
    detail = []
    for net in NETWORKS:
        for i, _ in enumerate(sc["units"]):
            first = i == 0
            dup = sc["duplicates"] == "all" or first
            rep = first
            c = unit_cost(m, net, dup, sc["halves"], rep)
            detail.append((net, first, dup, sc["halves"], rep, c))
            total += c
    return total, detail, len(folds)


def main() -> int:
    rows, status = load()
    if status.get("status") != "PASS":
        raise SystemExit(f"status.json: the trial is {status.get('status')}, not PASS: no estimate from it")
    mw = measured(rows, status, "wall_seconds", "wall_seconds")
    mc = measured(rows, status, "process_cpu_seconds", "process_cpu_seconds")
    # le righe riassuntive di timing.csv (viste, celle, controlli, unità), nell'ordine del file
    print(f"rows of timing.csv of {RUN} for the views, each cell or control and each unit (wall s | CPU s):")
    for r in rows:
        if r["layer"] in ("(views)", "(re-estimation)", "(control)", "(cell)", "(unit)"):
            print(f"  {r['unit']} | {r['cell']} | {r['layer']} | {float(r['wall_seconds']):.1f} | {float(r['process_cpu_seconds']):.1f}")
    print()
    print(f"measured in {RUN} (timing.csv, status.json):")
    for lab, m in (("wall", mw), ("CPU", mc)):
        print(f"  {lab}: views of one fold {m['views_per_fold']:.1f} s; outside the units and the views {m['outside']:.1f} s; run total {m['run_total']:.1f} s")
        for net, u in m["units"].items():
            print(f"  {lab}: {net} unit {u['total']:.1f} s, of which explicit duplicates {u['duplicates']:.1f} s, "
                  f"Monte Carlo halves {u['halves']:.1f} s, repetition of E11 {u['repeat']:.1f} s")
    print()
    print("unit costs used (wall s): network, first unit or not, duplicates, halves, repetition")
    for scope in ("p4-36", "p12-36"):
        _, detail, _ = estimate(mw, scope)
        seen = {}
        for net, first, dup, hv, rep, c in detail:
            seen.setdefault((net, first), [0, c, dup, hv, rep])[0] += 1
        for (net, first), (n, c, dup, hv, rep) in seen.items():
            print(f"  {scope}: {net}, {'first unit' if first else 'other units'} x {n}: duplicates {'yes' if dup else 'no'}, "
                  f"halves {'yes' if hv else 'no'}, repetition {'yes' if rep else 'no'}: {c:.1f} s each")
    print()
    print("scope | folds | wall s | wall h | wall min | cap min | wall / cap | CPU s | CPU h | synthetic estimate s (NOTE.md §3) | wall / synthetic")
    for scope in ("pilot", "p4-36", "p12-36"):
        w, _, nf = estimate(mw, scope)
        c, _, _ = estimate(mc, scope)
        print(f"{scope} | {nf} | {w:.1f} | {w / 3600:.2f} | {w / 60:.1f} | {CAPS_MIN[scope]} | {w / 60 / CAPS_MIN[scope]:.3f} | "
              f"{c:.1f} | {c / 3600:.2f} | {SYNTHETIC[scope]:.0f} | {w / SYNTHETIC[scope]:.3f}")
    w4, _, _ = estimate(mw, "p4-36")
    w12, _, _ = estimate(mw, "p12-36")
    print()
    print(f"check: the pilot recomposed from its parts is {estimate(mw, 'pilot')[0]:.1f} s against the measured {mw['run_total']:.1f} s")
    print(f"p4-36 + p12-36: {w4 + w12:.1f} s wall ({(w4 + w12) / 3600:.2f} h)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
