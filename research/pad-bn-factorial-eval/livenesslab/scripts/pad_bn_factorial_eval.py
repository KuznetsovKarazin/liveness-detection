"""
Valutazione sul test NUAA dei tre stati nuovi della ristima BN 2x2 (E10, E01, E11; delivery/archbn2x2/NOTE.md, PR #43,
§1, §5 ultimo punto, §6; delivery/anetbn2x2/NOTE.md, PR #44, §4 e §5): un solo file per le cinque reti e una sola
valutazione (disegno docs/tesi/bn2x2eval-disegno.md, scelta 1). Da pubblicare prima che sia calcolato qualunque
punteggio di test degli stati nuovi; evaluate rifiuta di partire senza il record delle due registrazioni.

Stati calcolati sul test: E10, E01, E11 di LivenessNet e delle tre AttackNet, E10 di ResNet-18 (per ResNet-18 E01 = E00 ed
E11 = E10 per costruzione: le statistiche salvate dal 2x2 sono controllate identiche byte per byte), 312 stati, dalle
statistiche salvate dai quattro run completi del 2x2 (p4-24, p12-24, p4-36, p12-36) applicate a una copia del checkpoint
(solo i tensori mobili della BN cambiano). E00 non è ricalcolato: sono i punteggi per frame dello stato «re-estimated»
delle valutazioni 20261121-ARCHEVAL-332fbdf (48 file) e 20261124-ANETEVAL-7c22b1a (72 file), letti dai loro file riservati
ancorati al SHA256SUMS, con la riproduzione esatta dei loro units.csv pubblici come cancello prima del test.

Sottocomandi:
- check-inputs: configurazione, guardia delle letture, file fissati (configurazioni dei due 2x2, dei run genitori e ciò
  che fissano), regola della macchina, i quattro run del 2x2 (status.json, SHA256SUMS, file pubblici, statistiche e
  punteggi del dev salvati per ogni stato), le due valutazioni precedenti (120 file di E00, units.csv riprodotti), i
  manifest (identificativi del dev); non importa TensorFlow, non assembla frame, non scrive nulla. Senza il record della
  registrazione si ferma dopo i controlli che non lo richiedono e lo dice (REGISTRATION_PENDING).
- evaluate (--attempt N --i-am-authorized): nell'ordine
  0. prima di creare la cartella: configurazione a insieme chiuso, agganci tutti None con la configurazione consegnata,
     record della registrazione (schema chiuso, uguale ai valori fissati), tutto ciò che legge check-inputs, albero
     pulito, regola dei tentativi;
  1. status.json RUNNING e run.log; ingressi; per ogni stato nuovo il dev rivalutato e confrontato con i punteggi del dev
     salvati dal 2x2 (tolleranza registrata S9: scarto <= 1e-5, nessuna decisione discorde a 0,5, identificativi uguali
     riga per riga); una differenza: MISMATCH, il test non è letto;
  2. riverifica; test_read_started su disco; schema dei fold; per fold i frame del test assemblati una volta, uguali
     (identificativi, etichette, soggetti) a quelli dei file di E00, valutati dagli stati nuovi del fold; punteggi non
     finiti: NON_FINITE_TEST con i conteggi, nessuna analisi;
  3. riverifica, scansione del log, guardiano (soglia 0,5 per ogni rete; le dodici unità per rete, patience e cella;
     identificativi uguali fra celle, fra reti dello stesso fold e con E00; conteggi per classe uguali a E00), analisi
     registrata (pad_bn_factorial_definitions), uscite.
Esiti: PASS 0, FAIL 1, INCOMPLETE 2, MISMATCH 4, NON_FINITE_TEST 6.

Uscite (results/bn2x2eval/YYYYMMDD-BN2X2EVAL-<commit>[-r<k>]): status.json, run.log; public/ results.json, report.md,
<nome>_arch.csv (LivenessNet e ResNet-18, PR #43) e <nome>_anet.csv (le tre AttackNet e i loro divari contro LivenessNet, PR
#44) per effects, gaps, units, montecarlo_test, figure_data e reproduction; controls.csv, SHA256SUMS
(nessun identificativo di soggetto o di frame); restricted/ <unità>_test_scores.csv (per frame, stati nuovi),
identifier_counts.csv, SHA256SUMS.

  .venv/bin/python -I -B scripts/pad_bn_factorial_eval.py check-inputs
  BN2X2EVAL_LOG_DIR=<cartella fuori dal repository> BN2X2EVAL_ATTEMPT=1 nohup zsh delivery/bn2x2eval/launch.zsh evaluate > <log> 2>&1 &

Relazione con scripts/pad_anet_eval.py (la valutazione C5): riuso per importazione delle funzioni di lettura,
assemblaggio e controllo (pad_anet_eval.c2_conditions e unit_rows, pad_arch_eval.load_test_lists, unit_rows e cell,
pad_arch_run.unit_frames, write_status, write_public, write_restricted_sums, fail_cleanup); evaluate di C5 non è
richiamato né rieseguito; delle valutazioni precedenti si leggono solo file già scritti. La guardia delle letture ha le
regole e lo stato del 2x2 (pad_arch_bn_factorial.guard_problem, GUARD) con un aggancio di questo modulo: insieme
dichiarato di questo comando; i quattro nomi vietati del 2x2 prima di test_read_started, i tre dei file di punteggi di
test dopo; un'unica deroga, ai soli nomi vietati, per i 120 file di E00 dichiarati (percorso e identità) e per i file che
il comando scrive in restricted/ della propria cartella (guard_exempt, guard_problem_except_names).
Copie dichiarate con sostituzioni (COPIES, confrontate con il sorgente dalla suite): previous_attempts, attempt_rule,
run_dir_problem, official_root e check_hooks di pad_anet_eval; load_e00_file da pad_anet_eval.load_c2_scores.
Formati: configurazione pad-bn-factorial-eval-config/1, record pad-bn-factorial-eval-registration/1, risultati
pad-bn-factorial-eval/1.
"""
import argparse
import csv
import gc
import io
import json
import math
import os
import re
import shlex
import sys
import time
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import m2_writers as mw  # noqa: E402
import nuaa_bn_recalibration as BR  # noqa: E402
import nuaa_bn_test as BT  # noqa: E402
import nuaa_folds_run as FR  # noqa: E402
import nuaa_session_ablation_run as SR  # noqa: E402
import pad_anet_bn_factorial as ANB  # noqa: E402
import pad_anet_comparison as C  # noqa: E402
import pad_anet_eval as V  # noqa: E402
import pad_anet_run as NR  # noqa: E402
import pad_arch_bn_factorial as F  # noqa: E402
import pad_arch_comparison as PAC  # noqa: E402
import pad_arch_definitions as D  # noqa: E402
import pad_arch_eval as E  # noqa: E402
import pad_arch_run as R  # noqa: E402
import pad_bn_factorial_definitions as BD  # noqa: E402
import path_guard as pg  # noqa: E402

Failure, fail = FR.Failure, FR.fail
sha256_bytes, sha256_file, read_regular, rel_path, csv_text, parse_csv = (FR.sha256_bytes, FR.sha256_file, FR.read_regular,
                                                                          FR.rel_path, FR.csv_text, FR.parse_csv)
now = FR.now

DEFAULT_CONFIG = "delivery/bn2x2eval/pad_bn_factorial_eval.json"
DEFAULT_RECORD = "delivery/bn2x2eval/registration_record.json"
DEFAULT_OUT_ROOT = "results/bn2x2eval"
CONFIG_SCHEMA = "pad-bn-factorial-eval-config/1"
RECORD_SCHEMA = "pad-bn-factorial-eval-registration/1"
EVAL_SCHEMA = "pad-bn-factorial-eval/1"
EVAL_ID_RE = re.compile(r"^\d{8}-BN2X2EVAL-[0-9a-f]{7,40}(?:-r([2-9]|[1-9]\d+))?$")
LOOKS_LIKE_EVAL = re.compile(r"^\d{8}-BN2X2EVAL-", re.IGNORECASE)
THIS_FILE = "scripts/pad_bn_factorial_eval.py"
CODE_FILES = ("scripts/pad_bn_factorial_definitions.py", "scripts/pad_anet_eval.py", "scripts/pad_arch_eval.py", "scripts/pad_arch_bn_factorial.py",
              "scripts/pad_anet_bn_factorial.py", "scripts/pad_arch_definitions.py", "scripts/pad_anet_definitions.py", "scripts/pad_arch_run.py",
              "scripts/pad_anet_run.py", "scripts/pad_anet_comparison.py", "scripts/pad_arch_comparison.py", "scripts/pad_arch_models.py",
              "scripts/pad_anet_models.py", "scripts/nuaa_bn_recalibration.py", "scripts/nuaa_bn_test.py", "scripts/nuaa_folds_run.py",
              "scripts/nuaa_session_ablation_run.py", "scripts/m2_writers.py", "scripts/path_guard.py")
STATUS_CODE = {"PASS": 0, "FAIL": 1, "INCOMPLETE": 2, "MISMATCH": 4, "NON_FINITE_TEST": 6}
STATUS, LOG, PUBLIC, RESTRICTED = FR.STATUS, FR.LOG, "public", "restricted"
SPLIT_OUTPUTS = ("effects", "gaps", "units", "montecarlo_test", "figure_data", "reproduction", "one_class")
REGISTRATION_SUFFIX = {"arch": "PR #43 (LivenessNet, ResNet-18)", "anet": "PR #44 (AttackNetV1, AttackNetV2_1, AttackNetV2_2)"}
PUBLIC_OUTPUTS = (("results.json", "report.md") + tuple(f"{b}_{s}.csv" for b in SPLIT_OUTPUTS for s in REGISTRATION_SUFFIX)
                  + ("controls.csv", "SHA256SUMS"))
RESTRICTED_OUTPUTS = ("<unit>_test_scores.csv", "identifier_counts.csv", "SHA256SUMS")
TEST_SUFFIX = E.TEST_SUFFIX
CAP_UNIT = PAC.RUN_CAP_UNIT
REGISTRATION_PENDING = "REGISTRATION_PENDING"
FOLD_TEST_PATTERN = "fold[0-9]*_test.csv"
ARCH, ANET = "archbn2x2", "anetbn2x2"
TRIALS = {ARCH: {"networks": ("LivenessNet", "ResNet-18"), "scopes": {4: "p4-24", 12: "p12-24"}, "id": "ARCHBN2X2",
                 "command": "scripts/pad_arch_bn_factorial.py"},
          ANET: {"networks": ("AttackNetV1", "AttackNetV2_1", "AttackNetV2_2"), "scopes": {4: "p4-36", 12: "p12-36"}, "id": "ANETBN2X2",
                 "command": "scripts/pad_anet_bn_factorial.py"}}
EVALUATIONS = {"archeval": {"run_id": "20261121-ARCHEVAL-332fbdf", "networks": TRIALS[ARCH]["networks"], "files": 48},
               "aneteval": {"run_id": "20261124-ANETEVAL-7c22b1a", "networks": TRIALS[ANET]["networks"], "files": 72}}
NETWORKS = TRIALS[ARCH]["networks"] + TRIALS[ANET]["networks"]
PATIENCES, FOLDS, SEEDS = (4, 12), (1, 2, 3, 4), (42, 43, 44)
PRIMARY_PATIENCE = 4
BY_CONSTRUCTION = {"ResNet-18": {"E01": "E00", "E11": "E10"}}       # cella -> cella di cui è la copia (NOTE.md §4, §6.1)
REGISTRATIONS = ("43", "44")
TOP_KEYS = ("schema", "task", "authorisation", "operations", "registration", "trials", "evaluations", "code", "analysis", "tolerances",
            "monte_carlo", "group_policy", "attempt_rule", "after_stop", "dev_reproduction", "test", "non_finite_test", "cap", "read_guard",
            "outputs", "choices_of_the_author", "test_read")
CHOICE_KEYS = ("one_file", "states_computed", "e00_from_files", "registration_record", "units_order", "invalid_draws", "not_evaluable_units",
               "cap", "attempts", "outputs", "launch_conditions", "restricted_counts",
               "gap_cell_intervals_resnet18")
TRIAL_RUN_KEYS = ("run_id", "folder", "status_sha256", "config_sha256", "public_sha256sums_sha256", "restricted_sha256sums_sha256")
EVAL_KEYS = ("run_id", "folder", "status_sha256", "public_sha256sums_sha256", "restricted_sha256sums_sha256", "units_sha256")
REGISTRATION_PR_KEYS = ("package", "files", "configuration_sha256", "trial", "head_commit")
TRIAL_RECORD_KEYS = ("run_id", "status", "status_sha256")
RECORD_PR_KEYS = ("merged_commit", "head_commit", "configuration_sha256", "trial", "files")
DEV_COLUMNS = ("network", "fold", "train_seed", "cell", "views", "role", D.FRAME_ID_FIELD, "label", "score_attack", "logit_bona_fide",
               "logit_attack", "prediction_05", "checkpoint_sha256")
TEST_COLUMNS = ("network", "fold", "train_seed", "patience", "cell", "role", D.FRAME_ID_FIELD, "subject_id", "label", "score_attack",
                "logit_bona_fide", "logit_attack", "prediction_05", "checkpoint_sha256")
COUNT_COLUMNS = ("network", "patience", "fold", "seed", "cell", "identifier", "n_attack", "n_bona_fide", "errors_attack", "errors_bona_fide")
EFFECT_COLUMNS = ("network", "registration", "patience", "subset", "level", "metric", "effect", "value_pp", "units", "missing_units", "not_evaluable_units", "low_pp",
                  "high_pp", "valid_draws", "invalid_draws")
GAP_COLUMNS = ("network", "reference", "registration", "patience", "subset", "level", "metric", "quantity", "value_pp", "units", "missing_units",
               "not_evaluable_units", "low_pp", "high_pp", "valid_draws", "invalid_draws")
UNIT_COLUMNS = ("network", "patience", "fold", "seed", "cell", "source", "n_frames", "frame_ids_sha256", "n_attack", "n_bona_fide", "errors_attack",
                "errors_bona_fide", "apcer", "bpcer", "acer")
MC_COLUMNS = ("network", "metric", "effect", "level", "units", "test_effect_pp", "dev_s_mc_pp", "dev_abs_h_bar_half_pp", "ratio_to_dev_s_mc",
              "within_view_variability", "comparison")
FIGURE_COLUMNS = ("network", "patience", "fold", "seed", "restored_epoch", "ema_coefficient", "augmentation_acer_pp", "dropout_acer_pp",
                  "e11_minus_e00_acer_pp")
REPRODUCTION_COLUMNS = ("network", "patience", "fold", "seed", "cell", "n_dev", "ids_equal", "max_abs_diff", "discordant_05", "tolerance",
                        "discordant_tolerance", "softmax_gap", "pass")
CONTROL_COLUMNS = ("control", "pass", "detail")
ONE_CLASS_COLUMNS = ("network", "patience", "cell", "units", "one_class", "all_bona_fide", "all_attack")
EXTRA_PROTECTED = NR.EXTRA_PROTECTED + ("results/anetrun", "results/aneteval", "results/archbn2x2", "results/anetbn2x2")
MC_TEXT = "test effect against the development scale: a comparison across partitions, descriptive only"
TEST_SENTENCE = "the NUAA test of the three new states is read once, by evaluate, after every check that does not need it"
TEST_READ = (
    f"{TEST_SENTENCE}. check-inputs: this configuration and the registration record when present; the two 2x2 configurations "
    "(pad_arch_bn_factorial.load_config and the engine of pad_anet_bn_factorial) and the configurations of their parent runs with what "
    "pad_arch_run.load_pins and pad_anet_bn_factorial.load_pins read; the code files pinned here; of the four complete 2x2 runs (p4-24, p12-24, "
    "p4-36, p12-36) status.json, the two SHA256SUMS, public/controls.csv, cells.csv, montecarlo.csv and summary.json, and of restricted/ only "
    "<unit>_<cell>_all_bn.json and <unit>_<cell>_all_dev.csv of the cells used (E10, E01, E11; for ResNet-18 also E00 and the two "
    "copies); of each parent run status.json and the restricted SHA256SUMS; of the evaluations 20261121-ARCHEVAL-332fbdf and "
    "20261124-ANETEVAL-7c22b1a status.json, the two SHA256SUMS, public/units.csv and the 120 restricted <unit>_test_scores.csv (the E00 test "
    "scores, already published as aggregates: read to reproduce units.csv exactly and to give E00); what pad_arch_comparison.load_inputs reads "
    "(manifests, cache and extracted frames hashed and loaded whole). evaluate, in addition: the dev frames of each fold and each parent "
    "checkpoint (the new states scored on the dev); only after every dev reproduction and a re-verification, the fold schema and the test frames "
    "of each fold, assembled once and scored by the new states of the fold. An audit hook on every Python open, with the rules of the 2x2 "
    "guard, refuses before opening: any file under results/ and data/ outside the declared set; the forbidden folders; any file with more "
    "than one hard link outside the Python installation and the system folders; the four forbidden names of the 2x2 (fold test manifests and test score files) before "
    "test_read_started and the three of the test score files after it, with one exception to the names only (every other rule applies): "
    "the 120 declared E00 files reached by their declared paths, and the files that the command writes in restricted/ of its own "
    "evaluation folder; and anything outside the repository other than the Python installation, the system folders, the temporary "
    "folder and the Keras configuration folder")

# punti di iniezione (solo i test)
REPO_STATE = None       # (root) -> {"commit", "dirty"} (default: SR.repo_state)
UPSTREAM = None         # (cfg, base, activate) -> Upstream (default: upstream)
LOAD_INPUTS = None      # (up, base) -> ingressi (default: PAC.load_inputs)
DEV_FRAMES = None       # (ctx, fold) -> {"X", "y", "keys"} (default: pad_arch_run.unit_frames)
TEST_LISTS = None       # (ctx) -> {fold: righe} (default: pad_arch_eval.load_test_lists)
DEV_ROWS = None         # (inp, fold) -> righe del dev del fold nei manifest (default: nuaa_bn_recalibration.role_rows)
TEST_FRAMES = None      # (ctx, fold, rows) -> {"X", "y", "keys", "s", "rows"} (default: nuaa_folds_run.assemble)
SCORE_UNIT = None       # (ctx, unit, cells, X, what) -> {cella: {"p", "z", "softmax_gap", "non_finite"}} (default: score_unit)
DATE = None             # () -> YYYYMMDD della cartella (default: la data di oggi)
CHECK_LOADED = None     # (model, ctx, network) -> None (default: pad_arch_run.check_loaded o pad_anet_comparison.check_loaded)
MY_HOOKS = ("REPO_STATE", "UPSTREAM", "LOAD_INPUTS", "DEV_FRAMES", "TEST_LISTS", "DEV_ROWS", "TEST_FRAMES", "SCORE_UNIT", "DATE", "CHECK_LOADED")
HOOKS = {**V.HOOKS, "pad_anet_eval": V.MY_HOOKS, "pad_bn_factorial_eval": MY_HOOKS}
PINNED_VALUES = V.PINNED_VALUES

# copie dichiarate (funzione di questo modulo -> (sorgente, sostituzioni nel testo del sorgente)); la suite le confronta
COPIES = {"previous_attempts": ("pad_anet_eval.previous_attempts", ()),
          "attempt_rule": ("pad_anet_eval.attempt_rule", (("the C5 card", "the C2 card"),)),
          "run_dir_problem": ("pad_anet_eval.run_dir_problem", ()),
          "official_root": ("pad_anet_eval.official_root", ()),
          "check_hooks": ("pad_anet_eval.check_hooks", (('m == "pad_anet_eval"', 'm == "pad_bn_factorial_eval"'),)),
          "load_e00_file": ("pad_anet_eval.load_c2_scores", None),
          "guard_problem_except_names": ("pad_arch_bn_factorial.guard_problem", (
              ("    names = {os.path.basename(full).lower(), os.path.basename(real).lower()}\n", ""),
              ('    if any(fnmatch.fnmatch(n, pat) for n in names for pat in GUARD["patterns"]):\n        return "a forbidden file name"\n', ""),
              ("    chain = _chain(full) | _chain(real)", "    chain = F._chain(full) | F._chain(real)"),
              ('    if chain & set(GUARD["forbidden"]):', '    if chain & set(F.GUARD["forbidden"]):'),
              ('not chain & set(GUARD["link_exempt"]):', 'not chain & set(F.GUARD["link_exempt"]):'),
              ('    for zone, allowed in GUARD["zones"]:', '    for zone, allowed in F.GUARD["zones"]:'),
              ('    if GUARD["inside"] and not chain & set(GUARD["inside"]) and not chain & set(GUARD["outside"]):',
               '    if F.GUARD["inside"] and not chain & set(F.GUARD["inside"]) and not chain & set(F.GUARD["outside"]):')))}


# ============================================================================ unità

def unit_list() -> list:
    """Le 120 unità (rete, patience, fold, seed) dei quattro run completi, con l'etichetta del 2x2, il run genitore, il
    nome del file di E00 e le celle calcolate sul test."""
    out = []
    for trial, t in TRIALS.items():
        for p in PATIENCES:
            for f in FOLDS:
                for s in SEEDS:
                    for n in t["networks"]:
                        name = PAC.training_name(n, f, s)
                        if trial == ARCH:
                            run, label, e00 = f"nuaa_patience_{p}", f"{R.RUN_TAG[f'nuaa_patience_{p}']}_{name}", f"p{p}_{name}{TEST_SUFFIX}"
                        else:
                            run = C.run_name(n, p)
                            label, e00 = f"{NR.RUN_TAG[run]}_{name}", f"{run}_{name}{TEST_SUFFIX}"
                        out.append({"trial": trial, "network": n, "patience": p, "fold": f, "seed": s, "name": name, "run": run, "label": label,
                                    "e00_file": e00, "evaluation": "archeval" if trial == ARCH else "aneteval",
                                    "cells": ("E10",) if n in BY_CONSTRUCTION else BD.NEW_CELLS})
    return out


UNITS = unit_list()


# ============================================================================ configurazione

def _text(v, what):
    NR._text(v, what)


def _keys(d, keys, what):
    NR._keys(d, keys, what)


def _pin(e, what):
    NR._pin(e, what)


def _hex(v) -> bool:
    return SR._hex(v)


def load_config(p: Path) -> tuple:
    """(configurazione, SHA-256). Insieme chiuso a ogni livello; i valori fissati dal disegno sono controllati qui."""
    b = read_regular(p, "configuration")
    cfg = SR.read_json(b, "configuration")
    _keys(cfg, TOP_KEYS, "the top level")
    if cfg["schema"] != CONFIG_SCHEMA:
        fail(f"configuration: schema must be {CONFIG_SCHEMA}")
    for k in ("task", "authorisation", "operations", "attempt_rule", "after_stop", "dev_reproduction", "test", "non_finite_test", "group_policy",
              "test_read"):
        _text(cfg[k], k)
    if cfg["test_read"] != TEST_READ:
        fail("configuration: test_read must state exactly what is read (TEST_READ of the script)")
    for k in ("no automatic resume", "test_read_started", "second reading", "C2 card"):
        if k not in cfg["after_stop"]:
            fail("configuration: after_stop must state that there is no automatic resume and that a new attempt after test_read_started is a "
                 "second reading of the test, started only after the outcome has been reported on the C2 card")
    if "restricted" not in cfg["non_finite_test"]:
        fail("configuration: non_finite_test must state what is kept in restricted/")
    rg = cfg["registration"]
    _keys(rg, ["record", "branch", "pull_requests"], "registration")
    _text(rg["record"], "registration.record")
    _text(rg["branch"], "registration.branch")
    _keys(rg["pull_requests"], list(REGISTRATIONS), "registration.pull_requests")
    for k, e in rg["pull_requests"].items():
        _keys(e, list(REGISTRATION_PR_KEYS), f"registration.pull_requests.{k}")
        _text(e["package"], f"registration.pull_requests.{k}.package")
        if not isinstance(e["files"], dict) or not e["files"] or not all(isinstance(x, str) and _hex(h) for x, h in e["files"].items()):
            fail(f"configuration: registration.pull_requests.{k}.files must map published paths to SHA-256")
        if not _hex(e["configuration_sha256"]):
            fail(f"configuration: registration.pull_requests.{k}.configuration_sha256 malformed")
        if not isinstance(e["head_commit"], str) or not re.fullmatch(r"[0-9a-f]{40}", e["head_commit"]):
            fail(f"configuration: registration.pull_requests.{k}.head_commit must be a full commit identifier")
        _keys(e["trial"], list(TRIAL_RECORD_KEYS), f"registration.pull_requests.{k}.trial")
        if e["trial"]["status"] != "PASS" or not _hex(e["trial"]["status_sha256"]):
            fail(f"configuration: registration.pull_requests.{k}.trial must be a PASS with its SHA-256")
    tr = cfg["trials"]
    _keys(tr, list(TRIALS), "trials")
    for t, e in tr.items():
        _keys(e, ["configuration", "runs"], f"trials.{t}")
        _pin(e["configuration"], f"trials.{t}.configuration")
        _keys(e["runs"], [str(p) for p in PATIENCES], f"trials.{t}.runs")
        for p, r in e["runs"].items():
            _keys(r, list(TRIAL_RUN_KEYS), f"trials.{t}.runs.{p}")
            want = re.compile(rf"^\d{{8}}-{TRIALS[t]['id']}-{TRIALS[t]['scopes'][int(p)]}-[0-9a-f]{{7,40}}$")
            if not isinstance(r["run_id"], str) or not want.match(r["run_id"]):
                fail(f"configuration: trials.{t}.runs.{p}.run_id must be the first attempt of scope {TRIALS[t]['scopes'][int(p)]}")
            _text(r["folder"], f"trials.{t}.runs.{p}.folder")
            if not all(_hex(r[k]) for k in TRIAL_RUN_KEYS[2:]):
                fail(f"configuration: trials.{t}.runs.{p} SHA-256 malformed")
        if e["runs"][str(PATIENCES[1])]["config_sha256"] != e["configuration"]["sha256"]:
            fail(f"configuration: trials.{t}: the patience-12 run must have been produced with the pinned configuration")
    ev = cfg["evaluations"]
    _keys(ev, list(EVALUATIONS), "evaluations")
    for k, e in ev.items():
        _keys(e, list(EVAL_KEYS), f"evaluations.{k}")
        if e["run_id"] != EVALUATIONS[k]["run_id"] or not all(_hex(e[x]) for x in EVAL_KEYS[2:]):
            fail(f"configuration: evaluations.{k} must name {EVALUATIONS[k]['run_id']} with its SHA-256")
        _text(e["folder"], f"evaluations.{k}.folder")
    if not isinstance(cfg["code"], dict) or sorted(cfg["code"]) != sorted(CODE_FILES) or not all(_hex(v) for v in cfg["code"].values()):
        fail(f"configuration: code must pin exactly {', '.join(CODE_FILES)} by SHA-256")
    an = cfg["analysis"]
    _keys(an, ["threshold", "primary_patience", "metrics", "draws", "rule"], "analysis")
    if an["threshold"] != BD.THRESHOLD or an["primary_patience"] != PRIMARY_PATIENCE or an["metrics"] != list(BD.METRICS):
        fail("configuration: analysis must fix threshold 0.5, primary patience 4 and the metrics acer, apcer, bpcer (NOTE.md §6)")
    if an["draws"] != {"seed": BD.DRAW_SEED, "size": BD.DRAW_SIZE, "identifiers": BD.N_IDENTIFIERS, "quantiles": list(BD.QUANTILES)}:
        fail("configuration: analysis.draws must be the registered draws (NOTE.md §6.3)")
    _text(an["rule"], "analysis.rule")
    tol = cfg["tolerances"]
    _keys(tol, ["dev_probability_max_abs_diff", "dev_decisions_discordant", "rule"], "tolerances")
    if tol["dev_probability_max_abs_diff"] != 1e-5 or tol["dev_decisions_discordant"] != 0:
        fail("configuration: tolerances must be the registered S9 values (1e-5, 0 discordant decisions at 0.5)")
    _text(tol["rule"], "tolerances.rule")
    mc = cfg["monte_carlo"]
    _keys(mc, ["runs", "k_within", "rule"], "monte_carlo")
    if mc["runs"] != {t: TRIALS[t]["scopes"][PRIMARY_PATIENCE] for t in TRIALS} or mc["k_within"] != BD.K_WITHIN:
        fail("configuration: monte_carlo must use the patience-4 runs and k_within 2 (NOTE.md §6.4)")
    _text(mc["rule"], "monte_carlo.rule")
    cap = cfg["cap"]
    _keys(cap, ["hours", "unit", "estimate", "rule"], "cap")
    if not isinstance(cap["hours"], (int, float)) or isinstance(cap["hours"], bool) or not math.isfinite(cap["hours"]) or cap["hours"] <= 0 \
            or cap["unit"] != CAP_UNIT:
        fail(f"configuration: cap.hours must be a positive number of {CAP_UNIT}")
    _text(cap["rule"], "cap.rule")
    if not isinstance(cap["estimate"], dict):
        fail("configuration: cap.estimate must record the estimate and its sources")
    rgd = cfg["read_guard"]
    _keys(rgd, ["forbidden_paths", "name_patterns_before_test", "name_patterns_after_test", "rule"], "read_guard")
    if not isinstance(rgd["forbidden_paths"], list) or not rgd["forbidden_paths"] or rgd["name_patterns_before_test"] != list(F.REQUIRED_PATTERNS) \
            or rgd["name_patterns_after_test"] != [x for x in F.REQUIRED_PATTERNS if x != FOLD_TEST_PATTERN]:
        fail("configuration: read_guard must list the forbidden folders and the four forbidden names of the 2x2 before the test (the three "
             "of the test score files after it)")
    _text(rgd["rule"], "read_guard.rule")
    out = cfg["outputs"]
    _keys(out, ["run", "public", "restricted"], "outputs")
    if out["run"] != [STATUS, LOG] or out["public"] != list(PUBLIC_OUTPUTS) or out["restricted"] != list(RESTRICTED_OUTPUTS):
        fail("configuration: outputs differ from the outputs of this command")
    _keys(cfg["choices_of_the_author"], CHOICE_KEYS, "choices_of_the_author")
    for k, v in cfg["choices_of_the_author"].items():
        NR._author(v, f"choices_of_the_author.{k}")
    return cfg, sha256_bytes(b)


def check_code(cfg: dict) -> dict:
    got = {f: sha256_bytes(read_regular(ROOT / f, "code file")) for f in CODE_FILES}
    bad = [f for f in CODE_FILES if got[f] != cfg["code"][f]]
    if bad:
        fail(f"code files {bad} differ from the SHA-256 pinned in the configuration")
    return {**got, THIS_FILE: sha256_bytes(read_regular(Path(__file__), "code file"))}


def check_hooks(official: bool) -> dict:
    mods = {m: sys.modules[__name__] if m == "pad_bn_factorial_eval" else sys.modules[m] for m in HOOKS}
    setv = sorted(f"{m}.{k}" for m, names in HOOKS.items() for k in names if getattr(mods[m], k) is not None)
    changed = sorted(f"{m}.{k}" for (m, k), v in PINNED_VALUES.items() if getattr(sys.modules[m], k) is not v)
    if official and (setv or changed):
        fail(f"test hooks are set or test values changed ({', '.join(setv + changed)}): the official commands run with every hook None")
    return {"official_configuration": official, "set": setv, "changed": changed}


def is_official_config(cfg_p: Path) -> bool:
    try:
        return os.path.samefile(cfg_p, ROOT / DEFAULT_CONFIG)
    except OSError:
        return False


# ============================================================================ record della registrazione (scelta 5 del disegno)

def load_record(cfg: dict, base: Path, required: bool) -> dict:
    """Il record delle due registrazioni (PR #43 e PR #44), scritto da delivery/bn2x2eval/make_record.py dal clone del
    repository pubblico: schema chiuso, ramo, per ciascuna PR commit unito e testa (40 cifre esadecimali), SHA-256 della
    configurazione registrata, prova (run id, PASS, SHA-256 di status.json) e file registrati, tutti uguali alla
    configurazione, la testa uguale a quella fissata, i due commit uniti distinti fra loro e dalle due teste. Assente: None se
    non richiesto (check-inputs), altrimenti Failure prima di qualunque cartella. evaluate verifica del record solo la
    forma e la coerenza con la configurazione: l'unione è verificata da make_record.py sul clone pubblico."""
    p = rel_path(base, cfg["registration"]["record"])
    if not os.path.lexists(p):
        if required:
            fail(f"{REGISTRATION_PENDING}: the registration record {p.name} does not exist: evaluate starts only after PRs #43 and #44 are merged "
                 "and make_record.py has written the record")
        return None
    b = read_regular(p, "registration record")
    doc = SR.read_json(b, "registration record")
    if not isinstance(doc, dict) or sorted(doc) != ["branch", "pull_requests", "schema"] or doc["schema"] != RECORD_SCHEMA:
        fail(f"registration record: it must hold exactly schema {RECORD_SCHEMA}, branch and pull_requests")
    if doc["branch"] != cfg["registration"]["branch"]:
        fail("registration record: the branch differs from the configuration")
    prs = doc["pull_requests"]
    if not isinstance(prs, dict) or sorted(prs) != sorted(REGISTRATIONS):
        fail(f"registration record: pull_requests must be exactly {', '.join(REGISTRATIONS)}")
    for k, e in prs.items():
        want = cfg["registration"]["pull_requests"][k]
        if not isinstance(e, dict) or sorted(e) != sorted(RECORD_PR_KEYS):
            fail(f"registration record: pull request {k} must hold exactly {', '.join(RECORD_PR_KEYS)}")
        if not all(isinstance(e[c], str) and re.fullmatch(r"[0-9a-f]{40}", e[c]) for c in ("merged_commit", "head_commit")):
            fail(f"registration record: pull request {k}: merged_commit and head_commit must be full commit identifiers")
        if e["configuration_sha256"] != want["configuration_sha256"] or e["trial"] != want["trial"] or e["files"] != want["files"]:
            fail(f"registration record: pull request {k}: configuration, trial or files differ from the SHA-256 pinned in the configuration")
        if e["head_commit"] != want["head_commit"]:
            fail(f"registration record: pull request {k}: the head commit differs from the head pinned in the configuration")
    merged = [prs[k]["merged_commit"] for k in REGISTRATIONS]
    heads = [prs[k]["head_commit"] for k in REGISTRATIONS]
    if len(set(merged)) != len(merged):
        fail("registration record: the two pull requests have the same merged commit")
    if set(merged) & set(heads):
        fail("registration record: a merged commit is the head of a pull request (a merge commit is neither head)")
    return {"sha256": sha256_bytes(b), "path": p, "pull_requests": {k: {"merged_commit": e["merged_commit"], "head_commit": e["head_commit"]}
                                                                    for k, e in prs.items()}}


# ============================================================================ ingressi a monte e guardia delle letture

class Upstream:
    """Le configurazioni dei due 2x2 e dei loro run genitori, i file che fissano, la regola della macchina e gli ingressi
    dichiarati (sotto results/ e data/)."""


GUARD = {"installed": False, "exempt": (), "own": None, "own_names": ()}


def guard_exempt(p) -> bool:
    """Se p è uno dei file a cui si applica la deroga ai nomi vietati del 2x2: un file di E00 dichiarato raggiunto dal suo
    percorso dichiarato (stesso percorso risolto dal sistema e stessa identità del file), oppure, nella cartella
    restricted/ della propria cartella di valutazione (stesso percorso risolto e stessa identità della cartella), uno dei
    nomi che il comando vi scrive o un temporaneo di m2_writers.write_all di quel nome («.<nome>.*.tmp»). La deroga toglie
    soltanto il controllo dei nomi: ogni altra regola della guardia resta (guard_problem_except_names)."""
    real = os.path.realpath(os.fspath(p))
    if any(real == q and os.path.isfile(real) and F._ident(real) == i for q, i in GUARD["exempt"]):
        return True
    own = GUARD["own"]
    if own is not None and os.path.dirname(real) == own[0] and F._ident(own[0]) == own[1]:
        n = os.path.basename(real)
        return any(n == x or (n.startswith(f".{x}.") and n.endswith(".tmp")) for x in GUARD["own_names"])
    return False


def guard_problem_except_names(p) -> str:
    full = os.path.abspath(os.fspath(p))
    real = os.path.realpath(os.fspath(p))               # il percorso risolto dal sistema sul testo originale (collegamenti, '..' dopo un collegamento)
    chain = F._chain(full) | F._chain(real)
    if chain & set(F.GUARD["forbidden"]):
        return "a forbidden folder"
    try:
        st = os.stat(full)
        if os.path.isfile(full) and st.st_nlink > 1 and not chain & set(F.GUARD["link_exempt"]):
            return "a file with more than one hard link"
    except (OSError, ValueError):
        pass
    for zone, allowed in F.GUARD["zones"]:
        if zone in chain and not chain & set(allowed):
            return "an undeclared file under results/ or data/"
    if F.GUARD["inside"] and not chain & set(F.GUARD["inside"]) and not chain & set(F.GUARD["outside"]):
        return "an undeclared file outside the repository"
    return ""


def _guard_hook(event, args):
    """Copia adattata di pad_arch_bn_factorial._guard_hook (stesso stato, F.GUARD): per i file della deroga
    (guard_exempt) tutte le regole di F.guard_problem tranne i nomi vietati (guard_problem_except_names, copia dichiarata
    di F.guard_problem senza il controllo dei nomi); per ogni altro file F.guard_problem intera."""
    if event != "open" or not GUARD["installed"] or not F.GUARD["active"] or not args:
        return
    p = args[0]
    if isinstance(p, int) or p is None:
        return
    if isinstance(p, bytes):
        p = p.decode("utf-8", "replace")
    relative = len(args) > 1 and args[1] is None and not os.path.isabs(os.fspath(p))
    if relative and F.GUARD["inside"]:
        why = "a relative path given to os.open"
    elif guard_exempt(p):
        why = guard_problem_except_names(p)
    else:
        why = F.guard_problem(p)
    if why:
        F.GUARD["hits"].append(os.path.basename(os.fspath(p)))
        raise Failure(f"read guard: an open of {os.path.basename(os.fspath(p))} ({why}) was refused (test data must never be opened)")


def guard_install(forbidden, patterns, zones=(), inside=(), outside=(), exempt=(), own=None, own_names=()) -> dict:
    """Lo stato della guardia del 2x2 (pad_arch_bn_factorial.GUARD, come in install_guard) con l'aggancio di questo
    modulo (installato una volta per processo; l'aggancio del 2x2 non è installato da questo comando)."""
    if not GUARD["installed"]:
        sys.addaudithook(_guard_hook)
        GUARD["installed"] = True
    F.GUARD.update(active=False)
    F.GUARD.update(forbidden=F._ids(forbidden), patterns=tuple(x.lower() for x in patterns),
                   zones=tuple((z, F._ids(a)) for z, a in ((F._ident(os.path.abspath(zz)), aa) for zz, aa in zones) if z is not None),
                   inside=F._ids(inside), outside=F._ids(outside), link_exempt=F._ids(F.link_exempt_paths()), hits=[])
    ex = [os.path.realpath(os.fspath(x)) for x in exempt]
    GUARD.update(exempt=tuple((q, F._ident(q)) for q in ex if F._ident(q) is not None),
                 own=None if own is None else (os.path.realpath(os.fspath(own)), F._ident(os.path.realpath(os.fspath(own)))),
                 own_names=tuple(own_names))
    F.GUARD["active"] = True
    return {"forbidden_folders": len(F.GUARD["forbidden"]), "forbidden_name_patterns": list(F.GUARD["patterns"]),
            "allowlisted_zones": len(F.GUARD["zones"]), "outside_allowed": len(F.GUARD["outside"]), "exact_exemptions": len(GUARD["exempt"]),
            "own_restricted_names": len(GUARD["own_names"])}


def guard_activate(cfg: dict, base: Path, allowed: list, patterns, cfg_p: Path, extra_outside=(), exempt=(), own=None) -> dict:
    """La guardia con l'insieme dichiarato di questo comando: cartelle vietate della configurazione ancorate alle due radici;
    i nomi vietati del 2x2 (prima del test i quattro, dopo test_read_started i tre dei file di punteggi di test), salvo la
    deroga esatta (exempt: i file di E00; own: restricted/ della propria cartella); zone results/ e data/ con i soli
    ingressi dichiarati (file o cartelle); fuori dalle radici solo installazione di Python, cartelle di sistema, cartella
    temporanea, configurazione di Keras, cartella di questo comando e della configurazione."""
    roots = [ROOT] + ([base] if Path(base).resolve() != ROOT.resolve() else [])
    forbidden = [r / p for r in roots for p in cfg["read_guard"]["forbidden_paths"]]
    zones = [(r / z, allowed) for r in roots for z in F.GUARD_ZONES]
    own_names = [f"{u['label']}{TEST_SUFFIX}" for u in UNITS] + ["identifier_counts.csv", "SHA256SUMS"]
    return guard_install(forbidden, patterns, zones, roots, F.system_paths() + [Path(__file__).resolve().parent, cfg_p.parent] + list(extra_outside),
                         exempt, own, own_names if own is not None else ())


def guard_hits(where: str) -> None:
    if F.GUARD["hits"]:
        fail(f"read guard: {len(F.GUARD['hits'])} refused opens before {where}")


def upstream(cfg: dict, base: Path, activate) -> Upstream:
    """Configurazioni dei due 2x2 (fissate per SHA-256, validate dai loro load_config), configurazioni dei run genitori,
    ingressi dichiarati (pad_arch_bn_factorial.declared_inputs e pad_anet_bn_factorial.declared_inputs); poi la guardia
    (activate) e i file fissati (pad_arch_run.load_pins, pad_anet_bn_factorial.load_pins), la stessa preregistrazione nei
    due rami, la regola della macchina e dei thread contro la prova di ciascun ramo."""
    up = Upstream()
    ap, _ = R.read_pinned(base, cfg["trials"][ARCH]["configuration"], "archbn2x2 configuration")
    up.cfgs = {ARCH: F.load_config(ap)[0]}
    np_, _ = R.read_pinned(base, cfg["trials"][ANET]["configuration"], "anetbn2x2 configuration")
    up.cfgs[ANET] = ANB.E.load_config(np_)[0]
    arp, _ = R.read_pinned(base, up.cfgs[ARCH]["parent_config"], "ARCHRUN configuration")
    up.arch_run_cfg, _ = R.load_config(arp)
    nrp, _ = NR.read_pinned(base, up.cfgs[ANET]["parent_config"], "ANETRUN configuration")
    up.anet_run_cfg, _ = NR.load_config(nrp)
    up.declared = F.declared_inputs(up.cfgs[ARCH], base, up.arch_run_cfg) + ANB.declared_inputs(up.cfgs[ANET], base, up.anet_run_cfg)
    activate(up.declared)
    up.arch_pins = R.load_pins(up.arch_run_cfg, base)
    up.anet_pins = ANB.load_pins(up.anet_run_cfg, base)
    if up.arch_pins.cfg_pr != up.anet_pins.cfg_pr or up.arch_pins.pcfg != up.anet_pins.pcfg or up.arch_pins.bn_cfg != up.anet_pins.bn_cfg:
        fail("the two 2x2 branches pin different pre-registrations, run configurations or PR #27 configurations")
    up.cfg_pr, up.pcfg, up.bn_cfg = up.arch_pins.cfg_pr, up.arch_pins.pcfg, up.arch_pins.bn_cfg
    up.cfg_c5 = up.anet_pins.cfg_c5
    up.env = {ARCH: R.thread_environment_rule(up.cfg_pr, up.arch_pins.trial), ANET: NR.machine_rules(up.anet_pins)[0]}
    up.mrule = {ARCH: R.machine_rule(up.arch_pins.trial), ANET: NR.machine_rules(up.anet_pins)[1]}
    up.trials = {ARCH: up.arch_pins.trial, ANET: up.anet_pins.trial}
    return up


def check_trial_configs(cfg: dict, up: Upstream) -> dict:
    """Ciò che questo comando prende dalle configurazioni dei due 2x2: soglia 0,5, tolleranze del dev (S9, uguali a quelle
    di questa configurazione), batch e ordini delle BN, reti; i run genitori di ogni unità."""
    out = {}
    for t, c in up.cfgs.items():
        if c["threshold"] != BD.THRESHOLD:
            fail(f"{t} configuration: threshold is not 0.5")
        if (c["tolerances"]["dev_probability_max_abs_diff"], c["tolerances"]["dev_decisions_discordant"]) != \
                (cfg["tolerances"]["dev_probability_max_abs_diff"], cfg["tolerances"]["dev_decisions_discordant"]):
            fail(f"{t} configuration: the dev tolerances differ from those of this configuration (S9)")
        if c["estimator"]["batch"] != FR.SCORE_BATCH:
            fail(f"{t} configuration: estimator.batch is not {FR.SCORE_BATCH}")
        if sorted(c["estimator"]["orders"]) != sorted(TRIALS[t]["networks"]):
            fail(f"{t} configuration: the BN orders are not those of {', '.join(TRIALS[t]['networks'])}")
        out[t] = {"orders": c["estimator"]["orders"], "parent_runs": c["parent_runs"], "batch": c["estimator"]["batch"], "ema": c["ema"]}
    return out


# ============================================================================ i quattro run del 2x2

def _sums(folder: Path, sub: str, want: str, what: str) -> dict:
    b = read_regular(folder / sub / "SHA256SUMS", f"{what} {sub} SHA256SUMS")
    if sha256_bytes(b) != want:
        fail(f"{what}: the {sub} SHA256SUMS differs from the SHA-256 of its status.json and of the configuration")
    return FR.read_sums(b, f"{what} {sub} SHA256SUMS")


def _listed(folder: Path, sub: str, sums: dict, fn: str, what: str) -> bytes:
    if fn not in sums:
        fail(f"{what}: {sub}/{fn} is not listed in its SHA256SUMS")
    b = read_regular(folder / sub / fn, f"{what} {fn}")
    if sha256_bytes(b) != sums[fn]:
        fail(f"{what}: {sub}/{fn} differs from its SHA256SUMS line")
    return b


def trial_run_files(cfg: dict, base: Path, t: str, p: int) -> list:
    """I file di un run del 2x2 che questo comando apre (l'insieme dichiarato della guardia)."""
    folder = rel_path(base, cfg["trials"][t]["runs"][str(p)]["folder"])
    out = [folder / STATUS] + [folder / PUBLIC / n for n in ("SHA256SUMS", "controls.csv", "cells.csv", "montecarlo.csv", "summary.json")]
    out.append(folder / RESTRICTED / "SHA256SUMS")
    for u in UNITS:
        if u["trial"] == t and u["patience"] == p:
            for c in (BD.CELLS if u["network"] in BY_CONSTRUCTION else BD.NEW_CELLS):
                out += [folder / RESTRICTED / f"{u['label']}_{c}_all_bn.json", folder / RESTRICTED / f"{u['label']}_{c}_all_dev.csv"]
    return out


def load_trial_run(cfg: dict, base: Path, t: str, p: int, code: dict) -> dict:
    """Un run completo del 2x2: status.json con lo SHA-256 fissato, PASS al primo tentativo, run id, configurazione e
    unità complete attese, i due SHA256SUMS ancorati, summary.json con il codice registrato; i file pubblici usati."""
    rec = cfg["trials"][t]["runs"][str(p)]
    folder = rel_path(base, rec["folder"])
    what = f"2x2 run {rec['run_id']}"
    if folder.name != rec["run_id"] or not folder.is_dir() or folder.is_symlink():
        fail(f"{what}: missing, not a folder, a symbolic link or named differently from the configuration")
    sb = read_regular(folder / STATUS, f"{what} status.json")
    if sha256_bytes(sb) != rec["status_sha256"]:
        fail(f"{what}: status.json differs from the SHA-256 of the configuration")
    st = SR.read_json(sb, f"{what} status.json")
    labels = [u["label"] for u in UNITS if u["trial"] == t and u["patience"] == p]
    if st.get("status") != "PASS" or st.get("passed") is not True or st.get("run_id") != rec["run_id"] or st.get("official") is not True \
            or (st.get("attempt") or {}).get("attempt") != 1 or st.get("dirty") is not False or st.get("stopped") is not None:
        fail(f"{what}: status.json is not an official PASS at the first attempt from a clean work tree")
    if st.get("config_sha256") != rec["config_sha256"] or sorted(st.get("complete_units") or []) != sorted(labels):
        fail(f"{what}: another configuration, or the complete units are not the {len(labels)} units of the scope")
    if st.get("public_sha256sums_sha256") != rec["public_sha256sums_sha256"] or st.get("restricted_sha256sums_sha256") != rec["restricted_sha256sums_sha256"]:
        fail(f"{what}: the SHA256SUMS recorded in status.json differ from the configuration")
    sums = {PUBLIC: _sums(folder, PUBLIC, rec["public_sha256sums_sha256"], what), RESTRICTED: _sums(folder, RESTRICTED, rec["restricted_sha256sums_sha256"], what)}
    pub = {n: _listed(folder, PUBLIC, sums[PUBLIC], n, what) for n in ("controls.csv", "cells.csv", "montecarlo.csv", "summary.json")}
    summary = SR.read_json(pub["summary.json"], f"{what} summary.json")
    engine = "scripts/pad_arch_bn_factorial.py"
    cs = summary.get("code_sha256") or {}
    if cs.get(engine) != code[engine] or (t == ANET and cs.get(TRIALS[ANET]["command"]) != code[TRIALS[ANET]["command"]]):
        fail(f"{what}: summary.json records another 2x2 command than the one pinned here")
    return {"trial": t, "patience": p, "run_id": rec["run_id"], "folder": folder, "status_sha256": rec["status_sha256"], "sums": sums,
            "public": pub, "labels": labels}


def recheck_trial_run(r: dict) -> None:
    """status.json, i due SHA256SUMS e i file aperti con gli stessi SHA-256 dell'inizio."""
    if sha256_bytes(read_regular(r["folder"] / STATUS, "status.json")) != r["status_sha256"]:
        fail(f"2x2 run {r['run_id']}: status.json changed during the evaluation")
    for sub in (PUBLIC, RESTRICTED):
        if FR.read_sums(read_regular(r["folder"] / sub / "SHA256SUMS", "SHA256SUMS"), "SHA256SUMS") != r["sums"][sub]:
            fail(f"2x2 run {r['run_id']}: the {sub} SHA256SUMS changed during the evaluation")
    for fn in r.get("opened", []):
        if sha256_bytes(read_regular(r["folder"] / RESTRICTED / fn, fn)) != r["sums"][RESTRICTED][fn]:
            fail(f"2x2 run {r['run_id']}: restricted/{fn} changed during the evaluation")


def parse_state(bn: bytes, dev: bytes, u: dict, cell: str, order: list, what: str) -> dict:
    """Le statistiche di una cella (<unità>_<cella>_all_bn.json: unità, cella, viste «all», SHA-256 dei pesi, strati
    nell'ordine delle BN, valori installati float32 finiti, varianze non negative) e i suoi punteggi del dev
    (<unità>_<cella>_all_dev.csv: righe della rete, del fold, del seed, della cella e del checkpoint, ruolo dev,
    punteggi finiti in [0, 1], prediction_05 con la regola del progetto)."""
    doc = SR.read_json(bn, f"{what} bn.json")
    if (doc.get("unit"), doc.get("cell"), doc.get("views")) != (u["label"], cell, "all") or not _hex(doc.get("weights_sha256")):
        fail(f"{what}: bn.json of another unit, cell or views, or without the SHA-256 of the checkpoint")
    lay = doc.get("layers")
    if not isinstance(lay, dict) or list(lay) != list(order):
        fail(f"{what}: the BN layers differ from the order of the 2x2 configuration")
    installed = {}
    for n in order:
        mean = E._float32_list(lay[n].get("installed_moving_mean_float32"), f"{what} {n} mean")
        var = E._float32_list(lay[n].get("installed_moving_variance_float32"), f"{what} {n} variance")
        if mean.shape != var.shape or not np.all(np.isfinite(mean)) or not np.all(np.isfinite(var)) or not np.all(var >= 0):
            fail(f"{what}: {n}: installed mean and variance of different lengths, not finite, or a negative variance")
        installed[n] = (mean, var)
    rows = parse_csv(dev, DEV_COLUMNS, f"{what} dev.csv")
    if not rows or any((g["network"], g["fold"], g["train_seed"], g["cell"], g["views"], g["role"], g["checkpoint_sha256"]) !=
                       (u["network"], str(u["fold"]), str(u["seed"]), cell, "all", "dev", doc["weights_sha256"]) for g in rows):
        fail(f"{what}: dev.csv rows of another unit, cell, views, role or checkpoint")
    try:
        s = np.array([float(g["score_attack"]) for g in rows], np.float64)
    except ValueError:
        fail(f"{what}: dev scores not numeric")
    y, s = D.labels_scores(np.array([int(g["label"]) for g in rows]), s, f"{what} dev")
    if any(g["prediction_05"] != ("1" if d else "0") for g, d in zip(rows, BD.attack_decisions(s))):
        fail(f"{what}: prediction_05 of dev.csv differs from the rule of the project")
    return {"weights_sha256": doc["weights_sha256"], "installed": installed, "dev": {"ids": [g[D.FRAME_ID_FIELD] for g in rows], "y": y, "s": s}}


def load_states(runs: dict, orders: dict) -> dict:
    """Per ogni unità le celle usate, lette dai file riservati del suo run ancorati al SHA256SUMS: E10, E01, E11 (per
    ResNet-18 E10, più E00, E01 ed E11 per il controllo delle copie: E01 uguale a E00 ed E11 uguale a E10 byte per byte nei
    valori installati, NOTE.md §4). Ogni cella di un'unità sullo stesso checkpoint."""
    out = {}
    for u in UNITS:
        r = runs[(u["trial"], u["patience"])]
        what = f"2x2 {u['label']}"
        cells = BD.CELLS if u["network"] in BY_CONSTRUCTION else BD.NEW_CELLS
        st = {}
        for c in cells:
            fb, fd = f"{u['label']}_{c}_all_bn.json", f"{u['label']}_{c}_all_dev.csv"
            st[c] = parse_state(_listed(r["folder"], RESTRICTED, r["sums"][RESTRICTED], fb, what),
                                _listed(r["folder"], RESTRICTED, r["sums"][RESTRICTED], fd, what), u, c, orders[u["trial"]][u["network"]], f"{what} {c}")
            r.setdefault("opened", []).extend([fb, fd])
        if len({x["weights_sha256"] for x in st.values()}) != 1:
            fail(f"{what}: the cells are not on the same checkpoint")
        for c, ref in BY_CONSTRUCTION.get(u["network"], {}).items():
            a, b = st[c]["installed"], st[ref]["installed"]
            if any(a[n][0].tobytes() != b[n][0].tobytes() or a[n][1].tobytes() != b[n][1].tobytes() for n in a):
                fail(f"{what}: {c} is not identical to {ref} (by construction it is its copy)")
        out[u["label"]] = {c: st[c] for c in u["cells"]}
        out[u["label"]]["_weights"] = st[u["cells"][0]]["weights_sha256"]
    return out


def e00_bit_identity(runs: dict) -> dict:
    """Scelta 2 del disegno, da riportare: per quante delle 120 unità le statistiche E00 del 2x2 sono identiche bit a bit a
    quelle salvate dal run genitore (controllo E00 di public/controls.csv di ciascun run: statistics.identical e
    stored_statistics_identical), e per quante i punteggi E00 del dev sono identici."""
    n = ident = stored = dev = 0
    for r in runs.values():
        rows = list(csv.DictReader(io.StringIO(r["public"]["controls.csv"].decode("utf-8"))))
        e00 = {(x["network"], x["fold"], x["seed"]): x for x in rows if x["control"] == "E00"}
        if len(e00) != len(r["labels"]):
            fail(f"2x2 run {r['run_id']}: controls.csv has {len(e00)} E00 rows for {len(r['labels'])} units")
        for x in e00.values():
            d = json.loads(x["detail"])
            n += 1
            ident += bool(d["statistics"]["identical"])
            stored += bool(d["stored_statistics_identical"])
            dev += bool(d["dev"]["identical"])
    return {"units": n, "statistics_identical": ident, "stored_statistics_identical": stored, "dev_scores_identical": dev}


def dev_scale(runs: dict, cfg: dict) -> dict:
    """La scala Monte Carlo del dev (§6.4), dai montecarlo.csv pubblici dei run a patience 4: per rete, metrica ed
    effetto s_MC e |H̄| / 2 della riga «mean»; s_MC ricalcolato dalle righe per unità (sqrt(media H_u^2) / 2) e uguale
    entro 1e-12; dodici unità per rete."""
    out = {}
    for t in TRIALS:
        r = runs[(t, PRIMARY_PATIENCE)]
        rows = list(csv.DictReader(io.StringIO(r["public"]["montecarlo.csv"].decode("utf-8"))))
        for n in TRIALS[t]["networks"]:
            for m in BD.METRICS:
                for e in BD.EFFECTS:
                    g = [x for x in rows if (x["network"], x["metric"], x["effect"]) == (n, f"{m}_05", e)]
                    units = [x for x in g if x["level"] != "mean"]
                    mean = [x for x in g if x["level"] == "mean"]
                    if len(units) != len(FOLDS) * len(SEEDS) or len(mean) != 1 or sorted(x["level"] for x in units) != \
                            sorted(u["label"] for u in UNITS if u["network"] == n and u["patience"] == PRIMARY_PATIENCE):
                        fail(f"2x2 run {r['run_id']} montecarlo.csv: {n} {m} {e} lacks its twelve units or its mean row")
                    s = float(mean[0]["s_mc"])
                    if abs(BD.s_mc([float(x["h_halves"]) for x in units]) - s) > 1e-12 or any(float(x["s_mc"]) != s for x in units):
                        fail(f"2x2 run {r['run_id']} montecarlo.csv: s_mc of {n} {m} {e} differs from the unit rows")
                    out[(n, m, e)] = {"s_mc": s, "abs_h_bar_half": float(mean[0]["abs_h_bar_half"]), "units": len(units)}
    return out


def restored_epochs(runs: dict, ema: dict) -> dict:
    """Per unità l'epoca ripristinata e il coefficiente 0,99^(88e) dalle righe E00 di public/cells.csv di ogni run,
    controllato contro momentum ** (updates_per_epoch x e) della configurazione del 2x2."""
    out = {}
    for (t, p), r in runs.items():
        rows = list(csv.DictReader(io.StringIO(r["public"]["cells.csv"].decode("utf-8"))))
        for u in [u for u in UNITS if u["trial"] == t and u["patience"] == p]:
            g = [x for x in rows if (x["network"], x["fold"], x["seed"], x["cell"], x["views"]) == (u["network"], str(u["fold"]), str(u["seed"]), "E00", "all")]
            if len(g) != 1:
                fail(f"2x2 run {r['run_id']} cells.csv: {len(g)} E00 rows for {u['label']}")
            e, coef = int(g[0]["restored_epoch"]), float(g[0]["ema_coefficient"])
            if coef != ema[t]["momentum"] ** (ema[t]["updates_per_epoch"] * e):
                fail(f"2x2 run {r['run_id']} cells.csv: the EMA coefficient of {u['label']} is not momentum ** (updates per epoch x epoch)")
            out[u["label"]] = {"restored_epoch": e, "ema_coefficient": coef}
    return out


def parent_checkpoints(cfg_trials: dict, base: Path, states: dict) -> dict:
    """Il checkpoint di ogni unità nel run genitore (ARCHRUN o ANETRUN) della configurazione del 2x2: status.json e
    SHA256SUMS riservato con gli SHA-256 fissati; <nome>.keras elencato con lo SHA-256 delle statistiche del 2x2."""
    sums = {}
    out = {}
    for u in UNITS:
        pr = cfg_trials[u["trial"]]["parent_runs"][u["run"]]
        folder = rel_path(base, pr["folder"])
        if (u["trial"], u["run"]) not in sums:
            if sha256_bytes(read_regular(folder / STATUS, "parent status.json")) != pr["status_sha256"]:
                fail(f"parent run {pr['run_id']}: status.json differs from the pinned SHA-256")
            b = read_regular(folder / RESTRICTED / "SHA256SUMS", "parent restricted SHA256SUMS")
            if sha256_bytes(b) != pr["restricted_sha256sums_sha256"]:
                fail(f"parent run {pr['run_id']}: restricted SHA256SUMS differs from the pinned SHA-256")
            sums[(u["trial"], u["run"])] = FR.read_sums(b, "parent restricted SHA256SUMS")
        fn = f"{u['name']}.keras"
        if sums[(u["trial"], u["run"])].get(fn) != states[u["label"]]["_weights"]:
            fail(f"parent run {pr['run_id']}: {fn} is not listed with the checkpoint SHA-256 of the 2x2 statistics of {u['label']}")
        out[u["label"]] = folder / RESTRICTED / fn
    return out


# ============================================================================ E00 dalle valutazioni precedenti

def eval_files(cfg: dict, base: Path, k: str) -> list:
    e = cfg["evaluations"][k]
    folder = rel_path(base, e["folder"])
    return [folder / STATUS, folder / PUBLIC / "SHA256SUMS", folder / PUBLIC / "units.csv", folder / RESTRICTED / "SHA256SUMS"] + \
        [folder / RESTRICTED / u["e00_file"] for u in UNITS if u["evaluation"] == k]


def load_e00_file(b: bytes, fn: str, u: dict, run_field: str) -> dict:
    """Copia di pad_anet_eval.load_c2_scores per un file (la lettura dei due stati di un file di punteggi di test di una
    valutazione precedente), con le sostituzioni: la cella attesa da u (rete, fold, seed, patience, e il campo run del
    file); il checkpoint confrontato dopo (con le statistiche del 2x2); in più le etichette per frame. Righe dei due
    stati, stesse righe nei due stati, punteggi finiti, prediction_05 e prediction_dev_eer con la regola del progetto,
    una sola soglia EER per stato."""
    rows = parse_csv(b, E.TEST_SCORE_COLUMNS, fn)
    rec = {}
    for st in D.BN_STATES:
        got = [g for g in rows if g["bn_state"] == st]
        if not got or any((g["run"], g["network"], g["fold"], g["train_seed"], g["patience"], g["role"]) !=
                          (run_field, u["network"], str(u["fold"]), str(u["seed"]), str(u["patience"]), "test") for g in got):
            fail(f"E00 {fn}: rows of another cell or role, or no row with {st} BN")
        try:
            s = np.array([float(g["score_attack"]) for g in got], np.float64)
            thr = {float(g["threshold_dev_eer"]) for g in got}
        except ValueError:
            fail(f"E00 {fn}: scores or thresholds not numeric")
        y, s = D.labels_scores(np.array([int(g["label"]) for g in got]), s, f"E00 {fn} {st}")
        if any(g["prediction_05"] != ("1" if d else "0") for g, d in zip(got, D.attack_decisions(s, FR.FIXED_THRESHOLD))):
            fail(f"E00 {fn}: prediction_05 differs from the rule of the project")
        if len(thr) != 1:
            fail(f"E00 {fn}: more than one EER threshold with {st} BN")
        t = D.check_threshold(thr.pop(), f"E00 {fn}")
        if any(g["prediction_dev_eer"] != ("1" if d else "0") for g, d in zip(got, D.attack_decisions(s, t))):
            fail(f"E00 {fn}: prediction_dev_eer differs from the rule of the project at its threshold")
        if len({g["checkpoint_sha256"] for g in got}) != 1:
            fail(f"E00 {fn}: more than one checkpoint")
        rec[st] = {"y": y, "s": s, "subject": np.array([g["subject_id"] for g in got]), "ids": [g[D.FRAME_ID_FIELD] for g in got],
                   "threshold_eer": t, "checkpoint": got[0]["checkpoint_sha256"]}
    if rec["ordinary"]["ids"] != rec["re-estimated"]["ids"] or rec["ordinary"]["checkpoint"] != rec["re-estimated"]["checkpoint"]:
        fail(f"E00 {fn}: the two BN states are not on the same frames in the same order, or on the same checkpoint")
    return rec


def load_evaluation(cfg: dict, base: Path, k: str) -> dict:
    """Una valutazione precedente: status.json con lo SHA-256 fissato, PASS, run id; i due SHA256SUMS ancorati a
    status.json e alla configurazione; units.csv pubblico elencato e con lo SHA-256 fissato; i file riservati di E00
    elencati e uguali alla loro riga, letti (load_e00_file)."""
    e = cfg["evaluations"][k]
    folder = rel_path(base, e["folder"])
    what = f"evaluation {e['run_id']}"
    if folder.name != e["run_id"]:
        fail(f"{what}: the folder is named differently from the run id")
    sb = read_regular(folder / STATUS, f"{what} status.json")
    if sha256_bytes(sb) != e["status_sha256"]:
        fail(f"{what}: status.json differs from the SHA-256 of the configuration")
    st = SR.read_json(sb, f"{what} status.json")
    if st.get("status") != "PASS" or st.get("run_id") != e["run_id"] or st.get("public_sha256sums_sha256") != e["public_sha256sums_sha256"] \
            or st.get("restricted_sha256sums_sha256") != e["restricted_sha256sums_sha256"]:
        fail(f"{what}: status.json is not a PASS with the SHA256SUMS of the configuration")
    sums = {PUBLIC: _sums(folder, PUBLIC, e["public_sha256sums_sha256"], what), RESTRICTED: _sums(folder, RESTRICTED, e["restricted_sha256sums_sha256"], what)}
    units = _listed(folder, PUBLIC, sums[PUBLIC], "units.csv", what)
    if sha256_bytes(units) != e["units_sha256"]:
        fail(f"{what}: units.csv differs from the SHA-256 of the configuration")
    mine = [u for u in UNITS if u["evaluation"] == k]
    scores = {}
    for u in mine:
        run_field = u["run"]
        scores[u["label"]] = load_e00_file(_listed(folder, RESTRICTED, sums[RESTRICTED], u["e00_file"], what), u["e00_file"], u, run_field)
    return {"key": k, "run_id": e["run_id"], "folder": folder, "status_sha256": e["status_sha256"], "sums": sums, "units": units, "scores": scores,
            "files": [u["e00_file"] for u in mine]}


def recheck_evaluation(ev: dict) -> None:
    if sha256_bytes(read_regular(ev["folder"] / STATUS, "status.json")) != ev["status_sha256"]:
        fail(f"evaluation {ev['run_id']}: status.json changed during the evaluation")
    for sub in (PUBLIC, RESTRICTED):
        if FR.read_sums(read_regular(ev["folder"] / sub / "SHA256SUMS", "SHA256SUMS"), "SHA256SUMS") != ev["sums"][sub]:
            fail(f"evaluation {ev['run_id']}: the {sub} SHA256SUMS changed during the evaluation")
    for fn in ev["files"]:
        if sha256_bytes(read_regular(ev["folder"] / RESTRICTED / fn, fn)) != ev["sums"][RESTRICTED][fn]:
            fail(f"evaluation {ev['run_id']}: restricted/{fn} changed during the evaluation")


def c2_dict(ev: dict) -> dict:
    """I 48 file di ARCHEVAL nella forma di pad_anet_eval.c2_conditions: (patience, rete, fold, seed) -> stato -> record."""
    return {(u["patience"], u["network"], u["fold"], u["seed"]): ev["scores"][u["label"]] for u in UNITS if u["evaluation"] == "archeval"}


def archeval_units_text(c2: dict) -> str:
    """units.csv della valutazione C2 ricalcolato dai 48 file, come la parte units.csv di pad_anet_eval.reproduce_c2:
    pad_anet_eval.c2_conditions, pad_arch_definitions.compare_condition, pad_arch_eval.unit_rows."""
    conds = V.c2_conditions(c2)
    results = {c: D.compare_condition(conds[c]) for c in D.CONDITIONS}
    return csv_text(E.UNIT_COLUMNS, [[E.cell(x[k]) for k in E.UNIT_COLUMNS] for c in D.CONDITIONS for x in E.unit_rows(c, results[c], conds)])


def aneteval_units_text(c2: dict, anet: dict) -> str:
    """units.csv della valutazione C5 ricalcolato dai 48 file di C2 e dai 72 delle AttackNet: le unità delle 8 condizioni
    (pad_anet_eval.c2_conditions più, per ogni AttackNet, le etichette, i punteggi dello stato, i soggetti, la soglia 0,5 o
    la soglia EER del dev scritta nel file e gli ID), poi pad_anet_eval.unit_rows."""
    conds = V.c2_conditions(c2)
    for (p, st, rule) in D.CONDITIONS:
        by = {tuple(u["unit"]): u for u in conds[(p, st, rule)]}
        for u in UNITS:
            if u["evaluation"] != "aneteval" or u["patience"] != p:
                continue
            r = anet[u["label"]][st]
            by[(V.DATASET, u["fold"], u["seed"])]["networks"][u["network"]] = {
                "y": r["y"], "s": r["s"], "subject": r["subject"], D.FRAME_ID_FIELD: list(r["ids"]),
                "threshold": float(FR.FIXED_THRESHOLD) if rule == "fixed_0.5" else r["threshold_eer"]}
    return csv_text(V.NEW_UNIT_COLUMNS, V.unit_rows(conds))


def reproduce_units(evs: dict) -> dict:
    """Il cancello prima del test (scelta 2): units.csv delle due valutazioni ricalcolati dai 120 file e confrontati byte
    per byte con i loro units.csv pubblici. Una differenza -> Failure."""
    c2 = c2_dict(evs["archeval"])
    if archeval_units_text(c2).encode("utf-8") != evs["archeval"]["units"]:
        fail("E00 gate: units.csv recomputed from the 48 files differs from the public units.csv of 20261121-ARCHEVAL-332fbdf")
    if aneteval_units_text(c2, evs["aneteval"]["scores"]).encode("utf-8") != evs["aneteval"]["units"]:
        fail("E00 gate: units.csv recomputed from the 120 files differs from the public units.csv of 20261124-ANETEVAL-7c22b1a")
    return {k: {"units_csv_sha256": sha256_bytes(v["units"]), "exact": True} for k, v in evs.items()}


def e00_checkpoints(evs: dict, states: dict) -> int:
    """Il checkpoint di ogni file di E00 uguale a quello delle statistiche del 2x2 della stessa unità."""
    for u in UNITS:
        if evs[u["evaluation"]]["scores"][u["label"]]["re-estimated"]["checkpoint"] != states[u["label"]]["_weights"]:
            fail(f"E00 of {u['label']}: its checkpoint differs from the checkpoint of the 2x2 statistics")
    return len(UNITS)


# ============================================================================ dev e test (TensorFlow)

class Ctx:
    """Lo stato della valutazione in corso."""


def dev_ids_check(inp, states: dict) -> int:
    """Gli identificativi e le etichette dei punteggi del dev salvati dal 2x2 uguali, riga per riga, al dev del fold nei
    manifest (pad_arch_eval: dev del braccio B, ordine di chiave)."""
    keys = {}
    for u in UNITS:
        if u["fold"] not in keys:
            rows = sorted(DEV_ROWS(inp, u["fold"]) if DEV_ROWS is not None else BR.role_rows(inp, "dev", R.ARM, u["fold"]), key=lambda r: r["key"])
            keys[u["fold"]] = ([r["key"] for r in rows], [int(r["label"]) for r in rows])
        for c in u["cells"]:
            d = states[u["label"]][c]["dev"]
            if d["ids"] != keys[u["fold"]][0] or d["y"].tolist() != keys[u["fold"]][1]:
                fail(f"2x2 {u['label']} {c}: the dev frames or labels differ from the dev of fold {u['fold']} in key order")
    return len(keys)


def score_unit(ctx, u: dict, cells, X, what: str) -> dict:
    """Le celle date di un'unità sui frame X: checkpoint ricaricato con lo SHA-256 verificato (BR.load_model) e
    controllato (registro della sua rete); per cella una copia in memoria (clone_model + set_weights, uguale sui byte),
    le statistiche del 2x2 installate (nuaa_bn_test.install), solo i tensori mobili diversi e uguali ai valori installati
    (BR.tensor_problems), il passaggio di BR.forward con training=False, probabilità e logit non finiti contati (non
    rifiutati: regola dei punteggi non finiti), il softmax dei logit controllato sulle righe finite; alla fine il modello
    caricato e il file del checkpoint invariati."""
    tf = BR.tf_module()
    tf.keras.backend.clear_session()
    order = ctx.orders[u["trial"]][u["network"]]
    weights, wsha = ctx.checkpoints[u["label"]], ctx.states[u["label"]]["_weights"]
    orig = BR.load_model(weights, wsha)
    if CHECK_LOADED is not None:
        CHECK_LOADED(orig, ctx, u["network"])
    elif u["trial"] == ARCH:
        R.check_loaded(orig, ctx.up.cfg_pr, u["network"])
    else:
        C.check_loaded(orig, ctx.up.cfg_c5, u["network"])
    snap = BR.snapshot_weights(orig)
    out = {}
    for c in cells:
        copy = tf.keras.models.clone_model(orig)
        copy.set_weights(orig.get_weights())
        if BR.snapshot_weights(copy) != snap:
            fail(f"{what} {c}: the in-memory copy differs from the checkpoint before the statistics are installed")
        stats = BT.install(copy, ctx.states[u["label"]][c]["installed"])
        if probs := BR.tensor_problems(snap, BR.snapshot_weights(copy), BR.moving_keys(copy, order), stats):
            fail(f"{what} {c}: " + "; ".join(probs))
        f = BR.forward(copy, X, ctx.batch, scores=True)
        p, z = np.asarray(f["p"], np.float64), np.asarray(f["z"], np.float64)
        if p.shape != (len(X), 2) or z.shape != (len(X), 2):
            fail(f"{what} {c}: probabilities or logits of the wrong shape")
        bad = ~(np.all(np.isfinite(p), axis=1) & np.all(np.isfinite(z), axis=1))
        ok = ~bad
        if np.any(p[ok] < 0) or np.any(p[ok] > 1):
            fail(f"{what} {c}: finite probabilities outside [0, 1]")
        gap = float(np.max(np.abs(SR.softmax(z[ok]) - p[ok]))) if ok.any() else 0.0
        if gap > ctx.sg:
            fail(f"{what} {c}: the softmax of the logits differs from the probabilities by {gap:.2e}")
        out[c] = {"p": p[:, 1].copy(), "z": z, "softmax_gap": gap, "non_finite": int(bad.sum())}
        del copy
    if BR.snapshot_weights(orig) != snap:
        fail(f"{what}: the checkpoint model changed while the copies were scored")
    if sha256_file(weights) != wsha:
        fail(f"{what}: the checkpoint file changed while it was scored")
    del orig
    gc.collect()
    return out


def reproduce_dev(ctx) -> list:
    """Scelta 4: per ogni stato nuovo il dev del suo fold valutato e confrontato con i punteggi del dev salvati dal 2x2:
    stessi identificativi riga per riga, scarto assoluto massimo <= tolleranza, nessuna decisione discorde a 0,5,
    nessun punteggio non finito. Tutti gli stati sono valutati (la tabella li documenta tutti)."""
    rows, parts = [], {}
    tol, dis = ctx.cfg["tolerances"]["dev_probability_max_abs_diff"], ctx.cfg["tolerances"]["dev_decisions_discordant"]
    for u in sorted(UNITS, key=lambda x: x["fold"]):              # per fold: i frame del dev di un fold assemblati una volta
        ctx.step(f"dev reproduction {u['label']}")
        if u["fold"] not in parts:
            parts = {u["fold"]: (DEV_FRAMES or default_dev_frames)(ctx, u["fold"])}
        dev = parts[u["fold"]]
        res = (SCORE_UNIT or score_unit)(ctx, u, u["cells"], dev["X"], f"{u['label']} dev")
        for c in u["cells"]:
            saved = ctx.states[u["label"]][c]["dev"]
            got = res[c]
            ids_equal = list(dev["keys"]) == saved["ids"] and np.asarray(dev["y"]).tolist() == saved["y"].tolist()
            p = np.asarray(got["p"], np.float64)
            same = ids_equal and p.shape == saved["s"].shape and got["non_finite"] == 0
            diff = float(np.max(np.abs(p - saved["s"]))) if same and len(p) else (0.0 if same else None)
            d05 = int(np.sum(BD.attack_decisions(p) != BD.attack_decisions(saved["s"]))) if same else None
            ok = bool(same and diff <= tol and d05 <= dis)
            rows.append({"network": u["network"], "patience": u["patience"], "fold": u["fold"], "seed": u["seed"], "cell": c, "n_dev": len(p),
                         "ids_equal": ids_equal, "max_abs_diff": diff, "discordant_05": d05, "tolerance": tol, "discordant_tolerance": dis,
                         "softmax_gap": got["softmax_gap"], "pass": ok})
        print(f"   dev reproduced {u['label']}: " + ", ".join(f"{r['cell']} {'yes' if r['pass'] else 'NO'}" for r in rows[-len(u["cells"]):]), flush=True)
    return rows


def default_dev_frames(ctx, fold: int) -> dict:
    return R.unit_frames(ctx.store, ctx.inp, "dev", fold)


def default_test_frames(ctx, fold: int, rows: list) -> dict:
    return FR.assemble(ctx.store, rows)


def test_frames_check(test: dict, fold: int, evs: dict) -> None:
    """Scelta 7: i frame del test assemblati per un fold uguali, riga per riga, a quelli di ogni file di E00 del fold
    (identificativi, etichette, soggetti)."""
    keys, y, subj = list(test["keys"]), np.asarray(test["y"]).tolist(), [str(x) for x in np.asarray(test["s"]).tolist()]
    for u in UNITS:
        if u["fold"] != fold:
            continue
        r = evs[u["evaluation"]]["scores"][u["label"]]["re-estimated"]
        if r["ids"] != keys or r["y"].tolist() != y or [str(x) for x in r["subject"].tolist()] != subj:
            fail(f"fold {fold}: the assembled test frames differ from those of the E00 file of {u['label']} (identifiers, labels or subjects)")


def test_rows(u: dict, res: dict, test: dict, wsha: str) -> list:
    out = []
    for c in u["cells"]:
        p, z = res[c]["p"], res[c]["z"]
        for i, key in enumerate(test["keys"]):
            pi = float(p[i])
            out.append([u["network"], str(u["fold"]), str(u["seed"]), str(u["patience"]), c, "test", key, str(test["s"][i]), str(int(test["y"][i])),
                        repr(pi), repr(float(z[i][0])), repr(float(z[i][1])), "1" if pi > BD.THRESHOLD else "0", wsha])
    return out


def score_test(ctx, lists: dict) -> tuple:
    """Per fold: i frame del test assemblati una volta, controllati contro E00, valutati dagli stati nuovi delle unità del
    fold; punteggi riservati scritti appena calcolati. Restituisce (frame per fold, punteggi per unità e cella, non
    finiti)."""
    meta, scores, non_finite = {}, {}, []
    for f in FOLDS:
        ctx.step(f"test assembly fold {f}")
        test = (TEST_FRAMES or default_test_frames)(ctx, f, lists[f])
        if not len(test["keys"]) or list(test["keys"]) != sorted(r["key"] for r in lists[f]):
            fail(f"fold {f}: the assembled test frames are empty or not in key order")
        test_frames_check(test, f, ctx.evs)
        meta[f] = {"ids": list(test["keys"]), "y": np.asarray(test["y"]), "subject": np.asarray([str(x) for x in np.asarray(test["s"]).tolist()])}
        for u in [u for u in UNITS if u["fold"] == f]:
            ctx.step(f"test scoring {u['label']}")
            res = (SCORE_UNIT or score_unit)(ctx, u, u["cells"], test["X"], f"{u['label']} test")
            for c in u["cells"]:
                if len(res[c]["p"]) != len(test["keys"]):
                    fail(f"{u['label']} {c}: {len(res[c]['p'])} test scores for {len(test['keys'])} frames")
                if res[c]["non_finite"]:
                    non_finite.append({"unit": u["label"], "cell": c, "non_finite_frames": res[c]["non_finite"]})
            scores[u["label"]] = {c: np.asarray(res[c]["p"], np.float64) for c in u["cells"]}
            mw.write_all(ctx.rdir, {f"{u['label']}{TEST_SUFFIX}": csv_text(TEST_COLUMNS, test_rows(u, res, test, ctx.states[u["label"]]["_weights"]))},
                         newline="")
            print(f"   test scored {u['label']} ({len(u['cells'])} new states)", flush=True)
        del test
        gc.collect()
    return meta, scores, non_finite


# ============================================================================ guardiano e analisi

def cell_scores(u: dict, scores: dict, evs: dict) -> dict:
    """I punteggi del test delle quattro celle di un'unità: E00 dal file della valutazione precedente (stato
    re-estimated), gli stati nuovi calcolati, per ResNet-18 E01 = E00 ed E11 = E10 (BY_CONSTRUCTION)."""
    out = {"E00": evs[u["evaluation"]]["scores"][u["label"]]["re-estimated"]["s"]}
    out.update(scores[u["label"]])
    for c, ref in BY_CONSTRUCTION.get(u["network"], {}).items():
        out[c] = out[ref]
    return out


def guardian(meta: dict, scores: dict, evs: dict, threshold: float) -> dict:
    """Scelta 7, prima dell'analisi: soglia effettiva 0,5 per ogni rete; le dodici unità fold x seed per ogni rete,
    patience e cella; per ogni fold gli stessi identificativi e le stesse etichette in ogni cella di ogni rete e nei file
    di E00 (quindi conteggi per classe uguali a quelli di E00). Una violazione -> Failure (nessuna analisi)."""
    if threshold != BD.THRESHOLD:
        fail(f"guardian: the effective threshold {threshold} is not 0.5")
    for n in NETWORKS:
        for p in PATIENCES:
            got = {(u["fold"], u["seed"]) for u in UNITS if u["network"] == n and u["patience"] == p and u["label"] in scores
                   and all(c in scores[u["label"]] for c in u["cells"])}
            if got != {(f, s) for f in FOLDS for s in SEEDS}:
                fail(f"guardian: {n} at patience {p} lacks fold-seed units {sorted({(f, s) for f in FOLDS for s in SEEDS} - got)}")
    for u in UNITS:
        e = evs[u["evaluation"]]["scores"][u["label"]]["re-estimated"]
        m = meta[u["fold"]]
        if e["ids"] != m["ids"] or e["y"].tolist() != m["y"].tolist():
            fail(f"guardian: the E00 file of {u['label']} is not on the test frames of fold {u['fold']}")
        for c, s in cell_scores(u, scores, evs).items():
            if len(s) != len(m["ids"]):
                fail(f"guardian: {u['label']} {c} has {len(s)} scores for {len(m['ids'])} test frames")
    return {"threshold": threshold, "units": len(UNITS), "cells": len(BD.CELLS), "networks": len(NETWORKS)}


def identifiers_of(meta: dict) -> list:
    """I 16 identificativi in ordine (§6.3, PROTOCOL §1: subject_id delle righe dei punteggi), ciascuno nel test di un
    solo fold (altrimenti Failure, come score_analysis.py)."""
    where = {}
    for f, m in meta.items():
        for x in set(m["subject"].tolist()):
            where.setdefault(x, set()).add(f)
    if any(len(v) != 1 for v in where.values()):
        fail("analysis: an identifier spans folds")
    ids = sorted(where)
    if len(ids) != BD.N_IDENTIFIERS:
        fail(f"analysis: {len(ids)} identifiers, the registered group policy has {BD.N_IDENTIFIERS}")
    return ids


def build_units(meta: dict, scores: dict, evs: dict, ids: list, threshold: float) -> dict:
    """Per (patience, fold, seed) l'unità della forma di pad_bn_factorial_definitions: denominatori per identificativo e
    errori per (rete, cella)."""
    out = {}
    for u in UNITS:
        m = meta[u["fold"]]
        key = (u["patience"], u["fold"], u["seed"])
        for c, s in cell_scores(u, scores, evs).items():
            k = BD.identifier_counts(m["y"], s, m["subject"], ids, threshold)
            unit = out.setdefault(key, {"denominators": k["denominators"], "errors": {}})
            unit["errors"][(u["network"], c)] = k["errors"]
    return out


def ordered_units(units: dict, p: int) -> list:
    return [units[(p, f, s)] for f in FOLDS for s in SEEDS if (p, f, s) in units]


def analyse(units: dict, W: np.ndarray) -> dict:
    """§6.1, §6.2 con la nota dell'estensione §5 punto 1, §6.3: effetti per rete e divari, per patience, con gli stessi
    10.000 estratti e gli stessi intervalli in ciascun sottoinsieme (patience 4 «primary», patience 12 «descriptive»)."""
    expected = len(FOLDS) * len(SEEDS)
    eff, gaps = {}, {}
    for p in PATIENCES:
        us = ordered_units(units, p)
        fn = (lambda t, m, us=us: BD.interval(W, us, t, m, expected))
        for n in NETWORKS:
            for m in BD.METRICS:
                for e in BD.EFFECTS:
                    eff[(n, p, m, e)] = fn(BD.effect_terms(n, e), m)
        for k, ref in BD.GAP_PAIRS:
            for m in BD.METRICS:
                for q in BD.CELLS:
                    gaps[(k, ref, p, m, q)] = fn(BD.gap_terms(k, ref, q), m)
                for e in BD.EFFECTS:
                    gaps[(k, ref, p, m, e)] = fn(BD.gap_terms(k, ref, e), m)
    return {"effects": eff, "gaps": gaps}


def unit_labels(p: int) -> list:
    return [f"fold{f}_seed{s}" for f in FOLDS for s in SEEDS]


def effect_rows(eff: dict) -> list:
    rows = []
    for (n, p, m, e), r in eff.items():
        sub = "primary" if p == PRIMARY_PATIENCE else "descriptive"
        reg = "PR #43, NOTE.md §6.1" if n in TRIALS[ARCH]["networks"] else "PR #44, extension note §4"
        for lab, v in zip(unit_labels(p), r["per_unit"]):
            rows.append([n, reg, p, sub, lab, m, e, v, 1, 0, int(v is None), None, None, None, None])
        rows.append([n, reg, p, sub, "mean", m, e, r["estimate"], r["units"], r["missing_units"], r["not_evaluable_units"], r["low"], r["high"], r["valid"],
                     r["invalid"]])
    return [[E.cell(x) for x in row] for row in rows]


def gap_rows(gaps: dict) -> list:
    rows = []
    for (k, ref, p, m, q), r in gaps.items():
        sub = "primary" if p == PRIMARY_PATIENCE else "descriptive"
        reg = "PR #43, NOTE.md §6.2" if k == "ResNet-18" else "PR #44, extension note §5 point 1"
        quantity = f"G({q})" if q in BD.CELLS else f"{q} difference of the gaps"
        for lab, v in zip(unit_labels(p), r["per_unit"]):
            rows.append([k, ref, reg, p, sub, lab, m, quantity, v, 1, 0, int(v is None), None, None, None, None])
        rows.append([k, ref, reg, p, sub, "mean", m, quantity, r["estimate"], r["units"], r["missing_units"], r["not_evaluable_units"], r["low"], r["high"],
                     r["valid"], r["invalid"]])
    return [[E.cell(x) for x in row] for row in rows]


def split_rows(rows: list) -> dict:
    """Le righe (prima colonna: la rete) divise per registrazione: «arch» LivenessNet e ResNet-18, «anet» le tre AttackNet
    (con i loro divari contro LivenessNet, nota dell'estensione §5 punti 1 e 3: nessun file con righe delle due)."""
    return {"arch": [r for r in rows if r[0] in TRIALS[ARCH]["networks"]], "anet": [r for r in rows if r[0] in TRIALS[ANET]["networks"]]}


def montecarlo_rows(eff: dict, scale: dict, k: float) -> list:
    """§6.4 ultima frase, a patience 4: per rete, metrica ed effetto, ogni effetto del test per unità e la media accanto
    a s_MC del dev (in pp) e a |H̄| / 2 del dev, con il rapporto e l'etichetta (pad_bn_factorial_definitions.montecarlo_label)."""
    rows = []
    for n in NETWORKS:
        for m in BD.METRICS:
            for e in BD.EFFECTS:
                r, d = eff[(n, PRIMARY_PATIENCE, m, e)], scale[(n, m, e)]
                s = BD.PP * d["s_mc"]
                for lab, v in zip(unit_labels(PRIMARY_PATIENCE), r["per_unit"]):
                    ratio, within = BD.montecarlo_label(v, s, k)
                    rows.append([n, m, e, lab, 1, v, s, None, ratio, within, MC_TEXT])
                ratio, within = BD.montecarlo_label(r["estimate"], s, k)
                rows.append([n, m, e, "mean", r["units"], r["estimate"], s, BD.PP * d["abs_h_bar_half"], ratio, within, MC_TEXT])
    return [[E.cell(x) for x in row] for row in rows]


def figure_rows(units: dict, epochs: dict) -> list:
    """§6.5: per unità epoca ripristinata, 0,99^(88e), A_u, D_u ed E11 - E00 in ACER (pp) sul test."""
    rows = []
    for u in UNITS:
        x = units[(u["patience"], u["fold"], u["seed"])]
        vals = [BD.unit_values([x], t, "acer")[0] for t in (BD.effect_terms(u["network"], "augmentation"), BD.effect_terms(u["network"], "dropout"),
                                                             ((1, u["network"], "E11"), (-1, u["network"], "E00")))]
        ep = epochs[u["label"]]
        rows.append([E.cell(v) for v in [u["network"], u["patience"], u["fold"], u["seed"], ep["restored_epoch"], ep["ema_coefficient"], *vals]])
    return rows


def one_class_rows(units: dict) -> list:
    """§6.6 («one-class predictions are kept and counted»): per rete x patience x cella, le unità le cui decisioni a 0,5
    sul test sono tutte di una classe (tutte bona fide, tutte attacco), come il conteggio di C5 sul test."""
    rows = []
    for n in NETWORKS:
        for p in PATIENCES:
            for c in BD.CELLS:
                kinds = [BD.one_class(x, n, c) for x in ordered_units(units, p)]
                rows.append([n, str(p), c, str(len(kinds)), str(sum(k is not None for k in kinds)), str(kinds.count("bona fide")),
                             str(kinds.count("attack"))])
    return rows


def unit_metric_rows(units: dict, meta: dict) -> list:
    rows = []
    for u in UNITS:
        x = units[(u["patience"], u["fold"], u["seed"])]
        for c in BD.CELLS:
            e = x["errors"][(u["network"], c)]
            r = BD.rates(e, x["denominators"])
            src = "E00 file" if c == "E00" else (f"equal to {BY_CONSTRUCTION[u['network']][c]} by construction" if c not in u["cells"] else "scored")
            rows.append([E.cell(v) for v in [u["network"], u["patience"], u["fold"], u["seed"], c, src, len(meta[u["fold"]]["ids"]),
                                              D.ids_sha256(meta[u["fold"]]["ids"]), int(x["denominators"]["attack"].sum()),
                                              int(x["denominators"]["bona_fide"].sum()), int(e["attack"].sum()), int(e["bona_fide"].sum()),
                                              r["apcer"], r["bpcer"], r["acer"]]])
    return rows


def count_rows(units: dict, ids: list) -> list:
    rows = []
    for u in UNITS:
        x = units[(u["patience"], u["fold"], u["seed"])]
        for c in BD.CELLS:
            e = x["errors"][(u["network"], c)]
            for i, k in enumerate(ids):
                if x["denominators"]["attack"][i] or x["denominators"]["bona_fide"][i]:
                    rows.append([u["network"], str(u["patience"]), str(u["fold"]), str(u["seed"]), c, k, str(int(x["denominators"]["attack"][i])),
                                 str(int(x["denominators"]["bona_fide"][i])), str(int(e["attack"][i])), str(int(e["bona_fide"][i]))])
    return rows


# ============================================================================ cartella, tentativi, comando

def repo_state(root: Path) -> dict:
    return REPO_STATE(root) if REPO_STATE is not None else SR.repo_state(root)


def previous_attempts(out_root: Path) -> list:
    out = []
    if not out_root.is_dir():
        return out
    for e in sorted(os.listdir(out_root)):
        if not LOOKS_LIKE_EVAL.match(e):
            continue
        m = EVAL_ID_RE.match(e)
        if not m:
            fail(f"output root: the entry {e!r} looks like an evaluation run id without its form: rename or move it")
        try:
            doc = json.loads((out_root / e / STATUS).read_text(encoding="utf-8"))
            st, read = doc.get("status", "unreadable"), doc.get("test_read_started")
        except (OSError, ValueError):
            st, read = "unreadable", None
        # dalla parte sicura conta come lettura del test anche un tentativo illeggibile, uno rimasto RUNNING (un arresto
        # brusco: batteria, chiusura forzata, memoria) e uno con restricted/ non vuota
        rdir = out_root / e / RESTRICTED
        restricted = rdir.is_dir() and any(rdir.iterdir())
        out.append({"run_id": e, "attempt": int(m.group(1)) if m.group(1) else 1, "status": st,
                    "test_read_started": read is not False or st == "RUNNING" or restricted})
    return out


def attempt_rule(out_root: Path, attempt, second_reading: bool = False) -> dict:
    if attempt is None:
        fail("--attempt N is required (1 for the first attempt)")
    prev = previous_attempts(out_root)
    need = max((p["attempt"] for p in prev), default=0) + 1
    if attempt != need:
        fail(f"--attempt {attempt} refused: earlier attempts {', '.join(p['run_id'] + ' ' + p['status'] for p in prev) or 'none'}; "
             f"this attempt must be --attempt {need}")
    read = [p["run_id"] for p in prev if p["test_read_started"]]
    if read and not second_reading:
        fail(f"--attempt {attempt} refused: the earlier attempt {', '.join(read)} started reading the test; a new attempt is a second reading "
             "of the test: pass --second-reading only after the outcome has been reported on the C2 card")
    if second_reading and not read:
        fail("--second-reading refused: no earlier attempt started reading the test")
    return {"attempt": attempt, "previous": prev, "second_reading": bool(second_reading), "earlier_readings": read}


def official_root(a) -> bool:
    out_root, official = NR.folder_arg(a.out_root), ROOT / DEFAULT_OUT_ROOT
    if pg.within(out_root, official) and pg.within(official, out_root):
        if a.unofficial_out_root:
            fail(f"--unofficial-out-root with the official output root {DEFAULT_OUT_ROOT}: refused")
        return True
    if pg.within(out_root, ROOT) or pg.within(ROOT, out_root):
        fail(f"an output root other than {DEFAULT_OUT_ROOT} inside the repository (or containing it) is refused")
    if not a.unofficial_out_root:
        fail(f"--out-root other than {DEFAULT_OUT_ROOT} needs --unofficial-out-root: the evaluation is then recorded as not official")
    return False


def run_dir_problem(run: Path, out_root: Path, inputs: dict) -> str:
    if os.path.lexists(run):
        return f"the evaluation folder {run.name} already exists: every attempt keeps its outcome"
    if out_root.is_symlink():
        return "the output root is a symbolic link"
    for label, p in inputs.items():
        if pg.within(p, run) or (Path(p).is_dir() and pg.within(run, p)):
            return f"{label} {Path(p).name} is inside the evaluation folder, or contains it"
    return mw.output_problem(run, ROOT, pg.BASE_PROTECTED, [ROOT / DEFAULT_OUT_ROOT], [ROOT / x for x in EXTRA_PROTECTED], inputs,
                             [STATUS, LOG], [run / PUBLIC, run / RESTRICTED])


def command_text(a) -> str:
    parts = [a.cmd, "--config", R.path_text(NR.folder_arg(a.config))]
    if a.input_root is not None:
        parts += ["--input-root", R.path_text(Path(a.input_root).resolve())]
    parts += ["--out-root", R.path_text(NR.folder_arg(a.out_root))]
    if a.unofficial_out_root:
        parts.append("--unofficial-out-root")
    if a.attempt is not None:
        parts += ["--attempt", str(a.attempt)]
    if a.second_reading:
        parts.append("--second-reading")
    if a.i_am_authorized:
        parts.append("--i-am-authorized")
    return "python -I -B scripts/pad_bn_factorial_eval.py " + " ".join(shlex.quote(x) for x in parts)


class Loaded:
    """Tutto ciò che check-inputs ed evaluate leggono prima di qualunque frame."""


def load_all(a, base: Path, cfg_p: Path, official: bool, record_required: bool, run: Path = None, earlier: list = (), outside=()) -> Loaded:
    """La sequenza comune a check-inputs ed evaluate (senza TensorFlow, senza frame): configurazione, agganci, guardia
    (prima i soli divieti, poi l'insieme dichiarato), file a monte, codice, run del 2x2 e stati, run genitori, valutazioni
    precedenti e cancello di units.csv, fatti pubblici del 2x2, record della registrazione."""
    L = Loaded()
    if why := F.outside_problem(base, [cfg_p.parent] + list(outside)):
        fail(f"read guard: {why}")
    L.cfg, L.cfg_sha = load_config(cfg_p)
    L.hooks = check_hooks(official or is_official_config(cfg_p))
    # il record prima di ogni altra lettura: evaluate senza record si ferma qui, senza cartella
    L.record = load_record(L.cfg, base, record_required)
    patterns = L.cfg["read_guard"]["name_patterns_before_test"]
    L.e00_files = [x for k in EVALUATIONS for x in eval_files(L.cfg, base, k)[4:]]
    guard_install([r / p for r in {ROOT, base} for p in L.cfg["read_guard"]["forbidden_paths"]], patterns, exempt=L.e00_files)
    exact = [x for t in TRIALS for p in PATIENCES for x in trial_run_files(L.cfg, base, t, p)] + \
        [x for k in EVALUATIONS for x in eval_files(L.cfg, base, k)] + list(earlier) + ([run] if run is not None else [])
    L.exact = exact

    def activate(declared):
        L.allowed = list(declared) + exact
        L.guard = guard_activate(L.cfg, base, L.allowed, patterns, cfg_p, outside, L.e00_files)
    L.up = (UPSTREAM or upstream)(L.cfg, base, activate)
    L.code = check_code(L.cfg)
    L.trial_cfg = check_trial_configs(L.cfg, L.up)
    L.orders = {t: L.trial_cfg[t]["orders"] for t in TRIALS}
    L.runs = {(t, p): load_trial_run(L.cfg, base, t, p, L.code) for t in TRIALS for p in PATIENCES}
    L.states = load_states(L.runs, L.orders)
    L.checkpoints = parent_checkpoints(L.trial_cfg, base, L.states)
    L.evs = {k: load_evaluation(L.cfg, base, k) for k in EVALUATIONS}
    L.e00_checkpoints = e00_checkpoints(L.evs, L.states)
    L.units_gate = reproduce_units(L.evs)
    L.bit_identity = e00_bit_identity(L.runs)
    L.scale = dev_scale(L.runs, L.cfg)
    L.epochs = restored_epochs(L.runs, {t: L.trial_cfg[t]["ema"] for t in TRIALS})
    guard_hits("the inputs")
    return L


def final_checks(L: Loaded, cfg_p: Path, base: Path) -> dict:
    """Prima del test e prima dei risultati: questa configurazione, il codice, il record, i run del 2x2 e le valutazioni
    precedenti con gli stessi SHA-256 dell'inizio; nessuna apertura rifiutata."""
    if sha256_bytes(read_regular(cfg_p, "configuration")) != L.cfg_sha:
        fail("the configuration changed during the evaluation")
    if check_code(L.cfg) != L.code:
        fail("the code changed during the evaluation")
    if L.record is not None and sha256_bytes(read_regular(L.record["path"], "registration record")) != L.record["sha256"]:
        fail("the registration record changed during the evaluation")
    for r in L.runs.values():
        recheck_trial_run(r)
    for ev in L.evs.values():
        recheck_evaluation(ev)
    guard_hits("the re-verification")
    return {"configuration_unchanged": True, "code_unchanged": len(L.code), "trial_runs_unchanged": len(L.runs), "evaluations_unchanged": len(L.evs)}


def control_rows(L: Loaded, extra: dict) -> list:
    rows = [["registration_record", L.record is not None, json.dumps(L.record and L.record["pull_requests"])],
            ["e00_units_reproduced", True, json.dumps(L.units_gate)],
            ["e00_checkpoints_equal_to_the_2x2", True, json.dumps({"units": L.e00_checkpoints})],
            ["e00_statistics_bit_identical_to_the_parents", L.bit_identity["statistics_identical"] == L.bit_identity["units"], json.dumps(L.bit_identity)],
            ["resnet18_copies_identical", True, json.dumps({"units": sum(1 for u in UNITS if u["network"] in BY_CONSTRUCTION)})],
            ["monte_carlo_scale_rows", True, json.dumps({"quantities": len(L.scale)})]]
    for k, v in extra.items():
        rows.append([k, True, json.dumps(v)])
    return [[E.cell(x) for x in r] for r in rows]


# ============================================================================ uscite

def report_md(doc: dict) -> str:
    L = [f"# Evaluation {doc['run_id']} of the three new BN states of the 2x2 on the NUAA test", ""]
    if not doc["official"]:
        L += [f"**Not an official evaluation**: written outside {DEFAULT_OUT_ROOT} with --unofficial-out-root.", ""]
    L += [f"Status: **{doc['status']}**. Primary subset: patience 4, threshold 0.5, twelve fold-seed units per network; patience 12 "
          "descriptive. Values in percentage points; 95% percentile intervals of the valid draws (registered NOTE.md §6.3).", "",
          ]
    # due tabelle separate: LivenessNet e ResNet-18 (PR #43), le tre AttackNet (PR #44; nota dell'estensione §5 punto 3)
    for sec, title, nets in (("arch", "LivenessNet and ResNet-18 (PR #43)", TRIALS[ARCH]["networks"]),
                             ("anet", "the three AttackNets (PR #44)", TRIALS[ANET]["networks"])):
        L += [f"## Effects within a unit, mean over the twelve units, ACER, patience 4: {title}", "",
              "| network | augmentation | dropout | interaction |", "|---|---|---|---|"]
        for n in nets:
            cells = []
            for e in BD.EFFECTS:
                r = doc["registrations"][sec]["effects_acer_patience_4"][n][e]
                cells.append(f"{E.fmt(r['estimate'], 2)} [{E.fmt(r['low'], 2)}, {E.fmt(r['high'], 2)}]")
            L.append(f"| {n} | " + " | ".join(cells) + " |")
        L.append("")
    L += ["No common table of the five networks: every CSV file holds the rows of one registration (_arch, _anet). Patience 12 is "
          "descriptive, with the same draws and intervals. Monte Carlo "
          "comparison: " + MC_TEXT + ".", "",
          f"E00 statistics of the 2x2 bit-identical to the parents in {doc['e00_bit_identity']['statistics_identical']} of "
          f"{doc['e00_bit_identity']['units']} units. Units.csv of the two earlier evaluations reproduced exactly before the test.", "",
          f"Command: `{doc['command']}`", ""]
    return "\n".join(L)


# ============================================================================ comandi

def cmd_check_inputs(a) -> int:
    base, cfg_p = NR.resolve(a)
    L = load_all(a, base, cfg_p, False, False)
    inp = (LOAD_INPUTS or (lambda up, b: PAC.load_inputs(up.cfg_pr, up.pcfg, b)))(L.up, base)
    folds = dev_ids_check(inp, L.states)
    PAC.assert_no_test(inp)
    guard_hits("the end of check-inputs")
    reg = "registration record present and equal to the pinned values" if L.record is not None else \
        f"{REGISTRATION_PENDING}: no registration record (evaluate refuses to start until make_record.py has written it)"
    print(f"CHECK-INPUTS: configuration {L.cfg_sha[:12]}; code pinned ({len(CODE_FILES)} files); hooks "
          f"{'none set' if not L.hooks['set'] and not L.hooks['changed'] else ', '.join(L.hooks['set'] + L.hooks['changed'])}; machine and "
          f"versions equal to the two trials; four 2x2 runs PASS with anchored SHA256SUMS; {sum(len(u['cells']) for u in UNITS)} new states "
          f"and the ResNet-18 copies read; {len(L.checkpoints)} parent checkpoints listed; 120 E00 files anchored and the two units.csv "
          f"reproduced exactly; E00 statistics bit-identical in {L.bit_identity['statistics_identical']} of {L.bit_identity['units']} units; "
          f"dev identifiers equal to the manifests ({folds} folds); {reg}; no frame assembled; TensorFlow {FR.tf_state()}; nothing written")
    print(f"RESULT: PASS (check-inputs{', ' + REGISTRATION_PENDING if L.record is None else ''})")
    return 0


def cmd_evaluate(a) -> int:
    if not a.i_am_authorized:
        fail("evaluate reads the NUAA test of the new states: pass --i-am-authorized (only after this code is published and registered)")
    base, cfg_p = NR.resolve(a)
    official = official_root(a)
    if official and not is_official_config(cfg_p):
        fail(f"the official output root needs the delivered configuration {DEFAULT_CONFIG}")
    if official and a.input_root is not None and Path(a.input_root).resolve() != ROOT.resolve():
        fail("the official output root needs the inputs of the repository: --input-root is refused")
    out_root = NR.folder_arg(a.out_root)
    attempt = attempt_rule(out_root, a.attempt, a.second_reading)
    state = repo_state(ROOT)
    if state["dirty"]:
        fail("the git work tree is not clean: the evaluation needs a committed state")
    rid = f"{(DATE or (lambda: time.strftime('%Y%m%d')))()}-BN2X2EVAL-{state['commit']}" + ("" if a.attempt == 1 else f"-r{a.attempt}")
    if not EVAL_ID_RE.match(rid):
        fail(f"run id {rid} malformed")
    run = out_root / rid
    earlier = [out_root / p["run_id"] / STATUS for p in attempt["previous"]]
    outside = [] if official else [out_root]
    L = load_all(a, base, cfg_p, official, True, run, earlier, outside)
    command = command_text(a)
    if probs := PAC.output_problems(command, FR.Inputs()):
        fail("the recorded command holds text that a publishable output must not hold: " + "; ".join(probs))
    inputs = {"the configuration": cfg_p, **{f"the 2x2 run {r['run_id']}": r["folder"] for r in L.runs.values()},
              **{f"the evaluation {ev['run_id']}": ev["folder"] for ev in L.evs.values()}}
    if msg := run_dir_problem(run, out_root, inputs):
        fail(f"refusing the evaluation folder: {msg}")
    run.mkdir(parents=True)
    # la cartella esiste ora: la guardia la ammette (identità del file)
    L.guard = guard_activate(L.cfg, base, L.allowed + [run], L.cfg["read_guard"]["name_patterns_before_test"], cfg_p, outside, L.e00_files)
    L.allowed = L.allowed + [run]
    scan = FR.Inputs()
    head = {"schema": EVAL_SCHEMA, "run_id": rid, "commit": state["commit"], "dirty": False, "config_sha256": L.cfg_sha, "command": "evaluate",
            "command_line": command, "official": official, "attempt": attempt, "second_reading": attempt["second_reading"], "hooks": L.hooks,
            "registration": L.record["pull_requests"], "registration_record_sha256": L.record["sha256"]}
    cap_h = L.cfg["cap"]["hours"]
    budget = SR.Budget(cap_h * 60)
    SR.signal_handlers(budget)
    started, c0 = now(), PAC.cpu_seconds()
    log, saved_warning = None, warnings.showwarning
    extra = {"machine_rule": L.up.mrule, "threads": {"environment": L.up.env}, "cap_hours": cap_h, "cap_unit": CAP_UNIT, "test_read_started": False,
             "read_guard": L.guard, "e00_bit_identity": L.bit_identity}
    rdir = run / RESTRICTED

    def running(sc) -> None:
        R.write_status(run, {**head, "status": "RUNNING", "passed": False, "started": started, "pid": os.getpid(), **extra,
                             "note": "RUNNING without a live process means a failed evaluation; SIGUSR1 stops it as INCOMPLETE"}, sc)
    try:
        running(scan)
        log = FR.open_log(run)
        warnings.showwarning = PAC.show_warning
        print(f"== evaluation {rid} (attempt {attempt['attempt']}{'' if official else ', NOT OFFICIAL'}): configuration {L.cfg_sha[:12]}, "
              f"cap {cap_h:.2f} {CAP_UNIT}, pid {os.getpid()}", flush=True)
        ctx = Ctx()
        ctx.cfg, ctx.up, ctx.base, ctx.budget, ctx.states, ctx.checkpoints, ctx.evs, ctx.orders = (L.cfg, L.up, base, budget, L.states, L.checkpoints,
                                                                                                   L.evs, L.orders)
        ctx.batch, ctx.sg = FR.SCORE_BATCH, BR.tol(L.up.bn_cfg, "softmax_of_logits_max_abs_diff")
        ctx.pcfg, ctx.folds, ctx.test_per_fold = L.up.pcfg, list(FOLDS), L.up.pcfg["schema_expected"]["test_per_fold"]

        def step(what):
            budget.check(what)
            guard_hits(what)
        ctx.step = step
        inp = (LOAD_INPUTS or (lambda up, b: PAC.load_inputs(up.cfg_pr, up.pcfg, b)))(L.up, base)
        scan = ctx.inp = inp
        extra["dev_folds_checked"] = dev_ids_check(inp, L.states)
        ctx.store = FR.FrameStore(inp, inp.X_extracted, inp.extracted_keys) if LOAD_INPUTS is None else None
        tf = R.tf_module() if SCORE_UNIT is None else None
        if tf is not None:
            extra["threads"] = PAC.set_threads(tf, L.up.cfg_pr)
            extra["threads_rule"] = {t: R.threads_rule(L.up.trials[t], extra["threads"]) for t in TRIALS}
            for t in TRIALS:
                R.require_threads(extra["threads_rule"][t])
            print(f"   {PAC.threads_text(extra['threads'])}", flush=True)
            FR.hide_gpu(tf)
        status, stopped, repro, non_finite, meta, scores = "PASS", None, [], [], None, None
        try:
            repro = reproduce_dev(ctx)
            if any(not r["pass"] for r in repro):
                status = "MISMATCH"
            else:
                if tf is not None:
                    PAC.check_threads(tf, L.up.cfg_pr, "after the dev reproduction")
                step("re-verification before the test")
                extra["checks_before_test"] = final_checks(L, cfg_p, base)
                extra["test_read_started"] = True
                # su disco prima di qualsiasi lettura del test (schema dei fold compreso)
                running(inp)
                rdir.mkdir()
                ctx.rdir = rdir
                guard_hits("the test lists")
                schema = [rel_path(base, L.up.pcfg["schema_run"][k]) for k in ("folder", "config_path") if k in L.up.pcfg["schema_run"]]
                L.guard = guard_activate(L.cfg, base, L.allowed + schema, L.cfg["read_guard"]["name_patterns_after_test"], cfg_p, outside, L.e00_files,
                                         rdir)
                extra["read_guard_after_test_read_started"] = L.guard
                lists = (TEST_LISTS or E.load_test_lists)(ctx)
                meta, scores, non_finite = score_test(ctx, lists)
                if tf is not None:
                    PAC.check_threads(tf, L.up.cfg_pr, "after the test scoring")
                if non_finite:
                    status = "NON_FINITE_TEST"
                step("analysis")
        except SR.CapExceeded as e:
            status = "INCOMPLETE"
            stopped = {"step": e.step, "cause": e.cause, "elapsed_minutes": round(e.minutes, 1)}
            print(f"== {'CAP' if e.cause == 'cap' else 'STOP'}: {e}; no result is computed", flush=True)
        extra["dev_reproduction"] = {"checked": len(repro), "passed": sum(r["pass"] for r in repro),
                                     "failed": [{k: r[k] for k in ("network", "patience", "fold", "seed", "cell", "max_abs_diff", "discordant_05", "ids_equal")}
                                                for r in repro if not r["pass"]]}
        extra["non_finite_test"] = non_finite
        pub_sha = res_sha = None
        if status == "PASS":
            checks = final_checks(L, cfg_p, base)
            E.scan_log(run, log, inp)
            gd = guardian(meta, scores, L.evs, L.cfg["analysis"]["threshold"])
            ids = identifiers_of(meta)
            units = build_units(meta, scores, L.evs, ids, L.cfg["analysis"]["threshold"])
            W = BD.draw_weights(len(ids))
            res = analyse(units, W)
            mw.write_all(rdir, {"identifier_counts.csv": csv_text(COUNT_COLUMNS, count_rows(units, ids))}, newline="")
            res_sha = R.write_restricted_sums(rdir)
            wall, cpu_total, finished = budget.elapsed(), round(PAC.cpu_seconds() - c0, 1), now()
            eff_p4 = {n: {e: {k: res["effects"][(n, PRIMARY_PATIENCE, "acer", e)][k] for k in ("estimate", "low", "high", "valid", "invalid", "units")}
                          for e in BD.EFFECTS} for n in NETWORKS}
            sections = {s: {"registration": REGISTRATION_SUFFIX[s], "effects_acer_patience_4": {n: eff_p4[n] for n in TRIALS[t]["networks"]}}
                        for s, t in (("arch", ARCH), ("anet", ANET))}
            doc = {**head, "status": status, "started": started, "finished": finished, "wall_seconds": round(wall, 1), "process_cpu_seconds": cpu_total,
                   "guardian": gd, "identifiers": len(ids), "draws": {"seed": BD.DRAW_SEED, "size": int(len(W))}, "registrations": sections,
                   "e00_bit_identity": L.bit_identity, "e00_units_reproduced": L.units_gate,
                   "dev_reproduction": {"checked": len(repro), "passed": sum(r["pass"] for r in repro)},
                   "test_frames_per_fold": [len(meta[f]["ids"]) for f in FOLDS], "test_frame_ids_sha256": {str(f): D.ids_sha256(meta[f]["ids"]) for f in FOLDS},
                   "machine": (R.MACHINE or PAC.machine)(), "environment": (R.ENVIRONMENT or FR.environment)(), "machine_rule": L.up.mrule,
                   "threads": extra["threads"], "checks": checks, "code_sha256": L.code, "test_read": TEST_READ}
            tables = {"effects": (EFFECT_COLUMNS, effect_rows(res["effects"])), "gaps": (GAP_COLUMNS, gap_rows(res["gaps"])),
                      "units": (UNIT_COLUMNS, unit_metric_rows(units, meta)),
                      "montecarlo_test": (MC_COLUMNS, montecarlo_rows(res["effects"], L.scale, L.cfg["monte_carlo"]["k_within"])),
                      "figure_data": (FIGURE_COLUMNS, figure_rows(units, L.epochs)),
                      "reproduction": (REPRODUCTION_COLUMNS, [[E.cell(r[k]) for k in REPRODUCTION_COLUMNS] for r in repro]),
                      "one_class": (ONE_CLASS_COLUMNS, one_class_rows(units))}
            texts = {"results.json": PAC.json_text(E.jsonable(doc), "results.json"), "report.md": report_md(doc)}
            for b, (cols, rows) in tables.items():
                for s, part in split_rows(rows).items():
                    texts[f"{b}_{s}.csv"] = csv_text(cols, part)
            texts["controls.csv"] = csv_text(CONTROL_COLUMNS, control_rows(L, {"guardian": gd, "checks_before_results": checks}))
            pub_sha = R.write_public(run, inp, texts)
        else:
            if extra["test_read_started"]:
                res_sha = R.write_restricted_sums(rdir)       # NON_FINITE_TEST e INCOMPLETE dopo la lettura: i punteggi restano
            wall, cpu_total, finished = budget.elapsed(), round(PAC.cpu_seconds() - c0, 1), now()
        print(f"evaluation folder: {run.name}, wall {wall:.0f} s, process CPU {cpu_total:.0f} s")
        sys.stdout.flush()
        log[0].flush()
        if probs := PAC.output_problems((run / LOG).read_text(encoding="utf-8", errors="replace"), inp):
            fail(f"{LOG} holds text that a publishable output must not hold: " + "; ".join(probs))
        print(f"RESULT: {status} (evaluate)")
        warnings.showwarning = saved_warning
        FR.close_log(log)
        log = None
        R.write_status(run, {**head, "status": status, "passed": status == "PASS", "started": started, "finished": finished,
                             "wall_seconds": round(wall, 1), "process_cpu_seconds": cpu_total, **extra, "stopped": stopped,
                             "public_sha256sums_sha256": pub_sha, "restricted_sha256sums_sha256": res_sha, "run_log_sha256": sha256_file(run / LOG)}, scan)
    except BaseException as e:
        warnings.showwarning = saved_warning
        if (run / RESTRICTED).is_dir():
            if extra.get("test_read_started"):
                # dopo la lettura del test i punteggi riservati già scritti restano, con il loro SHA256SUMS (un nuovo tentativo
                # sarebbe una seconda lettura)
                extra["restricted_sha256sums_sha256"] = R.write_restricted_sums(run / RESTRICTED)
            else:
                mw.invalidate(run / RESTRICTED, sorted(os.listdir(run / RESTRICTED)))
        R.fail_cleanup(run, list(PUBLIC_OUTPUTS), log, head, started, budget, c0, extra, e, scan)
        raise
    finally:
        F.GUARD["active"] = False
    return STATUS_CODE[status]


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="The evaluation of the three new BN states of the 2x2 (E10, E01, E11) on the NUAA test")
    ap.add_argument("cmd", choices=["check-inputs", "evaluate"])
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    ap.add_argument("--input-root", default=None)
    ap.add_argument("--out-root", default=DEFAULT_OUT_ROOT)
    ap.add_argument("--unofficial-out-root", action="store_true")
    ap.add_argument("--attempt", type=int, default=None)
    ap.add_argument("--second-reading", action="store_true", help="a new attempt after an attempt that started reading the test: only after "
                                                                  "the outcome has been reported on the C2 card (recorded)")
    ap.add_argument("--i-am-authorized", action="store_true")
    return ap


def main(argv=None) -> int:
    a = build_parser().parse_args(sys.argv[1:] if argv is None else argv)
    try:
        return {"check-inputs": cmd_check_inputs, "evaluate": cmd_evaluate}[a.cmd](a)
    except Failure as e:
        print(f"ERROR: {e}", file=sys.stderr)
        print(f"RESULT: FAIL ({a.cmd})")
        return 1
    except KeyboardInterrupt:
        print(f"RESULT: FAIL ({a.cmd}, interrupted)")
        return 130
    except Exception as e:  # noqa: BLE001
        print(f"ERROR: unexpected error {type(e).__name__}: {e}", file=sys.stderr)
        print(f"RESULT: FAIL ({a.cmd})")
        return 1
    finally:
        F.GUARD["active"] = False


if __name__ == "__main__":
    sys.exit(main())
