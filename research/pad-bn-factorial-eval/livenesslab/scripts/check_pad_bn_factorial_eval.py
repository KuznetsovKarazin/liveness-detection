"""
Test di scripts/pad_bn_factorial_eval.py (valutazione sul test dei tre stati nuovi del 2x2) e di
scripts/pad_bn_factorial_definitions.py, solo su dati sintetici: array artificiali, cartelle temporanee, un modello Keras
minuscolo. Nessun file di results/, data/ o export/ è aperto; nessuna scrittura nel repository.

  A definizioni: pareggio a 0,5 bona fide, classe assente NA (mai zero), estratti non validi contati, s_MC = 0, unità
    mancante, effetti e divari, estratti uguali a quelli dello script registrato e intervalli confrontati con
    score_analysis.bootstrap su una fixture (saltato senza SciPy);
  B configurazione: insieme chiuso e valori fissati (un rifiuto per campo);
  C record della registrazione: assente, malformato, valori diversi dalla configurazione; evaluate senza record non crea
    la cartella; make_record.py su repository git sintetici: merge commit trovato, unione con squash e testa non unita
    rifiutate senza scrivere nulla (saltato senza git);
  D mondo sintetico (cartelle dei quattro run del 2x2, dei run genitori e delle due valutazioni precedenti, scritte dal
    test) e un controllo per ogni condizione d'arresto, costruito perché scatti solo quello, con il suo messaggio;
    evaluate con un valutatore finto: PASS e uscite, MISMATCH, NON_FINITE_TEST, INCOMPLETE, frame del test diversi da E00,
    regola dei tentativi, agganci;
  E guardia delle letture: un file fuori dall'insieme dichiarato rifiutato prima dell'apertura, cartelle vietate, manifest
    di test prima e dopo test_read_started;
  F copie dichiarate confrontate con il sorgente;
  G TensorFlow (saltato senza TensorFlow): score_unit su un modello minuscolo con BN;
  H lanciatore delivery/bn2x2eval/launch.zsh con strumenti finti (saltato senza zsh).

Saltati in modo dichiarato: il file di E00 dichiarato aperto con il nome in altre maiuscole/minuscole quando il file
system della cartella temporanea le distingue (il caso esiste solo dove non le distingue, come APFS predefinito di
macOS); il confronto con score_analysis.bootstrap senza SciPy (lo script registrato la importa); il
controllo che la configurazione consegnata sia quella rigenerata da make_config.py --check quando le cartelle dei run
del repository (results/archbn2x2, results/anetbn2x2, results/archeval, results/aneteval) non ci sono, come in un clone
del pacchetto pubblico; i test G senza TensorFlow; make_record.py senza git; il lanciatore senza zsh.

Non provati qui: in delivery/bn2x2eval/make_config.py gli arresti che richiedono i file reali del repository
(regenerated_sha, che lancia il make_config.py registrato di ciascun 2x2 sui file reali, e doc() intera; gli altri
arresti sono provati su cartelle sintetiche, TestIMakeConfig); i controlli dei file a monte fatti dalle funzioni registrate (pad_arch_run.load_pins,
pad_anet_bn_factorial.load_pins, i load_config dei due 2x2, pad_arch_comparison.load_inputs, pad_arch_eval.load_test_lists),
che hanno le loro suite e qui sono sostituiti dall'aggancio UPSTREAM e dagli altri agganci degli ingressi.

Senza TensorFlow (tools/run_without_tensorflow.py del pacchetto C5) i test G sono saltati con il motivo dichiarato; tutto
il resto gira.

  .venv/bin/python -I -B scripts/check_pad_bn_factorial_eval.py [-v]
"""
import ast
import contextlib
import csv
import hashlib
import importlib.util
import inspect
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
import zlib
from pathlib import Path
from unittest import mock

import numpy as np

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import nuaa_folds_run as FR  # noqa: E402
import pad_anet_eval as V  # noqa: E402
import pad_arch_bn_factorial as F  # noqa: E402
import pad_arch_definitions as D  # noqa: E402
import pad_arch_eval as E  # noqa: E402
import pad_bn_factorial_definitions as BD  # noqa: E402
import pad_bn_factorial_eval as M  # noqa: E402

SCORE_ANALYSIS = ROOT / "delivery" / "pad-arch-score-followup" / "score_analysis.py"
DELIVERED = ROOT / M.DEFAULT_CONFIG
MAKE_RECORD = ROOT / "delivery" / "bn2x2eval" / "make_record.py"
LAUNCH = "delivery/bn2x2eval/launch.zsh"
SKIPS = {"scipy": "SciPy is not installed: the comparison with score_analysis.bootstrap (which imports SciPy) is skipped",
         "tensorflow": "TensorFlow is not installed: the tests of score_unit on a Keras model are skipped",
         "git": "git is not installed: the test of make_record.py on a synthetic repository is skipped",
         "zsh": "zsh is not installed: the test of delivery/bn2x2eval/launch.zsh is skipped",
         "delivered": "the delivered configuration is not present",
         "run folders": "the run folders of the repository are not present: make_config.py --check cannot regenerate the configuration here",
         "case": ("the file system of the temporary folder distinguishes upper and lower case: the test of a declared E00 file opened "
                  "under a name in another case is skipped")}


def has(mod: str) -> bool:
    return importlib.util.find_spec(mod) is not None


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def rng_of(*key) -> np.random.Generator:
    return np.random.default_rng(zlib.crc32("|".join(map(str, key)).encode()))


# ============================================================================ A: definizioni

def unit_from(y, s_by, subject, ids):
    """Un'unità della forma delle definizioni da etichette, soggetti e punteggi per (rete, cella)."""
    u = None
    for k, s in s_by.items():
        c = BD.identifier_counts(y, s, subject, ids)
        if u is None:
            u = {"denominators": c["denominators"], "errors": {}}
        u["errors"][k] = c["errors"]
    return u


class TestADefinitions(unittest.TestCase):
    IDS = [f"g{i:02d}" for i in range(16)]

    def test_tie_at_threshold_is_bona_fide(self):
        y = np.array([1, 0, 1, 0])
        s = np.array([0.5, 0.5, 0.75, 0.25])
        c = BD.identifier_counts(y, s, ["g00"] * 4, self.IDS)
        self.assertEqual(int(c["errors"]["attack"].sum()), 1)          # attacco a 0,5 deciso bona fide: un errore
        self.assertEqual(int(c["errors"]["bona_fide"].sum()), 0)       # bona fide a 0,5: corretto
        self.assertEqual(BD.attack_decisions(s).tolist(), D.attack_decisions(s, 0.5).tolist())

    def test_one_class_absent_gives_na_not_zero(self):
        y = np.array([0, 0, 0])
        u = unit_from(y, {("N", c): np.array([0.1, 0.9, 0.2]) for c in BD.CELLS}, ["g00"] * 3, self.IDS)
        r = BD.rates(u["errors"][("N", "E00")], u["denominators"])
        self.assertIsNone(r["apcer"])
        self.assertIsNone(r["acer"])
        self.assertAlmostEqual(r["bpcer"], 1 / 3)
        self.assertEqual(BD.unit_values([u], BD.effect_terms("N", "augmentation"), "acer"), [None])
        W = BD.draw_weights(16, size=50)
        iv = BD.interval(W, [u], BD.effect_terms("N", "augmentation"), "apcer", 1)
        self.assertIsNone(iv["estimate"])
        self.assertIsNone(iv["low"])
        self.assertEqual((iv["not_evaluable_units"], iv["units"], iv["valid"], iv["invalid"]), (1, 0, 0, 50))
        ib = BD.interval(W, [u], BD.effect_terms("N", "augmentation"), "bpcer", 1)
        self.assertEqual(ib["estimate"], 0.0)

    def test_invalid_draws_counted(self):
        # tutti gli attacchi su g00: un estratto senza g00 non è valido per ACER e APCER, lo è per BPCER
        y = np.array([1, 1, 0, 0, 0, 0])
        subj = ["g00", "g00", "g01", "g02", "g03", "g04"]
        s = {("N", c): rng_of("inv", c).random(6) for c in BD.CELLS}
        u = unit_from(y, s, subj, self.IDS)
        W = BD.draw_weights()
        bad = int((W[:, 0] == 0).sum())
        self.assertGreater(bad, 0)
        t = BD.effect_terms("N", "interaction")
        bf_bad = int((W[:, 1:5].sum(axis=1) == 0).sum())
        union = int(((W[:, 0] == 0) | (W[:, 1:5].sum(axis=1) == 0)).sum())
        self.assertGreater(union, bad)
        for m, want in (("acer", union), ("apcer", bad)):
            r = BD.interval(W, [u], t, m, 1)
            self.assertEqual(r["invalid"], want)
            self.assertEqual(r["valid"], len(W) - want)
        self.assertEqual(BD.interval(W, [u], t, "bpcer", 1)["invalid"], bf_bad)

    def test_s_mc_zero_and_labels(self):
        self.assertEqual(BD.s_mc([0.0, 0.0]), 0.0)
        self.assertAlmostEqual(BD.s_mc([0.02, -0.02]), 0.01)
        self.assertEqual(BD.montecarlo_label(0.0, 0.0), (None, True))
        self.assertEqual(BD.montecarlo_label(0.3, 0.0), (None, None))
        self.assertEqual(BD.montecarlo_label(0.2, 0.1), (2.0, True))
        self.assertEqual(BD.montecarlo_label(-0.3, 0.1)[1], False)
        self.assertEqual(BD.montecarlo_label(None, 0.1), (None, None))
        with self.assertRaises(BD.DefinitionError) as cm:
            BD.s_mc([])
        self.assertIn("s_MC needs at least one unit", str(cm.exception))

    def test_missing_unit_reported(self):
        units = []
        for k in range(3):
            y = np.array([1, 0, 1, 0])
            units.append(unit_from(y, {("N", c): rng_of("mu", k, c).random(4) for c in BD.CELLS}, [f"g{k:02d}"] * 4, self.IDS))
        W = BD.draw_weights(16, size=200)
        r = BD.interval(W, units[:2], BD.effect_terms("N", "augmentation"), "acer", 3)
        self.assertEqual((r["missing_units"], r["units"]), (1, 2))
        self.assertAlmostEqual(r["estimate"], float(np.mean(BD.unit_values(units[:2], BD.effect_terms("N", "augmentation"), "acer"))))
        with self.assertRaises(BD.DefinitionError):
            BD.interval(W, units, BD.effect_terms("N", "augmentation"), "acer", 2)

    def test_effects_and_gaps_by_hand(self):
        y = np.array([1, 1, 0, 0])
        subj = ["g00"] * 4
        s = {("A", "E00"): [0.9, 0.9, 0.1, 0.1], ("A", "E10"): [0.1, 0.9, 0.1, 0.1], ("A", "E01"): [0.9, 0.9, 0.9, 0.1],
             ("A", "E11"): [0.1, 0.1, 0.9, 0.9], ("B", "E00"): [0.9, 0.9, 0.1, 0.1], ("B", "E10"): [0.9, 0.9, 0.1, 0.1],
             ("B", "E01"): [0.9, 0.9, 0.1, 0.1], ("B", "E11"): [0.9, 0.9, 0.1, 0.1]}
        u = unit_from(y, {k: np.array(v) for k, v in s.items()}, subj, self.IDS)
        # ACER di A: E00 0, E10 0,25, E01 0,25, E11 1
        v = {e: BD.unit_values([u], BD.effect_terms("A", e), "acer")[0] for e in BD.EFFECTS}
        self.assertAlmostEqual(v["augmentation"], 25.0)
        self.assertAlmostEqual(v["dropout"], 25.0)
        self.assertAlmostEqual(v["interaction"], 100 - 25 - 25 + 0)
        for e in BD.EFFECTS:
            g = BD.unit_values([u], BD.gap_terms("B", "A", e), "acer")[0]
            self.assertAlmostEqual(g, BD.unit_values([u], BD.effect_terms("B", e), "acer")[0] - v[e])
        self.assertAlmostEqual(BD.unit_values([u], BD.gap_terms("A", "B", "E11"), "acer")[0], 100.0)
        with self.assertRaises(BD.DefinitionError):
            BD.gap_terms("A", "A", "E00")

    def test_effects_with_distinct_values(self):
        # A, D, I tutti diversi e E00 non nullo: segni, ordine e termini delle combinazioni
        y = np.array([1, 1, 1, 1, 0, 0, 0, 0])
        acer = {"E00": [0.9, 0.9, 0.9, 0.1, 0.1, 0.1, 0.1, 0.1], "E10": [0.9, 0.9, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1],
                "E01": [0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1], "E11": [0.1, 0.1, 0.1, 0.1, 0.9, 0.9, 0.9, 0.9]}
        u = unit_from(y, {("N", c): np.array(v) for c, v in acer.items()}, ["g00"] * 8, self.IDS)
        m = {c: BD.rates(u["errors"][("N", c)], u["denominators"])["acer"] * 100 for c in BD.CELLS}
        self.assertEqual((m["E00"], m["E10"], m["E01"], m["E11"]), (12.5, 25.0, 50.0, 100.0))
        v = {e: BD.unit_values([u], BD.effect_terms("N", e), "acer")[0] for e in BD.EFFECTS}
        self.assertAlmostEqual(v["augmentation"], 12.5)
        self.assertAlmostEqual(v["dropout"], 37.5)
        self.assertAlmostEqual(v["interaction"], 100.0 - 25.0 - 50.0 + 12.5)

    def test_attack_errors_are_the_attacks_decided_bona_fide(self):
        y = np.array([1, 1, 1, 0])
        c = BD.identifier_counts(y, [0.5, 0.75, 0.9, 0.2], ["g00"] * 4, self.IDS)
        self.assertEqual((int(c["errors"]["attack"].sum()), int(c["errors"]["bona_fide"].sum())), (1, 0))

    def test_not_evaluable_unit_left_out_of_the_draws(self):
        only_bf = unit_from(np.array([0, 0]), {("N", c): np.array([0.1, 0.9]) for c in BD.CELLS}, ["g00"] * 2, self.IDS)
        both = unit_from(np.array([1, 0, 1, 0]), {("N", c): rng_of("ne", c).random(4) for c in BD.CELLS}, ["g01", "g01", "g02", "g02"], self.IDS)
        r = BD.interval(BD.draw_weights(16, size=200), [only_bf, both], BD.effect_terms("N", "augmentation"), "apcer", 2)
        self.assertEqual((r["units"], r["not_evaluable_units"]), (1, 1))
        self.assertGreater(r["valid"], 0)

    def test_counts_refuse_bad_inputs(self):
        cases = [(([1, 0], [0.4], ["g00", "g00"]), "three lists of the same length"), (([2], [0.4], ["g00"]), "labels must be 0"),
                 (([1], [np.nan], ["g00"]), "scores must be finite"), (([1], [1.5], ["g00"]), "scores must be finite"),
                 (([1], [0.4], ["x"]), "outside the declared identifiers")]
        for args, needle in cases:
            with self.subTest(needle=needle):
                with self.assertRaises(BD.DefinitionError) as cm:
                    BD.identifier_counts(*args, self.IDS)
                self.assertIn(needle, str(cm.exception))
        with self.assertRaises(BD.DefinitionError) as cm:
            BD.identifier_counts([1], [0.4], ["g00"], list(reversed(self.IDS)))
        self.assertIn("distinct and in sorted order", str(cm.exception))

    def test_unit_shape_refusals(self):
        y = np.array([1, 0])
        u = unit_from(y, {("N", c): np.array([0.9, 0.1]) for c in BD.CELLS}, ["g00", "g00"], self.IDS)
        t = BD.effect_terms("N", "augmentation")
        W = np.ones((1, 16))

        def bad(fn, needle):
            with self.assertRaises(BD.DefinitionError) as cm:
                fn()
            self.assertIn(needle, str(cm.exception))
        bad(lambda: BD.effect_terms("N", "other"), "unknown effect")
        bad(lambda: BD.unit_draws(W, u, t, "eer"), "unknown metric")
        bad(lambda: BD.unit_draws(W, {"denominators": {"attack": u["denominators"]["attack"]}, "errors": u["errors"]}, t, "acer"),
            "the denominators of both classes")
        bad(lambda: BD.unit_draws(W, {"denominators": {"attack": np.zeros(16), "bona_fide": np.zeros(15)}, "errors": u["errors"]}, t, "acer"),
            "denominators of different lengths")
        bad(lambda: BD.unit_draws(W, {**u, "errors": {}}, t, "acer"), "a unit has no counts for N E10")
        short = {**u, "errors": {**u["errors"], ("N", "E10"): {"attack": np.zeros(15, int), "bona_fide": np.zeros(15, int)}}}
        bad(lambda: BD.unit_draws(W, short, t, "acer"), "counts of a different length")
        more = {**u, "errors": {**u["errors"], ("N", "E10"): {"attack": u["denominators"]["attack"] + 1, "bona_fide": u["errors"][("N", "E10")]["bona_fide"]}}}
        bad(lambda: BD.unit_draws(W, more, t, "acer"), "more errors than frames for an identifier")
        bad(lambda: BD.interval(W, [u, u], t, "acer", 1), "more units than expected")

    def test_one_class_counts(self):
        y = np.array([1, 1, 0, 0])
        s = {("N", "E00"): np.array([0.1, 0.2, 0.3, 0.5]), ("N", "E10"): np.array([0.9, 0.8, 0.7, 0.6]), ("N", "E01"): np.array([0.9, 0.1, 0.1, 0.1]),
             ("N", "E11"): np.array([0.5, 0.5, 0.5, 0.5])}
        u = unit_from(y, s, ["g00"] * 4, self.IDS)
        self.assertEqual([BD.one_class(u, "N", c) for c in BD.CELLS], ["bona fide", "attack", None, "bona fide"])

    def test_draws_are_the_first_multinomial_of_the_registered_generator(self):
        W = BD.draw_weights()
        rng = np.random.default_rng(20261122)
        self.assertTrue(np.array_equal(W, rng.multinomial(16, np.full(16, 1 / 16), size=10000)))
        self.assertTrue(np.all(W.sum(axis=1) == 16))
        lo, hi = BD.percentile_interval([1.0, 2.0, 3.0])
        self.assertEqual((lo, hi), tuple(float(x) for x in np.quantile([1.0, 2.0, 3.0], [0.025, 0.975])))
        self.assertIsNone(BD.percentile_interval([1.0]))

    def test_draws_and_interval_equal_to_score_analysis_bootstrap(self):
        if not has("scipy") or not SCORE_ANALYSIS.is_file():
            self.skipTest(SKIPS["scipy"])
        spec = importlib.util.spec_from_file_location("score_analysis_registered", SCORE_ANALYSIS)
        sa = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sa)
        # fixture: 16 identificativi, quattro per fold; in ogni fold un identificativo con i soli bona fide (estratti non validi)
        ids = [f"h{i:02d}" for i in range(16)]
        folds = [i // 4 + 1 for i in range(16)]
        counts = np.zeros((16, 4, 3, 2), int)
        numer = np.zeros((16, 4, 3, 2), int)
        units = []
        r = rng_of("sa")
        for f in range(1, 5):
            for j, seed in enumerate((42, 43, 44)):
                y, subj, s00, s10 = [], [], [], []
                for i in range(16):
                    if folds[i] != f:
                        continue
                    na = 0 if i % 4 == 0 else int(r.integers(1, 6))
                    nb = int(r.integers(1, 6))
                    for lab, n in ((1, na), (0, nb)):
                        y += [lab] * n
                        subj += [ids[i]] * n
                        s00 += list(r.random(n))
                        s10 += list(r.random(n))
                y, s00, s10 = np.array(y), np.array(s00), np.array(s10)
                u = unit_from(y, {("N", "E00"): s00, ("N", "E10"): s10}, subj, ids)
                units.append(u)
                for i in range(16):
                    counts[i, f - 1, j] = [u["denominators"]["attack"][i], u["denominators"]["bona_fide"][i]]
                    numer[i, f - 1, j] = [u["errors"][("N", "E10")]["attack"][i] - u["errors"][("N", "E00")]["attack"][i],
                                          u["errors"][("N", "E10")]["bona_fide"][i] - u["errors"][("N", "E00")]["bona_fide"][i]]
        keep = np.ones((4, 3), bool)
        got = sa.bootstrap(counts, numer, folds, keep)["pooled"]
        mine = BD.interval(BD.draw_weights(), units, BD.effect_terms("N", "augmentation"), "acer", 12)
        self.assertEqual((mine["valid"], mine["invalid"]), (got["valid"], got["invalid"]))
        self.assertGreater(mine["invalid"], 0)
        self.assertAlmostEqual(mine["estimate"], got["estimate_pp"], places=9)
        self.assertAlmostEqual(mine["low"], got["percentile_95_pp"][0], places=9)
        self.assertAlmostEqual(mine["high"], got["percentile_95_pp"][1], places=9)


# ============================================================================ mondo sintetico

class World:
    """Le cartelle che evaluate legge, scritte in una cartella temporanea: i quattro run completi del 2x2 (status.json,
    public/, restricted/ con statistiche e punteggi del dev per cella), i run genitori (status.json e SHA256SUMS con i
    checkpoint), le due valutazioni precedenti (120 file di E00 e i loro units.csv), la configurazione (la configurazione
    consegnata come modello, con i valori del mondo) e il record della registrazione."""

    ORDERS = ("bn_a", "bn_b")
    DATE = "20991231"

    def __init__(self):
        self.dir = Path(tempfile.mkdtemp(prefix="bn2x2eval-world-"))
        self.base, self.tmp, self.out = self.dir / "in", self.dir / "tmp", self.dir / "out"
        for p in (self.base, self.tmp):
            p.mkdir()
        self.ids = {f: [f"s{f}{c}" for c in "abcd"] for f in M.FOLDS}
        self.test = {}
        self.dev = {}
        for f in M.FOLDS:
            keys, y, sub = [], [], []
            for i, g in enumerate(self.ids[f]):
                for lab in (1, 0):
                    keys.append(f"t{f}_{g}_{lab}")
                    y.append(lab)
                    sub.append(g)
            o = np.argsort(keys)
            self.test[f] = {"keys": [keys[i] for i in o], "y": np.array([y[i] for i in o]), "s": np.array([sub[i] for i in o]),
                            "X": np.zeros((len(keys), 2, 2, 1), np.uint8)}
            dk = [f"d{f}_{i}" for i in range(6)]
            self.dev[f] = {"keys": dk, "y": np.array([i % 2 for i in range(6)]), "X": np.zeros((6, 2, 2, 1), np.uint8)}
        self.write_all()

    # ---------------------------------------------------------------- valori
    def weights(self, u) -> str:
        return sha(f"checkpoint {u['label']}".encode())

    def score(self, role, u, cell, i, n) -> float:
        return float(rng_of(role, u["label"], cell).random(n)[i])

    def scores(self, role, u, cell, n) -> np.ndarray:
        return rng_of(role, u["label"], cell).random(n)

    def stats(self, u, cell):
        r = rng_of("bn", u["label"], "E00" if cell in ("E00", "E01") and u["network"] == "ResNet-18" else
                   ("E10" if cell == "E11" and u["network"] == "ResNet-18" else cell))
        return {n: {"installed_moving_mean_float32": [float(x) for x in r.random(3).astype(np.float32)],
                    "installed_moving_variance_float32": [float(x) for x in (r.random(3) + 0.5).astype(np.float32)]} for n in self.ORDERS}

    # ---------------------------------------------------------------- scrittura
    def put(self, rel: str, data) -> Path:
        p = self.base / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data if isinstance(data, bytes) else data.encode("utf-8"))
        return p

    def sums_of(self, folder: Path) -> str:
        names = sorted(n for n in os.listdir(folder) if n != "SHA256SUMS")
        text = "".join(f"{sha((folder / n).read_bytes())}  {n}\n" for n in names)
        (folder / "SHA256SUMS").write_text(text, encoding="utf-8")
        return sha(text.encode())

    RUN_IDS = {M.ARCH: {4: "20261127-ARCHBN2X2-p4-24-c9f9d70", 12: "20261128-ARCHBN2X2-p12-24-19bcaef"},
               M.ANET: {4: "20261128-ANETBN2X2-p4-36-1ad187d", 12: "20261129-ANETBN2X2-p12-36-25abf8f"}}

    def trial_folder(self, t, p) -> str:
        return f"results/{t}/{self.RUN_IDS[t][p]}"

    def write_trial(self, t, p):
        folder = self.trial_folder(t, p)
        units = [u for u in M.UNITS if u["trial"] == t and u["patience"] == p]
        controls, cells, mc = [], [], []
        for u in units:
            run = u["run"]
            d = {"statistics": {"identical": True, "max_abs_diff": 0.0, "outside": 0}, "stored_statistics_identical": True,
                 "dev": {"identical": True, "max_abs_diff": 0.0}, "pass": True}
            controls.append([run, u["network"], str(u["fold"]), str(u["seed"]), "E00", "1", json.dumps(d)])
            e = 1 + (u["fold"] + u["seed"]) % 5
            cells.append([run, u["network"], str(u["fold"]), str(u["seed"]), "E00", "all", repr(e), repr(0.99 ** (88 * e))])
            for c in (BD.CELLS if u["network"] in M.BY_CONSTRUCTION else BD.NEW_CELLS):
                self.put(f"{folder}/restricted/{u['label']}_{c}_all_bn.json",
                         json.dumps({"unit": u["label"], "cell": c, "views": "all", "weights_sha256": self.weights(u), "layers": self.stats(u, c)}))
                s = self.scores("dev", u, "E00" if (u["network"] == "ResNet-18" and c in ("E00", "E01")) else
                                ("E10" if u["network"] == "ResNet-18" and c == "E11" else c), 6)
                rows = [[u["network"], str(u["fold"]), str(u["seed"]), c, "all", "dev", k, str(int(self.dev[u["fold"]]["y"][i])), repr(float(s[i])),
                         "0.0", "0.0", "1" if s[i] > 0.5 else "0", self.weights(u)] for i, k in enumerate(self.dev[u["fold"]]["keys"])]
                self.put(f"{folder}/restricted/{u['label']}_{c}_all_dev.csv", FR.csv_text(M.DEV_COLUMNS, rows))
        if p == M.PRIMARY_PATIENCE:
            for n in M.TRIALS[t]["networks"]:
                for m in BD.METRICS:
                    for e in BD.EFFECTS:
                        us = [u for u in units if u["network"] == n]
                        hs = [0.0 if (n == "ResNet-18" and e != "augmentation") else float(rng_of("h", u["label"], m, e).integers(-2, 3)) / 400 for u in us]
                        s = BD.s_mc(hs)
                        for u, h in zip(us, hs):
                            mc.append([u["run"], n, f"{m}_05", e, u["label"], "1", "0.0", repr(h), "NA", repr(s), "NA", "NA"])
                        mc.append([us[0]["run"], n, f"{m}_05", e, "mean", str(len(us)), "0.0", repr(sum(hs) / len(hs)), repr(abs(sum(hs) / len(hs)) / 2),
                                   repr(s), "NA", "NA"])
        self.put(f"{folder}/public/controls.csv", FR.csv_text(F.CONTROL_COLUMNS, controls))
        self.put(f"{folder}/public/cells.csv", FR.csv_text(("run", "network", "fold", "seed", "cell", "views", "restored_epoch", "ema_coefficient"), cells))
        self.put(f"{folder}/public/montecarlo.csv", FR.csv_text(F.MC_COLUMNS, mc))
        code = {"scripts/pad_arch_bn_factorial.py": sha((ROOT / "scripts/pad_arch_bn_factorial.py").read_bytes())}
        if t == M.ANET:
            code["scripts/pad_anet_bn_factorial.py"] = sha((ROOT / "scripts/pad_anet_bn_factorial.py").read_bytes())
        self.put(f"{folder}/public/summary.json", json.dumps({"code_sha256": code}))

    def seal_trial(self, t, p, cfg_sha, status_over=None):
        folder = self.trial_folder(t, p)
        pub, res = self.sums_of(self.base / folder / "public"), self.sums_of(self.base / folder / "restricted")
        st = {"status": "PASS", "passed": True, "run_id": Path(folder).name, "official": True, "attempt": {"attempt": 1, "previous": []}, "dirty": False,
              "stopped": None, "config_sha256": cfg_sha, "complete_units": [u["label"] for u in M.UNITS if u["trial"] == t and u["patience"] == p],
              "public_sha256sums_sha256": pub, "restricted_sha256sums_sha256": res, **(status_over or {})}
        self.put(f"{folder}/status.json", json.dumps(st))

    def write_parents(self):
        self.parents = {M.ARCH: {}, M.ANET: {}}
        for u in M.UNITS:
            folder = f"results/parents/{u['run']}"
            self.put(f"{folder}/restricted/{u['name']}.keras", f"checkpoint {u['label']}".encode())
        for (t, run) in {(u["trial"], u["run"]) for u in M.UNITS}:
            folder = f"results/parents/{run}"
            res = self.sums_of(self.base / folder / "restricted")
            st = self.put(f"{folder}/status.json", json.dumps({"run": run}))
            self.parents[t][run] = {"folder": folder, "run_id": run, "status_sha256": sha(st.read_bytes()), "restricted_sha256sums_sha256": res}

    def e00_rows(self, u):
        f = u["fold"]
        rows = []
        run_field = u["run"]
        for st in D.BN_STATES:
            s = self.scores(f"test-{st}", u, "E00", 8)
            thr = 0.375
            for i, k in enumerate(self.test[f]["keys"]):
                rows.append([run_field, u["network"], str(f), str(u["seed"]), str(u["patience"]), st, "test", k, str(self.test[f]["s"][i]), "1",
                             str(int(self.test[f]["y"][i])), repr(float(s[i])), "0.0", "0.0", "1" if s[i] > 0.5 else "0", repr(thr),
                             "1" if s[i] > thr else "0", "f" * 64, self.weights(u)])
        return FR.csv_text(E.TEST_SCORE_COLUMNS, rows)

    def write_evaluations(self):
        self.evals = {}
        for k in M.EVALUATIONS:
            folder = f"results/{k}/{M.EVALUATIONS[k]['run_id']}"
            for u in [u for u in M.UNITS if u["evaluation"] == k]:
                self.put(f"{folder}/restricted/{u['e00_file']}", self.e00_rows(u))
        L = {k: {"scores": {}} for k in M.EVALUATIONS}
        for k in M.EVALUATIONS:
            folder = self.base / f"results/{k}/{M.EVALUATIONS[k]['run_id']}"
            for u in [u for u in M.UNITS if u["evaluation"] == k]:
                L[k]["scores"][u["label"]] = M.load_e00_file((folder / "restricted" / u["e00_file"]).read_bytes(), u["e00_file"], u, u["run"])
        c2 = M.c2_dict(L["archeval"])
        units = {"archeval": M.archeval_units_text(c2), "aneteval": M.aneteval_units_text(c2, L["aneteval"]["scores"])}
        for k in M.EVALUATIONS:
            folder = f"results/{k}/{M.EVALUATIONS[k]['run_id']}"
            self.put(f"{folder}/public/units.csv", units[k])

    def seal_evaluation(self, k, status_over=None):
        folder = f"results/{k}/{M.EVALUATIONS[k]['run_id']}"
        pub, res = self.sums_of(self.base / folder / "public"), self.sums_of(self.base / folder / "restricted")
        st = self.put(f"{folder}/status.json", json.dumps({"status": "PASS", "run_id": M.EVALUATIONS[k]["run_id"], "public_sha256sums_sha256": pub,
                                                           "restricted_sha256sums_sha256": res, **(status_over or {})}))
        self.evals[k] = {"run_id": M.EVALUATIONS[k]["run_id"], "folder": folder, "status_sha256": sha(st.read_bytes()), "public_sha256sums_sha256": pub,
                         "restricted_sha256sums_sha256": res, "units_sha256": sha((self.base / folder / "public" / "units.csv").read_bytes())}

    def write_all(self):
        self.write_parents()
        for t in M.TRIALS:
            for p in M.PATIENCES:
                self.write_trial(t, p)
        self.write_evaluations()
        self.trial_cfg_sha = {t: sha(f"trial configuration {t}".encode()) for t in M.TRIALS}
        self.reseal()

    def reseal(self, trial_status=None, eval_status=None):
        """SHA256SUMS, status.json e configurazione ricalcolati dai file di adesso (un file cambiato resta coerente con la
        sua catena di SHA-256: scatta il controllo di contenuto, non quello d'impronta)."""
        for t in M.TRIALS:
            self.put(f"cfg/{t}.json", f"trial configuration {t}")
            for p in M.PATIENCES:
                self.seal_trial(t, p, self.trial_cfg_sha[t], (trial_status or {}).get((t, p)))
        for k in M.EVALUATIONS:
            self.seal_evaluation(k, (eval_status or {}).get(k))
        self.write_config()

    def config_doc(self) -> dict:
        d = json.loads(DELIVERED.read_text(encoding="utf-8"))
        d["code"] = {f: sha((ROOT / f).read_bytes()) for f in M.CODE_FILES}
        d["test_read"] = M.TEST_READ
        d["trials"] = {}
        for t in M.TRIALS:
            runs = {}
            for p in M.PATIENCES:
                folder = self.trial_folder(t, p)
                st = json.loads((self.base / folder / "status.json").read_bytes())
                runs[str(p)] = {"run_id": Path(folder).name, "folder": folder, "status_sha256": sha((self.base / folder / "status.json").read_bytes()),
                                "config_sha256": self.trial_cfg_sha[t], "public_sha256sums_sha256": st["public_sha256sums_sha256"],
                                "restricted_sha256sums_sha256": st["restricted_sha256sums_sha256"]}
            d["trials"][t] = {"configuration": {"path": f"cfg/{t}.json", "sha256": sha(f"trial configuration {t}".encode())}, "runs": runs}
        d["evaluations"] = self.evals
        return d

    def write_config(self, d=None):
        self.cfg_p = self.put("delivery/bn2x2eval/pad_bn_factorial_eval.json", json.dumps(d or self.config_doc(), indent=1))
        self.cfg = json.loads(self.cfg_p.read_text())

    def write_record(self, over=None):
        rec = {"schema": M.RECORD_SCHEMA, "branch": self.cfg["registration"]["branch"],
               "pull_requests": {k: {"merged_commit": ("a" if k == "43" else "c") * 40, "head_commit": e["head_commit"],
                                     "configuration_sha256": e["configuration_sha256"], "trial": e["trial"], "files": e["files"]}
                                 for k, e in self.cfg["registration"]["pull_requests"].items()}}
        rec = json.loads(json.dumps(rec))                 # nessun oggetto condiviso con la configurazione
        if over:
            over(rec)
        return self.put(self.cfg["registration"]["record"], json.dumps(rec))

    # ---------------------------------------------------------------- finti
    def upstream(self, cfg, base, activate):
        up = M.Upstream()
        tol = {"dev_probability_max_abs_diff": 1e-5, "dev_decisions_discordant": 0}
        up.cfgs = {t: {"threshold": 0.5, "tolerances": tol, "estimator": {"batch": 16, "orders": {n: list(self.ORDERS) for n in M.TRIALS[t]["networks"]}},
                       "parent_runs": self.parents[t], "ema": {"momentum": 0.99, "updates_per_epoch": 88}} for t in M.TRIALS}
        activate([self.base / "results" / "parents"])
        up.cfg_pr, up.cfg_c5 = {}, {}
        up.pcfg = {"schema_expected": {"test_per_fold": [8] * 4}, "schema_run": {"folder": "results/schema"}}
        up.bn_cfg = {"tolerances": {"softmax_of_logits_max_abs_diff": {"value": 1e-4}}}
        up.env, up.mrule = {t: {} for t in M.TRIALS}, {t: {"equal": True} for t in M.TRIALS}
        up.trials = {t: {} for t in M.TRIALS}
        return up

    def inputs(self, up, base):
        inp = FR.Inputs()
        # le righe ufficiali finte: i soggetti e le impronte che le uscite pubblicabili non devono contenere
        inp.official = {k: {"subject": str(s), "sha256": sha(k.encode())} for f in M.FOLDS for k, s in zip(self.test[f]["keys"], self.test[f]["s"])}
        inp.assembled = []
        return inp

    def fake_score(self, dev_over=None, test_over=None, calls=None):
        def score(ctx, u, cells, X, what):
            role = "dev" if what.endswith(" dev") else "test"
            if calls is not None:
                calls.append((role, u["label"]))
            n = len(X)
            out = {}
            for c in cells:
                p = self.scores(role, u, c, n) if role == "dev" else self.scores("new-test", u, c, n)
                over = (dev_over if role == "dev" else test_over) or {}
                if (u["label"], c) in over:
                    p = over[(u["label"], c)](p.copy())
                out[c] = {"p": p, "z": np.zeros((n, 2)), "softmax_gap": 0.0, "non_finite": int(np.sum(~np.isfinite(p)))}
            return out
        return score

    def hooks(self, **kw):
        h = {"REPO_STATE": lambda root: {"commit": "abc1234", "dirty": False}, "UPSTREAM": self.upstream, "LOAD_INPUTS": self.inputs,
             "DEV_FRAMES": lambda ctx, f: self.dev[f], "TEST_LISTS": lambda ctx: {f: [{"key": k} for k in self.test[f]["keys"]] for f in M.FOLDS},
             "DEV_ROWS": lambda inp, f: [{"key": k, "label": str(int(y))} for k, y in zip(self.dev[f]["keys"], self.dev[f]["y"])],
             "TEST_FRAMES": lambda ctx, f, rows: self.test[f], "SCORE_UNIT": self.fake_score(), "DATE": lambda: self.DATE}
        h.update(kw)
        return h

    def argv(self, cmd="evaluate", attempt=1, extra=()):
        a = [cmd, "--config", str(self.cfg_p), "--input-root", str(self.base)]
        if cmd == "evaluate":
            a += ["--out-root", str(self.out), "--unofficial-out-root", "--attempt", str(attempt), "--i-am-authorized"]
        return a + list(extra)

    def close(self):
        shutil.rmtree(self.dir, True)


@contextlib.contextmanager
def patched(w: World, **kw):
    """Gli agganci del mondo impostati su pad_bn_factorial_eval e la cartella temporanea del mondo come TMPDIR."""
    with contextlib.ExitStack() as st:
        for k, v in w.hooks(**kw).items():
            st.enter_context(mock.patch.object(M, k, v))
        st.enter_context(mock.patch.object(tempfile, "tempdir", str(w.tmp)))
        try:
            yield
        finally:
            F.GUARD["active"] = False


def run_main(argv) -> tuple:
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = M.main(argv)
    return rc, out.getvalue() + err.getvalue()


WORLD = None


def world() -> World:
    global WORLD
    if WORLD is None:
        if not DELIVERED.is_file():
            raise unittest.SkipTest(SKIPS["delivered"])
        WORLD = World()
    return WORLD


def fresh_world(test) -> World:
    if not DELIVERED.is_file():
        test.skipTest(SKIPS["delivered"])
    w = World()
    test.addCleanup(w.close)
    return w


# ============================================================================ B: configurazione

class TestBConfig(unittest.TestCase):
    def setUp(self):
        self.w = world()
        self.doc = self.w.config_doc()

    def refused(self, change, needle):
        d = json.loads(json.dumps(self.doc))
        change(d)
        p = self.w.tmp / "cfg.json"
        p.write_text(json.dumps(d))
        with self.assertRaises(FR.Failure) as cm:
            M.load_config(p)
        self.assertIn(needle, str(cm.exception))

    def test_world_configuration_loads(self):
        cfg, _ = M.load_config(self.w.cfg_p)
        self.assertEqual(cfg["analysis"]["threshold"], 0.5)

    def test_refusals(self):
        cases = [(lambda d: d.pop("cap"), "needs exactly"), (lambda d: d.update(extra=1), "needs exactly"),
                 (lambda d: d.update(schema="x"), "schema must be"),
                 (lambda d: d.update(test_read="x"), "test_read must state exactly"),
                 (lambda d: d.update(after_stop="no resume"), "after_stop must state"),
                 (lambda d: d["analysis"].update(threshold=0.4), "analysis must fix threshold 0.5"),
                 (lambda d: d["analysis"]["draws"].update(seed=1), "registered draws"),
                 (lambda d: d["tolerances"].update(dev_probability_max_abs_diff=1e-4), "registered S9"),
                 (lambda d: d["monte_carlo"].update(k_within=3.0), "monte_carlo must use"),
                 (lambda d: d["cap"].update(hours=0), "cap.hours"),
                 (lambda d: d["read_guard"].update(name_patterns_before_test=[]), "read_guard must"),
                 (lambda d: d["outputs"].update(public=["results.json"]), "outputs differ"),
                 (lambda d: d["code"].pop("scripts/path_guard.py"), "code must pin exactly"),
                 (lambda d: d["evaluations"]["archeval"].update(run_id="x"), "evaluations.archeval must name"),
                 (lambda d: d["trials"]["archbn2x2"]["runs"]["4"].update(run_id="20261127-ARCHBN2X2-p4-24-c9f9d70-r2"), "first attempt of scope"),
                 (lambda d: d["trials"]["archbn2x2"]["runs"]["12"].update(config_sha256="0" * 64), "patience-12 run must"),
                 (lambda d: d["registration"]["pull_requests"].pop("44"), "registration.pull_requests needs"),
                 (lambda d: d["registration"]["pull_requests"]["43"]["trial"].update(status="FAIL"), "must be a PASS"),
                 (lambda d: d["choices_of_the_author"].update(cap="the cap"), "choice of the author")]
        # ogni altro controllo di load_config, uno per riga, con il suo messaggio
        R43 = ("registration", "pull_requests", "43")
        T4 = ("trials", "archbn2x2", "runs", "4")

        def at(d, path):
            for k in path:
                d = d[k]
            return d

        def setk(path, k, v):
            return lambda d: at(d, path).__setitem__(k, v)

        def popk(path, k):
            return lambda d: at(d, path).pop(k)
        cases += [(setk((), k, " "), f"configuration: {k} must be a non-empty text")
                  for k in ("task", "authorisation", "operations", "attempt_rule", "dev_reproduction", "test", "group_policy")]
        cases += [(setk((), "after_stop", "no automatic resume, test_read_started, second reading"), "after_stop must state"),
                  (setk((), "non_finite_test", "kept"), "non_finite_test must state what is kept in restricted/"),
                  (popk(("registration",), "branch"), "registration needs exactly"),
                  (setk(("registration",), "record", ""), "registration.record must be a non-empty text"),
                  (setk(("registration",), "branch", ""), "registration.branch must be a non-empty text"),
                  (popk(R43, "trial"), "registration.pull_requests.43 needs exactly"),
                  (setk(R43, "package", ""), "registration.pull_requests.43.package must be"),
                  (setk(R43, "files", {}), "registration.pull_requests.43.files must map"),
                  (setk(R43, "configuration_sha256", "x"), "registration.pull_requests.43.configuration_sha256 malformed"),
                  (popk(R43 + ("trial",), "run_id"), "registration.pull_requests.43.trial needs exactly"),
                  (popk(("trials",), "anetbn2x2"), "trials needs exactly"),
                  (popk(("trials", "archbn2x2"), "runs"), "trials.archbn2x2 needs exactly"),
                  (setk(("trials", "archbn2x2", "configuration"), "sha256", "x"), "trials.archbn2x2.configuration.sha256 malformed"),
                  (popk(("trials", "archbn2x2", "runs"), "12"), "trials.archbn2x2.runs needs exactly"),
                  (popk(T4, "folder"), "trials.archbn2x2.runs.4 needs exactly"),
                  (setk(T4, "folder", ""), "trials.archbn2x2.runs.4.folder must be"),
                  (setk(T4, "status_sha256", "x"), "trials.archbn2x2.runs.4 SHA-256 malformed"),
                  (popk(("evaluations",), "aneteval"), "evaluations needs exactly"),
                  (popk(("evaluations", "aneteval"), "folder"), "evaluations.aneteval needs exactly"),
                  (setk(("evaluations", "aneteval"), "units_sha256", "x"), "evaluations.aneteval must name"),
                  (setk(("evaluations", "aneteval"), "folder", ""), "evaluations.aneteval.folder must be"),
                  (popk(("analysis",), "rule"), "analysis needs exactly"),
                  (setk(("analysis",), "metrics", ["acer"]), "analysis must fix threshold 0.5"),
                  (setk(("analysis",), "primary_patience", 12), "analysis must fix threshold 0.5"),
                  (setk(("analysis",), "rule", ""), "analysis.rule must be"),
                  (popk(("tolerances",), "rule"), "tolerances needs exactly"),
                  (setk(("tolerances",), "dev_decisions_discordant", 1), "registered S9"),
                  (setk(("tolerances",), "rule", ""), "tolerances.rule must be"),
                  (popk(("monte_carlo",), "rule"), "monte_carlo needs exactly"),
                  (setk(("monte_carlo",), "runs", {}), "monte_carlo must use"),
                  (setk(("monte_carlo",), "rule", ""), "monte_carlo.rule must be"),
                  (popk(("cap",), "estimate"), "cap needs exactly"),
                  (setk(("cap",), "unit", "minutes"), "cap.hours must be a positive number"),
                  (setk(("cap",), "hours", True), "cap.hours must be a positive number"),
                  (setk(("cap",), "rule", ""), "cap.rule must be"),
                  (setk(("cap",), "estimate", 1.5), "cap.estimate must record"),
                  (popk(("read_guard",), "rule"), "read_guard needs exactly"),
                  (setk(("read_guard",), "forbidden_paths", []), "read_guard must list"),
                  (setk(("read_guard",), "rule", ""), "read_guard.rule must be"),
                  (popk(("outputs",), "run"), "outputs needs exactly"),
                  (setk(("outputs",), "run", ["status.json"]), "outputs differ"),
                  (setk(("outputs",), "restricted", ["SHA256SUMS"]), "outputs differ"),
                  (popk(("choices_of_the_author",), "cap"), "choices_of_the_author needs exactly"),
                  (setk(("code",), "scripts/path_guard.py", "x"), "code must pin exactly"),
                  (setk(R43, "head_commit", "6695b29"), "registration.pull_requests.43.head_commit must be a full commit identifier"),
                  (setk(("read_guard",), "name_patterns_after_test", list(F.REQUIRED_PATTERNS)), "the three of the test score files after it")]
        for change, needle in cases:
            with self.subTest(needle=needle):
                self.refused(change, needle)

    def test_delivered_configuration_is_the_generated_one(self):
        if not all((ROOT / "results" / x).is_dir() for x in ("archbn2x2", "anetbn2x2", "archeval", "aneteval")):
            self.skipTest(SKIPS["run folders"])
        r = subprocess.run([sys.executable, "-I", "-B", str(ROOT / "delivery/bn2x2eval/make_config.py"), "--check"], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)


# ============================================================================ C: record della registrazione

class TestCRecord(unittest.TestCase):
    def setUp(self):
        self.w = fresh_world(self)

    def test_absent_record(self):
        self.assertIsNone(M.load_record(self.w.cfg, self.w.base, False))
        with self.assertRaises(FR.Failure) as cm:
            M.load_record(self.w.cfg, self.w.base, True)
        self.assertIn(M.REGISTRATION_PENDING, str(cm.exception))

    def test_malformed_record(self):
        cases = [(lambda r: r.update(extra=1), "must hold exactly schema"), (lambda r: r.update(branch="main"), "branch differs"),
                 (lambda r: r["pull_requests"].pop("44"), "pull_requests must be exactly"),
                 (lambda r: r["pull_requests"]["43"].update(merged_commit="abc"), "full commit identifiers"),
                 (lambda r: r["pull_requests"]["43"].pop("files"), "must hold exactly merged_commit")]
        for over, needle in cases:
            with self.subTest(needle=needle):
                self.w.write_record(over)
                with self.assertRaises(FR.Failure) as cm:
                    M.load_record(self.w.cfg, self.w.base, True)
                self.assertIn(needle, str(cm.exception))

    def test_record_whose_pins_differ(self):
        for over in (lambda r: r["pull_requests"]["43"].update(configuration_sha256="0" * 64),
                     lambda r: r["pull_requests"]["44"]["trial"].update(status_sha256="0" * 64),
                     lambda r: r["pull_requests"]["43"]["files"].update({"x": "0" * 64})):
            self.w.write_record(over)
            with self.assertRaises(FR.Failure) as cm:
                M.load_record(self.w.cfg, self.w.base, True)
            self.assertIn("differ from the SHA-256 pinned", str(cm.exception))

    def test_evaluate_without_record_creates_no_folder(self):
        with patched(self.w):
            rc, out = run_main(self.w.argv())
        self.assertEqual(rc, 1)
        self.assertIn(M.REGISTRATION_PENDING, out)
        self.assertFalse(self.w.out.exists() and any(self.w.out.iterdir()))

    def test_check_inputs_without_record_says_so(self):
        with patched(self.w):
            rc, out = run_main(self.w.argv("check-inputs"))
        self.assertEqual(rc, 0, out)
        self.assertIn(f"RESULT: PASS (check-inputs, {M.REGISTRATION_PENDING})", out)

    def git_repo(self, how: dict, joint: bool = False):
        """Un repository git sintetico con il ramo research/pad-2026 e un ramo per PR con i file registrati; how[k]:
        «merge» (merge commit «Merge pull request #<k> …», la testa come secondo genitore), «nosubject» (merge commit senza
        «#<k>» nell'oggetto), «squash» (git merge --squash), «none» (non unita). joint: un solo ramo e un solo merge commit
        («#43 and #44») per le due PR. Le teste sono scritte in registration.pull_requests.<k>.head_commit."""
        if shutil.which("git") is None:
            self.skipTest(SKIPS["git"])
        spec = importlib.util.spec_from_file_location("make_record", MAKE_RECORD)
        mr = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mr)
        repo = Path(tempfile.mkdtemp(prefix="bn2x2eval-public-", dir=self.w.dir))
        env = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t",
               "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"}

        def g(*a):
            return subprocess.run(["git", "-C", str(repo), *a], env=env, capture_output=True, text=True, check=True).stdout.strip()
        g("init", "-q", "-b", "research/pad-2026")
        (repo / "README").write_text("base")
        g("add", "-A")
        g("commit", "-q", "-m", "base")
        cfg = json.loads(json.dumps(self.w.cfg))
        heads = {}
        prs = list(cfg["registration"]["pull_requests"].items())
        groups = [prs] if joint else [[x] for x in prs]
        for grp in groups:
            name = "pr" + "-".join(k for k, _ in grp)
            g("checkout", "-q", "-b", name, "research/pad-2026")
            for k, e in grp:
                files = {}
                for path in e["files"]:
                    b = f"{k} {path}".encode()
                    files[path] = sha(b)
                    q = repo / e["package"] / path
                    q.parent.mkdir(parents=True, exist_ok=True)
                    q.write_bytes(b)
                e["files"] = files
            g("add", "-A")
            g("commit", "-q", "-m", name)
            h = g("rev-parse", "HEAD")
            for k, e in grp:
                heads[k] = e["head_commit"] = h
            g("checkout", "-q", "research/pad-2026")
            k = grp[0][0]
            mode = "merge" if joint else how[k]
            if mode in ("merge", "nosubject"):
                msg = ("Merge pull request #43 and #44 from fork/joint" if joint else
                       f"Merge pull request #{k} from fork/{name}" if mode == "merge" else f"Merge branch {name}")
                g("merge", "-q", "--no-ff", "-m", msg, name)
            elif mode == "squash":
                g("merge", "-q", "--squash", name)
                g("commit", "-q", "-m", f"{name} (#{k})")
        return mr, repo, cfg, heads, g

    def test_make_record_found(self):
        mr, repo, cfg, heads, g = self.git_repo({"43": "merge", "44": "merge"})
        rec = mr.build(cfg, repo, "research/pad-2026", "research/pad-2026")
        self.assertEqual(sorted(rec["pull_requests"]), ["43", "44"])
        first_parents = g("rev-list", "--first-parent", "research/pad-2026").split()
        for k in ("43", "44"):
            m = rec["pull_requests"][k]["merged_commit"]
            self.assertEqual(rec["pull_requests"][k]["head_commit"], heads[k])
            self.assertIn(m, first_parents)
            self.assertEqual(g("rev-parse", f"{m}^2"), heads[k])
            self.assertIn(f"#{k}", g("log", "-1", "--format=%s", m))
        self.assertNotIn(str(repo), json.dumps(rec))
        bad = json.loads(json.dumps(cfg))
        k0 = next(iter(bad["registration"]["pull_requests"]["44"]["files"]))
        bad["registration"]["pull_requests"]["44"]["files"][k0] = "0" * 64
        with self.assertRaises(mr.RecordError) as cm:
            mr.build(bad, repo, "research/pad-2026", "research/pad-2026")
        self.assertIn("differs from the SHA-256 of the configuration", str(cm.exception))
        with self.assertRaises(mr.RecordError) as cm:
            mr.build(cfg, repo, "main", "research/pad-2026")
        self.assertIn("differs from the branch of the configuration", str(cm.exception))
        bad = json.loads(json.dumps(cfg))
        bad["registration"]["pull_requests"]["44"]["head_commit"] = "0" * 40
        with self.assertRaises(mr.RecordError) as cm:
            mr.build(bad, repo, "research/pad-2026", "research/pad-2026")
        self.assertIn("is not a commit of the clone", str(cm.exception))

    def test_make_record_other_refusals(self):
        mr, repo, cfg, heads, g = self.git_repo({"43": "merge", "44": "merge"})
        bad = json.loads(json.dumps(cfg))
        bad["registration"]["pull_requests"]["43"]["head_commit"] = heads["43"][:12]
        with self.assertRaises(mr.RecordError) as cm:
            mr.build(bad, repo, "research/pad-2026", "research/pad-2026")
        self.assertIn("PR #43: the configuration does not pin a full head commit", str(cm.exception))
        with self.assertRaises(mr.RecordError) as cm:
            mr.build(cfg, repo, "research/pad-2026", "upstream/missing")
        self.assertIn("the branch upstream/missing is not in the clone", str(cm.exception))
        bad = json.loads(json.dumps(cfg))
        bad["registration"]["pull_requests"]["44"]["files"]["livenesslab/absent.txt"] = "0" * 64
        with self.assertRaises(mr.RecordError) as cm:
            mr.build(bad, repo, "research/pad-2026", "research/pad-2026")
        self.assertIn("PR #44: livenesslab/absent.txt is not in the package at the merged commit", str(cm.exception))
        cp, out = self.w.dir / "cfg_repo.json", self.w.dir / "record_existing.json"
        cp.write_text(json.dumps(cfg))
        out.write_text("{}\n")
        with contextlib.redirect_stdout(io.StringIO()) as o:
            rc = mr.main(["--public-clone", str(repo), "--branch", "research/pad-2026", "--config", str(cp), "--out", str(out)])
        self.assertEqual(rc, 1)
        self.assertIn("record_existing.json exists and differs: pass --force to rewrite it", o.getvalue())
        self.assertEqual(out.read_text(), "{}\n")
        with contextlib.redirect_stdout(io.StringIO()) as o:
            rc = mr.main(["--public-clone", str(repo), "--branch", "research/pad-2026", "--config", str(cp), "--out", str(out), "--force"])
        self.assertEqual(rc, 0, o.getvalue())
        self.assertEqual(json.loads(out.read_text())["schema"], M.RECORD_SCHEMA)

    def test_make_record_squash_refused(self):
        mr, repo, cfg, heads, _ = self.git_repo({"43": "merge", "44": "squash"})
        with self.assertRaises(mr.RecordError) as cm:
            mr.build(cfg, repo, "research/pad-2026", "research/pad-2026")
        self.assertIn("PR #44", str(cm.exception))
        self.assertIn("as its second parent", str(cm.exception))
        out = self.w.dir / "record.json"
        cp = self.w.dir / "config_of_the_repository.json"
        cp.write_text(json.dumps(cfg))
        with contextlib.redirect_stdout(io.StringIO()) as o:
            rc = mr.main(["--public-clone", str(repo), "--branch", "research/pad-2026", "--config", str(cp), "--out", str(out)])
        self.assertEqual(rc, 1)
        self.assertIn("PR #44", o.getvalue())
        self.assertIn("nothing written", o.getvalue())
        self.assertFalse(out.exists())

    def test_make_record_head_not_merged_refused(self):
        mr, repo, cfg, heads, _ = self.git_repo({"43": "merge", "44": "none"})
        with self.assertRaises(mr.RecordError) as cm:
            mr.build(cfg, repo, "research/pad-2026", "research/pad-2026")
        self.assertIn("as its second parent", str(cm.exception))

    def test_make_record_subject_without_the_pull_request_refused(self):
        mr, repo, cfg, heads, _ = self.git_repo({"43": "nosubject", "44": "merge"})
        with self.assertRaises(mr.RecordError) as cm:
            mr.build(cfg, repo, "research/pad-2026", "research/pad-2026")
        self.assertIn("does not name #43 in its subject", str(cm.exception))

    def test_make_record_swapped_heads_refused(self):
        mr, repo, cfg, heads, _ = self.git_repo({"43": "merge", "44": "merge"})
        prs = cfg["registration"]["pull_requests"]
        prs["43"]["head_commit"], prs["44"]["head_commit"] = heads["44"], heads["43"]
        with self.assertRaises(mr.RecordError) as cm:
            mr.build(cfg, repo, "research/pad-2026", "research/pad-2026")
        self.assertIn("does not name #43 in its subject", str(cm.exception))

    def test_make_record_same_merge_for_two_pull_requests_refused(self):
        mr, repo, cfg, heads, _ = self.git_repo({}, joint=True)
        with self.assertRaises(mr.RecordError) as cm:
            mr.build(cfg, repo, "research/pad-2026", "research/pad-2026")
        self.assertIn("the two pull requests have the same merged commit", str(cm.exception))

    def test_record_merged_commits_distinct_from_each_other_and_from_the_heads(self):
        prs = self.w.cfg["registration"]["pull_requests"]
        cases = [(lambda r: r["pull_requests"]["44"].update(merged_commit=r["pull_requests"]["43"]["merged_commit"]), "the same merged commit"),
                 (lambda r: r["pull_requests"]["43"].update(merged_commit=prs["43"]["head_commit"]), "a merged commit is the head"),
                 (lambda r: r["pull_requests"]["43"].update(merged_commit=prs["44"]["head_commit"]), "a merged commit is the head"),
                 (lambda r: r["pull_requests"]["43"].update(head_commit="d" * 40), "differs from the head pinned in the configuration")]
        for over, needle in cases:
            with self.subTest(needle=needle):
                self.w.write_record(over)
                with self.assertRaises(FR.Failure) as cm:
                    M.load_record(self.w.cfg, self.w.base, True)
                self.assertIn(needle, str(cm.exception))


# ============================================================================ D: condizioni d'arresto sul mondo

def flip_scores(rows) -> None:
    """Punteggi di un file di E00 sostituiti da 1 - punteggio, con le decisioni coerenti (righe valide, numeri diversi)."""
    for r in rows[1:]:
        s = 1 - float(r[11])
        r[11], r[14], r[16] = repr(s), "1" if s > 0.5 else "0", "1" if s > float(r[15]) else "0"


class TestDStops(unittest.TestCase):
    """Ogni controllo d'arresto di check-inputs ed evaluate prima della cartella: il mondo è cambiato perché scatti solo
    quel controllo (reseal tiene coerente la catena degli SHA-256 quando il controllo è sul contenuto)."""

    def setUp(self):
        self.w = fresh_world(self)

    def stops(self, needle, cmd="check-inputs", **kw):
        with patched(self.w, **kw):
            rc, out = run_main(self.w.argv(cmd))
        self.assertEqual(rc, 1, out)
        self.assertIn(needle, out)
        return out

    def edit(self, rel, fn):
        p = self.w.base / rel
        p.write_bytes(fn(p.read_bytes()))

    def trial(self, t=M.ARCH, p=4):
        return self.w.trial_folder(t, p)

    def test_world_passes_check_inputs(self):
        with patched(self.w):
            rc, out = run_main(self.w.argv("check-inputs"))
        self.assertEqual(rc, 0, out)
        self.assertIn("E00 statistics bit-identical in 120 of 120 units", out)

    def test_configuration_closed_set(self):
        d = self.w.config_doc()
        d["unknown"] = 1
        self.w.write_config(d)
        self.stops("needs exactly")

    def test_code_pin(self):
        d = self.w.config_doc()
        d["code"]["scripts/path_guard.py"] = "0" * 64
        self.w.write_config(d)
        self.stops("differ from the SHA-256 pinned in the configuration")

    def test_trial_status_sha(self):
        self.edit(f"{self.trial()}/status.json", lambda b: b + b" ")
        self.stops("status.json differs from the SHA-256 of the configuration")

    def test_trial_not_pass(self):
        self.w.reseal(trial_status={(M.ARCH, 4): {"status": "FAIL"}})
        self.stops("is not an official PASS at the first attempt")

    def test_trial_second_attempt(self):
        self.w.reseal(trial_status={(M.ARCH, 4): {"attempt": {"attempt": 2}}})
        self.stops("is not an official PASS at the first attempt")

    def test_trial_units(self):
        self.w.reseal(trial_status={(M.ANET, 12): {"complete_units": ["x"]}})
        self.stops("the complete units are not")

    def test_trial_other_configuration(self):
        self.w.reseal(trial_status={(M.ARCH, 12): {"config_sha256": "0" * 64}})
        self.stops("another configuration")

    def test_trial_public_sums(self):
        self.edit(f"{self.trial()}/public/SHA256SUMS", lambda b: b + b"\n")
        self.stops("the public SHA256SUMS differs")

    def test_restricted_file_changed(self):
        u = M.UNITS[0]
        self.edit(f"{self.trial()}/restricted/{u['label']}_E10_all_bn.json", lambda b: b + b" ")
        self.stops(f"restricted/{u['label']}_E10_all_bn.json differs from its SHA256SUMS line")

    def test_restricted_file_not_listed(self):
        u = M.UNITS[0]
        (self.w.base / f"{self.trial()}/restricted/{u['label']}_E11_all_dev.csv").unlink()
        self.w.reseal()
        self.stops(f"restricted/{u['label']}_E11_all_dev.csv is not listed")

    def test_summary_code(self):
        self.edit(f"{self.trial()}/public/summary.json", lambda b: json.dumps({"code_sha256": {}}).encode())
        self.w.reseal()
        self.stops("records another 2x2 command")

    def rewrite_json(self, rel, fn):
        p = self.w.base / rel
        d = json.loads(p.read_text())
        fn(d)
        p.write_text(json.dumps(d))
        self.w.reseal()

    def test_bn_order(self):
        u = M.UNITS[0]
        self.rewrite_json(f"{self.trial()}/restricted/{u['label']}_E10_all_bn.json", lambda d: d.update(layers=dict(reversed(list(d["layers"].items())))))
        self.stops("the BN layers differ from the order")

    def test_bn_negative_variance(self):
        u = M.UNITS[0]
        self.rewrite_json(f"{self.trial()}/restricted/{u['label']}_E01_all_bn.json",
                          lambda d: d["layers"]["bn_a"].update(installed_moving_variance_float32=[-1.0, 1.0, 1.0]))
        self.stops("a negative variance")

    def test_bn_other_unit(self):
        u = M.UNITS[0]
        self.rewrite_json(f"{self.trial()}/restricted/{u['label']}_E10_all_bn.json", lambda d: d.update(cell="E11"))
        self.stops("bn.json of another unit, cell or views")

    def edit_csv(self, rel, fn):
        p = self.w.base / rel
        rows = list(csv.reader(io.StringIO(p.read_text())))
        fn(rows)
        buf = io.StringIO()
        csv.writer(buf, lineterminator="\n").writerows(rows)
        p.write_text(buf.getvalue())
        self.w.reseal()

    def test_dev_rows_of_another_cell(self):
        u = M.UNITS[0]
        self.edit_csv(f"{self.trial()}/restricted/{u['label']}_E10_all_dev.csv", lambda rows: rows[1].__setitem__(3, "E11"))
        self.stops("dev.csv rows of another unit")

    def test_dev_prediction_rule(self):
        u = M.UNITS[0]
        self.edit_csv(f"{self.trial()}/restricted/{u['label']}_E10_all_dev.csv",
                      lambda rows: rows[1].__setitem__(11, "0" if rows[1][11] == "1" else "1"))
        self.stops("prediction_05 of dev.csv differs")

    def test_cells_on_different_checkpoints(self):
        u = M.UNITS[0]
        self.rewrite_json(f"{self.trial()}/restricted/{u['label']}_E11_all_bn.json", lambda d: d.update(weights_sha256="0" * 64))
        self.edit_csv(f"{self.trial()}/restricted/{u['label']}_E11_all_dev.csv", lambda rows: [r.__setitem__(12, "0" * 64) for r in rows[1:]])
        self.stops("the cells are not on the same checkpoint")

    def test_dev_rows_on_another_checkpoint(self):
        u = M.UNITS[0]
        self.rewrite_json(f"{self.trial()}/restricted/{u['label']}_E11_all_bn.json", lambda d: d.update(weights_sha256="0" * 64))
        self.stops("rows of another unit, cell, views, role or checkpoint")

    def test_resnet_copy_not_identical(self):
        u = next(x for x in M.UNITS if x["network"] == "ResNet-18")
        self.rewrite_json(f"{self.trial()}/restricted/{u['label']}_E01_all_bn.json",
                          lambda d: d["layers"]["bn_a"].update(installed_moving_mean_float32=[9.0, 9.0, 9.0]))
        self.stops("E01 is not identical to E00")

    def test_parent_checkpoint_not_listed(self):
        u = M.UNITS[0]
        p = self.w.base / f"results/parents/{u['run']}/restricted/{u['name']}.keras"
        p.write_bytes(b"other")
        res = self.w.sums_of(p.parent)
        self.w.parents[u["trial"]][u["run"]]["restricted_sha256sums_sha256"] = res
        self.stops(f"{u['name']}.keras is not listed with the checkpoint SHA-256")

    def test_parent_status(self):
        u = M.UNITS[0]
        self.edit(f"results/parents/{u['run']}/status.json", lambda b: b + b" ")
        self.stops("status.json differs from the pinned SHA-256")

    def test_evaluation_status(self):
        self.edit(f"results/archeval/{M.EVALUATIONS['archeval']['run_id']}/status.json", lambda b: b + b" ")
        self.stops("evaluation 20261121-ARCHEVAL-332fbdf: status.json differs")

    def test_evaluation_units_pin(self):
        d = self.w.config_doc()
        d["evaluations"]["aneteval"]["units_sha256"] = "0" * 64
        self.w.write_config(d)
        self.stops("units.csv differs from the SHA-256 of the configuration")

    def test_e00_gate_archeval(self):
        u = next(x for x in M.UNITS if x["evaluation"] == "archeval")
        self.edit_csv(f"results/archeval/{M.EVALUATIONS['archeval']['run_id']}/restricted/{u['e00_file']}",
                      flip_scores)
        self.stops("differs from the public units.csv of 20261121-ARCHEVAL-332fbdf")

    def test_e00_gate_aneteval(self):
        u = next(x for x in M.UNITS if x["evaluation"] == "aneteval")
        self.edit_csv(f"results/aneteval/{M.EVALUATIONS['aneteval']['run_id']}/restricted/{u['e00_file']}",
                      flip_scores)
        self.stops("differs from the public units.csv of 20261124-ANETEVAL-7c22b1a")

    def test_e00_rows_of_another_cell(self):
        u = next(x for x in M.UNITS if x["evaluation"] == "aneteval")
        self.edit_csv(f"results/aneteval/{M.EVALUATIONS['aneteval']['run_id']}/restricted/{u['e00_file']}", lambda rows: rows[1].__setitem__(0, "x"))
        self.stops("rows of another cell or role")

    def test_e00_checkpoint(self):
        u = next(x for x in M.UNITS if x["evaluation"] == "archeval")
        self.edit_csv(f"results/archeval/{M.EVALUATIONS['archeval']['run_id']}/restricted/{u['e00_file']}",
                      lambda rows: [r.__setitem__(18, "0" * 64) for r in rows[1:]])
        self.stops(f"E00 of {u['label']}: its checkpoint differs")

    def test_montecarlo_scale(self):
        self.edit_csv(f"{self.trial()}/public/montecarlo.csv", lambda rows: rows[-1].__setitem__(9, "0.5"))
        self.stops("s_mc of")

    def test_montecarlo_unit_row_s_mc(self):
        # solo la colonna s_mc di una riga per unità cambiata: H e la riga «mean» restano coerenti
        self.edit_csv(f"{self.trial()}/public/montecarlo.csv", lambda rows: rows[1].__setitem__(9, repr(float(rows[1][9]) + 1.0)))
        self.stops("s_mc of")

    def test_upstream_branches_with_different_pre_registrations(self):
        """upstream (il default) con i lettori a monte sostituiti: le due preregistrazioni diverse fermano il comando."""
        class P:
            pass
        a, n = P(), P()
        for x, v in ((a, 1), (n, 2)):
            x.cfg_pr, x.pcfg, x.bn_cfg, x.cfg_c5, x.trial = {"v": v}, {}, {}, {}, {}
        cfg = {"trials": {M.ARCH: {"configuration": {}}, M.ANET: {"configuration": {}}}}
        two = {"parent_config": {}}
        seen = []
        with mock.patch.object(M.R, "read_pinned", lambda *x: (Path("x"), b"")), mock.patch.object(M.F, "load_config", lambda q: (two, "h")), \
                mock.patch.object(M.ANB.E, "load_config", lambda q: (two, "h")), mock.patch.object(M.R, "load_config", lambda q: ({}, "h")), \
                mock.patch.object(M.NR, "read_pinned", lambda *x: (Path("x"), b"")), mock.patch.object(M.NR, "load_config", lambda q: ({}, "h")), \
                mock.patch.object(M.F, "declared_inputs", lambda *x: []), mock.patch.object(M.ANB, "declared_inputs", lambda *x: []), \
                mock.patch.object(M.R, "load_pins", lambda *x: a), mock.patch.object(M.ANB, "load_pins", lambda *x: n), \
                mock.patch.object(M.R, "thread_environment_rule", lambda *x: {}), mock.patch.object(M.R, "machine_rule", lambda *x: {"equal": True}), \
                mock.patch.object(M.NR, "machine_rules", lambda *x: ({}, {"equal": True})):
            # con preregistrazioni uguali upstream arriva in fondo (gli oggetti finti bastano a ogni passo)
            same = P()
            same.cfg_pr, same.pcfg, same.bn_cfg, same.cfg_c5, same.trial = {"v": 1}, {}, {}, {}, {}
            with mock.patch.object(M.ANB, "load_pins", lambda *x: same):
                self.assertEqual(M.upstream(cfg, self.w.base, seen.append).cfg_pr, {"v": 1})
            with self.assertRaises(FR.Failure) as cm:
                M.upstream(cfg, self.w.base, seen.append)
        self.assertIn("the two 2x2 branches pin different pre-registrations", str(cm.exception))
        self.assertEqual(seen, [[], []])

    def test_montecarlo_missing_unit(self):
        self.edit_csv(f"{self.trial()}/public/montecarlo.csv", lambda rows: rows.pop(1))
        self.stops("lacks its twelve units or its mean row")

    def test_ema_coefficient(self):
        self.edit_csv(f"{self.trial()}/public/cells.csv", lambda rows: rows[1].__setitem__(7, "0.5"))
        self.stops("the EMA coefficient")

    def test_controls_missing_e00(self):
        self.edit_csv(f"{self.trial()}/public/controls.csv", lambda rows: rows.pop(1))
        self.stops("E00 rows for")

    def test_dev_identifiers_differ_from_manifests(self):
        rows = lambda inp, f: [{"key": k + ("x" if f == 2 and i == 0 else ""), "label": str(int(y))}  # noqa: E731
                               for i, (k, y) in enumerate(zip(self.w.dev[f]["keys"], self.w.dev[f]["y"]))]
        self.stops("the dev frames or labels differ from the dev of fold", DEV_ROWS=rows)

    def test_hooks_refused_with_the_delivered_configuration(self):
        with mock.patch.object(M, "SCORE_UNIT", lambda *a: None):
            with self.assertRaises(FR.Failure) as cm:
                M.check_hooks(True)
        self.assertIn("pad_bn_factorial_eval.SCORE_UNIT", str(cm.exception))
        self.assertEqual(M.check_hooks(True)["set"], [])

    def upstream_with(self, t, fn):
        def up(cfg, base, activate):
            u = self.w.upstream(cfg, base, activate)
            fn(u.cfgs[t])
            return u
        return up

    def test_trial_configuration_values(self):
        cases = [(lambda c: c.update(threshold=0.4), "threshold is not 0.5"),
                 (lambda c: c["tolerances"].update(dev_probability_max_abs_diff=1e-4), "the dev tolerances differ"),
                 (lambda c: c["estimator"].update(batch=32), "estimator.batch is not"),
                 (lambda c: c["estimator"]["orders"].pop("ResNet-18"), "the BN orders are not those of")]
        for fn, needle in cases:
            with self.subTest(needle=needle):
                self.stops(needle, UPSTREAM=self.upstream_with(M.ARCH, fn))

    def test_trial_folder_named_differently(self):
        d = self.w.config_doc()
        d["trials"][M.ANET]["runs"]["12"]["folder"] = "results/anetbn2x2/elsewhere"
        self.w.write_config(d)
        self.stops("named differently from the configuration")

    def test_trial_sums_recorded_in_status_differ_from_the_configuration(self):
        d = self.w.config_doc()
        d["trials"][M.ARCH]["runs"]["12"]["restricted_sha256sums_sha256"] = "0" * 64
        self.w.write_config(d)
        self.stops("the SHA256SUMS recorded in status.json differ from the configuration")

    def test_trial_restricted_sums_changed(self):
        self.edit(f"{self.trial(M.ANET, 4)}/restricted/SHA256SUMS", lambda b: b + b"\n")
        self.stops("the restricted SHA256SUMS differs")

    def test_cells_csv_duplicate_row(self):
        self.edit_csv(f"{self.trial()}/public/cells.csv", lambda rows: rows.append(list(rows[1])))
        self.stops("2 E00 rows for")

    def test_dev_scores_not_numeric(self):
        u = M.UNITS[0]
        self.edit_csv(f"{self.trial()}/restricted/{u['label']}_E10_all_dev.csv", lambda rows: rows[1].__setitem__(8, "x"))
        self.stops("dev scores not numeric")

    def test_dev_scores_outside_unit_interval(self):
        u = M.UNITS[0]
        self.edit_csv(f"{self.trial()}/restricted/{u['label']}_E10_all_dev.csv", lambda rows: rows[1].__setitem__(8, "1.5"))
        self.stops("finite")

    def test_parent_restricted_sums(self):
        u = M.UNITS[-1]
        self.edit(f"results/parents/{u['run']}/restricted/SHA256SUMS", lambda b: b + b"\n")
        self.stops("restricted SHA256SUMS differs from the pinned SHA-256")

    def test_evaluation_not_pass(self):
        self.w.reseal(eval_status={"aneteval": {"status": "FAIL"}})
        self.stops("is not a PASS with the SHA256SUMS of the configuration")

    def test_evaluation_folder_name(self):
        d = self.w.config_doc()
        d["evaluations"]["archeval"]["folder"] = "results/archeval/other"
        self.w.write_config(d)
        self.stops("the folder is named differently from the run id")

    def e00(self, k="archeval"):
        u = next(x for x in M.UNITS if x["evaluation"] == k)
        return f"results/{k}/{M.EVALUATIONS[k]['run_id']}/restricted/{u['e00_file']}", u

    def test_e00_not_numeric(self):
        rel, _ = self.e00()
        self.edit_csv(rel, lambda rows: rows[1].__setitem__(11, "x"))
        self.stops("scores or thresholds not numeric")

    def test_e00_two_eer_thresholds(self):
        rel, _ = self.e00()
        self.edit_csv(rel, lambda rows: rows[1].__setitem__(15, "0.25") or rows[1].__setitem__(16, "1" if float(rows[1][11]) > 0.25 else "0"))
        self.stops("more than one EER threshold")

    def test_e00_prediction_rules(self):
        rel, _ = self.e00("aneteval")
        self.edit_csv(rel, lambda rows: rows[2].__setitem__(14, "0" if rows[2][14] == "1" else "1"))
        self.stops("prediction_05 differs from the rule of the project")
        self.w = fresh_world(self)
        rel, _ = self.e00("aneteval")
        self.edit_csv(rel, lambda rows: rows[2].__setitem__(16, "0" if rows[2][16] == "1" else "1"))
        self.stops("prediction_dev_eer differs")

    def test_e00_states_on_different_frames(self):
        rel, _ = self.e00()
        self.edit_csv(rel, lambda rows: rows.__setitem__(slice(9, 17), list(reversed(rows[9:17]))))
        self.stops("the two BN states are not on the same frames")

    def test_e00_two_checkpoints(self):
        rel, _ = self.e00()
        self.edit_csv(rel, lambda rows: rows[1].__setitem__(18, "e" * 64))
        self.stops("more than one checkpoint")


class TestDEvaluate(unittest.TestCase):
    def setUp(self):
        self.w = fresh_world(self)
        self.w.write_record()

    def evaluate(self, attempt=1, extra=(), **kw):
        with patched(self.w, **kw):
            return run_main(self.w.argv("evaluate", attempt, extra))

    def folder(self, attempt=1) -> Path:
        f = [p for p in self.w.out.iterdir() if p.name.endswith("-r2" if attempt == 2 else "abc1234")]
        self.assertEqual(len(f), 1)
        return f[0]

    def test_pass_outputs_and_numbers(self):
        calls = []
        rc, out = self.evaluate(SCORE_UNIT=self.w.fake_score(calls=calls))
        self.assertEqual(rc, 0, out)
        run = self.folder()
        st = json.loads((run / "status.json").read_text())
        self.assertEqual((st["status"], st["test_read_started"]), ("PASS", True))
        self.assertEqual(sorted(os.listdir(run / "public")), sorted(M.PUBLIC_OUTPUTS))
        # ogni riproduzione del dev prima di ogni valutazione del test
        roles = [r for r, _ in calls]
        self.assertEqual(roles, sorted(roles))
        self.assertEqual(roles.count("dev"), len(M.UNITS))
        # nessun identificativo di soggetto o di frame nelle uscite pubbliche
        ids = [g for f in M.FOLDS for g in self.w.ids[f]] + [k for f in M.FOLDS for k in self.w.test[f]["keys"]]
        for n in M.PUBLIC_OUTPUTS:
            text = (run / "public" / n).read_text()
            self.assertFalse([x for x in ids if x in text], n)
        self.assertEqual(len(list((run / "restricted").glob(f"*{M.TEST_SUFFIX}"))), len(M.UNITS))
        # i numeri: l'effetto medio di augmentation di LivenessNet a patience 4 ricalcolato dalle definizioni
        def table(name):
            return list(csv.DictReader(io.StringIO((run / "public" / name).read_text())))
        # nessun file con righe delle due registrazioni (nota dell'estensione §5 punto 3)
        arch, anet = set(M.TRIALS[M.ARCH]["networks"]), set(M.TRIALS[M.ANET]["networks"])
        for b in M.SPLIT_OUTPUTS:
            self.assertTrue(table(f"{b}_arch.csv") and table(f"{b}_anet.csv"), b)
            self.assertEqual({r["network"] for r in table(f"{b}_arch.csv")}, {"ResNet-18"} if b == "gaps" else arch, b)
            self.assertEqual({r["network"] for r in table(f"{b}_anet.csv")}, anet, b)
        eff = table("effects_arch.csv")
        # i numeri: l'effetto medio di augmentation di LivenessNet ricalcolato dalle definizioni, alle due patience, con
        # gli stessi estratti e gli stessi intervalli (patience 12 «descriptive»)
        ids = sorted(g for ff in M.FOLDS for g in self.w.ids[ff])
        for p_, sub in ((4, "primary"), (12, "descriptive")):
            row = next(r for r in eff if (r["network"], r["patience"], r["level"], r["metric"], r["effect"]) == ("LivenessNet", str(p_), "mean", "acer",
                                                                                                                "augmentation"))
            units = []
            for f in M.FOLDS:
                for s in M.SEEDS:
                    u = next(x for x in M.UNITS if (x["network"], x["patience"], x["fold"], x["seed"]) == ("LivenessNet", p_, f, s))
                    units.append(unit_from(self.w.test[f]["y"], {("LivenessNet", "E00"): self.w.scores("test-re-estimated", u, "E00", 8),
                                                                 ("LivenessNet", "E10"): self.w.scores("new-test", u, "E10", 8)}, self.w.test[f]["s"], ids))
            want = BD.interval(BD.draw_weights(), units, BD.effect_terms("LivenessNet", "augmentation"), "acer", 12)
            self.assertEqual(row["subset"], sub)
            self.assertEqual(float(row["value_pp"]), want["estimate"])
            self.assertEqual((float(row["low_pp"]), float(row["high_pp"]), int(row["valid_draws"])), (want["low"], want["high"], want["valid"]))
        # ResNet-18: dropout e interazione nulli per costruzione
        r18 = [r for r in eff if r["network"] == "ResNet-18" and r["effect"] in ("dropout", "interaction") and r["value_pp"] != "NA"]
        self.assertTrue(r18 and all(float(r["value_pp"]) == 0.0 for r in r18))
        mc = table("montecarlo_test_arch.csv") + table("montecarlo_test_anet.csv")
        self.assertEqual(len(mc), len(M.NETWORKS) * 3 * 3 * 13)
        self.assertEqual({r["comparison"] for r in mc}, {M.MC_TEXT})
        self.assertEqual({(r["network"], r["reference"]) for r in table("gaps_arch.csv")}, {("ResNet-18", "LivenessNet")})
        self.assertEqual({(r["network"], r["reference"]) for r in table("gaps_anet.csv")}, {(n, "LivenessNet") for n in anet})
        self.assertIn("e00_statistics_bit_identical_to_the_parents,1", (run / "public" / "controls.csv").read_text())
        rep = (run / "public" / "report.md").read_text()
        tables = [b for b in rep.split("## ")[1:] if "| network |" in b]
        self.assertEqual(len(tables), 2)
        self.assertTrue(all(("LivenessNet" in b) != ("AttackNetV1" in b) for b in tables))
        res = json.loads((run / "public" / "results.json").read_text())
        self.assertEqual({s: sorted(v["effects_acer_patience_4"]) for s, v in res["registrations"].items()},
                         {"arch": sorted(arch), "anet": sorted(anet)})
        # Monte Carlo del test: la scala del dev in pp (montecarlo.csv pubblico del run a patience 4) e l'effetto del test
        dev = list(csv.DictReader(io.StringIO((self.w.base / self.w.trial_folder(M.ARCH, 4) / "public" / "montecarlo.csv").read_text())))
        s_mc = float(next(r for r in dev if (r["network"], r["metric"], r["effect"], r["level"]) == ("LivenessNet", "acer_05", "augmentation", "mean"))["s_mc"])
        mc_row = next(r for r in table("montecarlo_test_arch.csv") if (r["network"], r["metric"], r["effect"], r["level"]) ==
                      ("LivenessNet", "acer", "augmentation", "mean"))
        p4 = next(r for r in eff if (r["network"], r["patience"], r["level"], r["metric"], r["effect"]) == ("LivenessNet", "4", "mean", "acer", "augmentation"))
        self.assertEqual(float(mc_row["dev_s_mc_pp"]), 100 * s_mc)
        self.assertEqual(float(mc_row["test_effect_pp"]), float(p4["value_pp"]))
        self.assertEqual(float(mc_row["ratio_to_dev_s_mc"]), abs(float(p4["value_pp"])) / (100 * s_mc))
        for r in table("montecarlo_test_arch.csv") + table("montecarlo_test_anet.csv"):          # l'etichetta: entro 2 x s_MC
            if r["ratio_to_dev_s_mc"] != "NA":
                self.assertEqual(r["within_view_variability"], "1" if float(r["ratio_to_dev_s_mc"]) <= 2.0 else "0", r)
        # units: i conteggi e le metriche di una cella ricalcolati dalle definizioni
        ids_ = sorted(g for ff in M.FOLDS for g in self.w.ids[ff])
        u1 = self.world_unit(("LivenessNet",), 4, 1, 42, ids_)
        want = BD.rates(u1["errors"][("LivenessNet", "E10")], u1["denominators"])
        ur = next(r for r in table("units_arch.csv") if (r["network"], r["patience"], r["fold"], r["seed"], r["cell"]) == ("LivenessNet", "4", "1", "42", "E10"))
        self.assertEqual((float(ur["apcer"]), float(ur["bpcer"]), float(ur["acer"])), (want["apcer"], want["bpcer"], want["acer"]))
        self.assertEqual(int(ur["errors_attack"]), int(u1["errors"][("LivenessNet", "E10")]["attack"].sum()))
        # divari (AttackNetV1 - LivenessNet) e figura ricalcolati dalle definizioni sulle unità del mondo
        units = [self.world_unit(("LivenessNet", "AttackNetV1"), 4, f, s, ids) for f in M.FOLDS for s in M.SEEDS]
        W = BD.draw_weights()
        gaps = table("gaps_anet.csv")
        for q, name in (("augmentation", "augmentation difference of the gaps"), ("E10", "G(E10)")):
            want = BD.interval(W, units, BD.gap_terms("AttackNetV1", "LivenessNet", q), "acer", 12)
            got = next(r for r in gaps if (r["network"], r["patience"], r["level"], r["metric"], r["quantity"]) == ("AttackNetV1", "4", "mean", "acer", name))
            self.assertEqual((float(got["value_pp"]), float(got["low_pp"]), float(got["high_pp"])), (want["estimate"], want["low"], want["high"]))
        figs = table("figure_data_arch.csv")
        differ = 0
        for u0, (f, s) in zip(units, [(f, s) for f in M.FOLDS for s in M.SEEDS]):
            fig = next(r for r in figs if (r["network"], r["patience"], r["fold"], r["seed"]) == ("LivenessNet", "4", str(f), str(s)))
            want = {col: BD.unit_values([u0], terms, "acer")[0] for col, terms in
                    (("augmentation_acer_pp", BD.effect_terms("LivenessNet", "augmentation")), ("dropout_acer_pp", BD.effect_terms("LivenessNet", "dropout")),
                     ("e11_minus_e00_acer_pp", ((1, "LivenessNet", "E11"), (-1, "LivenessNet", "E00"))))}
            for col, v in want.items():
                self.assertEqual(float(fig[col]), v, (col, f, s))
            differ += want["augmentation_acer_pp"] != want["dropout_acer_pp"]
        self.assertGreater(differ, 0)                    # almeno un'unità con A diverso da D: uno scambio non passerebbe

    def world_unit(self, nets, p, f, s, ids):
        """L'unità (patience, fold, seed) delle definizioni dai punteggi del mondo: E00 dal file di E00, gli stati nuovi dal
        valutatore finto, per ResNet-18 E01 = E00 ed E11 = E10."""
        by = {}
        for n in nets:
            u = next(x for x in M.UNITS if (x["network"], x["patience"], x["fold"], x["seed"]) == (n, p, f, s))
            sc = {"E00": self.w.scores("test-re-estimated", u, "E00", 8)}
            sc.update({c: self.w.scores("new-test", u, c, 8) for c in u["cells"]})
            for c, ref in M.BY_CONSTRUCTION.get(n, {}).items():
                sc[c] = sc[ref]
            by.update({(n, c): v for c, v in sc.items()})
        return unit_from(self.w.test[f]["y"], by, self.w.test[f]["s"], ids)

    def test_existing_evaluation_folder_refused(self):
        # la cartella creata fra la regola dei tentativi e la creazione (l'aggancio di repo_state è chiamato in mezzo)
        def state(root):
            (self.w.out / f"{self.w.DATE}-BN2X2EVAL-abc1234").mkdir(parents=True, exist_ok=True)
            return {"commit": "abc1234", "dirty": False}
        rc, out = self.evaluate(REPO_STATE=state)
        self.assertEqual(rc, 1, out)
        self.assertIn("already exists: every attempt keeps its outcome", out)
        self.assertEqual(os.listdir(self.folder()), [])

    def test_dev_mismatch_stops_before_the_test(self):
        u = M.UNITS[5]
        lists = []
        rc, out = self.evaluate(SCORE_UNIT=self.w.fake_score(dev_over={(u["label"], u["cells"][0]): lambda p: p + 2e-5}),
                                TEST_LISTS=lambda ctx: lists.append(1))
        self.assertEqual(rc, 4, out)
        run = self.folder()
        st = json.loads((run / "status.json").read_text())
        self.assertEqual((st["status"], st["test_read_started"]), ("MISMATCH", False))
        self.assertFalse((run / "restricted").exists())
        self.assertEqual(lists, [])
        self.assertEqual(len(st["dev_reproduction"]["failed"]), 1)

    def test_dev_within_tolerance_passes(self):
        u = M.UNITS[5]
        rc, out = self.evaluate(SCORE_UNIT=self.w.fake_score(dev_over={(u["label"], u["cells"][0]): lambda p: np.where(np.abs(p - 0.5) > 1e-3, p + 5e-6, p)}))
        self.assertEqual(rc, 0, out)

    def test_dev_decision_flip_within_tolerance_is_a_mismatch(self):
        u = M.UNITS[5]

        def flip(p):
            p = p.copy()
            p[0] = 0.5 + 2e-6
            return p
        dev = {f: dict(v) for f, v in self.w.dev.items()}
        saved = self.w.base / f"{self.w.trial_folder(u['trial'], u['patience'])}/restricted/{u['label']}_{u['cells'][0]}_all_dev.csv"
        rows = list(csv.reader(io.StringIO(saved.read_text())))
        rows[1][8], rows[1][11] = repr(0.5 - 2e-6), "0"
        buf = io.StringIO()
        csv.writer(buf, lineterminator="\n").writerows(rows)
        saved.write_text(buf.getvalue())
        self.w.reseal()
        self.w.write_record()
        self.assertTrue(dev)
        rc, out = self.evaluate(SCORE_UNIT=self.w.fake_score(dev_over={(u["label"], u["cells"][0]): flip}))
        self.assertEqual(rc, 4, out)
        st = json.loads((self.folder() / "status.json").read_text())
        self.assertEqual(st["dev_reproduction"]["failed"][0]["discordant_05"], 1)

    def test_non_finite_test_scores(self):
        u = M.UNITS[7]
        rc, out = self.evaluate(SCORE_UNIT=self.w.fake_score(test_over={(u["label"], u["cells"][-1]): lambda p: np.where(np.arange(len(p)) == 0, np.nan, p)}))
        self.assertEqual(rc, 6, out)
        run = self.folder()
        st = json.loads((run / "status.json").read_text())
        self.assertEqual(st["status"], "NON_FINITE_TEST")
        self.assertEqual(st["non_finite_test"], [{"unit": u["label"], "cell": u["cells"][-1], "non_finite_frames": 1}])
        self.assertFalse((run / "public").exists() and any((run / "public").iterdir()))
        self.assertTrue((run / "restricted" / "SHA256SUMS").is_file())
        self.assertTrue(st["restricted_sha256sums_sha256"])

    def test_test_frames_differing_from_e00_with_equal_counts_stop(self):
        # gli stessi soggetti e le stesse classi, identificativi dei frame diversi: arresto dopo test_read_started
        t2 = {f: dict(v) for f, v in self.w.test.items()}
        t2[3] = {**t2[3], "keys": [k.replace("t3_", "t3z") for k in t2[3]["keys"]]}
        rc, out = self.evaluate(TEST_FRAMES=lambda ctx, f, rows: t2[f], TEST_LISTS=lambda ctx: {f: [{"key": k} for k in t2[f]["keys"]] for f in M.FOLDS})
        self.assertEqual(rc, 1, out)
        self.assertIn("the assembled test frames differ from those of the E00 file", out)
        st = json.loads((self.folder() / "status.json").read_text())
        self.assertEqual((st["status"], st["test_read_started"]), ("FAIL", True))
        self.assertTrue((self.folder() / "restricted" / "SHA256SUMS").is_file())

    def changed_during(self, mutate, needle):
        """Un file cambiato durante la riproduzione del dev (dal valutatore finto, alla prima chiamata): la riverifica prima
        del test ferma la valutazione come FAIL senza leggere il test."""
        inner = self.w.fake_score()
        done = []

        def score(ctx, u, cells, X, what):
            if not done:
                done.append(1)
                mutate()
            return inner(ctx, u, cells, X, what)
        lists = []
        rc, out = self.evaluate(SCORE_UNIT=score, TEST_LISTS=lambda ctx: lists.append(1))
        self.assertEqual(rc, 1, out)
        self.assertIn(needle, out)
        st = json.loads((self.folder() / "status.json").read_text())
        self.assertEqual((st["status"], st["test_read_started"]), ("FAIL", False))
        self.assertEqual(lists, [])

    def test_configuration_changed_during_the_evaluation(self):
        self.changed_during(lambda: self.w.cfg_p.write_text(self.w.cfg_p.read_text() + " "), "the configuration changed during the evaluation")

    def test_record_changed_during_the_evaluation(self):
        p = self.w.base / self.w.cfg["registration"]["record"]
        self.changed_during(lambda: p.write_text(p.read_text() + " "), "the registration record changed during the evaluation")

    def test_trial_file_changed_during_the_evaluation(self):
        u = M.UNITS[1]
        p = self.w.base / f"{self.w.trial_folder(u['trial'], u['patience'])}/restricted/{u['label']}_E10_all_dev.csv"
        self.changed_during(lambda: p.write_text(p.read_text() + "\n"), f"restricted/{u['label']}_E10_all_dev.csv changed during the evaluation")

    def test_e00_file_changed_during_the_evaluation(self):
        u = M.UNITS[-1]
        p = self.w.base / f"results/aneteval/{M.EVALUATIONS['aneteval']['run_id']}/restricted/{u['e00_file']}"
        self.changed_during(lambda: p.write_text(p.read_text() + "\n"), f"restricted/{u['e00_file']} changed during the evaluation")

    def test_a_swallowed_refused_open_stops_at_the_next_step(self):
        undeclared = self.w.base / "results" / "elsewhere.csv"
        undeclared.write_text("x")
        inner = self.w.fake_score()

        def score(ctx, u, cells, X, what):
            try:
                undeclared.read_text()
            except FR.Failure:
                pass                                       # una libreria che ingoia l'errore della guardia
            return inner(ctx, u, cells, X, what)
        rc, out = self.evaluate(SCORE_UNIT=score)
        self.assertEqual(rc, 1, out)
        self.assertIn("refused opens before dev reproduction", out)          # al passo successivo, non più tardi
        self.assertFalse(json.loads((self.folder() / "status.json").read_text())["test_read_started"])

    def test_test_frames_not_in_key_order(self):
        t2 = {f: dict(v) for f, v in self.w.test.items()}
        t2[1] = {**t2[1], "keys": list(reversed(t2[1]["keys"]))}
        rc, out = self.evaluate(TEST_FRAMES=lambda ctx, f, rows: t2[f])
        self.assertEqual(rc, 1, out)
        self.assertIn("not in key order", out)

    def test_test_score_count(self):
        u = M.UNITS[2]
        rc, out = self.evaluate(SCORE_UNIT=self.w.fake_score(test_over={(u["label"], u["cells"][0]): lambda p: p[:-1]}))
        self.assertEqual(rc, 1, out)
        self.assertIn("test scores for 8 frames", out)

    def test_output_root_inside_the_repository_refused(self):
        with patched(self.w):
            rc, out = run_main(["evaluate", "--config", str(self.w.cfg_p), "--input-root", str(self.w.base), "--out-root",
                                str(ROOT / "results" / "not-the-official-root"), "--attempt", "1", "--i-am-authorized"])
        self.assertEqual(rc, 1)
        self.assertIn("inside the repository (or containing it) is refused", out)
        self.assertFalse((ROOT / "results" / "not-the-official-root").exists())

    def plain(self, argv, **kw):
        with patched(self.w, **kw):
            return run_main(argv)

    def test_official_root_needs_the_delivered_configuration(self):
        official = ROOT / M.DEFAULT_OUT_ROOT
        before = official.exists()
        rc, out = self.plain(["evaluate", "--config", str(self.w.cfg_p), "--input-root", str(self.w.base), "--attempt", "1", "--i-am-authorized"])
        self.assertEqual(rc, 1)
        self.assertIn("the official output root needs the delivered configuration", out)
        self.assertEqual(official.exists(), before)

    def test_official_root_needs_the_inputs_of_the_repository(self):
        if not DELIVERED.is_file():
            self.skipTest(SKIPS["delivered"])
        official = ROOT / M.DEFAULT_OUT_ROOT
        before = official.exists()
        rc, out = self.plain(["evaluate", "--config", str(DELIVERED), "--input-root", str(self.w.base), "--attempt", "1", "--i-am-authorized"])
        self.assertEqual(rc, 1)
        self.assertIn("the official output root needs the inputs of the repository", out)
        self.assertEqual(official.exists(), before)

    def test_unofficial_flag_with_the_official_root_refused(self):
        rc, out = self.plain(["evaluate", "--config", str(self.w.cfg_p), "--out-root", str(ROOT / M.DEFAULT_OUT_ROOT), "--unofficial-out-root",
                              "--attempt", "1", "--i-am-authorized"])
        self.assertIn("--unofficial-out-root with the official output root", out)

    def test_other_root_needs_the_unofficial_flag(self):
        rc, out = self.plain(["evaluate", "--config", str(self.w.cfg_p), "--input-root", str(self.w.base), "--out-root", str(self.w.out),
                              "--attempt", "1", "--i-am-authorized"])
        self.assertIn("needs --unofficial-out-root", out)

    def test_attempt_required(self):
        rc, out = self.plain(["evaluate", "--config", str(self.w.cfg_p), "--input-root", str(self.w.base), "--out-root", str(self.w.out),
                              "--unofficial-out-root", "--i-am-authorized"])
        self.assertIn("--attempt N is required", out)

    def test_second_reading_without_an_earlier_reading_refused(self):
        rc, out = self.evaluate(extra=("--second-reading",))
        self.assertIn("--second-reading refused: no earlier attempt started reading the test", out)

    def test_malformed_entry_in_the_output_root(self):
        (self.w.out / f"{self.w.DATE}-BN2X2EVAL-XYZ").mkdir(parents=True)
        rc, out = self.evaluate()
        self.assertIn("looks like an evaluation run id without its form", out)

    def test_an_earlier_attempt_without_test_read_started_is_a_reading(self):
        e = self.w.out / "20991230-BN2X2EVAL-abc1234"
        e.mkdir(parents=True)
        (e / "status.json").write_text(json.dumps({"status": "FAIL"}))
        rc, out = self.evaluate(attempt=2)
        self.assertEqual(rc, 1)
        self.assertIn("a new attempt is a second reading", out)

    def test_run_id_malformed(self):
        rc, out = self.evaluate(REPO_STATE=lambda root: {"commit": "XYZ", "dirty": False})
        self.assertIn("run id 20991231-BN2X2EVAL-XYZ malformed", out)

    def test_temporary_folder_inside_the_input_root_refused(self):
        inside = self.w.base / "tmpin"
        inside.mkdir()
        with patched(self.w):
            with mock.patch.object(tempfile, "tempdir", str(inside)):
                rc, out = run_main(self.w.argv())
        self.assertIn("read guard: the temporary folder (TMPDIR) is inside the input root", out)
        self.assertFalse(self.w.out.exists() and any(self.w.out.iterdir()))

    def test_recorded_command_with_forbidden_text_refused(self):
        real = M.PAC.output_problems
        with mock.patch.object(M.PAC, "output_problems", lambda text, inp: ["forced"] if text.startswith("python -I -B scripts/pad_bn") else real(text, inp)):
            rc, out = self.evaluate()
        self.assertIn("the recorded command holds text that a publishable output must not hold: forced", out)
        self.assertFalse(self.w.out.exists() and any(self.w.out.iterdir()))

    def test_run_log_with_forbidden_text_refused(self):
        real = M.PAC.output_problems
        u = M.UNITS[5]
        with mock.patch.object(M.PAC, "output_problems", lambda text, inp: ["forced"] if "== evaluation" in text else real(text, inp)):
            rc, out = self.evaluate(SCORE_UNIT=self.w.fake_score(dev_over={(u["label"], u["cells"][0]): lambda q: q + 2e-5}))
        self.assertEqual(rc, 1, out)
        self.assertIn("run.log holds text that a publishable output must not hold: forced", out)

    def test_status_and_sums_changed_during_the_evaluation(self):
        tr = self.w.trial_folder(M.ANET, 12)
        ev = f"results/aneteval/{M.EVALUATIONS['aneteval']['run_id']}"
        cases = [(f"{tr}/status.json", "2x2 run 20261129-ANETBN2X2-p12-36-25abf8f: status.json changed during the evaluation"),
                 (f"{tr}/restricted/SHA256SUMS", "the restricted SHA256SUMS changed during the evaluation"),
                 (f"{ev}/status.json", "evaluation 20261124-ANETEVAL-7c22b1a: status.json changed during the evaluation"),
                 (f"{ev}/public/SHA256SUMS", "evaluation 20261124-ANETEVAL-7c22b1a: the public SHA256SUMS changed during the evaluation")]
        for rel, needle in cases:
            with self.subTest(needle=needle):
                self.w = fresh_world(self)
                self.w.write_record()
                q = self.w.base / rel
                extra = (b"0" * 64 + b"  extra.csv\n") if q.name == "SHA256SUMS" else b"\n"     # un SHA256SUMS ben formato ma diverso
                self.changed_during(lambda q=q, extra=extra: q.write_bytes(q.read_bytes() + extra), needle)

    def test_code_changed_during_the_evaluation(self):
        patcher = mock.patch.object(M, "check_code", lambda cfg: {"changed": "0" * 64})
        self.addCleanup(patcher.stop)
        self.changed_during(patcher.start, "the code changed during the evaluation")

    def test_status_written_before_the_test_lists(self):
        seen = []

        def lists(ctx):
            run = next(self.w.out.iterdir())
            seen.append(json.loads((run / "status.json").read_text())["test_read_started"])
            return {f: [{"key": k} for k in self.w.test[f]["keys"]] for f in M.FOLDS}
        rc, out = self.evaluate(TEST_LISTS=lists)
        self.assertEqual(rc, 0, out)
        self.assertEqual(seen, [True])

    def test_test_frames_with_other_subjects_stop(self):
        # stessi identificativi dei frame e stesse etichette, soggetti scambiati fra frame della stessa classe
        t2 = {f: dict(v) for f, v in self.w.test.items()}
        s = t2[2]["s"].copy()
        y = t2[2]["y"]
        i, j = [k for k in range(len(y)) if y[k] == 1][:2]
        s[i], s[j] = s[j], s[i]
        t2[2] = {**t2[2], "s": s}
        rc, out = self.evaluate(TEST_FRAMES=lambda ctx, f, rows: t2[f])
        self.assertEqual(rc, 1, out)
        self.assertIn("the assembled test frames differ from those of the E00 file", out)

    def test_one_class_units_counted(self):
        over = {(u["label"], "E10"): (lambda q: np.zeros_like(q)) for u in M.UNITS if u["network"] == "LivenessNet" and u["patience"] == 4}
        rc, out = self.evaluate(SCORE_UNIT=self.w.fake_score(test_over=over))
        self.assertEqual(rc, 0, out)
        rows = list(csv.DictReader(io.StringIO((self.folder() / "public" / "one_class_arch.csv").read_text())))
        r = next(x for x in rows if (x["network"], x["patience"], x["cell"]) == ("LivenessNet", "4", "E10"))
        self.assertEqual((r["units"], r["one_class"], r["all_bona_fide"], r["all_attack"]), ("12", "12", "12", "0"))
        self.assertEqual(len(rows), 2 * 2 * 4)

    def test_cap_gives_incomplete_without_reading_the_test(self):
        d = json.loads(self.w.cfg_p.read_text())
        d["cap"]["hours"] = 1e-12
        self.w.write_config(d)
        self.w.write_record()
        rc, out = self.evaluate()
        self.assertEqual(rc, 2, out)
        st = json.loads((self.folder() / "status.json").read_text())
        self.assertEqual((st["status"], st["test_read_started"]), ("INCOMPLETE", False))

    def test_attempt_rule_and_second_reading(self):
        rc, out = self.evaluate(attempt=2)
        self.assertEqual(rc, 1)
        self.assertIn("this attempt must be --attempt 1", out)
        rc, _ = self.evaluate()
        self.assertEqual(rc, 0)
        rc, out = self.evaluate(attempt=2)
        self.assertEqual(rc, 1)
        self.assertIn("a new attempt is a second reading", out)
        rc, out = self.evaluate(attempt=1, extra=("--second-reading",))
        self.assertIn("this attempt must be --attempt 2", out)
        rc, out = self.evaluate(attempt=2, extra=("--second-reading",), REPO_STATE=lambda root: {"commit": "abc1234", "dirty": True})
        self.assertIn("the git work tree is not clean", out)
        self.assertEqual(len(list(self.w.out.iterdir())), 1)

    def test_authorisation_required(self):
        rc, out = run_main(["evaluate", "--attempt", "1"])
        self.assertEqual(rc, 1)
        self.assertIn("--i-am-authorized", out)


class TestDGuardian(unittest.TestCase):
    """Il guardiano e gli identificativi sulle strutture del comando (senza file)."""

    def structures(self):
        ids = {f: [f"s{f}{c}" for c in "ab"] for f in M.FOLDS}
        meta = {f: {"ids": [f"t{f}_{i}" for i in range(4)], "y": np.array([1, 0, 1, 0]), "subject": np.array([ids[f][0]] * 2 + [ids[f][1]] * 2)}
                for f in M.FOLDS}
        evs = {k: {"scores": {}} for k in M.EVALUATIONS}
        scores = {}
        for u in M.UNITS:
            evs[u["evaluation"]]["scores"][u["label"]] = {"re-estimated": {"ids": list(meta[u["fold"]]["ids"]), "y": meta[u["fold"]]["y"],
                                                                           "s": np.full(4, 0.3)}}
            scores[u["label"]] = {c: np.full(4, 0.6) for c in u["cells"]}
        return meta, scores, evs

    def test_guardian_passes_and_stops(self):
        meta, scores, evs = self.structures()
        self.assertEqual(M.guardian(meta, scores, evs, 0.5)["units"], 120)
        with self.assertRaises(FR.Failure) as cm:
            M.guardian(meta, scores, evs, 0.4)
        self.assertIn("effective threshold", str(cm.exception))
        s2 = dict(scores)
        s2.pop(M.UNITS[3]["label"])
        with self.assertRaises(FR.Failure) as cm:
            M.guardian(meta, s2, evs, 0.5)
        self.assertIn("lacks fold-seed units", str(cm.exception))
        s3 = {k: dict(v) for k, v in scores.items()}
        s3[M.UNITS[4]["label"]][M.UNITS[4]["cells"][0]] = np.full(3, 0.6)
        with self.assertRaises(FR.Failure) as cm:
            M.guardian(meta, s3, evs, 0.5)
        self.assertIn("scores for 4 test frames", str(cm.exception))
        e2 = json.loads(json.dumps({k: list(v["scores"]) for k, v in evs.items()}))
        self.assertTrue(e2)
        evs[M.UNITS[0]["evaluation"]]["scores"][M.UNITS[0]["label"]]["re-estimated"]["ids"] = ["x"] * 4
        with self.assertRaises(FR.Failure) as cm:
            M.guardian(meta, scores, evs, 0.5)
        self.assertIn("is not on the test frames", str(cm.exception))

    def test_montecarlo_rows_label(self):
        """La regola di §6.4 nelle righe: entro 2 x s_MC (rapporto 2,5: fuori; 1,5: entro), s_MC in pp."""
        eff = {(n, M.PRIMARY_PATIENCE, m, e): {"per_unit": [2.5] + [1.5] * 11, "estimate": 0.5, "units": 12}
               for n in M.NETWORKS for m in BD.METRICS for e in BD.EFFECTS}
        scale = {(n, m, e): {"s_mc": 0.01, "abs_h_bar_half": 0.002} for n in M.NETWORKS for m in BD.METRICS for e in BD.EFFECTS}
        rows = M.montecarlo_rows(eff, scale, 2.0)
        first = rows[0]
        self.assertEqual(first[M.MC_COLUMNS.index("dev_s_mc_pp")], repr(1.0))
        self.assertEqual((first[M.MC_COLUMNS.index("ratio_to_dev_s_mc")], first[M.MC_COLUMNS.index("within_view_variability")]), (repr(2.5), "0"))
        self.assertEqual(rows[1][M.MC_COLUMNS.index("within_view_variability")], "1")

    def test_identifiers(self):
        meta, _, _ = self.structures()
        with self.assertRaises(FR.Failure) as cm:
            M.identifiers_of(meta)
        self.assertIn("8 identifiers", str(cm.exception))
        meta[2]["subject"] = np.array(["s1a"] * 4)
        with self.assertRaises(FR.Failure) as cm:
            M.identifiers_of(meta)
        self.assertIn("spans folds", str(cm.exception))


# ============================================================================ E: guardia delle letture

class TestEGuard(unittest.TestCase):
    BEFORE = list(F.REQUIRED_PATTERNS)
    AFTER = [x for x in F.REQUIRED_PATTERNS if x != M.FOLD_TEST_PATTERN]

    def setUp(self):
        self.d = Path(tempfile.mkdtemp(prefix="bn2x2eval-guard-"))
        self.addCleanup(shutil.rmtree, self.d, True)
        self.addCleanup(F.GUARD.update, active=False)
        self.base = self.d / "in"
        for rel in ("results/a/declared.csv", "results/a/other.csv", "results/schema/fold1_test.csv", "results/forbidden/x.csv", "delivery/c.json",
                    "results/ev/restricted/p4_N_fold1_seed42_test_scores.csv", "results/ev/restricted/p4_N_fold1_seed43_test_scores.csv"):
            q = self.base / rel
            q.parent.mkdir(parents=True, exist_ok=True)
            q.write_text("x")
        self.e00 = self.base / "results/ev/restricted/p4_N_fold1_seed42_test_scores.csv"
        self.cfg = {"read_guard": {"forbidden_paths": ["results/forbidden"]}}

    def activate(self, allowed, patterns, own=None):
        tmp = self.d / "tmp"
        tmp.mkdir(exist_ok=True)
        with mock.patch.object(tempfile, "tempdir", str(tmp)):
            M.guard_activate(self.cfg, self.base, allowed, patterns, self.base / "delivery" / "c.json", (self.d / "out",), [self.e00], own)

    def refused(self, rel, needle):
        with self.assertRaises(FR.Failure) as cm:
            (self.base / rel).read_text()
        self.assertIn(needle, str(cm.exception))

    def test_outside_the_declared_set_refused_before_opening(self):
        self.activate([self.base / "results" / "a" / "declared.csv", self.base / "results" / "schema", self.base / "results" / "ev"], self.BEFORE)
        self.assertEqual((self.base / "results/a/declared.csv").read_text(), "x")
        self.refused("results/a/other.csv", "an undeclared file under results/ or data/")
        self.refused("results/forbidden/x.csv", "a forbidden folder")
        self.refused("results/schema/fold1_test.csv", "a forbidden file name")
        self.assertTrue(F.GUARD["hits"])
        with self.assertRaises(FR.Failure) as cm:
            M.guard_hits("the test")
        self.assertIn("refused opens before the test", str(cm.exception))
        # dopo test_read_started: lo schema dei fold ammesso, i nomi dei file di punteggi di test ancora vietati
        self.activate([self.base / "results" / "a" / "declared.csv", self.base / "results" / "schema", self.base / "results" / "ev"], self.AFTER)
        self.assertEqual((self.base / "results/schema/fold1_test.csv").read_text(), "x")
        self.refused("results/a/other.csv", "an undeclared file")

    def test_test_score_names_refused_except_the_exact_e00_files(self):
        # un *_test_scores.csv non dichiarato dentro una cartella dichiarata: rifiutato prima dell'apertura
        self.activate([self.base / "results" / "ev"], self.BEFORE)
        self.refused("results/ev/restricted/p4_N_fold1_seed43_test_scores.csv", "a forbidden file name")
        # il file di E00 dichiarato si apre (deroga per identità del file)
        self.assertEqual(self.e00.read_text(), "x")
        self.activate([self.base / "results" / "ev"], self.AFTER)
        self.assertEqual(self.e00.read_text(), "x")
        self.refused("results/ev/restricted/p4_N_fold1_seed43_test_scores.csv", "a forbidden file name")

    def test_the_exception_lifts_only_the_names(self):
        # (d) il file di E00 dichiarato, regolare, si apre
        self.activate([self.base / "results" / "ev"], self.BEFORE)
        self.assertEqual(self.e00.read_text(), "x")
        F.GUARD["active"] = False
        # (b) lo stesso inode raggiunto da una cartella vietata (un collegamento simbolico: un solo collegamento fisico, il
        # percorso risolto è quello dichiarato, quindi i nomi sono derogati): scatta la regola della cartella vietata
        alias = self.base / "results" / "forbidden" / self.e00.name
        os.symlink(self.e00, alias)
        self.assertEqual(os.stat(self.e00).st_nlink, 1)
        self.activate([self.base / "results" / "ev", self.base / "results" / "forbidden"], self.BEFORE)
        with self.assertRaises(FR.Failure) as cm:
            alias.read_text()
        self.assertIn("a forbidden folder", str(cm.exception))
        F.GUARD["active"] = False
        # (a) il file di E00 dichiarato con un secondo collegamento fisico: la regola dei collegamenti resta, rifiutato
        os.link(self.e00, self.base / "results" / "a" / "second_link.csv")
        self.activate([self.base / "results" / "ev"], self.BEFORE)
        with self.assertRaises(FR.Failure) as cm:
            self.e00.read_text()
        self.assertIn("a file with more than one hard link", str(cm.exception))

    def test_a_declared_e00_file_under_another_case_refused(self):
        # su un file system che non distingue maiuscole e minuscole lo stesso file (stesso inode, un solo collegamento) si
        # apre anche con il nome in maiuscolo: il percorso risolto non è quello dichiarato, quindi nessuna deroga ai nomi
        upper = self.e00.with_name(self.e00.name.upper())
        if not upper.exists() or not os.path.samefile(upper, self.e00):
            self.skipTest(SKIPS["case"])
        self.activate([self.base / "results" / "ev"], self.BEFORE)
        with self.assertRaises(FR.Failure) as cm:
            upper.read_text()
        self.assertIn("a forbidden file name", str(cm.exception))
        self.assertEqual(self.e00.read_text(), "x")

    def test_a_hard_link_with_an_allowed_name_in_own_restricted_refused(self):
        # (c) in restricted/ della propria cartella, un nome ammesso che è un collegamento fisico a un altro file: rifiutato
        rdir = self.d / "out" / "run" / "restricted"
        rdir.mkdir(parents=True)
        name = f"{M.UNITS[0]['label']}{M.TEST_SUFFIX}"
        os.link(self.base / "results" / "a" / "other.csv", rdir / name)
        self.activate([], self.AFTER, own=rdir)
        with self.assertRaises(FR.Failure) as cm:
            (rdir / name).read_text()
        self.assertIn("a file with more than one hard link", str(cm.exception))

    def test_own_restricted_files_by_folder_identity_and_name(self):
        rdir = self.d / "out" / "run" / "restricted"
        rdir.mkdir(parents=True)
        self.activate([], self.AFTER, own=rdir)
        name = f"{M.UNITS[0]['label']}{M.TEST_SUFFIX}"
        import m2_writers as mw
        mw.write_all(rdir, {name: "x"}, newline="")                    # temporaneo «.<nome>.*.tmp» e nome finale
        self.assertEqual((rdir / name).read_text(), "x")
        with self.assertRaises(FR.Failure) as cm:
            (rdir / "other_test_scores.csv").write_text("x")
        self.assertIn("a forbidden file name", str(cm.exception))
        other = self.d / "out" / "elsewhere"
        other.mkdir()
        with self.assertRaises(FR.Failure) as cm:
            (other / name).write_text("x")
        self.assertIn("a forbidden file name", str(cm.exception))


# ============================================================================ F: copie dichiarate

def code_without_docstring(fn) -> str:
    f = ast.parse(inspect.getsource(fn)).body[0]
    if f.body and isinstance(f.body[0], ast.Expr) and isinstance(f.body[0].value, ast.Constant):
        f.body = f.body[1:]
    f.name = "f"
    return ast.unparse(f)


class TestFCopies(unittest.TestCase):
    def test_copies_differ_from_their_source_only_as_declared(self):
        for name, (src, subs) in M.COPIES.items():
            if subs is None:
                continue
            with self.subTest(copy=name):
                mod, fn = src.split(".")
                theirs = inspect.getsource(getattr(sys.modules[mod], fn))
                for a, b in subs:
                    self.assertEqual(theirs.count(a), 1, a)
                    theirs = theirs.replace(a, b)
                self.assertEqual(code_without_docstring(getattr(M, name)), code_without_docstring_text(theirs))

    def test_declared_hooks_are_every_none_of_the_module(self):
        tree = ast.parse((ROOT / M.THIS_FILE).read_text(encoding="utf-8"))
        nones = sorted(t.id for node in tree.body if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant) and node.value.value is None
                       for t in node.targets if isinstance(t, ast.Name))
        self.assertEqual(nones, sorted(M.MY_HOOKS))

    def test_definitions_import_without_tensorflow_or_project_modules(self):
        tree = ast.parse((ROOT / "scripts/pad_bn_factorial_definitions.py").read_text(encoding="utf-8"))
        mods = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
        mods |= {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
        self.assertEqual(mods, {"math", "numpy"})


def code_without_docstring_text(text: str) -> str:
    f = ast.parse(text).body[0]
    if f.body and isinstance(f.body[0], ast.Expr) and isinstance(f.body[0].value, ast.Constant):
        f.body = f.body[1:]
    f.name = "f"
    return ast.unparse(f)


# ============================================================================ G: TensorFlow

REAL_INSTALL = M.BT.install


class TestGTensorFlow(unittest.TestCase):
    def setUp(self):
        if not has("tensorflow"):
            self.skipTest(SKIPS["tensorflow"])
        import tensorflow as tf
        try:                                            # solo CPU, 10 + 10 thread (la regola dei comandi)
            tf.config.threading.set_intra_op_parallelism_threads(10)
            tf.config.threading.set_inter_op_parallelism_threads(10)
            tf.config.set_visible_devices([], "GPU")
        except RuntimeError:
            pass
        self.tf = tf
        self.d = Path(tempfile.mkdtemp(prefix="bn2x2eval-tf-"))
        self.addCleanup(shutil.rmtree, self.d, True)
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(3)
        x = tf.keras.Input((4, 4, 1))
        h = tf.keras.layers.Conv2D(2, 3, padding="same", name="conv")(x)
        h = tf.keras.layers.BatchNormalization(name="bn_a")(h)
        h = tf.keras.layers.Flatten()(h)
        h = tf.keras.layers.Dense(3, name="dense")(h)
        h = tf.keras.layers.BatchNormalization(name="bn_b")(h)
        out = tf.keras.layers.Dense(2, activation="softmax", name="output")(h)
        self.model = tf.keras.Model(x, out)
        self.path = self.d / "m.keras"
        self.model.save(self.path)
        self.wsha = sha(self.path.read_bytes())
        r = np.random.default_rng(5)
        self.inst = {"bn_a": (r.random(2).astype(np.float32), (r.random(2) + 0.5).astype(np.float32)),
                     "bn_b": (r.random(3).astype(np.float32), (r.random(3) + 0.5).astype(np.float32))}
        self.u = {"trial": M.ARCH, "network": "LivenessNet", "label": "tiny"}
        self.X = (r.random((5, 4, 4, 1)) * 255).astype(np.uint8)

    def ctx(self, inst):
        c = M.Ctx()
        c.orders = {M.ARCH: {"LivenessNet": ["bn_a", "bn_b"]}}
        c.checkpoints = {"tiny": self.path}
        c.states = {"tiny": {"_weights": self.wsha, "E10": {"installed": inst}}}
        c.batch, c.sg = 2, 1e-4
        return c

    def test_score_unit_applies_the_statistics_to_a_copy(self):
        with mock.patch.object(M, "CHECK_LOADED", lambda m, c, n: None):
            res = M.score_unit(self.ctx(self.inst), self.u, ("E10",), self.X, "tiny test")
        ref = self.tf.keras.models.load_model(self.path)
        for n, (mean, var) in self.inst.items():
            ref.get_layer(n).moving_mean.assign(mean)
            ref.get_layer(n).moving_variance.assign(var)
        import nuaa_bn_recalibration as BR
        want = np.asarray(BR.forward(ref, self.X, 2, scores=True)["p"], np.float64)[:, 1]
        self.assertTrue(np.array_equal(res["E10"]["p"], want))
        self.assertEqual(res["E10"]["non_finite"], 0)
        self.assertEqual(sha(self.path.read_bytes()), self.wsha)

    def test_non_finite_counted_not_refused(self):
        bad = {k: (m, np.full_like(v, -10.0)) for k, (m, v) in self.inst.items()}
        with mock.patch.object(M, "CHECK_LOADED", lambda m, c, n: None):
            res = M.score_unit(self.ctx(bad), self.u, ("E10",), self.X, "tiny test")
        self.assertEqual(res["E10"]["non_finite"], len(self.X))

    def refused(self, needle, inst=None, ctx_over=None, **patches):
        c = self.ctx(inst or self.inst)
        for k, v in (ctx_over or {}).items():
            setattr(c, k, v)
        with contextlib.ExitStack() as st:
            st.enter_context(mock.patch.object(M, "CHECK_LOADED", lambda m, c_, n: None))
            for target, v in patches.get("_patches", []):
                st.enter_context(mock.patch.object(target[0], target[1], v))
            with self.assertRaises(FR.Failure) as cm:
                M.score_unit(c, self.u, ("E10",), self.X, "tiny test")
        self.assertIn(needle, str(cm.exception))

    def snapshot_changing(self, call: int):
        real = M.BR.snapshot_weights
        n = [0]

        def snap(model):
            n[0] += 1
            s = real(model)
            if n[0] == call:
                s = dict(s)
                k = next(iter(s))
                s[k] = b"changed"
            return s
        return snap

    def test_internal_checks_of_score_unit(self):
        self.refused("the in-memory copy differs from the checkpoint", _patches=[((M.BR, "snapshot_weights"), self.snapshot_changing(2))])
        self.refused("the checkpoint model changed while the copies were scored", _patches=[((M.BR, "snapshot_weights"), self.snapshot_changing(4))])
        self.refused("the checkpoint file changed while it was scored", _patches=[((M, "sha256_file"), lambda p: "0" * 64)])
        self.refused("the softmax of the logits differs", ctx_over={"sg": -1.0})

        def install_and_touch(copy, installed):
            out = REAL_INSTALL(copy, installed)
            k = copy.get_layer("dense").kernel
            k.assign(k.numpy() + 1.0)
            return out
        self.refused("tiny test E10: trained tensors changed: dense/", _patches=[((M.BT, "install"), install_and_touch)])

        def forward_shape(model, X, batch, scores=True):
            return {"p": np.zeros((len(X), 3)), "z": np.zeros((len(X), 3))}
        self.refused("probabilities or logits of the wrong shape", _patches=[((M.BR, "forward"), forward_shape)])

        def forward_range(model, X, batch, scores=True):
            return {"p": np.full((len(X), 2), 1.5), "z": np.zeros((len(X), 2))}
        self.refused("finite probabilities outside [0, 1]", _patches=[((M.BR, "forward"), forward_range)])

    def test_wrong_layer_shape_refused(self):
        bad = dict(self.inst)
        bad["bn_a"] = (np.zeros(3, np.float32), np.ones(3, np.float32))
        with mock.patch.object(M, "CHECK_LOADED", lambda m, c, n: None):
            with self.assertRaisesRegex(ValueError, "shape"):
                M.score_unit(self.ctx(bad), self.u, ("E10",), self.X, "tiny test")


# ============================================================================ I: generatore della configurazione

class TestIMakeConfig(unittest.TestCase):
    """Gli arresti di delivery/bn2x2eval/make_config.py su cartelle sintetiche (ROOT del modulo sostituita): la
    rigenerazione delle configurazioni dei run con il make_config.py registrato del 2x2 è sostituita da un finto (richiede
    i file reali: dichiarato nel docstring della suite)."""

    def setUp(self):
        spec = importlib.util.spec_from_file_location("make_config_bn2x2eval", ROOT / "delivery" / "bn2x2eval" / "make_config.py")
        self.mc = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.mc)
        self.d = Path(tempfile.mkdtemp(prefix="bn2x2eval-mc-"))
        self.addCleanup(shutil.rmtree, self.d, True)
        patcher = mock.patch.object(self.mc, "ROOT", self.d)
        patcher.start()
        self.addCleanup(patcher.stop)

    def put(self, rel, data):
        q = self.d / rel
        q.parent.mkdir(parents=True, exist_ok=True)
        q.write_bytes(data if isinstance(data, bytes) else data.encode())
        return q

    def stops(self, fn, needle):
        with self.assertRaises(SystemExit) as cm:
            fn()
        self.assertIn(needle, str(cm.exception))

    def trial(self, t=M.ARCH, status="PASS", published=True, same=True):
        for pp, rid in self.mc.TRIAL_RUNS[t].items():
            st = json.dumps({"status": status, "run_id": rid, "config_sha256": "c" * 64, "public_sha256sums_sha256": "p" * 64,
                             "restricted_sha256sums_sha256": "r" * 64}).encode()
            self.put(f"results/{t}/{rid}/status.json", st)
            if published:
                self.put(f"{self.mc.TRIAL_MAKE[t][2]}/runs/{rid}/status.json", st if same else st + b" ")

    def test_trial_runs(self):
        with mock.patch.object(self.mc, "regenerated_sha", lambda t, s: "c" * 64):
            self.trial()
            self.assertEqual(sorted(self.mc.trial_runs(M.ARCH)), ["12", "4"])
            self.trial(status="FAIL")
            self.stops(lambda: self.mc.trial_runs(M.ARCH), "not a PASS")
            shutil.rmtree(self.d / self.mc.TRIAL_MAKE[M.ARCH][2])
            self.trial(published=False)
            self.stops(lambda: self.mc.trial_runs(M.ARCH), "the published record of the run")
            self.trial(same=False)
            self.stops(lambda: self.mc.trial_runs(M.ARCH), "status.json differs from the published record of the run")
        self.trial()
        with mock.patch.object(self.mc, "regenerated_sha", lambda t, s: "0" * 64):
            self.stops(lambda: self.mc.trial_runs(M.ARCH), "differs from the one recorded in its status.json")

    def test_evaluations_public_sums(self):
        for k, folder in self.mc.EVAL_FOLDERS.items():
            sums = self.put(f"{folder}/public/SHA256SUMS", "0" * 64 + "  units.csv\n")
            self.put(f"{folder}/status.json", json.dumps({"public_sha256sums_sha256": sha(sums.read_bytes()) if k == "archeval" else "1" * 64,
                                                          "restricted_sha256sums_sha256": "r" * 64}))
        self.stops(self.mc.evaluations, "public SHA256SUMS differs from status.json")

    def registration_tree(self, trial_status="PASS", local_differs=False):
        for k, r in self.mc.REGISTRATIONS.items():
            lines = []
            st = json.dumps({"status": trial_status, "config_sha256": "c" * 64, "run_id": "x"}).encode()
            for path, local in r["files"].items():
                b = st if path == r["trial"] else (b"c" if path == r["configuration"] else f"{path}".encode())
                h = sha(b) if path != r["configuration"] else "c" * 64
                lines.append(f"{h}  {path}\n")
                if local is not None:
                    self.put(local, b + (b" " if local_differs and path != r["trial"] else b""))
            self.put(f"{r['local']}/SHA256SUMS", "".join(lines))

    def test_registrations(self):
        with mock.patch.object(self.mc, "pr_head", lambda pr: "a" * 40):
            self.registration_tree(local_differs=True)
            self.stops(self.mc.registrations, "differs from the line")
            self.registration_tree(trial_status="FAIL")
            self.stops(self.mc.registrations, "the trial is not a PASS with the registered configuration")
            self.registration_tree()
            self.assertEqual(sorted(self.mc.registrations()), ["43", "44"])

    def test_pr_head(self):
        self.put(f"{self.mc.TRIAL_MAKE[M.ARCH][2]}/RESULTS.md", "registered with pull request #43 (commit\n`" + "a" * 40 + "`; open)")
        self.put(f"{self.mc.TRIAL_MAKE[M.ANET][2]}/RESULTS.md", "no head here")
        self.assertEqual(self.mc.pr_head("43"), "a" * 40)
        self.stops(lambda: self.mc.pr_head("44"), "PR #44: no head commit in")

    def test_main_does_not_overwrite_without_force(self):
        out = self.put("cfg.json", "{}\n")
        with mock.patch.object(self.mc, "OUT", out), mock.patch.object(self.mc, "doc", lambda: {"x": 1}), \
                mock.patch.object(sys, "argv", ["make_config.py"]), contextlib.redirect_stdout(io.StringIO()) as o:
            rc = self.mc.main()
        self.assertEqual(rc, 1)
        self.assertIn("exists and differs: pass --force to rewrite it", o.getvalue())
        self.assertEqual(out.read_text(), "{}\n")


# ============================================================================ H: lanciatore

FAKE_COMMAND = """import os, sys
print("fake", sys.argv[1])
if sys.argv[1] == "evaluate" and os.environ.get("FAKE_START", "1") == "1":
    print("== evaluation 20990101-BN2X2EVAL-abc1234")
sys.exit(int(os.environ.get("FAKE_RC_" + sys.argv[1].replace("-", "_"), "0")))
"""


class TestHLaunch(unittest.TestCase):
    def setUp(self):
        if shutil.which("zsh") is None:
            self.skipTest(SKIPS["zsh"])
        self.tmp = Path(tempfile.mkdtemp(prefix="bn2x2eval-launch-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.repo = self.tmp / "repo"
        for d in ("scripts", "delivery/bn2x2eval", ".venv/bin"):
            (self.repo / d).mkdir(parents=True)
        shutil.copy2(ROOT / LAUNCH, self.repo / LAUNCH)
        (self.repo / "scripts" / "pad_bn_factorial_eval.py").write_text(FAKE_COMMAND, encoding="utf-8")
        os.symlink(sys.executable, self.repo / ".venv" / "bin" / "python")
        self.logs = self.tmp / "logs"

    def launch(self, cmd, attempt="1", nice=0, battery=False, dirty=0, log_dir=None, **env_extra):
        fake = self.tmp / "fakebin"
        fake.mkdir(exist_ok=True)
        source = "Battery Power" if battery else "AC Power"
        tools = {"pmset": f"if [ \"$2\" = batt ]; then echo \"Now drawing from '{source}'\"; else echo ' powermode 0'; fi",
                 "ps": f"echo '  {nice}'", "caffeinate": "shift; exec \"$@\"", "sw_vers": "echo 'ProductName: test'", "top": "echo 'CPU usage: 1%'",
                 "memory_pressure": "echo 'free percentage: 50%'", "getconf": "echo /nonexistent",
                 "git": ("case \"$1 $2\" in 'rev-parse --show-toplevel') pwd;; 'rev-parse --short=7') echo abc1234;; "
                         f"'status --porcelain') i=0; while [ $i -lt {dirty} ]; do echo ' M x'; i=$((i+1)); done;; esac")}
        for k, v in tools.items():
            (fake / k).write_text(f"#!/bin/sh\n{v}\n", encoding="utf-8")
            (fake / k).chmod(0o755)
        env = {k: v for k, v in os.environ.items() if not k.startswith("TF_NUM_") and not k.startswith("BN2X2EVAL_")}
        env["PATH"] = f"{fake}{os.pathsep}{env.get('PATH', '')}"
        env["ZDOTDIR"] = str(fake)
        env["BN2X2EVAL_LOG_DIR"] = str(log_dir or self.logs)
        if attempt:
            env["BN2X2EVAL_ATTEMPT"] = attempt
        env.update(env_extra)
        return subprocess.run(["zsh", LAUNCH, cmd], cwd=self.repo, env=env, capture_output=True, text=True, timeout=120)

    def test_evaluate_launched_after_check_inputs(self):
        r = self.launch("evaluate")
        self.assertEqual(r.returncode, 0, r.stderr)
        c = (self.logs / "evaluate-attempt1-conditions.txt").read_text()
        for line in ("check-inputs exit 0", "evaluate exit 0", "== command", "--attempt 1 --i-am-authorized"):
            self.assertIn(line, c)
        self.assertNotIn("--second-reading", c)
        self.assertIn("fake evaluate", (self.logs / "evaluate-attempt1.console.log").read_text())

    def test_refusals_leave_the_attempt_free(self):
        for kw, needle in (({"nice": 5}, "the nice value is not 0"), ({"battery": True}, "needs the power adapter"),
                           ({"dirty": 2}, "the work tree is not clean"), ({"FAKE_RC_check_inputs": "1"}, "check-inputs failed")):
            with self.subTest(needle=needle):
                shutil.rmtree(self.logs, True)
                r = self.launch("evaluate", **kw)
                self.assertEqual(r.returncode, 1)
                self.assertIn(needle, r.stderr)
                self.assertFalse((self.logs / "evaluate-attempt1-conditions.txt").exists())
                self.assertEqual(len(list(self.logs.glob("evaluate-attempt1-not-launched-*-conditions.txt"))), 1)

    def test_evaluate_refused_before_its_folder(self):
        r = self.launch("evaluate", FAKE_START="0", FAKE_RC_evaluate="1")
        self.assertEqual(r.returncode, 1)
        self.assertIn("refused before creating its folder", r.stderr)
        self.assertFalse((self.logs / "evaluate-attempt1-conditions.txt").exists())

    def test_usage_errors(self):
        self.assertEqual(self.launch("evaluate", attempt="").returncode, 9)
        self.assertEqual(self.launch("other").returncode, 9)
        self.assertEqual(self.launch("check-inputs", log_dir=self.repo / "logs").returncode, 9)
        r = self.launch("check-inputs", nice=0)
        self.assertEqual(r.returncode, 0, r.stderr)


if __name__ == "__main__":
    # opzioni di unittest ammesse e i nomi dei test (Classe o Classe.metodo: la campagna di mutazioni ne esegue uno)
    unittest.main(argv=[sys.argv[0]] + [a for a in sys.argv[1:] if a in ("-v", "--verbose", "-f") or re.fullmatch(r"Test\w+(\.test_\w+)?", a)])
