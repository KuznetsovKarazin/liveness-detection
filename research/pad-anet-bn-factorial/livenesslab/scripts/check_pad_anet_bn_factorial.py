"""
Test di scripts/pad_anet_bn_factorial.py (la ristima BN 2x2 di PROTOCOL.md §4 estesa alle tre AttackNet), offline e
sintetici: nessun checkpoint, frame o punteggio vero è letto. Le parti del motore registrato che girano invariate sono
provate dalla sua suite (scripts/check_pad_arch_bn_factorial.py); qui si provano le parti nuove o ridefinite e la prova
completa con le tre AttackNet.

Livelli:
  - senza TensorFlow (A, E, H): il motore caricato (SHA-256, sostituzioni contate, differenza dal file registrato solo
    nelle righe dichiarate, modulo registrato intatto), costanti, ambiti e tetti di make_config, controllo delle unità,
    ricetta di anet_trainer letta con l'AST, composizione delle stime (uguale a quella di LivenessNet nel motore), file
    fissati dei run genitori senza i risultati della valutazione C2, il lanciatore;
  - con TensorFlow su CPU (B, C, D, Z): configurazione generata e rifiuti, struttura delle tre AttackNet minuscole (8x8)
    e i suoi rifiuti, percorso sul grafo (uguale al sotto-modello bit per bit; su LivenessNet uguale al percorso a catena
    del motore registrato bit per bit, maschere comprese; ordine degli ingressi di Concatenate; un'uscita usata dal
    bersaglio tenuta), maschere, conteggi e riuso, misura su modelli minuscoli, e la prova completa nel mondo sintetico
    della suite dei run ANETRUN (check_pad_anet_run.World) con run genitori sintetici scritti qui nel formato ANETRUN
    (veri checkpoint minuscoli delle tre AttackNet con pesi casuali e statistiche mobili perturbate): PASS, controlli,
    celle, stati ricostruiti dai file riservati, e i casi d'arresto delle parti nuove (topologia, E00 lungo il grafo,
    maschere, duplicati, determinismo, unità fuori dal piano, codice fissato, nota congelata cambiata, thread della
    preregistrazione, guardia su results/aneteval e sulle cartelle di delivery/ con metriche di test, rifiuti prima della
    cartella, check-inputs).
Classi e mondi sintetici riusati per importazione: check_pad_arch_bn_factorial (aiuti, TestHLaunch), check_pad_anet_run
(World, base_hooks), check_pad_anet_comparison (architettura di riferimento). Le cartelle temporanee stanno in TMPDIR,
fuori dalla radice del repository. Nulla è scritto nel repository (controllo finale su results/anetbn2x2,
delivery/anetbn2x2 e sul primo livello di results/, data/ ed export/).

  .venv/bin/python -I -B scripts/check_pad_anet_bn_factorial.py [--verbose] [-f]
"""
import ast
import contextlib
import difflib
import hashlib
import importlib.util
import io
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
import warnings
from pathlib import Path

import numpy as np

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
HERE = Path(__file__).resolve()
# ANETBN2X2_SUITE_WITHOUT_TF=1 simula una macchina senza TensorFlow e Keras (i loro import falliscono): serve a provare i
# salti dichiarati dove TensorFlow non c'è
WITHOUT_TF = os.environ.get("ANETBN2X2_SUITE_WITHOUT_TF") == "1"
if WITHOUT_TF:
    sys.modules["tensorflow"] = None
    sys.modules["keras"] = None
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
import check_pad_anet_comparison as CAC  # noqa: E402
import check_pad_anet_run as CNR  # noqa: E402
import check_pad_arch_bn_factorial as CBF  # noqa: E402
import nuaa_bn_recalibration as BR  # noqa: E402
import nuaa_folds_run as FR  # noqa: E402
import nuaa_session_ablation_run as SR  # noqa: E402
import pad_anet_bn_factorial as A  # noqa: E402
import pad_anet_comparison as C  # noqa: E402
import pad_anet_models as AN  # noqa: E402
import pad_anet_run as NR  # noqa: E402
import pad_arch_comparison as PAC  # noqa: E402
import pad_arch_models as AM  # noqa: E402
import pad_arch_run as R  # noqa: E402

E = A.E
ROOT = A.ROOT
RANDRANGE_WARNING = CBF.RANDRANGE_WARNING
MAKE_CONFIG = HERE.parents[1] / "delivery" / "anetbn2x2" / "make_config.py"
PLAN = HERE.parents[1] / "delivery" / "pad-attacknet-comparison" / "plan"
MISSING_INPUT = {"reference architecture": "src/livedetection/src/architectures.py (the AttackNets of the reference code) is not present",
                 "tensorflow": "TensorFlow or Keras is not installed: the tests that build, re-estimate or score a Keras model, and those that "
                               "generate a configuration (the Keras module is pinned by SHA-256), are skipped",
                 "macOS tools": "zsh, caffeinate, pmset, sw_vers, top, memory_pressure or git is missing: the tests of launch.zsh are skipped",
                 "delivered plan": "delivery/pad-attacknet-comparison/plan (run_order.csv and run_matrix.csv of PR A) is not present"}
TF_AVAILABLE = (not WITHOUT_TF) and importlib.util.find_spec("tensorflow") is not None and importlib.util.find_spec("keras") is not None
STATE = {"commit": "abcdef0", "dirty": False}
DATE = "20261123"
SHAPE = (8, 8, 3)
U1 = {"run": "anet_v1_p4", "network": "AttackNetV1", "fold": 1, "seed": 42}
U2 = {"run": "anet_v2_1_p4", "network": "AttackNetV2_1", "fold": 1, "seed": 42}
U3 = {"run": "anet_v2_2_p4", "network": "AttackNetV2_2", "fold": 1, "seed": 42}
U12 = {"run": "anet_v1_p12", "network": "AttackNetV1", "fold": 1, "seed": 42}
UNITS_ALL = [U1, U2, U3, U12]
# scritti per esteso, non copiati dal codice
SUITE_PATTERNS = ["fold[0-9]*_test.csv", "*_test_scores.csv", "*scores_test*", "*test*_scores*"]
DELIVERY_TEST_RESULTS = ["delivery/pad-arch-eval-results", "delivery/pad-attacknet-eval-results", "delivery/pad-arch-score-results",
                         "delivery/pad-arch-session-results", "delivery/pad-arch-eval-paper", "delivery/pad-attacknet-eval-paper"]
RATES = {"AttackNetV1": {"dropout1": 0.25, "dropout2": 0.25, "dropout_dense": 0.5},
         "AttackNetV2_1": {"dropout1": 0.5, "dropout2": 0.5, "dropout_dense": 0.5},
         "AttackNetV2_2": {"dropout1": 0.25, "dropout2": 0.25, "dropout_dense": 0.5}}


def suite_guard():
    """La guardia di tutta la suite (nel motore privato): results/archeval e results/aneteval del repository e i nomi vietati."""
    E.install_guard([ROOT / "results" / "archeval", ROOT / "results" / "aneteval"], SUITE_PATTERNS, link_exempt=E.link_exempt_paths())


def skip_missing(test: unittest.TestCase, what: str):
    test.skipTest(f"missing input: {MISSING_INPUT[what]}")


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def load_make_config():
    spec = importlib.util.spec_from_file_location("make_config_anetbn2x2", MAKE_CONFIG)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


MC = load_make_config()


def tf():
    return CBF.tf()


def need_tf(test):
    if not TF_AVAILABLE:
        skip_missing(test, "tensorflow")


def need_arch(test):
    need_tf(test)
    if not CAC.REF_ARCH.is_file():
        skip_missing(test, "reference architecture")


def anet(net: str, seed: int = 1):
    t = tf()
    t.keras.utils.set_random_seed(seed)
    return AN.build(net, SHAPE, CAC.ref_arch())


def frames(n: int = 21, seed: int = 4) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 256, (n,) + SHAPE, dtype=np.uint8)


def digests(n: int, prefix: str = "k") -> list:
    return [E.frame_digest(f"{prefix}{i:04d}") for i in range(n)]


def dropout_cfg() -> dict:
    return {"dropout": {"networks": json.loads(json.dumps(A.EXPECTED_DROPOUT))}}


def stats_equal(a: dict, b: dict, keys=("mean64", "var64", "mean32", "var32")) -> bool:
    return all(np.asarray(a[n][k]).tobytes() == np.asarray(b[n][k]).tobytes() for n in b for k in keys)


def moments_equal(a: dict, b: dict) -> bool:
    return all(a[n].n == b[n].n and all(x.tobytes() == y.tobytes() for x, y in zip(a[n].result(), b[n].result())) for n in b)


@contextlib.contextmanager
def patched(pairs):
    """Attributi sostituiti (pairs: (oggetto, {nome: valore})), ripristinati all'uscita."""
    saved = [(m, k, getattr(m, k)) for m, d in pairs for k in (d or {})]
    try:
        for m, d in pairs:
            for k, v in (d or {}).items():
                setattr(m, k, v)
        yield
    finally:
        for m, k, v in saved:
            setattr(m, k, v)


def injected(e=None, **mods):
    """Punti d'iniezione del motore privato (e) e dei moduli riusati (r, br, sr, fr, c, p, n)."""
    table = {"r": R, "br": BR, "sr": SR, "fr": FR, "c": C, "p": PAC, "n": NR}
    return patched([(E, e)] + [(table[k], v) for k, v in mods.items()])


@contextlib.contextmanager
def guard_off():
    active = E.GUARD["active"]
    E.GUARD["active"] = False
    try:
        yield
    finally:
        E.GUARD["active"] = active


def world():
    with guard_off():                          # il mondo scrive lo schema dei fold (fold<k>_test.csv): la prova non lo legge mai
        return CNR.world()


# ============================================================================ mondo sintetico e run genitori ANETRUN

class Env:
    """check_pad_anet_run.World più: la struttura del repository che make_config.py si aspetta (delivery/anetrun/
    pad_anet_run.json, scripts/pad_anet_run.py e il motore registrato) sotto la radice degli ingressi, i sei run ANETRUN
    sintetici sotto results/anetrun (le unità di UNITS_ALL con veri checkpoint minuscoli, file del dev e statistiche
    scritti con pad_arch_run) e una nota fissata."""

    def __init__(self):
        self.w = world()
        self.base, self.tmp = self.w.base, self.w.tmp
        self.hooks = CNR.base_hooks(self.w)
        self.run_cfg = self.base / "delivery" / "anetrun" / "pad_anet_run.json"
        self.run_cfg.parent.mkdir(parents=True, exist_ok=True)
        (self.base / "scripts").mkdir(exist_ok=True)
        for f in A.CODE_FILES:
            shutil.copy2(ROOT / f, self.base / f)
        (self.tmp / "cfg").mkdir(exist_ok=True)
        self.note = self.tmp / "cfg" / "NOTE.md"
        self.note.write_text("# frozen note (synthetic)\n", encoding="utf-8")
        self.parents_built = False
        self.n_fit = None
        self.vt = self.tmp / "trial_tmp"
        self.vt.mkdir(exist_ok=True)
        self.sync()

    def sync(self):
        """La configurazione ANETRUN del mondo copiata dove la cerca make_config; se è cambiata, run genitori risigillati."""
        b = self.w.anet_cfg.read_bytes()
        if not self.run_cfg.exists() or self.run_cfg.read_bytes() != b:
            self.run_cfg.write_bytes(b)
            if self.parents_built:
                for r in MC.PARENT_IDS:
                    self.reseal(r)

    def hooked(self, **extra):
        h = {k: dict(v) for k, v in self.hooks.items()}
        for k, v in extra.items():
            h[k] = {**h.get(k, {}), **v}
        return h

    def inputs(self):
        cfg_run, _ = NR.load_config(self.run_cfg)
        with CNR.injected(**self.hooks):
            pins = A.load_pins(cfg_run, self.base)
            inp = PAC.load_inputs(pins.cfg_pr, pins.pcfg, self.base)
        return cfg_run, pins, inp

    def run_dir(self, r: str) -> Path:
        return self.base / "results" / "anetrun" / MC.PARENT_IDS[r]

    def build_parents(self):
        self.sync()
        if self.parents_built:
            return
        t = tf()
        cfg_run, pins, inp = self.inputs()
        store = FR.FrameStore(inp, inp.X_extracted, inp.extracted_keys)
        for r in MC.PARENT_IDS:
            (self.run_dir(r) / "restricted").mkdir(parents=True, exist_ok=True)
            for k, u in enumerate([x for x in UNITS_ALL if x["run"] == r]):
                self.write_unit(t, cfg_run, pins, inp, store, self.run_dir(r) / "restricted", u, seed=10 * k + len(r))
            self.reseal(r)
        self.parents_built = True

    def reseal(self, r: str):
        run = self.run_dir(r)
        sums = CBF.CPA.write_sums(run / "restricted")
        st = {"run_id": MC.PARENT_IDS[r], "run": r, "status": "PASS", "config_sha256": sha(self.run_cfg.read_bytes()),
              "restricted_sha256sums_sha256": sums}
        (run / "status.json").write_text(json.dumps(st, indent=1) + "\n", encoding="utf-8")

    def unit_file(self, u: dict, suffix: str) -> Path:
        return self.run_dir(u["run"]) / "restricted" / f"{PAC.training_name(u['network'], u['fold'], u['seed'])}{suffix}"

    @contextlib.contextmanager
    def altered_card(self, u: dict, mutate):
        self.build_parents()
        p = self.unit_file(u, "_card.json")
        b = p.read_bytes()
        card = json.loads(b)
        mutate(card)
        p.write_text(json.dumps(card, indent=1) + "\n", encoding="utf-8")
        self.reseal(u["run"])
        try:
            yield
        finally:
            p.write_bytes(b)
            self.reseal(u["run"])

    def write_unit(self, t, cfg_run, pins, inp, store, rdir: Path, u: dict, seed: int):
        net, fold = u["network"], u["fold"]
        name = PAC.training_name(net, fold, u["seed"])
        fit, dev = BR.frames(store, inp, "fitting", "arm_b", fold), BR.frames(store, inp, "dev", "arm_b", fold)
        self.n_fit = len(fit["X"])
        t.keras.backend.clear_session()
        model = CBF.perturb(anet(net, seed), seed)
        C.check_loaded(model, pins.cfg_c5, net)
        path = rdir / f"{name}.keras"
        model.save(path)
        w = sha(path.read_bytes())
        orig = BR.load_model(path, w)
        order = AN.bn_order(net)
        ev_o, _ = BR.evaluate(orig, dev, 16, "ordinary")
        copy = t.keras.models.clone_model(orig)
        copy.set_weights(orig.get_weights())
        stats = R.reestimate(copy, fit, order, 16)
        fit_after, final = BR.evaluate(copy, fit, 16, "fitting after", layers=order)
        dev_after, _ = BR.evaluate(copy, dev, 16, "dev after")
        cons = BR.consistency(stats, final, 1e-4, 1e-6)
        res = {"stats": stats, "cons": cons, "changes": {n: BR.change_summary(stats[n], 1e-3) for n in order},
               "fitting_after": {k: fit_after[k] for k in ("accuracy", "val_loss", "auroc", "n")}}
        rec = {"name": name, "network": net, "fold": fold, "seed": u["seed"], "weights_sha256": w}
        so, _ = R.dev_state(dev, ev_o["p"][:, 1], ev_o["z"], "ordinary", name)
        sr, _ = R.dev_state(dev, dev_after["p"][:, 1], dev_after["z"], "re-estimated", name)
        doc = R.stats_doc(rec, res, sr, order, cfg_run)
        doc["dev_ordinary"] = so
        (rdir / f"{name}_bn_statistics.json").write_text(PAC.json_text(doc, "stats"), encoding="utf-8")
        for state, ev, summ in (("ordinary", ev_o, so), ("re-estimated", dev_after, sr)):
            rows = R.score_rows(rec, state, dev, ev["p"][:, 1], ev["z"], summ)
            (rdir / f"{name}_dev_{state}.csv").write_text(FR.csv_text(R.SCORE_COLUMNS, rows), encoding="utf-8", newline="")
        card = {"network": net, "arch": net, "fold": fold, "train_seed": u["seed"], "early_stopping_patience": A.PARENT_RUNS[u["run"]],
                "weights_sha256": w, "restored_epoch": 2 + seed % 3, "n_fitting": len(fit["X"]), "batch": 16, "run": u["run"],
                "fitting_keys_sha256": BR.keys_sha(fit["rows"]), "dev_keys_sha256": BR.keys_sha(dev["rows"])}
        (rdir / f"{name}_card.json").write_text(json.dumps(card, indent=1) + "\n", encoding="utf-8")
        (rdir / f"{name}_dev_scorer.csv").write_text("not opened by the trial\n", encoding="utf-8")

    def card(self, u: dict) -> dict:
        return json.loads(self.unit_file(u, "_card.json").read_text())

    def config(self, units=None, report=True, storage="memmap", duplicate="all", mc=tuple(A.P4_RUNS), note=True, mem=1000.0, cap=60,
               mutate=None, path=None) -> Path:
        self.build_parents()
        a = types.SimpleNamespace(note=None, cap_minutes=cap, storage=storage, report="yes" if report else "no", duplicate_check=duplicate,
                                  mc_runs=",".join(mc) if mc else "", memory_limit_gb=mem)
        units = units or [U1]
        doc = MC.build(self.base, "custom", sorted(units, key=lambda u: u["fold"]), a)
        doc["ema"] = {"updates_per_epoch": math.ceil(self.n_fit / 16), "fitting_frames": self.n_fit, "train_batch": 16, "momentum": 0.99}
        doc["analysis"]["path"] = str(self.note)
        doc["analysis"]["sha256"] = sha(self.note.read_bytes()) if note else None
        if mutate:
            mutate(doc)
        p = path or (self.tmp / "cfg" / "anetbn2x2.json")
        p.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
        return p

    def argv(self, cfg: Path, cmd="trial", out=None, attempt=None, extra=(), official=False) -> list:
        a = [cmd, "--config", str(cfg), "--input-root", str(self.base)]
        if cmd == "trial":
            a += ["--out-root", str(out or (self.tmp / "runs"))] + ([] if official else ["--unofficial-out-root"]) + ["--date", DATE, "--i-am-authorized"]
        if attempt is not None:
            a += ["--attempt", str(attempt)]
        return a + list(extra)

    def run(self, cfg: Path, cmd="trial", out=None, f=None, extra=(), attempt=None, argv=None, tmpdir=None, **mods) -> tuple:
        out = out or Path(tempfile.mkdtemp(prefix="runs-", dir=self.tmp))
        fh = {"REPO_STATE": lambda root: dict(STATE), "TF_MODULE": tf, "REPO_PARENT": self.tmp / "not_the_repository_parent", **(f or {})}
        buf_o, buf_e = io.StringIO(), io.StringIO()
        saved_tmp = tempfile.tempdir
        tempfile.tempdir = str(tmpdir or self.vt)
        try:
            with CNR.injected(**self.hooked(**mods)), injected(e=fh), contextlib.redirect_stdout(buf_o), contextlib.redirect_stderr(buf_e):
                rc = A.main(argv or self.argv(cfg, cmd, out, attempt, extra))
        finally:
            tempfile.tempdir = saved_tmp
            A.PARENT.cfg_c5 = None
            suite_guard()
        folder = next(iter(sorted(out.iterdir())), None) if out.is_dir() else None
        return rc, buf_o.getvalue(), buf_e.getvalue(), folder

    def close(self):
        if hasattr(self.w, "close"):
            self.w.close()


ENV = None


def env() -> Env:
    global ENV
    if ENV is None:
        ENV = Env()
    return ENV


def stale_left() -> list:
    return E.stale_views(env().vt) if ENV is not None else []


read_csv = CBF.read_csv


# ============================================================================ A. motore, costanti, ambiti, stime (senza TensorFlow)

class TestAEngine(unittest.TestCase):
    def test_engine_is_the_registered_file(self):
        self.assertEqual(sha(A.ENGINE_PATH.read_bytes()), A.ENGINE_SHA256)
        self.assertEqual(A.ENGINE_SHA256, "17412b40f95120a8d6d6f5ace6398cd68f22eca59c1e84222a5f4bb055d27c31")
        self.assertEqual(E.__file__, str(A.ENGINE_PATH))

    def test_engine_source_differs_only_by_the_substitutions(self):
        """Il testo eseguito differisce dal file registrato solo nelle righe delle sostituzioni dichiarate, ciascuna applicata."""
        old = A.ENGINE_PATH.read_text(encoding="utf-8").splitlines()
        new = A.engine_source().splitlines()
        removed = [ln[2:] for ln in difflib.ndiff(old, new) if ln.startswith("- ")]
        added = [ln[2:] for ln in difflib.ndiff(old, new) if ln.startswith("+ ")]
        want_removed = [x for o, _, c in A.SUBSTITUTIONS for x in o.split("\n")]
        want_added = [x for _, n, c in A.SUBSTITUTIONS for x in n.split("\n")]
        self.assertEqual(len(old), len(new))                              # nessuna riga in più o in meno: tracce sulle righe del motore
        self.assertEqual(len(removed), sum(o.count("\n") + 1 for o, _, _ in A.SUBSTITUTIONS))
        for r in removed:
            self.assertTrue(any(w in r for w in want_removed), r)
        for a in added:
            self.assertTrue(any(w in a for w in want_added), a)
        for o, n, c in A.SUBSTITUTIONS:
            self.assertEqual(c, 1)
            self.assertNotIn(o, A.engine_source())
            self.assertIn(n, A.engine_source())

    def test_substitutions_only_in_functions_kept_from_the_engine(self):
        """13 sostituzioni, ognuna dentro una funzione del motore che questo modulo non ridefinisce (in una funzione
        ridefinita non avrebbe effetto)."""
        text = A.ENGINE_PATH.read_text(encoding="utf-8")
        spans = [(f.name, f.lineno, f.end_lineno) for f in ast.parse(text).body if isinstance(f, ast.FunctionDef)]
        self.assertEqual(len(A.SUBSTITUTIONS), 13)
        for o, _, _ in A.SUBSTITUTIONS:
            line = text[:text.index(o)].count("\n") + 1
            owner = [name for name, a, b in spans if a <= line <= b]
            self.assertEqual(len(owner), 1, o[:60])
            self.assertNotIn(owner[0], A.REDEFINED, o[:60])

    def test_changed_engine_refused(self):
        tmp = Path(tempfile.mkdtemp(prefix="anetbn2x2-engine-"))
        self.addCleanup(shutil.rmtree, tmp, True)
        p = tmp / "pad_arch_bn_factorial.py"
        b = A.ENGINE_PATH.read_bytes()
        p.write_bytes(b + b"\n")
        with self.assertRaisesRegex(FR.Failure, "differs from the registered SHA-256"):
            A.load_engine(p)
        o = A.SUBSTITUTIONS[0][0]
        p.write_bytes(b.replace(o.encode(), o.encode().replace(b"ARCHRUN run id", b"ARCHRUN run identifier")))
        with patched([(A, {"ENGINE_SHA256": sha(p.read_bytes())})]):
            with self.assertRaisesRegex(FR.Failure, "a declared substitution occurs 0 times, 1 expected"):
                A.load_engine(p)
            p.write_bytes(b + b"\n" + o.encode() + b"\n")                 # due volte: rifiutata anche questa
            with patched([(A, {"ENGINE_SHA256": sha(p.read_bytes())})]):
                with self.assertRaisesRegex(FR.Failure, "occurs 2 times"):
                    A.load_engine(p)

    def test_private_engine_and_registered_module_untouched(self):
        import pad_arch_bn_factorial as F
        self.assertEqual(F.NETWORKS, ("LivenessNet", "ResNet-18"))
        self.assertEqual((F.DEFAULT_OUT_ROOT, F.CONFIG_SCHEMA), ("results/archbn2x2", "pad-arch-bn-factorial-config/1"))
        self.assertIs(F.PR, R)
        self.assertIsNot(F.structure, A.structure)
        self.assertNotIn(A.ENGINE_NAME, sys.modules)
        self.assertIsNot(E, F)
        for k, v in A.REDEFINED.items():
            self.assertIs(getattr(E, k), v, k)
        self.assertIs(E.PR, A.PARENT)
        self.assertEqual(E.PR.RUN_TAG, NR.RUN_TAG)
        self.assertIs(E.PR.reestimate, R.reestimate)
        for k in ("load_config", "load_pins", "read_pinned", "check_loaded_c2", "machine_rule"):
            with self.assertRaises(AttributeError):
                getattr(E.PR, k)
        self.assertEqual(E.PR.expected_orders(), {n: AN.bn_order(n) for n in AN.NETWORKS})
        with patched([(A.PARENT, {"cfg_c5": None})]):
            with self.assertRaisesRegex(FR.Failure, "PR A configuration is not loaded"):
                E.PR.check_loaded(None, {}, "AttackNetV1")

    def test_constants(self):
        self.assertEqual(E.NETWORKS, ("AttackNetV1", "AttackNetV2_1", "AttackNetV2_2"))
        self.assertEqual(E.PARENT_RUNS, {"anet_v1_p4": 4, "anet_v2_1_p4": 4, "anet_v2_2_p4": 4, "anet_v1_p12": 12, "anet_v2_1_p12": 12,
                                         "anet_v2_2_p12": 12})
        self.assertEqual((E.DEFAULT_CONFIG, E.DEFAULT_OUT_ROOT), ("delivery/anetbn2x2/pad_anet_bn_factorial.json", "results/anetbn2x2"))
        self.assertEqual((E.CONFIG_SCHEMA, E.RUN_SCHEMA), ("pad-anet-bn-factorial-config/1", "pad-anet-bn-factorial/1"))
        self.assertEqual(E.SCOPES, ("pilot", "p4-36", "p12-36", "custom"))
        for ok in ("20261127-ANETBN2X2-pilot-abcdef0", "20261128-ANETBN2X2-p4-36-1234567", "20261129-ANETBN2X2-p12-36-1234567-r2"):
            self.assertTrue(E.RUN_ID_RE.match(ok), ok)
        for bad in ("20261127-ARCHBN2X2-pilot-abcdef0", "20261127-ANETBN2X2-p4-24-abcdef0", "20261127-ANETBN2X2-pilot-abcdef0-r1"):
            self.assertFalse(E.RUN_ID_RE.match(bad), bad)
        self.assertTrue(E.LOOKS_LIKE_RUN.match("20261127-anetbn2x2-x"))
        self.assertEqual({n: d["layers"] for n, d in A.EXPECTED_DROPOUT.items()}, RATES)
        self.assertEqual({n: d["active"] for n, d in A.EXPECTED_DROPOUT.items()}, {n: ["dropout1", "dropout2"] for n in RATES})
        for p in ("results/anetrun", "results/aneteval", "results/archbn2x2", "results/archrun", "results/archeval", "results/anetcmp"):
            self.assertIn(p, E.EXTRA_PROTECTED)
        self.assertEqual(A.FORBIDDEN_REQUIRED, ("results/archeval", "results/aneteval"))
        self.assertIn("anything under results/archeval or results/aneteval", E.TEST_READ)
        self.assertIn("not regenerated", E.TEST_READ)
        self.assertEqual(E.VIEWS_PREFIX, "archbn2x2-views-")                 # una cartella lasciata da una prova ferma l'altra
        self.assertEqual(E.SEED_NAMESPACE, "pad-arch-bn-factorial/1")
        self.assertEqual(A.CODE_FILES, ("scripts/pad_anet_run.py", "scripts/pad_arch_bn_factorial.py"))

    def test_scope_units_and_make_config_scopes(self):
        pilot = A.scope_units("pilot")
        self.assertEqual(pilot, [{"run": f"anet_{t}_p4", "network": n, "fold": 1, "seed": 42}
                                 for t, n in (("v1", "AttackNetV1"), ("v2_1", "AttackNetV2_1"), ("v2_2", "AttackNetV2_2"))])
        for scope, p in (("p4-36", 4), ("p12-36", 12)):
            us = A.scope_units(scope)
            self.assertEqual(len(us), 36)
            self.assertEqual([u["fold"] for u in us], sorted(u["fold"] for u in us))
            self.assertEqual({(u["fold"], u["seed"], u["network"]) for u in us},
                             {(f, s, n) for f in (1, 2, 3, 4) for s in (42, 43, 44) for n in AN.NETWORKS})
            self.assertTrue(all(NR.RUNS[u["run"]] == (u["network"], p) for u in us))
            self.assertEqual(E.check_units(us), us)
        self.assertEqual({k: (v["cap"], v["duplicate_check"], v["mc"], v["report"]) for k, v in MC.SCOPES.items()},
                         {"pilot": (220, "all", ["anet_v1_p4", "anet_v2_1_p4", "anet_v2_2_p4"], True),
                          "p4-36": (2180, "first", ["anet_v1_p4", "anet_v2_1_p4", "anet_v2_2_p4"], True),
                          "p12-36": (1140, "first", [], True)})
        self.assertEqual(MC.units_of("custom", "p12:AttackNetV2_2:2:43,p4:AttackNetV1:1:42"),
                         [{"run": "anet_v1_p4", "network": "AttackNetV1", "fold": 1, "seed": 42},
                          {"run": "anet_v2_2_p12", "network": "AttackNetV2_2", "fold": 2, "seed": 43}])
        self.assertEqual(A.DETERMINISM, {"cell": "E11", "networks": list(AN.NETWORKS), "units": "first"})

    def test_pilot_is_the_first_position_of_the_plan(self):
        """La regola neutra del pilot sui file del piano consegnati (PR A): la prima posizione dei tre run p4 nell'ordine di
        run_order.csv è fold 1, seed 42."""
        if not (PLAN / "run_matrix.csv").is_file() or not (PLAN / "run_order.csv").is_file():
            skip_missing(self, "delivered plan")
        order = [r["run"] for r in FR.parse_csv((PLAN / "run_order.csv").read_bytes(), C.ORDER_COLUMNS, "run_order.csv")]
        self.assertEqual(order[:3], ["anet_v1_p4", "anet_v2_1_p4", "anet_v2_2_p4"])
        m = (PLAN / "run_matrix.csv").read_bytes()
        firsts = [NR.run_positions(m, r)[0] for r in order[:3]]
        self.assertEqual([{"run": r, "network": p["network"], "fold": p["fold"], "seed": p["seed"]} for r, p in zip(order[:3], firsts)],
                         A.scope_units("pilot"))

    def test_check_units_network_of_the_run(self):
        with self.assertRaisesRegex(FR.Failure, "the run anet_v1_p4 holds AttackNetV1, not AttackNetV2_1"):
            E.check_units([{**U1, "network": "AttackNetV2_1"}])
        with self.assertRaisesRegex(FR.Failure, "malformed"):
            E.check_units([{**U1, "network": "LivenessNet"}])
        with self.assertRaisesRegex(FR.Failure, "malformed"):
            E.check_units([{**U1, "run": "nuaa_patience_4"}])
        self.assertEqual(E.check_units([U1, U12]), [U1, U12])

    def test_recipe_of_the_anet_trainer(self):
        src = Path(C.__file__).read_text(encoding="utf-8")
        self.assertEqual(A.check_recipe(src)["operations"], [c for c, _, _ in E.RECIPE])
        self.assertEqual(A.RECIPE_SOURCE, ("scripts/pad_anet_comparison.py", "anet_trainer", "aug"))
        for old, new in (("RandomZoom(0.12, 0.12)", "RandomZoom(0.08, 0.12)"), ("    Xtr /= 255.0\n", "    Xtr /= 255.0\n    Xtr /= 255.0\n"),
                         ("aug(x, training=True)", "aug(x, training=False)")):
            self.assertEqual(src.count(old), 1, old)
            with self.assertRaises(FR.Failure):
                A.check_recipe(src.replace(old, new))
        with self.assertRaisesRegex(FR.Failure, "anet_trainer not found"):
            A.check_recipe(Path(PAC.__file__).read_text(encoding="utf-8"))   # il trainer di C2 non è quello delle AttackNet

    @staticmethod
    def fake_costs(scale=1.0) -> tuple:
        """Costi sintetici: LivenessNet (motore registrato) e AttackNetV1 con gli stessi numeri sugli strati corrispondenti."""
        ln = ["bn1_1", "bn1_2", "bn2_1", "bn2_2", "bn_dense"]
        an = AN.bn_order("AttackNetV1")
        per = {k: {"sub": 0.1 * (i + 1) * scale, "chain_dropout": 0.13 * (i + 1) * scale} for i, k in enumerate(ln)}
        base = {"copy": 0.05, "consistency_sub": 0.3, "consistency_chain": 0.35, "evaluate": 0.06}
        c = {"batch": 16, "view_batch": 0.02,
             "LivenessNet": {**base, "layers": per},
             "AttackNetV1": {**base, "layers": {an[i]: per[ln[i]] for i in range(5)}, "reusable": ["bn1_1", "bn1_final"]}}
        return c, ln, an

    def test_estimate_unit_composition(self):
        """La stima di una AttackNet ha la composizione di quella di LivenessNet nel motore registrato (stessi passi, gli
        strati riusabili bn1_1 e bn1_final al posto di bn1_1 e bn1_2)."""
        import pad_arch_bn_factorial as F
        c, ln, an = self.fake_costs()
        for dup in (False, True):
            for halves in (False, True):
                for rep in (False, True):
                    flags = {"duplicates": dup, "halves": halves, "repeat": rep}
                    mine = A.estimate_unit(c, "AttackNetV1", flags)
                    reg = F.estimate_unit(c, "LivenessNet", flags)
                    self.assertEqual(sorted(mine["steps"]), sorted(reg["steps"]), flags)
                    for k in reg["steps"]:
                        self.assertAlmostEqual(mine["steps"][k], reg["steps"][k], places=9, msg=(flags, k))
        c["AttackNetV1"]["reusable"] = ["bn1_1"]                              # gli strati riusabili decidono duplicati e celle
        self.assertNotAlmostEqual(A.estimate_unit(c, "AttackNetV1", {"duplicates": True, "halves": False, "repeat": False})["steps"]["duplicates"],
                                  F.estimate_unit(c, "LivenessNet", {"duplicates": True, "halves": False, "repeat": False})["steps"]["duplicates"])

    def test_estimates_of_the_scopes(self):
        c, _, _ = self.fake_costs()
        for n in ("AttackNetV2_1", "AttackNetV2_2"):
            c[n] = c["AttackNetV1"]
        like = {"reuse": {"duplicate_check": "first"}, "monte_carlo": {"runs": list(A.P4_RUNS)}, "determinism": dict(A.DETERMINISM)}
        est = E.estimate_scope(c, A.scope_units("p4-36"), like)
        steps = {u: set(v["steps"]) for u, v in est["per_unit"].items()}
        firsts = {f"{NR.RUN_TAG[f'anet_{t}_p4']}_{n}_fold1_seed42" for t, n in (("v1", "AttackNetV1"), ("v2_1", "AttackNetV2_1"), ("v2_2", "AttackNetV2_2"))}
        self.assertEqual({u for u, s in steps.items() if "duplicates" in s}, firsts)       # duplicati e ripetizione sulla prima unità di ogni rete
        self.assertEqual({u for u, s in steps.items() if "repeat" in s}, firsts)
        self.assertTrue(all("halves" in s for s in steps.values()))
        est12 = E.estimate_scope(c, A.scope_units("p12-36"), {**like, "monte_carlo": {"runs": []}})
        self.assertFalse(any("halves" in v["steps"] for v in est12["per_unit"].values()))
        self.assertAlmostEqual(est["views_seconds"], 4 * 8 * 1400 * 0.02 / 16)


# ============================================================================ B. configurazione (TensorFlow: il modulo di Keras è fissato)

class TestBConfig(unittest.TestCase):
    def setUp(self):
        need_arch(self)
        self.e = env()

    def refused(self, mutate, needle):
        p = self.e.config(mutate=mutate, path=self.e.tmp / "cfg" / "refused.json")
        with self.assertRaisesRegex(FR.Failure, needle):
            E.load_config(p)

    def test_generated_configuration_accepted(self):
        p = self.e.config(units=[U1, U2, U3])
        cfg, h = E.load_config(p)
        self.assertEqual(h, sha(p.read_bytes()))
        self.assertEqual(cfg["read_guard"]["forbidden_paths"], ["results/archeval", "results/aneteval"] + DELIVERY_TEST_RESULTS)
        self.assertEqual(cfg["dropout"]["networks"], A.EXPECTED_DROPOUT)
        self.assertEqual(sorted(cfg["parent_runs"]), sorted(NR.RUNS))
        self.assertEqual(sorted(cfg["code"]), sorted(A.CODE_FILES))
        self.assertEqual((cfg["recipe"]["source"], cfg["recipe"]["function"]), ("scripts/pad_anet_comparison.py", "anet_trainer"))
        self.assertEqual(cfg["determinism"], A.DETERMINISM)
        self.assertEqual(cfg["test"], E.TEST_READ)

    def test_read_guard_on_delivery_test_results(self):
        """La guardia del comando, impostata dalla configurazione generata, rifiuta un'apertura in ognuna delle cartelle di
        delivery/ con metriche di test della radice degli ingressi (sintetica); una cartella accanto resta leggibile."""
        cfg, _ = E.load_config(self.e.config())
        files = {}
        with guard_off():
            for d in DELIVERY_TEST_RESULTS + ["delivery/other"]:
                (self.e.base / d).mkdir(parents=True, exist_ok=True)
                files[d] = self.e.base / d / "x.txt"
                files[d].write_text("x")
        try:
            E.guard_setup(cfg, self.e.base, [])
            open(files["delivery/other"]).close()
            for d in DELIVERY_TEST_RESULTS:
                with self.assertRaisesRegex(FR.Failure, r"open of x\.txt \(a forbidden folder\) was refused"):
                    open(files[d]).close()
        finally:
            suite_guard()

    def test_closed_sets_and_fixed_values(self):
        def at(path, value):
            def m(d):
                x = d
                for k in path[:-1]:
                    x = x[k]
                x[path[-1]] = value
            return m
        self.refused(at(["dropout", "networks", "AttackNetV1", "layers", "dropout1"], 0.3), "EXPECTED_DROPOUT")
        self.refused(at(["dropout", "networks", "AttackNetV2_2", "active"], ["dropout1"]), "EXPECTED_DROPOUT")
        self.refused(at(["read_guard", "forbidden_paths"], ["results/archeval"]), "results/aneteval")
        self.refused(at(["recipe", "function"], "trial_trainer"), "anet_trainer")
        self.refused(at(["code"], {"scripts/pad_arch_run.py": "0" * 64}), "code needs exactly")
        self.refused(lambda d: d["parent_runs"]["anet_v1_p4"].update(run_id="20261120-ARCHRUN-p4-7faa49f"), "ANETRUN run id of anet_v1_p4")
        self.refused(lambda d: d["parent_runs"]["anet_v1_p4"].update(run_id="20261122-ANETRUN-v2_1-p4-9dfca6b"), "ANETRUN run id of anet_v1_p4")
        self.refused(lambda d: d["scope"]["units"].append({**U12, "network": "AttackNetV2_2", "fold": 2}), "holds AttackNetV1, not AttackNetV2_2")
        self.refused(at(["schema"], "pad-arch-bn-factorial-config/1"), "schema")
        self.refused(lambda d: d["estimator"]["orders"].update(LivenessNet=["bn1_1"]), "orders of pad_anet_models")
        self.refused(lambda d: d["dropout"]["networks"].update({"ResNet-18": {"active": [], "layers": {}}}), "dropout.networks")
        self.refused(lambda d: d["scope"].update(name="p4-24"), "scope.name")


# ============================================================================ C. struttura delle tre AttackNet (TensorFlow)

class TestCStructure(unittest.TestCase):
    def setUp(self):
        need_arch(self)
        self.t = tf()

    def refused(self, model, net, cfg=None) -> str:
        with self.assertRaises(E.ControlFailure) as c:
            A.structure(model, net, cfg or dropout_cfg())
        self.assertEqual(c.exception.check, "topology")
        return str(c.exception)

    def test_three_attacknets_accepted(self):
        for net in AN.NETWORKS:
            m = anet(net)
            st = A.structure(m, net, dropout_cfg())
            self.assertEqual(st["active"], {k: v for k, v in RATES[net].items() if k != "dropout_dense"}, net)
            self.assertEqual(st["upstream"], {"bn1_1": [], "bn1_final": [], "bn2_1": ["dropout1"], "bn2_final": ["dropout1"],
                                              "bn_dense": ["dropout1", "dropout2"]}, net)
            merge = "add1" if net == "AttackNetV2_2" else "concat1"
            self.assertEqual(st["inbound"][merge], ("conv1_1", "leaky_relu1_3"), net)      # il ramo: y1 entra nella fusione
            self.assertEqual(st["inbound"]["leaky_relu1_1"], ("conv1_1",))
            self.assertEqual(st["chain"], [l.name for l in m.layers[1:]])
            self.assertEqual(st["input"], "input_layer")
            self.assertEqual(E.reuse_eligible(st, "E01", AN.bn_order(net)), ["bn1_1", "bn1_final"])
            self.assertEqual(E.reuse_eligible(st, "E11", AN.bn_order(net)), ["bn1_1", "bn1_final"])

    def test_structure_refusals(self):
        L = self.t.keras.layers
        m = anet("AttackNetV1")
        c = dropout_cfg()
        c["dropout"]["networks"]["AttackNetV1"]["layers"]["dropout1"] = 0.3
        self.assertIn("rates of the checkpoint", self.refused(m, "AttackNetV1", c))
        c = dropout_cfg()
        c["dropout"]["networks"]["AttackNetV1"]["active"] = ["dropout1", "dropout2", "dropout_dense"]
        self.assertIn("upstream of a BatchNormalization", self.refused(m, "AttackNetV1", c))
        self.assertIn("graph differs", self.refused(anet("AttackNetV2_2"), "AttackNetV1"))          # Add al posto di Concatenate
        self.assertIn("graph differs", self.refused(anet("AttackNetV2_1"), "AttackNetV1"))          # testa lineare + tanh
        ln = CBF.perturb(AM.build("LivenessNet", SHAPE, CAC.ref_arch()), 1)
        self.assertIn("graph differs", self.refused(ln, "AttackNetV1"))                             # classi ammesse, grafo diverso
        self.assertIn("not one of the three AttackNets", self.refused(m, "LivenessNet"))
        shuffled = types.SimpleNamespace(layers=[m.layers[0]] + list(reversed(m.layers[1:])), get_config=m.get_config,
                                         input_shape=m.input_shape)
        self.assertIn("topological order", self.refused(shuffled, "AttackNetV1"))
        inp = L.Input(SHAPE, name="input_layer")
        x = L.GaussianNoise(0.02, name="noise")(inp)
        x = L.Conv2D(2, 3, padding="same", name="conv1_1")(x)
        self.assertIn("classes outside", self.refused(self.t.keras.Model(inp, x), "AttackNetV1"))
        m.get_layer("dropout2").noise_shape = (None, 1, 1, 64)
        self.assertIn("noise_shape", self.refused(m, "AttackNetV1"))

    def test_checkpoint_checked_against_the_registry(self):
        e = env()
        _, pins, _ = e.inputs()
        with patched([(A.PARENT, {"cfg_c5": pins.cfg_c5})]):
            E.PR.check_loaded(anet("AttackNetV1"), pins.cfg_pr, "AttackNetV1")
            with self.assertRaises(FR.Failure):
                E.PR.check_loaded(anet("AttackNetV2_2"), pins.cfg_pr, "AttackNetV1")

    def test_measure_costs_on_small_models(self):
        c = A.measure_costs(self.t, CAC.ref_arch(), shape=SHAPE, batch=4)
        self.assertEqual(c["batch"], 4)
        for net in AN.NETWORKS:
            self.assertEqual(c[net]["reusable"], ["bn1_1", "bn1_final"])
            self.assertEqual(sorted(c[net]["layers"]), sorted(AN.bn_order(net)))
            self.assertTrue(all(set(v) == {"sub", "chain_dropout"} for v in c[net]["layers"].values()))
            self.assertEqual(sorted(c[net]["masks"]), ["dropout1", "dropout2"])
            for k in ("copy", "consistency_sub", "consistency_chain", "evaluate"):
                self.assertGreater(c[net][k], 0.0)


# ============================================================================ D. momenti lungo il grafo (TensorFlow)

class TestDMoments(unittest.TestCase):
    def setUp(self):
        need_arch(self)
        self.t = tf()
        self.X = frames(21, 4)
        self.d = digests(21)

    def model(self, net):
        m = CBF.perturb(anet(net, 3), 3)
        return m, A.structure(m, net, dropout_cfg()), AN.bn_order(net)

    def copy(self, m):
        c = self.t.keras.models.clone_model(m)
        c.set_weights(m.get_weights())
        return c

    def test_walk_equals_sub_model_on_the_three_networks(self):
        for net in AN.NETWORKS:
            m, st, order = self.model(net)
            src = E.Source.clean(self.X, self.d, (0, 1))
            sub = A.moments_pass(self.t, m, src, order, 16, st, False)
            walk = A.moments_pass(self.t, m, src, order, 16, st, False, force_chain=True)
            self.assertTrue(moments_equal(walk, sub), net)
            one = {n: A.moments_pass(self.t, m, src, (n,), 16, st, False, force_chain=True)[n] for n in order}
            self.assertTrue(moments_equal(one, sub), net)                     # un bersaglio alla volta: lo stesso
            a = E.reestimate_cell(self.t, self.copy(m), E.Source.clean(self.X, self.d, (0,)), order, 16, st, False, {}, CBF.FakeCtx(), "sub")
            b = E.reestimate_cell(self.t, self.copy(m), E.Source.clean(self.X, self.d, (0,)), order, 16, st, False, {}, CBF.FakeCtx(), "walk",
                                  force_chain=True)
            ref = BR.recalibrate(self.copy(m), {"X": self.X}, order, 16)
            self.assertTrue(stats_equal(b, a) and stats_equal(a, ref), net)   # E00 per la strada nuova = lo stimatore esistente

    def test_order_of_the_merge_inputs(self):
        m, st, order = self.model("AttackNetV1")
        src = E.Source.clean(self.X, self.d, (0,))
        right = A.moments_pass(self.t, m, src, ["bn1_final"], 16, st, False, force_chain=True)["bn1_final"]
        swapped = {**st, "inbound": {**st["inbound"], "concat1": ("leaky_relu1_3", "conv1_1")}}
        wrong = A.moments_pass(self.t, m, src, ["bn1_final"], 16, swapped, False, force_chain=True)["bn1_final"]
        self.assertFalse(np.array_equal(right.result()[0], wrong.result()[0]))   # l'ordine degli ingressi di Concatenate conta

    def test_walk_keeps_an_output_used_by_the_target(self):
        """Un'uscita usata da uno strato precedente e dal bersaglio resta fino al bersaglio (modello minuscolo con un ramo)."""
        L = self.t.keras.layers
        inp = L.Input(SHAPE, name="input_layer")
        c1 = L.Conv2D(3, 3, padding="same", name="c1")(inp)
        a = L.Activation("relu", name="side")(c1)
        b = L.BatchNormalization(name="bn")(c1)
        m = self.t.keras.Model(inp, L.Add(name="add")([a, b]))
        self.assertEqual([l.name for l in m.layers], ["input_layer", "c1", "side", "bn", "add"])
        st = {**A.graph_of(m), "active": {}, "upstream": {"bn": []}}
        src = E.Source.clean(self.X, self.d, (0,))
        self.assertTrue(moments_equal(A.moments_pass(self.t, m, src, ["bn"], 16, st, False, force_chain=True),
                                      A.moments_pass(self.t, m, src, ["bn"], 16, st, False)))

    def test_walk_equals_the_registered_chain_on_livenessnet(self):
        """Su una catena (LivenessNet) il percorso sul grafo è il percorso a catena del motore registrato, bit per bit, con le
        stesse maschere."""
        import pad_arch_bn_factorial as F
        t = self.t
        t.keras.utils.set_random_seed(5)
        m = CBF.perturb(AM.build("LivenessNet", SHAPE, CAC.ref_arch()), 5)
        cfg = {"dropout": {"networks": {"LivenessNet": {"layers": {"dropout1": 0.25, "dropout2": 0.25, "dropout_dense": 0.5},
                                                        "active": ["dropout1", "dropout2"]}}}}
        st_reg = F.structure(m, "LivenessNet", cfg)
        st = {**st_reg, **A.graph_of(m)}
        self.assertEqual(st["chain"], st_reg["chain"])
        order = R.expected_orders()["LivenessNet"]
        src = E.Source.clean(self.X, self.d, (101, 102))
        c1, c2 = E.MaskCounter(), F.MaskCounter()
        mine = A.moments_pass(t, m, src, order, 16, st, True, c1)
        reg = F.moments_pass(t, m, F.Source.clean(self.X, self.d, (101, 102)), order, 16, st_reg, True, c2)
        self.assertTrue(moments_equal(mine, reg))
        self.assertEqual(c1.counts, c2.counts)
        for n in order:                                                      # e un bersaglio alla volta, a dropout spento
            self.assertTrue(moments_equal(A.moments_pass(t, m, src, (n,), 7, st, False, force_chain=True),
                                          F.moments_pass(t, m, F.Source.clean(self.X, self.d, (101, 102)), (n,), 7, st_reg, False, force_chain=True)))

    def test_only_upstream_dropout_and_inference(self):
        for net in ("AttackNetV1", "AttackNetV2_2"):
            m, st, order = self.model(net)
            c = self.copy(m)
            before = BR.snapshot_weights(c)
            cnt = E.MaskCounter()
            A.moments_pass(self.t, c, E.Source.clean(self.X, self.d, (101, 102)), order, 16, st, True, cnt)
            self.assertEqual(BR.snapshot_weights(c), before)                  # nessuna statistica mobile aggiornata
            self.assertEqual(sorted(cnt.counts), ["dropout1", "dropout2"])    # dropout_dense mai attivo
            ch = 32 if net == "AttackNetV1" else 16
            self.assertEqual(cnt.counts["dropout1"][1], 2 * 21 * 4 * 4 * ch)    # viste x frame x forma dell'uscita del Dropout
            self.assertEqual(cnt.counts["dropout2"][1], 2 * 21 * 2 * 2 * 2 * ch)
            with injected(e={"UNIFORM": lambda rng, shape: np.ones(shape, np.float32)}):
                on = A.moments_pass(self.t, c, E.Source.clean(self.X, self.d, (101,)), order, 16, st, True)
            off = A.moments_pass(self.t, c, E.Source.clean(self.X, self.d, (101,)), order, 16, st, False)
            for n in ("bn1_1", "bn1_final"):                                  # a monte di nessun dropout: invariati
                self.assertEqual(on[n].result()[0].tobytes(), off[n].result()[0].tobytes(), (net, n))
            for n in ("bn2_1", "bn2_final", "bn_dense"):                      # x / (1 - rate) a valle dei Dropout attivi
                self.assertFalse(np.array_equal(on[n].result()[0], off[n].result()[0]), (net, n))

    def test_same_masks_for_clean_and_augmented_inputs(self):
        m, st, order = self.model("AttackNetV2_1")
        keys = {"clean": [], "augmented": []}
        for kind in keys:
            src = E.Source(E.HALVES[0], 21, (lambda v, i, j, kind=kind: E.scaled(self.X[i:j]) * (0.5 if kind == "augmented" else 1.0)), self.d, kind)

            def rec(rng, shape, kind=kind):
                keys[kind].append((tuple(rng.bit_generator.state["state"]["key"]), shape))
                return rng.random(shape, dtype=np.float32)
            with injected(e={"UNIFORM": rec}):
                A.moments_pass(self.t, m, src, ["bn_dense"], 16, st, True)
        self.assertEqual(len(keys["clean"]), 4 * 21 * 2)
        self.assertEqual(keys["clean"], keys["augmented"])                     # E01 ed E11 condividono le maschere
        self.assertEqual({s for _, s in keys["clean"]}, {(4, 4, 32), (2, 2, 64)})

    def test_counts_and_reuse_on_the_graph(self):
        m, st, order = self.model("AttackNetV2_2")
        ref = E.reestimate_cell(self.t, self.copy(m), E.Source.clean(self.X, self.d, (0,)), order, 16, st, False, {}, CBF.FakeCtx(), "E00")
        reuse = {n: ref[n] for n in E.reuse_eligible(st, "E01", order)}
        out = E.reestimate_cell(self.t, self.copy(m), E.Source.clean(self.X, self.d, E.HALVES[0]), order, 16, st, True, reuse, CBF.FakeCtx(), "E01")
        self.assertEqual([n for n in order if out[n]["reused"]], ["bn1_1", "bn1_final"])
        self.assertEqual(out["bn2_1"]["count"], 4 * 21 * 4 * 4)
        self.assertEqual(out["bn2_final"]["count"], 4 * 21 * 4 * 4)
        self.assertEqual(out["bn_dense"]["count"], 4 * 21)
        self.assertEqual(out["bn1_final"]["mean32"].tobytes(), ref["bn1_final"]["mean32"].tobytes())
        snap = BR.snapshot_weights(m)
        c = self.copy(m)
        s2 = E.reestimate_cell(self.t, c, E.Source.clean(self.X, self.d, (101, 102)), order, 16, st, True, {}, CBF.FakeCtx(), "E01")
        self.assertEqual(BR.tensor_problems(snap, BR.snapshot_weights(c), BR.moving_keys(c, order), s2), [])

    def test_consistency_fails_with_other_masks(self):
        m, st, order = self.model("AttackNetV1")
        c = self.copy(m)
        src = E.Source.clean(self.X, self.d, (101, 102))
        s = E.reestimate_cell(self.t, c, src, order, 16, st, True, {}, CBF.FakeCtx(), "E01")
        same = BR.consistency(s, A.moments_pass(self.t, c, src, order, 16, st, True), 1e-4, 1e-6)
        self.assertEqual(sum(v["channels_outside_tolerance"] for v in same.values()), 0)
        diff = BR.consistency(s, A.moments_pass(self.t, c, E.Source.clean(self.X, self.d, (103, 104)), order, 16, st, True), 1e-4, 1e-6)
        self.assertGreater(sum(v["channels_outside_tolerance"] for v in diff.values()), 0)


# ============================================================================ E. file fissati dei run genitori (senza TensorFlow)

class TestEPins(unittest.TestCase):
    def setUp(self):
        self.w = world()
        self.addCleanup(self.w.write_anet)

    def pins(self):
        cfg, _ = NR.load_config(self.w.anet_cfg)
        with CNR.injected(**CNR.base_hooks(self.w)):
            return A.load_pins(cfg, self.w.base)

    def test_pins_without_the_c2_results(self):
        """I file fissati passano senza i risultati pubblici della valutazione C2 (che pad_anet_run.load_pins legge per
        rigenerare il piano)."""
        pins = self.pins()
        self.assertEqual(sorted(pins.positions), sorted(NR.RUNS))
        self.assertEqual(pins.trial["run_id"], CNR.TRIAL_ID)
        self.assertEqual(sorted(pins.files), sorted(["comparison", "package_sums", "trial_status", "trial_json", "run_matrix", "run_order",
                                                     "run_caps", "bn_recalibration_config"]))
        res = A.rel_path(self.w.base, pins.cfg_c5["c2_results"]["results"]["path"])
        st = A.rel_path(self.w.base, pins.cfg_c5["c2_results"]["status"]["path"])
        saved = {p: p.read_bytes() for p in (res, st)}
        try:
            for p in saved:
                p.unlink()
            self.assertEqual(sorted(self.pins().positions), sorted(NR.RUNS))
            cfg, _ = NR.load_config(self.w.anet_cfg)
            with CNR.injected(**CNR.base_hooks(self.w)), self.assertRaises(FR.Failure):
                NR.load_pins(cfg, self.w.base)                              # il caricatore dei run le legge
        finally:
            for p, b in saved.items():
                p.write_bytes(b)

    def refused(self, needle, **kw):
        self.w.write_anet(**kw)
        with self.assertRaisesRegex(FR.Failure, needle):
            self.pins()

    def test_pins_refusals(self):
        self.refused("plan/run_order.csv of its SHA256SUMS", sums_over={"plan/run_order.csv": "0" * 64})
        self.refused("trial/trial.json of its SHA256SUMS", sums_over={"trial/trial.json": "0" * 64})
        self.refused("unofficial trial", trial_over={"hooks": {"official_configuration": False, "set": [], "changed": []}})
        self.refused("produced with another configuration", trial_over={"config_sha256": "0" * 64})
        order = (self.w.pkg / "plan" / "run_order.csv").read_text().splitlines(keepends=True)
        self.refused("the six runs are not in the order", plan_over={"run_order": order[0] + order[2] + order[1] + "".join(order[3:])})
        self.w.write_anet()
        st = self.w.pkg / "trial" / "status.json"
        st.write_bytes(st.read_bytes() + b" ")                                 # il SHA256SUMS del pacchetto resta coerente con la configurazione
        with self.assertRaisesRegex(FR.Failure, "trial record status.json: SHA-256 differs"):
            self.pins()
        self.w.write_anet()
        d = self.w.anet_doc()
        alt = self.w.base / "bnrecal_other.json"
        alt.write_text((self.w.base / "bnrecal.json").read_text() + " ", encoding="utf-8")
        d["estimator_check"]["bn_recalibration_config"] = {"path": alt.name, "sha256": sha(alt.read_bytes())}
        self.w.write_anet_cfg(d)
        with self.assertRaisesRegex(FR.Failure, "differs from the one of the PR A configuration"):
            self.pins()

    def test_pins_code_of_the_two_configurations(self):
        """Un file fissato dalla configurazione ANETRUN con un SHA-256 diverso da quello della configurazione della PR A
        (simulato sul risultato di pad_anet_run.check_code): rifiutato."""
        real = NR.check_code

        def other(cfg):
            got = real(cfg)
            return {**got, "scripts/pad_anet_comparison.py": "0" * 64}
        with patched([(NR, {"check_code": other})]), \
                self.assertRaisesRegex(FR.Failure, "code: the files pinned by the PR A configuration differ from those pinned by the ANETRUN"):
            self.pins()

    def pins_of(self, mutate):
        cfg, _ = NR.load_config(self.w.anet_cfg)
        mutate(cfg)                                 # dopo la validazione: pad_anet_run.load_config fissa già gli ordini
        with CNR.injected(**CNR.base_hooks(self.w)):
            return A.load_pins(cfg, self.w.base)

    def test_pins_estimator_batch_and_orders(self):
        with self.assertRaisesRegex(FR.Failure, "estimator: the batch differs from the PR #27 configuration"):
            self.pins_of(lambda c: c["estimator"].update(batch=32))
        for n in AN.NETWORKS:
            with self.assertRaisesRegex(FR.Failure, f"estimator: the order of {n} differs from the PR A configuration"):
                self.pins_of(lambda c, n=n: c["estimator"]["orders"].update({n: list(reversed(c["estimator"]["orders"][n]))}))


# ============================================================================ Z. la prova completa (mondo sintetico)

PASS_RUN = {}


def pass_run() -> dict:
    """Una prova sulle tre AttackNet del fold 1 a p4, tutto acceso (duplicati per ogni unità, metà, ripetizione per ogni
    rete), metriche delle celle pubbliche."""
    if not PASS_RUN:
        e = env()
        cfg = e.config(units=[U1, U2, U3], duplicate="all")
        rc, out, err, run = e.run(cfg)
        PASS_RUN.update(rc=rc, out=out, err=err, run=run, cfg=cfg)
    return PASS_RUN


LABELS = ["v1-p4_AttackNetV1_fold1_seed42", "v2_1-p4_AttackNetV2_1_fold1_seed42", "v2_2-p4_AttackNetV2_2_fold1_seed42"]


class TestZATrialPass(unittest.TestCase):
    def setUp(self):
        need_arch(self)
        self.p = pass_run()
        self.assertEqual(self.p["rc"], 0, (self.p["out"] + self.p["err"])[-4000:])
        self.run_ = self.p["run"]

    def test_status_and_run_id(self):
        st = json.loads((self.run_ / "status.json").read_text())
        self.assertEqual((st["status"], st["complete_units"]), ("PASS", LABELS))
        self.assertEqual(self.run_.name, f"{DATE}-ANETBN2X2-custom-{STATE['commit']}")
        self.assertEqual(sorted(p.name for p in self.run_.iterdir()), ["public", "restricted", "run.log", "status.json"])
        self.assertEqual(stale_left(), [])
        summ = json.loads((self.run_ / "public" / "summary.json").read_text())
        self.assertEqual(summ["schema"], "pad-anet-bn-factorial/1")
        self.assertIn("anetrun_configuration", summ["inputs_sha256"])
        self.assertEqual(sorted(summ["code_sha256"]), sorted(["scripts/pad_anet_run.py", "scripts/pad_arch_bn_factorial.py",
                                                               "keras.src.layers.preprocessing.image_preprocessing", "scripts/pad_anet_bn_factorial.py"]))
        self.assertEqual(summ["code_sha256"]["scripts/pad_arch_bn_factorial.py"], A.ENGINE_SHA256)
        self.assertEqual(summ["test_read"], E.TEST_READ)

    def test_controls_pass(self):
        rows = read_csv(self.run_ / "public" / "controls.csv")
        self.assertTrue(all(r["pass"] == "1" for r in rows), [r for r in rows if r["pass"] != "1"])
        names = {(r["network"], r["control"]) for r in rows}
        for n in AN.NETWORKS:
            for c in ("baseline", "E00", "structure", "weights", "E00_chain", "determinism", "duplicates_E01", "duplicates_E11",
                      "masks_E01_all", "masks_E11_all", "masks_E01_101-104"):
                self.assertIn((n, c), names)
        for r in rows:
            if r["control"] == "E00":
                d = json.loads(r["detail"])
                self.assertTrue(d["statistics"]["identical"] and d["dev"]["identical"], r["network"])
            if r["control"].startswith("masks_"):
                self.assertEqual(sorted(json.loads(r["detail"])), ["dropout1", "dropout2"])
            if r["control"] == "structure":
                self.assertEqual(json.loads(r["detail"])["active_dropout"], {k: v for k, v in RATES[r["network"]].items() if k != "dropout_dense"})

    def test_cells_and_reuse(self):
        cells = read_csv(self.run_ / "public" / "cells.csv")
        for n in AN.NETWORKS:
            mine = [r for r in cells if r["network"] == n]
            self.assertEqual(sorted({(r["cell"], r["views"]) for r in mine}),
                             sorted([("E00", "all")] + [(c, v) for c in ("E10", "E01", "E11") for v in ("all", "101-104", "105-108")]))
            c = {r["cell"]: r for r in mine if r["views"] == "all"}
            self.assertEqual((c["E10"]["layers_reused"], c["E01"]["layers_reused"], c["E11"]["layers_reused"]), ("0", "2", "2"))
        layers = read_csv(self.run_ / "public" / "layers.csv")
        for r in layers:
            if r["cell"] in ("E01", "E11"):
                self.assertEqual(r["reused"], "1" if r["layer"] in ("bn1_1", "bn1_final") else "0", r)
        n_fit = env().n_fit
        doc = json.loads((self.run_ / "restricted" / f"{LABELS[0]}_E11_all_bn.json").read_text())
        self.assertEqual(list(doc["layers"]), AN.bn_order("AttackNetV1"))
        self.assertEqual((doc["layers"]["bn2_1"]["count"], doc["layers"]["bn2_final"]["count"], doc["layers"]["bn_dense"]["count"]),
                         (8 * n_fit * 4 * 4, 8 * n_fit * 4 * 4, 8 * n_fit))
        half = json.loads((self.run_ / "restricted" / f"{LABELS[2]}_E01_105-108_bn.json").read_text())
        self.assertEqual(half["layers"]["bn_dense"]["views"], 4)

    def test_states_rebuilt_from_the_restricted_files(self):
        t = tf()
        e = env()
        _, _, inp = e.inputs()
        store = FR.FrameStore(inp, inp.X_extracted, inp.extracted_keys)
        for u, label, cell in ((U1, LABELS[0], "E11"), (U3, LABELS[2], "E10")):
            dev = BR.frames(store, inp, "dev", "arm_b", u["fold"])
            m = t.keras.models.load_model(str(e.unit_file(u, ".keras")), compile=False)
            doc = json.loads((self.run_ / "restricted" / f"{label}_{cell}_all_bn.json").read_text())
            for n, v in doc["layers"].items():
                m.get_layer(n).moving_mean.assign(np.array(v["installed_moving_mean_float32"], np.float32))
                m.get_layer(n).moving_variance.assign(np.array(v["installed_moving_variance_float32"], np.float32))
            ev, _ = BR.evaluate(m, dev, 16, "rebuilt")
            rows = read_csv(self.run_ / "restricted" / f"{label}_{cell}_all_dev.csv")
            self.assertEqual([r["score_attack"] for r in rows], [repr(float(x)) for x in ev["p"][:, 1]], (label, cell))

    def test_public_texts(self):
        _, _, inp = env().inputs()
        keys = list(inp.official)[:200]
        for p in (self.run_ / "public").iterdir():
            text = p.read_text(encoding="utf-8")
            self.assertFalse(any(k in text for k in keys), p.name)
            for s in (str(Path.home()), "/Users/", "/home/"):
                self.assertNotIn(s, text, p.name)


def stop_cfg(**kw) -> Path:
    return env().config(units=kw.pop("units", [U1]), duplicate=kw.pop("duplicate", "none"), mc=kw.pop("mc", ()), **kw)


class TestZBTrialStops(unittest.TestCase):
    def setUp(self):
        need_arch(self)
        self.e = env()

    def failed(self, rc, run, check=None):
        self.assertEqual(rc, 1)
        st = json.loads((run / "status.json").read_text())
        self.assertEqual(st["status"], "FAIL")
        self.assertFalse((run / "public" / "cells.csv").exists())
        if check:
            self.assertEqual((st.get("failed_check") or {}).get("check"), check, st.get("reason"))
        self.assertEqual(stale_left(), [])
        return st

    def test_topology_in_a_trial(self):
        real = BR.load_model

        def channel_masks(path, h):
            m = real(path, h)
            m.get_layer("dropout1").noise_shape = (None, 1, 1, 32)
            return m
        rc, out, err, run = self.e.run(stop_cfg(), br={"load_model": channel_masks})
        st = self.failed(rc, run, "topology")
        self.assertIn("noise_shape", st["reason"])

    def test_e00_through_the_graph_not_reproduced(self):
        orig = E.reestimate_cell

        def bumped(*a, **k):
            out = orig(*a, **k)
            if a[9].endswith("E00 chain"):
                n = next(iter(out))
                out[n] = {**out[n], "mean32": out[n]["mean32"] + np.float32(1.0)}
            return out
        rc, out, err, run = self.e.run(stop_cfg(), f={"reestimate_cell": bumped})
        self.failed(rc, run, "E00_chain")

    def test_mask_frequency(self):
        rc, out, err, run = self.e.run(stop_cfg(), f={"UNIFORM": lambda rng, shape: np.ones(shape, np.float32)})
        st = self.failed(rc, run, "masks")
        self.assertEqual(st["failed_check"]["values"]["layers"]["dropout2"]["zeros"], 0)

    def test_duplicates(self):
        orig = E.reestimate_cell

        def bumped(*a, **k):
            out = orig(*a, **k)
            if a[9].endswith("explicit"):
                n = next(iter(out))
                out[n] = {**out[n], "mean32": out[n]["mean32"] + np.float32(1.0)}
            return out
        rc, out, err, run = self.e.run(stop_cfg(units=[U2], duplicate="all"), f={"reestimate_cell": bumped})
        st = self.failed(rc, run, "duplicates")
        self.assertEqual(st["failed_check"]["values"]["layers"], ["bn1_1", "bn1_final"])

    def test_determinism(self):
        def bump(stats):
            n = next(iter(k for k, v in stats.items() if not v["reused"]))
            return {**stats, n: {**stats[n], "mean64": stats[n]["mean64"] * (1 + 1e-12)}}
        rc, out, err, run = self.e.run(stop_cfg(units=[U3]), f={"REPEAT_HOOK": bump})
        self.failed(rc, run, "determinism")

    def test_refusals_before_any_folder(self):
        out = Path(tempfile.mkdtemp(prefix="runs-", dir=self.e.tmp))
        rc, o, err, run = self.e.run(stop_cfg(note=False), out=out)
        self.assertEqual((rc, run), (1, None))
        self.assertIn("analysis.sha256 is null", err)
        rc, o, err, run = self.e.run(stop_cfg(), out=out, f={"REPO_STATE": lambda root: {"commit": "abcdef0", "dirty": True}})
        self.assertEqual((rc, run), (1, None))
        self.assertIn("not clean", err)
        rc, o, err, run = self.e.run(stop_cfg(), out=out, attempt=2)
        self.assertEqual((rc, run), (1, None))
        left = Path(tempfile.mkdtemp(prefix=E.VIEWS_PREFIX, dir=self.e.vt))
        try:
            rc, o, err, run = self.e.run(stop_cfg(), out=out)
        finally:
            shutil.rmtree(left)
        self.assertEqual((rc, run), (1, None))
        self.assertIn("views folder", err)
        rc, o, err, run = self.e.run(stop_cfg(), out=out)
        self.assertEqual(rc, 0, err[-2000:])
        self.assertRegex(run.name, r"^20261123-ANETBN2X2-custom-abcdef0$")
        rc, o, err, run2 = self.e.run(stop_cfg(), out=out)
        self.assertEqual(rc, 1)
        self.assertIn("--attempt 2", err)

    def test_frozen_note_changed(self):
        """Una nota diversa da analysis.sha256 (modificata dopo il congelamento): check-inputs si ferma."""
        self.enterContext(patched([(FR, {"tf_state": lambda: "not imported (test)"})]))    # check-inputs arriva in fondo se il controllo manca
        rc, out, err, run = self.e.run(stop_cfg(mutate=lambda d: d["analysis"].update(sha256="0" * 64)), cmd="check-inputs")
        self.assertEqual((rc, run), (1, None))
        self.assertRegex(err, r"frozen note NOTE\.md: SHA-256 [0-9a-f]{64} differs from analysis\.sha256 of the configuration")

    def test_threads_of_the_preregistration(self):
        """Thread della preregistrazione C2 (dai file fissati) diversi da quelli della configurazione: check-inputs si ferma."""
        self.enterContext(patched([(FR, {"tf_state": lambda: "not imported (test)"})]))    # check-inputs arriva in fondo se il controllo manca
        real = A.load_pins

        def other(run_cfg, base):
            pins = real(run_cfg, base)
            pins.cfg_pr = json.loads(json.dumps(pins.cfg_pr))
            pins.cfg_pr["training"]["threads"]["intra_op"] += 1
            return pins
        with patched([(A, {"load_pins": other})]):
            rc, out, err, run = self.e.run(stop_cfg(), cmd="check-inputs")
        self.assertEqual((rc, run), (1, None))
        self.assertIn("threads: the pre-registration threads differ from this configuration", err)

    def test_unit_outside_the_plan(self):
        rc, out, err, run = self.e.run(stop_cfg(units=[{**U1, "seed": 45}]), cmd="check-inputs")
        self.assertEqual(rc, 1)
        self.assertIn("is not a position of the run anet_v1_p4", err)

    def test_code_pins(self):
        for f in A.CODE_FILES:
            def mut(d, f=f):
                d["code"][f] = "0" * 64
            rc, out, err, run = self.e.run(stop_cfg(mutate=mut))
            self.assertEqual((rc, run), (1, None))
            self.assertIn(f"code: {f} differ from the SHA-256 pinned", err)
        rc, out, err, run = self.e.run(stop_cfg(mutate=lambda d: d["keras_functions"].update(sha256="0" * 64)))
        self.assertEqual((rc, run), (1, None))
        self.assertIn("another Keras version", err)

    def test_read_guard_on_aneteval(self):
        with guard_off():
            forbidden = self.e.base / "results" / "aneteval"
            forbidden.mkdir(parents=True, exist_ok=True)
            (forbidden / "x.txt").write_text("x")

        def peek(a):
            open(forbidden / "x.txt").close()
            return a
        rc, out, err, run = self.e.run(stop_cfg(), f={"VIEW_HOOK": peek})
        st = self.failed(rc, run)
        self.assertIn("forbidden folder", st["reason"])
        self.assertNotIn(str(self.e.base), json.dumps(st))

    def test_check_inputs(self):
        self.enterContext(patched([(FR, {"tf_state": lambda: "not imported (test)"})]))
        rc, out, err, run = self.e.run(stop_cfg(units=[U1, U12]), cmd="check-inputs")
        self.assertEqual(rc, 0, err[-2000:])
        self.assertIn("RESULT: PASS (check-inputs)", out)
        self.assertIn("ANETRUN configuration", out)
        for mutate, needle in ((lambda c: c.update(network="AttackNetV2_1"), "network, fold, seed, patience"),
                               (lambda c: c.update(early_stopping_patience=12), "network, fold, seed, patience"),
                               (lambda c: c.update(fitting_keys_sha256="0" * 64), "keys of the manifests differ")):
            with self.e.altered_card(U1, mutate):
                rc, out, err, run = self.e.run(stop_cfg(), cmd="check-inputs")
            self.assertEqual(rc, 1, needle)
            self.assertIn(needle, err)


# ============================================================================ H. lanciatore

LAUNCH = "delivery/anetbn2x2/launch.zsh"
FAKE_COMMAND = CBF.FAKE_COMMAND


class TestHLaunch(CBF.TestHLaunch):
    """I test del lanciatore registrato (check_pad_arch_bn_factorial.TestHLaunch) su delivery/anetbn2x2/launch.zsh, con i nomi
    di questo comando (variabili ANETBN2X2_, scripts/pad_anet_bn_factorial.py finto)."""

    def setUp(self):
        if any(shutil.which(t) is None for t in ("zsh", "caffeinate", "pmset", "sw_vers", "top", "memory_pressure", "git")):
            skip_missing(self, "macOS tools")
        self.tmp = Path(tempfile.mkdtemp(prefix="anetbn2x2-launch-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.repo = self.tmp / "outer" / "repo"
        for d in ("scripts", "delivery/anetbn2x2", ".venv/bin"):
            (self.repo / d).mkdir(parents=True)
        shutil.copy2(HERE.parents[1] / LAUNCH, self.repo / LAUNCH)
        (self.repo / "scripts" / "pad_anet_bn_factorial.py").write_text(FAKE_COMMAND, encoding="utf-8")
        os.symlink(sys.executable, self.repo / ".venv" / "bin" / "python")
        self.logs, self.calls, self.ttmp = self.tmp / "logs", self.tmp / "calls.jsonl", self.tmp / "t"
        self.ttmp.mkdir()
        subprocess.run(["git", "-c", "init.defaultBranch=main", "init", "-q", str(self.repo)], env=self.git_env(), check=True,
                       capture_output=True, timeout=60)
        (self.repo / ".git" / "info").mkdir(exist_ok=True)
        (self.repo / ".git" / "info" / "exclude").write_text("/scripts/\n/delivery/\n/.venv/\n", encoding="utf-8")

    def git_env(self) -> dict:
        env_ = {k: v for k, v in os.environ.items() if not k.startswith(("TF_NUM_", "ANETBN2X2_", "ARCHBN2X2_", "GIT_"))}
        env_.update({"GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1", "GIT_CEILING_DIRECTORIES": str(self.tmp.resolve())})
        return env_

    def launch(self, *args, attempt="1", nice=0, battery=False, powermode=0, lowpower=None, log_dir=None, start=True, **rc):
        env_ = self.git_env()
        if not start:
            env_["FAKE_NO_START"] = "1"
        fake = self.tmp / "fakebin"
        fake.mkdir(exist_ok=True)
        source = "Battery Power" if battery else "AC Power"
        extra = "" if lowpower is None else f"; echo ' lowpowermode {lowpower}'"
        (fake / "pmset").write_text(f"#!/bin/sh\nif [ \"$2\" = batt ]; then echo \"Now drawing from '{source}'\"; "
                                    f"else echo ' powermode {powermode}'{extra}; fi\n", encoding="utf-8")
        (fake / "ps").write_text(f"#!/bin/sh\necho '  {nice}'\n", encoding="utf-8")
        for tool in ("pmset", "ps"):
            (fake / tool).chmod(0o755)
        env_["PATH"] = f"{fake}{os.pathsep}{env_.get('PATH', '')}"
        env_["ZDOTDIR"] = str(fake)
        env_["TMPDIR"] = str(self.ttmp)
        env_.update({"ANETBN2X2_LOG_DIR": str(log_dir or self.logs), "FAKE_LOG": str(self.calls), **({"ANETBN2X2_ATTEMPT": attempt} if attempt else {})})
        env_.update({f"FAKE_RC_{k}": str(v) for k, v in rc.items()})
        r = subprocess.run(["zsh", LAUNCH, *args], cwd=self.repo, env=env_, capture_output=True, text=True, timeout=120)
        calls = [json.loads(line) for line in self.calls.read_text().splitlines()] if self.calls.exists() else []
        return r, calls

    def test_head_line_names_this_launcher(self):
        r, calls = self.launch("trial")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("written by delivery/anetbn2x2/launch.zsh (not by the trial)", self.conditions())
        self.assertIn("scripts/pad_anet_bn_factorial.py trial --attempt 1 --i-am-authorized", self.conditions())

    def test_registered_launcher_with_the_names_of_this_command(self):
        """Il lanciatore è quello registrato con i soli nomi cambiati (commenti di testa a parte)."""
        reg = (HERE.parents[1] / "delivery" / "archbn2x2" / "launch.zsh").read_text(encoding="utf-8")
        mine = (HERE.parents[1] / LAUNCH).read_text(encoding="utf-8")
        for o, n in (("ARCHBN2X2_", "ANETBN2X2_"), ("delivery/archbn2x2/launch.zsh", "delivery/anetbn2x2/launch.zsh"),
                     ("scripts/pad_arch_bn_factorial.py", "scripts/pad_anet_bn_factorial.py")):
            reg = reg.replace(o, n)
        body = lambda t: [ln for ln in t.splitlines() if not ln.startswith("#")]  # noqa: E731
        self.assertEqual(body(mine), body(reg))


class ZYSuiteOutput(unittest.TestCase):
    def test_no_warning_or_personal_path_in_the_output(self):
        need_arch(self)
        tmp = Path(tempfile.mkdtemp(prefix="anetbn2x2-output-"))
        self.addCleanup(shutil.rmtree, tmp, True)
        r = subprocess.run([sys.executable, "-I", "-B", str(HERE), "TestCStructure", "TestAEngine"], cwd=str(tmp), env={**os.environ, "TMPDIR": str(tmp)},
                           capture_output=True, text=True, timeout=900)
        text = r.stdout + r.stderr
        self.assertEqual(r.returncode, 0, text[-2000:])
        self.assertNotIn("Warning", text)
        for t in (str(Path.home()), str(ROOT), "/Users/", "/home/"):
            self.assertNotIn(t, text)


class ZZRepositoryUntouched(unittest.TestCase):
    def test_declared_skips_only(self):
        self.assertEqual(sorted(MISSING_INPUT), ["delivered plan", "macOS tools", "reference architecture", "tensorflow"])


def snapshot() -> dict:
    out = {}
    for d in ("results", "data", "export"):
        p = ROOT / d
        out[d] = sorted(os.listdir(p)) if p.is_dir() else None
    for d in ("results/anetbn2x2", "delivery/anetbn2x2"):
        p = ROOT / d
        out[d] = sorted((str(q), q.stat().st_size, q.stat().st_mtime_ns) for q in p.rglob("*")) if p.is_dir() else None
    return out


class QuietRunner(unittest.TextTestRunner):
    def run(self, test):
        with warnings.catch_warnings():
            warnings.simplefilter("default")
            warnings.filterwarnings("ignore", message=RANDRANGE_WARNING, category=DeprecationWarning)
            self.warnings = None
            return super().run(test)


def main() -> int:
    CBF.tmp_outside_repo()
    before = snapshot()
    suite_guard()
    argv = [sys.argv[0]] + [a for a in sys.argv[1:] if a != "--verbose"] + (["-v"] if "--verbose" in sys.argv else [])
    try:
        result = unittest.main(argv=argv, exit=False, verbosity=1, testRunner=QuietRunner).result
    finally:
        if ENV is not None:
            ENV.close()
    after = snapshot()
    changed = before != after
    skipped = [f"{t.id()}: {r}" for t, r in result.skipped]
    print(f"tests run: {result.testsRun}, failures: {len(result.failures)}, errors: {len(result.errors)}, skipped: {len(skipped)}")
    for s in skipped:
        print(f"skipped {s}")
    if changed:
        print("ERROR: the repository outputs changed during the tests")
    ok = result.wasSuccessful() and not changed
    print("RESULT: PASS" if ok else "RESULT: FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
