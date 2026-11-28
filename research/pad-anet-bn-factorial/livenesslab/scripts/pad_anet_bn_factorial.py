"""
La ristima BN 2x2 del follow-up registrato della C2 (delivery/pad-arch-score-followup/PROTOCOL.md §4) estesa alle tre
AttackNet (AttackNetV1, AttackNetV2_1, AttackNetV2_2) su richiesta del coordinatore (25/11/2026): stesse celle E00, E10,
E01, E11, stesse viste (semi 101-108), stesse metà Monte Carlo, stessa soglia 0,5, stessi controlli e stesse uscite della
prova registrata di LivenessNet e ResNet-18 (scripts/pad_arch_bn_factorial.py, PR #43), sui 72 checkpoint dei sei run
ANETRUN (20261122-ANETRUN-<rete>-p4-*, 20261123-ANETRUN-<rete>-p12-*). Solo fitting e development: nessun frame di test
assemblato o valutato, nessun punteggio o metrica del test letto.

Riuso del motore registrato (forma scelta per la differenza più piccola da rivedere): il file registrato
scripts/pad_arch_bn_factorial.py non è toccato. Questo modulo lo legge, ne controlla lo SHA-256 (ENGINE_SHA256: un
motore diverso ferma l'import), applica al testo le sole sostituzioni dichiarate in SUBSTITUTIONS (ognuna deve comparire
esattamente il numero di volte dichiarato, altrimenti l'import si ferma) e lo esegue come modulo privato (ENGINE, nome
pad_anet_bn_engine: il modulo registrato pad_arch_bn_factorial, se importato altrove, resta intatto). Poi assegna al
modulo privato le costanti delle AttackNet e le funzioni ridefinite qui. Le funzioni del motore leggono i nomi globali
al momento della chiamata, quindi ogni funzione non ridefinita gira identica e usa le ridefinizioni.

Sostituzioni nel testo (SUBSTITUTIONS): solo letterali dentro funzioni che restano del motore: identificativo del run
(ANETBN2X2), testo del comando registrato, chiavi del codice fissato, sorgente della ricetta (pad_anet_comparison.
anet_trainer), strati Dropout attesi (EXPECTED_DROPOUT al posto del controllo «ResNet-18 senza Dropout»), cartelle
vietate richieste (results/archeval e results/aneteval), chiave dell'impronta della configurazione dei run genitori
(anetrun_configuration), messaggi che nominano ARCHRUN: 13 sostituzioni. Nessuna tocca una funzione ridefinita qui
(build_parser compreso: l'aiuto dei suoi argomenti è scritto nella ridefinizione), perché lì non avrebbe effetto.

Costanti assegnate (dipendono dalla rete o dai run genitori): DEFAULT_CONFIG, DEFAULT_OUT_ROOT, CONFIG_SCHEMA,
RUN_SCHEMA, SCOPES (pilot, p4-36, p12-36, custom), RUN_ID_RE e LOOKS_LIKE_RUN (ANETBN2X2), NETWORKS (le tre AttackNet),
PARENT_RUNS (i sei run ANETRUN con la loro patience), EXTRA_PROTECTED, TEST_READ, PR (ParentModule: pad_arch_run con le
sole sostituzioni dei run ANETRUN). Invariati: VIEWS_PREFIX (archbn2x2-views-: una cartella delle viste lasciata da una
delle due prove ferma l'avvio dell'altra), SEED_NAMESPACE (lo stesso frame ha le stesse viste e le stesse maschere per
nome di strato nelle due prove), ricetta, celle, tolleranze, uscite.

Funzioni ridefinite (e perché):
- structure: le AttackNet hanno rami (y1 alimenta la LeakyReLU e la fusione) e Concatenate (V1, V2_1) o Add (V2_2):
  la catena richiesta dal motore le rifiuterebbe. Qui: classi fra ANET_CLASSES; topologia uguale a quella del registro
  (pad_anet_models.topology sulla forma d'ingresso del modello); model.layers in ordine topologico; Dropout e rate del
  checkpoint uguali alla configurazione, noise_shape None; attivi = i Dropout antenati nel grafo di almeno una BN
  (dropout1 e dropout2; dropout_dense mai), a monte di ogni BN = i Dropout attivi suoi antenati nel grafo. Restituisce
  anche gli ingressi di ogni strato e il nome dell'ingresso del modello (la chiave «chain» resta: è l'ordine del
  percorso strato per strato, e la sua presenza fa girare il controllo E00 lungo il percorso del motore).
- moments_pass: il percorso strato per strato del motore segue una catena (x = uscita del precedente); qui segue il
  grafo: ogni strato riceve le uscite dei suoi ingressi (una lista per Concatenate e Add, nell'ordine della chiamata),
  ogni uscita è tenuta finché serve. Su una catena è lo stesso calcolo del motore (provato bit per bit dalla suite su
  LivenessNet). Maschere, conteggi, training=False e sotto-modello senza dropout invariati.
- check_units (involucro): la rete di ogni unità deve essere quella del suo run ANETRUN.
- check_code e check_recipe: fissano pad_anet_run.py e il motore registrato; la ricetta è quella di anet_trainer.
- declared_inputs, load_pins e load_all: i run genitori sono quelli di pad_anet_run (configurazione
  delivery/anetrun/pad_anet_run.json). load_pins ripete di pad_anet_run.load_pins: la configurazione della PR A, il
  codice, il record della prova C5 con il SHA256SUMS del pacchetto, i tre file del piano per SHA-256 ancorato a quel
  SHA256SUMS, l'ordine dei run, la configurazione della PR #27, il batch dello stimatore contro la PR #27 e gli ordini
  delle tre AttackNet contro la PR A; ogni unità dell'ambito deve essere una posizione del piano del suo run. Non ripete
  (elenco completo nella docstring di load_pins): la rigenerazione del piano, perché legge metriche di test, e i
  controlli che servono solo al check-estimator o ai run ANETRUN. Il controllo del modello caricato usa il registro
  (pad_anet_comparison.check_loaded con la configurazione della PR A).
- measure_costs, estimate_unit, cmd_measure, build_parser: le tre AttackNet (stessa composizione della stima di
  LivenessNet nella nota registrata §8, con gli strati riusabili ricavati dalla struttura: bn1_1 e bn1_final).

  .venv/bin/python -I -B scripts/pad_anet_bn_factorial.py check-inputs [--config delivery/anetbn2x2/pad_anet_bn_factorial.json]
  nohup caffeinate -dims .venv/bin/python -I -B scripts/pad_anet_bn_factorial.py trial --i-am-authorized > <log fuori dal repository> 2>&1 &
  .venv/bin/python -I -B scripts/pad_anet_bn_factorial.py measure     # tempi sintetici: nessun dato letto

Uscite (results/anetbn2x2/<YYYYMMDD>-ANETBN2X2-<ambito>-<commit>[-r<k>]): quelle del motore registrato. Formati:
configurazione pad-anet-bn-factorial-config/1, run pad-anet-bn-factorial/1.
"""
import argparse
import collections
import gc
import hashlib
import json
import re
import sys
import time
import types
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import nuaa_bn_recalibration as BR  # noqa: E402
import nuaa_folds_run as FR  # noqa: E402
import nuaa_session_ablation_run as SR  # noqa: E402
import pad_anet_comparison as C  # noqa: E402
import pad_anet_models as AN  # noqa: E402
import pad_anet_run as NR  # noqa: E402
import pad_arch_comparison as PAC  # noqa: E402
import pad_arch_models as AM  # noqa: E402
import pad_arch_run as R  # noqa: E402

Failure, fail = FR.Failure, FR.fail
sha256_bytes, read_regular, rel_path, parse_csv = FR.sha256_bytes, FR.read_regular, FR.rel_path, FR.parse_csv

THIS_FILE = "scripts/pad_anet_bn_factorial.py"
ENGINE_FILE = "scripts/pad_arch_bn_factorial.py"
ENGINE_PATH = HERE.parent / "pad_arch_bn_factorial.py"           # il motore registrato, accanto a questo file
ENGINE_SHA256 = "17412b40f95120a8d6d6f5ace6398cd68f22eca59c1e84222a5f4bb055d27c31"   # PR #43
ENGINE_NAME = "pad_anet_bn_engine"

# (testo del motore, testo sostitutivo, occorrenze attese): solo letterali in funzioni che restano del motore
SUBSTITUTIONS = (
    ('            fail(f"configuration: parent_runs.{r}.run_id must be an ARCHRUN run id of {r}")',
     '            fail(f"configuration: parent_runs.{r}.run_id must be an ANETRUN run id of {r}")', 1),
    ('    _keys(cfg["code"], ["scripts/pad_arch_run.py"], "code")\n    if not SR._hex(cfg["code"]["scripts/pad_arch_run.py"]):',
     '    _keys(cfg["code"], list(CODE_FILES), "code")\n    if not all(SR._hex(v) for v in cfg["code"].values()):', 1),
    ('    if (rc["source"], rc["function"], rc["variable"]) != ("scripts/pad_arch_comparison.py", "trial_trainer", "aug"):\n'
     '        fail("configuration: recipe must be the Sequential aug of pad_arch_comparison.trial_trainer")',
     '    if (rc["source"], rc["function"], rc["variable"]) != RECIPE_SOURCE:\n'
     '        fail("configuration: recipe must be the Sequential aug of pad_anet_comparison.anet_trainer")', 1),
    ('    if dr["networks"]["ResNet-18"] != {"active": [], "layers": {}}:\n        fail("configuration: ResNet-18 has no Dropout layer")',
     '    if dr["networks"] != EXPECTED_DROPOUT:\n        fail("configuration: dropout.networks must be EXPECTED_DROPOUT (the Dropout layers and '
     'rates of pad_anet_models, dropout1 and dropout2 active)")', 1),
    ('"configuration: estimator.batch must be 16 and estimator.orders the orders of pad_arch_run"',
     '"configuration: estimator.batch must be 16 and estimator.orders the orders of pad_anet_models.bn_order"', 1),
    ('    if "results/archeval" not in rg["forbidden_paths"] or not set(REQUIRED_PATTERNS)',
     '    if not set(FORBIDDEN_REQUIRED) <= set(rg["forbidden_paths"]) or not set(REQUIRED_PATTERNS)', 1),
    ('"configuration: read_guard must forbid results/archeval and the test names',
     '"configuration: read_guard must forbid results/archeval and results/aneteval and the test names', 1),
    ('the ARCHRUN configuration and the restricted "', 'the ANETRUN configuration and the restricted "', 1),
    ('print(f"CHECK-INPUTS: configuration {cfg_sha[:12]}; ARCHRUN configuration', 'print(f"CHECK-INPUTS: configuration {cfg_sha[:12]}; ANETRUN configuration', 1),
    ("does not have the form YYYYMMDD-ARCHBN2X2-<scope>", "does not have the form YYYYMMDD-ANETBN2X2-<scope>", 1),
    ('    return "python -I -B scripts/pad_arch_bn_factorial.py "', '    return "python -I -B scripts/pad_anet_bn_factorial.py "', 1),
    ('    rid = f"{date}-ARCHBN2X2-{cfg', '    rid = f"{date}-ANETBN2X2-{cfg', 1),
    ('"archrun_configuration": run_cfg_sha', '"anetrun_configuration": run_cfg_sha', 1),
)


def engine_source(path: Path = None) -> str:
    """Il testo del motore registrato con le sostituzioni dichiarate: SHA-256 dei byte letti uguale a ENGINE_SHA256,
    ogni sostituzione presente esattamente il numero di volte dichiarato (contato prima di applicarla)."""
    b = Path(path or ENGINE_PATH).read_bytes()
    if sha256_bytes(b) != ENGINE_SHA256:
        fail(f"engine: {ENGINE_FILE} differs from the registered SHA-256 (PR #43): this command runs only on the registered engine")
    text = b.decode("utf-8")
    for old, new, count in SUBSTITUTIONS:
        if text.count(old) != count:
            fail(f"engine: a declared substitution occurs {text.count(old)} times, {count} expected: {old[:60]!r}")
        text = text.replace(old, new)
    return text


def load_engine(path: Path = None) -> types.ModuleType:
    """Il motore registrato con le sostituzioni, eseguito come modulo privato (pad_anet_bn_engine, non in sys.modules)."""
    p = Path(path or ENGINE_PATH)
    m = types.ModuleType(ENGINE_NAME)
    m.__file__ = str(p)
    # il nome del file passato a compile è quello del motore registrato: nelle tracce d'errore i numeri di riga coincidono
    # (le sostituzioni non aggiungono né tolgono righe), ma per le righe sostituite il testo mostrato è quello originale del
    # file registrato, non quello eseguito (il testo eseguito di una riga è in SUBSTITUTIONS)
    exec(compile(engine_source(p), str(p), "exec"), m.__dict__)  # noqa: S102 - il testo è quello registrato più SUBSTITUTIONS
    return m


ENGINE = E = load_engine()

# ============================================================================ costanti delle AttackNet

NETWORKS = AN.NETWORKS
PARENT_RUNS = {r: p for r, (_, p) in NR.RUNS.items()}                      # anet_v1_p4 -> 4, ...
SCOPES = ("pilot", "p4-36", "p12-36", "custom")
CODE_FILES = ("scripts/pad_anet_run.py", ENGINE_FILE)
RECIPE_SOURCE = ("scripts/pad_anet_comparison.py", "anet_trainer", "aug")
FORBIDDEN_REQUIRED = ("results/archeval", "results/aneteval")
ANET_CLASSES = ("InputLayer", "Conv2D", "LeakyReLU", "BatchNormalization", "Concatenate", "Add", "MaxPooling2D", "Dropout", "Flatten",
                "Dense", "Activation")


def registry_dropout(network: str) -> dict:
    """Strati Dropout e rate di una AttackNet dal registro (pad_anet_models.layer_spec)."""
    return {s["name"]: float(s["extras"][1]) for s in AN.layer_spec(network) if s["cls"] == "Dropout"}


# attivi scritti per esteso (non ricavati con la funzione del grafo che controllano)
EXPECTED_DROPOUT = {n: {"active": ["dropout1", "dropout2"], "layers": registry_dropout(n)} for n in NETWORKS}

TEST_READ = (
    "no test frame is assembled or evaluated and no test score or metric is read. check-inputs and trial read: this configuration; "
    "the registered engine scripts/pad_arch_bn_factorial.py (SHA-256, run with the declared substitutions); the configuration of the "
    "six ANETRUN runs (delivery/anetrun/pad_anet_run.json, pinned) and the files it pins that this command checks: the PR A "
    "configuration with what pad_anet_comparison.load_config reads (the C2 pre-registration and the configurations it pins, the PR #27 "
    "configuration), the code files, the status.json and trial.json of the official C5 trial with the PR A package SHA256SUMS, "
    "run_matrix.csv, run_order.csv and run_caps.csv by SHA-256 (not regenerated: their regeneration reads the public results of the C2 "
    "evaluation, which hold test metrics); the source of pad_anet_comparison.py (the augmentation recipe of anet_trainer, read with "
    "the AST) and of the Keras 2.15 preprocessing module (SHA-256); what pad_arch_comparison.load_inputs reads (the M2 manifests, the "
    "cache hashed whole, the extracted frames file loaded whole: both frame files also hold frames of the held-out subjects; the cells "
    "run, the folds run status, restricted SHA256SUMS and extracted_frames.csv, the LivenessNet architecture file, the status and "
    "restricted SHA256SUMS of the two accepted runs and one accepted card); of each ANETRUN run its status.json and restricted "
    "SHA256SUMS and, per unit of the scope, only <unit>.keras, <unit>_card.json, <unit>_bn_statistics.json, <unit>_dev_ordinary.csv "
    "and <unit>_dev_re-estimated.csv (development rows only). trial, in addition: the image arrays of the cache, loaded whole into the "
    "frame store, of which only the fitting and development frames of arm B are assembled (an explicit check refuses any other role). "
    "No command loads the fold schema (fold<k>_test.csv), opens a test score file or anything under results/archeval or "
    "results/aneteval or the other folders of read_guard.forbidden_paths (the delivery/ folders that hold test metrics): an audit hook on every Python open compares the opened file by identity and refuses the forbidden folders and "
    "names, any undeclared file under results/ and data/, and any file outside the repository other than the Python installation, the "
    "system folders, the temporary folder and the Keras configuration folder")


class ParentModule:
    """pad_arch_run per il motore (il suo nome PR), con le sole sostituzioni dei run ANETRUN: RUN_TAG e RUN_ID_RE di
    pad_anet_run, ordini della ristima delle tre AttackNet (pad_anet_models.bn_order), controllo del checkpoint caricato
    con il registro e la configurazione della PR A (impostata da load_all). Ogni altro nome usato dal motore viene da
    pad_arch_run, letto al momento (i suoi punti d'iniezione restano quelli); un nome fuori da DELEGATED non esiste qui."""
    DELEGATED = ("ARM", "ENVIRONMENT", "MACHINE", "ROOT", "SCORE_COLUMNS", "cell", "fail_cleanup", "folder_arg", "path_text", "pr27_checks",
                 "reestimate", "require_threads", "root_kind", "threads_rule", "unit_frames", "write_public", "write_restricted_sums",
                 "write_status")
    RUN_TAG = NR.RUN_TAG
    RUN_ID_RE = NR.RUN_ID_RE
    EXTRA_PROTECTED = NR.EXTRA_PROTECTED

    def __init__(self):
        self.cfg_c5 = None

    @staticmethod
    def expected_orders() -> dict:
        return {n: list(AN.bn_order(n)) for n in NETWORKS}

    def check_loaded(self, model, cfg_pr, network: str):
        if self.cfg_c5 is None:
            fail("the PR A configuration is not loaded: the checkpoint cannot be checked against the registry")
        return C.check_loaded(model, self.cfg_c5, network)

    def __getattr__(self, k):
        if k in ParentModule.DELEGATED:
            return getattr(R, k)
        raise AttributeError(f"{k} is not used by the engine through pad_arch_run in this command")


PARENT = ParentModule()


# ============================================================================ grafo e struttura

def graph_of(model) -> dict:
    """Il grafo di un modello funzionale: ordine di model.layers (senza l'ingresso), ingressi di ogni strato nell'ordine
    della chiamata (AM.model_topology), nome dell'ingresso del modello."""
    topo = AM.model_topology(model)
    names = [l.name for l in model.layers]
    return {"chain": names[1:], "inbound": {n: tuple(topo[n][1]) for n in names[1:]}, "input": names[0]}


def ancestors(topo: dict, order) -> dict:
    """Per ogni strato l'insieme dei suoi antenati nel grafo (order: un ordine topologico)."""
    out = {}
    for n in order:
        s = set()
        for i in topo[n][1]:
            s |= out[i] | {i}
        out[n] = s
    return out


def structure(model, network: str, cfg: dict) -> dict:
    """La struttura su cui contano le celle con dropout, controllata sul checkpoint caricato (vedi la docstring del modulo).
    Ogni difetto: ControlFailure topology."""
    topo = AM.model_topology(model)
    classes = {l.name: type(l).__name__ for l in model.layers}

    def refuse(msg, **v):
        raise E.ControlFailure("topology", {"network": network, **v}, f"{network}: {msg}")
    if network not in NETWORKS:
        refuse("not one of the three AttackNets of this command")
    dc = cfg["dropout"]["networks"][network]
    bad = sorted(n for n, c in classes.items() if c not in ANET_CLASSES)
    if bad:
        refuse("layers of classes outside those of the AttackNets are refused", classes=sorted({classes[n] for n in bad}))
    shape = tuple(int(x) for x in model.input_shape[1:])
    try:
        want = AN.topology(network, shape)
    except AN.ModelProblem as e:
        refuse(str(e))
    if topo != want:
        diff = sorted(set(topo) ^ set(want)) or sorted(n for n in topo if topo[n] != want[n])
        refuse("the graph differs from the registry topology (pad_anet_models.topology)", layers=diff)
    names = [l.name for l in model.layers]
    pos = {n: i for i, n in enumerate(names)}
    for n in names:
        if any(pos[i] >= pos[n] for i in topo[n][1]):
            refuse(f"{n} is fed by a later layer: model.layers is not a topological order")
    drops = {l.name: float(l.rate) for l in model.layers if type(l).__name__ == "Dropout"}
    if drops != {k: float(v) for k, v in dc["layers"].items()}:
        refuse(f"Dropout layers and rates of the checkpoint {drops} differ from the configuration {dc['layers']}")
    if any(l.noise_shape is not None for l in model.layers if type(l).__name__ == "Dropout"):
        refuse("a Dropout layer has a noise_shape: the masks of this command are element-wise")
    anc = ancestors(topo, names)
    bns = [n for n in names if classes[n] == "BatchNormalization"]
    active = [d for d in drops if any(d in anc[b] for b in bns)]
    if active != dc["active"]:
        refuse(f"the Dropout layers upstream of a BatchNormalization {active} differ from dropout.networks.{network}.active {dc['active']}")
    upstream = {b: [d for d in active if d in anc[b]] for b in bns}
    return {**graph_of(model), "active": {d: drops[d] for d in active}, "upstream": upstream}


# ============================================================================ momenti sulle viste lungo il grafo

def moments_pass(tf, model, source, targets, batch: int, st: dict, dropout_on: bool, counter=None, force_chain: bool = False) -> dict:
    """Come il moments_pass del motore, con il percorso strato per strato sul grafo: ogni strato riceve le uscite dei suoi
    ingressi (una lista nell'ordine della chiamata per Concatenate e Add) ed è chiamato con training=False; con
    dropout_on i Dropout attivi sono sostituiti dalle maschere senza stato del motore (mask_of, apply_dropout); un'uscita
    è tolta quando l'ultimo strato del percorso che la usa l'ha usata. Senza dropout attivo né force_chain: il
    sotto-modello del motore, invariato. Le maschere di un Dropout sono contate alla prima passata che lo attraversa."""
    targets = list(targets)
    mom = {n: BR.Moments() for n in targets}
    use_chain = force_chain or (dropout_on and bool(st["active"]))
    if use_chain and st["chain"] is None:
        fail("the layer-by-layer pass needs the graph of the network")
    if not use_chain:
        sub = tf.keras.Model(model.input, [model.get_layer(n).input for n in targets])
    else:
        names = list(st["chain"])
        last = max(names.index(n) for n in targets)
        walk = [model.get_layer(n) for n in names[:last + 1]]          # gli strati del modello che gira (una copia), per nome
        ins = {n: tuple(st["inbound"][n]) for n in names[:last + 1]}
        uses = collections.Counter(i for n in names[:last + 1] for i in ins[n])    # l'ingresso del bersaglio ultimo resta fino alla fine
        count = {d for d in st["active"] if names.index(d) < last} - (counter.done if counter is not None else set())
    for v in source.seeds:
        for i in range(0, source.n, batch):
            xb = source.get(v, i, i + batch)
            with tf.device("/CPU:0"):
                if not use_chain:
                    res = sub(xb, training=False)
                    res = list(res) if isinstance(res, (list, tuple)) else [res]
                    for n, a in zip(targets, res):
                        mom[n].add(np.asarray(a))
                    continue
                out = {st["input"]: tf.convert_to_tensor(xb, tf.float32)}
                left = dict(uses)
                digests = source.digests[i:i + batch]
                for k, layer in enumerate(walk):
                    xs = [out[j] for j in ins[layer.name]]
                    x = xs[0] if len(xs) == 1 else xs
                    if layer.name in mom:
                        mom[layer.name].add(np.asarray(x))
                    if k == last:
                        break
                    for j in ins[layer.name]:
                        left[j] -= 1
                        if left[j] == 0:
                            del out[j]
                    if dropout_on and layer.name in st["active"]:
                        rate = st["active"][layer.name]
                        keep = np.stack([E.mask_of(d, v, layer.name, tuple(x.shape[1:]), rate) for d in digests])
                        if counter is not None and layer.name in count:
                            counter.add(layer.name, keep)
                        out[layer.name] = E.apply_dropout(tf, x, keep, rate)
                    else:
                        out[layer.name] = layer(x, training=False)
    if counter is not None and use_chain and dropout_on:
        counter.done |= count
    return mom


# ============================================================================ configurazione, codice, ricetta

_ENGINE_CHECK_UNITS = E.check_units


def check_units(units) -> list:
    """check_units del motore, più: la rete di ogni unità è quella del suo run ANETRUN."""
    units = _ENGINE_CHECK_UNITS(units)
    for u in units:
        if NR.RUNS[u["run"]][0] != u["network"]:
            fail(f"configuration: scope unit {E.unit_label(u)}: the run {u['run']} holds {NR.RUNS[u['run']][0]}, not {u['network']}")
    return units


def check_code(cfg: dict) -> dict:
    """I file che questo comando fissa oltre a pad_anet_run.json: pad_anet_run.py, il motore registrato, il modulo di
    pre-elaborazione di Keras; più questo file (registrato, non fissato)."""
    got = {"scripts/pad_anet_run.py": sha256_bytes(read_regular(Path(NR.__file__), "code file")),
           ENGINE_FILE: sha256_bytes(read_regular(Path(E.__file__), "code file"))}
    bad = [f for f in CODE_FILES if got[f] != cfg["code"][f]]
    if bad:
        fail(f"code: {', '.join(bad)} differ from the SHA-256 pinned in the configuration")
    k = sha256_bytes(read_regular(E.keras_module_path(), "Keras preprocessing module"))
    if k != cfg["keras_functions"]["sha256"]:
        fail("code: the Keras preprocessing module differs from the SHA-256 pinned in the configuration (another Keras version?)")
    return {**got, "keras.src.layers.preprocessing.image_preprocessing": k, THIS_FILE: sha256_bytes(read_regular(HERE, "code file"))}


def check_recipe(src: str) -> dict:
    """check_recipe del motore sulla funzione del trainer delle AttackNet (pad_anet_comparison.anet_trainer)."""
    r = E.recipe_from_source(src, RECIPE_SOURCE[1], RECIPE_SOURCE[2])
    if r["operations"] != E.RECIPE:
        fail(f"recipe: the Sequential of the training recipe {r['operations']} differs from RECIPE of this script")
    if r["divisions_by_255"] != 1 or not r["applied_with_training_true"]:
        fail("recipe: the training frames must be divided by 255 exactly once and the Sequential applied with training=True")
    return {"operations": [c for c, _, _ in E.RECIPE], "divisions_by_255": 1, "applied_with_training_true": True}


def declared_inputs(cfg: dict, base: Path, run_cfg: dict) -> list:
    """Gli ingressi dichiarati sotto results/ e data/: quelli di pad_arch_comparison.input_paths per la preregistrazione C2
    della PR A, il record della prova C5, i sei run ANETRUN."""
    cfg_c5, _, cfg_pr, pcfg, _ = C.load_config(rel_path(base, run_cfg["comparison"]["path"]), base)
    pp = rel_path(base, cfg_c5["preregistration"]["path"])
    out = list(PAC.input_paths(cfg_pr, pcfg, base, pp).values())
    out.append(rel_path(base, run_cfg["trial_record"]["folder"]))
    out += [rel_path(base, e["folder"]) for e in cfg["parent_runs"].values()]
    return out


def load_pins(run_cfg: dict, base: Path):
    """I controlli di pad_anet_run.load_pins che servono a questo comando, nessuno dei quali legge risultati di test.
    Restituisce un pad_anet_run.Pins con cfg_c5, sha_c5, cfg_pr, pcfg, bn_cfg, code, package, trial, trial_sha,
    positions, files (senza caps e bt_cfg, e senza files["bn_test_config"]).

    Rispetto a pad_anet_run.load_pins non sono ricontrollati:
    - C.load_c2_results e C.plan_texts (i tre file del piano uguali a quelli rigenerati): leggono i file pubblici
      della valutazione C2 (status.json e results.json, che contiene metriche di test); qui i tre file sono controllati per SHA-256
      (pad_anet_run.read_pinned contro pad_anet_run.json, e package_check contro il SHA256SUMS del pacchetto della PR A);
    - la lettura fissata della configurazione della PR #28 (estimator_check.bn_test_config) e
      estimator_check.cap_minutes contro budget.wall_time_cap_minutes della PR #27: servono solo al check-estimator di
      pad_anet_run; questo comando non usa né la PR #28 né quel tetto;
    - estimator.batch contro trial.estimator_batch della configurazione della PR A, e l'ordine di LivenessNet contro
      batchnorm.layers della PR #27: riguardano la ristima dei run ANETRUN; questo comando ristima con estimator.batch
      ed estimator.orders della propria configurazione (16 e pad_anet_models.bn_order, fissati da load_config) e non
      ristima LivenessNet;
    - i tetti di run_caps.csv (pad_anet_run.run_cap_hours): sono i tetti dei run ANETRUN; questo comando ha il proprio
      (cap.wall_minutes), e run_caps.csv è controllato solo per SHA-256."""
    pins = NR.Pins()
    pins.files = {}
    cp, _ = NR.read_pinned(base, run_cfg["comparison"], "PR A configuration")
    pins.cfg_c5, pins.sha_c5, pins.cfg_pr, pins.pcfg, pins.bn_cfg = C.load_config(cp, base)
    pins.files["comparison"] = pins.sha_c5
    pins.code = NR.check_code(run_cfg)
    code_c5 = C.check_code(pins.cfg_c5)
    if {k: v for k, v in pins.code.items() if k in code_c5} != code_c5:
        fail("code: the files pinned by the PR A configuration differ from those pinned by the ANETRUN configuration")
    tr = run_cfg["trial_record"]
    pins.package = NR.package_check(base, run_cfg)
    pins.files["package_sums"] = tr["package_sums"]["sha256"]
    folder = rel_path(base, tr["folder"])
    for fn, key in ((FR.STATUS, "status_sha256"), (PAC.TRIAL_JSON, "trial_json_sha256")):
        if sha256_bytes(read_regular(folder / fn, f"trial record {fn}")) != tr[key]:
            fail(f"trial record {fn}: SHA-256 differs from trial_record.{key}")
    pins.trial, pins.trial_sha = C.load_trial(folder, pins.cfg_c5, pins.sha_c5, code_c5)
    if pins.trial["run_id"] != tr["run_id"] or pins.trial.get("hooks", {}).get("official_configuration") is not True:
        fail(f"trial record: run id {pins.trial['run_id']} or an unofficial trial; the configuration requires the official {tr['run_id']}")
    pins.files["trial_status"], pins.files["trial_json"] = tr["status_sha256"], tr["trial_json_sha256"]
    plan = {}
    for k in NR.PLAN_KEYS:
        _, plan[k] = NR.read_pinned(base, run_cfg["plan_files"][k], f"{k}.csv")
        pins.files[k] = sha256_bytes(plan[k])
    if [r["run"] for r in parse_csv(plan["run_order"], C.ORDER_COLUMNS, "run_order.csv")] != list(NR.RUNS):
        fail("run_order.csv: the six runs are not in the order of the ANETRUN configuration")
    pins.positions = {r: NR.run_positions(plan["run_matrix"], r) for r in NR.RUNS}
    ec = run_cfg["estimator_check"]
    _, brb = NR.read_pinned(base, ec["bn_recalibration_config"], "PR #27 configuration")
    if sha256_bytes(brb) != pins.cfg_c5["bn_recalibration_config"]["sha256"]:
        fail("the PR #27 configuration of the ANETRUN configuration differs from the one of the PR A configuration")
    if pins.bn_cfg["evaluation"]["batch"] != run_cfg["estimator"]["batch"]:
        fail("estimator: the batch differs from the PR #27 configuration")
    for n in NETWORKS:
        if run_cfg["estimator"]["orders"][n] != pins.cfg_c5["architectures"]["networks"][n]["batchnorm_names"]:
            fail(f"estimator: the order of {n} differs from the PR A configuration")
    pins.files["bn_recalibration_config"] = ec["bn_recalibration_config"]["sha256"]
    return pins


def load_all(a, base: Path, cfg_p: Path, outside_extra=()) -> tuple:
    """load_all del motore con i run genitori di pad_anet_run: configurazione, guardia delle letture, file fissati
    (load_pins di questo modulo), unità dell'ambito nelle posizioni del piano, codice, ricetta, variabili dei thread,
    regola della macchina (pad_anet_run.machine_rules, contro la prova C5)."""
    if why := E.outside_problem(base, [cfg_p.parent] + list(outside_extra)):
        fail(f"read guard: {why}")
    cfg, cfg_sha = E.load_config(cfg_p)
    E.install_guard([E.ROOT / p for p in cfg["read_guard"]["forbidden_paths"]] + [base / p for p in cfg["read_guard"]["forbidden_paths"]]
                    + [Path(p) for p in a.forbid_outside or ()], cfg["read_guard"]["forbidden_name_patterns"], link_exempt=E.link_exempt_paths())
    run_cfg_p, _ = NR.read_pinned(base, cfg["parent_config"], "ANETRUN configuration")
    run_cfg, run_cfg_sha = NR.load_config(run_cfg_p)
    allowed = declared_inputs(cfg, base, run_cfg)
    guard = E.guard_setup(cfg, base, allowed, a.forbid_outside or (), [cfg_p.parent] + list(outside_extra))
    pins = load_pins(run_cfg, base)
    PARENT.cfg_c5 = pins.cfg_c5
    for u in cfg["scope"]["units"]:
        if (u["fold"], u["seed"]) not in {(p["fold"], p["seed"]) for p in pins.positions[u["run"]]}:
            fail(f"scope unit {E.unit_label(u)} is not a position of the run {u['run']} in run_matrix.csv")
    code = check_code(cfg)
    recipe = check_recipe(read_regular(Path(C.__file__), "pad_anet_comparison.py").decode("utf-8"))
    th = pins.cfg_pr["training"]["threads"]
    if (th["intra_op"], th["inter_op"]) != (cfg["threads"]["intra_op"], cfg["threads"]["inter_op"]):
        fail("threads: the pre-registration threads differ from this configuration")
    an = cfg["analysis"]
    if an["sha256"] is not None:
        h = sha256_bytes(read_regular(rel_path(E.ROOT, an["path"]), "frozen note"))
        if h != an["sha256"]:
            fail(f"frozen note {Path(an['path']).name}: SHA-256 {h} differs from analysis.sha256 of the configuration")
    env, mrule = NR.machine_rules(pins)
    return cfg, cfg_sha, guard, run_cfg, run_cfg_sha, pins, code, recipe, env, mrule, allowed


# ============================================================================ tempi sintetici

def measure_costs(tf, arch, shape=(256, 256, 3), batch: int = 16) -> dict:
    """measure_costs del motore per le tre AttackNet: un batch di una vista, per ogni BN un batch dello stimatore con il
    sotto-modello (dropout spento) e con il percorso sul grafo e le maschere, il passaggio di coerenza nei due modi, le
    maschere di un batch per Dropout attivo (forma dell'uscita del Dropout), un batch di valutazione, la copia del
    modello; più gli strati riusabili in E01 ed E11 (reuse_eligible sulla struttura)."""
    rng = np.random.default_rng(0)
    X = rng.integers(0, 256, (batch,) + tuple(shape), dtype=np.uint8)
    d = [E.frame_digest(f"synthetic-{i}") for i in range(batch)]
    out = {"batch": batch, "view_batch": E.timed(lambda: E.augment(tf, E.scaled(X), d, 101))}
    cfg = {"dropout": {"networks": EXPECTED_DROPOUT}}
    for net in NETWORKS:
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(1)
        model = AN.build(net, shape, arch)
        st = structure(model, net, cfg)
        order = PARENT.expected_orders()[net]
        src = E.Source.clean(X, d, (101,))
        r = {"layers": {}, "copy": E.timed(lambda: E.fresh_copy(tf, model, BR.snapshot_weights(model), "measure"), 1),
             "reusable": E.reuse_eligible(st, "E01", order)}
        for n in order:
            r["layers"][n] = {"sub": E.timed(lambda: moments_pass(tf, model, src, (n,), batch, st, False)),
                              "chain_dropout": E.timed(lambda: moments_pass(tf, model, src, (n,), batch, st, True))}
        r["consistency_sub"] = E.timed(lambda: moments_pass(tf, model, src, order, batch, st, False))
        r["consistency_chain"] = E.timed(lambda: moments_pass(tf, model, src, order, batch, st, True))
        r["masks"] = {k: E.timed(lambda: [E.mask_of(x, 101, k, tuple(model.get_layer(k).output_shape[1:]), rate) for x in d])
                      for k, rate in st["active"].items()}
        r["evaluate"] = E.timed(lambda: BR.evaluate(model, {"X": X, "y": np.arange(batch) % 2}, batch, "measure"))
        out[net] = r
        del model
        gc.collect()
    return out


def estimate_unit(c: dict, net: str, flags: dict, n_fit: int = 1400, n_dev: int = 400, views: int = 8) -> dict:
    """estimate_unit del motore con la composizione di LivenessNet (la rete con dropout a monte) per ogni AttackNet: gli
    strati con un dropout a monte sono quelli non riusabili (c[net]["reusable"] al posto di bn1_1 e bn1_2)."""
    b = c["batch"]
    k = c[net]
    order = PARENT.expected_orders()[net]
    reusable = list(k["reusable"])

    def sub(layers, v):
        return sum(v * n_fit * k["layers"][n]["sub"] / b for n in layers)

    def chain(layers, v):
        return sum(v * n_fit * k["layers"][n]["chain_dropout"] / b for n in layers)

    def ev(n):
        return n * k["evaluate"] / b

    def cons(v, key="consistency_sub"):
        return v * n_fit * k[key] / b
    drop = [n for n in order if n not in reusable]
    h = views // 2
    s = {"baseline": ev(n_dev), "E00": sub(order, 1) + cons(1) + ev(n_dev), "E00_chain": sub(order, 1) + ev(n_dev),
         "E10": sub(order, views) + cons(views) + ev(n_dev) + ev(n_fit),
         "E01": chain(drop, views) + cons(views, "consistency_chain") + ev(n_dev) + ev(n_fit)}
    s["E11"] = s["E01"]
    copies = 5
    if flags["duplicates"]:
        s["duplicates"] = 2 * chain(reusable, views)
        copies += 2
    if flags["halves"]:
        s["halves"] = 2 * (sub(order, h) + cons(h) + ev(n_dev) + ev(n_fit)) + 4 * (chain(drop, h) + cons(h, "consistency_chain") + ev(n_dev) + ev(n_fit))
        copies += 6
    if flags["repeat"]:
        s["repeat"] = s["E11"]
        copies += 1
    s["copies"] = copies * k["copy"]
    return {"seconds": sum(s.values()), "steps": s}


def scope_units(scope: str) -> list:
    """Le unità degli ambiti fissi: pilot (fold 1, seed 42, patience 4, una per rete: la prima posizione di ogni run del
    piano), p4-36 e p12-36 (fold 1-4 x seed 42, 43, 44 x le tre reti, raggruppate per fold)."""
    p = {"pilot": 4, "p4-36": 4, "p12-36": 12}[scope]
    run = {n: C.run_name(n, p) for n in NETWORKS}
    if scope == "pilot":
        return [{"run": run[n], "network": n, "fold": 1, "seed": 42} for n in NETWORKS]
    return [{"run": run[n], "network": n, "fold": f, "seed": s} for f in (1, 2, 3, 4) for s in (42, 43, 44) for n in NETWORKS]


P4_RUNS = [C.run_name(n, 4) for n in NETWORKS]
DETERMINISM = {"cell": "E11", "networks": list(NETWORKS), "units": "first"}


def cmd_measure(a) -> int:
    """Tempi sintetici delle tre AttackNet (cmd_measure del motore con le reti e gli ambiti di questo comando): solo array e
    pesi casuali, CPU, 10 + 10 thread; stampa costi e stime in JSON; non scrive nulla."""
    tf = E.TF_MODULE() if E.TF_MODULE is not None else BR.tf_module()
    try:
        tf.config.threading.set_intra_op_parallelism_threads(PAC.REQUIRED_THREADS)
        tf.config.threading.set_inter_op_parallelism_threads(PAC.REQUIRED_THREADS)
    except RuntimeError:
        pass
    FR.hide_gpu(tf)
    arch = FR.default_arch_loader(rel_path(E.ROOT, a.arch))
    t0, c0 = time.monotonic(), PAC.cpu_seconds()
    costs = measure_costs(tf, arch)

    def like(dup, mc):
        return {"reuse": {"duplicate_check": dup}, "monte_carlo": {"runs": mc}, "determinism": dict(DETERMINISM)}
    doc = {"what": "synthetic timing of the new parts: random uint8 arrays 256x256x3, the three AttackNets with random weights, batch 16, "
                   "CPU, 10 intra-op and 10 inter-op threads; per-batch wall seconds (minimum of two calls after a warm-up); no data read",
           "threads": {"intra_op": tf.config.threading.get_intra_op_parallelism_threads(), "inter_op": tf.config.threading.get_inter_op_parallelism_threads()},
           "costs": costs,
           "estimates": {"pilot: 3 checkpoints, every check, Monte Carlo": E.estimate_scope(costs, scope_units("pilot"), like("all", P4_RUNS)),
                         "p4-36: duplicates on the first unit of each network, Monte Carlo": E.estimate_scope(costs, scope_units("p4-36"), like("first", P4_RUNS)),
                         "p12-36: duplicates on the first unit of each network, no Monte Carlo": E.estimate_scope(costs, scope_units("p12-36"), like("first", []))},
           "memory": {"peak_rss_gb_of_this_measure": round(SR.peak_rss_mb() / 1024, 2),
                      "views_bytes_per_fold": 8 * 1400 * 256 * 256 * 3 * 4, "frame_store_bytes": 12614 * 256 * 256 * 3,
                      "fitting_part_bytes": 1400 * 256 * 256 * 3, "moments_batch_bytes_largest": 16 * 256 * 256 * 32 * 8,
                      "note": "the trial adds to the measured process the frame store (loaded whole), the fitting and dev parts and the views "
                              "of a fold (in memory, or as memmap pages that count as resident when read)"},
           "measure_wall_seconds": round(time.monotonic() - t0, 1), "measure_cpu_seconds": round(PAC.cpu_seconds() - c0, 1)}
    print(json.dumps(E.strip(doc), indent=1))
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="The 2x2 BN re-estimation of PROTOCOL.md §4 on fitting/dev for the three AttackNets (augmentation "
                                             "and dropout during the re-estimation only; no test data)")
    ap.add_argument("cmd", choices=["check-inputs", "trial", "measure"])
    ap.add_argument("--arch", default="src/livedetection/src/architectures.py", help="measure: the architecture file of the reference code")
    ap.add_argument("--config", default=E.DEFAULT_CONFIG, help="configuration JSON (relative to the repository root)")
    ap.add_argument("--input-root", default=None, help="base folder of the input paths of the configuration (default: repository root; "
                                                       "refused with the official output root)")
    ap.add_argument("--out-root", default=E.DEFAULT_OUT_ROOT, help="folder that receives <run-id>/ (official: results/anetbn2x2)")
    ap.add_argument("--unofficial-out-root", action="store_true", help="accept an --out-root outside the repository (tests of the command)")
    ap.add_argument("--forbid-outside", action="append", default=None, help="an additional folder that must never be opened (repeatable)")
    ap.add_argument("--date", default=None, help="YYYYMMDD of the run id (default: today)")
    ap.add_argument("--attempt", type=int, default=1, help="attempt number: the last attempt in the output root + 1 (1 if none)")
    ap.add_argument("--i-am-authorized", action="store_true", help="required by trial")
    return ap


# ============================================================================ il motore con le AttackNet

CONSTANTS = {
    "DEFAULT_CONFIG": "delivery/anetbn2x2/pad_anet_bn_factorial.json",
    "DEFAULT_OUT_ROOT": "results/anetbn2x2",
    "CONFIG_SCHEMA": "pad-anet-bn-factorial-config/1",
    "RUN_SCHEMA": "pad-anet-bn-factorial/1",
    "SCOPES": SCOPES,
    "RUN_ID_RE": re.compile(r"^\d{8}-ANETBN2X2-(pilot|p4-36|p12-36|custom)-[0-9a-f]{7,40}(?:-r([2-9]|[1-9]\d+))?$"),
    "LOOKS_LIKE_RUN": re.compile(r"^\d{8}-ANETBN2X2-", re.IGNORECASE),
    "NETWORKS": NETWORKS,
    "PARENT_RUNS": PARENT_RUNS,
    "EXTRA_PROTECTED": NR.EXTRA_PROTECTED + ("results/anetrun", "results/aneteval", "results/archbn2x2"),
    "TEST_READ": TEST_READ,
    "PR": PARENT,
    "CODE_FILES": CODE_FILES,
    "RECIPE_SOURCE": RECIPE_SOURCE,
    "FORBIDDEN_REQUIRED": FORBIDDEN_REQUIRED,
    "EXPECTED_DROPOUT": EXPECTED_DROPOUT,
}
REDEFINED = {"structure": structure, "moments_pass": moments_pass, "check_units": check_units, "check_code": check_code,
             "check_recipe": check_recipe, "declared_inputs": declared_inputs, "load_all": load_all, "measure_costs": measure_costs,
             "estimate_unit": estimate_unit, "cmd_measure": cmd_measure, "build_parser": build_parser}
NEW_NAMES = ("CODE_FILES", "RECIPE_SOURCE", "FORBIDDEN_REQUIRED", "EXPECTED_DROPOUT")      # nomi che il motore registrato non ha
for _k, _v in {**CONSTANTS, **REDEFINED}.items():
    if _k not in NEW_NAMES and not hasattr(E, _k):
        fail(f"engine: {_k} is not a name of the registered engine")
    setattr(E, _k, _v)


def main(argv=None) -> int:
    return E.main(argv)


if __name__ == "__main__":
    sys.exit(main())
