"""
Le definizioni dell'analisi registrata del 2x2 sul test (delivery/archbn2x2/NOTE.md §6, PR #43, vincolante alla
registrazione; delivery/anetbn2x2/NOTE.md §4 e §5 punti 1-3, PR #44), come funzioni pure: NumPy e libreria standard
soltanto, nessun TensorFlow, nessun file letto o scritto.

- §6.1 effetti per unità (fold, seed) e rete, per metrica m in {ACER, APCER, BPCER} a 0,5: augmentation
  A_u = m(E10) - m(E00), dropout D_u = m(E01) - m(E00), interazione I_u = m(E11) - m(E10) - m(E01) + m(E00); media non
  pesata sulle unità (EFFECT_TERMS, effect_terms).
- §6.2 e nota dell'estensione §5 punto 1: divari G_u(cella) = m_k(cella) - m_LivenessNet(cella) sulla stessa unità e le
  tre differenze dei divari (gap_terms); nessun divario contro ResNet-18 per le AttackNet, nessuno fra due AttackNet (lo
  decide chi chiama, GAP_PAIRS).
- §6.3 gruppi e intervalli: i 16 identificativi in ordine, numpy.random.default_rng(20261122), poi
  multinomial(16, [1/16] * 16, size=10000) (draw_weights: il primo estratto del generatore, come «pooled» di
  score_analysis.bootstrap); statistica di un estratto (statistic): per unità e cella errori e denominatori per classe
  sommati sugli identificativi del fold dell'unità con i loro pesi, la metrica a 0,5, l'effetto per unità, la media non
  pesata sulle unità; estratto valido metrica per metrica (ACER: entrambi i denominatori pesati positivi in ogni unità, la
  regola registrata; APCER: quello degli attacchi; BPCER: quello dei bona fide, scelta dell'autore della nota
  registrata); intervallo percentile al 95% degli estratti validi con numpy.quantile, metodo predefinito; estratti non
  validi contati, mai sostituiti da zero.
- §6.4 ultima frase: confronto Monte Carlo degli effetti del test con la scala del dev (s_mc, montecarlo_label): un
  effetto con modulo al più 2 x s_MC è «entro la variabilità del campionamento delle viste»; s_MC = 0: rapporto NA,
  etichetta NA per un effetto non nullo, entro per un effetto nullo (la regola di montecarlo_rows del comando registrato).
- §6.6: pareggio a 0,5 = bona fide (attacco se punteggio > 0,5); classe assente = NA (l'unità non è valutabile per quella
  metrica), mai zero; un'unità mancante: la media sulle unità disponibili con il numero delle mancanti.

Scelte dell'autore (dichiarate in delivery/bn2x2eval/NOTE.md): un'unità non valutabile per una metrica (classe assente
nel test del suo fold) è tolta dalla media di quella metrica e dalla regola di validità degli estratti di quella metrica
(con tutte le classi presenti, come nel test NUAA di ogni fold, la regola è quella registrata); meno di due estratti validi:
intervallo NA (lo script registrato si ferma con «Insufficient valid draws»).

Forma di un'unità per statistic e unit_values: {"denominators": {"attack": array, "bona_fide": array}, "errors": {(rete,
cella): {"attack": array, "bona_fide": array}}}, array interi lungo i 16 identificativi in ordine (zero per gli
identificativi di altri fold), da identifier_counts. Valori in punti percentuali (pp).
"""
import math

import numpy as np

CELLS = ("E00", "E10", "E01", "E11")
NEW_CELLS = ("E10", "E01", "E11")
EFFECTS = ("augmentation", "dropout", "interaction")
EFFECT_TERMS = {"augmentation": (("E10", 1), ("E00", -1)), "dropout": (("E01", 1), ("E00", -1)),
                "interaction": (("E11", 1), ("E10", -1), ("E01", -1), ("E00", 1))}
METRICS = ("acer", "apcer", "bpcer")
CLASSES = ("attack", "bona_fide")
THRESHOLD = 0.5
DRAW_SEED = 20261122
DRAW_SIZE = 10000
N_IDENTIFIERS = 16
QUANTILES = (0.025, 0.975)
K_WITHIN = 2.0
PP = 100.0
REFERENCE = "LivenessNet"
GAP_PAIRS = (("ResNet-18", "LivenessNet"), ("AttackNetV1", "LivenessNet"), ("AttackNetV2_1", "LivenessNet"), ("AttackNetV2_2", "LivenessNet"))


class DefinitionError(ValueError):
    """Un ingresso che le definizioni non accettano (il comando lo trasforma in un arresto)."""


# ============================================================================ decisioni e conteggi

def attack_decisions(s, threshold: float = THRESHOLD) -> np.ndarray:
    """La regola del progetto: attacco se punteggio > soglia; un pareggio è bona fide."""
    return np.asarray(s, np.float64) > threshold


def identifier_counts(y, s, subject, identifiers, threshold: float = THRESHOLD) -> dict:
    """Per i 16 identificativi in ordine: frame per classe e frame sbagliati per classe (attacco deciso bona fide, bona
    fide deciso attacco) alla soglia. Etichette 0/1, punteggi finiti in [0, 1], identificativi tutti fra quelli dati."""
    y = np.asarray(y)
    s = np.asarray(s, np.float64)
    subject = np.asarray(subject)
    if y.ndim != 1 or s.shape != y.shape or subject.shape != y.shape:
        raise DefinitionError("labels, scores and identifiers must be three lists of the same length")
    if len(y) and not np.all(np.isin(y, (0, 1))):
        raise DefinitionError("labels must be 0 (bona fide) or 1 (attack)")
    if not np.all(np.isfinite(s)) or np.any(s < 0) or np.any(s > 1):
        raise DefinitionError("scores must be finite numbers in [0, 1]")
    ids = list(identifiers)
    if ids != sorted(ids) or len(set(ids)) != len(ids):
        raise DefinitionError("the identifiers must be distinct and in sorted order")
    pos = {k: i for i, k in enumerate(ids)}
    if any(x not in pos for x in subject.tolist()):
        raise DefinitionError("a frame has an identifier outside the declared identifiers")
    idx = np.array([pos[x] for x in subject.tolist()], np.int64)
    d = attack_decisions(s, threshold)
    att, bf = y == 1, y == 0
    n = len(ids)
    return {"denominators": {"attack": np.bincount(idx[att], minlength=n).astype(np.int64),
                             "bona_fide": np.bincount(idx[bf], minlength=n).astype(np.int64)},
            "errors": {"attack": np.bincount(idx[att & ~d], minlength=n).astype(np.int64),
                       "bona_fide": np.bincount(idx[bf & d], minlength=n).astype(np.int64)}}


def rates(errors: dict, denominators: dict) -> dict:
    """APCER, BPCER e ACER da conteggi sommati (frazioni in [0, 1]); None per una classe assente (ACER None se una delle
    due manca)."""
    na, nb = int(np.sum(denominators["attack"])), int(np.sum(denominators["bona_fide"]))
    apcer = None if na == 0 else int(np.sum(errors["attack"])) / na
    bpcer = None if nb == 0 else int(np.sum(errors["bona_fide"])) / nb
    return {"apcer": apcer, "bpcer": bpcer, "acer": None if apcer is None or bpcer is None else (apcer + bpcer) / 2}


def one_class(u: dict, network: str, cell: str):
    """§6.6: «bona fide» se a 0,5 ogni frame dell'unità è deciso bona fide, «attack» se ogni frame è deciso attacco, None
    altrimenti (un'unità vuota: None)."""
    den, e = u["denominators"], u["errors"][(network, cell)]
    na, nb = int(np.sum(den["attack"])), int(np.sum(den["bona_fide"]))
    if na + nb == 0:
        return None
    if int(np.sum(e["bona_fide"])) == 0 and int(np.sum(e["attack"])) == na:
        return "bona fide"
    if int(np.sum(e["attack"])) == 0 and int(np.sum(e["bona_fide"])) == nb:
        return "attack"
    return None


# ============================================================================ quantità

def effect_terms(network: str, effect: str) -> tuple:
    """I termini (coefficiente, rete, cella) di un effetto di §6.1."""
    if effect not in EFFECT_TERMS:
        raise DefinitionError(f"unknown effect {effect!r}")
    return tuple((c, network, cell) for cell, c in EFFECT_TERMS[effect])


def gap_terms(network: str, reference: str, what: str) -> tuple:
    """I termini di un divario G(cella) = m_rete(cella) - m_riferimento(cella) (what una cella) o di una differenza dei
    divari (what un effetto: le stesse combinazioni di celle di §6.1 applicate al divario, §6.2)."""
    if network == reference:
        raise DefinitionError("a gap needs two different networks")
    if what in CELLS:
        return ((1, network, what), (-1, reference, what))
    return effect_terms(network, what) + tuple((-c, reference, cell) for c, _, cell in effect_terms(network, what))


def _check_unit(u: dict, terms) -> None:
    den = u.get("denominators") or {}
    if sorted(den) != sorted(CLASSES):
        raise DefinitionError("a unit needs the denominators of both classes")
    n = len(den["attack"])
    if len(den["bona_fide"]) != n:
        raise DefinitionError("denominators of different lengths")
    for _, net, cell in terms:
        e = (u.get("errors") or {}).get((net, cell))
        if e is None:
            raise DefinitionError(f"a unit has no counts for {net} {cell}")
        if len(e["attack"]) != n or len(e["bona_fide"]) != n:
            raise DefinitionError(f"{net} {cell}: counts of a different length from the denominators")
        if np.any(np.asarray(e["attack"]) > np.asarray(den["attack"])) or np.any(np.asarray(e["bona_fide"]) > np.asarray(den["bona_fide"])):
            raise DefinitionError(f"{net} {cell}: more errors than frames for an identifier")


def evaluable(u: dict, metric: str) -> bool:
    """Un'unità è valutabile per una metrica se le classi che la metrica usa sono presenti nel suo test (§6.6)."""
    na, nb = int(np.sum(u["denominators"]["attack"])), int(np.sum(u["denominators"]["bona_fide"]))
    return {"apcer": na > 0, "bpcer": nb > 0, "acer": na > 0 and nb > 0}[metric]


def unit_draws(W: np.ndarray, u: dict, terms, metric: str) -> tuple:
    """Per ogni riga di pesi W (estratti x identificativi): il valore della combinazione di celle dell'unità per la
    metrica (frazione) e se l'estratto è valido per l'unità (denominatori pesati positivi per le classi della metrica).
    Gli estratti non validi hanno valore NaN."""
    if metric not in METRICS:
        raise DefinitionError(f"unknown metric {metric!r}")
    _check_unit(u, terms)
    W = np.asarray(W, np.float64)
    da, db = W @ np.asarray(u["denominators"]["attack"], np.float64), W @ np.asarray(u["denominators"]["bona_fide"], np.float64)
    va, vb = da > 0, db > 0
    valid = {"apcer": va, "bpcer": vb, "acer": va & vb}[metric]
    val = np.zeros(len(W), np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        for c, net, cell in terms:
            e = u["errors"][(net, cell)]
            ap = (W @ np.asarray(e["attack"], np.float64)) / da
            bp = (W @ np.asarray(e["bona_fide"], np.float64)) / db
            val = val + c * {"apcer": ap, "bpcer": bp, "acer": (ap + bp) / 2}[metric]
    return np.where(valid, val, np.nan), valid


def unit_values(units: list, terms, metric: str) -> list:
    """Il valore di ogni unità (pp) con i pesi originali (tutti 1): None per un'unità non valutabile per la metrica."""
    out = []
    ones = np.ones((1, N_IDENTIFIERS if not units else len(units[0]["denominators"]["attack"])))
    for u in units:
        if not evaluable(u, metric):
            out.append(None)
            continue
        v, _ = unit_draws(ones, u, terms, metric)
        out.append(float(PP * v[0]))
    return out


def statistic(W: np.ndarray, units: list, terms, metric: str) -> dict:
    """La statistica di §6.3 per ogni estratto: media non pesata sulle unità valutabili per la metrica del valore per
    unità (pp); un estratto è valido se lo è per ogni unità valutabile. Restituisce i valori degli estratti validi, il
    numero dei non validi e le unità usate."""
    use = [u for u in units if evaluable(u, metric)]
    if not use:
        return {"values": np.zeros(0), "invalid": int(len(W)), "units": 0}
    vals, ok = [], np.ones(len(W), bool)
    for u in use:
        v, valid = unit_draws(W, u, terms, metric)
        vals.append(v)
        ok &= valid
    mean = np.mean(np.stack(vals, axis=1)[ok], axis=1) * PP if ok.any() else np.zeros(0)
    return {"values": mean, "invalid": int((~ok).sum()), "units": len(use)}


def draw_weights(n: int = N_IDENTIFIERS, seed: int = DRAW_SEED, size: int = DRAW_SIZE) -> np.ndarray:
    """I pesi degli identificativi (in ordine) dei 10.000 estratti: il primo multinomial del generatore registrato
    (score_analysis.bootstrap, «pooled»), gli stessi per ogni rete, cella, effetto e classe."""
    rng = np.random.default_rng(seed)
    return rng.multinomial(n, np.full(n, 1 / n), size=size)


def percentile_interval(values) -> tuple:
    """Intervallo percentile al 95% (numpy.quantile a 0,025 e 0,975, metodo predefinito); None con meno di due valori."""
    v = np.asarray(values, np.float64)
    if len(v) < 2:
        return None
    lo, hi = np.quantile(v, list(QUANTILES))
    return float(lo), float(hi)


def interval(W: np.ndarray, units: list, terms, metric: str, expected_units: int) -> dict:
    """Stima (pesi originali), intervallo percentile degli estratti validi, estratti validi e non validi, unità usate,
    unità mancanti (expected_units - unità date) e non valutabili per la metrica."""
    if len(units) > expected_units:
        raise DefinitionError("more units than expected")
    per_unit = unit_values(units, terms, metric)
    have = [v for v in per_unit if v is not None]
    est = float(np.mean(have)) if have else None
    st = statistic(W, units, terms, metric)
    iv = percentile_interval(st["values"])
    return {"estimate": est, "low": None if iv is None else iv[0], "high": None if iv is None else iv[1], "valid": int(len(st["values"])),
            "invalid": st["invalid"], "units": len(have), "missing_units": expected_units - len(units),
            "not_evaluable_units": sum(v is None for v in per_unit), "per_unit": per_unit}


def mean_only(units: list, terms, metric: str, expected_units: int) -> dict:
    """La stessa stima senza intervallo (sottoinsieme descrittivo)."""
    per_unit = unit_values(units, terms, metric)
    have = [v for v in per_unit if v is not None]
    return {"estimate": float(np.mean(have)) if have else None, "low": None, "high": None, "valid": None, "invalid": None, "units": len(have),
            "missing_units": expected_units - len(units), "not_evaluable_units": sum(v is None for v in per_unit), "per_unit": per_unit}


# ============================================================================ confronto Monte Carlo (§6.4)

def s_mc(h_values) -> float:
    """s_MC = sqrt(media sulle unità di H_u^2) / 2 (§6.4), nella stessa unità di H."""
    h = [float(x) for x in h_values]
    if not h:
        raise DefinitionError("s_MC needs at least one unit")
    return math.sqrt(sum(x ** 2 for x in h) / len(h)) / 2


def montecarlo_label(x, s, k: float = K_WITHIN) -> tuple:
    """(rapporto |x| / s, entro k x s): s = 0 -> rapporto None, entro True per x = 0 e None (NA) altrimenti; x None ->
    (None, None)."""
    if x is None or s is None:
        return None, None
    if s == 0:
        return None, (True if x == 0 else None)
    return abs(x) / s, abs(x) <= k * s
