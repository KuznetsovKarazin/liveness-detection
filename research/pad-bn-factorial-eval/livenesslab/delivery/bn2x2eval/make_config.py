"""
Genera delivery/bn2x2eval/pad_bn_factorial_eval.json, la configurazione di scripts/pad_bn_factorial_eval.py, dai file del
repository: ogni SHA-256 è letto da un file, mai scritto a mano.

Legge soltanto: le due configurazioni dei 2x2 (delivery/archbn2x2, delivery/anetbn2x2), status.json e public/SHA256SUMS
dei quattro run completi del 2x2 e delle due valutazioni precedenti (results/archeval, results/aneteval: solo status.json
e public/), i SHA256SUMS dei due pacchetti registrati (delivery/pad-arch-bn-factorial, delivery/pad-anet-bn-factorial) e i
file locali che vi corrispondono (nota, configurazione, comando, record della prova), i file di codice. Per ciascuno dei
quattro run completi rigenera la sua configurazione con il make_config.py registrato del suo 2x2 (--scope dell'ambito,
--note della nota registrata, in un file temporaneo fuori dal repository) e controlla che il suo SHA-256 sia quello
registrato nello status.json del run; controlla anche che lo status.json sia uguale a quello pubblicato con i risultati
del run (delivery/pad-arch-bn-factorial-results/runs/, delivery/pad-anet-bn-factorial-results/runs/), che deve esserci.
Le teste delle due PR sono lette da RESULTS.md degli stessi due pacchetti dei risultati («pull request #<n> ([fork]
commit `<40 cifre>`»).
Nessun file di restricted/ è aperto.

  .venv/bin/python -I -B delivery/bn2x2eval/make_config.py [--check]

Con --check non scrive: confronta il file generato con quello presente. Non sovrascrive un file diverso senza --force;
stampa lo SHA-256 della configurazione scritta.
"""
import hashlib
import json
import math
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import pad_bn_factorial_eval as M  # noqa: E402
import pad_bn_factorial_definitions as BD  # noqa: E402

OUT = ROOT / "delivery/bn2x2eval/pad_bn_factorial_eval.json"
A = "a choice of the author"
TRIAL_CONFIGS = {M.ARCH: "delivery/archbn2x2/pad_arch_bn_factorial.json", M.ANET: "delivery/anetbn2x2/pad_anet_bn_factorial.json"}
TRIAL_RUNS = {M.ARCH: {"4": "20261127-ARCHBN2X2-p4-24-c9f9d70", "12": "20261128-ARCHBN2X2-p12-24-19bcaef"},
              M.ANET: {"4": "20261128-ANETBN2X2-p4-36-1ad187d", "12": "20261129-ANETBN2X2-p12-36-25abf8f"}}
TRIAL_MAKE = {M.ARCH: ("delivery/archbn2x2/make_config.py", "delivery/archbn2x2/NOTE.md", "delivery/pad-arch-bn-factorial-results"),
              M.ANET: ("delivery/anetbn2x2/make_config.py", "delivery/anetbn2x2/NOTE.md", "delivery/pad-anet-bn-factorial-results")}
EVAL_FOLDERS = {"archeval": "results/archeval/20261121-ARCHEVAL-332fbdf", "aneteval": "results/aneteval/20261124-ANETEVAL-7c22b1a"}
# le due registrazioni: pacchetto pubblicato, cartella locale del pacchetto, file registrati (percorso nel pacchetto ->
# file locale uguale), configurazione registrata e record della prova
REGISTRATIONS = {
    "43": {"package": "research/pad-arch-bn-factorial", "local": "delivery/pad-arch-bn-factorial",
           "files": {"livenesslab/delivery/archbn2x2/NOTE.md": "delivery/archbn2x2/NOTE.md",
                     "livenesslab/delivery/archbn2x2/pad_arch_bn_factorial.json": None,
                     "livenesslab/scripts/pad_arch_bn_factorial.py": "scripts/pad_arch_bn_factorial.py",
                     "runs/20261124-ARCHBN2X2-pilot-6c4d6d8/status.json": "results/archbn2x2/20261124-ARCHBN2X2-pilot-6c4d6d8/status.json"},
           "configuration": "livenesslab/delivery/archbn2x2/pad_arch_bn_factorial.json", "trial": "runs/20261124-ARCHBN2X2-pilot-6c4d6d8/status.json"},
    "44": {"package": "research/pad-anet-bn-factorial", "local": "delivery/pad-anet-bn-factorial",
           "files": {"livenesslab/delivery/anetbn2x2/NOTE.md": "delivery/anetbn2x2/NOTE.md",
                     "livenesslab/delivery/anetbn2x2/pad_anet_bn_factorial.json": None,
                     "livenesslab/scripts/pad_anet_bn_factorial.py": "scripts/pad_anet_bn_factorial.py",
                     "livenesslab/scripts/pad_arch_bn_factorial.py": "scripts/pad_arch_bn_factorial.py",
                     "runs/20261128-ANETBN2X2-pilot-33d5d8e/status.json": "results/anetbn2x2/20261128-ANETBN2X2-pilot-33d5d8e/status.json"},
           "configuration": "livenesslab/delivery/anetbn2x2/pad_anet_bn_factorial.json", "trial": "runs/20261128-ANETBN2X2-pilot-33d5d8e/status.json"},
}
FORBIDDEN = ["delivery/pad-arch-eval-results", "delivery/pad-attacknet-eval-results", "delivery/pad-arch-score-results",
             "delivery/pad-arch-session-results", "delivery/pad-arch-eval-paper", "delivery/pad-attacknet-eval-paper"]


def sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha(p: str) -> str:
    return sha_bytes((ROOT / p).read_bytes())


def sums(p: Path) -> dict:
    out = {}
    for line in p.read_text(encoding="utf-8").splitlines():
        h, name = line.split("  ", 1)
        out[name] = h
    return out


def status(folder: str) -> tuple:
    b = (ROOT / folder / "status.json").read_bytes()
    return json.loads(b), sha_bytes(b)


def regenerated_sha(t: str, scope: str) -> str:
    """Lo SHA-256 della configurazione di un ambito rigenerata dal make_config.py registrato del 2x2, scritta in un file
    temporaneo fuori dal repository e tolta subito dopo."""
    script, note, _ = TRIAL_MAKE[t]
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "config.json"
        r = subprocess.run([sys.executable, "-I", "-B", str(ROOT / script), "--scope", scope, "--note", note, "--out", str(out)],
                           cwd=ROOT, capture_output=True, text=True)
        if r.returncode != 0:
            raise SystemExit(f"{script} --scope {scope} failed: {r.stdout}{r.stderr}")
        return sha_bytes(out.read_bytes())


def trial_runs(t: str) -> dict:
    """I due run completi di un 2x2: SHA-256 di status.json e quelli che registra; la configurazione di ciascuno
    rigenerata dal make_config.py registrato con lo SHA-256 dello status.json; lo status.json uguale a quello pubblicato
    con i risultati del run (obbligatorio)."""
    out = {}
    for p, rid in TRIAL_RUNS[t].items():
        folder = f"results/{t}/{rid}"
        st, h = status(folder)
        if st["status"] != "PASS" or st["run_id"] != rid:
            raise SystemExit(f"{rid}: not a PASS")
        scope = M.TRIALS[t]["scopes"][int(p)]
        if regenerated_sha(t, scope) != st["config_sha256"]:
            raise SystemExit(f"{rid}: the configuration regenerated for {scope} differs from the one recorded in its status.json")
        published = ROOT / TRIAL_MAKE[t][2] / "runs" / rid / "status.json"
        if not published.is_file():
            raise SystemExit(f"{rid}: the published record of the run ({TRIAL_MAKE[t][2]}/runs/{rid}/status.json) is missing")
        if sha_bytes(published.read_bytes()) != h:
            raise SystemExit(f"{rid}: status.json differs from the published record of the run")
        out[p] = {"run_id": rid, "folder": folder, "status_sha256": h, "config_sha256": st["config_sha256"],
                  "public_sha256sums_sha256": st["public_sha256sums_sha256"], "restricted_sha256sums_sha256": st["restricted_sha256sums_sha256"]}
    return out


def evaluations() -> dict:
    out = {}
    for k, folder in EVAL_FOLDERS.items():
        st, h = status(folder)
        pub = sums(ROOT / folder / "public" / "SHA256SUMS")
        if sha((Path(folder) / "public" / "SHA256SUMS").as_posix()) != st["public_sha256sums_sha256"]:
            raise SystemExit(f"{folder}: public SHA256SUMS differs from status.json")
        out[k] = {"run_id": Path(folder).name, "folder": folder, "status_sha256": h, "public_sha256sums_sha256": st["public_sha256sums_sha256"],
                  "restricted_sha256sums_sha256": st["restricted_sha256sums_sha256"], "units_sha256": pub["units.csv"]}
    return out


def estimate() -> dict:
    """Scelta 9 del disegno: secondi per stato della BN (riproduzione del dev e test di un modello in uno stato) dalle due
    valutazioni precedenti (wall_seconds / righe di dev_reproduction di status.json); stima = stati nuovi di LivenessNet e
    ResNet-18 x secondi per stato di ARCHEVAL + stati nuovi delle AttackNet x secondi per stato di ANETEVAL."""
    src = {}
    for k, folder in EVAL_FOLDERS.items():
        st, _ = status(folder)
        src[k] = {"run_id": Path(folder).name, "wall_seconds": st["wall_seconds"], "model_states": len(st["dev_reproduction"]),
                  "seconds_per_state": st["wall_seconds"] / len(st["dev_reproduction"])}
    n = {k: sum(len(u["cells"]) for u in M.UNITS if u["evaluation"] == k) for k in EVAL_FOLDERS}
    seconds = sum(n[k] * src[k]["seconds_per_state"] for k in EVAL_FOLDERS)
    return {"sources": src, "new_states": n, "estimate_seconds": round(seconds, 1), "estimate_hours": round(seconds / 3600, 3)}


HEAD_RE = re.compile(r"pull request #(\d+) \((?:fork )?commit\s+`([0-9a-f]{40})`")


def pr_head(pr: str) -> str:
    """La testa di una PR (head commit of the pull request) da RESULTS.md del pacchetto dei risultati del suo 2x2."""
    local = {"43": TRIAL_MAKE[M.ARCH][2], "44": TRIAL_MAKE[M.ANET][2]}[pr]
    got = {n: h for n, h in HEAD_RE.findall((ROOT / local / "RESULTS.md").read_text(encoding="utf-8"))}
    if pr not in got:
        raise SystemExit(f"PR #{pr}: no head commit in {local}/RESULTS.md")
    return got[pr]


def registrations() -> dict:
    """Per ciascuna PR i file registrati con lo SHA-256 della riga del SHA256SUMS del pacchetto, ciascuno uguale al file
    locale corrispondente; configurazione registrata = configurazione della prova (config_sha256 del suo status.json)."""
    out = {}
    for k, r in REGISTRATIONS.items():
        s = sums(ROOT / r["local"] / "SHA256SUMS")
        files = {}
        for path, local in r["files"].items():
            files[path] = s[path]
            if local is not None and sha(local) != s[path]:
                raise SystemExit(f"PR #{k}: {local} differs from the line {path} of the package SHA256SUMS")
        st = json.loads((ROOT / r["files"][r["trial"]]).read_bytes())
        if st["status"] != "PASS" or st["config_sha256"] != s[r["configuration"]]:
            raise SystemExit(f"PR #{k}: the trial is not a PASS with the registered configuration")
        out[k] = {"package": r["package"], "files": files, "configuration_sha256": s[r["configuration"]],
                  "trial": {"run_id": st["run_id"], "status": "PASS", "status_sha256": s[r["trial"]]}, "head_commit": pr_head(k)}
    return out


def doc() -> dict:
    est = estimate()
    cap = math.ceil(2 * est["estimate_hours"] * 2) / 2
    return {
        "schema": M.CONFIG_SCHEMA,
        "task": ("The evaluation on the NUAA test of the three new BN states (E10, E01, E11) of the registered 2x2 BN re-estimation "
                 "(delivery/archbn2x2/NOTE.md, PR #43, and its extension to the three AttackNets, delivery/anetbn2x2/NOTE.md, PR #44): one file "
                 "for the five networks and one evaluation; E00 from the test scores of the evaluations 20261121-ARCHEVAL-332fbdf and "
                 "20261124-ANETEVAL-7c22b1a; the registered analysis of NOTE.md §6 and of the extension note §5 points 1-3"),
        "authorisation": ("the code and this configuration are published before any test score of the new states is computed (extension note "
                          "§5 point 4); evaluate refuses to start without the registration record of PRs #43 and #44 and is passed "
                          "--i-am-authorized once, after the publication"),
        "operations": ("after PRs #43 and #44 are merged: delivery/bn2x2eval/make_record.py --public-clone <folder> --branch research/pad-2026 "
                       "writes delivery/bn2x2eval/registration_record.json (no path in it); commit; check-inputs and evaluate launched from "
                       "a zsh with setopt nobgnice through delivery/bn2x2eval/launch.zsh (BN2X2EVAL_LOG_DIR=<a folder outside the repository> "
                       "[BN2X2EVAL_ATTEMPT=1] nohup zsh delivery/bn2x2eval/launch.zsh check-inputs | evaluate > <a log file outside the "
                       "repository> 2>&1 &), with the launch conditions of the 2x2 launcher; evaluate once; one heavy process at a time. "
                       "make_config.py regenerated the configuration of each of the four complete runs with the registered make_config.py of "
                       "its 2x2 (--scope of the run, --note of the registered note) and checked that its SHA-256 is the config_sha256 of the "
                       "run's status.json"),
        "registration": {"record": M.DEFAULT_RECORD, "branch": "research/pad-2026", "pull_requests": registrations()},
        "trials": {t: {"configuration": {"path": TRIAL_CONFIGS[t], "sha256": sha(TRIAL_CONFIGS[t])}, "runs": trial_runs(t)} for t in M.TRIALS},
        "evaluations": evaluations(),
        "code": {f: sha(f) for f in M.CODE_FILES},
        "analysis": {"threshold": BD.THRESHOLD, "primary_patience": M.PRIMARY_PATIENCE, "metrics": list(BD.METRICS),
                     "draws": {"seed": BD.DRAW_SEED, "size": BD.DRAW_SIZE, "identifiers": BD.N_IDENTIFIERS, "quantiles": list(BD.QUANTILES)},
                     "rule": ("registered NOTE.md §6.1 (effects A, D, I per unit, unweighted mean over the twelve units, all twelve reported), "
                              "§6.2 (gaps ResNet-18 - LivenessNet and the three differences of the gaps), extension note §5 point 1 (the same "
                              "gaps of each AttackNet against LivenessNet on the same unit; individual intervals, no correction for multiplicity, "
                              "no gap against ResNet-18 or between two AttackNets), §6.3 (16 identifiers, the registered draws, valid draws metric "
                              "by metric, 95% percentile interval, invalid draws counted), §6.4 last sentence (montecarlo_test), §6.5 "
                              "(figure_data), §6.6; the same quantities and intervals, with the same draws, at patience 4 (primary) and at "
                              "patience 12 (descriptive); threshold 0.5 only; percentage points; one file per registration (_arch: PR #43; "
                              "_anet: PR #44, with the gaps of each AttackNet against LivenessNet)")},
        "tolerances": {"dev_probability_max_abs_diff": 1e-5, "dev_decisions_discordant": 0,
                       "rule": "registered S9: the dev scores of each new state within 1e-5 of those saved by the 2x2, 0 discordant decisions at 0.5, "
                               "the frame identifiers equal row by row"},
        "monte_carlo": {"runs": {t: M.TRIALS[t]["scopes"][M.PRIMARY_PATIENCE] for t in M.TRIALS}, "k_within": BD.K_WITHIN,
                        "rule": ("registered NOTE.md §1 and §6.4: the Monte Carlo halves exist at patience 4 only, so the test effects at "
                                 "patience 4 are put next to the development scale s_MC and |H-bar| / 2 of the public montecarlo.csv of the "
                                 "patience-4 runs; a comparison across partitions, descriptive only")},
        "group_policy": ("PROTOCOL §1 and NOTE.md §6.3: the question to the maintainers of the dataset is still open, so the 'no answer' branch "
                         "holds: the 16 manifest identifiers (subject_id of the score rows), each in the test of one fold, and the limitation"),
        "attempt_rule": f"{A}, as in C5: --attempt N required, the last attempt + 1, a new attempt in a new folder",
        "after_stop": (f"{A}, as in C5: no automatic resume; an evaluation that stops keeps its folder and outcome; test_read_started is recorded in "
                       "status.json (false at the start, rewritten true before the fold schema and any test frame); a new attempt after an "
                       "attempt with test_read_started, or one left RUNNING, or with a non-empty restricted/, or an unreadable one, is a second "
                       "reading of the test, refused unless --second-reading, given only after the outcome has been reported on the C2 card; "
                       "after the reading of the test the restricted test scores already computed are kept, with their SHA256SUMS"),
        "dev_reproduction": ("before any test frame: every new state (the 2x2 statistics installed on a copy of the parent checkpoint, only the "
                             "moving tensors changed) scored on the dev of its fold and compared with the dev scores saved by the 2x2 "
                             "(tolerances); one state out: MISMATCH, the test is not read"),
        "test": ("after every dev reproduction and a re-verification: test_read_started written to status.json; the fold schema; per fold the "
                 "test frames assembled once, equal row by row to those of every E00 file of the fold, and scored by the new states of the fold"),
        "non_finite_test": ("as in C5: a new state with non-finite test scores is reported with the count of such frames; the evaluation stops "
                            "before the analysis (outcome NON_FINITE_TEST, the restricted test scores kept in restricted/ with their SHA256SUMS, "
                            "no public result)"),
        "cap": {"hours": cap, "unit": M.CAP_UNIT, "estimate": est,
                "rule": (f"{A}: about twice the estimate (estimate), rounded up to a multiple of 0.5 h; checked before the dev reproduction and "
                         "the test scoring of each unit, before the test assembly of each fold and before the analysis; at the cap or by SIGUSR1: "
                         "INCOMPLETE, no result")},
        "read_guard": {"forbidden_paths": FORBIDDEN, "name_patterns_before_test": list(M.F.REQUIRED_PATTERNS),
                       "name_patterns_after_test": [x for x in M.F.REQUIRED_PATTERNS if x != M.FOLD_TEST_PATTERN],
                       "rule": ("the rules of the guard of the 2x2 (pad_arch_bn_factorial.guard_problem, audit hook on every Python open, "
                                "file identity): under results/ and data/ only the declared files and folders (those of the two 2x2 commands, "
                                "the files of the four runs and of the two evaluations listed by the command, the evaluation folder); the "
                                "forbidden folders; the four forbidden names of the 2x2 before test_read_started, the three of the test score "
                                "files after it (when the fold schema folder and the schema configuration are added); one exact exception: "
                                "the 120 declared E00 files, by file identity, and the files that the command writes in restricted/ of its own "
                                "evaluation folder, by the identity of that folder and their names")},
        "outputs": {"run": [M.STATUS, M.LOG], "public": list(M.PUBLIC_OUTPUTS), "restricted": list(M.RESTRICTED_OUTPUTS)},
        "choices_of_the_author": {
            "one_file": f"{A}: one file and one evaluation for the five networks (the file written for the two networks, extended)",
            "states_computed": f"{A}: only the new states are scored on the test; for ResNet-18 only E10 (E01 = E00 and E11 = E10 by construction)",
            "e00_from_files": (f"{A}: E00 on the test is the re-estimated state of the two earlier evaluations, read from their restricted files "
                               "anchored to their SHA256SUMS, after the exact reproduction of their public units.csv"),
            "registration_record": f"{A}: the record written by make_record.py from the public clone, in a file of its own",
            "units_order": f"{A}: units in (fold, seed) order, identifiers in sorted order",
            "invalid_draws": f"{A}: fewer than two valid draws give an interval NA (the registered script stops)",
            "not_evaluable_units": (f"{A}: a unit not evaluable for a metric (a class absent) is left out of the mean and of the validity rule of "
                                    "that metric, and counted"),
            "cap": f"{A}: the cap of evaluate (cap.rule)",
            "attempts": f"{A}: --attempt N required, a new attempt in a new folder; the official output root {M.DEFAULT_OUT_ROOT}",
            "outputs": f"{A}: the names and columns of the outputs",
            "launch_conditions": f"{A}: delivery/bn2x2eval/launch.zsh with the launch conditions of the 2x2 launcher",
            "restricted_counts": f"{A}: the per-identifier counts of every unit and cell in restricted/identifier_counts.csv",
            "gap_cell_intervals_resnet18": (f"{A}: the interval of the gap per cell G(cell) of ResNet-18 minus LivenessNet (registered §6.2 "
                                            "fixes only its mean); for the AttackNets it is the rule of the extension note §5 point 1")},
        "test_read": M.TEST_READ,
    }


def main() -> int:
    text = json.dumps(doc(), indent=1, ensure_ascii=False) + "\n"
    if "--check" in sys.argv:
        same = OUT.exists() and OUT.read_text(encoding="utf-8") == text
        print(f"{OUT.name} {'equal to' if same else 'differs from'} the generated configuration")
        return 0 if same else 1
    if OUT.exists() and OUT.read_text(encoding="utf-8") != text and "--force" not in sys.argv:
        print(f"{OUT.name} exists and differs: pass --force to rewrite it")
        return 1
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(text, encoding="utf-8")
    print(f"{OUT.relative_to(ROOT)} {hashlib.sha256(text.encode('utf-8')).hexdigest()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
