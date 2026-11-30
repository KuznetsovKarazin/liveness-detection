"""
Scrive delivery/bn2x2eval/registration_record.json (scelta 5 del disegno), il record delle due registrazioni che
scripts/pad_bn_factorial_eval.py evaluate richiede, da un clone del repository pubblico:

  .venv/bin/python -I -B delivery/bn2x2eval/make_record.py --public-clone <cartella> --branch research/pad-2026 \
      [--ref <riferimento git del ramo nel clone>]

Per ciascuna PR (43, 44) la testa è quella fissata nella configurazione (registration.pull_requests.<n>.head_commit, letta
da make_config.py nei RESULTS.md dei pacchetti dei risultati) e deve essere un commit del clone. Il commit unito è il
merge commit della catena dei primi genitori del ramo (--ref, per esempio upstream/research/pad-2026; predefinito il nome
del ramo) che ha la testa della PR come secondo genitore e il cui oggetto contiene «#<n>» (la forma «Merge pull request
#<n> …» di ogni unione del ramo base del repository pubblico); i commit uniti delle due PR devono essere distinti. A quel
commit ogni file registrato della configurazione (registration.pull_requests.<n>.files, sotto la cartella del pacchetto)
deve avere lo SHA-256 fissato. Se un controllo non passa (PR non unita, unita con squash o in un'altra forma, oggetto
senza «#<n>», lo stesso merge per due PR, un file diverso) lo script si ferma, lo dice e non scrive nulla.

Il record non contiene percorsi: schema, ramo, per PR commit unito, testa, SHA-256 della configurazione registrata,
prova e file registrati (copiati dalla configurazione dopo il controllo). Legge solo la configurazione di questa
cartella e, con git, il clone; non modifica il clone. Non sovrascrive un record diverso senza --force.
"""
import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "delivery/bn2x2eval/pad_bn_factorial_eval.json"
SCHEMA = "pad-bn-factorial-eval-registration/1"


class RecordError(Exception):
    """Il record non può essere scritto (il motivo è nel messaggio)."""


def git(clone: Path, *args, binary: bool = False):
    r = subprocess.run(["git", "-C", str(clone), *args], capture_output=True)
    if r.returncode != 0:
        return None
    return r.stdout if binary else r.stdout.decode("utf-8").strip()


def head_of(clone: Path, pr: str, head: str) -> str:
    """La testa fissata nella configurazione, che deve essere un commit del clone."""
    if not isinstance(head, str) or not re.fullmatch(r"[0-9a-f]{40}", head):
        raise RecordError(f"PR #{pr}: the configuration does not pin a full head commit")
    if git(clone, "rev-parse", "--verify", "--quiet", f"{head}^{{commit}}") != head:
        raise RecordError(f"PR #{pr}: the head {head[:12]} is not a commit of the clone (fetch the pull request)")
    return head


def merging_commit(clone: Path, ref: str, head: str, pr: str) -> str:
    """Il merge commit della catena dei primi genitori di ref che ha head come secondo genitore e «#<pr>» nell'oggetto."""
    lst = git(clone, "rev-list", "--first-parent", ref)
    if lst is None:
        raise RecordError(f"the branch {ref} is not in the clone")
    found = [c for c in lst.split() if git(clone, "rev-parse", "--verify", "--quiet", f"{c}^2") == head]
    if len(found) != 1:
        raise RecordError(f"no merge commit on the first-parent chain of {ref} has the head {head[:12]} as its second parent "
                          "(not merged, or merged with squash or in another form): nothing written")
    subject = git(clone, "log", "-1", "--format=%s", found[0]) or ""
    if not re.search(rf"#{pr}(?!\d)", subject):
        raise RecordError(f"the merge commit {found[0][:12]} does not name #{pr} in its subject: nothing written")
    return found[0]


def build(cfg: dict, clone: Path, branch: str, ref: str) -> dict:
    if branch != cfg["registration"]["branch"]:
        raise RecordError(f"--branch {branch} differs from the branch of the configuration {cfg['registration']['branch']}")
    prs = {}
    for pr, want in cfg["registration"]["pull_requests"].items():
        head = head_of(clone, pr, want.get("head_commit"))
        try:
            merged = merging_commit(clone, ref, head, pr)
        except RecordError as e:
            raise RecordError(f"PR #{pr}: {e}") from None
        for path, h in want["files"].items():
            b = git(clone, "show", f"{merged}:{want['package']}/{path}", binary=True)
            if b is None:
                raise RecordError(f"PR #{pr}: {path} is not in the package at the merged commit {merged[:12]}")
            if hashlib.sha256(b).hexdigest() != h:
                raise RecordError(f"PR #{pr}: {path} at the merged commit {merged[:12]} differs from the SHA-256 of the configuration")
        prs[pr] = {"merged_commit": merged, "head_commit": head, "configuration_sha256": want["configuration_sha256"], "trial": want["trial"],
                   "files": want["files"]}
    merged = [v["merged_commit"] for v in prs.values()]
    if len(set(merged)) != len(merged):
        raise RecordError("the two pull requests have the same merged commit: nothing written")
    return {"schema": SCHEMA, "branch": branch, "pull_requests": prs}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Write the registration record of PRs #43 and #44 from a clone of the public repository")
    ap.add_argument("--public-clone", required=True)
    ap.add_argument("--branch", required=True)
    ap.add_argument("--ref", default=None, help="the git reference of the branch in the clone (default: the branch name)")
    ap.add_argument("--config", default=str(CONFIG))
    ap.add_argument("--out", default=None, help="default: the record path of the configuration")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    cfg = json.loads(Path(a.config).read_text(encoding="utf-8"))
    try:
        rec = build(cfg, Path(a.public_clone), a.branch, a.ref or a.branch)
    except RecordError as e:
        print(f"refused: {e}")
        return 1
    out = Path(a.out) if a.out else ROOT / cfg["registration"]["record"]
    text = json.dumps(rec, indent=1) + "\n"
    if out.exists() and out.read_text(encoding="utf-8") != text and not a.force:
        print(f"{out.name} exists and differs: pass --force to rewrite it")
        return 1
    out.write_text(text, encoding="utf-8")
    print(f"{out.name} {hashlib.sha256(text.encode('utf-8')).hexdigest()}: " + "; ".join(f"PR #{k} merged at {v['merged_commit'][:12]}"
                                                                                       for k, v in rec["pull_requests"].items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
