"""Shows that every stop condition of derive.py has a test: for each call stop(...) and for the usage message, it
copies derive.py and check_derive.py into a temporary folder, disables only that stop (the call becomes a function that
does nothing; the usage message becomes a return) and runs check_derive.py on the copy. The stop is "covered" if the
suite fails. Prints one line per stop and the total; exits with 1 if a stop is not covered.
Standard library (the suite uses NumPy). Usage: python check_derive_stops.py
"""
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
NOOP = "(lambda *_a, **_k: None)("


def mutants(source):
    """(line, mutated source) for every call stop( after its definition (the docstring only names it), and for the
    usage message."""
    out = []
    begin = source.index("def stop(")
    for m in re.finditer(r"(?<![\w.])stop\(", source):
        if m.start() < begin:
            continue
        line = source.count("\n", 0, m.start()) + 1
        if source[max(0, m.start() - 4):m.start()] == "def ":
            continue
        out.append((line, source[:m.start()] + NOOP + source[m.end():]))
    usage = 'raise SystemExit("usage: python derive.py'
    i = source.index(usage)
    out.append((source.count("\n", 0, i) + 1, source[:i] + "return  # " + source[i:]))
    return out


def main():
    source = (HERE / "derive.py").read_text(encoding="utf-8")
    covered, total = 0, 0
    for line, text in mutants(source):
        total += 1
        with tempfile.TemporaryDirectory() as tmp:
            shutil.copy(HERE / "check_derive.py", tmp)
            Path(tmp, "derive.py").write_text(text, encoding="utf-8")
            run = subprocess.run([sys.executable, "-I", "-B", "check_derive.py"], cwd=tmp, capture_output=True, text=True)
        killed = run.returncode != 0
        covered += killed
        print(f"derive.py line {line}: {'covered (the suite fails)' if killed else 'NOT COVERED (the suite passes)'}")
    print(f"stop conditions covered: {covered}/{total}")
    print("RESULT: PASS" if covered == total else "RESULT: FAIL")
    sys.exit(0 if covered == total else 1)


if __name__ == "__main__":
    main()
