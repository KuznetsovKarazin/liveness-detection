"""Write an invented, deterministic recordings.csv and folds.csv for check_manifest.py.

Usage:
    python make_dummy.py OUTPUT_DIR [--case valid|missing-pair|two-groups|missing-fold|duplicate-fold|first-last]

Exit codes: 0 files written, 2 an output that cannot be written or an empty OUTPUT_DIR (message on standard error).
Both files are first written to temporary files in OUTPUT_DIR and replace the old ones only after both have been
written; each file is written in full or not at all.

All identifiers and numbers are made up (subjects X01-X07); they do not describe any real dataset. The folds of the
valid case come from make_folds.cyclic_folds, the rule of the protocol, on 7 subjects: 3 train, 3 dev, 1 test.
The first-last case is the rule of the authors' scripts (D9 of SOURCES.md), also used in draft v0.1.
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from check_manifest import ArgumentParser, InputError  # noqa: E402
from make_folds import (FOLD_HEADER, check_output, cyclic_folds, display_name, remove_quietly,  # noqa: E402
                        write_csv, write_temporary)

SUBJECTS = tuple(f"X{index:02d}" for index in range(1, 8))
SESSIONS = (("s1", "bona_fide"), ("s2", "bona_fide"), ("s3", "attack"))
VIDEOS_PER_SESSION = 2
N_FRAMES = 300
CASES = ("valid", "missing-pair", "two-groups", "missing-fold", "duplicate-fold", "first-last")


def first_last_folds(subjects):
    """Rule of the authors' scripts (D9 of SOURCES.md) and of draft v0.1: the others in order, first half train."""
    half = (len(subjects) - 1) // 2
    rows = []
    for index, test_subject in enumerate(subjects):
        others = [subject for subject in subjects if subject != test_subject]
        for subject in subjects:
            group = "test" if subject == test_subject else "train" if others.index(subject) < half else "dev"
            rows.append([str(index + 1), subject, group])
    return rows


def build(case="valid"):
    """Return (recording_rows, fold_rows) as lists of lists, header first."""
    if case not in CASES:
        raise ValueError(f"unknown case: {case}")
    recordings = [["recording_id", "subject_id", "session", "label", "modality", "n_frames"]]
    for subject in SUBJECTS:
        for session, label in SESSIONS:
            for video in range(1, VIDEOS_PER_SESSION + 1):
                recording_id = f"{subject}_{session}_v{video}"
                for modality in ("rgb", "depth"):
                    recordings.append([recording_id, subject, session, label, modality, str(N_FRAMES)])
    folds = [list(FOLD_HEADER)] + cyclic_folds(SUBJECTS)
    if case == "missing-pair":
        recordings.remove(["X03_s2_v1", "X03", "s2", "bona_fide", "depth", str(N_FRAMES)])
    elif case == "two-groups":
        folds.append(["1", "X04", "test"])  # X04 is already in train in fold 1
    elif case == "missing-fold":
        folds = [row for row in folds if row[0] != "3"]  # every row of fold 3 removed
    elif case == "duplicate-fold":
        folds += [["8"] + row[1:] for row in folds[1:] if row[0] == "3"]  # fold 3 copied as fold 8
    elif case == "first-last":
        folds = [list(FOLD_HEADER)] + first_last_folds(SUBJECTS)
    return recordings, folds


def write_pair(outputs):
    """Write every (path, rows) to a temporary file first, then rename them all over their paths.

    If a temporary file cannot be written, every temporary file is removed and no existing file is changed.
    Each file is written in full or not at all; the files are replaced only after all of them have been written.
    """
    temporaries = []
    try:
        for path, rows in outputs:
            try:
                temporaries.append(write_temporary(path, rows))
            except (OSError, UnicodeError) as error:
                raise InputError(f"{display_name(path)}: cannot write: {error.__class__.__name__}") from None
        for index, (path, _) in enumerate(outputs):
            try:
                os.replace(temporaries[index], path)
            except OSError as error:
                raise InputError(f"{display_name(path)}: cannot write: {error.__class__.__name__}") from None
            temporaries[index] = None
    finally:
        for temporary in temporaries:
            if temporary is not None:
                remove_quietly(temporary)


def main(argv=None):
    parser = ArgumentParser(description="Write invented example inputs for check_manifest.py.", allow_abbrev=False)
    parser.add_argument("output_dir", help="directory for recordings.csv and folds.csv (created if missing)")
    parser.add_argument("--case", choices=CASES, default="valid")
    args = parser.parse_args(argv)
    recordings, folds = build(args.case)
    outputs = [(os.path.join(args.output_dir, "recordings.csv"), recordings),
               (os.path.join(args.output_dir, "folds.csv"), folds)]
    try:
        if args.output_dir == "":
            raise InputError("empty output folder name")
        if os.path.lexists(args.output_dir) and not os.path.isdir(args.output_dir):
            raise InputError(f"{display_name(args.output_dir)}: exists and is not a directory")
        if os.path.isdir(args.output_dir):
            for path, _ in outputs:
                check_output(path)  # before anything is written
        else:
            try:
                os.makedirs(args.output_dir)
            except OSError as error:
                raise InputError(f"{display_name(args.output_dir)}: cannot create: "
                                 f"{error.__class__.__name__}") from None
        write_pair(outputs)
    except InputError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2
    print(f"case {args.case}: wrote recordings.csv ({len(recordings) - 1} rows) "
          f"and folds.csv ({len(folds) - 1} rows)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
