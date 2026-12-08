"""Write an invented, deterministic recordings.csv and folds.csv for check_manifest.py.

Usage:
    python make_dummy.py OUTPUT_DIR [--case valid|missing-pair|two-groups]

All identifiers and numbers are made up (subjects X01-X06); they do not describe any real dataset.
"""

import argparse
import csv
import os
import sys

SUBJECTS = tuple(f"X{index:02d}" for index in range(1, 7))
SESSIONS = (("s1", "bona_fide"), ("s2", "bona_fide"), ("s3", "attack"))
VIDEOS_PER_SESSION = 2
N_FRAMES = 300
CASES = ("valid", "missing-pair", "two-groups")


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
    folds = [["fold", "subject_id", "group"]]
    # Leave one subject out: fold k tests subject k, the next subject is dev, the other four train.
    for index, test_subject in enumerate(SUBJECTS):
        dev_subject = SUBJECTS[(index + 1) % len(SUBJECTS)]
        for subject in SUBJECTS:
            group = "test" if subject == test_subject else "dev" if subject == dev_subject else "train"
            folds.append([str(index + 1), subject, group])
    if case == "missing-pair":
        recordings.remove(["X03_s2_v1", "X03", "s2", "bona_fide", "depth", str(N_FRAMES)])
    elif case == "two-groups":
        folds.append(["1", "X04", "test"])  # X04 is already in train in fold 1
    return recordings, folds


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as handle:
        csv.writer(handle, lineterminator="\n").writerows(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Write invented example inputs for check_manifest.py.")
    parser.add_argument("output_dir", help="directory for recordings.csv and folds.csv (created if missing)")
    parser.add_argument("--case", choices=CASES, default="valid")
    args = parser.parse_args(argv)
    recordings, folds = build(args.case)
    os.makedirs(args.output_dir, exist_ok=True)
    write_csv(os.path.join(args.output_dir, "recordings.csv"), recordings)
    write_csv(os.path.join(args.output_dir, "folds.csv"), folds)
    print(f"case {args.case}: wrote recordings.csv ({len(recordings) - 1} rows) "
          f"and folds.csv ({len(folds) - 1} rows)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
