"""Write an invented, deterministic files.csv (an inventory of recording files) for check_structure.py.

Usage:
    python make_dummy_structure.py OUTPUT_DIR [--case valid|missing-file|duplicate-file|copied-file|wrong-session|
                                                      wrong-folder|missing-stream|missing-session]

Exit codes: 0 file written, 2 an output that cannot be written or an empty OUTPUT_DIR (message on standard error).
The file is first written to a temporary file in OUTPUT_DIR and then renamed over files.csv, so it is written in full
or not at all.

All identifiers, paths, frame counts and checksums are made up: the scale is the one of make_dummy.py (subjects
X01-X07, 3 sessions, 2 shots per session, 300 frames, 42 files); the folders <subject>/session<n>/ are invented, and
each checksum is the SHA-256 of a short invented text, so the same case always gives the same file.
"""

import hashlib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from check_manifest import ArgumentParser, InputError  # noqa: E402
from make_dummy import SUBJECTS, VIDEOS_PER_SESSION, N_FRAMES, write_pair  # noqa: E402
from make_folds import check_output, display_name  # noqa: E402

SESSIONS = (1, 2, 3)
FILES_HEADER = ["path", "subject_id", "session", "shot", "rgb_frames", "depth_frames", "sha256"]
CASES = ("valid", "missing-file", "duplicate-file", "copied-file", "wrong-session", "wrong-folder", "missing-stream",
         "missing-session")


def invented_checksum(text):
    return hashlib.sha256(f"invented content {text}".encode("ascii")).hexdigest()


def file_row(subject, session, shot, folder_session=None, extra="", attributed=None):
    """One row: the file <subject>_<session>_<shot>.hdf5 under <subject>/session<folder_session>/, attributed by the
    inventory to the session `attributed` (by default the session of the folder)."""
    filed = session if folder_session is None else folder_session
    attributed = filed if attributed is None else attributed
    name = f"{subject}_{session}_{shot}.hdf5"
    return [f"{subject}/session{filed}/{extra}{name}", subject, str(attributed), str(shot), str(N_FRAMES),
            str(N_FRAMES), invented_checksum(extra + name)]


def build(case="valid"):
    """Return the rows of files.csv as lists, header first."""
    if case not in CASES:
        raise ValueError(f"unknown case: {case}")
    rows = [list(FILES_HEADER)]
    for subject in SUBJECTS:
        for session in SESSIONS:
            for shot in range(1, VIDEOS_PER_SESSION + 1):
                rows.append(file_row(subject, session, shot))

    def find(path):
        return next(row for row in rows if row[0] == path)

    if case == "missing-file":
        rows.remove(find("X03/session2/X03_2_1.hdf5"))
    elif case == "duplicate-file":
        rows.append(file_row("X03", 2, 1, extra="old/"))  # a second, different file for the same recording
    elif case == "copied-file":
        find("X05/session1/X05_1_2.hdf5")[6] = find("X05/session1/X05_1_1.hdf5")[6]
    elif case == "wrong-session":
        # filed under session 3 and attributed to it, named session 2
        rows[rows.index(find("X04/session2/X04_2_1.hdf5"))] = file_row("X04", 2, 1, folder_session=3)
    elif case == "wrong-folder":
        # left in the folder of session 3, while its name and the inventory say session 2
        rows[rows.index(find("X04/session2/X04_2_1.hdf5"))] = file_row("X04", 2, 1, folder_session=3, attributed=2)
    elif case == "missing-stream":
        find("X06/session3/X06_3_2.hdf5")[5] = ""
    elif case == "missing-session":
        rows = [row for row in rows if not row[0].startswith("X02/session3/")]
    return rows


def main(argv=None):
    parser = ArgumentParser(description="Write an invented example inventory for check_structure.py.",
                            allow_abbrev=False)
    parser.add_argument("output_dir", help="directory for files.csv (created if missing)")
    parser.add_argument("--case", choices=CASES, default="valid")
    args = parser.parse_args(argv)
    rows = build(args.case)
    path = os.path.join(args.output_dir, "files.csv")
    try:
        if args.output_dir == "":
            raise InputError("empty output folder name")
        if os.path.lexists(args.output_dir) and not os.path.isdir(args.output_dir):
            raise InputError(f"{display_name(args.output_dir)}: exists and is not a directory")
        if os.path.isdir(args.output_dir):
            check_output(path)  # before anything is written
        else:
            try:
                os.makedirs(args.output_dir)
            except OSError as error:
                raise InputError(f"{display_name(args.output_dir)}: cannot create: "
                                 f"{error.__class__.__name__}") from None
        write_pair([(path, rows)])
    except InputError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2
    print(f"case {args.case}: wrote files.csv ({len(rows) - 1} rows)")
    return 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):  # characters the output encoding lacks are written as escapes
        sys.stdout.reconfigure(errors="backslashreplace")
    sys.exit(main())
