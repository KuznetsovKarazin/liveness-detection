"""Write a leave-one-subject-out fold table with the cyclic rule of the protocol.

Usage:
    python make_folds.py OUTPUT_CSV --recordings RECORDINGS_CSV
    python make_folds.py OUTPUT_CSV --subjects ID [ID ...]

Rule: the N subjects, in natural identifier order, sit on a circle. Fold k tests subject k; the (N-1)/2 subjects
that follow it on the circle (after the last comes the first) are train, the other (N-1)/2 are dev. Every subject is
then (N-1)/2 times in train, (N-1)/2 times in dev and once in test. N must be odd and at least 3.

The output has the columns fold, subject_id, group, with folds numbered 1..N and rows in fold and subject order;
the same subjects always give the same file, whatever their order in the input. With --recordings every row with
a subject_id is used, valid or not (run check_manifest.py afterwards); with --subjects an identifier given twice
(after removing surrounding whitespace), an empty one or one that is not valid UTF-8 is an error; from either source, an
identifier with a control or invisible format character is an error.

Every check is made before any file is created. The output may not be the input file (same path, symbolic or hard
link) and, if it exists, must be a regular file; it is written to a temporary file in the same folder and then
renamed, so it is either written in full or left as it was.

Exit codes: 0 file written, 2 unusable input, duplicate or empty identifier or one with a control or invisible format
character, N even or below 3, or an output that cannot be written (message on standard error, no file written).
Standard library only.
"""

import csv
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from check_manifest import (ArgumentParser, InputError, cyclic_groups, has_control, natural_key,  # noqa: E402
                            read_table, shown_name)

FOLD_HEADER = ["fold", "subject_id", "group"]


def cyclic_folds(subjects):
    """Return the fold rows [fold, subject_id, group] (no header) for the given subject identifiers.

    The rule itself is check_manifest.cyclic_groups, the same function the check uses.
    """
    ordered = sorted(set(subjects), key=natural_key)
    count = len(ordered)
    if count < 3 or count % 2 == 0:
        raise ValueError(f"{count} subject(s): the cyclic rule needs an odd number of subjects, at least 3")
    rows = []
    for index, test_subject in enumerate(ordered):
        groups = cyclic_groups(ordered, test_subject)
        rows.extend([str(index + 1), subject, groups[subject]] for subject in ordered)
    return rows


def subjects_from_recordings(path):
    """Return the distinct subject_id values of a recordings CSV; raise InputError if unusable."""
    subjects = set()
    for line, row in read_table(path, ("subject_id",)):
        if row["subject_id"] == "":
            raise InputError(f"{shown_name(os.path.basename(path))}: line {line}: empty subject_id")
        subjects.add(row["subject_id"])
    return subjects


CONTROL_MESSAGE = "subject identifier with a control or invisible format character"


def given_subjects(values):
    """Subject identifiers from the command line (--subjects); raise InputError if unusable.

    The checks run in this order: empty, not valid UTF-8, control or invisible format character (before the
    duplicate check, whose message repeats the identifiers), given twice.
    """
    given = [subject.strip() for subject in values]
    if "" in given:
        raise InputError("empty subject identifier")
    for subject in given:
        try:
            subject.encode("utf-8")
        except UnicodeError:
            raise InputError("subject identifier not valid UTF-8") from None
    if any(has_control(subject) for subject in given):
        raise InputError(CONTROL_MESSAGE)
    repeated = sorted({subject for subject in given if given.count(subject) > 1}, key=natural_key)
    if repeated:
        raise InputError(f"duplicate subject identifier: {shown_name(','.join(repeated))}")
    return given


def display_name(path):
    """The last component of a path given by the user, for messages (no other part of the machine's paths), escaped
    by shown_name."""
    return shown_name(os.path.basename(os.path.normpath(path)))


def same_file(first, second):
    """True if two paths name the same file: same inode when both exist, same real path otherwise."""
    if os.path.exists(first) and os.path.exists(second):
        return os.path.samefile(first, second)
    return os.path.realpath(first) == os.path.realpath(second)


def check_output(path, inputs=()):
    """Raise InputError unless path can be written as a new or replaced regular file; nothing is created."""
    name = display_name(path)
    if os.path.basename(path) == "" or path.endswith(("/", os.sep)):
        raise InputError(f"{name}: not a file name")
    for source in inputs:
        if same_file(path, source):
            raise InputError(f"{name}: the output is the same file as the input {display_name(source)}")
    if os.path.lexists(path) and (os.path.islink(path) or not os.path.isfile(path)):
        raise InputError(f"{name}: exists and is not a regular file")
    directory = os.path.dirname(os.path.abspath(path))
    if not os.path.isdir(directory):
        raise InputError(f"{name}: the output folder does not exist")
    if not os.access(directory, os.W_OK | os.X_OK):
        raise InputError(f"{name}: the output folder is not writable")


TEMPORARY_PREFIX = ".tmp-"


def remove_quietly(path):
    try:
        os.unlink(path)
    except OSError:
        pass


def write_temporary(path, rows):
    """Write rows to a new temporary file (.tmp-*.csv) in the folder of path and return its name.

    On any error the temporary file is removed before the error is raised again.
    """
    directory = os.path.dirname(os.path.abspath(path))
    handle_fd, temporary = tempfile.mkstemp(dir=directory, prefix=TEMPORARY_PREFIX, suffix=".csv")
    try:
        with os.fdopen(handle_fd, "w", encoding="utf-8", newline="") as handle:
            csv.writer(handle, lineterminator="\n").writerows(rows)
        mask = os.umask(0)
        os.umask(mask)
        os.chmod(temporary, 0o666 & ~mask)
    except BaseException:
        remove_quietly(temporary)
        raise
    return temporary


def write_csv(path, rows):
    """Write rows to path atomically: a temporary file in the same folder, then a rename over path.

    On any error the temporary file is removed and an existing file at path is left as it was.
    """
    temporary = write_temporary(path, rows)
    try:
        os.replace(temporary, path)
    except BaseException:
        remove_quietly(temporary)
        raise


def main(argv=None):
    parser = ArgumentParser(description="Write a leave-one-subject-out fold table (cyclic rule).",
                            allow_abbrev=False)
    parser.add_argument("output", help="fold table to write (CSV: fold, subject_id, group)")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--recordings", help="recordings CSV; its distinct subject_id values are used")
    source.add_argument("--subjects", nargs="+", metavar="ID", help="subject identifiers")
    args = parser.parse_args(argv)
    try:
        if args.recordings is not None:
            subjects = subjects_from_recordings(args.recordings)
        else:
            subjects = set(given_subjects(args.subjects))
        if any(has_control(subject) for subject in subjects):
            raise InputError(CONTROL_MESSAGE)
        rows = cyclic_folds(subjects)
        check_output(args.output, [args.recordings] if args.recordings is not None else [])
    except (InputError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2
    count = len(subjects)
    try:
        write_csv(args.output, [FOLD_HEADER] + rows)
    except (OSError, UnicodeError) as error:
        print(f"ERROR: {display_name(args.output)}: cannot write: {error.__class__.__name__}", file=sys.stderr)
        return 2
    print(f"wrote {display_name(args.output)}: {count} subjects, {count} folds, "
          f"each with {(count - 1) // 2} train, {(count - 1) // 2} dev, 1 test")
    return 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):  # characters the output encoding lacks are written as escapes
        sys.stdout.reconfigure(errors="backslashreplace")
    sys.exit(main())
