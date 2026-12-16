"""Check a paired RGB/depth recording manifest and its leave-one-subject-out folds.

Usage:
    python check_manifest.py RECORDINGS_CSV FOLDS_CSV [--rule cyclic|any]

The fold table is checked fold by fold and then as a whole set: every fold tests exactly one subject, every
subject is tested in exactly one fold, every subject is in train as often as in dev, every fold has as many
subjects in train as in dev and, unless --rule any is given, every fold follows the cyclic rule (cyclic_groups).

Exit codes: 0 no problem, 1 problems found, 2 input unusable (unreadable, empty, no data rows, a required column
missing or repeated) or a command line not accepted. A value with a control or invisible format character and an
n_frames of more than 9 digits are INVALID_VALUE.
Standard library only; no data is read besides the two CSV files.
"""

import argparse
import csv
import os
import re
import sys
import unicodedata

RECORDING_COLUMNS = ("recording_id", "subject_id", "session", "label", "modality", "n_frames")
FOLD_COLUMNS = ("fold", "subject_id", "group")
LABELS = ("bona_fide", "attack")
MODALITIES = ("rgb", "depth")
GROUPS = ("train", "dev", "test")
GROUPS_NEEDING_BOTH_CLASSES = ("dev", "test")
PAIR_FIELDS = ("subject_id", "session", "label", "n_frames")
CODES = (
    "INVALID_VALUE",
    "DUPLICATE_ROW",
    "MISSING_PAIR",
    "PAIR_MISMATCH",
    "SUBJECT_IN_TWO_GROUPS",
    "SUBJECT_UNASSIGNED",
    "UNKNOWN_SUBJECT",
    "EMPTY_GROUP",
    "MISSING_CLASS",
    "SEVERAL_TEST_SUBJECTS",
    "SUBJECT_NEVER_TESTED",
    "SUBJECT_TESTED_MORE_THAN_ONCE",
    "UNBALANCED_ROLES",
    "UNEQUAL_GROUPS",
    "NOT_CYCLIC",
)
RULES = ("cyclic", "any")
# Fold-by-fold problems that leave the folds without a well-defined structure: when any of them is reported, the
# balance checks (UNBALANCED_ROLES, UNEQUAL_GROUPS) are not run, because their counts are not defined.
STRUCTURE_CODES = ("SUBJECT_IN_TWO_GROUPS", "SUBJECT_UNASSIGNED", "UNKNOWN_SUBJECT", "EMPTY_GROUP")
POSITIVE_INT = re.compile(r"[1-9][0-9]*")
# Integers read from the tables have at most this many digits (no conversion of unbounded text to a number).
MAX_DIGITS = 9
TOO_LONG = f"more_than_{MAX_DIGITS}_digits"
# Characters that would break a report line or a summary, or hide text from the eye: control characters, line or
# paragraph separators and invisible format characters (such as U+200B, U+202E, U+FEFF inside a value).
CONTROL_CATEGORIES = ("Cc", "Zl", "Zp", "Cf")


class InputError(Exception):
    """The input cannot be checked (exit code 2)."""


def has_control(text):
    return any(unicodedata.category(character) in CONTROL_CATEGORIES for character in text)


def shown_name(text):
    """Text from the user (a file name, an argument) as printed: escaped if it has a control or invisible format
    character, so it cannot start a line of its own; other text unchanged."""
    return repr(text) if has_control(text) else text


class ArgumentParser(argparse.ArgumentParser):
    """argparse.ArgumentParser whose error messages (which repeat the arguments not accepted) go through shown_name;
    exit code 2 as before. Shared by the five scripts."""

    def error(self, message):
        super().error(shown_name(message))


def natural_key(text):
    """Sort key that orders 'f2' before 'f10' without depending on the locale; ties broken by the text.

    Only ASCII digits count as numbers ('X1²' is ordered as text); 'S1' and 'S01' have the same numeric parts and
    are ordered by their text, so the order never depends on the input order or on the hash seed. A run of digits
    is compared by its length without leading zeros and then by its digits, which is its numeric order without
    converting it to a number (no limit on its length).
    """
    parts = []
    for part in re.split(r"([0-9]+)", text):
        if part.isascii() and part.isdigit():
            digits = part.lstrip("0")
            parts.append((0, len(digits), digits, ""))
        elif part != "":
            parts.append((1, 0, "", part))
    return tuple(parts), text


def cyclic_groups(subjects, test_subject):
    """The cyclic rule of the protocol, defined here only: return {subject: group} for the fold of test_subject.

    The distinct subjects, in natural order, sit on a circle; the (N-1)/2 that follow test_subject (after the last
    comes the first) are train, the other (N-1)/2 dev. make_folds.py builds its tables with this function.
    """
    ordered = sorted(set(subjects), key=natural_key)
    count = len(ordered)
    start = ordered.index(test_subject)
    train = {ordered[(start + step) % count] for step in range(1, (count - 1) // 2 + 1)}
    return {subject: "test" if subject == test_subject else "train" if subject in train else "dev"
            for subject in ordered}


def read_table(path, columns):
    """Return a list of (line, row) with stripped values; raise InputError if unusable."""
    name = shown_name(os.path.basename(path))
    try:
        with open(path, encoding="utf-8-sig", newline="") as handle:
            reader = csv.reader(handle)
            header = next(reader, None)
            if header is None:
                raise InputError(f"{name}: empty file")
            header = [cell.strip() for cell in header]
            missing = [column for column in columns if column not in header]
            if missing:
                raise InputError(f"{name}: missing column(s): {', '.join(missing)}")
            duplicated = [column for column in columns if header.count(column) > 1]
            if duplicated:
                raise InputError(f"{name}: duplicate column(s): {', '.join(duplicated)}")
            rows = []
            for cells in reader:
                if not any(cell.strip() for cell in cells):
                    continue
                row = {}
                for index, column in enumerate(header):
                    row[column] = cells[index].strip() if index < len(cells) else ""
                row[None] = len(cells) > len(header)
                rows.append((reader.line_num, row))
    except InputError:
        raise
    except (OSError, UnicodeDecodeError, csv.Error) as error:
        raise InputError(f"{name}: cannot read: {error.__class__.__name__}") from None
    if not rows:
        raise InputError(f"{name}: no data rows")
    return rows


def validate_rows(rows, columns, allowed, file_name, issues):
    """Report INVALID_VALUE issues and return only the valid rows."""
    valid = []
    for line, row in rows:
        ok = True
        if row[None]:
            issues.append(("INVALID_VALUE", f"file={file_name} line={line} column=* reason=extra_fields"))
            ok = False
        for column in columns:
            value = row[column]
            reason = None
            if value == "":
                reason = "empty"
            elif has_control(value):
                reason = "control_character"
            elif column in allowed and value not in allowed[column]:
                reason = "not_allowed"
            elif column == "n_frames" and not POSITIVE_INT.fullmatch(value):
                reason = "not_positive_integer"
            elif column == "n_frames" and len(value) > MAX_DIGITS:
                reason = TOO_LONG
            if reason:
                issues.append(("INVALID_VALUE",
                               f"file={file_name} line={line} column={column} value={value!r} reason={reason}"))
                ok = False
        if ok:
            valid.append((line, row))
    return valid


def check(recording_rows, fold_rows, recordings_name="recordings.csv", folds_name="folds.csv", rule="cyclic"):
    """Return (issues, summary) for already-read tables; issues are (code, details) in a fixed order."""
    issues = []
    recordings_name, folds_name = shown_name(recordings_name), shown_name(folds_name)
    recordings = validate_rows(recording_rows, RECORDING_COLUMNS,
                               {"label": LABELS, "modality": MODALITIES}, recordings_name, issues)
    folds = validate_rows(fold_rows, FOLD_COLUMNS, {"group": GROUPS}, folds_name, issues)

    # Pairing: one row per recording and modality, both modalities, same fields.
    # Only complete recordings (both modalities, no duplicate, no mismatch) count for MISSING_CLASS.
    by_recording = {}
    for line, row in recordings:
        by_recording.setdefault(row["recording_id"], {}).setdefault(row["modality"], []).append((line, row))
    subjects_with_rows = set()
    complete_labels = {}
    complete_count = 0
    recording_labels = {}
    for recording_id in sorted(by_recording, key=natural_key):
        modalities = by_recording[recording_id]
        rows = [row for entries in modalities.values() for _, row in entries]
        subjects_with_rows.update(row["subject_id"] for row in rows)
        recording_labels[recording_id] = {row["label"] for row in rows}
        duplicated = False
        for modality in MODALITIES:
            entries = modalities.get(modality, [])
            if len(entries) > 1:
                duplicated = True
                lines = ",".join(str(line) for line, _ in entries)
                issues.append(("DUPLICATE_ROW",
                               f"file={recordings_name} recording={recording_id} modality={modality} lines={lines}"))
        present = [modality for modality in MODALITIES if modality in modalities]
        if len(present) == 1:
            missing = [modality for modality in MODALITIES if modality not in modalities][0]
            subject = ",".join(sorted({row["subject_id"] for row in rows}, key=natural_key))
            issues.append(("MISSING_PAIR",
                           f"recording={recording_id} subject={subject} present={present[0]} missing={missing}"))
            continue
        if duplicated:
            continue  # already reported; which duplicate to compare would depend on the row order
        pair = {modality: modalities[modality][0][1] for modality in MODALITIES}
        mismatch = False
        for field in PAIR_FIELDS:
            values = [pair[modality][field] for modality in MODALITIES]
            if values[0] != values[1]:
                mismatch = True
                pairs = " ".join(f"{modality}={value!r}" for modality, value in zip(MODALITIES, values))
                issues.append(("PAIR_MISMATCH", f"recording={recording_id} field={field} {pairs}"))
        if not mismatch:
            complete_count += 1
            row = pair[MODALITIES[0]]
            complete_labels.setdefault(row["subject_id"], set()).add(row["label"])

    # Folds: one group per subject and fold, every subject assigned, no unknown subject.
    by_fold = {}
    seen_fold_rows = {}
    for line, row in folds:
        key = (row["fold"], row["subject_id"], row["group"])
        seen_fold_rows.setdefault(key, []).append(line)
        by_fold.setdefault(row["fold"], {}).setdefault(row["subject_id"], set()).add(row["group"])
    for key in sorted(seen_fold_rows, key=lambda k: (natural_key(k[0]), natural_key(k[1]), GROUPS.index(k[2]))):
        lines = seen_fold_rows[key]
        if len(lines) > 1:
            issues.append(("DUPLICATE_ROW",
                           f"file={folds_name} fold={key[0]} subject={key[1]} group={key[2]} "
                           f"lines={','.join(str(line) for line in lines)}"))
    known_subjects = sorted(subjects_with_rows, key=natural_key)
    for fold in sorted(by_fold, key=natural_key):
        assignment = by_fold[fold]
        for subject in sorted(assignment, key=natural_key):
            groups = [group for group in GROUPS if group in assignment[subject]]
            if len(groups) > 1:
                issues.append(("SUBJECT_IN_TWO_GROUPS",
                               f"fold={fold} subject={subject} groups={','.join(groups)}"))
        for subject in known_subjects:
            if subject not in assignment:
                issues.append(("SUBJECT_UNASSIGNED", f"fold={fold} subject={subject}"))
        for subject in sorted(assignment, key=natural_key):
            if subject not in subjects_with_rows:
                issues.append(("UNKNOWN_SUBJECT", f"fold={fold} subject={subject}"))
        for group in GROUPS:
            members = [subject for subject in assignment if group in assignment[subject]]
            if not members:
                issues.append(("EMPTY_GROUP", f"fold={fold} group={group}"))
                continue
            if group not in GROUPS_NEEDING_BOTH_CLASSES:
                continue
            classes = set()
            for subject in members:
                classes |= complete_labels.get(subject, set())
            for label in LABELS:
                if label not in classes:
                    issues.append(("MISSING_CLASS", f"fold={fold} group={group} missing={label}"))

    fold_set = check_fold_set(by_fold, known_subjects, issues, rule)

    class_counts = {label: sum(1 for labels in recording_labels.values() if labels == {label}) for label in LABELS}
    class_counts["conflicting"] = sum(1 for labels in recording_labels.values() if len(labels) > 1)
    summary = {
        "recordings": len(by_recording),
        "complete": complete_count,
        "recording_rows": len(recordings),
        "subjects": len(subjects_with_rows),
        "folds": len(by_fold),
        "classes": class_counts,
        "fold_set": fold_set,
    }
    return issues, summary


def check_fold_set(by_fold, known_subjects, issues, rule="cyclic"):
    """Check the folds as one leave-one-subject-out set; append issues and return what was checked.

    The test subject of a fold is a subject whose only group in that fold is test. The checks run in order:
    SEVERAL_TEST_SUBJECTS on every fold (unknown subjects included), then SUBJECT_NEVER_TESTED and
    SUBJECT_TESTED_MORE_THAN_ONCE on every known subject (a fold with several test subjects counts for each of
    them); these always run. "One test subject per fold" fails if a fold has several test subjects, none, or only
    an unknown one. UNBALANCED_ROLES
    and UNEQUAL_GROUPS run only if no STRUCTURE_CODES issue was reported and the two previous checks found nothing.
    NOT_CYCLIC runs last, only if the balance checks found nothing too, and only with rule "cyclic": each fold is
    compared with cyclic_groups for its test subject, whatever its label. The result maps each check to True
    (passed), False (problems reported), None (not run) or, for the rule with rule "any", "not required".
    """
    result = {"test_size": True, "coverage": True, "balance": None,
              "cyclic": "not required" if rule == "any" else None}
    known = set(known_subjects)
    folds = sorted(by_fold, key=natural_key)
    tested_in = {}
    for fold in folds:
        tested = sorted((subject for subject, groups in by_fold[fold].items() if groups == {"test"}),
                        key=natural_key)
        if len(tested) > 1:
            issues.append(("SEVERAL_TEST_SUBJECTS", f"fold={fold} subjects={','.join(tested)}"))
        if len(tested) != 1 or tested[0] not in known:
            # several test subjects, none (EMPTY_GROUP or SUBJECT_IN_TWO_GROUPS) or only an unknown one
            # (UNKNOWN_SUBJECT): in every case at least one problem is reported for this fold
            result["test_size"] = False
        for subject in tested:
            tested_in.setdefault(subject, []).append(fold)
    for subject in known_subjects:
        found = tested_in.get(subject, [])
        if not found:
            issues.append(("SUBJECT_NEVER_TESTED", f"subject={subject}"))
            result["coverage"] = False
        elif len(found) > 1:
            same = all(by_fold[fold] == by_fold[found[0]] for fold in found[1:])
            issues.append(("SUBJECT_TESTED_MORE_THAN_ONCE",
                           f"subject={subject} folds={','.join(found)} same_assignment={'yes' if same else 'no'}"))
            result["coverage"] = False
    if any(code in STRUCTURE_CODES for code, _ in issues) or not (result["test_size"] and result["coverage"]):
        return result
    # Here every fold assigns every known subject to exactly one group and tests exactly one subject.
    result["balance"] = True
    for subject in known_subjects:
        train = sum(1 for fold in folds if by_fold[fold][subject] == {"train"})
        dev = sum(1 for fold in folds if by_fold[fold][subject] == {"dev"})
        if train != dev:
            issues.append(("UNBALANCED_ROLES", f"subject={subject} train={train} dev={dev}"))
            result["balance"] = False
    for fold in folds:
        train = sum(1 for groups in by_fold[fold].values() if groups == {"train"})
        dev = sum(1 for groups in by_fold[fold].values() if groups == {"dev"})
        if train != dev:
            issues.append(("UNEQUAL_GROUPS", f"fold={fold} train={train} dev={dev}"))
            result["balance"] = False
    if rule == "any" or not result["balance"]:
        return result
    result["cyclic"] = True
    for fold in folds:
        test_subject = [subject for subject, groups in by_fold[fold].items() if groups == {"test"}][0]
        expected = cyclic_groups(known_subjects, test_subject)
        misplaced = [subject for subject in known_subjects if by_fold[fold][subject] != {expected[subject]}]
        if misplaced:
            issues.append(("NOT_CYCLIC", f"fold={fold} misplaced={','.join(misplaced)}"))
            result["cyclic"] = False
    return result


def format_report(issues, summary):
    """Return the report lines: one per problem, then the summary and the RESULT line."""
    lines = [f"{code} {details}" for code, details in issues]
    lines.append("SUMMARY")
    classes = summary["classes"]
    lines.append(f"recordings: {summary['recordings']} (bona_fide {classes['bona_fide']}, attack {classes['attack']}, "
                 f"conflicting label {classes['conflicting']}; valid rows {summary['recording_rows']})")
    lines.append(f"complete recordings (both modalities, no duplicate, no mismatch): {summary['complete']}")
    lines.append(f"subjects: {summary['subjects']}")
    lines.append(f"folds: {summary['folds']}")
    state = {True: "yes", False: "no", None: "not checked", "not required": "not required"}
    fold_set = summary["fold_set"]
    lines.append(f"fold set: one test subject per fold {state[fold_set['test_size']]}, "
                 f"every subject tested once {state[fold_set['coverage']]}, "
                 f"train/dev balanced {state[fold_set['balance']]}, cyclic rule {state[fold_set['cyclic']]}")
    counts = {code: 0 for code in CODES}
    for code, _ in issues:
        counts[code] += 1
    found = [f"{code} {counts[code]}" for code in CODES if counts[code]]
    lines.append("problems by code: " + (", ".join(found) if found else "none"))
    lines.append("RESULT: OK" if not issues else f"RESULT: {len(issues)} problem(s)")
    return lines


def main(argv=None):
    parser = ArgumentParser(description="Check a paired RGB/depth manifest and its "
                                     "leave-one-subject-out folds.", allow_abbrev=False)
    parser.add_argument("recordings", help="CSV: recording_id, subject_id, session, label, modality, n_frames")
    parser.add_argument("folds", help="CSV: fold, subject_id, group")
    parser.add_argument("--rule", choices=RULES, default="cyclic",
                        help="cyclic (default): the folds must follow the cyclic rule; any: any balanced "
                             "leave-one-subject-out set, for a fold table built with another rule")
    args = parser.parse_args(argv)
    try:
        recording_rows = read_table(args.recordings, RECORDING_COLUMNS)
        fold_rows = read_table(args.folds, FOLD_COLUMNS)
    except InputError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2
    issues, summary = check(recording_rows, fold_rows,
                            os.path.basename(args.recordings), os.path.basename(args.folds), args.rule)
    for line in format_report(issues, summary):
        print(line)
    return 1 if issues else 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):  # characters the output encoding lacks are written as escapes
        sys.stdout.reconfigure(errors="backslashreplace")
    sys.exit(main())
