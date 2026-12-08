"""Check a paired RGB/depth recording manifest and its subject folds.

Usage:
    python check_manifest.py RECORDINGS_CSV FOLDS_CSV

Exit codes: 0 no problem, 1 problems found, 2 unreadable input or missing columns.
Standard library only; no data is read besides the two CSV files.
"""

import argparse
import csv
import os
import re
import sys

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
)
POSITIVE_INT = re.compile(r"[1-9][0-9]*")


class InputError(Exception):
    """The input cannot be checked (exit code 2)."""


def natural_key(text):
    """Sort key that orders 'f2' before 'f10' without depending on the locale."""
    return tuple((0, int(part), "") if part.isdigit() else (1, 0, part)
                 for part in re.split(r"([0-9]+)", text) if part != "")


def read_table(path, columns):
    """Return a list of (line, row) with stripped values; raise InputError if unusable."""
    name = os.path.basename(path)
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
            elif column in allowed and value not in allowed[column]:
                reason = "not_allowed"
            elif column == "n_frames" and not POSITIVE_INT.fullmatch(value):
                reason = "not_positive_integer"
            if reason:
                issues.append(("INVALID_VALUE",
                               f"file={file_name} line={line} column={column} value={value!r} reason={reason}"))
                ok = False
        if ok:
            valid.append((line, row))
    return valid


def check(recording_rows, fold_rows, recordings_name="recordings.csv", folds_name="folds.csv"):
    """Return (issues, summary) for already-read tables; issues are (code, details) in a fixed order."""
    issues = []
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

    class_counts = {label: sum(1 for labels in recording_labels.values() if labels == {label}) for label in LABELS}
    class_counts["conflicting"] = sum(1 for labels in recording_labels.values() if len(labels) > 1)
    summary = {
        "recordings": len(by_recording),
        "complete": complete_count,
        "recording_rows": len(recordings),
        "subjects": len(subjects_with_rows),
        "folds": len(by_fold),
        "classes": class_counts,
    }
    return issues, summary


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
    counts = {code: 0 for code in CODES}
    for code, _ in issues:
        counts[code] += 1
    found = [f"{code} {counts[code]}" for code in CODES if counts[code]]
    lines.append("problems by code: " + (", ".join(found) if found else "none"))
    lines.append("RESULT: OK" if not issues else f"RESULT: {len(issues)} problem(s)")
    return lines


def main(argv=None):
    parser = argparse.ArgumentParser(description="Check a paired RGB/depth manifest and its subject folds.")
    parser.add_argument("recordings", help="CSV: recording_id, subject_id, session, label, modality, n_frames")
    parser.add_argument("folds", help="CSV: fold, subject_id, group")
    args = parser.parse_args(argv)
    try:
        recording_rows = read_table(args.recordings, RECORDING_COLUMNS)
        fold_rows = read_table(args.folds, FOLD_COLUMNS)
    except InputError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2
    issues, summary = check(recording_rows, fold_rows,
                            os.path.basename(args.recordings), os.path.basename(args.folds))
    for line in format_report(issues, summary):
        print(line)
    return 1 if issues else 0


if __name__ == "__main__":
    sys.exit(main())
