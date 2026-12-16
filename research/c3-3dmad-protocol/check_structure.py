"""Check an inventory of recording files against the expected structure: subjects x sessions x shots.

Usage:
    python check_structure.py FILES_CSV --subjects ID [ID ...] [--layout PATTERN] [--sessions 3] [--shots 5]
                              [--frames 300]
    python check_structure.py FILES_CSV --recordings RECORDINGS_CSV [--layout PATTERN] [--sessions 3] [--shots 5]
                              [--frames 300]
    --sessions and --shots: 1 to 1000; --frames: a positive integer of at most 9 digits.

FILES_CSV has one row per file found: path, subject_id, session, shot, rgb_frames, depth_frames, sha256. The row
attributes the file to a recording (subject_id, session, shot); the base name of the path must be
<subject>_<session>_<shot>.hdf5. The expected structure is every subject x sessions 1..S x shots 1..N, one file per
recording with both streams of --frames frames. session, shot and the frame counts have at most 9 digits, and so
do the session and shot fields of names and folders. The subjects are given with --subjects or are the distinct
subject_id values of a recordings CSV (as in make_folds.py); with --recordings the number of complete recordings of
each subject is also compared with the number of recordings with both modalities in that CSV.

Folders: with --layout PATTERN (the folder of a file relative to the root of the inventory, with the placeholders
{subject}, {session} and {shot}; an empty or blank pattern or '.' for files at the root) the folder of every file
must fit the pattern and give the values the inventory attributes to the file. Without --layout the files
attributed to one subject and session must all lie in one folder.

The check reads the table only: it does not open any file. The time and memory it takes grow with the number of
rows, of lines printed and with --sessions (the summary has one count per session), not with the product of
--sessions and --shots.
Exit codes: 0 no problem, 1 problems found, 2 one of: FILES_CSV or RECORDINGS_CSV missing, unreadable, empty, without
data rows, or with a required column missing or repeated in the header; a row of RECORDINGS_CSV with an empty
subject_id; a subject identifier given with --subjects that is empty, repeated or not valid UTF-8; a subject
identifier (from either source) with a control or invisible format character; a --layout pattern that cannot be
used (an unknown or repeated placeholder, two placeholders with nothing between them, an unmatched brace, an
absolute path, a drive letter or a '..' component, a control or invisible format character, text that is not valid
UTF-8); or a command line not accepted (no source or both, a value of --sessions or --shots that is not an integer
from 1 to 1000, a value of --frames that is not a positive integer of at most 9 digits, an unknown or abbreviated
option). Messages go to standard error.
Standard library only.
"""

import argparse
import os
import posixpath
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from check_manifest import (MAX_DIGITS, MODALITIES, POSITIVE_INT, RECORDING_COLUMNS, TOO_LONG,  # noqa: E402
                            ArgumentParser, InputError, has_control, natural_key, read_table, shown_name,
                            validate_rows)
from make_folds import CONTROL_MESSAGE, given_subjects, subjects_from_recordings  # noqa: E402

FILE_COLUMNS = ("path", "subject_id", "session", "shot", "rgb_frames", "depth_frames", "sha256")
STREAMS = (("rgb", "rgb_frames"), ("depth", "depth_frames"))
CODES = (
    "INVALID_VALUE",
    "DUPLICATE_ROW",
    "BAD_NAME",
    "BAD_FOLDER",
    "WRONG_SESSION",
    "NAME_MISMATCH",
    "FOLDER_MISMATCH",
    "UNKNOWN_SUBJECT",
    "OUT_OF_RANGE",
    "MISSING_STREAM",
    "STREAM_MISMATCH",
    "WRONG_FRAME_COUNT",
    "SPLIT_SESSION",
    "MISSING_SUBJECT",
    "MISSING_SESSION",
    "MISSING_FILE",
    "DUPLICATE_FILE",
    "DUPLICATE_CONTENT",
    "COUNT_MISMATCH",
)
# Problems of a single file that keep its recording from being complete.
FILE_CODES = ("BAD_NAME", "BAD_FOLDER", "WRONG_SESSION", "NAME_MISMATCH", "FOLDER_MISMATCH", "MISSING_STREAM",
              "STREAM_MISMATCH", "WRONG_FRAME_COUNT")
NAME = re.compile(r"([^_]+)_([0-9]{1,9})_([0-9]{1,9})\.hdf5")
SHA256 = re.compile(r"[0-9a-f]{64}")
DRIVE = re.compile(r"[A-Za-z]:")
PLACEHOLDER = re.compile(r"\{([^{}]*)\}")
FIELD_PATTERNS = {"subject": "([^/]+)", "session": "([0-9]{1,9})", "shot": "([0-9]{1,9})"}
MAX_COUNT = 1000  # largest value of --sessions and --shots


def folder_label(folder):
    """A folder as printed: '.' for the root of the inventory."""
    return folder if folder else "."


def normalise_path(value):
    """Return (path, None) with '/' separators, no '.' component and no repeated separator, or (None, reason)."""
    text = value.replace("\\", "/")
    parts = text.split("/")
    if text.startswith("/") or DRIVE.match(text) or ".." in parts:
        return None, "not_relative"
    if parts[-1] in ("", "."):  # a folder, not a file
        return None, "not_a_file"
    return posixpath.normpath(text), None


class Layout:
    """A folder pattern with the placeholders {subject}, {session} and {shot}; raise InputError if unusable."""

    def __init__(self, pattern):
        try:
            pattern.encode("utf-8")
        except UnicodeError:
            raise InputError("--layout: not valid UTF-8") from None
        if has_control(pattern):
            raise InputError("--layout: control or invisible format character")
        text = pattern.strip().replace("\\", "/")
        parts = text.split("/")
        if text.startswith("/") or DRIVE.match(text) or ".." in parts:
            raise InputError("--layout: not a relative folder")
        parts = [part for part in parts if part not in ("", ".")]
        self.text = "/".join(parts) or "."
        self.fields = []
        expressions = []
        for part in parts:
            pieces, position, after_placeholder = [], 0, False
            for match in PLACEHOLDER.finditer(part):
                literal = part[position:match.start()]
                self._literal(literal, pieces)
                name = match.group(1)
                if name not in FIELD_PATTERNS:
                    raise InputError(f"--layout: unknown placeholder {shown_name('{' + name + '}')}")
                if name in self.fields:
                    raise InputError(f"--layout: placeholder {{{name}}} used twice")
                if after_placeholder and not literal:
                    raise InputError("--layout: two placeholders with nothing between them")
                pieces.append(FIELD_PATTERNS[name])
                self.fields.append(name)
                after_placeholder = True
                position = match.end()
            self._literal(part[position:], pieces)
            expressions.append("".join(pieces))
        self.regex = re.compile("/".join(expressions))

    @staticmethod
    def _literal(text, pieces):
        if "{" in text or "}" in text:
            raise InputError("--layout: unmatched brace")
        pieces.append(re.escape(text))

    def read(self, folder):
        """Return {field: value} for a folder that fits the pattern (session and shot as numbers), else None."""
        match = self.regex.fullmatch(folder)
        if not match:
            return None
        values = dict(zip(self.fields, match.groups()))
        for field in ("session", "shot"):
            if field in values:
                values[field] = int(values[field])
        return values


def validate_files(rows, file_name, issues):
    """Report INVALID_VALUE issues; return the valid rows as (line, values) with the path normalised."""
    valid = []
    for line, row in rows:
        problems = []
        if row[None]:
            problems.append(("*", None, "extra_fields"))
        values = dict((column, row[column]) for column in FILE_COLUMNS)
        for column in FILE_COLUMNS:
            value = row[column]
            reason = None
            if value == "" and column not in ("rgb_frames", "depth_frames"):
                reason = "empty"
            elif column in ("path", "subject_id") and has_control(value):
                reason = "control_character"
            elif column == "path":
                values["path"], reason = normalise_path(value)
            elif column in ("session", "shot") and not POSITIVE_INT.fullmatch(value):
                reason = "not_positive_integer"
            elif column.endswith("_frames") and value not in ("", "0") and not POSITIVE_INT.fullmatch(value):
                reason = "not_frame_count"
            elif column in ("session", "shot", "rgb_frames", "depth_frames") and len(value) > MAX_DIGITS:
                reason = TOO_LONG
            elif column == "sha256" and not SHA256.fullmatch(value):
                reason = "not_sha256"
            if reason:
                problems.append((column, value, reason))
        for column, value, reason in problems:
            shown = "" if value is None else f" value={value!r}"
            issues.append(("INVALID_VALUE", f"file={file_name} line={line} column={column}{shown} reason={reason}"))
        if not problems:
            for column in ("session", "shot"):
                values[column] = int(values[column])
            for _, column in STREAMS:
                values[column] = int(values[column] or 0)
            valid.append((line, values))
    return valid


def check_file(entry, subjects, sessions, shots, frames, layout=None):
    """Return the problems of one file, in code order (name, folder, grid, streams)."""
    path = entry["path"]
    found = []
    match = NAME.fullmatch(posixpath.basename(path))
    named = folder = None
    if not match:
        found.append(("BAD_NAME", f"path={path}"))
    else:
        named = {"subject": match.group(1), "session": int(match.group(2)), "shot": int(match.group(3))}
    if layout is not None:
        directory = posixpath.dirname(path)
        folder = layout.read(directory)
        if folder is None:
            found.append(("BAD_FOLDER", f"path={path} folder={folder_label(directory)}"))
    sources = [(source, values["session"]) for source, values in (("name", named), ("folder", folder))
               if values is not None and "session" in values]
    if any(value != entry["session"] for _, value in sources):
        wrong = [source for source, value in sources if value != entry["session"]]
        shown = " ".join(f"{source}={value}" for source, value in sources)
        found.append(("WRONG_SESSION", f"path={path} source={'both' if len(wrong) == 2 else wrong[0]} {shown} "
                                       f"inventory={entry['session']}"))
    for code, values, source in (("NAME_MISMATCH", named, "name"), ("FOLDER_MISMATCH", folder, "folder")):
        for field, inventory in (("subject", entry["subject_id"]), ("shot", entry["shot"])):
            if values is not None and field in values and values[field] != inventory:
                found.append((code, f"path={path} field={field} {source}={values[field]} inventory={inventory}"))
    if entry["subject_id"] not in subjects:
        found.append(("UNKNOWN_SUBJECT", f"path={path} subject={entry['subject_id']}"))
    for field, limit in (("session", sessions), ("shot", shots)):
        if entry[field] > limit:
            found.append(("OUT_OF_RANGE", f"path={path} field={field} value={entry[field]} expected=1..{limit}"))
    counts = {stream: entry[column] for stream, column in STREAMS}
    for stream, _ in STREAMS:
        if counts[stream] == 0:
            found.append(("MISSING_STREAM", f"path={path} stream={stream}"))
    present = [stream for stream, _ in STREAMS if counts[stream]]
    if len(present) == 2 and counts["rgb"] != counts["depth"]:
        found.append(("STREAM_MISMATCH", f"path={path} rgb={counts['rgb']} depth={counts['depth']}"))
    for stream in present:
        if counts[stream] != frames:
            found.append(("WRONG_FRAME_COUNT",
                          f"path={path} stream={stream} frames={counts[stream]} expected={frames}"))
    return sorted(found, key=lambda issue: CODES.index(issue[0]))


def manifest_counts(manifest_rows):
    """Per subject, the recordings of a manifest with a valid row of each modality and a single subject_id."""
    rows = validate_rows(manifest_rows, RECORDING_COLUMNS, {"modality": MODALITIES}, "", [])
    by_recording = {}
    for _, row in rows:
        entry = by_recording.setdefault(row["recording_id"], (set(), set()))
        entry[0].add(row["modality"])
        entry[1].add(row["subject_id"])
    counts = {}
    for modalities, subjects in by_recording.values():
        if modalities == set(MODALITIES) and len(subjects) == 1:
            subject = next(iter(subjects))
            counts[subject] = counts.get(subject, 0) + 1
    return counts


def check(file_rows, subjects, sessions=3, shots=5, frames=300, manifest=None, files_name="files.csv", layout=None):
    """Return (issues, summary) for an already-read inventory; issues are (code, details) in a fixed order.

    layout is a Layout or None. The work grows with the rows, the problems reported and sessions (one count per
    session), not with sessions x shots.
    """
    issues = []
    files_name = shown_name(files_name)
    valid = validate_files(file_rows, files_name, issues)
    subjects = sorted(set(subjects), key=natural_key)
    known = set(subjects)

    # One row per path: identical repeated rows count once, differing ones are all left out.
    by_path = {}
    for line, values in valid:
        by_path.setdefault(values["path"], []).append((line, values))
    files = []
    for path in sorted(by_path, key=natural_key):
        entries = by_path[path]
        if len(entries) > 1:
            same = all(values == entries[0][1] for _, values in entries[1:])
            lines = ",".join(str(line) for line, _ in entries)
            issues.append(("DUPLICATE_ROW", f"file={files_name} path={path} lines={lines} "
                                            f"same_values={'yes' if same else 'no'}"))
            if not same:
                continue
        files.append(entries[0][1])

    # Each file on its own.
    flawed = set()
    grid = {}
    outside = 0
    for entry in files:
        found = check_file(entry, known, sessions, shots, frames, layout)
        issues.extend(found)
        if any(code in FILE_CODES for code, _ in found):
            flawed.add(entry["path"])
        key = (entry["subject_id"], entry["session"], entry["shot"])
        if entry["subject_id"] in known and entry["session"] <= sessions and entry["shot"] <= shots:
            grid.setdefault(key, []).append(entry["path"])
        else:
            outside += 1

    # Without a layout: the files of one subject and session must share a folder.
    split = set()
    if layout is None:
        folders = {}
        for entry in files:
            folders.setdefault((entry["subject_id"], entry["session"]), {}).setdefault(
                posixpath.dirname(entry["path"]), []).append(entry["path"])
        for subject, session in sorted(folders, key=lambda key: (natural_key(key[0]), key[1])):
            found = folders[(subject, session)]
            if len(found) > 1:
                names = sorted((folder_label(folder) for folder in found), key=natural_key)
                issues.append(("SPLIT_SESSION", f"subject={subject} session={session} folders={','.join(names)}"))
                for paths in found.values():
                    split.update(paths)

    # The expected grid, in subject, session and shot order; only the sessions and shots that have files or are
    # reported are visited.
    with_files = {}
    for subject, session, shot in grid:
        with_files.setdefault(subject, {}).setdefault(session, set()).add(shot)
    missing_files = 0
    for subject in subjects:
        if subject not in with_files:
            issues.append(("MISSING_SUBJECT", f"subject={subject} files_missing={sessions * shots}"))
            missing_files += sessions * shots
            continue
        for session in range(1, sessions + 1):
            if session not in with_files[subject]:
                issues.append(("MISSING_SESSION", f"subject={subject} session={session} files_missing={shots}"))
                missing_files += shots
                continue
            for shot in range(1, shots + 1):
                paths = grid.get((subject, session, shot), [])
                if not paths:
                    issues.append(("MISSING_FILE", f"subject={subject} session={session} shot={shot}"))
                    missing_files += 1
                elif len(paths) > 1:
                    issues.append(("DUPLICATE_FILE", f"subject={subject} session={session} shot={shot} "
                                                     f"paths={','.join(paths)}"))

    # The same content under more than one path.
    by_content = {}
    for entry in files:
        by_content.setdefault(entry["sha256"], []).append(entry["path"])
    shared = set()
    for checksum in sorted(by_content, key=lambda value: natural_key(by_content[value][0])):
        paths = by_content[checksum]
        if len(paths) > 1:
            shared.update(paths)
            issues.append(("DUPLICATE_CONTENT", f"sha256={checksum} paths={','.join(paths)}"))

    per_subject = {}
    per_session = [0] * sessions
    for (subject, session, _), paths in grid.items():
        if len(paths) == 1 and paths[0] not in flawed and paths[0] not in split and paths[0] not in shared:
            per_subject[subject] = per_subject.get(subject, 0) + 1
            per_session[session - 1] += 1

    if manifest is not None:
        for subject in subjects:
            have, expected = per_subject.get(subject, 0), manifest.get(subject, 0)
            if have != expected:
                issues.append(("COUNT_MISMATCH", f"subject={subject} complete={have} manifest={expected}"))

    summary = {
        "files": len(by_path),
        "valid_rows": len(valid),
        "outside": outside,
        "subjects": len(subjects),
        "sessions": sessions,
        "shots": shots,
        "frames": frames,
        "layout": None if layout is None else layout.text,
        "with_file": sum(1 for paths in grid.values() if len(paths) == 1),
        "several": sum(1 for paths in grid.values() if len(paths) > 1),
        "missing": missing_files,
        "complete": sum(per_session),
        "per_session": per_session,
        "manifest": None if manifest is None else sum(manifest.get(subject, 0) for subject in subjects),
    }
    return issues, summary


def counted(number, noun):
    return f"{number} {noun}" + ("" if number == 1 else "s")


def format_report(issues, summary):
    """Return the report lines: one per problem, then the summary and the RESULT line."""
    lines = [f"{code} {details}" for code, details in issues]
    lines.append("SUMMARY")
    lines.append(f"files: {summary['files']} (valid rows {summary['valid_rows']}; "
                 f"outside the expected grid {summary['outside']})")
    expected = summary["subjects"] * summary["sessions"] * summary["shots"]
    lines.append(f"expected recordings: {expected} ({counted(summary['subjects'], 'subject')} x "
                 f"{counted(summary['sessions'], 'session')} x {counted(summary['shots'], 'shot')})")
    if summary["layout"] is None:
        lines.append("folder check: files of one subject and session share a folder (no --layout)")
    else:
        lines.append(f"folder check: --layout {summary['layout']}")
    lines.append(f"recordings with one file {summary['with_file']}, with several {summary['several']}, "
                 f"with none {summary['missing']}")
    lines.append(f"complete recordings (one file, right name, folder and session, both streams with "
                 f"{summary['frames']} frames, content not shared): {summary['complete']}")
    per_subject_session = summary["subjects"] * summary["shots"]
    lines.append("complete per session: " + ", ".join(
        f"{index} {count}/{per_subject_session}" for index, count in enumerate(summary["per_session"], 1)))
    if summary["manifest"] is None:
        lines.append("manifest: not given")
    else:
        lines.append(f"manifest: {summary['manifest']} recordings with both modalities")
    counts = {code: 0 for code in CODES}
    for code, _ in issues:
        counts[code] += 1
    found = [f"{code} {counts[code]}" for code in CODES if counts[code]]
    lines.append("problems by code: " + (", ".join(found) if found else "none"))
    lines.append("RESULT: OK" if not issues else f"RESULT: {len(issues)} problem(s)")
    return lines


def positive(text):
    """A value of --frames: a positive integer of at most MAX_DIGITS digits."""
    if not POSITIVE_INT.fullmatch(text) or len(text) > MAX_DIGITS:
        raise argparse.ArgumentTypeError(f"not a positive integer of at most {MAX_DIGITS} digits: {text!r}")
    return int(text)


def count(text):
    """A value of --sessions or --shots: an integer from 1 to MAX_COUNT."""
    if not POSITIVE_INT.fullmatch(text) or len(text) > len(str(MAX_COUNT)) or int(text) > MAX_COUNT:
        raise argparse.ArgumentTypeError(f"not an integer from 1 to {MAX_COUNT}: {text!r}")
    return int(text)


def main(argv=None):
    parser = ArgumentParser(description="Check an inventory of recording files against the expected "
                                        "subjects x sessions x shots structure.", allow_abbrev=False)
    parser.add_argument("files", help="CSV: path, subject_id, session, shot, rgb_frames, depth_frames, sha256")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--recordings", help="recordings CSV; its distinct subject_id values are the subjects")
    source.add_argument("--subjects", nargs="+", metavar="ID", help="subject identifiers")
    parser.add_argument("--layout", metavar="PATTERN",
                        help="folder of each file relative to the root of the inventory, with {subject}, {session} "
                             "and {shot}, e.g. '{subject}/session{session}'; '' or '.' for no folder")
    parser.add_argument("--sessions", type=count, default=3, help="sessions per subject, 1 to 1000 (default 3)")
    parser.add_argument("--shots", type=count, default=5,
                        help="recordings per subject and session, 1 to 1000 (default 5)")
    parser.add_argument("--frames", type=positive, default=300,
                        help="frames per stream, at most 9 digits (default 300)")
    args = parser.parse_args(argv)
    manifest = None
    try:
        layout = None if args.layout is None else Layout(args.layout)
        file_rows = read_table(args.files, FILE_COLUMNS)
        if args.recordings is not None:
            manifest = manifest_counts(read_table(args.recordings, RECORDING_COLUMNS))
            subjects = subjects_from_recordings(args.recordings)
        else:
            subjects = given_subjects(args.subjects)
        if any(has_control(subject) for subject in subjects):
            raise InputError(CONTROL_MESSAGE)
    except InputError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2
    issues, summary = check(file_rows, subjects, args.sessions, args.shots, args.frames, manifest,
                            os.path.basename(args.files), layout)
    for line in format_report(issues, summary):
        print(line)
    return 1 if issues else 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):  # characters the output encoding lacks are written as escapes
        sys.stdout.reconfigure(errors="backslashreplace")
    sys.exit(main())
