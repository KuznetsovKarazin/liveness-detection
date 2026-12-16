"""Tests for check_manifest.py, make_folds.py and make_dummy.py on invented data (standard library only,
temporary files)."""

import contextlib
import csv
import io
import os
import random
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import check_manifest  # noqa: E402
import make_dummy  # noqa: E402
import make_folds  # noqa: E402

ALL_SET_CHECKS = ("fold set: one test subject per fold yes, every subject tested once yes, train/dev balanced yes, "
                  "cyclic rule yes")
BALANCE_NOT_CHECKED = ("fold set: one test subject per fold yes, every subject tested once yes, "
                       "train/dev balanced not checked, cyclic rule not checked")


def symbolic_links_can_be_created():
    """Try once to create a symbolic link in a temporary folder (not allowed everywhere, for example on Windows)."""
    try:
        with tempfile.TemporaryDirectory() as tmp:
            os.symlink(os.path.join(tmp, "target"), os.path.join(tmp, "link"))
        return True
    except (OSError, NotImplementedError, AttributeError):
        return False


SYMBOLIC_LINKS = symbolic_links_can_be_created()
DIGITS = "1" * 5000  # more digits than Python 3.11 and later convert to a number by default
# Argument values with a line break followed by the start of a report line.
FORGED = ("x\nRESULT: OK", "x\nSUMMARY of the check")


def assert_no_forged_line(testcase, script, argv, cwd, report):
    """Run script with argv in cwd and assert that no line of its output starting with RESULT: or SUMMARY is forged.

    report: True for a script that prints a report (check_manifest.py, check_structure.py). A report is printed only
    with exit code 0 or 1, and then has one SUMMARY line and one RESULT: line, its last; otherwise no line of
    standard output or standard error may start with RESULT: or SUMMARY. No traceback in any case.
    """
    result = subprocess.run([sys.executable, "-I", "-B", os.path.join(HERE, script)] + argv, cwd=cwd,
                            capture_output=True, text=True, encoding="utf-8", errors="replace")
    out, err = result.stdout.splitlines(), result.stderr.splitlines()
    testcase.assertNotIn("Traceback", result.stderr)
    testcase.assertIn(result.returncode, (0, 1, 2) if report else (0, 2), result.stderr)
    started = [line for line in out + err if line.startswith(("RESULT:", "SUMMARY"))]
    if report and result.returncode in (0, 1):
        testcase.assertEqual(err, [])
        testcase.assertTrue(out[-1].startswith("RESULT:"), out)
        testcase.assertEqual(started, ["SUMMARY", out[-1]])
    else:
        testcase.assertEqual(started, [])
    return result


class CheckManifestTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = self._tmp.name
        self.recordings, self.folds = make_dummy.build("valid")

    def tearDown(self):
        self._tmp.cleanup()

    # helpers
    def write(self, name, rows=None, text=None):
        path = os.path.join(self.tmp, name)
        if text is None:
            make_dummy.write_csv(path, rows)
        else:
            with open(path, "w", encoding="utf-8", newline="") as handle:
                handle.write(text)
        return path

    def run_check(self, recordings=None, folds=None, extra=()):
        rec = self.write("recordings.csv", self.recordings if recordings is None else recordings)
        fol = self.write("folds.csv", self.folds if folds is None else folds)
        return self.run_paths(rec, fol, extra)

    def run_paths(self, rec, fol, extra=()):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = check_manifest.main([rec, fol] + list(extra))
        return code, out.getvalue().splitlines(), err.getvalue()

    def problems(self, lines):
        return [line for line in lines if line.split(" ")[0] in check_manifest.CODES]

    def set_value(self, rows, recording_id, modality, column, value):
        header = rows[0]
        for row in rows[1:]:
            if row[0] == recording_id and row[header.index("modality")] == modality:
                row[header.index(column)] = value
                return
        raise AssertionError("row not found")

    # valid case
    def test_valid_case_has_no_problem(self):
        code, lines, err = self.run_check()
        self.assertEqual(code, 0)
        self.assertEqual(self.problems(lines), [])
        self.assertEqual(lines[-1], "RESULT: OK")
        self.assertIn("recordings: 42 (bona_fide 28, attack 14, conflicting label 0; valid rows 84)", lines)
        self.assertIn("complete recordings (both modalities, no duplicate, no mismatch): 42", lines)
        self.assertIn("subjects: 7", lines)
        self.assertIn("folds: 7", lines)
        self.assertIn(ALL_SET_CHECKS, lines)
        self.assertIn("problems by code: none", lines)
        self.assertEqual(err, "")

    # one test per problem code
    def test_missing_pair(self):
        recordings, _ = make_dummy.build("missing-pair")
        code, lines, _ = self.run_check(recordings=recordings)
        self.assertEqual(code, 1)
        self.assertEqual(self.problems(lines),
                         ["MISSING_PAIR recording=X03_s2_v1 subject=X03 present=rgb missing=depth"])
        self.assertEqual(lines[-1], "RESULT: 1 problem(s)")

    def test_missing_pair_rgb(self):
        self.recordings = [r for r in self.recordings if not (r[0] == "X05_s3_v2" and r[4] == "rgb")]
        code, lines, _ = self.run_check()
        self.assertEqual(self.problems(lines),
                         ["MISSING_PAIR recording=X05_s3_v2 subject=X05 present=depth missing=rgb"])

    def test_duplicate_recording_row(self):
        self.recordings.append(list(self.recordings[3]))
        code, lines, _ = self.run_check()
        self.assertEqual(code, 1)
        self.assertEqual(self.problems(lines),
                         ["DUPLICATE_ROW file=recordings.csv recording=X01_s1_v2 modality=rgb lines=4,86"])

    def test_duplicate_fold_row(self):
        self.folds.append(["2", "X05", "train"])
        code, lines, _ = self.run_check()
        self.assertEqual(code, 1)
        self.assertEqual(self.problems(lines),
                         ["DUPLICATE_ROW file=folds.csv fold=2 subject=X05 group=train lines=13,51"])
        # A repeated identical row does not change the assignment: the fold set checks still run.
        self.assertIn(ALL_SET_CHECKS, lines)

    def test_pair_mismatch_each_field(self):
        changes = {"subject_id": "X02", "session": "s2", "label": "attack", "n_frames": "299"}
        for field, value in changes.items():
            with self.subTest(field=field):
                recordings, _ = make_dummy.build("valid")
                self.set_value(recordings, "X01_s1_v1", "depth", field, value)
                code, lines, _ = self.run_check(recordings=recordings)
                self.assertEqual(code, 1)
                mismatch = [line for line in lines if line.startswith("PAIR_MISMATCH")]
                original = {"subject_id": "X01", "session": "s1", "label": "bona_fide", "n_frames": "300"}[field]
                self.assertEqual(mismatch, [f"PAIR_MISMATCH recording=X01_s1_v1 field={field} "
                                            f"rgb={original!r} depth={value!r}"])

    def test_pair_mismatch_reports_every_field(self):
        self.set_value(self.recordings, "X02_s3_v1", "rgb", "session", "s9")
        self.set_value(self.recordings, "X02_s3_v1", "rgb", "n_frames", "12")
        code, lines, _ = self.run_check()
        self.assertEqual(self.problems(lines), [
            "PAIR_MISMATCH recording=X02_s3_v1 field=session rgb='s9' depth='s3'",
            "PAIR_MISMATCH recording=X02_s3_v1 field=n_frames rgb='12' depth='300'",
        ])

    def test_different_duplicates_skip_pair_comparison_and_ignore_row_order(self):
        self.recordings.append(["X01_s1_v1", "X01", "s1", "bona_fide", "rgb", "299"])
        forward = self.run_check()
        backward = self.run_check(recordings=[self.recordings[0]] + self.recordings[:0:-1])
        self.assertEqual(forward[0], 1)
        self.assertEqual(self.problems(forward[1]),
                         ["DUPLICATE_ROW file=recordings.csv recording=X01_s1_v1 modality=rgb lines=2,86"])
        # Reversing the data rows swaps the two duplicates (lines 2 and 86): the output must not change.
        self.assertEqual(forward, backward)

    def test_missing_pair_with_duplicates_lists_every_subject(self):
        self.recordings = [r for r in self.recordings if not (r[0] == "X01_s1_v1" and r[4] == "depth")]
        self.recordings.append(["X01_s1_v1", "X02", "s1", "bona_fide", "rgb", "300"])
        first = self.run_check()
        second = self.run_check(recordings=[self.recordings[0]] + self.recordings[:0:-1])
        expected_pair = "MISSING_PAIR recording=X01_s1_v1 subject=X01,X02 present=rgb missing=depth"
        self.assertIn(expected_pair, first[1])
        self.assertIn(expected_pair, second[1])

    def test_missing_class_counts_complete_recordings_only(self):
        # X05, X06 and X07 are the dev group of fold 1 and the test subjects of folds 5, 6 and 7; break all of
        # their attack recordings in three ways.
        attack = tuple(f"{subject}_s3_v{video}" for subject in ("X05", "X06", "X07") for video in (1, 2))
        cases = {
            "MISSING_PAIR": lambda rows: [r for r in rows if not (r[0] in attack and r[4] == "depth")],
            "PAIR_MISMATCH": lambda rows: [r[:5] + ["299"] if r[0] in attack and r[4] == "depth" else r
                                           for r in rows],
            "DUPLICATE_ROW": lambda rows: rows + [list(r) for r in rows if r[0] in attack and r[4] == "rgb"],
        }
        for code, change in cases.items():
            with self.subTest(code=code):
                recordings, _ = make_dummy.build("valid")
                code_result, lines, _ = self.run_check(recordings=change(recordings))
                self.assertEqual(code_result, 1)
                problems = self.problems(lines)
                self.assertEqual([line.split(" ")[0] for line in problems[:6]], [code] * 6)
                self.assertEqual(problems[6:], [
                    "MISSING_CLASS fold=1 group=dev missing=attack",
                    "MISSING_CLASS fold=5 group=test missing=attack",
                    "MISSING_CLASS fold=6 group=test missing=attack",
                    "MISSING_CLASS fold=7 group=test missing=attack",
                ])
                self.assertIn("complete recordings (both modalities, no duplicate, no mismatch): 36", lines)

    def test_summary_class_counts_with_conflicting_label(self):
        self.set_value(self.recordings, "X01_s1_v1", "depth", "label", "attack")
        _, lines, _ = self.run_check()
        self.assertIn("PAIR_MISMATCH recording=X01_s1_v1 field=label rgb='bona_fide' depth='attack'", lines)
        self.assertIn("recordings: 42 (bona_fide 27, attack 14, conflicting label 1; valid rows 84)", lines)
        self.assertIn("complete recordings (both modalities, no duplicate, no mismatch): 41", lines)

    def test_subject_in_two_groups(self):
        _, folds = make_dummy.build("two-groups")
        code, lines, _ = self.run_check(folds=folds)
        self.assertEqual(code, 1)
        self.assertEqual(self.problems(lines), ["SUBJECT_IN_TWO_GROUPS fold=1 subject=X04 groups=train,test"])
        self.assertIn(BALANCE_NOT_CHECKED, lines)

    def test_subject_unassigned(self):
        self.folds = [row for row in self.folds if row[:2] != ["3", "X06"]]
        code, lines, _ = self.run_check()
        self.assertEqual(code, 1)
        self.assertEqual(self.problems(lines), ["SUBJECT_UNASSIGNED fold=3 subject=X06"])
        self.assertIn(BALANCE_NOT_CHECKED, lines)

    def test_unknown_subject(self):
        self.folds.append(["4", "X99", "train"])
        code, lines, _ = self.run_check()
        self.assertEqual(code, 1)
        self.assertEqual(self.problems(lines), ["UNKNOWN_SUBJECT fold=4 subject=X99"])
        self.assertIn(BALANCE_NOT_CHECKED, lines)

    def test_empty_group(self):
        # Fold 5 has X05 in test and X02, X03, X04 in dev; moving them to train empties dev.
        for row in self.folds:
            if row[0] == "5" and row[2] == "dev":
                row[2] = "train"
        code, lines, _ = self.run_check()
        self.assertEqual(code, 1)
        self.assertEqual(self.problems(lines), ["EMPTY_GROUP fold=5 group=dev"])
        self.assertIn(BALANCE_NOT_CHECKED, lines)

    def test_empty_train_group(self):
        # Fold 1 has X02, X03, X04 in train; they move to dev.
        self.folds = [row for row in self.folds if not (row[0] == "1" and row[2] == "train")]
        self.folds.append(["1", "X02", "dev"])
        self.folds.append(["1", "X03", "dev"])
        self.folds.append(["1", "X04", "dev"])
        code, lines, _ = self.run_check()
        self.assertEqual(self.problems(lines), ["EMPTY_GROUP fold=1 group=train"])

    def test_missing_class_in_dev_and_test(self):
        # X05, X06, X07 (dev of fold 1) have no attack recording; X01, X02, X03 (dev of fold 4) no bona fide one.
        self.recordings = [r for r in self.recordings if not (r[1] in ("X05", "X06", "X07") and r[3] == "attack")]
        self.recordings = [r for r in self.recordings
                           if not (r[1] in ("X01", "X02", "X03") and r[3] == "bona_fide")]
        code, lines, _ = self.run_check()
        self.assertEqual(code, 1)
        self.assertEqual(self.problems(lines), [
            "MISSING_CLASS fold=1 group=dev missing=attack",
            "MISSING_CLASS fold=1 group=test missing=bona_fide",
            "MISSING_CLASS fold=2 group=test missing=bona_fide",
            "MISSING_CLASS fold=3 group=test missing=bona_fide",
            "MISSING_CLASS fold=4 group=dev missing=bona_fide",
            "MISSING_CLASS fold=5 group=test missing=attack",
            "MISSING_CLASS fold=6 group=test missing=attack",
            "MISSING_CLASS fold=7 group=test missing=attack",
        ])

    def test_missing_class_not_checked_for_train(self):
        # X02, X03, X04 are the whole train group of fold 1; without attacks it must not raise MISSING_CLASS there,
        # while the dev group they form in fold 5 and their own test folds do.
        self.recordings = [r for r in self.recordings if not (r[1] in ("X02", "X03", "X04") and r[3] == "attack")]
        code, lines, _ = self.run_check()
        self.assertEqual(self.problems(lines), [
            "MISSING_CLASS fold=2 group=test missing=attack",
            "MISSING_CLASS fold=3 group=test missing=attack",
            "MISSING_CLASS fold=4 group=test missing=attack",
            "MISSING_CLASS fold=5 group=dev missing=attack",
        ])

    def test_invalid_values(self):
        self.set_value(self.recordings, "X01_s1_v1", "rgb", "label", "spoof")
        self.set_value(self.recordings, "X01_s1_v2", "rgb", "modality", "ir")
        self.set_value(self.recordings, "X01_s2_v1", "rgb", "n_frames", "0")
        self.set_value(self.recordings, "X01_s2_v2", "rgb", "n_frames", "1.5")
        self.set_value(self.recordings, "X01_s3_v1", "rgb", "session", "")
        self.folds[1][2] = "validation"
        self.folds[2][0] = ""
        code, lines, _ = self.run_check()
        self.assertEqual(code, 1)
        invalid = [line for line in lines if line.startswith("INVALID_VALUE")]
        self.assertEqual(invalid, [
            "INVALID_VALUE file=recordings.csv line=2 column=label value='spoof' reason=not_allowed",
            "INVALID_VALUE file=recordings.csv line=4 column=modality value='ir' reason=not_allowed",
            "INVALID_VALUE file=recordings.csv line=6 column=n_frames value='0' reason=not_positive_integer",
            "INVALID_VALUE file=recordings.csv line=8 column=n_frames value='1.5' reason=not_positive_integer",
            "INVALID_VALUE file=recordings.csv line=10 column=session value='' reason=empty",
            "INVALID_VALUE file=folds.csv line=2 column=group value='validation' reason=not_allowed",
            "INVALID_VALUE file=folds.csv line=3 column=fold value='' reason=empty",
        ])

    def test_invalid_values_more_rejected_forms(self):
        for value in ("-3", "+3", "3 frames", "٣", "abc"):
            with self.subTest(value=value):
                recordings, _ = make_dummy.build("valid")
                self.set_value(recordings, "X04_s1_v1", "depth", "n_frames", value)
                _, lines, _ = self.run_check(recordings=recordings)
                self.assertIn("reason=not_positive_integer", lines[0])
                self.assertTrue(lines[0].startswith("INVALID_VALUE file=recordings.csv line="))

    def test_control_character_in_an_identifier(self):
        self.set_value(self.recordings, "X01_s1_v1", "rgb", "recording_id", "X01\x1b_s1_v1")
        self.folds[1][1] = "X\u202801"
        code, lines, _ = self.run_check()
        self.assertEqual(code, 1)
        invalid = [line for line in lines if line.startswith("INVALID_VALUE")]
        self.assertEqual(invalid, [
            "INVALID_VALUE file=recordings.csv line=2 column=recording_id value='X01\\x1b_s1_v1' "
            "reason=control_character",
            "INVALID_VALUE file=folds.csv line=2 column=subject_id value='X\\u202801' reason=control_character",
        ])
        self.assertIn("MISSING_PAIR recording=X01_s1_v1 subject=X01 present=depth missing=rgb", lines)

    def test_line_break_in_an_identifier_cannot_add_a_report_line(self):
        self.set_value(self.recordings, "X02_s1_v1", "rgb", "recording_id", "X02_s1_v1\nRESULT: OK")
        code, lines, _ = self.run_check()
        self.assertEqual(code, 1)
        self.assertEqual(len([line for line in lines if line.startswith("RESULT:")]), 1)
        self.assertEqual(lines[-1], "RESULT: 2 problem(s)")

    def test_invisible_format_characters_are_rejected(self):
        self.set_value(self.recordings, "X01_s1_v1", "rgb", "recording_id", "X01_s1\u200b_v1")
        self.set_value(self.recordings, "X02_s1_v1", "depth", "label", "bona\u00ad_fide")
        self.folds[1][1] = "X\u202e10"
        self.folds[2][0] = "1\ufeff"
        code, lines, _ = self.run_check()
        self.assertEqual(code, 1)
        invalid = [line for line in lines if line.startswith("INVALID_VALUE")]
        self.assertEqual(invalid, [
            "INVALID_VALUE file=recordings.csv line=2 column=recording_id value='X01_s1\\u200b_v1' "
            "reason=control_character",
            "INVALID_VALUE file=recordings.csv line=15 column=label value='bona\\xad_fide' reason=control_character",
            "INVALID_VALUE file=folds.csv line=2 column=subject_id value='X\\u202e10' reason=control_character",
            "INVALID_VALUE file=folds.csv line=3 column=fold value='1\\ufeff' reason=control_character",
        ])

    def test_line_break_in_the_file_name_cannot_add_a_report_line(self):
        recordings = check_manifest.read_table(self.write("recordings.csv", self.recordings + [self.recordings[1]]),
                                               check_manifest.RECORDING_COLUMNS)
        self.folds[1][2] = "none"
        folds = check_manifest.read_table(self.write("folds.csv", self.folds), check_manifest.FOLD_COLUMNS)
        issues, summary = check_manifest.check(recordings, folds, "r\nRESULT: OK\nx.csv", "f\rRESULT: OK.csv")
        lines = "\n".join(check_manifest.format_report(issues, summary)).splitlines()
        self.assertEqual([line for line in lines if line.startswith("RESULT:")], [lines[-1]])
        self.assertIn("INVALID_VALUE file='f\\rRESULT: OK.csv' line=2 column=group value='none' reason=not_allowed",
                      lines)
        self.assertIn("DUPLICATE_ROW file='r\\nRESULT: OK\\nx.csv' recording=X01_s1_v1 modality=rgb lines=2,86",
                      lines)

    def test_identifiers_and_frame_counts_of_5000_digits(self):
        long_ids = {"X01_s1_v1": "X01_s1_v" + DIGITS, "X01_s1_v2": "X01_s1_v" + DIGITS + "2"}
        for row in self.recordings[1:]:
            row[0] = long_ids.get(row[0], row[0])
        for row in self.recordings[1:] + self.folds[1:]:
            row[1] = DIGITS if row[1] == "X07" else row[1]
        for row in self.folds[1:]:
            row[0] = DIGITS + row[0] if row[0] in ("6", "7") else row[0]
        code, lines, err = self.run_check()
        self.assertEqual((code, err, lines[-1]), (0, "", "RESULT: OK"))
        self.assertIn("subjects: 7", lines)
        for value, expected in (("999999999", []),
                                ("1000000000", ["reason=more_than_9_digits"]),
                                (DIGITS, ["reason=more_than_9_digits"])):
            with self.subTest(value=value[:12]):
                recordings, folds = make_dummy.build("valid")
                for modality in ("rgb", "depth"):
                    self.set_value(recordings, "X04_s1_v1", modality, "n_frames", value)
                code, lines, err = self.run_check(recordings, folds)
                self.assertEqual((code, err), (1 if expected else 0, ""))
                self.assertEqual([line.split(" ")[-1] for line in self.problems(lines)], expected * 2)

    def test_short_and_long_rows(self):
        self.recordings[1] = self.recordings[1][:4]
        self.recordings[2] = self.recordings[2] + ["extra"]
        _, lines, _ = self.run_check()
        invalid = [line for line in lines if line.startswith("INVALID_VALUE")]
        self.assertEqual(invalid, [
            "INVALID_VALUE file=recordings.csv line=2 column=modality value='' reason=empty",
            "INVALID_VALUE file=recordings.csv line=2 column=n_frames value='' reason=empty",
            "INVALID_VALUE file=recordings.csv line=3 column=* reason=extra_fields",
        ])

    def test_spaces_blank_lines_and_byte_order_mark_are_tolerated(self):
        lines = ["\ufeff recording_id , subject_id,session,label,modality,n_frames"]
        for row in self.recordings[1:]:
            lines.append(",".join(f" {value} " for value in row))
            if row[0] == "X02_s1_v1":
                lines.append("")
        rec = self.write("recordings.csv", text="\n".join(lines) + "\n")
        fol = self.write("folds.csv", self.folds)
        code, out, _ = self.run_paths(rec, fol)
        self.assertEqual(code, 0, out)
        self.assertEqual(out[-1], "RESULT: OK")

    # exit code 2
    def test_missing_file(self):
        fol = self.write("folds.csv", self.folds)
        code, lines, err = self.run_paths(os.path.join(self.tmp, "absent.csv"), fol)
        self.assertEqual(code, 2)
        self.assertEqual(lines, [])
        self.assertIn("absent.csv: cannot read", err)
        self.assertNotIn(self.tmp, err)

    def test_missing_column(self):
        recordings = [row[:5] for row in self.recordings]  # drop n_frames
        code, lines, err = self.run_check(recordings=recordings)
        self.assertEqual(code, 2)
        self.assertEqual(lines, [])
        self.assertIn("recordings.csv: missing column(s): n_frames", err)

    def test_missing_fold_column(self):
        folds = [row[:2] for row in self.folds]
        code, _, err = self.run_check(folds=folds)
        self.assertEqual(code, 2)
        self.assertIn("folds.csv: missing column(s): group", err)

    def test_duplicate_column(self):
        for name, header in (("recordings.csv", "recording_id,subject_id,session,label,modality,n_frames,label"),
                             ("folds.csv", "fold,subject_id,group,group")):
            with self.subTest(name=name):
                rec = self.write("recordings.csv", self.recordings)
                fol = self.write("folds.csv", self.folds)
                path = rec if name == "recordings.csv" else fol
                rows = self.recordings if name == "recordings.csv" else self.folds
                body = "\n".join(",".join(row + [row[-1]]) for row in rows[1:])
                self.write(name, text=header + "\n" + body + "\n")
                code, lines, err = self.run_paths(rec, fol)
                self.assertEqual(code, 2)
                self.assertEqual(lines, [])
                column = "label" if name == "recordings.csv" else "group"
                self.assertIn(f"{name}: duplicate column(s): {column}", err)

    def test_empty_file(self):
        rec = self.write("recordings.csv", text="")
        fol = self.write("folds.csv", self.folds)
        code, lines, err = self.run_paths(rec, fol)
        self.assertEqual(code, 2)
        self.assertIn("recordings.csv: empty file", err)

    def test_header_only_file(self):
        rec = self.write("recordings.csv", self.recordings)
        fol = self.write("folds.csv", text="fold,subject_id,group\n")
        code, _, err = self.run_paths(rec, fol)
        self.assertEqual(code, 2)
        self.assertIn("folds.csv: no data rows", err)

    def test_undecodable_file(self):
        rec = os.path.join(self.tmp, "recordings.csv")
        with open(rec, "wb") as handle:
            handle.write(b"recording_id,subject_id\n\xff\xfe\xfa\n")
        fol = self.write("folds.csv", self.folds)
        code, _, err = self.run_paths(rec, fol)
        self.assertEqual(code, 2)
        self.assertIn("recordings.csv: cannot read: UnicodeDecodeError", err)

    # several defects, determinism, independence from the working directory
    def test_all_defects_reported(self):
        recordings, _ = make_dummy.build("missing-pair")
        _, folds = make_dummy.build("two-groups")
        recordings.append(list(recordings[1]))
        self.set_value(recordings, "X06_s1_v1", "depth", "n_frames", "301")
        recordings[5][3] = "real"
        folds.append(["6", "X77", "dev"])
        code, lines, _ = self.run_check(recordings=recordings, folds=folds)
        self.assertEqual(code, 1)
        self.assertEqual(self.problems(lines), [
            "INVALID_VALUE file=recordings.csv line=6 column=label value='real' reason=not_allowed",
            "DUPLICATE_ROW file=recordings.csv recording=X01_s1_v1 modality=rgb lines=2,85",
            "MISSING_PAIR recording=X01_s2_v1 subject=X01 present=depth missing=rgb",
            "MISSING_PAIR recording=X03_s2_v1 subject=X03 present=rgb missing=depth",
            "PAIR_MISMATCH recording=X06_s1_v1 field=n_frames rgb='300' depth='301'",
            "SUBJECT_IN_TWO_GROUPS fold=1 subject=X04 groups=train,test",
            "UNKNOWN_SUBJECT fold=6 subject=X77",
        ])
        self.assertEqual(lines[-1], "RESULT: 7 problem(s)")
        self.assertIn("problems by code: INVALID_VALUE 1, DUPLICATE_ROW 1, MISSING_PAIR 2, PAIR_MISMATCH 1, "
                      "SUBJECT_IN_TWO_GROUPS 1, UNKNOWN_SUBJECT 1", lines)

    def test_output_is_identical_across_runs_and_row_orders(self):
        recordings, _ = make_dummy.build("missing-pair")
        _, folds = make_dummy.build("two-groups")
        folds.append(["10", "X88", "train"])
        folds.append(["2", "X99", "dev"])
        self.set_value(recordings, "X01_s1_v2", "depth", "n_frames", "301")
        first = self.run_check(recordings=recordings, folds=folds)
        second = self.run_check(recordings=recordings, folds=folds)
        self.assertEqual(first, second)
        shuffled = self.run_check(recordings=[recordings[0]] + recordings[:0:-1], folds=[folds[0]] + folds[:0:-1])
        self.assertEqual(self.problems(first[1]), self.problems(shuffled[1]))
        self.assertEqual(first[1][-6:], shuffled[1][-6:])
        # natural order of fold identifiers: 1, 2, ..., 10 (not 1, 10, 2)
        self.assertEqual(self.problems(first[1]), [
            "PAIR_MISMATCH recording=X01_s1_v2 field=n_frames rgb='300' depth='301'",
            "MISSING_PAIR recording=X03_s2_v1 subject=X03 present=rgb missing=depth",
            "SUBJECT_IN_TWO_GROUPS fold=1 subject=X04 groups=train,test",
            "UNKNOWN_SUBJECT fold=2 subject=X99",
            "SUBJECT_UNASSIGNED fold=10 subject=X01",
            "SUBJECT_UNASSIGNED fold=10 subject=X02",
            "SUBJECT_UNASSIGNED fold=10 subject=X03",
            "SUBJECT_UNASSIGNED fold=10 subject=X04",
            "SUBJECT_UNASSIGNED fold=10 subject=X05",
            "SUBJECT_UNASSIGNED fold=10 subject=X06",
            "SUBJECT_UNASSIGNED fold=10 subject=X07",
            "UNKNOWN_SUBJECT fold=10 subject=X88",
            "EMPTY_GROUP fold=10 group=dev",
            "EMPTY_GROUP fold=10 group=test",
        ])

    def test_command_line_from_another_directory(self):
        out_dir = os.path.join(self.tmp, "out")
        env = {key: value for key, value in os.environ.items() if not key.startswith("PYTHON")}
        env["LC_ALL"] = "C"
        make = subprocess.run([sys.executable, "-I", "-B", os.path.join(HERE, "make_dummy.py"), "out",
                               "--case", "two-groups"], cwd=self.tmp, env=env, capture_output=True, text=True)
        self.assertEqual(make.returncode, 0, make.stderr)
        result = subprocess.run([sys.executable, "-I", "-B", os.path.join(HERE, "check_manifest.py"),
                                 os.path.join("out", "recordings.csv"), os.path.join("out", "folds.csv")],
                                cwd=self.tmp, env=env, capture_output=True, text=True)
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("SUBJECT_IN_TWO_GROUPS fold=1 subject=X04 groups=train,test", result.stdout.splitlines())
        self.assertTrue(os.path.isfile(os.path.join(out_dir, "folds.csv")))

    # the fold set as a whole (leave one subject out)
    def test_missing_fold(self):
        _, folds = make_dummy.build("missing-fold")
        code, lines, _ = self.run_check(folds=folds)
        self.assertEqual(code, 1)
        self.assertEqual(self.problems(lines), ["SUBJECT_NEVER_TESTED subject=X03"])
        self.assertIn("folds: 6", lines)
        self.assertIn("fold set: one test subject per fold yes, every subject tested once no, "
                      "train/dev balanced not checked, cyclic rule not checked", lines)
        self.assertEqual(lines[-1], "RESULT: 1 problem(s)")

    def test_missing_fold_any_fold(self):
        for index, subject in enumerate(make_dummy.SUBJECTS, start=1):
            with self.subTest(fold=index):
                folds = [row for row in self.folds if row[0] != str(index)]
                code, lines, _ = self.run_check(folds=folds)
                self.assertEqual(code, 1)
                self.assertEqual(self.problems(lines), [f"SUBJECT_NEVER_TESTED subject={subject}"])

    def test_duplicate_fold_with_another_number(self):
        _, folds = make_dummy.build("duplicate-fold")
        code, lines, _ = self.run_check(folds=folds)
        self.assertEqual(code, 1)
        self.assertEqual(self.problems(lines),
                         ["SUBJECT_TESTED_MORE_THAN_ONCE subject=X03 folds=3,8 same_assignment=yes"])
        self.assertIn("folds: 8", lines)
        self.assertIn("fold set: one test subject per fold yes, every subject tested once no, "
                      "train/dev balanced not checked, cyclic rule not checked", lines)

    def test_duplicate_fold_any_number(self):
        for number, expected in (("9", "3,9"), ("10", "3,10"), ("0", "0,3"), ("copy", "3,copy")):
            with self.subTest(number=number):
                folds = self.folds + [[number] + row[1:] for row in self.folds[1:] if row[0] == "3"]
                code, lines, _ = self.run_check(folds=folds)
                self.assertEqual(code, 1)
                self.assertEqual(self.problems(lines), [
                    f"SUBJECT_TESTED_MORE_THAN_ONCE subject=X03 folds={expected} same_assignment=yes"])

    def test_same_test_subject_with_another_assignment(self):
        swap = {"train": "dev", "dev": "train", "test": "test"}
        self.folds += [["8", row[1], swap[row[2]]] for row in self.folds[1:] if row[0] == "3"]
        code, lines, _ = self.run_check()
        self.assertEqual(code, 1)
        self.assertEqual(self.problems(lines),
                         ["SUBJECT_TESTED_MORE_THAN_ONCE subject=X03 folds=3,8 same_assignment=no"])

    def test_missing_and_duplicate_fold_together(self):
        # Fold 3 is removed and fold 4 is copied with the number 3: still 7 folds, but not a complete set.
        self.folds = [row for row in self.folds if row[0] != "3"]
        self.folds += [["3"] + row[1:] for row in self.folds[1:] if row[0] == "4"]
        code, lines, _ = self.run_check()
        self.assertEqual(code, 1)
        self.assertIn("folds: 7", lines)
        self.assertEqual(self.problems(lines), [
            "SUBJECT_NEVER_TESTED subject=X03",
            "SUBJECT_TESTED_MORE_THAN_ONCE subject=X04 folds=3,4 same_assignment=yes",
        ])

    def test_fold_with_two_test_subjects(self):
        for row in self.folds:
            if row == ["1", "X02", "train"]:
                row[2] = "test"
        code, lines, _ = self.run_check()
        self.assertEqual(code, 1)
        self.assertEqual(self.problems(lines), [
            "SEVERAL_TEST_SUBJECTS fold=1 subjects=X01,X02",
            "SUBJECT_TESTED_MORE_THAN_ONCE subject=X02 folds=1,2 same_assignment=no",
        ])
        self.assertIn("fold set: one test subject per fold no, every subject tested once no, "
                      "train/dev balanced not checked, cyclic rule not checked", lines)

    def test_folds_with_one_subject_more_than_the_manifest(self):
        # Folds made for X01-X09 while the manifest has X01-X07: X08 and X09 are unknown in every fold, and the
        # test groups of folds 8 and 9 have no recording; the balance checks are not run.
        folds = [list(make_folds.FOLD_HEADER)] + make_folds.cyclic_folds(make_dummy.SUBJECTS + ("X08", "X09"))
        code, lines, _ = self.run_check(folds=folds)
        self.assertEqual(code, 1)
        expected = []
        for fold in range(1, 10):
            expected += [f"UNKNOWN_SUBJECT fold={fold} subject={subject}" for subject in ("X08", "X09")]
            if fold >= 8:
                expected += [f"MISSING_CLASS fold={fold} group=test missing={label}"
                             for label in check_manifest.LABELS]
        self.assertEqual(self.problems(lines), expected)
        # folds 8 and 9 test only an unknown subject
        self.assertIn("fold set: one test subject per fold no, every subject tested once yes, "
                      "train/dev balanced not checked, cyclic rule not checked", lines)

    def test_renumbered_and_non_numeric_folds_are_valid(self):
        renamings = {
            "shifted": {str(k): str(k + 10) for k in range(1, 8)},
            "letters": {str(k): "abcdefg"[k - 1] for k in range(1, 8)},
            "permuted": {str(k): str(8 - k) for k in range(1, 8)},
        }
        for name, mapping in renamings.items():
            with self.subTest(renaming=name):
                folds = [self.folds[0]] + [[mapping[row[0]]] + row[1:] for row in self.folds[1:]]
                code, lines, _ = self.run_check(folds=folds)
                self.assertEqual(code, 0, lines)
                self.assertIn(ALL_SET_CHECKS, lines)

    def test_two_folds_swapping_numbers_is_valid(self):
        swap = {"2": "5", "5": "2"}
        folds = [self.folds[0]] + [[swap.get(row[0], row[0])] + row[1:] for row in self.folds[1:]]
        self.assertNotEqual(folds, self.folds)
        code, lines, _ = self.run_check(folds=folds)
        self.assertEqual(code, 0, lines)
        self.assertEqual(lines[-1], "RESULT: OK")

    def test_report_does_not_depend_on_the_row_order(self):
        for case in make_dummy.CASES:
            with self.subTest(case=case):
                recordings, folds = make_dummy.build(case)
                reference = self.run_check(recordings=recordings, folds=folds)
                shuffled_folds = [folds[0]] + random.Random(case).sample(folds[1:], len(folds) - 1)
                reversed_folds = [folds[0]] + folds[:0:-1]
                for other in (shuffled_folds, reversed_folds):
                    self.assertEqual(self.run_check(recordings=recordings, folds=other), reference)

    def test_train_and_dev_swapped_in_one_fold(self):
        # The set stays complete (one test subject per fold, each tested once) but is no longer balanced.
        swap = {"train": "dev", "dev": "train", "test": "test"}
        self.folds = [self.folds[0]] + [[row[0], row[1], swap[row[2]] if row[0] == "1" else row[2]]
                                        for row in self.folds[1:]]
        code, lines, _ = self.run_check()
        self.assertEqual(code, 1)
        self.assertEqual(self.problems(lines), [
            "UNBALANCED_ROLES subject=X02 train=2 dev=4",
            "UNBALANCED_ROLES subject=X03 train=2 dev=4",
            "UNBALANCED_ROLES subject=X04 train=2 dev=4",
            "UNBALANCED_ROLES subject=X05 train=4 dev=2",
            "UNBALANCED_ROLES subject=X06 train=4 dev=2",
            "UNBALANCED_ROLES subject=X07 train=4 dev=2",
        ])
        self.assertIn("fold set: one test subject per fold yes, every subject tested once yes, "
                      "train/dev balanced no, cyclic rule not checked", lines)

    def test_first_last_rule_is_unbalanced(self):
        _, folds = make_dummy.build("first-last")
        code, lines, _ = self.run_check(folds=folds)
        self.assertEqual(code, 1)
        self.assertEqual(self.problems(lines), [
            "UNBALANCED_ROLES subject=X01 train=6 dev=0",
            "UNBALANCED_ROLES subject=X02 train=6 dev=0",
            "UNBALANCED_ROLES subject=X03 train=6 dev=0",
            "UNBALANCED_ROLES subject=X05 train=0 dev=6",
            "UNBALANCED_ROLES subject=X06 train=0 dev=6",
            "UNBALANCED_ROLES subject=X07 train=0 dev=6",
        ])
        # every fold has 3 and 3 subjects: the group sizes alone would not show the defect
        self.assertFalse([line for line in lines if line.startswith("UNEQUAL_GROUPS")])

    def test_seventeen_subjects_cyclic_valid_and_first_last_unbalanced(self):
        subjects = tuple(f"X{index:02d}" for index in range(1, 18))
        recordings = [self.recordings[0]]
        for subject in subjects:
            for session, label in (("s1", "bona_fide"), ("s3", "attack")):
                for modality in ("rgb", "depth"):
                    recordings.append([f"{subject}_{session}_v1", subject, session, label, modality, "300"])
        header = [list(make_folds.FOLD_HEADER)]
        code, lines, _ = self.run_check(recordings=recordings, folds=header + make_folds.cyclic_folds(subjects))
        self.assertEqual(code, 0, lines)
        self.assertIn("folds: 17", lines)
        self.assertIn(ALL_SET_CHECKS, lines)
        code, lines, _ = self.run_check(recordings=recordings, folds=header + make_dummy.first_last_folds(subjects))
        self.assertEqual(code, 1)
        expected = [f"UNBALANCED_ROLES subject={subject} train=16 dev=0" for subject in subjects[:8]]
        expected += [f"UNBALANCED_ROLES subject={subject} train=0 dev=16" for subject in subjects[9:]]
        self.assertEqual(self.problems(lines), expected)  # X09 is 8 and 8: not reported

    def test_even_number_of_subjects_is_never_balanced(self):
        # Six subjects: a complete set (fold k tests subject k, the next two are dev, the other three train)
        # leaves every subject 5 times out of test and 5 subjects out of test in every fold, so neither the
        # subject counts nor the group sizes can be equal.
        subjects = make_dummy.SUBJECTS[:6]
        recordings = [row for row in self.recordings if row[0] == "recording_id" or row[1] in subjects]
        folds = [list(make_folds.FOLD_HEADER)]
        for index, test_subject in enumerate(subjects):
            dev = {subjects[(index + step) % 6] for step in (1, 2)}
            for subject in subjects:
                group = "test" if subject == test_subject else "dev" if subject in dev else "train"
                folds.append([str(index + 1), subject, group])
        code, lines, _ = self.run_check(recordings=recordings, folds=folds)
        self.assertEqual(code, 1)
        self.assertEqual(self.problems(lines),
                         [f"UNBALANCED_ROLES subject={subject} train=3 dev=2" for subject in subjects]
                         + [f"UNEQUAL_GROUPS fold={fold} train=3 dev=2" for fold in range(1, 7)])

    # group sizes per fold (UNEQUAL_GROUPS)
    def seventeen(self):
        """Seventeen invented subjects with one bona fide and one attack recording each, and their cyclic folds."""
        subjects = tuple(f"X{index:02d}" for index in range(1, 18))
        folds = [list(make_folds.FOLD_HEADER)] + make_folds.cyclic_folds(subjects)
        return subjects, self.small_manifest(subjects), folds

    def small_manifest(self, subjects):
        recordings = [self.recordings[0]]
        for subject in subjects:
            for session, label in (("s1", "bona_fide"), ("s3", "attack")):
                for modality in ("rgb", "depth"):
                    recordings.append([f"{subject}_{session}_v1", subject, session, label, modality, "300"])
        return recordings

    @staticmethod
    def move(folds, fold, subject, group):
        for row in folds:
            if row[0] == fold and row[1] == subject:
                row[2] = group
                return
        raise AssertionError("row not found")

    def test_unequal_groups_with_compensated_moves(self):
        # X02 goes from train to dev in fold 1 and from dev to train in fold 3: every subject stays 8 and 8,
        # but fold 1 has 7 and 9 subjects and fold 3 has 9 and 7.
        _, recordings, folds = self.seventeen()
        self.move(folds, "1", "X02", "dev")
        self.move(folds, "3", "X02", "train")
        code, lines, _ = self.run_check(recordings=recordings, folds=folds)
        self.assertEqual(code, 1)
        self.assertEqual(self.problems(lines), [
            "UNEQUAL_GROUPS fold=1 train=7 dev=9",
            "UNEQUAL_GROUPS fold=3 train=9 dev=7",
        ])
        self.assertIn("fold set: one test subject per fold yes, every subject tested once yes, "
                      "train/dev balanced no, cyclic rule not checked", lines)

    def test_unequal_groups_extreme(self):
        # Fold 1 keeps only X02 in train (1 and 15); each of X03-X09 is moved back to train in fold j + 1,
        # where it is the last dev subject: every subject stays 8 and 8.
        _, recordings, folds = self.seventeen()
        for index in range(3, 10):
            self.move(folds, "1", f"X{index:02d}", "dev")
            self.move(folds, str(index + 1), f"X{index:02d}", "train")
        code, lines, _ = self.run_check(recordings=recordings, folds=folds)
        self.assertEqual(code, 1)
        self.assertEqual(self.problems(lines), ["UNEQUAL_GROUPS fold=1 train=1 dev=15"]
                         + [f"UNEQUAL_GROUPS fold={fold} train=9 dev=7" for fold in range(4, 11)])

    def test_train_and_dev_swapped_in_every_fold(self):
        # The mirror rule (the subjects that precede subject k are train) is balanced, but not the cyclic rule:
        # every fold is reported, and it passes only with --rule any.
        swap = {"train": "dev", "dev": "train", "test": "test"}
        folds = [self.folds[0]] + [[row[0], row[1], swap[row[2]]] for row in self.folds[1:]]
        code, lines, _ = self.run_check(folds=folds)
        self.assertEqual(code, 1)
        subjects = make_dummy.SUBJECTS
        self.assertEqual(self.problems(lines), [
            f"NOT_CYCLIC fold={index + 1} misplaced={','.join(s for s in subjects if s != subject)}"
            for index, subject in enumerate(subjects)])
        self.assertIn("fold set: one test subject per fold yes, every subject tested once yes, "
                      "train/dev balanced yes, cyclic rule no", lines)
        code, lines, _ = self.run_check(folds=folds, extra=["--rule", "any"])
        self.assertEqual(code, 0, lines)
        self.assertEqual(lines[-1], "RESULT: OK")

    # the fold set checks together with fold-by-fold problems: the missing or repeated fold is still named
    def test_missing_fold_and_unknown_subject(self):
        self.folds = [row for row in self.folds if row[0] != "3"] + [["5", "X99", "train"]]
        code, lines, _ = self.run_check()
        self.assertEqual(code, 1)
        self.assertEqual(self.problems(lines), [
            "UNKNOWN_SUBJECT fold=5 subject=X99",
            "SUBJECT_NEVER_TESTED subject=X03",
        ])
        self.assertIn("fold set: one test subject per fold yes, every subject tested once no, "
                      "train/dev balanced not checked, cyclic rule not checked", lines)

    def test_missing_fold_and_misspelt_identifier(self):
        self.folds = [row for row in self.folds if row[0] != "3"]
        for row in self.folds:
            if row == ["5", "X02", "dev"]:
                row[1] = "x02"
        code, lines, _ = self.run_check()
        self.assertEqual(code, 1)
        self.assertEqual(self.problems(lines), [
            "SUBJECT_UNASSIGNED fold=5 subject=X02",
            "UNKNOWN_SUBJECT fold=5 subject=x02",
            "SUBJECT_NEVER_TESTED subject=X03",
        ])

    def test_missing_fold_and_invalid_group(self):
        self.folds = [row for row in self.folds if row[0] != "3"]
        line = self.folds.index(["5", "X06", "train"]) + 1
        self.folds[line - 1] = ["5", "X06", "Train"]
        code, lines, _ = self.run_check()
        self.assertEqual(code, 1)
        self.assertEqual(self.problems(lines), [
            f"INVALID_VALUE file=folds.csv line={line} column=group value='Train' reason=not_allowed",
            "SUBJECT_UNASSIGNED fold=5 subject=X06",
            "SUBJECT_NEVER_TESTED subject=X03",
        ])

    def test_duplicate_fold_and_row_removed_in_another_fold(self):
        _, folds = make_dummy.build("duplicate-fold")
        folds.remove(["7", "X02", "train"])
        code, lines, _ = self.run_check(folds=folds)
        self.assertEqual(code, 1)
        self.assertEqual(self.problems(lines), [
            "SUBJECT_UNASSIGNED fold=7 subject=X02",
            "SUBJECT_TESTED_MORE_THAN_ONCE subject=X03 folds=3,8 same_assignment=yes",
        ])

    def test_missing_fold_and_subject_in_two_groups(self):
        _, folds = make_dummy.build("two-groups")
        folds = [row for row in folds if row[0] != "3"]
        code, lines, _ = self.run_check(folds=folds)
        self.assertEqual(code, 1)
        self.assertEqual(self.problems(lines), [
            "SUBJECT_IN_TWO_GROUPS fold=1 subject=X04 groups=train,test",
            "SUBJECT_NEVER_TESTED subject=X03",
        ])

    def test_missing_fold_and_two_test_subjects(self):
        self.folds = [row for row in self.folds if row[0] != "3"]
        self.move(self.folds, "1", "X02", "test")
        code, lines, _ = self.run_check()
        self.assertEqual(code, 1)
        self.assertEqual(self.problems(lines), [
            "SEVERAL_TEST_SUBJECTS fold=1 subjects=X01,X02",
            "SUBJECT_TESTED_MORE_THAN_ONCE subject=X02 folds=1,2 same_assignment=no",
            "SUBJECT_NEVER_TESTED subject=X03",
        ])

    # fold labels and identifiers
    def test_fold_label_with_spaces_is_the_same_fold(self):
        fold_3 = [row for row in self.folds[1:] if row[0] == "3"]
        first = self.folds.index(fold_3[0]) + 1
        self.folds += [[" 3 "] + row[1:] for row in fold_3]
        code, lines, _ = self.run_check()
        self.assertEqual(code, 1)
        self.assertEqual(self.problems(lines), [
            f"DUPLICATE_ROW file=folds.csv fold=3 subject={row[1]} group={row[2]} lines={first + index},{51 + index}"
            for index, row in enumerate(fold_3)])
        self.assertIn(ALL_SET_CHECKS, lines)

    def test_fold_label_with_leading_zero_is_another_fold(self):
        renamed = [self.folds[0]] + [["03" if row[0] == "3" else row[0]] + row[1:] for row in self.folds[1:]]
        code, lines, _ = self.run_check(folds=renamed)
        self.assertEqual(code, 0, lines)
        self.folds += [["03"] + row[1:] for row in self.folds[1:] if row[0] == "3"]
        code, lines, _ = self.run_check()
        self.assertEqual(code, 1)
        self.assertEqual(self.problems(lines),
                         ["SUBJECT_TESTED_MORE_THAN_ONCE subject=X03 folds=03,3 same_assignment=yes"])

    def test_natural_key_breaks_ties_by_text_and_ignores_non_ascii_digits(self):
        key = check_manifest.natural_key
        self.assertNotEqual(key("S1"), key("S01"))
        self.assertEqual(sorted(["S1", "S01", "S10", "S2"], key=key), ["S01", "S1", "S2", "S10"])
        self.assertEqual(sorted(["S10", "S2", "S01", "S1"], key=key), ["S01", "S1", "S2", "S10"])
        self.assertEqual(sorted(["X1²", "X10", "X2"], key=key), ["X1²", "X2", "X10"])

    def test_identifiers_with_the_same_numbers_give_the_same_report_in_any_order(self):
        subjects = ("S1", "S01", "S2", "S3", "S4")
        recordings = self.small_manifest(subjects)
        folds = [list(make_folds.FOLD_HEADER)] + make_folds.cyclic_folds(subjects)
        folds = [row for row in folds if row[1] not in ("S1", "S01") or row[2] == "test"]
        first = self.run_check(recordings=recordings, folds=folds)
        second = self.run_check(recordings=[recordings[0]] + recordings[:0:-1], folds=[folds[0]] + folds[:0:-1])
        self.assertEqual(first, second)
        unassigned = [line for line in first[1] if line.startswith("SUBJECT_UNASSIGNED fold=1 ")]
        self.assertEqual(unassigned, ["SUBJECT_UNASSIGNED fold=1 subject=S1"])  # fold 1 tests S01
        # the same report under different hash seeds (a separate process for each seed)
        rec = self.write("recordings.csv", recordings)
        fol = self.write("folds.csv", folds)
        outputs = set()
        for seed in ("1", "2", "3", "4", "5", "6"):
            env = {key: value for key, value in os.environ.items() if not key.startswith("PYTHON")}
            env["PYTHONHASHSEED"] = seed
            result = subprocess.run([sys.executable, "-B", os.path.join(HERE, "check_manifest.py"), rec, fol],
                                    cwd=self.tmp, env=env, capture_output=True, text=True)
            self.assertEqual(result.returncode, 1, result.stderr)
            outputs.add(result.stdout)
        self.assertEqual(len(outputs), 1)

    def test_identifier_with_a_non_ascii_digit(self):
        # 'X1²' is an identifier like any other; '²' is not read as a number.
        subjects = ("X1²", "X2", "X3")
        recordings = self.small_manifest(subjects)
        folds = [list(make_folds.FOLD_HEADER)] + make_folds.cyclic_folds(subjects)
        code, lines, err = self.run_check(recordings=recordings, folds=folds)
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(lines[-1], "RESULT: OK")
        folds.remove(["1", "X2", "train"])
        code, lines, err = self.run_check(recordings=recordings, folds=folds)
        self.assertEqual((code, err), (1, ""))
        self.assertEqual(self.problems(lines),
                         ["SUBJECT_UNASSIGNED fold=1 subject=X2", "EMPTY_GROUP fold=1 group=train"])

    # folds without exactly one known test subject (summary line)
    def test_fold_without_a_known_test_subject(self):
        not_one = ("fold set: one test subject per fold no, every subject tested once no, "
                   "train/dev balanced not checked, cyclic rule not checked")
        cases = {
            "test subject also in dev": (
                lambda folds: folds + [["3", "X03", "dev"]],
                ["SUBJECT_IN_TWO_GROUPS fold=3 subject=X03 groups=dev,test",
                 "SUBJECT_NEVER_TESTED subject=X03"]),
            "unknown test subject": (
                lambda folds: [["3", "X99", "test"] if row == ["3", "X03", "test"] else row for row in folds],
                ["SUBJECT_UNASSIGNED fold=3 subject=X03",
                 "UNKNOWN_SUBJECT fold=3 subject=X99",
                 "MISSING_CLASS fold=3 group=test missing=bona_fide",
                 "MISSING_CLASS fold=3 group=test missing=attack",
                 "SUBJECT_NEVER_TESTED subject=X03"]),
            "test row changed to train": (
                lambda folds: [["3", "X03", "train"] if row == ["3", "X03", "test"] else row for row in folds],
                ["EMPTY_GROUP fold=3 group=test",
                 "SUBJECT_NEVER_TESTED subject=X03"]),
        }
        for name, (change, expected) in cases.items():
            with self.subTest(case=name):
                _, folds = make_dummy.build("valid")
                code, lines, _ = self.run_check(folds=change(folds))
                self.assertEqual(code, 1)
                self.assertEqual(self.problems(lines), expected)
                self.assertIn(not_one, lines)

    def test_unknown_subject_listed_among_several_test_subjects(self):
        self.folds.append(["3", "X99", "test"])
        code, lines, _ = self.run_check()
        self.assertEqual(code, 1)
        self.assertEqual(self.problems(lines), ["UNKNOWN_SUBJECT fold=3 subject=X99",
                                                "SEVERAL_TEST_SUBJECTS fold=3 subjects=X03,X99"])
        self.assertIn("fold set: one test subject per fold no, every subject tested once yes, "
                      "train/dev balanced not checked, cyclic rule not checked", lines)

    # the cyclic rule (NOT_CYCLIC, --rule)
    def test_compensated_exchange_keeps_sizes_but_is_not_cyclic(self):
        # Fold 1: X02 (train) and X10 (dev) exchange groups; fold 3: the inverse exchange. Group sizes and the counts
        # of every subject stay right, so only the rule check sees it.
        _, recordings, folds = self.seventeen()
        self.move(folds, "1", "X02", "dev")
        self.move(folds, "1", "X10", "train")
        self.move(folds, "3", "X02", "train")
        self.move(folds, "3", "X10", "dev")
        code, lines, _ = self.run_check(recordings=recordings, folds=folds)
        self.assertEqual(code, 1)
        self.assertEqual(self.problems(lines), ["NOT_CYCLIC fold=1 misplaced=X02,X10",
                                                "NOT_CYCLIC fold=3 misplaced=X02,X10"])
        self.assertIn("fold set: one test subject per fold yes, every subject tested once yes, "
                      "train/dev balanced yes, cyclic rule no", lines)
        code, lines, _ = self.run_check(recordings=recordings, folds=folds, extra=["--rule", "any"])
        self.assertEqual(code, 0, lines)
        self.assertIn("fold set: one test subject per fold yes, every subject tested once yes, "
                      "train/dev balanced yes, cyclic rule not required", lines)

    def test_rotation_by_two_is_balanced_but_not_cyclic(self):
        # Fold k: the subjects at an even distance after subject k (2, 4, ..., 16) are train, the others dev.
        subjects, recordings, _ = self.seventeen()
        folds = [list(make_folds.FOLD_HEADER)]
        for index, test_subject in enumerate(subjects):
            for subject in subjects:
                distance = (subjects.index(subject) - index) % 17
                group = "test" if distance == 0 else "train" if distance % 2 == 0 else "dev"
                folds.append([str(index + 1), subject, group])
        code, lines, _ = self.run_check(recordings=recordings, folds=folds)
        self.assertEqual(code, 1)
        expected = []
        for index in range(17):
            # cyclic train: distances 1-8; here train: even distances. They differ at 1, 3, 5, 7, 10, 12, 14, 16.
            misplaced = sorted(subjects[(index + distance) % 17] for distance in (1, 3, 5, 7, 10, 12, 14, 16))
            expected.append(f"NOT_CYCLIC fold={index + 1} misplaced={','.join(misplaced)}")
        self.assertEqual(self.problems(lines), expected)
        self.assertEqual(self.run_check(recordings=recordings, folds=folds, extra=["--rule", "any"])[0], 0)

    def test_cyclic_rule_on_another_subject_order_is_not_cyclic(self):
        subjects, recordings, _ = self.seventeen()
        order = list(subjects)
        random.Random(0).shuffle(order)
        self.assertNotEqual(order, list(subjects))
        folds = [list(make_folds.FOLD_HEADER)]
        for index, test_subject in enumerate(order):
            train = {order[(index + step) % 17] for step in range(1, 9)}
            for subject in subjects:
                group = "test" if subject == test_subject else "train" if subject in train else "dev"
                folds.append([str(index + 1), subject, group])
        code, lines, _ = self.run_check(recordings=recordings, folds=folds)
        self.assertEqual(code, 1)
        problems = self.problems(lines)
        self.assertTrue(problems)
        self.assertEqual({line.split(" ")[0] for line in problems}, {"NOT_CYCLIC"})
        self.assertEqual(self.run_check(recordings=recordings, folds=folds, extra=["--rule", "any"])[0], 0)

    def test_cyclic_table_with_renamed_folds_and_rows_in_any_order_passes(self):
        _, recordings, folds = self.seventeen()
        renamed = [folds[0]] + [[f"fold-{chr(ord('q') - int(row[0]))}"] + row[1:] for row in folds[1:]]
        renamed = [renamed[0]] + random.Random(1).sample(renamed[1:], len(renamed) - 1)
        code, lines, _ = self.run_check(recordings=recordings, folds=renamed)
        self.assertEqual(code, 0, lines)
        self.assertIn(ALL_SET_CHECKS, lines)

    def test_rule_option(self):
        code, lines, _ = self.run_check(extra=["--rule", "cyclic"])
        self.assertEqual(code, 0)
        self.assertIn(ALL_SET_CHECKS, lines)
        code, lines, _ = self.run_check(extra=["--rule", "any"])
        self.assertEqual(code, 0)
        self.assertIn("fold set: one test subject per fold yes, every subject tested once yes, "
                      "train/dev balanced yes, cyclic rule not required", lines)
        rec = self.write("recordings.csv", self.recordings)
        fol = self.write("folds.csv", self.folds)
        err = io.StringIO()
        with contextlib.redirect_stderr(err), self.assertRaises(SystemExit) as raised:
            check_manifest.main([rec, fol, "--rule", "other"])
        self.assertEqual(raised.exception.code, 2)
        self.assertIn("invalid choice: 'other'", err.getvalue())
        result = subprocess.run([sys.executable, "-I", "-B", os.path.join(HERE, "check_manifest.py"),
                                 "recordings.csv", "folds.csv", "--rule", "strict"],
                                cwd=self.tmp, capture_output=True, text=True)
        self.assertEqual((result.returncode, result.stdout), (2, ""))
        self.assertIn("usage:", result.stderr)

    def test_rule_option_is_not_abbreviated_and_the_last_value_wins(self):
        rec = self.write("recordings.csv", self.recordings)
        fol = self.write("folds.csv", self.folds)
        err = io.StringIO()
        with contextlib.redirect_stderr(err), self.assertRaises(SystemExit) as raised:
            check_manifest.main([rec, fol, "--ru", "any"])
        self.assertEqual(raised.exception.code, 2)
        self.assertIn("unrecognized arguments: --ru any", err.getvalue())
        code, lines, _ = self.run_paths(rec, fol, ["--rule=any"])
        self.assertEqual(code, 0)
        self.assertTrue(any(line.endswith("cyclic rule not required") for line in lines), lines)
        _, mirror_recordings, folds = self.seventeen()
        mirror = [folds[0]] + [row[:2] + [{"train": "dev", "dev": "train"}.get(row[2], row[2])] for row in folds[1:]]
        self.assertEqual(self.run_check(mirror_recordings, mirror, ["--rule", "any", "--rule", "cyclic"])[0], 1)
        self.assertEqual(self.run_check(mirror_recordings, mirror, ["--rule", "cyclic", "--rule", "any"])[0], 0)

    def test_numeric_identifiers_follow_natural_order(self):
        subjects = [str(index) for index in range(1, 18)]
        output = os.path.join(self.tmp, "folds17.csv")
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(make_folds.main([output, "--subjects"] + subjects), 0)
        with open(output, newline="", encoding="utf-8") as handle:
            rows = list(csv.reader(handle))

        def members(fold, group):
            return [row[1] for row in rows[1:] if row[0] == fold and row[2] == group]

        self.assertEqual(members("1", "train"), subjects[1:9])
        self.assertEqual(members("1", "dev"), subjects[9:17])
        self.assertEqual(members("17", "train"), subjects[0:8])
        self.assertEqual(members("17", "dev"), subjects[8:16])
        recordings = self.small_manifest(subjects)
        code, lines, _ = self.run_paths(self.write("recordings.csv", recordings), output)
        self.assertEqual(code, 0, lines)
        self.assertIn(ALL_SET_CHECKS, lines)
        self.assertEqual(lines[-1], "RESULT: OK")
        lexical = sorted(subjects)
        self.assertNotEqual(lexical, subjects)
        folds = [list(make_folds.FOLD_HEADER)]
        for index, test_subject in enumerate(lexical):
            train = {lexical[(index + step) % 17] for step in range(1, 9)}
            for subject in subjects:
                group = "test" if subject == test_subject else "train" if subject in train else "dev"
                folds.append([test_subject, subject, group])
        code, lines, _ = self.run_check(recordings=recordings, folds=folds)
        self.assertEqual(code, 1)
        problems = self.problems(lines)
        self.assertTrue(problems)
        self.assertEqual({line.split(" ")[0] for line in problems}, {"NOT_CYCLIC"})

    def test_rule_is_defined_once(self):
        self.assertIs(make_folds.cyclic_groups, check_manifest.cyclic_groups)
        subjects = [f"X{index:02d}" for index in range(1, 18)]
        groups = check_manifest.cyclic_groups(subjects, "X17")
        self.assertEqual(sorted(s for s, g in groups.items() if g == "train"), subjects[:8])
        self.assertEqual(sorted(s for s, g in groups.items() if g == "dev"), subjects[8:16])


class MakeDummyTest(unittest.TestCase):
    def test_build_is_deterministic_and_small(self):
        first, second = make_dummy.build("valid"), make_dummy.build("valid")
        self.assertEqual(first, second)
        recordings, folds = first
        self.assertEqual(len(recordings) - 1, 7 * 3 * 2 * 2)
        self.assertEqual(len(folds) - 1, 7 * 7)

    def test_unknown_case(self):
        with self.assertRaises(ValueError):
            make_dummy.build("other")

    def test_every_case_builds(self):
        for case in make_dummy.CASES:
            with self.subTest(case=case):
                recordings, folds = make_dummy.build(case)
                self.assertEqual(folds[0], ["fold", "subject_id", "group"])

    def test_valid_folds_come_from_make_folds(self):
        self.assertIs(make_dummy.cyclic_folds, make_folds.cyclic_folds)
        _, folds = make_dummy.build("valid")
        self.assertEqual(folds[1:], make_folds.cyclic_folds(make_dummy.SUBJECTS))

    def assert_dummy_refused(self, tmp, target, message):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = make_dummy.main([target])
        self.assertEqual((code, out.getvalue()), (2, ""))
        self.assertEqual(err.getvalue(), f"ERROR: {message}\n")
        self.assertNotIn(tmp, err.getvalue())

    @staticmethod
    def plain_file(tmp):
        plain = os.path.join(tmp, "plain")
        with open(plain, "wb") as handle:
            handle.write(b"keep\n")
        return plain

    def assert_plain_file_unchanged(self, plain):
        with open(plain, "rb") as handle:
            self.assertEqual(handle.read(), b"keep\n")

    def test_output_paths_that_cannot_be_written(self):
        with tempfile.TemporaryDirectory() as tmp:
            plain = self.plain_file(tmp)
            blocked = os.path.join(tmp, "blocked")
            os.makedirs(os.path.join(blocked, "folds.csv"))
            cases = ((plain, "plain: exists and is not a directory"),
                     (blocked, "folds.csv: exists and is not a regular file"))
            for target, message in cases:
                with self.subTest(target=os.path.basename(target)):
                    self.assert_dummy_refused(tmp, target, message)
            # nothing written anywhere: the plain file and the folder named folds.csv are as they were
            self.assert_plain_file_unchanged(plain)
            self.assertEqual(sorted(os.listdir(blocked)), ["folds.csv"])
            self.assertEqual(os.listdir(os.path.join(blocked, "folds.csv")), [])

    @unittest.skipUnless(SYMBOLIC_LINKS, "symbolic links cannot be created here")
    def test_output_file_that_is_a_symbolic_link(self):
        with tempfile.TemporaryDirectory() as tmp:
            plain = self.plain_file(tmp)
            linked = os.path.join(tmp, "linked")
            os.mkdir(linked)
            os.symlink(plain, os.path.join(linked, "recordings.csv"))
            self.assert_dummy_refused(tmp, linked, "recordings.csv: exists and is not a regular file")
            # nothing written anywhere: the plain file and the link are as they were
            self.assert_plain_file_unchanged(plain)
            self.assertEqual(sorted(os.listdir(linked)), ["recordings.csv"])
            self.assertTrue(os.path.islink(os.path.join(linked, "recordings.csv")))

    def test_rerun_replaces_the_files_with_identical_content(self):
        with tempfile.TemporaryDirectory() as tmp:
            contents = []
            for _ in range(2):
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(make_dummy.main([os.path.join(tmp, "out"), "--case", "valid"]), 0)
                with open(os.path.join(tmp, "out", "folds.csv"), "rb") as first, \
                        open(os.path.join(tmp, "out", "recordings.csv"), "rb") as second:
                    contents.append((first.read(), second.read()))
            self.assertEqual(contents[0], contents[1])
            self.assertEqual(sorted(os.listdir(os.path.join(tmp, "out"))), ["folds.csv", "recordings.csv"])

    def existing_example(self, tmp):
        """Write the valid example into tmp/out, then overwrite both files with known old content."""
        out_dir = os.path.join(tmp, "out")
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(make_dummy.main([out_dir]), 0)
        for name in ("recordings.csv", "folds.csv"):
            with open(os.path.join(out_dir, name), "wb") as handle:
                handle.write(f"old {name}\n".encode("ascii"))
        return out_dir

    def assert_old_example(self, out_dir):
        self.assertEqual(sorted(os.listdir(out_dir)), ["folds.csv", "recordings.csv"])
        for name in ("recordings.csv", "folds.csv"):
            with open(os.path.join(out_dir, name), "rb") as handle:
                self.assertEqual(handle.read(), f"old {name}\n".encode("ascii"))

    def run_dummy(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = make_dummy.main(argv)
        return code, out.getvalue(), err.getvalue()

    def test_empty_output_folder_name(self):
        self.assertEqual(self.run_dummy([""]), (2, "", "ERROR: empty output folder name\n"))

    def test_second_write_failure_changes_neither_file(self):
        original = make_dummy.write_temporary
        calls = []

        def failing_second(path, rows):
            calls.append(path)
            if len(calls) == 2:
                raise OSError("disk full")
            return original(path, rows)

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = self.existing_example(tmp)
            with mock.patch.object(make_dummy, "write_temporary", failing_second):
                code, out, err = self.run_dummy([out_dir])
            self.assertEqual((code, out, err), (2, "", "ERROR: folds.csv: cannot write: OSError\n"))
            self.assert_old_example(out_dir)

    def test_failed_rename_changes_neither_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = self.existing_example(tmp)
            with mock.patch("os.replace", side_effect=OSError("busy")):
                code, out, err = self.run_dummy([out_dir])
            self.assertEqual((code, out, err), (2, "", "ERROR: recordings.csv: cannot write: OSError\n"))
            self.assert_old_example(out_dir)


class MakeFoldsTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = self._tmp.name

    def tearDown(self):
        self._tmp.cleanup()

    def run_main(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = make_folds.main(argv)
        return code, out.getvalue(), err.getvalue()

    def test_seventeen_subjects_give_8_8_1(self):
        subjects = [f"X{index:02d}" for index in range(1, 18)]
        rows = make_folds.cyclic_folds(subjects)
        self.assertEqual(len(rows), 17 * 17)
        per_fold, per_subject = {}, {}
        for fold, subject, group in rows:
            per_fold.setdefault(fold, []).append(group)
            per_subject.setdefault(subject, []).append(group)
        self.assertEqual(sorted(per_fold, key=int), [str(k) for k in range(1, 18)])
        for fold, groups in per_fold.items():
            self.assertEqual((groups.count("train"), groups.count("dev"), groups.count("test")), (8, 8, 1), fold)
        for subject, groups in per_subject.items():
            self.assertEqual((groups.count("train"), groups.count("dev"), groups.count("test")), (8, 8, 1), subject)
        # fold k tests subject k; the 8 that follow it on the circle are train
        fold_17 = {subject: group for fold, subject, group in rows if fold == "17"}
        self.assertEqual(fold_17["X17"], "test")
        self.assertEqual(sorted(s for s, g in fold_17.items() if g == "train"), subjects[:8])
        self.assertEqual(sorted(s for s, g in fold_17.items() if g == "dev"), subjects[8:16])

    def test_seven_subjects_wrap_around(self):
        rows = make_folds.cyclic_folds(make_dummy.SUBJECTS)
        self.assertEqual([row for row in rows if row[0] == "6"], [
            ["6", "X01", "train"], ["6", "X02", "train"], ["6", "X03", "dev"], ["6", "X04", "dev"],
            ["6", "X05", "dev"], ["6", "X06", "test"], ["6", "X07", "train"],
        ])

    def test_deterministic_natural_order_and_input_order_independent(self):
        subjects = [f"S{index}" for index in range(1, 12)]
        rows = make_folds.cyclic_folds(subjects)
        self.assertEqual(rows, make_folds.cyclic_folds(list(reversed(subjects)) + ["S3", "S10"]))
        self.assertEqual([row[1] for row in rows if row[2] == "test"], subjects)  # S2 before S10

    def test_even_or_too_few_subjects_rejected(self):
        for count in (0, 1, 2, 4, 16, 18):
            subjects = [f"X{index:02d}" for index in range(1, count + 1)]
            with self.subTest(count=count):
                with self.assertRaises(ValueError):
                    make_folds.cyclic_folds(subjects)
                if count == 0:
                    continue
                output = os.path.join(self.tmp, f"folds_{count}.csv")
                code, out, err = self.run_main([output, "--subjects"] + subjects)
                self.assertEqual(code, 2)
                self.assertEqual(out, "")
                self.assertIn(f"ERROR: {count} subject(s): the cyclic rule needs an odd number of subjects, "
                              f"at least 3", err)
                self.assertFalse(os.path.exists(output))

    def test_from_recordings_gives_the_example_folds(self):
        recordings, folds = make_dummy.build("valid")
        rec = os.path.join(self.tmp, "recordings.csv")
        output = os.path.join(self.tmp, "folds.csv")
        make_dummy.write_csv(rec, recordings)
        code, out, err = self.run_main([output, "--recordings", rec])
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(out, "wrote folds.csv: 7 subjects, 7 folds, each with 3 train, 3 dev, 1 test\n")
        expected = os.path.join(self.tmp, "expected.csv")
        make_dummy.write_csv(expected, folds)
        with open(output, encoding="utf-8", newline="") as first, \
                open(expected, encoding="utf-8", newline="") as second:
            self.assertEqual(first.read(), second.read())

    def test_from_subject_list(self):
        output = os.path.join(self.tmp, "folds.csv")
        code, out, _ = self.run_main([output, "--subjects", "X03", "X01", "X02"])
        self.assertEqual(code, 0)
        with open(output, encoding="utf-8", newline="") as handle:
            self.assertEqual(handle.read(), "fold,subject_id,group\n"
                                            "1,X01,test\n1,X02,train\n1,X03,dev\n"
                                            "2,X01,dev\n2,X02,test\n2,X03,train\n"
                                            "3,X01,train\n3,X02,dev\n3,X03,test\n")

    def test_unusable_recordings(self):
        cases = {
            "absent": None,
            "no_column": "recording_id,session\nA,s1\n",
            "empty_subject": "recording_id,subject_id\nA,X01\nB,\n",
        }
        messages = {"absent": "cannot read", "no_column": "missing column(s): subject_id",
                    "empty_subject": "line 3: empty subject_id"}
        for name, text in cases.items():
            with self.subTest(case=name):
                rec = os.path.join(self.tmp, f"{name}.csv")
                if text is not None:
                    with open(rec, "w", encoding="utf-8", newline="") as handle:
                        handle.write(text)
                output = os.path.join(self.tmp, f"out_{name}.csv")
                code, out, err = self.run_main([output, "--recordings", rec])
                self.assertEqual(code, 2)
                self.assertIn(messages[name], err)
                self.assertNotIn(self.tmp, err)
                self.assertFalse(os.path.exists(output))

    def test_command_line_from_another_directory(self):
        env = {key: value for key, value in os.environ.items() if not key.startswith("PYTHON")}
        env["LC_ALL"] = "C"
        result = subprocess.run([sys.executable, "-I", "-B", os.path.join(HERE, "make_folds.py"), "folds.csv",
                                 "--subjects", "X02", "X01", "X03", "X05", "X04"],
                                cwd=self.tmp, env=env, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, "wrote folds.csv: 5 subjects, 5 folds, each with 2 train, 2 dev, 1 test\n")
        result = subprocess.run([sys.executable, "-I", "-B", os.path.join(HERE, "make_folds.py"), "even.csv",
                                 "--subjects", "X01", "X02"], cwd=self.tmp, env=env, capture_output=True, text=True)
        self.assertEqual(result.returncode, 2)
        self.assertFalse(os.path.exists(os.path.join(self.tmp, "even.csv")))

    def test_duplicate_or_empty_subject_identifier_rejected(self):
        cases = (
            (["A", "A", "B"], "ERROR: duplicate subject identifier: A"),
            (["A", " A", "B", "C"], "ERROR: duplicate subject identifier: A"),
            (["B", "A", "B", "A", "C"], "ERROR: duplicate subject identifier: A,B"),
            (["A", " ", "B", "C"], "ERROR: empty subject identifier"),
            (["A", "", "B", "C"], "ERROR: empty subject identifier"),
        )
        for subjects, message in cases:
            with self.subTest(subjects=subjects):
                output = os.path.join(self.tmp, "folds.csv")
                code, out, err = self.run_main([output, "--subjects"] + subjects)
                self.assertEqual((code, out), (2, ""))
                self.assertEqual(err, message + "\n")
                self.assertEqual(os.listdir(self.tmp), [])

    def test_same_numbers_in_identifiers_give_one_file(self):
        outputs = set()
        for order in (["S1", "S01", "S2", "S3", "S4"], ["S4", "S3", "S2", "S01", "S1"]):
            output = os.path.join(self.tmp, "folds.csv")
            self.assertEqual(self.run_main([output, "--subjects"] + order)[0], 0)
            with open(output, encoding="utf-8", newline="") as handle:
                outputs.add(handle.read())
        env = {key: value for key, value in os.environ.items() if not key.startswith("PYTHON")}
        for seed in ("1", "2", "3", "4", "5", "6"):
            env["PYTHONHASHSEED"] = seed
            result = subprocess.run([sys.executable, "-B", os.path.join(HERE, "make_folds.py"), "seeded.csv",
                                     "--subjects", "S1", "S01", "S2", "S3", "S4"],
                                    cwd=self.tmp, env=env, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            with open(os.path.join(self.tmp, "seeded.csv"), encoding="utf-8", newline="") as handle:
                outputs.add(handle.read())
        self.assertEqual(len(outputs), 1)
        self.assertIn("1,S01,test\n", outputs.pop())

    def test_non_ascii_digit_in_an_identifier(self):
        output = os.path.join(self.tmp, "folds.csv")
        code, _, err = self.run_main([output, "--subjects", "A1²", "B", "C"])
        self.assertEqual((code, err), (0, ""))
        with open(output, encoding="utf-8", newline="") as handle:
            self.assertTrue(handle.read().startswith("fold,subject_id,group\n1,A1²,test\n"))

    def test_identifiers_of_5000_digits(self):
        output = os.path.join(self.tmp, "folds.csv")
        code, out, err = self.run_main([output, "--subjects", DIGITS + "0", "A", DIGITS])
        self.assertEqual((code, err), (0, ""))
        with open(output, encoding="utf-8", newline="") as handle:
            rows = list(csv.reader(handle))
        self.assertEqual(rows[1:4], [["1", DIGITS, "test"], ["1", DIGITS + "0", "train"], ["1", "A", "dev"]])
        source = os.path.join(self.tmp, "recordings.csv")
        make_dummy.write_csv(source, [list(check_manifest.RECORDING_COLUMNS)] + [
            [f"R{subject}", subject, "s1", "bona_fide", "rgb", DIGITS] for subject in ("B", DIGITS, "C" + DIGITS)])
        code, out, err = self.run_main([output, "--recordings", source])
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(out, "wrote folds.csv: 3 subjects, 3 folds, each with 1 train, 1 dev, 1 test\n")

    def test_subject_identifier_with_a_control_character(self):
        output = os.path.join(self.tmp, "folds.csv")
        recordings, _ = make_dummy.build("valid")
        recordings[1][1] = "X\x0701"
        source = os.path.join(self.tmp, "recordings.csv")
        make_dummy.write_csv(source, recordings)
        for argv in (["--subjects", "A", "B", "C\tD"], ["--subjects", "A", "C\tD", "C\tD"], ["--recordings", source]):
            with self.subTest(argv=argv[0]):
                code, out, err = self.run_main([output] + argv)
                self.assertEqual((code, out, err),
                                 (2, "", "ERROR: subject identifier with a control or invisible format character\n"))
                self.assertEqual(os.listdir(self.tmp), ["recordings.csv"])

    # where the output is written
    def recordings_file(self):
        recordings, _ = make_dummy.build("valid")
        path = os.path.join(self.tmp, "recordings.csv")
        make_dummy.write_csv(path, recordings)
        with open(path, "rb") as handle:
            return path, handle.read()

    def assert_unchanged(self, path, content):
        with open(path, "rb") as handle:
            self.assertEqual(handle.read(), content)

    def assert_clean_error(self, code, out, err, message):
        self.assertEqual((code, out), (2, ""))
        self.assertIn(message, err)
        self.assertEqual(len(err.splitlines()), 1, err)
        self.assertNotIn(self.tmp, err)
        self.assertNotIn(os.path.realpath(self.tmp), err)

    def assert_same_file_refused(self, rec, content, outputs):
        before = sorted(os.listdir(self.tmp))
        for output in outputs:
            with self.subTest(output=os.path.basename(output)):
                code, out, err = self.run_main([output, "--recordings", rec])
                self.assert_clean_error(code, out, err, "the output is the same file as the input recordings.csv")
                self.assert_unchanged(rec, content)
                self.assertEqual(sorted(os.listdir(self.tmp)), before)

    def test_output_is_the_input(self):
        rec, content = self.recordings_file()
        os.link(rec, os.path.join(self.tmp, "hard.csv"))
        self.assert_same_file_refused(rec, content, (
            rec, os.path.join(self.tmp, ".", "recordings.csv"), os.path.realpath(rec),
            os.path.join(self.tmp, "hard.csv")))

    @unittest.skipUnless(SYMBOLIC_LINKS, "symbolic links cannot be created here")
    def test_output_is_a_symbolic_link_to_the_input(self):
        rec, content = self.recordings_file()
        os.symlink(rec, os.path.join(self.tmp, "link.csv"))
        self.assert_same_file_refused(rec, content, (os.path.join(self.tmp, "link.csv"),))

    def test_output_is_the_input_given_relative_to_the_working_directory(self):
        rec, content = self.recordings_file()
        result = subprocess.run([sys.executable, "-I", "-B", os.path.join(HERE, "make_folds.py"), "recordings.csv",
                                 "--recordings", rec], cwd=self.tmp, capture_output=True, text=True)
        self.assertEqual(result.returncode, 2)
        self.assertIn("same file as the input", result.stderr)
        self.assert_unchanged(rec, content)

    def folder_and_other_file(self):
        os.mkdir(os.path.join(self.tmp, "folder"))
        other = os.path.join(self.tmp, "other.csv")
        with open(other, "wb") as handle:
            handle.write(b"keep\n")
        return other

    def assert_not_a_regular_file_refused(self, rec, content, other, names):
        before = sorted(os.listdir(self.tmp))
        for name in names:
            with self.subTest(output=name):
                code, out, err = self.run_main([os.path.join(self.tmp, name), "--recordings", rec])
                self.assert_clean_error(code, out, err, f"{name}: exists and is not a regular file")
                self.assertEqual(sorted(os.listdir(self.tmp)), before)
                self.assertEqual(os.listdir(os.path.join(self.tmp, "folder")), [])
        self.assert_unchanged(other, b"keep\n")
        self.assert_unchanged(rec, content)

    def test_output_that_is_not_a_regular_file(self):
        rec, content = self.recordings_file()
        other = self.folder_and_other_file()
        self.assert_not_a_regular_file_refused(rec, content, other, ("folder",))

    @unittest.skipUnless(SYMBOLIC_LINKS, "symbolic links cannot be created here")
    def test_output_that_is_a_symbolic_link(self):
        rec, content = self.recordings_file()
        other = self.folder_and_other_file()
        os.symlink(os.path.join(self.tmp, "absent.csv"), os.path.join(self.tmp, "broken.csv"))
        os.symlink(os.path.join(self.tmp, "folder"), os.path.join(self.tmp, "to_folder.csv"))
        os.symlink(other, os.path.join(self.tmp, "to_other.csv"))
        self.assert_not_a_regular_file_refused(rec, content, other, ("broken.csv", "to_folder.csv", "to_other.csv"))

    def test_output_folder_missing(self):
        code, out, err = self.run_main([os.path.join(self.tmp, "absent", "folds.csv"), "--subjects", "A", "B", "C"])
        self.assert_clean_error(code, out, err, "folds.csv: the output folder does not exist")
        self.assertEqual(os.listdir(self.tmp), [])

    @unittest.skipIf(os.name != "posix", "folder permissions are tested on POSIX systems only")
    @unittest.skipIf(hasattr(os, "geteuid") and os.geteuid() == 0, "the superuser can write to any folder")
    def test_output_folder_not_writable(self):
        locked = os.path.join(self.tmp, "locked")
        os.mkdir(locked)
        os.chmod(locked, 0o555)
        try:
            code, out, err = self.run_main([os.path.join(locked, "folds.csv"), "--subjects", "A", "B", "C"])
            self.assert_clean_error(code, out, err, "folds.csv: the output folder is not writable")
            self.assertEqual(os.listdir(locked), [])
        finally:
            os.chmod(locked, 0o755)

    def test_validation_error_leaves_no_file(self):
        output = os.path.join(self.tmp, "folds.csv")
        with open(output, "wb") as handle:
            handle.write(b"previous\n")
        for argv in (["--subjects", "A", "B"], ["--subjects", "A", "A", "B"],
                     ["--recordings", os.path.join(self.tmp, "absent.csv")]):
            with self.subTest(argv=argv[:2]):
                code, _, _ = self.run_main([output] + argv)
                self.assertEqual(code, 2)
                self.assertEqual(os.listdir(self.tmp), ["folds.csv"])
                self.assert_unchanged(output, b"previous\n")

    def test_existing_output_is_replaced_in_full(self):
        rec, _ = self.recordings_file()
        output = os.path.join(self.tmp, "folds.csv")
        with open(output, "wb") as handle:
            handle.write(b"previous content, longer than nothing\n" * 100)
        contents = []
        for _ in range(2):
            self.assertEqual(self.run_main([output, "--recordings", rec])[0], 0)
            with open(output, "rb") as handle:
                contents.append(handle.read())
        self.assertEqual(contents[0], contents[1])
        self.assertTrue(contents[0].startswith(b"fold,subject_id,group\n1,X01,test\n"))
        self.assertEqual(sorted(os.listdir(self.tmp)), ["folds.csv", "recordings.csv"])
        self.assertFalse(os.path.islink(output))

    def test_failed_write_keeps_the_previous_file_and_no_temporary(self):
        output = os.path.join(self.tmp, "folds.csv")
        with open(output, "wb") as handle:
            handle.write(b"previous\n")

        class Unprintable:
            def __str__(self):
                raise RuntimeError("cannot be written")

        with self.assertRaises(RuntimeError):
            make_folds.write_csv(output, [["fold", "subject_id", "group"], ["1", Unprintable(), "test"]])
        self.assertEqual(os.listdir(self.tmp), ["folds.csv"])
        self.assert_unchanged(output, b"previous\n")

    def test_output_with_a_trailing_separator(self):
        for output in (os.path.join(self.tmp, "f.csv") + os.sep, os.path.join(self.tmp, "f.csv") + "/"):
            with self.subTest(output=output[-6:]):
                code, out, err = self.run_main([output, "--subjects", "A", "B", "C"])
                self.assert_clean_error(code, out, err, "ERROR: f.csv: not a file name")
                self.assertEqual(os.listdir(self.tmp), [])

    def test_failed_rename_keeps_the_previous_output(self):
        output = os.path.join(self.tmp, "folds.csv")
        with open(output, "wb") as handle:
            handle.write(b"previous\n")
        with mock.patch("os.replace", side_effect=OSError("busy")):
            code, out, err = self.run_main([output, "--subjects", "A", "B", "C"])
        self.assertEqual((code, out, err), (2, "", "ERROR: folds.csv: cannot write: OSError\n"))
        self.assertEqual(os.listdir(self.tmp), ["folds.csv"])
        self.assert_unchanged(output, b"previous\n")

    def test_subject_identifier_not_valid_utf8(self):
        output = os.path.join(self.tmp, "folds.csv")
        code, out, err = self.run_main([output, "--subjects", "A", "B", "\udcff"])
        self.assertEqual((code, out, err), (2, "", "ERROR: subject identifier not valid UTF-8\n"))
        self.assertEqual(os.listdir(self.tmp), [])
        if os.name != "posix":
            self.skipTest("byte arguments are passed only on POSIX systems")
        result = subprocess.run([os.fsencode(sys.executable), b"-I", b"-B",
                                 os.fsencode(os.path.join(HERE, "make_folds.py")), b"folds.csv",
                                 b"--subjects", b"A", b"B", b"\xff"], cwd=self.tmp, capture_output=True)
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertEqual(result.stdout, b"")
        self.assertEqual(result.stderr, b"ERROR: subject identifier not valid UTF-8\n")
        self.assertEqual(os.listdir(self.tmp), [])


class ForgedLineTest(unittest.TestCase):
    """Text from the command line is printed escaped by every script of this file: a line break in it cannot add a
    line that starts with RESULT: or SUMMARY (the real output of each script is checked)."""

    def test_line_break_in_any_argument_cannot_add_a_report_line(self):
        with tempfile.TemporaryDirectory() as tmp:
            recordings, folds = make_dummy.build("valid")
            make_dummy.write_csv(os.path.join(tmp, "recordings.csv"), recordings)
            make_dummy.write_csv(os.path.join(tmp, "folds.csv"), folds)
            tables = ["recordings.csv", "folds.csv"]
            result = assert_no_forged_line(self, "check_manifest.py", tables, tmp, True)
            self.assertEqual(result.returncode, 0)
            subjects = ["A", "B", "C"]
            for text in FORGED:
                # A file name with a line break cannot be created everywhere (not on Windows): the inputs are never
                # created (cannot read); an output is written where the system allows it, else cannot write.
                runs = (("check_manifest.py", True, [text, "folds.csv"]),
                        ("check_manifest.py", True, ["recordings.csv", text]),
                        ("check_manifest.py", True, tables + ["--rule", text]),
                        ("check_manifest.py", True, tables + ["--rule=" + text]),
                        ("check_manifest.py", True, tables + [text]),
                        ("check_manifest.py", True, tables + ["--" + text]),
                        ("make_folds.py", False, [text, "--subjects"] + subjects),
                        ("make_folds.py", False, ["out.csv", "--subjects", text, "B", "C"]),
                        ("make_folds.py", False, ["out.csv", "--subjects", text, text, "C"]),
                        ("make_folds.py", False, ["out.csv", "--recordings", text]),
                        ("make_folds.py", False, ["out.csv", "--subjects"] + subjects + ["--" + text]),
                        ("make_folds.py", False, ["out.csv", text, "--subjects"] + subjects),
                        ("make_dummy.py", False, [text]),
                        ("make_dummy.py", False, ["out", "--case", text]),
                        ("make_dummy.py", False, ["out", "--" + text]),
                        ("make_dummy.py", False, ["out", text]),
                        ("make_dummy.py", False, [os.path.join("folds.csv", text)]))
                for script, report, argv in runs:
                    with self.subTest(script=script, argv=argv):
                        assert_no_forged_line(self, script, argv, tmp, report)


if __name__ == "__main__":
    unittest.main()
