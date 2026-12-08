"""Tests for check_manifest.py on invented data (standard library only, temporary files)."""

import contextlib
import io
import os
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import check_manifest  # noqa: E402
import make_dummy  # noqa: E402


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

    def run_check(self, recordings=None, folds=None):
        rec = self.write("recordings.csv", self.recordings if recordings is None else recordings)
        fol = self.write("folds.csv", self.folds if folds is None else folds)
        return self.run_paths(rec, fol)

    def run_paths(self, rec, fol):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = check_manifest.main([rec, fol])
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
        self.assertIn("recordings: 36 (bona_fide 24, attack 12, conflicting label 0; valid rows 72)", lines)
        self.assertIn("complete recordings (both modalities, no duplicate, no mismatch): 36", lines)
        self.assertIn("subjects: 6", lines)
        self.assertIn("folds: 6", lines)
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
                         ["DUPLICATE_ROW file=recordings.csv recording=X01_s1_v2 modality=rgb lines=4,74"])

    def test_duplicate_fold_row(self):
        self.folds.append(["2", "X05", "train"])
        code, lines, _ = self.run_check()
        self.assertEqual(code, 1)
        self.assertEqual(self.problems(lines),
                         ["DUPLICATE_ROW file=folds.csv fold=2 subject=X05 group=train lines=12,38"])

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
                         ["DUPLICATE_ROW file=recordings.csv recording=X01_s1_v1 modality=rgb lines=2,74"])
        # Reversing the data rows swaps the two duplicates (lines 2 and 74): the output must not change.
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
        # X02 is dev in fold 1 and test in fold 2; break both of its attack recordings in three ways.
        attack = ("X02_s3_v1", "X02_s3_v2")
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
                self.assertEqual([line.split(" ")[0] for line in problems[:2]], [code, code])
                self.assertEqual(problems[2:], [
                    "MISSING_CLASS fold=1 group=dev missing=attack",
                    "MISSING_CLASS fold=2 group=test missing=attack",
                ])
                self.assertIn("complete recordings (both modalities, no duplicate, no mismatch): 34", lines)

    def test_summary_class_counts_with_conflicting_label(self):
        self.set_value(self.recordings, "X01_s1_v1", "depth", "label", "attack")
        _, lines, _ = self.run_check()
        self.assertIn("PAIR_MISMATCH recording=X01_s1_v1 field=label rgb='bona_fide' depth='attack'", lines)
        self.assertIn("recordings: 36 (bona_fide 23, attack 12, conflicting label 1; valid rows 72)", lines)
        self.assertIn("complete recordings (both modalities, no duplicate, no mismatch): 35", lines)

    def test_subject_in_two_groups(self):
        _, folds = make_dummy.build("two-groups")
        code, lines, _ = self.run_check(folds=folds)
        self.assertEqual(code, 1)
        self.assertEqual(self.problems(lines), ["SUBJECT_IN_TWO_GROUPS fold=1 subject=X04 groups=train,test"])

    def test_subject_unassigned(self):
        self.folds = [row for row in self.folds if row[:2] != ["3", "X06"]]
        code, lines, _ = self.run_check()
        self.assertEqual(code, 1)
        self.assertEqual(self.problems(lines), ["SUBJECT_UNASSIGNED fold=3 subject=X06"])

    def test_unknown_subject(self):
        self.folds.append(["4", "X99", "train"])
        code, lines, _ = self.run_check()
        self.assertEqual(code, 1)
        self.assertEqual(self.problems(lines), ["UNKNOWN_SUBJECT fold=4 subject=X99"])

    def test_empty_group(self):
        # Fold 5 has X05 in test and X06 in dev; moving X06 to train empties dev.
        for row in self.folds:
            if row == ["5", "X06", "dev"]:
                row[2] = "train"
        code, lines, _ = self.run_check()
        self.assertEqual(code, 1)
        self.assertEqual(self.problems(lines), ["EMPTY_GROUP fold=5 group=dev"])

    def test_empty_train_group(self):
        self.folds = [row for row in self.folds if not (row[0] == "1" and row[2] == "train")]
        self.folds.append(["1", "X03", "dev"])
        self.folds.append(["1", "X04", "dev"])
        self.folds.append(["1", "X05", "dev"])
        self.folds.append(["1", "X06", "dev"])
        code, lines, _ = self.run_check()
        self.assertEqual(self.problems(lines), ["EMPTY_GROUP fold=1 group=train"])

    def test_missing_class_in_dev_and_test(self):
        # X02 has no attack recording and X01 no bona fide recording.
        self.recordings = [r for r in self.recordings if not (r[1] == "X02" and r[3] == "attack")]
        self.recordings = [r for r in self.recordings if not (r[1] == "X01" and r[3] == "bona_fide")]
        code, lines, _ = self.run_check()
        self.assertEqual(code, 1)
        self.assertEqual(self.problems(lines), [
            "MISSING_CLASS fold=1 group=dev missing=attack",
            "MISSING_CLASS fold=1 group=test missing=bona_fide",
            "MISSING_CLASS fold=2 group=test missing=attack",
            "MISSING_CLASS fold=6 group=dev missing=bona_fide",
        ])

    def test_missing_class_not_checked_for_train(self):
        # X03 is only in train in fold 1; without attacks it must not raise MISSING_CLASS there.
        self.recordings = [r for r in self.recordings if not (r[1] == "X03" and r[3] == "attack")]
        code, lines, _ = self.run_check()
        self.assertEqual(self.problems(lines), [
            "MISSING_CLASS fold=2 group=dev missing=attack",
            "MISSING_CLASS fold=3 group=test missing=attack",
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
            "DUPLICATE_ROW file=recordings.csv recording=X01_s1_v1 modality=rgb lines=2,73",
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


class MakeDummyTest(unittest.TestCase):
    def test_build_is_deterministic_and_small(self):
        first, second = make_dummy.build("valid"), make_dummy.build("valid")
        self.assertEqual(first, second)
        recordings, folds = first
        self.assertEqual(len(recordings) - 1, 6 * 3 * 2 * 2)
        self.assertEqual(len(folds) - 1, 6 * 6)

    def test_unknown_case(self):
        with self.assertRaises(ValueError):
            make_dummy.build("other")


if __name__ == "__main__":
    unittest.main()
