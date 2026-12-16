"""Tests for check_structure.py and make_dummy_structure.py on invented data (standard library only, temporary
files)."""

import contextlib
import io
import os
import posixpath
import re
import shlex
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import check_manifest  # noqa: E402
import check_structure  # noqa: E402
import make_dummy  # noqa: E402
import make_dummy_structure  # noqa: E402
from test_check_manifest import FORGED, SYMBOLIC_LINKS, assert_no_forged_line  # noqa: E402

SUBJECTS = list(make_dummy.SUBJECTS)
GRID = ["--shots", "2"]
LAYOUT = ["--layout", "{subject}/session{session}"]
DIGITS = "1" * 5000  # more digits than Python 3.11 and later convert to a number by default


def clean_env():
    env = {key: value for key, value in os.environ.items() if not key.startswith("PYTHON")}
    env["LC_ALL"] = "C"
    return env


class CheckStructureTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = self._tmp.name
        self.rows = make_dummy_structure.build("valid")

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

    def run_main(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = check_structure.main(argv)
        return code, out.getvalue().splitlines(), err.getvalue()

    def run_check(self, rows=None, extra=None, source=None):
        path = self.write("files.csv", self.rows if rows is None else rows)
        source = ["--subjects"] + SUBJECTS if source is None else source
        return self.run_main([path] + source + (GRID if extra is None else extra))

    @staticmethod
    def problems(lines):
        return [line for line in lines if line.split(" ")[0] in check_structure.CODES]

    def find(self, rows, name):
        return next(row for row in rows[1:] if row[0].endswith("/" + name))

    def assert_problems(self, rows, expected, extra=None, source=None):
        code, lines, err = self.run_check(rows, extra, source)
        self.assertEqual(err, "")
        self.assertEqual(self.problems(lines), expected)
        self.assertEqual(code, 1 if expected else 0)
        self.assertEqual(lines[-1], f"RESULT: {len(expected)} problem(s)" if expected else "RESULT: OK")
        return lines

    # valid case and the invented cases
    def test_valid_case_has_no_problem(self):
        code, lines, err = self.run_check()
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(lines, [
            "SUMMARY",
            "files: 42 (valid rows 42; outside the expected grid 0)",
            "expected recordings: 42 (7 subjects x 3 sessions x 2 shots)",
            "folder check: files of one subject and session share a folder (no --layout)",
            "recordings with one file 42, with several 0, with none 0",
            "complete recordings (one file, right name, folder and session, both streams with 300 frames, "
            "content not shared): 42",
            "complete per session: 1 14/14, 2 14/14, 3 14/14",
            "manifest: not given",
            "problems by code: none",
            "RESULT: OK",
        ])

    def test_every_invented_case(self):
        expected = {
            "valid": [],
            "missing-file": ["MISSING_FILE subject=X03 session=2 shot=1"],
            "duplicate-file": ["SPLIT_SESSION subject=X03 session=2 folders=X03/session2,X03/session2/old",
                               "DUPLICATE_FILE subject=X03 session=2 shot=1 "
                               "paths=X03/session2/X03_2_1.hdf5,X03/session2/old/X03_2_1.hdf5"],
            "copied-file": ["DUPLICATE_CONTENT sha256=" + make_dummy_structure.invented_checksum("X05_1_1.hdf5")
                            + " paths=X05/session1/X05_1_1.hdf5,X05/session1/X05_1_2.hdf5"],
            "wrong-session": ["WRONG_SESSION path=X04/session3/X04_2_1.hdf5 source=name name=2 inventory=3",
                              "MISSING_FILE subject=X04 session=2 shot=1",
                              "DUPLICATE_FILE subject=X04 session=3 shot=1 "
                              "paths=X04/session3/X04_2_1.hdf5,X04/session3/X04_3_1.hdf5"],
            "wrong-folder": ["SPLIT_SESSION subject=X04 session=2 folders=X04/session2,X04/session3"],
            "missing-stream": ["MISSING_STREAM path=X06/session3/X06_3_2.hdf5 stream=depth"],
            "missing-session": ["MISSING_SESSION subject=X02 session=3 files_missing=2"],
        }
        self.assertEqual(sorted(expected), sorted(make_dummy_structure.CASES))
        for case in make_dummy_structure.CASES:
            with self.subTest(case=case):
                self.assert_problems(make_dummy_structure.build(case), expected[case])

    # one test per code
    def test_invalid_values(self):
        rows = self.rows
        changes = (("X01_1_1.hdf5", 2, "03", "column=session value='03' reason=not_positive_integer"),
                   ("X01_1_2.hdf5", 3, "-1", "column=shot value='-1' reason=not_positive_integer"),
                   ("X01_2_1.hdf5", 4, "00", "column=rgb_frames value='00' reason=not_frame_count"),
                   ("X01_2_2.hdf5", 5, "3.0", "column=depth_frames value='3.0' reason=not_frame_count"),
                   ("X01_3_1.hdf5", 6, "ABC", "column=sha256 value='ABC' reason=not_sha256"),
                   ("X01_3_2.hdf5", 1, "", "column=subject_id value='' reason=empty"))
        for name, column, value, _ in changes:
            self.find(rows, name)[column] = value
        rows[7][6] = rows[7][6].upper()  # X02_1_1: checksums are written in lower case
        expected = [f"INVALID_VALUE file=files.csv line={index + 2} {detail}"
                    for index, (_, _, _, detail) in enumerate(changes)]
        expected.insert(6, f"INVALID_VALUE file=files.csv line=8 column=sha256 value={rows[7][6]!r} "
                           f"reason=not_sha256")
        lines = self.run_check(rows)[1]
        invalid = [line for line in self.problems(lines) if line.startswith("INVALID_VALUE")]
        self.assertEqual(sorted(invalid), sorted(expected))
        # the rows left out make their recordings missing: X01 has no file left at all
        self.assertIn("MISSING_SUBJECT subject=X01 files_missing=6", lines)

    def test_paths_that_are_not_relative(self):
        rows = self.rows
        for index, path in enumerate(("/abs/X01_1_1.hdf5", "C:\\data\\X01_1_2.hdf5", "../X01_2_1.hdf5",
                                      "a/../X01_2_2.hdf5", "\\\\host\\share\\X01_3_1.hdf5", "./")):
            rows[index + 1][0] = path
        lines = self.run_check(rows)[1]
        reasons = [line.split(" reason=")[1] for line in self.problems(lines) if line.startswith("INVALID_VALUE")]
        self.assertEqual(reasons, ["not_relative"] * 5 + ["not_a_file"])

    def test_row_with_extra_fields(self):
        text = ",".join(make_dummy_structure.FILES_HEADER) + "\n" + ",".join(self.rows[1]) + ",extra\n"
        text += "".join(",".join(row) + "\n" for row in self.rows[2:])
        code, lines, _ = self.run_main([self.write("files.csv", text=text), "--subjects"] + SUBJECTS + GRID)
        self.assertEqual(self.problems(lines), [
            "INVALID_VALUE file=files.csv line=2 column=* reason=extra_fields",
            "MISSING_FILE subject=X01 session=1 shot=1"])

    def test_duplicate_path_with_the_same_values_counts_once(self):
        rows = self.rows + [list(self.rows[1])]
        lines = self.assert_problems(rows, [
            "DUPLICATE_ROW file=files.csv path=X01/session1/X01_1_1.hdf5 lines=2,44 same_values=yes"])
        self.assertIn("files: 42 (valid rows 43; outside the expected grid 0)", lines)

    def test_duplicate_path_with_other_values_is_left_out(self):
        other = list(self.rows[1])
        other[4] = "299"
        lines = self.assert_problems(self.rows + [other], [
            "DUPLICATE_ROW file=files.csv path=X01/session1/X01_1_1.hdf5 lines=2,44 same_values=no",
            "MISSING_FILE subject=X01 session=1 shot=1"])
        # the path counts once among the files, although none of its rows is used
        self.assertIn("files: 42 (valid rows 43; outside the expected grid 0)", lines)
        self.assertIn("recordings with one file 41, with several 0, with none 1", lines)

    def test_equivalent_spellings_are_the_same_path_and_value(self):
        variants = ("./X01/session1/X01_1_1.hdf5", "X01//session1/X01_1_1.hdf5", "X01\\session1\\X01_1_1.hdf5",
                    " X01/session1/./X01_1_1.hdf5 ")
        for variant in variants:
            with self.subTest(path=variant):
                row = [variant, " X01", "1 ", " 1", "300", " 300", self.rows[1][6]]
                self.assert_problems(self.rows + [row], [
                    "DUPLICATE_ROW file=files.csv path=X01/session1/X01_1_1.hdf5 lines=2,44 same_values=yes"])

    def test_letter_case_is_significant(self):
        rows = self.rows
        rows[1][0] = "X01/session1/x01_1_1.hdf5"
        rows[2][0] = "X01/session1/X01_1_2.HDF5"
        rows[3][0] = "x01/session2/X01_2_1.hdf5"  # another folder than the other file of X01, session 2
        self.assert_problems(rows, [  # natural order of the paths: upper case first
            "BAD_NAME path=X01/session1/X01_1_2.HDF5",
            "NAME_MISMATCH path=X01/session1/x01_1_1.hdf5 field=subject name=x01 inventory=X01",
            "SPLIT_SESSION subject=X01 session=2 folders=X01/session2,x01/session2"])
        self.assert_problems(rows, [
            "BAD_NAME path=X01/session1/X01_1_2.HDF5",
            "NAME_MISMATCH path=X01/session1/x01_1_1.hdf5 field=subject name=x01 inventory=X01",
            "FOLDER_MISMATCH path=x01/session2/X01_2_1.hdf5 field=subject folder=x01 inventory=X01"],
            extra=GRID + ["--layout", "{subject}/session{session}"])

    def test_bad_names(self):
        names = ("X01_1_1.h5", "X01_1.hdf5", "X01_1_2_a.hdf5", "X01_a_1.hdf5", "_2_1.hdf5", "X01_2_2.hdf5.bak")
        rows = self.rows
        for index, name in enumerate(names):
            rows[index + 1][0] = "X01/" + name
        self.assert_problems(rows, [f"BAD_NAME path=X01/{name}" for name in sorted(
            names, key=lambda name: check_manifest.natural_key("X01/" + name))])

    def test_name_fields_are_read_as_numbers(self):
        rows = self.rows
        rows[1][0] = "X01/session1/X01_01_001.hdf5"
        self.assert_problems(rows, [])

    def test_wrong_session_and_name_mismatch(self):
        rows = self.rows
        rows[1][0] = "X01/session1/X01_2_1.hdf5"  # filed as session 1, named session 2
        rows[2][0] = "X01/session1/X09_1_1.hdf5"  # filed as shot 2, named X09 shot 1
        self.assert_problems(rows, [
            "WRONG_SESSION path=X01/session1/X01_2_1.hdf5 source=name name=2 inventory=1",
            "NAME_MISMATCH path=X01/session1/X09_1_1.hdf5 field=subject name=X09 inventory=X01",
            "NAME_MISMATCH path=X01/session1/X09_1_1.hdf5 field=shot name=1 inventory=2"])

    def test_unknown_subject_and_out_of_range(self):
        rows = self.rows + [["X08/session1/X08_1_1.hdf5", "X08", "1", "1", "300", "300", "a" * 64],
                            ["X01/session1/X01_1_3.hdf5", "X01", "1", "3", "300", "300", "b" * 64]]
        lines = self.assert_problems(rows, [
            "OUT_OF_RANGE path=X01/session1/X01_1_3.hdf5 field=shot value=3 expected=1..2",
            "UNKNOWN_SUBJECT path=X08/session1/X08_1_1.hdf5 subject=X08"])
        self.assertIn("files: 44 (valid rows 44; outside the expected grid 2)", lines)

    def test_missing_streams(self):
        rows = self.rows
        rows[1][4] = "0"
        rows[2][4], rows[2][5] = "", ""
        self.assert_problems(rows, [
            "MISSING_STREAM path=X01/session1/X01_1_1.hdf5 stream=rgb",
            "MISSING_STREAM path=X01/session1/X01_1_2.hdf5 stream=rgb",
            "MISSING_STREAM path=X01/session1/X01_1_2.hdf5 stream=depth"])

    def test_streams_with_different_frame_counts(self):
        rows = self.rows
        rows[1][5] = "299"
        lines = self.assert_problems(rows, [
            "STREAM_MISMATCH path=X01/session1/X01_1_1.hdf5 rgb=300 depth=299",
            "WRONG_FRAME_COUNT path=X01/session1/X01_1_1.hdf5 stream=depth frames=299 expected=300"])
        self.assertIn("complete per session: 1 13/14, 2 14/14, 3 14/14", lines)

    def test_same_wrong_frame_count_in_both_streams(self):
        rows = self.rows
        rows[1][4] = rows[1][5] = "250"
        self.assert_problems(rows, [
            "WRONG_FRAME_COUNT path=X01/session1/X01_1_1.hdf5 stream=rgb frames=250 expected=300",
            "WRONG_FRAME_COUNT path=X01/session1/X01_1_1.hdf5 stream=depth frames=250 expected=300"])

    def test_frames_option(self):
        self.assert_problems(self.rows, [], extra=GRID + ["--frames", "300"])
        code, lines, _ = self.run_check(extra=GRID + ["--frames", "299"])
        self.assertEqual(len(self.problems(lines)), 84)

    def test_subject_absent_altogether(self):
        rows = [row for row in self.rows if row[1] != "X07"]
        lines = self.assert_problems(rows, ["MISSING_SUBJECT subject=X07 files_missing=6"])
        self.assertIn("recordings with one file 36, with several 0, with none 6", lines)

    def test_subject_whose_files_are_all_outside_the_grid(self):
        rows = [row for row in self.rows if row[1] != "X07"]
        rows.append(["X07/session4/X07_4_1.hdf5", "X07", "4", "1", "300", "300", "c" * 64])
        self.assert_problems(rows, [
            "OUT_OF_RANGE path=X07/session4/X07_4_1.hdf5 field=session value=4 expected=1..3",
            "MISSING_SUBJECT subject=X07 files_missing=6"])

    def test_several_missing_files_of_one_session_are_listed(self):
        rows = [row for row in self.rows if row[0] not in ("X02/session1/X02_1_1.hdf5", "X02/session3/X02_3_2.hdf5")]
        self.assert_problems(rows, ["MISSING_FILE subject=X02 session=1 shot=1",
                                    "MISSING_FILE subject=X02 session=3 shot=2"])

    def test_duplicate_content_across_subjects(self):
        rows = self.rows
        checksum = rows[1][6]
        rows[10][6] = rows[20][6] = checksum
        self.assert_problems(rows, [
            f"DUPLICATE_CONTENT sha256={checksum} paths=X01/session1/X01_1_1.hdf5,X02/session2/X02_2_2.hdf5,"
            f"X04/session1/X04_1_2.hdf5"])

    def test_count_mismatch_with_the_manifest(self):
        recordings, folds = make_dummy.build("missing-pair")  # X03_s2_v1 without its depth row
        manifest = self.write("recordings.csv", recordings)
        lines = self.assert_problems(self.rows, ["COUNT_MISMATCH subject=X03 complete=6 manifest=5"],
                                     source=["--recordings", manifest])
        self.assertIn("manifest: 41 recordings with both modalities", lines)

    # mutations of the whole set
    def test_extra_session(self):
        extra = [[f"X03/session4/X03_4_{shot}.hdf5", "X03", "4", str(shot), "300", "300",
                  make_dummy_structure.invented_checksum(f"X03_4_{shot}")] for shot in (1, 2)]
        self.assert_problems(self.rows + extra, [
            "OUT_OF_RANGE path=X03/session4/X03_4_1.hdf5 field=session value=4 expected=1..3",
            "OUT_OF_RANGE path=X03/session4/X03_4_2.hdf5 field=session value=4 expected=1..3"])
        # with four sessions expected, the other subjects miss their fourth session
        lines = self.assert_problems(self.rows + extra, [
            f"MISSING_SESSION subject={subject} session=4 files_missing=2" for subject in SUBJECTS if subject != "X03"],
            extra=GRID + ["--sessions", "4"])
        self.assertIn("complete per session: 1 14/14, 2 14/14, 3 14/14, 4 2/14", lines)

    def test_two_files_exchanged_between_sessions(self):
        rows = self.rows
        first, second = self.find(rows, "X05_1_2.hdf5"), self.find(rows, "X05_3_2.hdf5")
        first[0], second[0] = second[0].replace("session3", "session1"), first[0].replace("session1", "session3")
        lines = self.assert_problems(rows, [
            "WRONG_SESSION path=X05/session1/X05_3_2.hdf5 source=name name=3 inventory=1",
            "WRONG_SESSION path=X05/session3/X05_1_2.hdf5 source=name name=1 inventory=3"])
        # every recording keeps one file, but neither of the two is complete
        self.assertIn("recordings with one file 42, with several 0, with none 0", lines)
        self.assertIn("complete per session: 1 13/14, 2 14/14, 3 13/14", lines)
        self.assertIn("complete recordings (one file, right name, folder and session, both streams with 300 frames, "
                      "content not shared): 40", lines)

    def test_contents_exchanged_under_correct_names_are_not_seen(self):
        rows = self.rows
        rows[1][6], rows[2][6] = rows[2][6], rows[1][6]
        self.assert_problems(rows, [])

    def test_all_defects_reported_in_a_fixed_order(self):
        rows = make_dummy_structure.build("wrong-session")
        rows = [row for row in rows if not row[0].startswith("X02/session3/")]
        rows.remove(self.find(rows, "X07_1_1.hdf5"))
        self.find(rows, "X06_2_2.hdf5")[4] = "301"
        rows.append(list(rows[1]))
        expected = [
            "DUPLICATE_ROW file=files.csv path=X01/session1/X01_1_1.hdf5 lines=2,41 same_values=yes",
            "WRONG_SESSION path=X04/session3/X04_2_1.hdf5 source=name name=2 inventory=3",
            "STREAM_MISMATCH path=X06/session2/X06_2_2.hdf5 rgb=301 depth=300",
            "WRONG_FRAME_COUNT path=X06/session2/X06_2_2.hdf5 stream=rgb frames=301 expected=300",
            "MISSING_SESSION subject=X02 session=3 files_missing=2",
            "MISSING_FILE subject=X04 session=2 shot=1",
            "DUPLICATE_FILE subject=X04 session=3 shot=1 "
            "paths=X04/session3/X04_2_1.hdf5,X04/session3/X04_3_1.hdf5",
            "MISSING_FILE subject=X07 session=1 shot=1",
        ]
        first = self.assert_problems(rows, expected)
        self.assertIn("problems by code: DUPLICATE_ROW 1, WRONG_SESSION 1, STREAM_MISMATCH 1, WRONG_FRAME_COUNT 1, "
                      "MISSING_SESSION 1, MISSING_FILE 2, DUPLICATE_FILE 1", first)
        shuffled = self.run_check([rows[0]] + rows[:0:-1])[1]
        self.assertEqual([re.sub(r"lines=[0-9,]+", "", line) for line in first],
                         [re.sub(r"lines=[0-9,]+", "", line) for line in shuffled])

    def test_documented_scale_with_the_default_options(self):
        subjects = [str(index) for index in range(1, 18)]
        rows = [make_dummy_structure.FILES_HEADER] + [
            [f"{subject}_{session}_{shot}.hdf5", subject, str(session), str(shot), "300", "300",
             make_dummy_structure.invented_checksum(f"{subject}_{session}_{shot}")]
            for subject in subjects for session in (1, 2, 3) for shot in range(1, 6)]
        lines = self.assert_problems(rows, [], extra=[], source=["--subjects"] + subjects)
        self.assertIn("expected recordings: 255 (17 subjects x 3 sessions x 5 shots)", lines)
        self.assertIn("complete per session: 1 85/85, 2 85/85, 3 85/85", lines)
        # with two shots expected, the shots 3 to 5 are outside the grid
        code, lines, _ = self.run_check(rows, extra=GRID, source=["--subjects"] + subjects)
        self.assertEqual(len(self.problems(lines)), 17 * 3 * 3)
        self.assertIn("files: 255 (valid rows 255; outside the expected grid 153)", lines)

    def test_session_and_shot_both_wrong_in_the_name(self):
        rows = self.rows
        rows[1][0] = "X01/session1/X01_3_2.hdf5"
        self.assert_problems(rows, [
            "WRONG_SESSION path=X01/session1/X01_3_2.hdf5 source=name name=3 inventory=1",
            "NAME_MISMATCH path=X01/session1/X01_3_2.hdf5 field=shot name=2 inventory=1"])

    def test_file_with_a_bad_name_still_counts_for_its_recording(self):
        rows = [row for row in self.rows if row[0] != "X05/session2/X05_2_2.hdf5"]
        rows.append(["X05/session2/X05_2_1 copy.hdf5", "X05", "2", "1", "300", "300", "d" * 64])
        self.assert_problems(rows, [
            "BAD_NAME path=X05/session2/X05_2_1 copy.hdf5",
            "DUPLICATE_FILE subject=X05 session=2 shot=1 "
            "paths=X05/session2/X05_2_1 copy.hdf5,X05/session2/X05_2_1.hdf5",
            "MISSING_FILE subject=X05 session=2 shot=2"])

    def test_spaces_blank_lines_and_byte_order_mark_are_tolerated(self):
        text = "\ufeff" + " , ".join(make_dummy_structure.FILES_HEADER) + "\r\n\r\n"
        text += "".join(" , ".join(row) + "\r\n" for row in self.rows[1:]) + ",,,,,,\r\n"
        path = self.write("files.csv", text=text)
        code, lines, err = self.run_main([path, "--subjects"] + SUBJECTS + GRID)
        self.assertEqual((code, err, lines[-1]), (0, "", "RESULT: OK"))

    def test_output_is_identical_across_runs(self):
        rows = make_dummy_structure.build("wrong-session")
        rows[3][5] = "12"
        self.assertEqual(self.run_check(rows), self.run_check(rows))

    # subjects from --subjects or --recordings
    def test_subjects_from_recordings_or_list_give_the_same_report(self):
        recordings, _ = make_dummy.build("valid")
        manifest = self.write("recordings.csv", recordings)
        rows = make_dummy_structure.build("missing-stream")
        by_list = self.run_check(rows)[1]
        by_manifest = self.run_check(rows, source=["--recordings", manifest])[1]
        # the manifest holds 6 complete recordings of X06; the files only 5
        self.assertEqual(self.problems(by_manifest), self.problems(by_list) + [
            "COUNT_MISMATCH subject=X06 complete=5 manifest=6"])
        skip = ("COUNT_MISMATCH", "manifest", "problems", "RESULT")
        self.assertEqual([line for line in by_list if not line.startswith(skip)],
                         [line for line in by_manifest if not line.startswith(skip)])

    def test_subject_in_the_manifest_without_files(self):
        recordings, _ = make_dummy.build("valid")
        recordings += [["X09_s1_v1", "X09", "s1", "bona_fide", modality, "300"] for modality in ("rgb", "depth")]
        manifest = self.write("recordings.csv", recordings)
        self.assert_problems(self.rows, ["MISSING_SUBJECT subject=X09 files_missing=6",
                                         "COUNT_MISMATCH subject=X09 complete=0 manifest=1"],
                             source=["--recordings", manifest])

    def test_unusable_subject_sources(self):
        recordings, _ = make_dummy.build("valid")
        no_column = self.write("nocol.csv", [row[1:] for row in recordings])
        empty_subject = self.write("empty.csv", recordings[:1] + [["r", "", "s1", "bona_fide", "rgb", "300"]])
        cases = ((["--recordings", no_column], "ERROR: nocol.csv: missing column(s): recording_id\n"),
                 (["--recordings", empty_subject], "ERROR: empty.csv: line 2: empty subject_id\n"),
                 (["--subjects", "X01", " X01"], "ERROR: duplicate subject identifier: X01\n"),
                 (["--subjects", "X01", " "], "ERROR: empty subject identifier\n"))
        files = self.write("files.csv", self.rows)
        for source, message in cases:
            with self.subTest(source=source):
                self.assertEqual(self.run_main([files] + source), (2, [], message))

    # unusable input and command line
    def test_unusable_inventory(self):
        header = ",".join(make_dummy_structure.FILES_HEADER)
        cases = (("empty.csv", "", "empty file"),
                 ("header.csv", header + "\n\n", "no data rows"),
                 ("nocol.csv", header.replace(",sha256", "") + "\n", "missing column(s): sha256"),
                 ("twice.csv", header + ",shot\n", "duplicate column(s): shot"))
        for name, text, message in cases:
            with self.subTest(name=name):
                path = self.write(name, text=text)
                self.assertEqual(self.run_main([path, "--subjects", "X01"]), (2, [], f"ERROR: {name}: {message}\n"))
        code, out, err = self.run_main([os.path.join(self.tmp, "absent.csv"), "--subjects", "X01"])
        self.assertEqual((code, out, err), (2, [], "ERROR: absent.csv: cannot read: FileNotFoundError\n"))

    def test_command_line_not_accepted(self):
        files = self.write("files.csv", self.rows)
        for argv in ([files], [files, "--subjects", "X01", "--recordings", files], [files, "--subjects", "X01",
                     "--shots", "0"], [files, "--subjects", "X01", "--frames", "03"],
                     [files, "--subj", "X01"]):
            with self.subTest(argv=argv[1:]):
                err = io.StringIO()
                with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
                    with self.assertRaises(SystemExit) as raised:
                        check_structure.main(argv)
                self.assertEqual(raised.exception.code, 2)
                self.assertIn("usage:", err.getvalue())

    # folders (with and without --layout)
    def moved(self, rows, name, folder):
        """Move a file to another folder, leaving its row's subject, session and shot as they are."""
        row = self.find(rows, name)
        row[0] = posixpath.join(folder, name)
        return rows

    def test_folder_mutations_without_layout(self):
        cases = (
            ("X04/session3", ["SPLIT_SESSION subject=X04 session=2 folders=X04/session2,X04/session3"]),
            ("X07/session1", ["SPLIT_SESSION subject=X04 session=2 folders=X04/session2,X07/session1"]),
            ("", ["SPLIT_SESSION subject=X04 session=2 folders=.,X04/session2"]),
        )
        for folder, expected in cases:
            with self.subTest(folder=folder):
                rows = self.moved(make_dummy_structure.build("valid"), "X04_2_1.hdf5", folder)
                lines = self.assert_problems(rows, expected)
                # neither file of X04, session 2 is complete: the check cannot tell which folder is right
                self.assertIn("complete per session: 1 14/14, 2 12/14, 3 14/14", lines)
                self.assertIn("recordings with one file 42, with several 0, with none 0", lines)

    def test_folders_exchanged_without_layout(self):
        rows = self.moved(self.moved(self.rows, "X01_1_1.hdf5", "X01/session2"), "X01_2_1.hdf5", "X01/session1")
        lines = self.assert_problems(rows, [
            "SPLIT_SESSION subject=X01 session=1 folders=X01/session1,X01/session2",
            "SPLIT_SESSION subject=X01 session=2 folders=X01/session1,X01/session2"])
        self.assertIn("complete per session: 1 12/14, 2 12/14, 3 14/14", lines)

    def test_folder_mutations_with_layout(self):
        cases = (
            ("X04/session3", ["WRONG_SESSION path=X04/session3/X04_2_1.hdf5 source=folder name=2 folder=3 "
                              "inventory=2"]),
            ("X07/session1", ["WRONG_SESSION path=X07/session1/X04_2_1.hdf5 source=folder name=2 folder=1 "
                              "inventory=2",
                              "FOLDER_MISMATCH path=X07/session1/X04_2_1.hdf5 field=subject folder=X07 "
                              "inventory=X04"]),
            ("", ["BAD_FOLDER path=X04_2_1.hdf5 folder=."]),
        )
        for folder, expected in cases:
            with self.subTest(folder=folder):
                rows = self.moved(make_dummy_structure.build("valid"), "X04_2_1.hdf5", folder)
                lines = self.assert_problems(rows, expected, extra=GRID + LAYOUT)
                self.assertIn("complete per session: 1 14/14, 2 13/14, 3 14/14", lines)
                self.assertIn("folder check: --layout {subject}/session{session}", lines)

    def test_folders_exchanged_with_layout(self):
        rows = self.moved(self.moved(self.rows, "X01_1_1.hdf5", "X01/session2"), "X01_2_1.hdf5", "X01/session1")
        lines = self.assert_problems(rows, [
            "WRONG_SESSION path=X01/session1/X01_2_1.hdf5 source=folder name=2 folder=1 inventory=2",
            "WRONG_SESSION path=X01/session2/X01_1_1.hdf5 source=folder name=1 folder=2 inventory=1"],
            extra=GRID + LAYOUT)
        self.assertIn("complete per session: 1 13/14, 2 13/14, 3 14/14", lines)

    def test_invented_cases_with_layout(self):
        expected = {
            "wrong-session": ["WRONG_SESSION path=X04/session3/X04_2_1.hdf5 source=name name=2 folder=3 inventory=3",
                              "MISSING_FILE subject=X04 session=2 shot=1",
                              "DUPLICATE_FILE subject=X04 session=3 shot=1 "
                              "paths=X04/session3/X04_2_1.hdf5,X04/session3/X04_3_1.hdf5"],
            "wrong-folder": ["WRONG_SESSION path=X04/session3/X04_2_1.hdf5 source=folder name=2 folder=3 "
                             "inventory=2"],
            "duplicate-file": ["BAD_FOLDER path=X03/session2/old/X03_2_1.hdf5 folder=X03/session2/old",
                               "DUPLICATE_FILE subject=X03 session=2 shot=1 "
                               "paths=X03/session2/X03_2_1.hdf5,X03/session2/old/X03_2_1.hdf5"],
            "valid": [],
        }
        for case, problems in expected.items():
            with self.subTest(case=case):
                self.assert_problems(make_dummy_structure.build(case), problems, extra=GRID + LAYOUT)

    def test_name_and_folder_both_disagree_with_the_inventory(self):
        rows = self.rows  # both rows still say X01, session 1 (shots 1 and 2)
        rows[1][0] = "X01/session02/X01_2_1.hdf5"
        rows[2][0] = "X01/session03/X01_2_2.hdf5"
        self.assert_problems(rows, [
            "WRONG_SESSION path=X01/session02/X01_2_1.hdf5 source=both name=2 folder=2 inventory=1",
            "WRONG_SESSION path=X01/session03/X01_2_2.hdf5 source=both name=2 folder=3 inventory=1"],
            extra=GRID + LAYOUT)
        self.assert_problems(rows, [
            "WRONG_SESSION path=X01/session02/X01_2_1.hdf5 source=name name=2 inventory=1",
            "WRONG_SESSION path=X01/session03/X01_2_2.hdf5 source=name name=2 inventory=1",
            "SPLIT_SESSION subject=X01 session=1 folders=X01/session02,X01/session03"])

    def test_layout_with_the_shot_and_numbers_with_leading_zeros(self):
        rows = [list(self.rows[0])]
        for row in self.rows[1:]:
            name = posixpath.basename(row[0])
            rows.append([f"{row[1]}/s0{row[2]}/v{row[3]}/{name}"] + row[1:])
        layout = ["--layout", "{subject}/s{session}/v{shot}"]
        lines = self.assert_problems(rows, [], extra=GRID + layout)
        self.assertIn("folder check: --layout {subject}/s{session}/v{shot}", lines)
        # without --layout the shot folders split every session
        code, lines, _ = self.run_check(rows)
        self.assertEqual(len([line for line in lines if line.startswith("SPLIT_SESSION")]), 21)
        rows[1][0] = "X01/s01/v2/X01_1_1.hdf5"
        self.assert_problems(rows, [
            "FOLDER_MISMATCH path=X01/s01/v2/X01_1_1.hdf5 field=shot folder=2 inventory=1"], extra=GRID + layout)

    def test_flat_layout(self):
        flat = [list(self.rows[0])] + [[posixpath.basename(row[0])] + row[1:] for row in self.rows[1:]]
        for pattern in ("", ".", "./"):
            with self.subTest(pattern=pattern):
                lines = self.assert_problems(flat, [], extra=GRID + ["--layout", pattern])
                self.assertIn("folder check: --layout .", lines)
        code, lines, _ = self.run_check(extra=GRID + ["--layout", "."])
        self.assertEqual(self.problems(lines)[0], "BAD_FOLDER path=X01/session1/X01_1_1.hdf5 folder=X01/session1")
        self.assertEqual(len(self.problems(lines)), 42)
        self.assertIn("complete recordings (one file, right name, folder and session, both streams with 300 frames, "
                      "content not shared): 0", lines)

    def test_limits_of_the_folder_check(self):
        # a whole session moved together into the folder of another session: seen only with --layout
        rows = self.moved(self.moved(self.rows, "X04_2_1.hdf5", "X04/session3"), "X04_2_2.hdf5", "X04/session3")
        self.assert_problems(rows, [])
        self.assert_problems(rows, [
            "WRONG_SESSION path=X04/session3/X04_2_1.hdf5 source=folder name=2 folder=3 inventory=2",
            "WRONG_SESSION path=X04/session3/X04_2_2.hdf5 source=folder name=2 folder=3 inventory=2"],
            extra=GRID + LAYOUT)
        # a session with a single file cannot be split: seen only with --layout
        single = [list(self.rows[0])] + [row for row in self.rows[1:] if row[3] == "1"]
        single = self.moved(single, "X04_2_1.hdf5", "X04/session3")
        self.assert_problems(single, [], extra=["--shots", "1"])
        self.assert_problems(single, [
            "WRONG_SESSION path=X04/session3/X04_2_1.hdf5 source=folder name=2 folder=3 inventory=2"],
            extra=["--shots", "1"] + LAYOUT)

    def test_unusable_layouts(self):
        files = self.write("files.csv", self.rows)
        cases = (("{subject}/{foo}", "unknown placeholder {foo}"),
                 ("{subject}/{ session }", "unknown placeholder { session }"),
                 ("{session}/s{session}", "placeholder {session} used twice"),
                 ("{subject}{session}", "two placeholders with nothing between them"),
                 ("{subject}/session{session", "unmatched brace"),
                 ("{subject}}", "unmatched brace"),
                 ("/{subject}", "not a relative folder"),
                 ("C:\\{subject}", "not a relative folder"),
                 ("../{subject}", "not a relative folder"),
                 ("{subject}/a\tb", "control or invisible format character"),
                 ("{subject}/\udcff", "not valid UTF-8"))
        for pattern, message in cases:
            with self.subTest(pattern=pattern):
                self.assertEqual(self.run_main([files, "--subjects"] + SUBJECTS + GRID + ["--layout", pattern]),
                                 (2, [], f"ERROR: --layout: {message}\n"))

    def test_dot_in_a_layout_is_a_dot(self):
        rows = [self.rows[0], ["X01.1/X01_1_1.hdf5", "X01", "1", "1", "300", "300", "a" * 64],
                ["X01x2/X01_2_1.hdf5", "X01", "2", "1", "300", "300", "b" * 64]]
        self.assert_problems(rows, ["BAD_FOLDER path=X01x2/X01_2_1.hdf5 folder=X01x2"],
                             extra=["--sessions", "2", "--shots", "1", "--layout", "{subject}.{session}"],
                             source=["--subjects", "X01"])

    # control characters, folders given as files, singular counts
    def test_control_characters_are_rejected(self):
        rows = self.rows
        rows[1][0] = "X01/session1/X01_1_1.hdf5\nRESULT: OK"
        rows[2][1] = "X0\u20281"
        code, lines, _ = self.run_check(rows)
        self.assertEqual(self.problems(lines)[:2], [
            "INVALID_VALUE file=files.csv line=3 column=path value='X01/session1/X01_1_1.hdf5\\nRESULT: OK' "
            "reason=control_character",
            "INVALID_VALUE file=files.csv line=4 column=subject_id value='X0\\u20281' reason=control_character"])
        self.assertEqual(lines.count("RESULT: OK"), 0)
        self.assertEqual(self.problems(lines)[2:], ["MISSING_SESSION subject=X01 session=1 files_missing=2"])
        files = self.write("files.csv", self.rows)
        recordings, _ = make_dummy.build("valid")
        recordings[1][1] = "X0\n1"
        manifest = self.write("recordings.csv", recordings)
        for source in (["--subjects", "X01", "X0\n2"], ["--subjects", "X0\n2", "X0\n2"], ["--subjects", "X\x0701"],
                       ["--recordings", manifest]):
            with self.subTest(source=source):
                self.assertEqual(self.run_main([files] + source),
                                 (2, [], "ERROR: subject identifier with a control or invisible format character\n"))

    def test_invisible_format_characters_are_rejected(self):
        rows = self.rows
        rows[1][0] = "X01/session1/X01_1_1\u202e5fdh.hdf5"
        rows[2][1] = "X0\ufeff1"
        rows[3][1] = "X\u00ad01"
        code, lines, _ = self.run_check(rows)
        self.assertEqual(self.problems(lines)[:3], [
            "INVALID_VALUE file=files.csv line=2 column=path value='X01/session1/X01_1_1\\u202e5fdh.hdf5' "
            "reason=control_character",
            "INVALID_VALUE file=files.csv line=3 column=subject_id value='X0\\ufeff1' reason=control_character",
            "INVALID_VALUE file=files.csv line=4 column=subject_id value='X\\xad01' reason=control_character"])
        files = self.write("files.csv", self.rows)
        for source in (["--subjects", "X01", "X\u200b02"], ["--subjects", "X01\ufeff"]):
            with self.subTest(source=source):
                self.assertEqual(self.run_main([files] + source),
                                 (2, [], "ERROR: subject identifier with a control or invisible format character\n"))
        self.assertEqual(self.run_main([files, "--subjects", "X01", "--layout", "{subject}/\u200bs{session}"]),
                         (2, [], "ERROR: --layout: control or invisible format character\n"))

    def test_line_break_in_the_file_name_cannot_add_a_report_line(self):
        rows = self.rows[:3] + [self.rows[2], ["X01/session2/X01_2_1.hdf5", "X01", "0", "1", "300", "300", "a" * 64]]
        table = check_manifest.read_table(self.write("files.csv", rows), check_structure.FILE_COLUMNS)
        name = "f\nRESULT: OK\nx.csv"
        issues, summary = check_structure.check(table, ["X01"], 3, 2, 300, files_name=name)
        lines = "\n".join(check_structure.format_report(issues, summary)).split("\n")
        self.assertEqual([line for line in lines if line.startswith("RESULT:")], [lines[-1]])
        self.assertIn("DUPLICATE_ROW file='f\\nRESULT: OK\\nx.csv' path=X01/session1/X01_1_2.hdf5 lines=3,4 "
                      "same_values=yes", lines)
        self.assertIn("INVALID_VALUE file='f\\nRESULT: OK\\nx.csv' line=5 column=session value='0' "
                      "reason=not_positive_integer", lines)

    # numbers of 5000 digits: no conversion of unbounded text to a number
    def test_numbers_of_5000_digits_in_the_inventory(self):
        cases = (
            (0, f"X01/session1/X01_{DIGITS}_1.hdf5", [], [f"BAD_NAME path=X01/session1/X01_{DIGITS}_1.hdf5"]),
            (0, f"X01/session1/X01_1_{DIGITS}.hdf5", [], [f"BAD_NAME path=X01/session1/X01_1_{DIGITS}.hdf5"]),
            (0, f"X01/session{DIGITS}/X01_1_1.hdf5", LAYOUT,
             [f"BAD_FOLDER path=X01/session{DIGITS}/X01_1_1.hdf5 folder=X01/session{DIGITS}"]),
            (2, DIGITS, [], [f"INVALID_VALUE file=files.csv line=2 column=session value='{DIGITS}' "
                             "reason=more_than_9_digits", "MISSING_FILE subject=X01 session=1 shot=1"]),
            (3, DIGITS, [], [f"INVALID_VALUE file=files.csv line=2 column=shot value='{DIGITS}' "
                             "reason=more_than_9_digits", "MISSING_FILE subject=X01 session=1 shot=1"]),
            (4, DIGITS, [], [f"INVALID_VALUE file=files.csv line=2 column=rgb_frames value='{DIGITS}' "
                             "reason=more_than_9_digits", "MISSING_FILE subject=X01 session=1 shot=1"]),
            (3, "1234567890", [], ["INVALID_VALUE file=files.csv line=2 column=shot value='1234567890' "
                                   "reason=more_than_9_digits", "MISSING_FILE subject=X01 session=1 shot=1"]),
            (3, "999999999", [], ["NAME_MISMATCH path=X01/session1/X01_1_1.hdf5 field=shot name=1 "
                                  "inventory=999999999",
                                  "OUT_OF_RANGE path=X01/session1/X01_1_1.hdf5 field=shot value=999999999 "
                                  "expected=1..2", "MISSING_FILE subject=X01 session=1 shot=1"]),
        )
        for column, value, extra, expected in cases:
            with self.subTest(column=column, value=value[:12]):
                rows = [list(row) for row in self.rows]
                rows[1][column] = value
                self.assert_problems(rows, expected, extra=GRID + extra)

    def test_paths_and_subjects_with_5000_digits(self):
        rows = [list(row) for row in self.rows]
        rows[1][0], rows[2][0] = f"X01/s{DIGITS}/X01_1_1.hdf5", f"X01/s{DIGITS}/X01_1_2.hdf5"
        self.assert_problems(rows, [])
        self.assert_problems(self.rows, [f"MISSING_SUBJECT subject={DIGITS} files_missing=6",
                                         f"MISSING_SUBJECT subject={DIGITS}0 files_missing=6"],
                             source=["--subjects"] + SUBJECTS + [DIGITS + "0", DIGITS])
        # the command of the report, in a separate process
        rows = [self.rows[0], [f"X01/session1/X01_{DIGITS}_1.hdf5", "X01", "1", "1", "300", "300", "a" * 64]]
        path = self.write("files.csv", rows)
        result = subprocess.run([sys.executable, "-I", "-B", os.path.join(HERE, "check_structure.py"), path,
                                 "--subjects", "X01"] + GRID, cwd=self.tmp, env=clean_env(), capture_output=True,
                                text=True, timeout=120)
        self.assertEqual((result.returncode, result.stderr), (1, ""))
        self.assertEqual(result.stdout.splitlines()[-1], "RESULT: 4 problem(s)")

    def test_folders_are_not_files(self):
        rows = self.rows
        rows[1][0], rows[2][0], rows[3][0] = "X01/session1/", "X01/session1/.", "X01\\session2\\"
        code, lines, _ = self.run_check(rows)
        reasons = [line.split(" reason=")[1] for line in self.problems(lines) if line.startswith("INVALID_VALUE")]
        self.assertEqual(reasons, ["not_a_file"] * 3)
        self.assertIn("files: 39 (valid rows 39; outside the expected grid 0)", lines)

    def test_counts_of_one_are_singular(self):
        rows = [self.rows[0], self.rows[1]]
        lines = self.assert_problems(rows, [], extra=["--sessions", "1", "--shots", "1"],
                                     source=["--subjects", "X01"])
        self.assertIn("expected recordings: 1 (1 subject x 1 session x 1 shot)", lines)
        self.assertIn("complete per session: 1 1/1", lines)

    def test_cost_does_not_grow_with_sessions_times_shots(self):
        # a subject without files: the expected grid is not visited
        path = self.write("files.csv", self.rows)
        result = subprocess.run([sys.executable, "-I", "-B", os.path.join(HERE, "check_structure.py"), path,
                                 "--subjects", "Y1", "--sessions", "1000", "--shots", "1000"],
                                cwd=self.tmp, env=clean_env(), capture_output=True, text=True, timeout=120)
        lines = result.stdout.splitlines()
        self.assertEqual((result.returncode, result.stderr), (1, ""))
        self.assertEqual(len(self.problems(lines)), 43)
        self.assertEqual(self.problems(lines)[-1], "MISSING_SUBJECT subject=Y1 files_missing=1000000")
        self.assertIn("expected recordings: 1000000 (1 subject x 1000 sessions x 1000 shots)", lines)

    def test_bounds_of_sessions_shots_and_frames(self):
        files = self.write("files.csv", self.rows)
        for option, value, line in (("--sessions", "1000", "expected recordings: 35000 (7 subjects x 1000 sessions "
                                                           "x 5 shots)"),
                                    ("--shots", "1000", "expected recordings: 21000 (7 subjects x 3 sessions x "
                                                        "1000 shots)"),
                                    ("--frames", "999999999", "complete recordings (one file, right name, folder "
                                                              "and session, both streams with 999999999 frames, "
                                                              "content not shared): 0")):
            with self.subTest(option=option, value=value):
                code, lines, err = self.run_main([files, "--subjects"] + SUBJECTS + [option, value])
                self.assertEqual((code, err), (1, ""))
                self.assertIn(line, lines)
        for option, value, message in (("--sessions", "1001", "not an integer from 1 to 1000"),
                                       ("--shots", "1001", "not an integer from 1 to 1000"),
                                       ("--sessions", DIGITS, "not an integer from 1 to 1000"),
                                       ("--shots", DIGITS, "not an integer from 1 to 1000"),
                                       ("--frames", "1000000000", "not a positive integer of at most 9 digits"),
                                       ("--frames", DIGITS, "not a positive integer of at most 9 digits")):
            with self.subTest(option=option, value=value[:12]):
                result = subprocess.run([sys.executable, "-I", "-B", os.path.join(HERE, "check_structure.py"), files,
                                         "--subjects", "X01", option, value], cwd=self.tmp, env=clean_env(),
                                        capture_output=True, text=True, timeout=60)
                self.assertEqual((result.returncode, result.stdout), (2, ""))
                self.assertIn(f"error: argument {option}: {message}: '{value}'", result.stderr)
                self.assertNotIn("Traceback", result.stderr)

    # subjects missing from both tables, manifest counts, subject order
    def test_subject_missing_from_both_tables_is_seen_only_with_subjects(self):
        recordings, _ = make_dummy.build("valid")
        manifest = self.write("recordings.csv", [row for row in recordings if row[1] != "X07"])
        rows = [row for row in self.rows if row[1] != "X07"]
        lines = self.assert_problems(rows, [], source=["--recordings", manifest])
        self.assertIn("expected recordings: 36 (6 subjects x 3 sessions x 2 shots)", lines)
        lines = self.assert_problems(rows, ["MISSING_SUBJECT subject=X07 files_missing=6"])
        self.assertIn("expected recordings: 42 (7 subjects x 3 sessions x 2 shots)", lines)

    def test_manifest_recording_with_two_subjects_does_not_count(self):
        recordings, _ = make_dummy.build("valid")
        depth = next(row for row in recordings if row[0] == "X03_s2_v1" and row[4] == "depth")
        depth[1] = "X04"
        rows = []
        for line, values in enumerate(recordings[1:], 2):
            row = dict(zip(check_manifest.RECORDING_COLUMNS, values))
            row[None] = False
            rows.append((line, row))
        counts = check_structure.manifest_counts(rows)
        self.assertEqual((counts["X03"], counts["X04"]), (5, 6))
        manifest = self.write("recordings.csv", recordings)
        self.assert_problems(self.rows, ["COUNT_MISMATCH subject=X03 complete=6 manifest=5"],
                             source=["--recordings", manifest])

    def test_subject_identifier_not_valid_utf8(self):
        files = self.write("files.csv", self.rows)
        self.assertEqual(self.run_main([files, "--subjects", "X01", "\udcff"]),
                         (2, [], "ERROR: subject identifier not valid UTF-8\n"))
        if os.name != "posix":
            self.skipTest("byte arguments are passed only on POSIX systems")
        result = subprocess.run([os.fsencode(sys.executable), b"-I", b"-B",
                                 os.fsencode(os.path.join(HERE, "check_structure.py")), b"files.csv",
                                 b"--subjects", b"X01", b"\xff"], cwd=self.tmp, capture_output=True)
        self.assertEqual((result.returncode, result.stdout), (2, b""))
        self.assertEqual(result.stderr, b"ERROR: subject identifier not valid UTF-8\n")

    def test_subject_order_does_not_depend_on_the_hash_seed(self):
        recordings, _ = make_dummy.build("valid")
        extra = ("X10", "X9", "X100", "X8", "X09", "Y2", "Y1")
        recordings += [[f"{subject}_s1_v1", subject, "s1", "bona_fide", modality, "300"]
                       for subject in extra for modality in ("rgb", "depth")]
        manifest = self.write("recordings.csv", recordings)
        files = self.write("files.csv", self.rows)
        order = ["X8", "X09", "X9", "X10", "X100", "Y1", "Y2"]
        expected = ([f"MISSING_SUBJECT subject={subject} files_missing=6" for subject in order]
                    + [f"COUNT_MISMATCH subject={subject} complete=0 manifest=1" for subject in order])
        for seed in ("0", "1", "2", "3", "4"):
            with self.subTest(seed=seed):
                env = clean_env()
                env["PYTHONHASHSEED"] = seed  # read because -I is not given
                result = subprocess.run([sys.executable, "-B", os.path.join(HERE, "check_structure.py"), files,
                                         "--recordings", manifest] + GRID,
                                        cwd=self.tmp, env=env, capture_output=True, text=True)
                self.assertEqual(self.problems(result.stdout.splitlines()), expected)

    def test_helpers_are_shared_with_the_manifest_check(self):
        self.assertIs(check_structure.read_table, check_manifest.read_table)
        self.assertIs(check_structure.natural_key, check_manifest.natural_key)
        self.assertEqual(check_structure.CODES[:2], ("INVALID_VALUE", "DUPLICATE_ROW"))

    def test_command_line_from_another_directory(self):
        env = clean_env()
        make = subprocess.run([sys.executable, "-I", "-B", os.path.join(HERE, "make_dummy_structure.py"), "out",
                               "--case", "missing-file"], cwd=self.tmp, env=env, capture_output=True, text=True)
        self.assertEqual((make.returncode, make.stdout), (0, "case missing-file: wrote files.csv (41 rows)\n"))
        result = subprocess.run([sys.executable, "-I", "-B", os.path.join(HERE, "check_structure.py"),
                                 os.path.join("out", "files.csv"), "--subjects"] + SUBJECTS + GRID,
                                cwd=self.tmp, env=env, capture_output=True, text=True)
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertEqual(result.stdout.splitlines()[0], "MISSING_FILE subject=X03 session=2 shot=1")


class MakeDummyStructureTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = self._tmp.name

    def tearDown(self):
        self._tmp.cleanup()

    def run_dummy(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = make_dummy_structure.main(argv)
        return code, out.getvalue(), err.getvalue()

    def test_build_is_deterministic_and_at_the_scale_of_the_manifest_example(self):
        rows = make_dummy_structure.build("valid")
        self.assertEqual(rows, make_dummy_structure.build("valid"))
        self.assertEqual(len(rows) - 1, len(make_dummy.SUBJECTS) * 3 * make_dummy.VIDEOS_PER_SESSION)
        self.assertEqual(len({row[6] for row in rows[1:]}), 42)
        self.assertTrue(all(check_structure.SHA256.fullmatch(row[6]) for row in rows[1:]))
        self.assertEqual(rows[1], ["X01/session1/X01_1_1.hdf5", "X01", "1", "1", "300", "300",
                                   make_dummy_structure.invented_checksum("X01_1_1.hdf5")])
        with self.assertRaises(ValueError):
            make_dummy_structure.build("other")

    def test_rerun_replaces_the_file_with_identical_content(self):
        out_dir = os.path.join(self.tmp, "out")
        contents = []
        for _ in range(2):
            self.assertEqual(self.run_dummy([out_dir, "--case", "copied-file"]),
                             (0, "case copied-file: wrote files.csv (42 rows)\n", ""))
            with open(os.path.join(out_dir, "files.csv"), "rb") as handle:
                contents.append(handle.read())
        self.assertEqual(contents[0], contents[1])
        self.assertTrue(contents[0].startswith(b"path,subject_id,session,shot,rgb_frames,depth_frames,sha256\n"))
        self.assertEqual(os.listdir(out_dir), ["files.csv"])

    def test_output_paths_that_cannot_be_written(self):
        plain = os.path.join(self.tmp, "plain")
        with open(plain, "wb") as handle:
            handle.write(b"keep\n")
        blocked = os.path.join(self.tmp, "blocked")
        os.makedirs(os.path.join(blocked, "files.csv"))
        for target, message in ((plain, "plain: exists and is not a directory"),
                                (blocked, "files.csv: exists and is not a regular file")):
            with self.subTest(target=os.path.basename(target)):
                self.assertEqual(self.run_dummy([target]), (2, "", f"ERROR: {message}\n"))
        with open(plain, "rb") as handle:
            self.assertEqual(handle.read(), b"keep\n")
        self.assertEqual(os.listdir(blocked), ["files.csv"])

    def test_empty_output_folder_name(self):
        self.assertEqual(self.run_dummy([""]), (2, "", "ERROR: empty output folder name\n"))
        self.assertEqual(os.listdir(self.tmp), [])

    @unittest.skipUnless(SYMBOLIC_LINKS, "symbolic links cannot be created here")
    def test_inventory_output_that_is_a_symbolic_link(self):
        linked = os.path.join(self.tmp, "linked")
        os.mkdir(linked)
        os.symlink(os.path.join(self.tmp, "target"), os.path.join(linked, "files.csv"))
        self.assertEqual(self.run_dummy([linked]), (2, "", "ERROR: files.csv: exists and is not a regular file\n"))
        self.assertTrue(os.path.islink(os.path.join(linked, "files.csv")))

    def test_failed_write_keeps_the_previous_file_and_no_temporary(self):
        out_dir = os.path.join(self.tmp, "out")
        os.mkdir(out_dir)
        with open(os.path.join(out_dir, "files.csv"), "wb") as handle:
            handle.write(b"old\n")
        with mock.patch("os.replace", side_effect=OSError("busy")):
            self.assertEqual(self.run_dummy([out_dir]), (2, "", "ERROR: files.csv: cannot write: OSError\n"))
        self.assertEqual(os.listdir(out_dir), ["files.csv"])
        with open(os.path.join(out_dir, "files.csv"), "rb") as handle:
            self.assertEqual(handle.read(), b"old\n")


class OutputEncodingTest(unittest.TestCase):
    """Output redirected with an encoding that lacks a character (as cp1252 on Windows): escapes, no traceback."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = self._tmp.name
        self.env = clean_env()
        self.env["PYTHONIOENCODING"] = "cp1252"  # read because -I is not given

    def tearDown(self):
        self._tmp.cleanup()

    def run_script(self, script, *arguments):
        result = subprocess.run([sys.executable, "-B", os.path.join(HERE, script)] + list(arguments),
                                cwd=self.tmp, env=self.env, capture_output=True)
        self.assertEqual(result.stderr, b"")
        return result.returncode, result.stdout.decode("ascii").splitlines()

    def recordings(self):
        recordings, folds = make_dummy.build("valid")
        for row in recordings[1:] + folds[1:]:
            row[1] = row[1].replace("X01", "\u0416")
        make_dummy.write_csv(os.path.join(self.tmp, "recordings.csv"), recordings)
        make_dummy.write_csv(os.path.join(self.tmp, "folds.csv"), folds)

    def test_check_structure(self):
        rows = make_dummy_structure.build("valid")
        rows[1][0] = rows[1][0].replace("X01_1_1", "\u0416_1_1")
        make_dummy.write_csv(os.path.join(self.tmp, "files.csv"), rows)
        code, lines = self.run_script("check_structure.py", "files.csv", "--subjects", "X01", "\u0416", "--shots",
                                      "2", "--sessions", "1")
        self.assertEqual(code, 1)
        self.assertIn("NAME_MISMATCH path=X01/session1/\\u0416_1_1.hdf5 field=subject name=\\u0416 inventory=X01",
                      lines)
        self.assertIn("MISSING_SUBJECT subject=\\u0416 files_missing=2", lines)

    def test_check_manifest(self):
        self.recordings()
        code, lines = self.run_script("check_manifest.py", "recordings.csv", "folds.csv")
        self.assertEqual((code, lines[-1]), (0, "RESULT: OK"))
        self.assertIn("subjects: 7", lines)
        folds = os.path.join(self.tmp, "folds.csv")
        with open(folds, encoding="utf-8") as handle:
            text = handle.read()
        with open(folds, "w", encoding="utf-8", newline="") as handle:
            handle.write(text.replace("\u0416,train", "\u0416,dev", 1))
        code, lines = self.run_script("check_manifest.py", "recordings.csv", "folds.csv")
        self.assertEqual(code, 1)
        self.assertTrue(any("subject=\\u0416" in line for line in lines), lines)

    def test_make_folds(self):
        code, lines = self.run_script("make_folds.py", "\u0416.csv", "--subjects", "A", "\u0416", "C")
        self.assertEqual((code, lines), (0, ["wrote \\u0416.csv: 3 subjects, 3 folds, each with 1 train, 1 dev, "
                                             "1 test"]))

    def test_make_dummy_structure(self):
        code, lines = self.run_script("make_dummy_structure.py", "\u0416")
        self.assertEqual((code, lines), (0, ["case valid: wrote files.csv (42 rows)"]))


class ForgedLineTest(unittest.TestCase):
    """Text from the command line is printed escaped by every script of this file: a line break in it cannot add a
    line that starts with RESULT: or SUMMARY (the real output of each script is checked)."""

    def test_line_break_in_any_argument_cannot_add_a_report_line(self):
        with tempfile.TemporaryDirectory() as tmp:
            make_dummy.write_csv(os.path.join(tmp, "files.csv"), make_dummy_structure.build("valid"))
            make_dummy.write_csv(os.path.join(tmp, "recordings.csv"), make_dummy.build("valid")[0])
            given = ["files.csv", "--subjects"] + SUBJECTS
            result = assert_no_forged_line(self, "check_structure.py", given + GRID, tmp, True)
            self.assertEqual(result.returncode, 0)
            for text in FORGED:
                # The inputs with a line break in their name are never created (cannot read), so that the test
                # runs on every system.
                runs = (("check_structure.py", True, [text, "--subjects"] + SUBJECTS),
                        ("check_structure.py", True, ["files.csv", "--recordings", text]),
                        ("check_structure.py", True, ["files.csv", "--subjects", text]),
                        ("check_structure.py", True, ["files.csv", "--subjects", text, text]),
                        ("check_structure.py", True, given + ["--layout", text]),
                        ("check_structure.py", True, given + ["--layout", "{" + text + "}"]),
                        ("check_structure.py", True, given + ["--sessions", text]),
                        ("check_structure.py", True, given + ["--shots", text]),
                        ("check_structure.py", True, given + ["--frames", text]),
                        ("check_structure.py", True, given + ["--" + text]),
                        ("check_structure.py", True, ["files.csv", text, "--subjects"] + SUBJECTS),
                        ("make_dummy_structure.py", False, [text]),
                        ("make_dummy_structure.py", False, ["out", "--case", text]),
                        ("make_dummy_structure.py", False, ["out", "--" + text]),
                        ("make_dummy_structure.py", False, ["out", text]),
                        ("make_dummy_structure.py", False, [os.path.join("files.csv", text)]))
                for script, report, argv in runs:
                    with self.subTest(script=script, argv=argv):
                        assert_no_forged_line(self, script, argv, tmp, report)


EXAMPLES = 9  # examples 10 to 18 of the structure check section of README.md


class ReadmeExamplesTest(unittest.TestCase):
    """The commands of the structure check section of README.md give exactly the output and exit code shown."""

    def examples(self):
        with open(os.path.join(HERE, "README.md"), encoding="utf-8") as handle:
            text = handle.read()
        section = text.split("\n## Structure check")[1].split("\n## ")[0]
        found = re.findall(r"exit code (\d):\n\n```\n\$ ([^\n]*)\n(.*?)```", section, re.S)
        self.assertEqual([number for number, _ in re.findall(r"\n(\d+)\. ([^\n]*)exit code \d:\n", section)],
                         [str(number) for number in range(10, 10 + EXAMPLES)])
        self.assertEqual(len(found), EXAMPLES)
        return found

    def test_readme_examples_match_the_real_output(self):
        env = clean_env()
        with tempfile.TemporaryDirectory() as tmp:
            for exit_code, command, output in self.examples():
                with self.subTest(command=command):
                    stdout, code = "", None
                    for part in command.split(" && "):
                        argv = shlex.split(part)
                        self.assertEqual(argv[:2], ["python", "-B"])
                        argv = [sys.executable, "-I", "-B", os.path.join(HERE, argv[2])] + argv[3:]
                        result = subprocess.run(argv, cwd=tmp, env=env, capture_output=True, text=True)
                        stdout += result.stdout
                        code = result.returncode
                        self.assertEqual(result.stderr, "")
                        if code:
                            break
                    self.assertEqual((stdout, code), (output, int(exit_code)))


if __name__ == "__main__":
    unittest.main()
