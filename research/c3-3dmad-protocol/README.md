Protocol: `PROTOCOL.md`. Sources: `SOURCES.md`. Card C3.

# Structure check, manifest check and cyclic folds: paired RGB / measured depth, leave one subject out (example on invented data)

A small runnable example of the manifest check required by the protocol, which compares RGB, measured depth and their
fusion on the same recordings of a dataset where RGB and depth are captured together, and of the generator of the
fold table. The check reads two tables and reports every recording without both modalities, every subject placed in
more than one of train, dev and test within a fold, a fold set that is not a complete leave-one-subject-out set,
train and dev groups that are not balanced (per subject over the folds, and in size within each fold) and folds that
do not follow the cyclic rule of the protocol, plus the related consistency problems listed below. A third script,
run first with the list of subjects (before the manifest is built) and again with the manifest, checks an inventory
of the files against the expected structure of subjects, sessions, recordings and folders (section "Structure
check").

**The example uses invented data only.** It does not read any real dataset, image or score and computes no metric.
The identifiers (subjects `X01`–`X07`, recordings such as `X01_s1_v1`) are invented. The structure imitates the
documented one (3 sessions, the third with attacks, 300 frames per recording) on a smaller scale (7 subjects,
2 recordings per session); no value comes from the real files.

## Files

| File | Content |
|---|---|
| `check_manifest.py` | The check: `python -B check_manifest.py RECORDINGS_CSV FOLDS_CSV [--rule cyclic\|any]` |
| `make_folds.py` | Writes the fold table with the cyclic rule: `python -B make_folds.py OUTPUT_CSV (--recordings RECORDINGS_CSV \| --subjects ID [ID ...])` |
| `make_dummy.py` | Writes the invented `recordings.csv` and `folds.csv`: `python -B make_dummy.py OUTPUT_DIR [--case valid\|missing-pair\|two-groups\|missing-fold\|duplicate-fold\|first-last]` |
| `check_structure.py` | The structure check of the inventory of the files: `python -B check_structure.py FILES_CSV (--recordings RECORDINGS_CSV \| --subjects ID [ID ...]) [--layout PATTERN] [--sessions 3] [--shots 5] [--frames 300]` |
| `make_dummy_structure.py` | Writes the invented `files.csv`: `python -B make_dummy_structure.py OUTPUT_DIR [--case valid\|missing-file\|duplicate-file\|copied-file\|wrong-session\|wrong-folder\|missing-stream\|missing-session]` |
| `PROTOCOL.md` | The protocol (draft for review) |
| `SOURCES.md` | The public sources the protocol rests on, and the checks still open |
| `test_check_manifest.py` | Unit tests of the manifest check and of the fold table (temporary files only) |
| `test_check_structure.py` | Unit tests of the structure check, and of the examples of its section below (temporary files only) |
| `SHA256SUMS` | SHA-256 of every other file of this folder |

## Input format

`recordings.csv`, one row per recording and modality:
`recording_id, subject_id, session, label, modality, n_frames`, with `label` in {`bona_fide`, `attack`},
`modality` in {`rgb`, `depth`} and `n_frames` a positive integer of at most 9 digits. For attack recordings
`subject_id` is the identity of the mask (the person the mask represents), so a subject whose mask is attacked is
kept on the same side of the split as their bona fide recordings.

`folds.csv`, one row per fold and subject: `fold, subject_id, group`, with `group` in {`train`, `dev`, `test`}.
Fold labels are free text (numbers or not), compared after removing surrounding whitespace: ` 3` and `3` are the
same fold, `3` and `03` two different folds; their natural order is used only for the report.

Values are compared after removing surrounding whitespace; extra columns are ignored. Files are read as UTF-8.
Identifiers and fold labels are sorted in natural order (`X2` before `X10`; only the ASCII digits 0–9 count as
numbers); labels with the same numbers, such as `S01` and `S1`, are distinct and ordered by their text, so every
order in the output is fixed.

## Cyclic folds

`make_folds.py` takes the distinct `subject_id` values of a recordings file (or a list of identifiers), sorts them
in natural order and places them on a circle. Fold *k* tests subject *k*; the (N−1)/2 subjects that follow it on
the circle (after the last comes the first) are train, the other (N−1)/2 dev. Every subject is then (N−1)/2 times
in train, (N−1)/2 in dev and once in test, and every fold has (N−1)/2 subjects in train and as many in dev: 8, 8
and 1 with the 17 subjects of the protocol, 3, 3 and 1 with the 7 invented subjects here. Folds are numbered 1 to N
and the rows are written in fold and subject order, so the same subjects give the same file whatever their order in
the input. The rule is written once, as `cyclic_groups` in `check_manifest.py`: `make_folds.py` builds its tables
with it, `make_dummy.py` uses `make_folds.py` for the folds of its valid case, and the check compares every fold
with it. The authors' scripts (D9 of `SOURCES.md`) use another rule, the `first-last` case of `make_dummy.py`
(example 6 below); the protocol uses the cyclic rule, for its balanced roles, as the supervisor asked on 12 December
2026 if no official lists were available (none was found, `SOURCES.md`) and confirmed on 15 December 2026
(`PROTOCOL.md`). A table built with the authors' rule is unbalanced by design and fails
the check with either `--rule` value (`UNBALANCED_ROLES`, example 6); keeping that rule would need a third value
of `--rule`.

- With `--recordings`, every row with a `subject_id` is used, valid or not: run `check_manifest.py` afterwards. A
  row with an empty `subject_id` is an error.
- With `--subjects`, an identifier given twice (after removing surrounding whitespace), an empty one or one that is
  not valid UTF-8 is an error.
- From either source, an identifier with a control or invisible format character (a line break inside quotes, or
  U+200B, for example) is an error.
- N must be odd and at least 3.
- The output must be a file name (not ending with a path separator) and is never the input file (same path,
  symbolic or hard link); if it already exists, it must be a regular file (not a folder or a symbolic link); its
  folder must exist. It is written to a temporary file in the same folder and then renamed over the output, so the
  output is either written in full or left as it was.
- `make_dummy.py` creates `OUTPUT_DIR` if it is missing and refuses one that is not a folder. It writes both files
  to temporary files first and renames them over `recordings.csv` and `folds.csv` only after both have been written:
  each file is written in full or not at all, and if writing either temporary file fails, neither existing file
  changes. If renaming the second file fails, the first one has already been replaced.
- Every check is made before any file is written. On any failure the message goes to standard error, no temporary
  file is left and the exit code is 2. Messages name files by their last path component only.
- `check_manifest.py` checks the rule itself (`NOT_CYCLIC`), so a table written by `make_folds.py` from the same
  subjects passes whatever its fold labels and row order. The order on the circle is always the natural order of
  the identifiers.

## Usage

Python 3.9 or later (run with 3.9 and 3.11 on macOS, with 3.12 on Linux and on Windows), standard library only, no
network, no data. `-B` keeps Python from writing `__pycache__/` into this folder. Each `make_dummy.py` command
writes the two invented files into `example/` under the current directory and checks them; command 9 writes
`folds17.csv` (delete both afterwards). Output copied from a real run:

1. Valid case, exit code 0:

```
$ python -B make_dummy.py example --case valid && python -B check_manifest.py example/recordings.csv example/folds.csv
case valid: wrote recordings.csv (84 rows) and folds.csv (49 rows)
SUMMARY
recordings: 42 (bona_fide 28, attack 14, conflicting label 0; valid rows 84)
complete recordings (both modalities, no duplicate, no mismatch): 42
subjects: 7
folds: 7
fold set: one test subject per fold yes, every subject tested once yes, train/dev balanced yes, cyclic rule yes
problems by code: none
RESULT: OK
```

2. One recording without its depth row, exit code 1:

```
$ python -B make_dummy.py example --case missing-pair && python -B check_manifest.py example/recordings.csv example/folds.csv
case missing-pair: wrote recordings.csv (83 rows) and folds.csv (49 rows)
MISSING_PAIR recording=X03_s2_v1 subject=X03 present=rgb missing=depth
SUMMARY
recordings: 42 (bona_fide 28, attack 14, conflicting label 0; valid rows 83)
complete recordings (both modalities, no duplicate, no mismatch): 41
subjects: 7
folds: 7
fold set: one test subject per fold yes, every subject tested once yes, train/dev balanced yes, cyclic rule yes
problems by code: MISSING_PAIR 1
RESULT: 1 problem(s)
```

3. One subject in two groups of the same fold (the fold set is still complete; the balance checks wait), exit code 1:

```
$ python -B make_dummy.py example --case two-groups && python -B check_manifest.py example/recordings.csv example/folds.csv
case two-groups: wrote recordings.csv (84 rows) and folds.csv (50 rows)
SUBJECT_IN_TWO_GROUPS fold=1 subject=X04 groups=train,test
SUMMARY
recordings: 42 (bona_fide 28, attack 14, conflicting label 0; valid rows 84)
complete recordings (both modalities, no duplicate, no mismatch): 42
subjects: 7
folds: 7
fold set: one test subject per fold yes, every subject tested once yes, train/dev balanced not checked, cyclic rule not checked
problems by code: SUBJECT_IN_TWO_GROUPS 1
RESULT: 1 problem(s)
```

4. Fold 3 removed (all its rows), exit code 1:

```
$ python -B make_dummy.py example --case missing-fold && python -B check_manifest.py example/recordings.csv example/folds.csv
case missing-fold: wrote recordings.csv (84 rows) and folds.csv (42 rows)
SUBJECT_NEVER_TESTED subject=X03
SUMMARY
recordings: 42 (bona_fide 28, attack 14, conflicting label 0; valid rows 84)
complete recordings (both modalities, no duplicate, no mismatch): 42
subjects: 7
folds: 6
fold set: one test subject per fold yes, every subject tested once no, train/dev balanced not checked, cyclic rule not checked
problems by code: SUBJECT_NEVER_TESTED 1
RESULT: 1 problem(s)
```

5. Fold 3 copied with the number 8, exit code 1:

```
$ python -B make_dummy.py example --case duplicate-fold && python -B check_manifest.py example/recordings.csv example/folds.csv
case duplicate-fold: wrote recordings.csv (84 rows) and folds.csv (56 rows)
SUBJECT_TESTED_MORE_THAN_ONCE subject=X03 folds=3,8 same_assignment=yes
SUMMARY
recordings: 42 (bona_fide 28, attack 14, conflicting label 0; valid rows 84)
complete recordings (both modalities, no duplicate, no mismatch): 42
subjects: 7
folds: 8
fold set: one test subject per fold yes, every subject tested once no, train/dev balanced not checked, cyclic rule not checked
problems by code: SUBJECT_TESTED_MORE_THAN_ONCE 1
RESULT: 1 problem(s)
```

6. The rule of the authors' scripts, D9 of `SOURCES.md`, also used in draft v0.1 (of the other subjects in order, the first half train, the rest dev), exit code 1:

```
$ python -B make_dummy.py example --case first-last && python -B check_manifest.py example/recordings.csv example/folds.csv
case first-last: wrote recordings.csv (84 rows) and folds.csv (49 rows)
UNBALANCED_ROLES subject=X01 train=6 dev=0
UNBALANCED_ROLES subject=X02 train=6 dev=0
UNBALANCED_ROLES subject=X03 train=6 dev=0
UNBALANCED_ROLES subject=X05 train=0 dev=6
UNBALANCED_ROLES subject=X06 train=0 dev=6
UNBALANCED_ROLES subject=X07 train=0 dev=6
SUMMARY
recordings: 42 (bona_fide 28, attack 14, conflicting label 0; valid rows 84)
complete recordings (both modalities, no duplicate, no mismatch): 42
subjects: 7
folds: 7
fold set: one test subject per fold yes, every subject tested once yes, train/dev balanced no, cyclic rule not checked
problems by code: UNBALANCED_ROLES 6
RESULT: 6 problem(s)
```

7. The fold table rebuilt from the recordings with the cyclic rule (after the previous command), exit code 0:

```
$ python -B make_folds.py example/folds.csv --recordings example/recordings.csv && python -B check_manifest.py example/recordings.csv example/folds.csv
wrote folds.csv: 7 subjects, 7 folds, each with 3 train, 3 dev, 1 test
SUMMARY
recordings: 42 (bona_fide 28, attack 14, conflicting label 0; valid rows 84)
complete recordings (both modalities, no duplicate, no mismatch): 42
subjects: 7
folds: 7
fold set: one test subject per fold yes, every subject tested once yes, train/dev balanced yes, cyclic rule yes
problems by code: none
RESULT: OK
```

8. An even number of subjects (message on standard error, no file written), exit code 2:

```
$ python -B make_folds.py example/even.csv --subjects X01 X02 X03 X04
ERROR: 4 subject(s): the cyclic rule needs an odd number of subjects, at least 3
```

9. The fold table of the protocol, for 17 subjects numbered 1 to 17, exit code 0:

```
$ python -B make_folds.py folds17.csv --subjects 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17
wrote folds17.csv: 17 subjects, 17 folds, each with 8 train, 8 dev, 1 test
```

Folds 1 and 17 as written in `folds17.csv` (fold 17 shows the turn after the last subject):

| fold | test | train | dev |
|---|---|---|---|
| 1 | 1 | 2, 3, 4, 5, 6, 7, 8, 9 | 10, 11, 12, 13, 14, 15, 16, 17 |
| 17 | 17 | 1, 2, 3, 4, 5, 6, 7, 8 | 9, 10, 11, 12, 13, 14, 15, 16 |

Tests: `python -B -m unittest discover -s . -p "test_*.py"` from this directory (187 tests: 113 in
`test_check_manifest.py`, 74 in `test_check_structure.py`). On a POSIX system none is skipped for a normal user; run
as the superuser, `test_output_folder_not_writable` is skipped, because the superuser can write to any folder.
Outside POSIX systems three are skipped: `test_output_folder_not_writable` and the two
`test_subject_identifier_not_valid_utf8`, one in each file (their part with byte arguments; the part before it still
runs). Where symbolic links cannot be created (for example on Windows without the privilege to create them), four
more are skipped: `test_output_file_that_is_a_symbolic_link`, `test_output_is_a_symbolic_link_to_the_input`,
`test_output_that_is_a_symbolic_link` and `test_inventory_output_that_is_a_symbolic_link`.

The invented valid case has 7 subjects, sessions `s1` and `s2` with bona fide recordings and `s3` with attacks,
2 recordings per session and both modalities, and the cyclic folds of `make_folds.py`. This is a reduced
leave-one-out split: 3 subjects in train, 3 in dev and 1 in test per fold, where the protocol has 8, 8 and 1.

## Problem codes

Every problem found is reported, one per line, as `CODE key=value ...`, in a fixed order that does not depend on
the row order of the files; the check does not stop at the first. Only the balance checks (`UNBALANCED_ROLES`,
`UNEQUAL_GROUPS`) and the rule check (`NOT_CYCLIC`) wait until the structure of the folds and their coverage are
clean, because before that their counts are not defined (see below). Exit codes: 0 no problem, 1 problems found, 2
input unusable (file missing or unreadable, empty, without data rows, missing a required column or with a required
column repeated in the header; message on standard error) or a command line not accepted, such as a `--rule` other
than `cyclic` or `any`, or an abbreviated option such as `--ru` (usage message on standard error; the five scripts
accept options only in full). If `--rule` is given more than once, the last value counts. A file name or other
text from the command line with a control or invisible format character is printed escaped, in report lines and in
the messages of all five scripts alike, as in `file='f\nx.csv'`.

| Code | Meaning |
|---|---|
| `INVALID_VALUE` | Empty field, value outside the allowed set (`label`, `modality`, `group`), `n_frames` not a positive integer (`not_positive_integer`) or with more than 9 digits (`more_than_9_digits`), a control or invisible format character in any field (a line break inside quotes, or U+200B, U+202E, U+FEFF, a soft hyphen; reason `control_character` for both), or a row with more fields than the header; gives file, line and column. The row is left out of the other checks, so its partner may also appear as `MISSING_PAIR`. |
| `DUPLICATE_ROW` | More than one row for the same recording and modality (or the same fold, subject and group); gives the lines. A recording with duplicate rows is not compared for `PAIR_MISMATCH`, so the result does not depend on which duplicate is read first. |
| `MISSING_PAIR` | A recording has only one of the two modalities; gives the one present, the one missing and every `subject_id` found in its rows. |
| `PAIR_MISMATCH` | The RGB and depth rows of a recording differ in `subject_id`, `session`, `label` or `n_frames`; one line per field. Checked only when each modality has exactly one row. |
| `SUBJECT_IN_TWO_GROUPS` | In one fold a subject is in more than one group; gives fold, subject and groups. |
| `SUBJECT_UNASSIGNED` | A subject with recordings is not assigned in a fold. |
| `UNKNOWN_SUBJECT` | A subject listed in a fold has no recordings. |
| `EMPTY_GROUP` | A fold has no subject in train, dev or test. |
| `MISSING_CLASS` | In a fold the dev or test group has no bona fide or no attack recording: thresholds are fixed on dev, and APCER and BPCER need both classes. Only complete recordings count: both modalities, one row each, no `PAIR_MISMATCH`; a recording reported as `MISSING_PAIR`, `DUPLICATE_ROW` or `PAIR_MISMATCH` does not provide a class. Not reported for an empty group (see `EMPTY_GROUP`). |
| `SEVERAL_TEST_SUBJECTS` | A fold has more than one test subject; gives the fold and the subjects. |
| `SUBJECT_NEVER_TESTED` | A subject with recordings is the test subject of no fold (for example, a fold removed, or a fold whose test group is empty). |
| `SUBJECT_TESTED_MORE_THAN_ONCE` | A subject is the test subject of more than one fold (for example, a fold copied with another number); gives the folds and `same_assignment=yes` if those folds assign every subject to the same group, `no` otherwise. |
| `UNBALANCED_ROLES` | Over the whole fold set a subject is not in train as many times as in dev; gives both counts. With N subjects both should be (N−1)/2. |
| `UNEQUAL_GROUPS` | A fold does not have as many subjects in train as in dev; gives both sizes. With N subjects both should be (N−1)/2. |
| `NOT_CYCLIC` | A fold does not follow the cyclic rule for its test subject; gives the fold and the misplaced subjects, those whose group differs from the one the rule gives (the fold label does not matter). Not checked with `--rule any`. |

The last six codes check the fold set as a whole and assume leave one subject out. A subject counts when it has at
least one valid row in `recordings.csv`; the test subject of a fold is a subject whose only group in that fold is
`test`. `SEVERAL_TEST_SUBJECTS`, `SUBJECT_NEVER_TESTED` and `SUBJECT_TESTED_MORE_THAN_ONCE` are always checked (a
fold with several test subjects counts for each of them; a subject in `train` and `test` of the same fold is
`SUBJECT_IN_TWO_GROUPS` and is not its test subject, so the subject meant for that fold is also reported as
`SUBJECT_NEVER_TESTED`; an unknown subject does not count for `SUBJECT_NEVER_TESTED` and
`SUBJECT_TESTED_MORE_THAN_ONCE`, but is listed by `SEVERAL_TEST_SUBJECTS`). `UNBALANCED_ROLES` (in subject order)
and `UNEQUAL_GROUPS` (in fold order) are checked only if no fold has `SUBJECT_IN_TWO_GROUPS`, `SUBJECT_UNASSIGNED`,
`UNKNOWN_SUBJECT`, `EMPTY_GROUP` or `SEVERAL_TEST_SUBJECTS` and every subject is tested once: only then does every
fold assign every subject to exactly one group (a removed or repeated fold would make the counts differ anyway).
The two are both needed: moving subjects between train and dev of two folds can keep every subject balanced and
leave unequal groups, and the rule of the authors' scripts (example 6) has equal groups but unbalanced subjects.
With an even N neither can hold, so every subject and every fold is reported. `NOT_CYCLIC` (in fold order) is
checked last, only if the balance checks found nothing too: balanced, equal-sized folds can still differ from the
rule, for example when two subjects exchange train and dev in one fold and back in another. With `--rule any` (for
a balanced fold table built with another rule) it is not checked. The summary line `fold set:` gives `yes` or `no`
for the first two steps, `yes`, `no` or `not checked` for the balance, and `yes`, `no`, `not checked` or
`not required` (with `--rule any`) for the cyclic rule. `one test subject per fold` is `no` also when a fold has no
test subject or only an unknown one; that fold is then reported as `EMPTY_GROUP`, `SUBJECT_IN_TWO_GROUPS` or
`UNKNOWN_SUBJECT`. Renumbered folds, folds with non-numeric labels and two folds that swap their numbers are valid
if the set is complete, balanced and cyclic; a fold whose train and dev groups are swapped leaves the set complete
but not balanced (swapped in every fold, they give the mirror rule, which is balanced but reported as `NOT_CYCLIC`
in every fold, and passes only with `--rule any`).

The summary gives the number of recordings (distinct `recording_id`) split into bona fide, attack and conflicting
label (rows of the same recording with different labels), so the three counts add up to the total; the number of
valid rows; the number of complete recordings; subjects and folds; the state of the fold set checks; and the number
of problems per code; the last line is `RESULT: OK` or `RESULT: n problem(s)`.

## Structure check

`check_structure.py` checks that the files of the dataset have the expected structure: every subject with every
session and every recording, one file per recording, the files of a session in its folder, both streams (colour and
depth) with the expected number of frames, no content stored twice. It reads a table, the inventory of the files,
with one row per file found; it does not open any file. The documented structure (D5 of `SOURCES.md`) is
17 subjects × 3 sessions × 5 recordings, 255 recordings of 300 frames: these are the defaults (`--sessions 3
--shots 5 --frames 300`; `--sessions` and `--shots` from 1 to 1000, `--frames` a positive integer of at most 9
digits); the invented example has 7 subjects and 2 recordings per session (`--shots 2`). That each recording is one
HDF5 file holding colour, depth and eye positions (D3) and that its name is `<subject>_<session>_<shot>.hdf5` (D7)
are read in the code of the database interface, not checked on the files; the folders, the names of the datasets
inside a file and the frame counts of the real files are not known (open checks in `SOURCES.md`). The program that
will list the real files and write the inventory is not part of this version. The protocol runs the check twice:
first with `--subjects` and the 17 identifiers, before the manifest is built, then with `--recordings` on the
manifest, to compare the counts (`PROTOCOL.md`).

`files.csv`, one row per file found: `path, subject_id, session, shot, rgb_frames, depth_frames, sha256`.

- `path`: the relative path of the file as found, with `/` or `\` as separators. Its base name must be
  `<subject>_<session>_<shot>.hdf5`; its folder is checked as described under "Folders" below (the invented folders
  are `<subject>/session<n>/`).
- `subject_id`, `session`, `shot`: the recording the inventory attributes the file to, however the program that
  writes the inventory reads it (from the folder, from the name or from a list); `session` and `shot` are positive
  integers of at most 9 digits.
- `rgb_frames`, `depth_frames`: the frames found in each stream of the file, at most 9 digits; empty or `0` means
  the stream is absent.
- `sha256`: the SHA-256 of the file content, 64 lower-case hexadecimal digits.

The expected recordings are every subject × sessions 1 to `--sessions` × shots 1 to `--shots`. The subjects are
given with `--subjects` or are the distinct `subject_id` values of a recordings CSV given with `--recordings`, as in
`make_folds.py` (every row with a `subject_id`; an empty one, an identifier given twice or a CSV without the columns
of `recordings.csv` is an error, exit code 2). With `--recordings`, the number of complete recordings of each subject
is also compared with the number of recordings of that subject in the CSV that have a valid row of each modality; a
subject absent from both the CSV and the inventory is then not expected at all (see the limits below).

Spellings. As in `check_manifest.py`, values are compared after removing surrounding whitespace (` 3` and `3` are
the same), extra columns are ignored and identifiers are compared as text, letter case included (`x01` is not
`X01`). `session`, `shot` and the frame counts are written as plain integers: `03` is `INVALID_VALUE`, as `n_frames`
is in `recordings.csv`. Paths are read with `\` as `/`, without repeated separators and without `.` components, so
`./a/b.hdf5`, `a//b.hdf5` and `a\b.hdf5` are the same path `a/b.hdf5` (two rows with it are `DUPLICATE_ROW`);
letter case is kept (`a/B.hdf5` and `a/b.hdf5` are two paths, and `.HDF5` is not the expected extension); an
absolute path, a drive letter or a `..` component is `INVALID_VALUE`, and so is a path that ends with a separator or
with a `.` component (a folder, not a file). A control or invisible format character in `path` or `subject_id` (a
line break inside quotes, or U+202E, for example) is `INVALID_VALUE`; in a subject identifier given with `--subjects`
or read from the recordings CSV it is an error, exit code 2. A `session`, `shot` or frame count of more than 9 digits
is `INVALID_VALUE` (`more_than_9_digits`). In the base name the session and shot fields are read as numbers
(`X01_03_1.hdf5` names session 3; more than 9 digits is `BAD_NAME`), because whether the real names have leading
zeros is not known; the subject field is compared with `subject_id` as text.

Folders. The real layout of the folders is not known (open check 7 of `SOURCES.md`). Without `--layout` the check
only requires that the files attributed to one subject and session lie in one folder; otherwise it reports
`SPLIT_SESSION` with the folders (`.` is the root of the inventory), and no file of that subject and session is
complete, because the check cannot tell which folder is the right one. With `--layout PATTERN` the folder of every
file, relative to the root of the inventory, must fit the pattern, where `{subject}`, `{session}` and `{shot}` (any
of them, each at most once, never two in a row without text between them) stand for the values of the file:
`--layout "{subject}/session{session}"` for the invented folders, `--layout .` or an empty pattern (or one made only
of whitespace) for files at the root. Session and shot numbers in folders are read as numbers, as in names
(`session02` is session 2; more than 9 digits is `BAD_FOLDER`); the subject is compared as text. A folder that does
not fit the pattern is `BAD_FOLDER`; a session in the folder other than the one the inventory attributes to the file
is `WRONG_SESSION`, the same code as for the name, with `source=folder` (`source=name` for the name, `source=both`
for both) and the values found; another subject or shot in the folder is `FOLDER_MISMATCH`. With `--layout` the rule
of `SPLIT_SESSION` is not applied (a pattern with `{shot}` puts the files of one session in several folders by
design). A pattern that cannot be used (an unknown or repeated placeholder, two placeholders in a row, an unmatched
brace, an absolute folder, a drive letter, a `..` component or a control or invisible format character) is an error,
exit code 2. The summary line `folder check:` says which rule was applied.

A file counts for the recording the inventory attributes it to. A file filed under the folder of another session
and attributed by the inventory to that session is therefore `WRONG_SESSION` by its name and, unless another file
takes its place, also leaves its own recording without a file (`MISSING_FILE`) and gives the recording it was filed
under a second one (`DUPLICATE_FILE`), as in example 14. A file left in the folder of another session while its name
and the inventory give the right session is `SPLIT_SESSION` without `--layout` (example 17) and `WRONG_SESSION` with
`source=folder` with it (example 18). Two files exchanged between the folders of two sessions, each attributed to the
session of its new folder, give two `WRONG_SESSION` lines: every recording still has one file, but neither of the
two recordings is complete (the complete recordings fall from 42 to 40).

Each `make_dummy_structure.py` command writes the invented `files.csv` into `example/` under the current directory
(delete it afterwards); the first command also writes `recordings.csv` and `folds.csv` with `make_dummy.py`, which
examples 10 and 16 use with `--recordings`. Output copied from a real run:

10. Valid case, with the subjects of the valid manifest, exit code 0:

```
$ python -B make_dummy.py example && python -B make_dummy_structure.py example && python -B check_structure.py example/files.csv --recordings example/recordings.csv --shots 2
case valid: wrote recordings.csv (84 rows) and folds.csv (49 rows)
case valid: wrote files.csv (42 rows)
SUMMARY
files: 42 (valid rows 42; outside the expected grid 0)
expected recordings: 42 (7 subjects x 3 sessions x 2 shots)
folder check: files of one subject and session share a folder (no --layout)
recordings with one file 42, with several 0, with none 0
complete recordings (one file, right name, folder and session, both streams with 300 frames, content not shared): 42
complete per session: 1 14/14, 2 14/14, 3 14/14
manifest: 42 recordings with both modalities
problems by code: none
RESULT: OK
```

11. One file missing, exit code 1:

```
$ python -B make_dummy_structure.py example --case missing-file && python -B check_structure.py example/files.csv --subjects X01 X02 X03 X04 X05 X06 X07 --shots 2
case missing-file: wrote files.csv (41 rows)
MISSING_FILE subject=X03 session=2 shot=1
SUMMARY
files: 41 (valid rows 41; outside the expected grid 0)
expected recordings: 42 (7 subjects x 3 sessions x 2 shots)
folder check: files of one subject and session share a folder (no --layout)
recordings with one file 41, with several 0, with none 1
complete recordings (one file, right name, folder and session, both streams with 300 frames, content not shared): 41
complete per session: 1 14/14, 2 13/14, 3 14/14
manifest: not given
problems by code: MISSING_FILE 1
RESULT: 1 problem(s)
```

12. Two different files for the same recording, the second in a subfolder (so the files of that session lie in two folders), exit code 1:

```
$ python -B make_dummy_structure.py example --case duplicate-file && python -B check_structure.py example/files.csv --subjects X01 X02 X03 X04 X05 X06 X07 --shots 2
case duplicate-file: wrote files.csv (43 rows)
SPLIT_SESSION subject=X03 session=2 folders=X03/session2,X03/session2/old
DUPLICATE_FILE subject=X03 session=2 shot=1 paths=X03/session2/X03_2_1.hdf5,X03/session2/old/X03_2_1.hdf5
SUMMARY
files: 43 (valid rows 43; outside the expected grid 0)
expected recordings: 42 (7 subjects x 3 sessions x 2 shots)
folder check: files of one subject and session share a folder (no --layout)
recordings with one file 41, with several 1, with none 0
complete recordings (one file, right name, folder and session, both streams with 300 frames, content not shared): 40
complete per session: 1 14/14, 2 12/14, 3 14/14
manifest: not given
problems by code: SPLIT_SESSION 1, DUPLICATE_FILE 1
RESULT: 2 problem(s)
```

13. The content of one recording copied under the name of another, exit code 1:

```
$ python -B make_dummy_structure.py example --case copied-file && python -B check_structure.py example/files.csv --subjects X01 X02 X03 X04 X05 X06 X07 --shots 2
case copied-file: wrote files.csv (42 rows)
DUPLICATE_CONTENT sha256=97c9436beb7a5745f5d58883e077e2b0f7206e5b9577dfaf44cca0840a73e8bd paths=X05/session1/X05_1_1.hdf5,X05/session1/X05_1_2.hdf5
SUMMARY
files: 42 (valid rows 42; outside the expected grid 0)
expected recordings: 42 (7 subjects x 3 sessions x 2 shots)
folder check: files of one subject and session share a folder (no --layout)
recordings with one file 42, with several 0, with none 0
complete recordings (one file, right name, folder and session, both streams with 300 frames, content not shared): 40
complete per session: 1 12/14, 2 14/14, 3 14/14
manifest: not given
problems by code: DUPLICATE_CONTENT 1
RESULT: 1 problem(s)
```

14. A file of session 2 filed under session 3 and attributed by the inventory to session 3, with the invented layout, exit code 1:

```
$ python -B make_dummy_structure.py example --case wrong-session && python -B check_structure.py example/files.csv --subjects X01 X02 X03 X04 X05 X06 X07 --shots 2 --layout "{subject}/session{session}"
case wrong-session: wrote files.csv (42 rows)
WRONG_SESSION path=X04/session3/X04_2_1.hdf5 source=name name=2 folder=3 inventory=3
MISSING_FILE subject=X04 session=2 shot=1
DUPLICATE_FILE subject=X04 session=3 shot=1 paths=X04/session3/X04_2_1.hdf5,X04/session3/X04_3_1.hdf5
SUMMARY
files: 42 (valid rows 42; outside the expected grid 0)
expected recordings: 42 (7 subjects x 3 sessions x 2 shots)
folder check: --layout {subject}/session{session}
recordings with one file 40, with several 1, with none 1
complete recordings (one file, right name, folder and session, both streams with 300 frames, content not shared): 40
complete per session: 1 14/14, 2 13/14, 3 13/14
manifest: not given
problems by code: WRONG_SESSION 1, MISSING_FILE 1, DUPLICATE_FILE 1
RESULT: 3 problem(s)
```

15. A file without its depth stream, exit code 1:

```
$ python -B make_dummy_structure.py example --case missing-stream && python -B check_structure.py example/files.csv --subjects X01 X02 X03 X04 X05 X06 X07 --shots 2
case missing-stream: wrote files.csv (42 rows)
MISSING_STREAM path=X06/session3/X06_3_2.hdf5 stream=depth
SUMMARY
files: 42 (valid rows 42; outside the expected grid 0)
expected recordings: 42 (7 subjects x 3 sessions x 2 shots)
folder check: files of one subject and session share a folder (no --layout)
recordings with one file 42, with several 0, with none 0
complete recordings (one file, right name, folder and session, both streams with 300 frames, content not shared): 41
complete per session: 1 14/14, 2 14/14, 3 13/14
manifest: not given
problems by code: MISSING_STREAM 1
RESULT: 1 problem(s)
```

16. A whole session of one subject missing, compared with the valid manifest of example 10, exit code 1:

```
$ python -B make_dummy_structure.py example --case missing-session && python -B check_structure.py example/files.csv --recordings example/recordings.csv --shots 2
case missing-session: wrote files.csv (40 rows)
MISSING_SESSION subject=X02 session=3 files_missing=2
COUNT_MISMATCH subject=X02 complete=4 manifest=6
SUMMARY
files: 40 (valid rows 40; outside the expected grid 0)
expected recordings: 42 (7 subjects x 3 sessions x 2 shots)
folder check: files of one subject and session share a folder (no --layout)
recordings with one file 40, with several 0, with none 2
complete recordings (one file, right name, folder and session, both streams with 300 frames, content not shared): 40
complete per session: 1 14/14, 2 14/14, 3 12/14
manifest: 42 recordings with both modalities
problems by code: MISSING_SESSION 1, COUNT_MISMATCH 1
RESULT: 2 problem(s)
```

17. A file left in the folder of session 3 while its name and the inventory say session 2, without `--layout`, exit code 1:

```
$ python -B make_dummy_structure.py example --case wrong-folder && python -B check_structure.py example/files.csv --subjects X01 X02 X03 X04 X05 X06 X07 --shots 2
case wrong-folder: wrote files.csv (42 rows)
SPLIT_SESSION subject=X04 session=2 folders=X04/session2,X04/session3
SUMMARY
files: 42 (valid rows 42; outside the expected grid 0)
expected recordings: 42 (7 subjects x 3 sessions x 2 shots)
folder check: files of one subject and session share a folder (no --layout)
recordings with one file 42, with several 0, with none 0
complete recordings (one file, right name, folder and session, both streams with 300 frames, content not shared): 40
complete per session: 1 14/14, 2 12/14, 3 14/14
manifest: not given
problems by code: SPLIT_SESSION 1
RESULT: 1 problem(s)
```

18. The same file, with the invented layout, exit code 1:

```
$ python -B make_dummy_structure.py example --case wrong-folder && python -B check_structure.py example/files.csv --subjects X01 X02 X03 X04 X05 X06 X07 --shots 2 --layout "{subject}/session{session}"
case wrong-folder: wrote files.csv (42 rows)
WRONG_SESSION path=X04/session3/X04_2_1.hdf5 source=folder name=2 folder=3 inventory=2
SUMMARY
files: 42 (valid rows 42; outside the expected grid 0)
expected recordings: 42 (7 subjects x 3 sessions x 2 shots)
folder check: --layout {subject}/session{session}
recordings with one file 42, with several 0, with none 0
complete recordings (one file, right name, folder and session, both streams with 300 frames, content not shared): 41
complete per session: 1 14/14, 2 13/14, 3 14/14
manifest: not given
problems by code: WRONG_SESSION 1
RESULT: 1 problem(s)
```

Problems are reported one per line, as `CODE key=value ...`, in a fixed order: `INVALID_VALUE` (line order) and
`DUPLICATE_ROW` (path order), then the problems of each file in natural path order, then `SPLIT_SESSION` (in subject
and session order), then the expected recordings in subject, session and shot order, then `DUPLICATE_CONTENT` (in
the order of the first path), then `COUNT_MISMATCH` (in subject order). The time and memory the check takes grow
with the rows of the inventory, the lines it prints and `--sessions` (the line `complete per session` has one count
per session), not with the product of `--sessions` and `--shots`. The exit codes are those of `check_manifest.py`:
0 no problem, 1 problems found, 2 input unusable or command line not accepted (also a value of `--sessions` or
`--shots` that is not an integer from 1 to 1000, a value of `--frames` that is not a positive integer of at most 9
digits, a pattern of `--layout` that cannot be used, or a subject identifier with a control or invisible format
character).

| Code | Meaning |
|---|---|
| `INVALID_VALUE` | As in `check_manifest.py`: empty field (except the frame counts), `session` or `shot` not a positive integer, frame count not an integer of 0 or more, `session`, `shot` or frame count with more than 9 digits (`more_than_9_digits`), `sha256` not 64 lower-case hexadecimal digits, a path that is not relative (absolute, with a drive letter or a `..` component) or names a folder rather than a file, a control or invisible format character in `path` or `subject_id` (reason `control_character`), or a row with more fields than the header; gives file, line and column. The row is left out of the other checks, so its recording may also appear as missing. |
| `DUPLICATE_ROW` | As in `check_manifest.py`: more than one row for the same path (after the spellings above); gives the lines and `same_values=yes` if the rows are identical (the file then counts once) or `no` (all its rows are left out, because the right one cannot be chosen; the path still counts once among the files of the summary). |
| `BAD_NAME` | The base name is not `<subject>_<session>_<shot>.hdf5`: three fields separated by `_`, the last two made of 1 to 9 digits, extension `.hdf5` in lower case. |
| `BAD_FOLDER` | With `--layout`: the folder of the file does not fit the pattern (a session or shot in it has 1 to 9 digits); gives the folder. |
| `WRONG_SESSION` | The session in the file name, or with `--layout` the session in its folder, differs from the session the inventory attributes the file to; gives `source=name`, `folder` or `both` and the values (`name=`, `folder=` when the pattern has `{session}` and the folder fits it, `inventory=`). |
| `NAME_MISMATCH` | The subject or the shot in the file name differs from the recording the inventory attributes the file to; one line per field, with both values. |
| `FOLDER_MISMATCH` | With `--layout`: the subject or the shot in the folder differs from the recording the inventory attributes the file to; one line per field, with both values. |
| `UNKNOWN_SUBJECT` | A file is attributed to a subject that is not expected (not in `--subjects`, or with no row in the recordings CSV). |
| `OUT_OF_RANGE` | A file is attributed to a session above `--sessions` or a shot above `--shots`; gives the field, the value and the expected range. |
| `MISSING_STREAM` | A stream of a file is absent (frame count empty or 0); one line per stream. |
| `STREAM_MISMATCH` | Both streams are present with different frame counts; gives both. |
| `WRONG_FRAME_COUNT` | A stream present has a frame count other than `--frames`; one line per stream. A file with 300 colour and 299 depth frames is reported both as `STREAM_MISMATCH` and for its depth stream here. |
| `SPLIT_SESSION` | Without `--layout`: the files attributed to one subject and session lie in more than one folder; gives the folders. None of these files is complete. |
| `MISSING_SUBJECT` | An expected subject has no file for any of its expected recordings; gives the number of missing files, which are not listed one by one. |
| `MISSING_SESSION` | A subject that has files has none for a whole session; gives the number of missing files, not listed one by one. |
| `MISSING_FILE` | An expected recording has no file, in a session that has other files. |
| `DUPLICATE_FILE` | More than one file is attributed to the same recording; gives the paths. |
| `DUPLICATE_CONTENT` | The same checksum under more than one path; gives the checksum and the paths. |
| `COUNT_MISMATCH` | With `--recordings`: for a subject, the number of complete recordings differs from the number of recordings of that subject in the recordings CSV with a valid row of each modality; gives both. |

A recording is complete if exactly one file is attributed to it and that file has none of the problems `BAD_NAME`,
`BAD_FOLDER`, `WRONG_SESSION`, `NAME_MISMATCH`, `FOLDER_MISMATCH`, `MISSING_STREAM`, `STREAM_MISMATCH`,
`WRONG_FRAME_COUNT`, is not among the files of a `SPLIT_SESSION` and shares its content with no other file (with
`DUPLICATE_CONTENT` the check cannot tell which file is the right one, so none of them counts). The summary gives
the number of distinct paths among the valid rows, the valid rows and the files outside the expected grid; the
expected recordings; the folder check applied; the recordings with one file, with several and with none (they add
up to the expected ones); the complete recordings, in total and per session out of the expected ones; with
`--recordings`, the recordings of the CSV with both modalities (otherwise `manifest: not given`); the number of
problems per code and the `RESULT` line.

### Limits of the structure check

- It reads a table, not the files: the frame counts and checksums are only as right as the program that writes
  the inventory. That program needs an HDF5 library, which is not in the standard library, and the names of the
  datasets inside a file, which are not verified; it is not part of this version.
- The name rule is the one read in the code of D7. If the real names have other fields, padding or extension, the
  check reports them (`BAD_NAME`, `NAME_MISMATCH`) and the rule is amended before anything else.
- Without `--layout` the folders are compared only with one another: a whole session moved together into another
  folder (even the folder of another session), a session whose only file is misplaced and the same wrong layout for
  every file give no problem. With `--layout` these are seen, but only as far as the pattern goes: a pattern without
  `{session}` does not compare sessions, one without `{subject}` does not compare subjects, `session2` and
  `session02` are both session 2, and the pattern itself is as right as the knowledge of the real layout.
- With `--recordings` the expected subjects are those of the recordings CSV: a subject missing from both the CSV and
  the inventory gives no problem, only fewer expected recordings in the summary. The protocol therefore runs the
  check first with `--subjects` and the 17 identifiers, where the line `expected recordings` must read 255.
- `--sessions` and `--shots` are at most 1000 and `--frames` has at most 9 digits; `session`, `shot` and the frame
  counts of the inventory, like the session and shot fields of names and folders, have at most 9 digits.
- Contents exchanged between two files with correct names give no problem: without reference checksums, which this
  package does not have, they cannot be seen.
- The comparison with the manifest is per subject only: the session labels of `recordings.csv` are free text (`s1`
  in the example), not the session numbers of the inventory, and no correspondence between them is fixed.
- Eye positions, the third content of each file (D3), are not checked; neither are the frame size, the depth values
  or the registration of depth to colour (open checks in `SOURCES.md`).
- Paths that differ only in letter case are two paths; on a file system that ignores case they could not both
  exist, and the check does not report such pairs.
- If `make_dummy_structure.py` is killed while writing, a hidden temporary file `.tmp-*.csv` may be left in the
  output folder (delete it).
- Characters that the encoding of the output cannot represent (for example in a console code page on Windows) are
  printed as escapes such as `\u0416`; the same holds for `check_manifest.py` and `make_folds.py`.

## Limits of the manifest check

- The check covers the two tables only: it does not open recordings, count frames on disk or compare files.
- Subjects are matched by identifier; the check cannot tell whether two identifiers are the same person.
- The manifest check does not require complete sessions per subject; only class presence in dev and test is
  checked. The structure check requires them, on the inventory of the files.
- The check does not know the documented numbers: a recording missing in both modalities or a subject missing from
  both tables shows only in the summary counts, which the protocol compares with the documented ones; a frame count
  other than the documented 300, the same in both modalities, is not reported at all.
- If `make_folds.py` or `make_dummy.py` is killed while writing, a hidden temporary file `.tmp-*.csv` may be left in
  the output folder (delete it); if `make_dummy.py` is killed between its two renames, only `recordings.csv` is
  new.
