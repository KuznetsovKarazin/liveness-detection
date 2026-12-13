Protocol: `PROTOCOL.md`. Sources: `SOURCES.md`. Card C3.

# Manifest check and cyclic folds: paired RGB / measured depth, leave one subject out (example on invented data)

A small runnable example of the manifest check required by the protocol, which compares RGB, measured depth and their
fusion on the same recordings of a dataset where RGB and depth are captured together, and of the generator of the
fold table. The check reads two tables and reports every recording without both modalities, every subject placed in
more than one of train, dev and test within a fold, a fold set that is not a complete leave-one-subject-out set,
train and dev groups that are not balanced (per subject over the folds, and in size within each fold) and folds that
do not follow the cyclic rule of the protocol, plus the related consistency problems listed below.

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
| `PROTOCOL.md` | The protocol (draft for review) |
| `SOURCES.md` | The public sources the protocol rests on, and the checks still open |
| `test_check_manifest.py` | Unit tests (temporary files only) |
| `SHA256SUMS` | SHA-256 of every other file of this folder |

## Input format

`recordings.csv`, one row per recording and modality:
`recording_id, subject_id, session, label, modality, n_frames`, with `label` in {`bona_fide`, `attack`},
`modality` in {`rgb`, `depth`} and `n_frames` a positive integer. For attack recordings `subject_id` is the identity
of the mask (the person the mask represents), so a subject whose mask is attacked is kept on the same side of the
split as their bona fide recordings.

`folds.csv`, one row per fold and subject: `fold, subject_id, group`, with `group` in {`train`, `dev`, `test`}.
Fold labels are free text (numbers or not), compared after removing surrounding spaces: ` 3` and `3` are the same
fold, `3` and `03` two different folds; their natural order is used only for the report.

Values are compared after removing surrounding spaces; extra columns are ignored. Files are read as UTF-8.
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
(example 6 below); this draft proposes the cyclic rule, as the supervisor asked, for its balanced roles, and the
choice is to be confirmed (`PROTOCOL.md`). A table built with the authors' rule is unbalanced by design and fails
the check with either `--rule` value (`UNBALANCED_ROLES`, example 6); keeping that rule would need a third value
of `--rule`.

- With `--recordings`, every row with a `subject_id` is used, valid or not: run `check_manifest.py` afterwards. A
  row with an empty `subject_id` is an error.
- With `--subjects`, an identifier given twice (after removing surrounding spaces), an empty one or one that is not
  valid UTF-8 is an error.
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
writes the two invented files into `example/` under the current directory and checks them; the last command writes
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

Tests: `python -B -m unittest discover -s . -p "test_*.py"` from this directory (104 tests). On a POSIX system none
is skipped for a normal user; run as the superuser, `test_output_folder_not_writable` is skipped, because the
superuser can write to any folder. Outside POSIX systems two are skipped: `test_output_folder_not_writable` and
`test_subject_identifier_not_valid_utf8` (its part with byte arguments; the part before it still runs). Where
symbolic links cannot be created (for example on Windows without the privilege to create them), three more are
skipped: `test_output_file_that_is_a_symbolic_link`, `test_output_is_a_symbolic_link_to_the_input` and
`test_output_that_is_a_symbolic_link`.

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
than `cyclic` or `any`, or an abbreviated option such as `--ru` (usage message on standard error; the three scripts
accept options only in full). If `--rule` is given more than once, the last value counts.

| Code | Meaning |
|---|---|
| `INVALID_VALUE` | Empty field, value outside the allowed set (`label`, `modality`, `group`), `n_frames` not a positive integer, or a row with more fields than the header; gives file, line and column. The row is left out of the other checks, so its partner may also appear as `MISSING_PAIR`. |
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

## Limits

- The check covers the two tables only: it does not open recordings, count frames on disk or compare files.
- Subjects are matched by identifier; the check cannot tell whether two identifiers are the same person.
- Sessions are not required to be complete per subject; only class presence in dev and test is checked.
- The check does not know the documented numbers: a recording missing in both modalities or a subject missing from
  both tables shows only in the summary counts, which the protocol compares with the documented ones; a frame count
  other than the documented 300, the same in both modalities, is not reported at all.
- If `make_folds.py` or `make_dummy.py` is killed while writing, a hidden temporary file `.tmp-*.csv` may be left in
  the output folder (delete it); if `make_dummy.py` is killed between its two renames, only `recordings.csv` is
  new.
