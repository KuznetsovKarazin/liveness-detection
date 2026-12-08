Protocol: `PROTOCOL.md`. Sources: `SOURCES.md`. Card C3.

# Manifest check: paired RGB / measured depth, subject-disjoint folds (example on invented data)

A small runnable example of the manifest check required by the protocol, which compares RGB, measured depth and their
fusion on the same recordings of a dataset where RGB and depth are captured together. It reads two tables and
reports every recording without both modalities and every subject placed in more than one of train, dev and test
within a fold, plus the related consistency problems listed below.

**The example uses invented data only.** It does not read any real dataset, image or score and computes no metric.
The identifiers (subjects `X01`–`X06`, recordings such as `X01_s1_v1`) are invented. The structure imitates the
documented one (3 sessions, the third with attacks, 300 frames per recording) on a smaller scale (6 subjects,
2 recordings per session); no value comes from the real files.

## Files

| File | Content |
|---|---|
| `check_manifest.py` | The check: `python check_manifest.py RECORDINGS_CSV FOLDS_CSV` |
| `make_dummy.py` | Writes the invented `recordings.csv` and `folds.csv`: `python make_dummy.py OUTPUT_DIR [--case valid\|missing-pair\|two-groups]` |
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

Values are compared after removing surrounding spaces; extra columns are ignored. Files are read as UTF-8.

## Usage

Python 3.11, standard library only, no network, no data. Each command writes the two invented files into `example/`
under the current directory (delete it afterwards) and checks them. Output copied from a real run:

1. Valid case, exit code 0:

```
$ python make_dummy.py example --case valid && python check_manifest.py example/recordings.csv example/folds.csv
case valid: wrote recordings.csv (72 rows) and folds.csv (36 rows)
SUMMARY
recordings: 36 (bona_fide 24, attack 12, conflicting label 0; valid rows 72)
complete recordings (both modalities, no duplicate, no mismatch): 36
subjects: 6
folds: 6
problems by code: none
RESULT: OK
```

2. One recording without its depth row, exit code 1:

```
$ python make_dummy.py example --case missing-pair && python check_manifest.py example/recordings.csv example/folds.csv
case missing-pair: wrote recordings.csv (71 rows) and folds.csv (36 rows)
MISSING_PAIR recording=X03_s2_v1 subject=X03 present=rgb missing=depth
SUMMARY
recordings: 36 (bona_fide 24, attack 12, conflicting label 0; valid rows 71)
complete recordings (both modalities, no duplicate, no mismatch): 35
subjects: 6
folds: 6
problems by code: MISSING_PAIR 1
RESULT: 1 problem(s)
```

3. One subject in two groups of the same fold, exit code 1:

```
$ python make_dummy.py example --case two-groups && python check_manifest.py example/recordings.csv example/folds.csv
case two-groups: wrote recordings.csv (72 rows) and folds.csv (37 rows)
SUBJECT_IN_TWO_GROUPS fold=1 subject=X04 groups=train,test
SUMMARY
recordings: 36 (bona_fide 24, attack 12, conflicting label 0; valid rows 72)
complete recordings (both modalities, no duplicate, no mismatch): 36
subjects: 6
folds: 6
problems by code: SUBJECT_IN_TWO_GROUPS 1
RESULT: 1 problem(s)
```

Tests: `python -B -m unittest discover -s . -p "test_*.py"` from this directory.

The invented valid case has 6 subjects, sessions `s1` and `s2` with bona fide recordings and `s3` with attacks,
2 recordings per session and both modalities. Folds leave one subject out: fold *k* puts subject *k* in test, the
next subject in dev and the other four in train. This is a reduced leave-one-out split: one subject in dev, where
the protocol has eight in train and eight in dev.

## Problem codes

Every problem is reported (the check does not stop at the first), one per line, as `CODE key=value ...`, in a
fixed order that does not depend on the row order of the files. Exit codes: 0 no problem, 1 problems found,
2 input unusable (file missing or unreadable, empty, without data rows, missing a required column or with a required
column repeated in the header; message on standard error).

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

The summary gives the number of recordings (distinct `recording_id`) split into bona fide, attack and conflicting
label (rows of the same recording with different labels), so the three counts add up to the total; the number of
valid rows; the number of complete recordings; subjects and folds; and the number of problems per code; the last
line is `RESULT: OK` or `RESULT: n problem(s)`.

## Limits

- The check covers the two tables only: it does not open recordings, count frames on disk or compare files.
- Subjects are matched by identifier; the check cannot tell whether two identifiers are the same person.
- Sessions are not required to be complete per subject; only class presence in dev and test is checked.
