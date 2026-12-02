"""
Controllo delle mutazioni di scripts/pad_bn_factorial_eval.py, scripts/pad_bn_factorial_definitions.py e dei file di
delivery/bn2x2eval/ (make_record.py, make_config.py, launch.zsh), offline e deterministico, con il meccanismo del test
dichiarato di scripts/check_pad_arch_bn_factorial_mutations.py.

Copia il codice (ogni scripts/*.py del repository, che dà i moduli riusati, questa suite e questo file, i file di
delivery/bn2x2eval/ con la configurazione consegnata, lo script registrato delivery/pad-arch-score-followup/score_analysis.py)
in una cartella temporanea e applica una mutazione alla volta (coppia cerca/sostituisci che deve comparire esattamente una
volta: se un modello non si trova più, il controllo si ferma con un errore). Ogni mutazione dichiara in DECLARED il test
(Classe.metodo) che deve ucciderla: sulla copia mutata si esegue solo quel test, e la mutazione è uccisa solo se quel test
fallisce; se passa, o se la suite non arriva al riepilogo, la mutazione è «invalid»; se il test dichiarato è saltato per
un motivo di NOT_RUN_HERE (il file system della cartella temporanea distingue maiuscole e minuscole), la mutazione è «not
run here», riportata con il motivo e contata né fra le uccise né fra le sopravvissute. La mutazione di controllo (solo
un commento) gira con la suite intera e deve sopravvivere; EQUIVALENT elenca le mutazioni dichiarate equivalenti, con il
motivo (non eseguite; nessuna in questa versione). --list controlla anche che ogni test dichiarato esista nella suite.

Nessun dato reale: la suite usa solo array sintetici, cartelle temporanee e un modello minuscolo. Le mutazioni girano una
alla volta (un solo processo TensorFlow per volta). TMPDIR deve stare fuori dal repository e non contenere la cartella home.
Nella copia le cartelle dei run del repository non ci sono: il test della configurazione consegnata è saltato (motivo
dichiarato della suite), e quello è l'unico salto ammesso sulla copia non mutata.

  .venv/bin/python -I -B scripts/check_pad_bn_factorial_eval_mutations.py              # tutte le mutazioni, una alla volta
  .venv/bin/python -I -B scripts/check_pad_bn_factorial_eval_mutations.py --list       # l'elenco, con la verifica dei modelli e dei test
  .venv/bin/python -I -B scripts/check_pad_bn_factorial_eval_mutations.py --only "<nome>" [--only ...]   # una selezione
"""
import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TESTS = "scripts/check_pad_bn_factorial_eval.py"
S = "scripts/pad_bn_factorial_eval.py"
DF = "scripts/pad_bn_factorial_definitions.py"
MR = "delivery/bn2x2eval/make_record.py"
MC = "delivery/bn2x2eval/make_config.py"
L = "delivery/bn2x2eval/launch.zsh"
OWN = (MR, MC, L, "delivery/bn2x2eval/NOTE.md", "delivery/bn2x2eval/pad_bn_factorial_eval.json", "delivery/pad-arch-score-followup/score_analysis.py")
SKIP_OK = ("the run folders of the repository are not present: make_config.py --check cannot regenerate the configuration here",
           "the file system of the temporary folder distinguishes upper and lower case: the test of a declared E00 file opened under a name "
           "in another case is skipped")
# un test dichiarato saltato per uno di questi motivi: la mutazione è «not run here» (né uccisa né sopravvissuta)
NOT_RUN_HERE = ("the file system of the temporary folder distinguishes upper and lower case: the test of a declared E00 file opened under a "
                "name in another case is skipped",)

# (nome, file mutato, testo cercato, testo sostitutivo)
MUTANTS = [
    # definizioni: decisioni, conteggi, effetti, divari
    ("tie at 0.5 decided attack", DF, "    return np.asarray(s, np.float64) > threshold", "    return np.asarray(s, np.float64) >= threshold"),
    ("augmentation with the wrong sign", DF, '"augmentation": (("E10", 1), ("E00", -1))', '"augmentation": (("E10", -1), ("E00", 1))'),
    ("augmentation and dropout swapped", DF, '"augmentation": (("E10", 1), ("E00", -1)), "dropout": (("E01", 1), ("E00", -1))',
     '"augmentation": (("E01", 1), ("E00", -1)), "dropout": (("E10", 1), ("E00", -1))'),
    ("interaction without E00", DF, '("E01", -1), ("E00", 1))}', '("E01", -1))}'),
    ("gap difference without the reference", DF, "    return effect_terms(network, what) + tuple((-c, reference, cell) for c, _, cell in effect_terms(network, what))",
     "    return effect_terms(network, what)"),
    ("gap per cell reversed", DF, "        return ((1, network, what), (-1, reference, what))", "        return ((-1, network, what), (1, reference, what))"),
    ("errors of the attacks counted on the decided attacks", DF, '"errors": {"attack": np.bincount(idx[att & ~d], minlength=n)',
     '"errors": {"attack": np.bincount(idx[att & d], minlength=n)'),
    ("missing class gives zero", DF, "    apcer = None if na == 0 else int(np.sum(errors[\"attack\"])) / na", "    apcer = 0.0 if na == 0 else int(np.sum(errors[\"attack\"])) / na"),
    ("unsorted identifiers accepted", DF, "    if ids != sorted(ids) or len(set(ids)) != len(ids):", "    if len(set(ids)) != len(ids):"),
    ("unknown identifier accepted", DF, "    if any(x not in pos for x in subject.tolist()):", "    if False:"),
    ("scores outside [0, 1] accepted", DF, "    if not np.all(np.isfinite(s)) or np.any(s < 0) or np.any(s > 1):", "    if not np.all(np.isfinite(s)):"),
    ("more errors than frames accepted (line 138 of the review)", DF,
     '        if np.any(np.asarray(e["attack"]) > np.asarray(den["attack"])) or np.any(np.asarray(e["bona_fide"]) > np.asarray(den["bona_fide"])):',
     "        if False:"),
    # definizioni: estratti, statistica, validità, quantili, NA
    ("draw seed changed", DF, "DRAW_SEED = 20261122", "DRAW_SEED = 20261123"),
    ("draw size 1,000", DF, "DRAW_SIZE = 10000", "DRAW_SIZE = 1000"),
    ("draws not uniform over the identifiers", DF, "    return rng.multinomial(n, np.full(n, 1 / n), size=size)",
     "    return rng.multinomial(n, np.arange(1, n + 1) / np.arange(1, n + 1).sum(), size=size)"),
    ("statistic without the percentage scale", DF, "    mean = np.mean(np.stack(vals, axis=1)[ok], axis=1) * PP if ok.any() else np.zeros(0)",
     "    mean = np.mean(np.stack(vals, axis=1)[ok], axis=1) if ok.any() else np.zeros(0)"),
    ("statistic as the median over the units", DF, "    mean = np.mean(np.stack(vals, axis=1)[ok], axis=1) * PP if ok.any() else np.zeros(0)",
     "    mean = np.median(np.stack(vals, axis=1)[ok], axis=1) * PP if ok.any() else np.zeros(0)"),
    ("ACER valid with the attack denominator only", DF, '    valid = {"apcer": va, "bpcer": vb, "acer": va & vb}[metric]', '    valid = {"apcer": va, "bpcer": vb, "acer": va}[metric]'),
    ("BPCER valid with the attack denominator", DF, '    valid = {"apcer": va, "bpcer": vb, "acer": va & vb}[metric]', '    valid = {"apcer": va, "bpcer": va, "acer": va & vb}[metric]'),
    ("invalid draws replaced by zero", DF, "    return np.where(valid, val, np.nan), valid", "    return np.where(valid, val, 0.0), np.ones_like(valid)"),
    ("quantiles 0.05 and 0.95", DF, "QUANTILES = (0.025, 0.975)", "QUANTILES = (0.05, 0.95)"),
    ("one valid draw gives an interval", DF, "    if len(v) < 2:\n        return None", "    if len(v) < 1:\n        return None"),
    ("not evaluable unit kept in the mean", DF, "    use = [u for u in units if evaluable(u, metric)]", "    use = list(units)"),
    ("missing units not counted", DF, '"missing_units": expected_units - len(units),\n            "not_evaluable_units"', '"missing_units": 0,\n            "not_evaluable_units"'),
    ("more units than expected accepted", DF, "    if len(units) > expected_units:", "    if False:"),
    # definizioni: Monte Carlo e classe unica
    ("s_MC without the division by 2", DF, "    return math.sqrt(sum(x ** 2 for x in h) / len(h)) / 2", "    return math.sqrt(sum(x ** 2 for x in h) / len(h))"),
    ("within threshold 3 x s_MC", DF, "K_WITHIN = 2.0", "K_WITHIN = 3.0"),
    ("s_MC = 0: non-zero effect within", DF, "        return None, (True if x == 0 else None)", "        return None, True"),
    ("s_MC = 0: a ratio", DF, "        return None, (True if x == 0 else None)", "        return 0.0, (True if x == 0 else None)"),
    ("one class: all attack never counted", DF, '        return "attack"\n    return None', "        return None\n    return None"),
    ("one class: bona fide rule without the attack errors", DF, '    if int(np.sum(e["bona_fide"])) == 0 and int(np.sum(e["attack"])) == na:',
     '    if int(np.sum(e["bona_fide"])) == 0:'),
    # comando: record e cartella
    ("record not required by evaluate", S, "    L.record = load_record(L.cfg, base, record_required)", "    L.record = load_record(L.cfg, base, False)"),
    ("record: merged commits not distinct", S, "    if len(set(merged)) != len(merged):", "    if False:"),
    ("record: merged commit equal to a head accepted", S, "    if set(merged) & set(heads):", "    if False:"),
    ("record: head not compared with the configuration", S, '        if e["head_commit"] != want["head_commit"]:', "        if False:"),
    ("record: files not compared", S, ' or e["trial"] != want["trial"] or e["files"] != want["files"]:', ' or e["trial"] != want["trial"]:'),
    # comando: radice ufficiale, tentativi
    ("official root with another configuration", S, "    if official and not is_official_config(cfg_p):", "    if False:"),
    ("official root with another input root", S, "    if official and a.input_root is not None and Path(a.input_root).resolve() != ROOT.resolve():", "    if False:"),
    ("attempt number not checked", S, "    if attempt != need:", "    if False:"),
    ("second reading not refused", S, "    if read and not second_reading:", "    if False:"),
    ("an attempt without test_read_started not a reading (reviewer 6)", S, '"test_read_started": read is not False or st == "RUNNING" or restricted})',
     '"test_read_started": read is True or st == "RUNNING" or restricted})'),
    ("hooks accepted with the delivered configuration", S, "    if official and (setv or changed):", "    if False:"),
    # comando: cancelli e ordine
    ("dev mismatch ignored", S, '            if any(not r["pass"] for r in repro):', "            if False:"),
    ("dev tolerance ten times wider", S, "            ok = bool(same and diff <= tol and d05 <= dis)", "            ok = bool(same and diff <= 10 * tol and d05 <= dis)"),
    ("dev discordant decisions ignored", S, "            ok = bool(same and diff <= tol and d05 <= dis)", "            ok = bool(same and diff <= tol)"),
    ("test_read_started not written before the test (reviewer 1)", S, "                running(inp)\n", ""),
    ("re-verification before the test skipped", S, '                extra["checks_before_test"] = final_checks(L, cfg_p, base)', '                extra["checks_before_test"] = {}'),
    ("refused opens not checked at each step", S, "            budget.check(what)\n            guard_hits(what)", "            budget.check(what)"),
    ("cap not checked at each step", S, "            budget.check(what)\n            guard_hits(what)", "            guard_hits(what)"),
    ("C2 units.csv not compared", S, '    if archeval_units_text(c2).encode("utf-8") != evs["archeval"]["units"]:', "    if False:"),
    ("C5 units.csv not compared", S, '    if aneteval_units_text(c2, evs["aneteval"]["scores"]).encode("utf-8") != evs["aneteval"]["units"]:', "    if False:"),
    ("test frame identifiers not compared with E00", S, '        if r["ids"] != keys or r["y"].tolist() != y or [str(x) for x in r["subject"].tolist()] != subj:',
     '        if r["y"].tolist() != y or [str(x) for x in r["subject"].tolist()] != subj:'),
    ("test subjects not compared with E00 (reviewer 5)", S, '        if r["ids"] != keys or r["y"].tolist() != y or [str(x) for x in r["subject"].tolist()] != subj:',
     '        if r["ids"] != keys or r["y"].tolist() != y:'),
    ("E00 checkpoint not compared", S, '        if evs[u["evaluation"]]["scores"][u["label"]]["re-estimated"]["checkpoint"] != states[u["label"]]["_weights"]:', "        if False:"),
    ("ResNet-18 copies not compared", S, "            if any(a[n][0].tobytes() != b[n][0].tobytes() or a[n][1].tobytes() != b[n][1].tobytes() for n in a):", "            if False:"),
    ("parent checkpoint not compared", S, '        if sums[(u["trial"], u["run"])].get(fn) != states[u["label"]]["_weights"]:', "        if False:"),
    ("trial status not pinned", S, '    if sha256_bytes(sb) != rec["status_sha256"]:', "    if False:"),
    ("trial configuration and units not checked", S, '    if st.get("config_sha256") != rec["config_sha256"] or sorted(st.get("complete_units") or []) != sorted(labels):', "    if False:"),
    ("2x2 status not re-checked (reviewer 7a)", S, "        fail(f\"2x2 run {r['run_id']}: status.json changed during the evaluation\")", "        pass"),
    ("evaluation status not re-checked (reviewer 7b)", S, "        fail(f\"evaluation {ev['run_id']}: status.json changed during the evaluation\")", "        pass"),
    ("pre-registrations of the two branches not compared (reviewer 8)", S,
     "    if up.arch_pins.cfg_pr != up.anet_pins.cfg_pr or up.arch_pins.pcfg != up.anet_pins.pcfg or up.arch_pins.bn_cfg != up.anet_pins.bn_cfg:", "    if False:"),
    ("Monte Carlo: unit rows of s_mc not compared (reviewer 10)", S, " or any(float(x[\"s_mc\"]) != s for x in units):", ":"),
    ("TMPDIR inside the input root accepted", S, "    if why := F.outside_problem(base, [cfg_p.parent] + list(outside)):", "    if why := \"\":"),
    ("test_read text not checked", S, '    if cfg["test_read"] != TEST_READ:', "    if False:"),
    # comando: guardia e deroga
    ("exception lifts every rule", S, "        why = guard_problem_except_names(p)", '        why = ""'),
    ("guard exception by file identity only, without the resolved path", S,
     "    if any(real == q and os.path.isfile(real) and F._ident(real) == i for q, i in GUARD[\"exempt\"]):",
     "    if any(os.path.isfile(real) and F._ident(real) == i for q, i in GUARD[\"exempt\"]):"),
    ("own restricted: any name exempt", S, '        return any(n == x or (n.startswith(f".{x}.") and n.endswith(".tmp")) for x in GUARD["own_names"])', "        return True"),
    # comando: guardiano e analisi
    ("guardian: threshold not checked", S, "    if threshold != BD.THRESHOLD:", "    if False:"),
    ("guardian: missing units accepted", S, "            if got != {(f, s) for f in FOLDS for s in SEEDS}:", "            if False:"),
    ("identifier spanning folds accepted", S, "    if any(len(v) != 1 for v in where.values()):", "    if False:"),
    ("draws of the analysis 1,000", S, "            W = BD.draw_weights(len(ids))", "            W = BD.draw_weights(len(ids), size=1000)"),
    ("differences of the gaps with the effect terms (reviewer 3)", S, "                    gaps[(k, ref, p, m, e)] = fn(BD.gap_terms(k, ref, e), m)",
     "                    gaps[(k, ref, p, m, e)] = fn(BD.effect_terms(k, e), m)"),
    ("gaps per cell without intervals", S, "                    gaps[(k, ref, p, m, q)] = fn(BD.gap_terms(k, ref, q), m)",
     "                    gaps[(k, ref, p, m, q)] = BD.mean_only(ordered_units(units, p), BD.gap_terms(k, ref, q), m, expected)"),
    ("Monte Carlo scale not in pp (reviewer 2)", S, '                s = BD.PP * d["s_mc"]', '                s = d["s_mc"]'),
    ("Monte Carlo label with 3 x s_MC", S, "                    ratio, within = BD.montecarlo_label(v, s, k)", "                    ratio, within = BD.montecarlo_label(v, s, 1.5 * k)"),
    ("figure: A and D swapped (reviewer 4)", S, 'BD.effect_terms(u["network"], "augmentation"), BD.effect_terms(u["network"], "dropout"),',
     'BD.effect_terms(u["network"], "dropout"), BD.effect_terms(u["network"], "augmentation"),'),
    ("one class: bona fide and attack columns swapped", S, 'str(kinds.count("bona fide")),', 'str(kinds.count("attack")),'),
    ("outputs not separated by registration", S, '    return {"arch": [r for r in rows if r[0] in TRIALS[ARCH]["networks"]], "anet": [r for r in rows if r[0] in TRIALS[ANET]["networks"]]}',
     '    return {"arch": list(rows), "anet": [r for r in rows if r[0] in TRIALS[ANET]["networks"]]}'),
    # comando: esiti
    ("non-finite test scores ignored", S, "                if non_finite:\n                    status = \"NON_FINITE_TEST\"", "                if False:\n                    status = \"NON_FINITE_TEST\""),
    ("non-finite count dropped", S, '                    non_finite.append({"unit": u["label"], "cell": c, "non_finite_frames": res[c]["non_finite"]})', "                    pass"),
    ("MISMATCH exit code 1", S, '"MISMATCH": 4,', '"MISMATCH": 1,'),
    ("NON_FINITE_TEST exit code 1", S, '"NON_FINITE_TEST": 6}', '"NON_FINITE_TEST": 1}'),
    ("restricted scores not kept after a failed reading", S, '                extra["restricted_sha256sums_sha256"] = R.write_restricted_sums(run / RESTRICTED)', "                pass"),
    # make_record.py
    ("make_record: merge by the first parent", MR, '    found = [c for c in lst.split() if git(clone, "rev-parse", "--verify", "--quiet", f"{c}^2") == head]',
     '    found = [c for c in lst.split() if git(clone, "rev-parse", "--verify", "--quiet", f"{c}^1") == head or git(clone, "merge-base", "--is-ancestor", head, c) == ""][:1]'),
    ("make_record: subject not checked", MR, '    if not re.search(rf"#{pr}(?!\\d)", subject):', "    if False:"),
    ("make_record: same merge for two pull requests accepted", MR, "    if len(set(merged)) != len(merged):", "    if False:"),
    ("make_record: files not compared", MR, '            if hashlib.sha256(b).hexdigest() != h:', "            if False:"),
    ("make_record: branch not compared", MR, '    if branch != cfg["registration"]["branch"]:', "    if False:"),
    ("make_record: existing record overwritten", MR, '    if out.exists() and out.read_text(encoding="utf-8") != text and not a.force:', "    if False:"),
    # make_config.py
    ("make_config: published record of a run not required", MC, "        if not published.is_file():", "        if False:"),
    ("make_config: regenerated configuration not compared", MC, '        if regenerated_sha(t, scope) != st["config_sha256"]:', "        if False:"),
    ("make_config: public SHA256SUMS of an evaluation not compared", MC, '        if sha((Path(folder) / "public" / "SHA256SUMS").as_posix()) != st["public_sha256sums_sha256"]:', "        if False:"),
    ("make_config: registered local file not compared", MC, "            if local is not None and sha(local) != s[path]:", "            if False:"),
    ("make_config: missing head accepted", MC, "    if pr not in got:\n        raise SystemExit", "    if False:\n        raise SystemExit"),
    ("make_config: existing configuration overwritten", MC, '    if OUT.exists() and OUT.read_text(encoding="utf-8") != text and "--force" not in sys.argv:', "    if False:"),
    # launch.zsh
    ("launch: nice not checked", L, "[[ $nice_now == 0 ]] || refuse", "true || refuse"),
    ("launch: evaluate on battery", L, """  [[ $power == *"'AC Power'"* ]] || refuse""", "  true || refuse"),
    ("launch: evaluate after a failed check-inputs", L, "if ! grep -q '^check-inputs exit 0$' $C; then", "if false; then"),
    ("launch: dirty tree accepted", L, '  [[ $dirty == 0 ]] || refuse', "  true || refuse"),
    ("launch: start line condition inverted", L, "if (( rc != 0 )) && ! grep -q '^== evaluation ' $console; then",
     "if (( rc != 0 )) && grep -q '^== evaluation ' $console; then"),
]
A, B, C, D, DE, DG = "TestADefinitions.", "TestBConfig.", "TestCRecord.", "TestDStops.", "TestDEvaluate.", "TestDGuardian."
EG, I, H = "TestEGuard.", "TestIMakeConfig.", "TestHLaunch."
DECLARED = {
    "tie at 0.5 decided attack": A + "test_tie_at_threshold_is_bona_fide",
    "augmentation with the wrong sign": A + "test_effects_and_gaps_by_hand",
    "augmentation and dropout swapped": A + "test_effects_with_distinct_values",
    "interaction without E00": A + "test_effects_with_distinct_values",
    "gap difference without the reference": A + "test_effects_and_gaps_by_hand",
    "gap per cell reversed": A + "test_effects_and_gaps_by_hand",
    "errors of the attacks counted on the decided attacks": A + "test_attack_errors_are_the_attacks_decided_bona_fide",
    "missing class gives zero": A + "test_one_class_absent_gives_na_not_zero",
    "unsorted identifiers accepted": A + "test_counts_refuse_bad_inputs",
    "unknown identifier accepted": A + "test_counts_refuse_bad_inputs",
    "scores outside [0, 1] accepted": A + "test_counts_refuse_bad_inputs",
    "more errors than frames accepted (line 138 of the review)": A + "test_unit_shape_refusals",
    "draw seed changed": A + "test_draws_are_the_first_multinomial_of_the_registered_generator",
    "draw size 1,000": A + "test_draws_are_the_first_multinomial_of_the_registered_generator",
    "draws not uniform over the identifiers": A + "test_draws_are_the_first_multinomial_of_the_registered_generator",
    "statistic without the percentage scale": A + "test_draws_and_interval_equal_to_score_analysis_bootstrap",
    "statistic as the median over the units": A + "test_draws_and_interval_equal_to_score_analysis_bootstrap",
    "ACER valid with the attack denominator only": A + "test_invalid_draws_counted",
    "BPCER valid with the attack denominator": A + "test_invalid_draws_counted",
    "invalid draws replaced by zero": A + "test_invalid_draws_counted",
    "quantiles 0.05 and 0.95": A + "test_draws_are_the_first_multinomial_of_the_registered_generator",
    "one valid draw gives an interval": A + "test_draws_are_the_first_multinomial_of_the_registered_generator",
    "not evaluable unit kept in the mean": A + "test_not_evaluable_unit_left_out_of_the_draws",
    "missing units not counted": A + "test_missing_unit_reported",
    "more units than expected accepted": A + "test_missing_unit_reported",
    "s_MC without the division by 2": A + "test_s_mc_zero_and_labels",
    "within threshold 3 x s_MC": A + "test_s_mc_zero_and_labels",
    "s_MC = 0: non-zero effect within": A + "test_s_mc_zero_and_labels",
    "s_MC = 0: a ratio": A + "test_s_mc_zero_and_labels",
    "one class: all attack never counted": A + "test_one_class_counts",
    "one class: bona fide rule without the attack errors": A + "test_one_class_counts",
    "record not required by evaluate": C + "test_evaluate_without_record_creates_no_folder",
    "record: merged commits not distinct": C + "test_record_merged_commits_distinct_from_each_other_and_from_the_heads",
    "record: merged commit equal to a head accepted": C + "test_record_merged_commits_distinct_from_each_other_and_from_the_heads",
    "record: head not compared with the configuration": C + "test_record_merged_commits_distinct_from_each_other_and_from_the_heads",
    "record: files not compared": C + "test_record_whose_pins_differ",
    "official root with another configuration": DE + "test_official_root_needs_the_delivered_configuration",
    "official root with another input root": DE + "test_official_root_needs_the_inputs_of_the_repository",
    "attempt number not checked": DE + "test_attempt_rule_and_second_reading",
    "second reading not refused": DE + "test_attempt_rule_and_second_reading",
    "an attempt without test_read_started not a reading (reviewer 6)": DE + "test_an_earlier_attempt_without_test_read_started_is_a_reading",
    "hooks accepted with the delivered configuration": D + "test_hooks_refused_with_the_delivered_configuration",
    "dev mismatch ignored": DE + "test_dev_mismatch_stops_before_the_test",
    "dev tolerance ten times wider": DE + "test_dev_mismatch_stops_before_the_test",
    "dev discordant decisions ignored": DE + "test_dev_decision_flip_within_tolerance_is_a_mismatch",
    "test_read_started not written before the test (reviewer 1)": DE + "test_status_written_before_the_test_lists",
    "re-verification before the test skipped": DE + "test_configuration_changed_during_the_evaluation",
    "refused opens not checked at each step": DE + "test_a_swallowed_refused_open_stops_at_the_next_step",
    "cap not checked at each step": DE + "test_cap_gives_incomplete_without_reading_the_test",
    "C2 units.csv not compared": D + "test_e00_gate_archeval",
    "C5 units.csv not compared": D + "test_e00_gate_aneteval",
    "test frame identifiers not compared with E00": DE + "test_test_frames_differing_from_e00_with_equal_counts_stop",
    "test subjects not compared with E00 (reviewer 5)": DE + "test_test_frames_with_other_subjects_stop",
    "E00 checkpoint not compared": D + "test_e00_checkpoint",
    "ResNet-18 copies not compared": D + "test_resnet_copy_not_identical",
    "parent checkpoint not compared": D + "test_parent_checkpoint_not_listed",
    "trial status not pinned": D + "test_trial_status_sha",
    "trial configuration and units not checked": D + "test_trial_units",
    "2x2 status not re-checked (reviewer 7a)": DE + "test_status_and_sums_changed_during_the_evaluation",
    "evaluation status not re-checked (reviewer 7b)": DE + "test_status_and_sums_changed_during_the_evaluation",
    "pre-registrations of the two branches not compared (reviewer 8)": D + "test_upstream_branches_with_different_pre_registrations",
    "Monte Carlo: unit rows of s_mc not compared (reviewer 10)": D + "test_montecarlo_unit_row_s_mc",
    "TMPDIR inside the input root accepted": DE + "test_temporary_folder_inside_the_input_root_refused",
    "test_read text not checked": B + "test_refusals",
    "exception lifts every rule": EG + "test_the_exception_lifts_only_the_names",
    "guard exception by file identity only, without the resolved path": EG + "test_a_declared_e00_file_under_another_case_refused",
    "own restricted: any name exempt": EG + "test_own_restricted_files_by_folder_identity_and_name",
    "guardian: threshold not checked": DG + "test_guardian_passes_and_stops",
    "guardian: missing units accepted": DG + "test_guardian_passes_and_stops",
    "identifier spanning folds accepted": DG + "test_identifiers",
    "draws of the analysis 1,000": DE + "test_pass_outputs_and_numbers",
    "differences of the gaps with the effect terms (reviewer 3)": DE + "test_pass_outputs_and_numbers",
    "gaps per cell without intervals": DE + "test_pass_outputs_and_numbers",
    "Monte Carlo scale not in pp (reviewer 2)": DE + "test_pass_outputs_and_numbers",
    "Monte Carlo label with 3 x s_MC": DG + "test_montecarlo_rows_label",
    "figure: A and D swapped (reviewer 4)": DE + "test_pass_outputs_and_numbers",
    "one class: bona fide and attack columns swapped": DE + "test_one_class_units_counted",
    "outputs not separated by registration": DE + "test_pass_outputs_and_numbers",
    "non-finite test scores ignored": DE + "test_non_finite_test_scores",
    "non-finite count dropped": DE + "test_non_finite_test_scores",
    "MISMATCH exit code 1": DE + "test_dev_mismatch_stops_before_the_test",
    "NON_FINITE_TEST exit code 1": DE + "test_non_finite_test_scores",
    "restricted scores not kept after a failed reading": DE + "test_test_frames_differing_from_e00_with_equal_counts_stop",
    "make_record: merge by the first parent": C + "test_make_record_squash_refused",
    "make_record: subject not checked": C + "test_make_record_subject_without_the_pull_request_refused",
    "make_record: same merge for two pull requests accepted": C + "test_make_record_same_merge_for_two_pull_requests_refused",
    "make_record: files not compared": C + "test_make_record_found",
    "make_record: branch not compared": C + "test_make_record_found",
    "make_record: existing record overwritten": C + "test_make_record_other_refusals",
    "make_config: published record of a run not required": I + "test_trial_runs",
    "make_config: regenerated configuration not compared": I + "test_trial_runs",
    "make_config: public SHA256SUMS of an evaluation not compared": I + "test_evaluations_public_sums",
    "make_config: registered local file not compared": I + "test_registrations",
    "make_config: missing head accepted": I + "test_pr_head",
    "make_config: existing configuration overwritten": I + "test_main_does_not_overwrite_without_force",
    "launch: nice not checked": H + "test_refusals_leave_the_attempt_free",
    "launch: evaluate on battery": H + "test_refusals_leave_the_attempt_free",
    "launch: evaluate after a failed check-inputs": H + "test_refusals_leave_the_attempt_free",
    "launch: dirty tree accepted": H + "test_refusals_leave_the_attempt_free",
    "launch: start line condition inverted": H + "test_evaluate_refused_before_its_folder",
}
# mutazione di controllo, che deve SOPRAVVIVERE alla suite intera
CONTROL = [("control (must survive): a comment changed", S, "# ============================================================================ uscite\n",
            "# ============================================================================ uscite pubbliche\n")]
# mutazioni equivalenti, dichiarate con il motivo e non eseguite
EQUIVALENT = []


def pairs(x) -> tuple:
    return x if isinstance(x, tuple) else (x,)


def copy_tree(dst: Path) -> Path:
    code = dst / "code"
    (code / "scripts").mkdir(parents=True, exist_ok=True)
    for p in sorted((ROOT / "scripts").glob("*.py")):
        shutil.copy2(p, code / "scripts" / p.name)
    for rel in OWN:
        (code / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / rel, code / rel)
    return code


def suite_tests() -> set:
    """Le coppie Classe.metodo dei test della suite, lette dal sorgente."""
    out, cls = set(), None
    for line in (ROOT / TESTS).read_text(encoding="utf-8").splitlines():
        m = re.match(r"class (\w+)\(", line)
        if m:
            cls = m.group(1)
        m = re.match(r"    def (test_\w+)\(", line)
        if m and cls:
            out.add(f"{cls}.{m.group(1)}")
    return out


def summary(stdout: str, stderr: str) -> str:
    """Il riepilogo di unittest nella forma «tests run: N, failures: F, errors: E, skipped: K» (o «no test summary»)."""
    text = stderr + stdout
    m = re.search(r"^Ran (\d+) tests? in", text, re.M)
    end = re.search(r"^(OK|FAILED)(?: \(([^)]*)\))?\s*$", text, re.M)
    if not m or not end:
        return "no test summary"
    kv = dict(x.split("=") for x in (end.group(2) or "").split(", ") if "=" in x)
    return f"tests run: {m.group(1)}, failures: {kv.get('failures', 0)}, errors: {kv.get('errors', 0)}, skipped: {kv.get('skipped', 0)}"


def last_error(stderr: str, test: str) -> str:
    """La riga dell'errore del test (tipo e messaggio) dall'uscita di unittest, con i percorsi tolti."""
    cls, meth = test.split(".")
    m = re.search(rf"^(?:FAIL|ERROR): {meth} \((?:__main__\.)?{cls}[^)]*\)[^\n]*\n(?:[^\n]*\n)?-+\n(.*?)(?=^=+$|^-{{20,}}$|\Z)", stderr, re.M | re.S)
    if not m:
        return "no traceback"
    lines = [ln for ln in m.group(1).splitlines() if ln.strip() and not ln.startswith(" ")]
    named = [ln for ln in lines if re.match(r"^[\w.]*(Error|Exception|Failure|Exceeded)\b", ln)]
    text = named[0] if named else (lines[-1] if lines else "no message")
    return re.sub(r"(/[^\s'\"]+)+", "<path>", text)[:160]


def run_tests(code: Path, tmp: Path, test: str = None) -> tuple:
    """La suite sulla copia (intera, oppure solo il test dato): codice d'uscita, riepilogo, motivi dei salti, test falliti
    in ordine (Classe.metodo) e stderr."""
    tmp.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "TMPDIR": str(tmp), "CUDA_VISIBLE_DEVICES": "-1", "TF_CPP_MIN_LOG_LEVEL": "2"}
    r = subprocess.run([sys.executable, "-I", "-B", TESTS, "-v"] + ([test] if test else []), cwd=code, env=env, capture_output=True, text=True,
                       timeout=3600)
    line = summary(r.stdout, r.stderr)
    skips = tuple(sorted(set(re.findall(r"\.\.\. skipped '([^']*)'", r.stderr))))
    failed = []
    for m in re.finditer(r"^(?:FAIL|ERROR): (\w+) \((?:__main__\.)?([\w.]+)\)", r.stderr, re.M):
        parts = m.group(2).split(".")
        cls = parts[-2] if len(parts) > 1 and parts[-1] == m.group(1) else parts[-1]
        name = f"{cls}.{m.group(1)}"
        if name not in failed:
            failed.append(name)
    return r.returncode, line, skips, failed, r.stderr


def verdict(rc: int, line: str, failed: list, expected, skips=()) -> str:
    m = re.match(r"tests run: (\d+), failures: (\d+), errors: (\d+), skipped: (\d+)", line)
    if not m:
        return "invalid"
    if int(m.group(2)) + int(m.group(3)) > 0:
        return "killed" if expected is None or expected in failed else "invalid"
    if expected is not None and int(m.group(4)) > 0:
        # il test dichiarato è stato saltato: per un motivo dichiarato in NOT_RUN_HERE la mutazione non si esegue qui
        return "not run here" if skips and all(s in NOT_RUN_HERE for s in skips) else "invalid"
    return "survived" if rc == 0 else "invalid"


def one(tmp: Path, i: int, name: str, target: str, old, new, expected=None) -> tuple:
    work = tmp / f"work{i}"
    code = copy_tree(work)
    f = code / target
    text = f.read_text(encoding="utf-8")
    for o, n in zip(pairs(old), pairs(new)):
        text = text.replace(o, n, 1)
    f.write_text(text, encoding="utf-8")
    # TMPDIR accanto alla copia, non dentro la cartella che contiene il repository copiato (la guardia la rifiuterebbe)
    rc, line, skips, failed, err = run_tests(code, tmp / f"tmpdir{i}", expected)
    shutil.rmtree(work, ignore_errors=True)
    shutil.rmtree(tmp / f"tmpdir{i}", ignore_errors=True)
    v = verdict(rc, line, failed, expected, skips)
    if v == "not run here":
        return name, v, f"{line}; declared: {expected}; skipped: {'; '.join(skips)}"
    note = f"{line}; first failing: {failed[0] if failed else 'none'}"
    if expected:
        note += f"; declared: {expected}" + ("" if expected in failed else " (not among the failing tests)")
        if expected in failed:
            note += f"; error: {last_error(err, expected)}"
    return name, v, note


def main() -> int:
    ap = argparse.ArgumentParser(description="Mutation check of pad_bn_factorial_eval.py, its definitions and delivery/bn2x2eval (offline, synthetic)")
    ap.add_argument("--list", action="store_true", help="list the mutations and check the patterns and the declared tests")
    ap.add_argument("--only", action="append", default=None, help="run only the named mutations (with the unmutated copy and the control)")
    a = ap.parse_args()
    tmpdir = Path(tempfile.gettempdir()).resolve()
    if tmpdir == ROOT.resolve() or ROOT.resolve() in tmpdir.parents or tmpdir in Path.home().resolve().parents or tmpdir == Path.home().resolve():
        print("ERROR: TMPDIR must be outside the repository and must not contain the home folder")
        print("RESULT: FAIL")
        return 1
    allm = MUTANTS + CONTROL + [m[:4] for m in EQUIVALENT]
    problems = [f"{n}: the pattern occurs {k} times in {t} (expected exactly once)"
                for n, t, old, _ in allm for o in pairs(old) if (k := (ROOT / t).read_text(encoding="utf-8").count(o)) != 1]
    names = [n for n, *_ in allm]
    problems += [f"duplicated mutation name: {n}" for n in sorted({n for n in names if names.count(n) > 1})]
    problems += [f"--only {n!r}: no such mutation" for n in (a.only or []) if n not in names]
    tests = suite_tests()
    problems += [f"{n}: no declared test" for n, *_ in MUTANTS if n not in DECLARED]
    problems += [f"declared test of an unknown mutation: {n}" for n in DECLARED if n not in [m[0] for m in MUTANTS]]
    problems += [f"{n}: declared test {t} is not in the suite" for n, t in DECLARED.items() if t not in tests]
    for p in problems:
        print(f"ERROR: {p}", file=sys.stderr)
    if problems:
        print("RESULT: FAIL (a declared mutation no longer matches the code or the suite)")
        return 1
    if a.list:
        for n, t, _, _ in MUTANTS:
            print(f"{n}  [{t}] -> {DECLARED[n]}")
        for n, t, _, _ in CONTROL:
            print(f"{n}  [{t}] (must survive the whole suite)")
        for n, t, _, _, why in EQUIVALENT:
            print(f"EQUIVALENT {n}  [{t}]: {why}")
        print(f"{len(MUTANTS)} mutations, {len(CONTROL)} control mutation and {len(EQUIVALENT)} declared equivalent, every pattern found exactly "
              "once, every declared test in the suite")
        return 0
    mutants = [m for m in MUTANTS if a.only is None or m[0] in a.only]
    killed = invalid = survived_controls = not_run = 0
    t0 = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="bn2x2eval-mutations-") as tmp:
        tmp = Path(tmp)
        rc, line, base_skips, failed, _ = run_tests(copy_tree(tmp / "base"), tmp / "tmpdir_base")
        print(f"unmutated copy: {TESTS} exit {rc} ({line})", flush=True)
        for s in base_skips:
            print(f"unmutated copy: skipped: {s}", flush=True)
        if rc or not re.fullmatch(r"tests run: \d+, failures: 0, errors: 0, skipped: \d+", line) or any(s not in SKIP_OK for s in base_skips):
            print("RESULT: FAIL (the tests do not pass on the unmutated copy, or skip tests for a reason that is not declared)")
            return 1
        for i, (n, t, old, new) in enumerate(CONTROL):
            name, v, note = one(tmp, len(MUTANTS) + i, n, t, old, new)
            survived_controls += v == "survived"
            print(f"CONTROL   {v.upper():<9} {name} ({note})", flush=True)
        for n, t, _, _, why in EQUIVALENT:
            print(f"EQUIVALENT {n} [{t}]: {why}", flush=True)
        for i, (n, t, old, new) in enumerate(mutants):
            name, v, note = one(tmp, i, n, t, old, new, DECLARED[n])
            killed += v == "killed"
            invalid += v == "invalid"
            not_run += v == "not run here"
            print(f"{v.upper():<9} {name} ({note})", flush=True)
            if v == "invalid":
                print(f"ERROR: invalid mutant {name!r}: the declared test did not fail ({note})", file=sys.stderr)
    print(f"mutations killed: {killed}/{len(mutants) - not_run}" + (f" ({invalid} invalid)" if invalid else "")
          + (f"; not run here: {not_run} (declared reason in their verdict lines)" if not_run else "") + ("" if a.only is None else " (selection)"))
    print(f"control mutations survived: {survived_controls}/{len(CONTROL)}; declared equivalent (not run): {len(EQUIVALENT)}")
    print(f"campaign wall time: {time.monotonic() - t0:.0f} s")
    ok = killed == len(mutants) - not_run and survived_controls == len(CONTROL)
    print("RESULT: " + ("PASS" if ok else "FAIL") + ("" if a.only is None else " (selection only: run without --only for the campaign)"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
