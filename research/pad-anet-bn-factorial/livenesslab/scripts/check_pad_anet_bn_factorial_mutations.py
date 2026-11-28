"""
Controllo delle mutazioni di scripts/pad_anet_bn_factorial.py, delivery/anetbn2x2/make_config.py e
delivery/anetbn2x2/launch.zsh (la prova BN 2x2 delle tre AttackNet), offline e deterministico, con il meccanismo della
campagna registrata (scripts/check_pad_arch_bn_factorial_mutations.py, PR #43), riusata per importazione: le sue
funzioni (copia del codice, una mutazione alla volta, solo il test dichiarato sulla copia mutata, verdetto, mutazione di
controllo e mutazioni dichiarate ridondanti con la suite intera, --list e --only) girano con le costanti di questo file
(suite, file mutati, mutazioni e test dichiarati). Una sola differenza dichiarata: la copia contiene anche i file di
delivery/ che la suite legge (il lanciatore registrato, i make_config dei mondi sintetici riusati, la configurazione
consegnata della PR #27, i file del piano della PR A), così la suite non salta nulla sulla copia.

Ogni mutazione dichiara in DECLARED il test (Classe.metodo) che deve ucciderla per la ragione giusta. Nessun dato reale:
la suite usa solo array sintetici e modelli minuscoli. Le mutazioni girano una alla volta (un solo processo TensorFlow per
volta). TMPDIR deve stare fuori dal repository e non contenere la cartella home.

  .venv/bin/python -I -B scripts/check_pad_anet_bn_factorial_mutations.py              # tutte le mutazioni, una alla volta
  .venv/bin/python -I -B scripts/check_pad_anet_bn_factorial_mutations.py --list       # l'elenco, con la verifica dei modelli e dei test
  .venv/bin/python -I -B scripts/check_pad_anet_bn_factorial_mutations.py --only "<nome>" [--only ...]   # una selezione
"""
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import check_pad_arch_bn_factorial_mutations as M  # noqa: E402

TESTS = "scripts/check_pad_anet_bn_factorial.py"
S = "scripts/pad_anet_bn_factorial.py"
MC = "delivery/anetbn2x2/make_config.py"
L = "delivery/anetbn2x2/launch.zsh"
OWN = (S, TESTS, "scripts/check_pad_anet_bn_factorial_mutations.py", MC, L)
# i file di delivery/ letti dalla suite e dai mondi sintetici che riusa (nessun dato)
EXTRA = ("delivery/archbn2x2/launch.zsh", "delivery/anetrun/make_config.py", "delivery/anetcmp/make_config.py",
         "delivery/bnrecal/nuaa_bn_recalibration.json", "delivery/pad-attacknet-comparison/plan/run_matrix.csv",
         "delivery/pad-attacknet-comparison/plan/run_order.csv")
# (nome, file mutato, testo cercato, testo sostitutivo)
MUTANTS = [
    # motore registrato e sostituzioni
    ("engine SHA-256 not checked", S, "    if sha256_bytes(b) != ENGINE_SHA256:\n", "    if False:\n"),
    ("substitution count not checked", S, "        if text.count(old) != count:\n", "        if False:\n"),
    ("run id of the registered trial kept", S, "'    rid = f\"{date}-ANETBN2X2-{cfg', 1),", "'    rid = f\"{date}-ARCHBN2X2-{cfg', 1),"),
    ("read guard condition of the engine not substituted", S,
     "     '    if not set(FORBIDDEN_REQUIRED) <= set(rg[\"forbidden_paths\"]) or not set(REQUIRED_PATTERNS)', 1),",
     "     '    if \"results/archeval\" not in rg[\"forbidden_paths\"] or not set(REQUIRED_PATTERNS)', 1),"),
    ("dropout layers of the configuration not compared", S, "'    if dr[\"networks\"] != EXPECTED_DROPOUT:\\n", "'    if dr[\"networks\"] != dr[\"networks\"]:\\n"),
    # costanti
    ("aneteval not required in the read guard", S, 'FORBIDDEN_REQUIRED = ("results/archeval", "results/aneteval")', 'FORBIDDEN_REQUIRED = ("results/archeval",)'),
    ("recipe of the C2 trainer", S, 'RECIPE_SOURCE = ("scripts/pad_anet_comparison.py", "anet_trainer", "aug")',
     'RECIPE_SOURCE = ("scripts/pad_anet_comparison.py", "trial_trainer", "aug")'),
    ("run id pattern of the registered scopes", S, "(pilot|p4-36|p12-36|custom)", "(pilot|p4-24|p12-24|custom)"),
    ("aneteval not protected as an output", S, '"EXTRA_PROTECTED": NR.EXTRA_PROTECTED + ("results/anetrun", "results/aneteval", "results/archbn2x2"),',
     '"EXTRA_PROTECTED": NR.EXTRA_PROTECTED + ("results/anetrun", "results/archbn2x2"),'),
    ("determinism on one network only", S, 'DETERMINISM = {"cell": "E11", "networks": list(NETWORKS), "units": "first"}',
     'DETERMINISM = {"cell": "E11", "networks": ["AttackNetV1"], "units": "first"}'),
    ("pilot on seed 43", S, '        return [{"run": run[n], "network": n, "fold": 1, "seed": 42} for n in NETWORKS]',
     '        return [{"run": run[n], "network": n, "fold": 1, "seed": 43} for n in NETWORKS]'),
    ("p12-36 at patience 4", S, '    p = {"pilot": 4, "p4-36": 4, "p12-36": 12}[scope]', '    p = {"pilot": 4, "p4-36": 4, "p12-36": 4}[scope]'),
    # adattatore di pad_arch_run
    ("checkpoint not checked against the registry", S, "        return C.check_loaded(model, self.cfg_c5, network)", "        return None"),
    ("every name of pad_arch_run reachable", S, '        raise AttributeError(f"{k} is not used by the engine through pad_arch_run in this command")',
     "        return getattr(R, k)"),
    ("estimator orders of C2", S, "        return {n: list(AN.bn_order(n)) for n in NETWORKS}", "        return R.expected_orders()"),
    # struttura
    ("network outside the AttackNets accepted", S, "    if network not in NETWORKS:\n        refuse(", "    if False:\n        refuse("),
    ("layer classes not checked", S, '    if bad:\n        refuse("layers of classes outside', '    if False:\n        refuse("layers of classes outside'),
    ("topology not compared with the registry", S, "    if topo != want:", "    if False:"),
    ("topological order not checked", S, "        if any(pos[i] >= pos[n] for i in topo[n][1]):", "        if False:"),
    ("Dropout rates not compared", S, '    if drops != {k: float(v) for k, v in dc["layers"].items()}:', "    if False:"),
    ("noise_shape not checked", S, '    if any(l.noise_shape is not None for l in model.layers if type(l).__name__ == "Dropout"):', "    if False:"),
    ("ancestors reduced to the direct inputs", S, "            s |= out[i] | {i}", "            s |= {i}"),
    ("dropout_dense active", S, "    active = [d for d in drops if any(d in anc[b] for b in bns)]", "    active = list(drops)"),
    ("every active Dropout upstream of every BN", S, "    upstream = {b: [d for d in active if d in anc[b]] for b in bns}",
     "    upstream = {b: list(active) for b in bns}"),
    # percorso sul grafo
    ("merge inputs in reverse order", S, "                    xs = [out[j] for j in ins[layer.name]]", "                    xs = [out[j] for j in reversed(ins[layer.name])]"),
    ("layers called with training=True in the walk", S, "                        out[layer.name] = layer(x, training=False)",
     "                        out[layer.name] = layer(x, training=True)"),
    ("output freed before the target", S, "        uses = collections.Counter(i for n in names[:last + 1] for i in ins[n])",
     "        uses = collections.Counter(i for n in names[:last] for i in ins[n])"),
    ("masks not counted", S, "                        if counter is not None and layer.name in count:", "                        if False:"),
    ("masks of another layer", S, "E.mask_of(d, v, layer.name, tuple(x.shape[1:]), rate)", 'E.mask_of(d, v, "dropout1", tuple(x.shape[1:]), rate)'),
    ("masks without the view", S, "E.mask_of(d, v, layer.name", "E.mask_of(d, 101, layer.name"),
    ("Dropout layers skipped instead of masked", S, "                        out[layer.name] = E.apply_dropout(tf, x, keep, rate)",
     "                        out[layer.name] = x"),
    # unità, codice, ricetta
    ("network of the run not checked", S, '        if NR.RUNS[u["run"]][0] != u["network"]:', "        if False:"),
    ("code pins not compared", S, '    bad = [f for f in CODE_FILES if got[f] != cfg["code"][f]]', "    bad = []"),
    ("Keras module not compared", S, '    if k != cfg["keras_functions"]["sha256"]:', "    if False:"),
    ("recipe operations not compared", S, '    if r["operations"] != E.RECIPE:', "    if False:"),
    ("recipe divisions and training flag not checked", S, '    if r["divisions_by_255"] != 1 or not r["applied_with_training_true"]:', "    if False:"),
    # file fissati dei run genitori
    ("package SHA256SUMS not checked", S, "    pins.package = NR.package_check(base, run_cfg)", "    pins.package = {}"),
    ("trial record SHA-256 not compared", S, '        if sha256_bytes(read_regular(folder / fn, f"trial record {fn}")) != tr[key]:', "        if False:"),
    ("unofficial trial accepted", S,
     '    if pins.trial["run_id"] != tr["run_id"] or pins.trial.get("hooks", {}).get("official_configuration") is not True:',
     '    if pins.trial["run_id"] != tr["run_id"]:'),
    ("run order not checked", S, '    if [r["run"] for r in parse_csv(plan["run_order"], C.ORDER_COLUMNS, "run_order.csv")] != list(NR.RUNS):',
     "    if False:"),
    ("PR #27 configuration not compared", S, '    if sha256_bytes(brb) != pins.cfg_c5["bn_recalibration_config"]["sha256"]:', "    if False:"),
    ("code of the two configurations not compared", S, "    if {k: v for k, v in pins.code.items() if k in code_c5} != code_c5:", "    if False:"),
    ("estimator batch not compared", S, '    if pins.bn_cfg["evaluation"]["batch"] != run_cfg["estimator"]["batch"]:', "    if False:"),
    ("estimator orders not compared", S,
     '        if run_cfg["estimator"]["orders"][n] != pins.cfg_c5["architectures"]["networks"][n]["batchnorm_names"]:', "        if False:"),
    ("threads of the pre-registration not compared", S,
     '    if (th["intra_op"], th["inter_op"]) != (cfg["threads"]["intra_op"], cfg["threads"]["inter_op"]):', "    if False:"),
    ("frozen note not compared", S, '        if h != an["sha256"]:', "        if False:"),
    ("units outside the plan accepted", S, '        if (u["fold"], u["seed"]) not in {(p["fold"], p["seed"]) for p in pins.positions[u["run"]]}:',
     "        if False:"),
    # stime
    ("estimate: duplicates over the dropout layers", S, '        s["duplicates"] = 2 * chain(reusable, views)', '        s["duplicates"] = 2 * chain(drop, views)'),
    ("estimate: repetition not counted", S, '        s["repeat"] = s["E11"]', '        s["repeat"] = 0.0'),
    ("estimate: E01 on every layer", S, "    drop = [n for n in order if n not in reusable]", "    drop = list(order)"),
    ("measure: reusable layers of E10", S, '"reusable": E.reuse_eligible(st, "E01", order)}', '"reusable": E.reuse_eligible(st, "E10", order)}'),
    # make_config
    ("make_config: p12-36 with Monte Carlo halves", MC, '    "p12-36": {"cap": 1140, "duplicate_check": "first", "mc": [], "report": True,',
     '    "p12-36": {"cap": 1140, "duplicate_check": "first", "mc": list(A.P4_RUNS), "report": True,'),
    ("make_config: pilot without explicit duplicates on every unit", MC, '    "pilot": {"cap": 220, "duplicate_check": "all",',
     '    "pilot": {"cap": 220, "duplicate_check": "first",'),
    ("make_config: archeval only in the read guard", MC, '"forbidden_paths": list(A.FORBIDDEN_REQUIRED)', '"forbidden_paths": ["results/archeval"]'),
    ("make_config: delivery test results not in the read guard", MC,
     '"forbidden_paths": list(A.FORBIDDEN_REQUIRED) + list(DELIVERY_TEST_RESULTS)', '"forbidden_paths": list(A.FORBIDDEN_REQUIRED)'),
    ("make_config: dropout networks shared with the module", MC, '        "dropout": {"networks": json.loads(json.dumps(A.EXPECTED_DROPOUT)),',
     '        "dropout": {"networks": A.EXPECTED_DROPOUT,'),
    ("make_config: parent run of another network", MC, '"anet_v2_1_p4": "20261122-ANETRUN-v2_1-p4-9dfca6b"', '"anet_v2_1_p4": "20261122-ANETRUN-v2_2-p4-bd28e4b"'),
    # lanciatore
    ("launch: views prefix of another command", L, "  left=$(ls $tmp | grep -c '^archbn2x2-views-')", "  left=$(ls $tmp | grep -c '^anetbn2x2-views-')"),
    ("launch: the registered command launched", L, 'caffeinate -dims $py -I -B scripts/pad_anet_bn_factorial.py "${args[@]}"',
     'caffeinate -dims $py -I -B scripts/pad_arch_bn_factorial.py "${args[@]}"'),
    ("launch: log folder variable of the registered command", L, "log_dir=${ANETBN2X2_LOG_DIR:-}", "log_dir=${ARCHBN2X2_LOG_DIR:-}"),
    ("launch: nice value not checked", L, "[[ $nice_now == 0 ]] || refuse", "[[ 0 == 0 ]] || refuse"),
    ("launch: dirty work tree accepted", L, "  [[ $dirty == 0 ]] || refuse", "  [[ 0 == 0 ]] || refuse"),
]
A_ = "TestAEngine."
B_ = "TestBConfig.test_"
C_ = "TestCStructure.test_"
D_ = "TestDMoments.test_"
E_ = "TestEPins.test_pins_refusals"
Z_ = "TestZBTrialStops.test_"
H_ = "TestHLaunch.test_"
DECLARED = {
    "engine SHA-256 not checked": A_ + "test_changed_engine_refused",
    "substitution count not checked": A_ + "test_changed_engine_refused",
    "run id of the registered trial kept": Z_ + "refusals_before_any_folder",
    "read guard condition of the engine not substituted": B_ + "closed_sets_and_fixed_values",
    "dropout layers of the configuration not compared": B_ + "closed_sets_and_fixed_values",
    "aneteval not required in the read guard": B_ + "closed_sets_and_fixed_values",
    "recipe of the C2 trainer": A_ + "test_recipe_of_the_anet_trainer",
    "run id pattern of the registered scopes": A_ + "test_constants",
    "aneteval not protected as an output": A_ + "test_constants",
    "determinism on one network only": "TestZATrialPass.test_controls_pass",
    "pilot on seed 43": A_ + "test_pilot_is_the_first_position_of_the_plan",
    "p12-36 at patience 4": A_ + "test_scope_units_and_make_config_scopes",
    "checkpoint not checked against the registry": C_ + "checkpoint_checked_against_the_registry",
    "every name of pad_arch_run reachable": A_ + "test_private_engine_and_registered_module_untouched",
    "estimator orders of C2": A_ + "test_private_engine_and_registered_module_untouched",
    "network outside the AttackNets accepted": C_ + "structure_refusals",
    "layer classes not checked": C_ + "structure_refusals",
    "topology not compared with the registry": C_ + "structure_refusals",
    "topological order not checked": C_ + "structure_refusals",
    "Dropout rates not compared": C_ + "structure_refusals",
    "noise_shape not checked": C_ + "structure_refusals",
    "ancestors reduced to the direct inputs": C_ + "three_attacknets_accepted",
    "dropout_dense active": C_ + "three_attacknets_accepted",
    "every active Dropout upstream of every BN": C_ + "three_attacknets_accepted",
    "merge inputs in reverse order": D_ + "walk_equals_sub_model_on_the_three_networks",
    "layers called with training=True in the walk": D_ + "walk_equals_sub_model_on_the_three_networks",
    "output freed before the target": D_ + "walk_keeps_an_output_used_by_the_target",
    "masks not counted": D_ + "only_upstream_dropout_and_inference",
    "masks of another layer": D_ + "walk_equals_the_registered_chain_on_livenessnet",
    "masks without the view": D_ + "walk_equals_the_registered_chain_on_livenessnet",
    "Dropout layers skipped instead of masked": D_ + "walk_equals_the_registered_chain_on_livenessnet",
    "network of the run not checked": A_ + "test_check_units_network_of_the_run",
    "code pins not compared": Z_ + "code_pins",
    "Keras module not compared": Z_ + "code_pins",
    "recipe operations not compared": A_ + "test_recipe_of_the_anet_trainer",
    "recipe divisions and training flag not checked": A_ + "test_recipe_of_the_anet_trainer",
    "package SHA256SUMS not checked": E_,
    "trial record SHA-256 not compared": E_,
    "unofficial trial accepted": E_,
    "run order not checked": E_,
    "PR #27 configuration not compared": E_,
    "code of the two configurations not compared": "TestEPins.test_pins_code_of_the_two_configurations",
    "estimator batch not compared": "TestEPins.test_pins_estimator_batch_and_orders",
    "estimator orders not compared": "TestEPins.test_pins_estimator_batch_and_orders",
    "threads of the pre-registration not compared": Z_ + "threads_of_the_preregistration",
    "frozen note not compared": Z_ + "frozen_note_changed",
    "units outside the plan accepted": Z_ + "unit_outside_the_plan",
    "estimate: duplicates over the dropout layers": A_ + "test_estimate_unit_composition",
    "estimate: repetition not counted": A_ + "test_estimate_unit_composition",
    "estimate: E01 on every layer": A_ + "test_estimate_unit_composition",
    "measure: reusable layers of E10": C_ + "measure_costs_on_small_models",
    "make_config: p12-36 with Monte Carlo halves": A_ + "test_scope_units_and_make_config_scopes",
    "make_config: pilot without explicit duplicates on every unit": A_ + "test_scope_units_and_make_config_scopes",
    "make_config: archeval only in the read guard": B_ + "generated_configuration_accepted",
    "make_config: delivery test results not in the read guard": B_ + "read_guard_on_delivery_test_results",
    "make_config: dropout networks shared with the module": B_ + "closed_sets_and_fixed_values",
    "make_config: parent run of another network": B_ + "generated_configuration_accepted",
    "launch: views prefix of another command": H_ + "views_folder_left",
    "launch: the registered command launched": H_ + "trial_launched_after_check_inputs_with_every_condition",
    "launch: log folder variable of the registered command": H_ + "trial_launched_after_check_inputs_with_every_condition",
    "launch: nice value not checked": H_ + "nice_not_zero",
    "launch: dirty work tree accepted": H_ + "dirty_work_tree",
}
# mutazione di controllo: solo un commento; deve SOPRAVVIVERE
CONTROL = [("control: comment only", S, "def graph_of(model) -> dict:\n", "def graph_of(model) -> dict:  # control mutant: comment only\n")]
# dichiarata ridondante, deve SOPRAVVIVERE: togliere le uscite quando l'ultimo strato le ha usate cambia solo la memoria
REDUNDANT = [("declared redundant (must survive): outputs of the walk never freed", S,
              "                        if left[j] == 0:\n                            del out[j]",
              "                        if left[j] == 0:\n                            pass")]


def copy_tree(dst: Path) -> Path:
    """copy_tree della campagna registrata (ogni scripts/*.py, i file di OWN, l'architettura di riferimento) più EXTRA."""
    code = REGISTERED_COPY_TREE(dst)
    for rel in EXTRA:
        if (ROOT / rel).is_file():
            (code / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / rel, code / rel)
    return code


def tests_in(path: Path) -> set:
    """Le coppie Classe.metodo definite nel sorgente di una suite (come suite_tests della campagna registrata)."""
    out, cls = set(), None
    for line in path.read_text(encoding="utf-8").splitlines():
        m = M.re.match(r"class (\w+)\(", line)
        if m:
            cls = m.group(1)
        m = M.re.match(r"    def (test_\w+)\(", line)
        if m and cls:
            out.add(f"{cls}.{m.group(1)}")
    return out


def suite_tests() -> set:
    """I test della suite, più quelli che TestHLaunch eredita da TestHLaunch della suite registrata."""
    inherited = {t for t in tests_in(ROOT / "scripts" / "check_pad_arch_bn_factorial.py") if t.startswith("TestHLaunch.")}
    return tests_in(ROOT / TESTS) | inherited


REGISTERED_COPY_TREE = M.copy_tree
for _k, _v in {"TESTS": TESTS, "S": S, "L": L, "OWN": OWN, "MUTANTS": MUTANTS, "DECLARED": DECLARED, "CONTROL": CONTROL,
               "REDUNDANT": REDUNDANT, "copy_tree": copy_tree, "suite_tests": suite_tests}.items():
    setattr(M, _k, _v)


if __name__ == "__main__":
    sys.exit(M.main())
