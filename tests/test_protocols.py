import pytest

from self_assembling_games import (
    Profile,
    build,
    conventional_kinds,
    evaluate,
    load_profile,
    run_ensemble,
)


def test_semantic_baselines_for_ordering_addition_and_box():
    # The exact finite source distributions, independently of adaptive trajectories.
    pairs = [(a, b) for a in range(7) for b in range(7)]
    assert sum(a < b for a, b in pairs) / len(pairs) == pytest.approx(3 / 7)
    assert sum(a == b for a, b in pairs) / len(pairs) == pytest.approx(1 / 7)
    assert sum(a + b == 5 for a in range(6) for b in range(6)) / 36 == pytest.approx(
        1 / 6
    )
    assert (0.5 * 10 + 0.5 * 9) / 10 == 0.95
    assert (2 / 3) ** 2 + (1 / 3) ** 2 == pytest.approx(5 / 9)


def test_nonadjacent_evaluation_keeps_training_state():
    from self_assembling_games import held_out_ordering

    sim = build("tr-part.demo")
    before = sim.snapshot()
    held_out_ordering(sim, samples=50)
    assert sim.snapshot() == before


def test_forgetting_extinction_and_mutator_protection():
    from self_assembling_games.games import forget_signal

    sim = build("inv.forget-type.demo")
    rt = sim.runtime
    identity = rt.table_id("sender", 0)
    rt.insert(identity, "rare")
    receiver = rt.add_table("R", "rare", [0, 1, 2], {"rule": "R1"})
    rt.forced = [0]
    forget_signal(rt, sim.profile.parameters["forgetting"])
    assert rt.tables[identity].options == ["mutator"] and receiver not in rt.tables
    assert rt.tables[identity].weights.tolist() == [1]


def test_failed_existing_pair_creates_a_persistent_row():
    sim = build("ord.demo")
    rt = sim.runtime
    for module in ["A", "B"]:
        for x in range(7):
            identity = rt.table_id(module, x)
            rt.insert(identity, module + "0")
            rt.tables[identity].current = module + "0"
    # nature 0,0; receiver chooses '<', a wrong act for equality.
    rt.forced = [0, 0, 0]
    sim.step()
    assert rt.table_id("R", ["A0", "B0"]) in rt.tables


def test_conventional_kinds_use_actual_policy():
    sim = build("cod.demo")
    for x in range(4):
        sim.set_policy("A", x, x // 2)
    assert conventional_kinds(sim, "A") == [[0, 1], [2, 3]]


def test_validation_rejects_ambiguous_or_invalid_environment_fields():
    cases = [
        ("att-b.value.demo", "binding", "hidden"),
        ("box.demo", "placement", "sometimes"),
        ("tr-part.demo", "pair_sampler", "random"),
        ("comp-nand.1.demo", "selectors", 3),
        ("mh.demo", "host", "uninformed"),
        ("vis.demo", "agents", 1),
        ("meta-oracle.demo", "answer_process", "correlated"),
    ]
    for identifier, field, value in cases:
        profile = load_profile(identifier)
        profile.parameters[field] = value
        with pytest.raises(ValueError):
            profile.validate()


def test_exact_evaluation_branch_limit_and_rng_isolation():
    sim = build("hier.demo")
    before = sim.snapshot()
    with pytest.raises(ValueError, match="max_branches"):
        evaluate(sim, max_branches=2)
    assert sim.snapshot() == before


def test_parallel_ensembles_preserve_seed_results(tmp_path):
    serial = run_ensemble(
        "sig.demo", [4, 7], output=tmp_path / "serial", plays=30, workers=1
    )
    parallel = run_ensemble(
        "sig.demo", [4, 7], output=tmp_path / "parallel", plays=30, workers=2
    )
    assert serial == parallel


def test_success_matrix_can_reward_a_successful_act_negatively():
    profile = Profile(
        "signed-match",
        "SIG",
        {
            "states": 1,
            "signals": 1,
            "actions": 1,
            "payoffs": [[-0.5]],
            "success_matrix": [[True]],
        },
        {"rule": "SIGNED"},
    )
    sim = build(profile)
    outcome = sim.step()
    assert outcome.success and outcome.payoff == -0.5
    assert sim.runtime.tables["sender/0"].weights.tolist() == [1]


def test_existing_resource_limit_is_stable_on_ensemble_resume(tmp_path):
    profile = load_profile("inv.demo")
    profile.parameters["max_tables"] = 3
    first = run_ensemble(profile, [0], output=tmp_path, plays=20)
    assert run_ensemble(profile, [0], output=tmp_path, plays=20) == first


def test_validation_rejects_silent_parameter_mismatches_and_malformed_games():
    ffsr = load_profile("ffsr.demo")
    ffsr.parameters["error"] = 0.25
    with pytest.raises(ValueError, match="learner.error"):
        ffsr.validate()

    inv = load_profile("inv.demo")
    inv.learner["error"] = 0.1
    with pytest.raises(ValueError, match="without exploration error"):
        inv.validate()

    cases = [
        ("hier.demo", "term_cost", float("nan")),
        ("hier.demo", "term_cost", -0.1),
        ("nand.demo", "truth_table", [1, 1]),
        ("nand.demo", "truth_table", [1, 1, 1, 2]),
        ("cue.demo", "fixed_map", [99, 0]),
        ("man.demo", "fixed_map", [0]),
        ("change.demo", "change_at", -1),
        ("change.demo", "new_mapping", [0, 1]),
        ("vis.demo", "payoff", float("nan")),
    ]
    for identifier, field, value in cases:
        profile = load_profile(identifier)
        profile.parameters[field] = value
        with pytest.raises(ValueError):
            profile.validate()


def test_validation_rejects_bool_nonnumeric_and_malformed_containers():
    from self_assembling_games.game_families import invention, network

    # validation.py: bool/None/non-numeric guards on plays, integer fields, and learner parameters
    sig_plays_bool = load_profile("sig.demo")
    sig_plays_bool.plays = True
    with pytest.raises(ValueError, match="plays"):
        sig_plays_bool.validate()

    sig_states_bool = load_profile("sig.demo")
    sig_states_bool.parameters["states"] = True
    with pytest.raises(ValueError, match="states"):
        sig_states_bool.validate()

    for bad_error in (False, None, "0.1", float("nan")):
        sig_err = load_profile("sig.demo")
        sig_err.learner["error"] = bad_error
        with pytest.raises(ValueError):
            sig_err.validate()

    for bad_reward in (True, None, "1", float("inf")):
        sig_rew = load_profile("sig.n8.punishment.demo")
        sig_rew.learner["reward"] = bad_reward
        with pytest.raises(ValueError):
            sig_rew.validate()

    r3_bool_phase = load_profile("sig.iterative.demo")
    r3_bool_phase.learner["phase_length"] = True
    with pytest.raises(ValueError, match="phase_length"):
        r3_bool_phase.validate()

    bounded_bool_max = load_profile("change.demo")
    bounded_bool_max.learner["maximum"] = True
    with pytest.raises(ValueError):
        bounded_bool_max.validate()

    discount_bool_ret = load_profile("vis.demo")
    discount_bool_ret.learner = {"rule": "DISCOUNT", "retention": True}
    with pytest.raises(ValueError):
        discount_bool_ret.validate()

    # VIS: negative payoff under BOUNDED and non-bool reciprocal
    vis_bounded = load_profile("vis.demo")
    vis_bounded.learner = {"rule": "BOUNDED", "maximum": 10}
    vis_bounded.parameters["payoff"] = -1.0
    with pytest.raises(ValueError, match="VIS payoff"):
        vis_bounded.validate()

    for bad_reciprocal in (1, 0, "true", None):
        vis_recip = load_profile("vis.demo")
        vis_recip.parameters["reciprocal"] = bad_reciprocal
        with pytest.raises(ValueError, match="reciprocal"):
            vis_recip.validate()

    # FFSR: error=0.0 with learner.error=False rejected at both shared and family layers
    ffsr_bool = load_profile("ffsr.demo")
    ffsr_bool.parameters["error"] = 0.0
    ffsr_bool.learner["error"] = False
    with pytest.raises(ValueError):
        ffsr_bool.validate()
    with pytest.raises(ValueError, match="learner.error"):
        network.validate(ffsr_bool)

    # STAG / INQ: dict, set, None container inputs
    for bad_types in ({"a": "stag"}, {"stag", "hare"}, None, "stag"):
        stag = load_profile("stag.demo")
        stag.parameters["types"] = bad_types
        with pytest.raises(ValueError, match="STAG"):
            stag.validate()

    for field in ("epistemic", "social"):
        for bad_probs in ({0: 0.5}, {0.5, 0.5}, None):
            inq = load_profile("inq.demo")
            inq.parameters[field] = bad_probs
            with pytest.raises(ValueError, match=field):
                inq.validate()

    # INV / ORD: state_probabilities, forgetting, and learner.error=False
    for identifier, bad_dist in [
        ("inv.demo", [0.5, 0.5]),
        ("inv.demo", [True, False, False]),
        ("inv.demo", {0: 1.0}),
        ("ord.demo", [0.5, 0.5]),
        ("ord.demo", ["0.5"] * 7),
    ]:
        p = load_profile(identifier)
        p.parameters["state_probabilities"] = bad_dist
        with pytest.raises(ValueError, match="distribution"):
            p.validate()

    for bad_forgetting in (True, False, {}, [5]):
        inv = load_profile("inv.demo")
        inv.parameters["forgetting"] = bad_forgetting
        with pytest.raises(ValueError):
            inv.validate()

    inv_every_bool = load_profile("inv.forget-type.demo")
    inv_every_bool.parameters["forgetting"]["every"] = True
    with pytest.raises(ValueError, match="forgetting"):
        inv_every_bool.validate()

    inv_every_float = load_profile("inv.forget-type.demo")
    inv_every_float.parameters["forgetting"]["every"] = 0.5
    with pytest.raises(ValueError, match="forgetting"):
        inv_every_float.validate()

    inv_protect_int = load_profile("inv.forget-type.demo")
    inv_protect_int.parameters["forgetting"]["protect_mutator"] = 1
    with pytest.raises(ValueError, match="forgetting"):
        inv_protect_int.validate()

    inv_err_bool = load_profile("inv.demo")
    inv_err_bool.learner["error"] = False
    with pytest.raises(ValueError):
        inv_err_bool.validate()
    with pytest.raises(ValueError, match="without exploration error"):
        invention.validate(inv_err_bool)

    # HIER: negative simple_reward / complex_reward
    for field in ("simple_reward", "complex_reward"):
        hier = load_profile("hier.demo")
        hier.parameters[field] = -0.5
        with pytest.raises(ValueError, match=field):
            hier.validate()

    # SIG: bool / non-numeric payoffs, malformed success_matrix, and state_probabilities
    for bad_payoffs in (
        [[True, 0], [0, 1]],
        [["1", 0], [0, 1]],
        [[None, 0], [0, 1]],
        "bad",
        [1, 0],
    ):
        sig = load_profile("sig.demo")
        sig.parameters["payoffs"] = bad_payoffs
        sig.parameters["success_matrix"] = [[True, False], [False, True]]
        with pytest.raises(ValueError):
            sig.validate()

    for bad_success in (
        [[1, 0], [0, 1]],
        [[[True], False], [False, True]],
        "bad",
        [True, False],
    ):
        sig = load_profile("sig.demo")
        sig.parameters["success_matrix"] = bad_success
        with pytest.raises(ValueError, match="success_matrix"):
            sig.validate()

    for bad_dist in (
        [True, False],
        ["0.5", "0.5"],
        [None, 1.0],
        {0: 0.5, 1: 0.5},
        {0.5, 0.5},
        None,
        "01",
    ):
        sig = load_profile("sig.demo")
        sig.parameters["state_probabilities"] = bad_dist
        with pytest.raises(ValueError, match="distribution"):
            sig.validate()

    # COD: standalone malformed success_matrix
    valid_cod = load_profile("cod.demo")
    valid_cod.parameters["success_matrix"] = [
        [r == c for c in range(4)] for r in range(4)
    ]
    valid_cod.validate()

    for bad_cod_success in (
        "bad",
        [[True, False], [False, True]],
        [[1 if r == c else 0 for c in range(4)] for r in range(4)],
        [[[True] if r == c else False for c in range(4)] for r in range(4)],
    ):
        cod = load_profile("cod.demo")
        cod.parameters["success_matrix"] = bad_cod_success
        with pytest.raises(ValueError, match="success_matrix"):
            cod.validate()
