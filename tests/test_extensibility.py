"""Unit tests for v0.2 seams, interactive inspection (trace/compare), and extensibility doors."""

from __future__ import annotations

import copy
import importlib.util

import numpy as np
import pytest

from self_assembling_games import (
    Comparison,
    Experiment,
    FiniteDecision,
    ParticipantOutcome,
    System,
    Trace,
    define_game,
    experiment,
    model,
    register_learning_rule,
    register_population_dynamic,
    run,
    unregister_finite_game,
    unregister_learning_rule,
    unregister_population_dynamic,
)

HAS_SCIPY = importlib.util.find_spec("scipy") is not None


# ---------------------------------------------------------------------------
# 1. barrett.conditional initial_weight & initial_reference seam
# ---------------------------------------------------------------------------


def test_barrett_initial_weight_and_reference_override_and_restore():
    low_m = model("sig.demo", realisation={"parameters": {"initial_weight": 1.0}})
    high_m = model(
        "sig.demo",
        realisation={"parameters": {"initial_weight": 100.0, "initial_reference": 0.5}},
    )
    assert high_m.to_dict()["realisation"]["parameters"]["initial_weight"] == 100.0
    assert high_m.to_dict()["realisation"]["parameters"]["initial_reference"] == 0.5
    # Idempotent re-resolution
    assert model(high_m.to_dict()).to_dict() == high_m.to_dict()

    low = low_m.instantiate(seed=7)
    high = high_m.instantiate(seed=7)
    assert low.inspect()["tables"]["sender/0"]["weights"] == [1.0, 1.0]
    assert high.inspect()["tables"]["sender/0"]["weights"] == [100.0, 100.0]
    assert high.inspect()["tables"]["sender/0"]["reference"] == 0.5
    # Same initial 50/50 policy despite 100x different urn mass
    assert low.evaluate()["success_probability"] == pytest.approx(
        high.evaluate()["success_probability"]
    )

    low.advance(50)
    high.advance(50)
    assert low.evaluate()["success_probability"] != pytest.approx(
        high.evaluate()["success_probability"]
    )

    # Snapshot / restore exactness and continuation determinism
    snap = high.snapshot()
    restored = System.restore(snap)
    assert restored.snapshot() == snap
    high.advance(25)
    restored.advance(25)
    assert restored.snapshot() == high.snapshot()


def test_barrett_initial_weight_dynamic_tables_and_validation_gates():
    # Dynamic table creation (INV) preserves non-default initial_weight across restore
    inv_m = model("inv.demo", realisation={"parameters": {"initial_weight": 5.0}})
    sys = inv_m.instantiate(seed=11)
    assert sys.inspect()["tables"]["sender/0"]["weights"] == [5.0]
    sys.advance(3)
    restored = System.restore(sys.snapshot())
    sys.advance(10)
    restored.advance(10)
    assert restored.snapshot() == sys.snapshot()

    # Non-default initial_weight / initial_reference are gated on book_literal/source_resolved
    with pytest.raises(ValueError, match="demonstration or deliberate_variant"):
        model(
            "sig.demo",
            realisation={"parameters": {"initial_weight": 10.0}},
            source={"kind": "book_literal"},
        )
    with pytest.raises(ValueError, match="demonstration or deliberate_variant"):
        model(
            "sig.demo",
            realisation={"parameters": {"initial_reference": 0.25}},
            source={"kind": "source_resolved"},
        )

    # Invalid values fail cleanly
    for bad_w in (0.0, -1.0, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="initial_weight"):
            model("sig.demo", realisation={"parameters": {"initial_weight": bad_w}})
    for bad_ref in (float("nan"), float("inf"), False):
        with pytest.raises(ValueError, match="initial_reference"):
            model("sig.demo", realisation={"parameters": {"initial_reference": bad_ref}})


# ---------------------------------------------------------------------------
# 2. System.trace() across all realisation families
# ---------------------------------------------------------------------------


def test_system_trace_barrett_detached_and_advance():
    sys = model("sig.demo").instantiate(seed=7)
    twin = model("sig.demo").instantiate(seed=7)
    before = sys.snapshot()

    tr = sys.trace(3)
    assert isinstance(tr, Trace)
    assert len(tr) == 3
    assert tr.detached is True
    assert tr[0]["decisions"]
    assert "outcome" in tr[0]
    assert "feedback" in tr[0]
    rendered = str(tr)
    assert "Trace: sig.demo" in rendered
    assert "decide:" in rendered
    assert "outcome:" in rendered
    assert "update:" in rendered

    # Detached trace must NOT mutate state or RNG!
    assert sys.snapshot() == before
    sys.advance(10)
    twin.advance(10)
    assert sys.snapshot() == twin.snapshot()

    # advance=True advances in place identically to .advance(3)
    sys2 = model("sig.demo").instantiate(seed=7)
    twin2 = model("sig.demo").instantiate(seed=7)
    tr_adv = sys2.trace(3, advance=True)
    assert tr_adv.detached is False
    assert sys2.position == 3
    twin2.advance(3)
    assert sys2.snapshot() == twin2.snapshot()


@pytest.mark.parametrize("preset", ["sk-sig.r1.demo", "sk-sig.strategy-r1.demo"])
def test_system_trace_finite_reinforcement_detached_and_advance(preset):
    sys = model(preset).instantiate(seed=5)
    twin = model(preset).instantiate(seed=5)
    before = sys.snapshot()

    tr = sys.trace(3)
    assert len(tr) == 3
    assert sys.snapshot() == before
    assert "draws:" in str(tr)
    assert "outcome:" in str(tr)
    sys.advance(5)
    twin.advance(5)
    assert sys.snapshot() == twin.snapshot()

    sys2 = model(preset).instantiate(seed=5)
    twin2 = model(preset).instantiate(seed=5)
    tr_adv = sys2.trace(3, advance=True)
    assert len(tr_adv) == 3
    twin2.advance(3)
    assert sys2.snapshot() == twin2.snapshot()


def test_system_trace_situated_and_populations():
    ecg = model("ecg.scripted").instantiate(seed=3)
    before_ecg = ecg.snapshot()
    tr_ecg = ecg.trace(2)
    assert len(tr_ecg) == 2
    assert ecg.snapshot() == before_ecg
    assert tr_ecg[0]["stages"]
    assert "stage 1" in str(tr_ecg)

    ml = model("ml-coord.deterministic.demo").instantiate(seed=3)
    before_ml = ml.snapshot()
    tr_ml = ml.trace(2)
    assert len(tr_ml) == 2
    assert ml.snapshot() == before_ml
    assert "success_probability" in tr_ml[0]["deltas"]
    assert "Generation 1" in str(tr_ml)

    if HAS_SCIPY:
        evo = model("sk-sig.evolution.demo").instantiate(seed=3)
        before_evo = evo.snapshot()
        tr_evo = evo.trace(2)
        assert len(tr_evo) == 2
        assert evo.snapshot() == before_evo
        assert "success_probability" in tr_evo[0]["deltas"]
        assert "Step 1" in str(tr_evo)


def test_system_trace_validation():
    sys = model("sig.demo").instantiate(seed=0)
    for bad in (0, -1, 1.5, True, "3"):
        with pytest.raises(ValueError, match="positive integer"):
            sys.trace(bad)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 3. Run.compare() across schema 2 and schema 3 runs
# ---------------------------------------------------------------------------


def test_run_compare_schema2_with_thresholds_and_extras(tmp_path):
    study = Experiment.from_dict(
        {
            "conditions": [
                {
                    "name": "common_interest",
                    "model": model("scod.conflict.lambda-0.r1").to_dict(),
                    "budget": 20,
                },
                {
                    "name": "conflict",
                    "model": model("scod.conflict.lambda-1.r1").to_dict(),
                    "budget": 20,
                },
            ],
            "seeds": [0, 1, 2],
            "analysis": {
                "sample_interval": 10,
                "threshold": 0.2,
                "threshold_metric": "success_probability",
                "bootstrap_samples": 50,
                "bootstrap_seed": 0,
            },
        }
    )
    res = run(study, directory=tmp_path)
    comp = res.compare()
    assert isinstance(comp, Comparison)
    assert len(comp) == 2
    assert [row["condition"] for row in comp.rows] == ["common_interest", "conflict"]
    assert comp[0]["seeds"] == 3
    assert comp[0]["clock"] == "encounters"
    assert comp[0]["budget"] == 20
    assert comp[0]["ci_95"] is not None and len(comp[0]["ci_95"]) == 2
    assert comp[0]["threshold"] is not None
    assert "expected_owner_returns" in comp[0]["extras"]
    payload = comp.to_dict()
    assert payload["schema_version"] == 2
    assert payload["metric"] == "success_probability"

    text = str(comp)
    assert "common_interest" in text
    assert "conflict" in text
    assert "Threshold" in text
    assert "expected_owner_returns" in text


def test_run_compare_schema3_all_phases_and_phase_filter(tmp_path):
    study3 = experiment(
        seeds=[0, 1],
        phases=[
            {"id": "precursor", "preset": "cue.demo", "budget": 5},
            {
                "id": "released",
                "preset": "sig.demo",
                "budget": 5,
                "start": {
                    "kind": "carry",
                    "phase": "precursor",
                    "transition": {"kind": "release_fixed", "fixed_weight": 9, "other_weight": 1},
                },
            },
        ],
    )
    res = run(study3, directory=tmp_path)
    comp_all = res.compare()
    assert len(comp_all) == 2
    assert [r["phase"] for r in comp_all] == ["precursor", "released"]
    assert "default / precursor" in str(comp_all)
    assert "default / released" in str(comp_all)

    comp_one = res.compare(phase="released")
    assert len(comp_one) == 1
    assert comp_one[0]["phase"] == "released"


# ---------------------------------------------------------------------------
# 4. define_game() across all 4 finite realisations
# ---------------------------------------------------------------------------


def test_define_game_across_all_finite_realisations(tmp_path):
    name = "TEST-DEFINE-RELAY"

    def encounter(provider, params):
        state = provider.chance(params["prior"])
        msg = provider.decide("sender", f"s:{state}")
        act = provider.decide("receiver", f"m:{msg}")
        ok = act == state
        payoff = float(params["reward"]) if ok else 0.0
        return ParticipantOutcome(success=ok, returns=(payoff, payoff))

    try:
        registered = define_game(
            name,
            roles=("sender", "receiver"),
            decisions=[
                ("sender", "s:0", (0, 1)),
                ("sender", "s:1", (0, 1), "sender_mod"),
                FiniteDecision("receiver", "m:0", (0, 1), "receiver"),
                ("receiver", "m:1", (0, 1)),
            ],
            encounter=encounter,
            default_parameters={"prior": [0.5, 0.5], "reward": 1.0},
            description="Test custom 2x2 signaling game",
        )
        assert registered == name

        # Duplicate without overwrite fails
        with pytest.raises(ValueError, match="already registered"):
            define_game(
                name,
                roles=("sender", "receiver"),
                decisions=[("sender", "s:0", (0, 1)), ("receiver", "m:0", (0, 1))],
                encounter=lambda p: ParticipantOutcome(True, (1.0, 1.0)),
            )

        # 1. finite.conditional (default)
        m_cond = model(name, interaction={"parameters": {"reward": 2.0}})
        assert m_cond.to_dict()["realisation"]["provider"] == "finite.conditional"
        assert model(m_cond.to_dict()).to_dict() == m_cond.to_dict()
        s_cond = m_cond.instantiate(seed=3).advance(15)
        assert s_cond.evaluate()["success_probability"] >= 0.0
        assert System.restore(s_cond.snapshot()).snapshot() == s_cond.snapshot()
        assert len(s_cond.trace(2)) == 2

        # 2. finite.complete_plan
        m_plan = model(
            name,
            realisation={"provider": "finite.complete_plan"},
            adaptation={"provider": "reinforcement.strategy.R1"},
        )
        assert m_plan.to_dict()["realisation"]["provider"] == "finite.complete_plan"
        s_plan = m_plan.instantiate(seed=3).advance(15)
        assert System.restore(s_plan.snapshot()).snapshot() == s_plan.snapshot()

        # 3. population.complete_plan (continuous replicator ODE)
        if HAS_SCIPY:
            m_evo = model(
                name,
                realisation={"provider": "population.complete_plan"},
                adaptation={"provider": "replicator.continuous"},
            )
            assert m_evo.to_dict()["execution"]["clock"] == "time"
            s_evo = m_evo.instantiate(seed=3).advance(2.0)
            assert s_evo.evaluate()["success_probability"] >= 0.0
            assert System.restore(s_evo.snapshot()).snapshot() == s_evo.snapshot()

        # 4. population.multilocus (haplotype.deterministic)
        m_ml = model(
            name,
            organisation={"individuals": {"cell": ["sender", "receiver"]}},
            realisation={
                "provider": "population.multilocus",
                "parameters": {
                    "genome": {
                        "loci": [
                            {"name": "L_s", "alleles": [0, 1]},
                            {"name": "L_r", "alleles": [0, 1]},
                        ]
                    },
                    "expression": {
                        "plan_indices": {
                            "sender": [1, 1, 2, 2],
                            "receiver": [1, 2, 1, 2],
                        },
                    },
                },
            },
            adaptation={"provider": "haplotype.deterministic"},
        )
        assert m_ml.to_dict()["execution"]["clock"] == "generations"
        s_ml = m_ml.instantiate(seed=3).advance(5)
        assert s_ml.evaluate()["success_probability"] > 0.5
        assert System.restore(s_ml.snapshot()).snapshot() == s_ml.snapshot()

        # Works inside experiment() / run() / compare()
        res = run(experiment(m_cond, seeds=[0, 1], budget=10), directory=tmp_path)
        assert res.verify()["valid"]
        assert len(res.compare()) == 1
    finally:
        unregister_finite_game(name)


def test_define_game_single_arg_encounter():
    name = "TEST-ONE-ARG"
    try:
        define_game(
            name,
            roles=("a",),
            decisions=[("a", "start", (0, 1))],
            encounter=lambda p: ParticipantOutcome(
                p.decide("a", "start") == 1,
                (1.0 if p.decide("a", "start") == 1 else 0.0,),
            ),
        )
        sys = model(name).instantiate(seed=0).advance(10)
        assert sys.position == 10
    finally:
        unregister_finite_game(name)


# ---------------------------------------------------------------------------
# 5. register_learning_rule() and register_population_dynamic()
# ---------------------------------------------------------------------------


def test_register_learning_rule_end_to_end_and_assignment_mode(tmp_path):
    rule_name = "TEST_SCALED_R1"
    assign_rule = "TEST_ASSIGN_RULE"

    def scaled_update(runtime, table, feedback):
        step = float(table.learner.get("step", 0.5))
        idx = table.index(feedback.address.option)
        table.weights[idx] += step * max(0.0, feedback.payoff)

    def assign_update(runtime, table, feedback):
        idx = table.index(feedback.address.option)
        if feedback.success:
            table.weights[idx] += 1.0
        else:
            table.current = table.options[(idx + 1) % len(table.options)]

    try:
        register_learning_rule(rule_name, scaled_update, defaults={"step": 0.5})
        register_learning_rule(assign_rule, assign_update, uses_assignment=True)

        # Cannot overwrite built-in or duplicate without overwrite=True
        with pytest.raises(ValueError, match="Built-in"):
            register_learning_rule("R1", scaled_update, overwrite=True)
        with pytest.raises(ValueError, match="already registered"):
            register_learning_rule(rule_name, scaled_update)

        # Unknown unregistered rule fails cleanly
        with pytest.raises(ValueError, match="unsupported"):
            model("sig.demo", adaptation={"parameters": {"rule": "NO_SUCH_RULE"}})

        # Source gate rejects custom rule under book_literal
        with pytest.raises(ValueError, match="demonstration or deliberate_variant"):
            model(
                "sig.demo",
                adaptation={"parameters": {"rule": rule_name}},
                source={"kind": "book_literal"},
            )

        # End-to-end execution, trace, snapshot, restore, experiment
        m = model(
            "sig.demo",
            adaptation={"parameters": {"rule": rule_name, "step": 2.0}},
        )
        assert m.to_dict()["adaptation"]["parameters"]["step"] == 2.0
        sys = m.instantiate(seed=9)
        tr = sys.trace(2)
        assert len(tr) == 2
        sys.advance(30)
        snap = copy.deepcopy(sys.snapshot())
        restored = System.restore(snap)
        sys.advance(15)
        restored.advance(15)
        assert restored.snapshot() == sys.snapshot()

        # Assignment-based custom rule auto-sets uniform_option initial_assignment
        m_assign = model(
            "sig.demo",
            adaptation={"parameters": {"rule": assign_rule}},
        )
        assert (
            m_assign.to_dict()["realisation"]["parameters"]["initial_assignment"]
            == "uniform_option"
        )
        s_assign = m_assign.instantiate(seed=4)
        assert s_assign.inspect()["tables"]["sender/0"]["current"] in (0, 1)
        s_assign.advance(20)
        assert System.restore(s_assign.snapshot()).snapshot() == s_assign.snapshot()

        res = run(experiment(m, seeds=[0, 1], budget=15), directory=tmp_path)
        assert res.verify()["valid"]
        assert len(res.compare()) == 1
    finally:
        unregister_learning_rule(rule_name)
        unregister_learning_rule(assign_rule)

    # After unregistration, the rule is rejected again
    with pytest.raises(ValueError, match="unsupported"):
        model("sig.demo", adaptation={"parameters": {"rule": rule_name}})


def test_register_population_dynamic_end_to_end(tmp_path):
    dyn_name = "test.logit.eta3"

    def logit_field(frequencies, fitness, mutation_rate):
        shifted = 3.0 * (fitness - np.max(fitness))
        w = np.exp(shifted)
        target = w / w.sum()
        uniform = np.full_like(frequencies, 1.0 / len(frequencies))
        return (1.0 - mutation_rate) * target + mutation_rate * uniform - frequencies

    try:
        register_population_dynamic(
            dyn_name,
            logit_field,
            description="Test logit best-response dynamic",
        )

        with pytest.raises(ValueError, match="Built-in"):
            register_population_dynamic(
                "replicator.continuous", logit_field, overwrite=True
            )
        with pytest.raises(ValueError, match="already registered"):
            register_population_dynamic(dyn_name, logit_field)
        with pytest.raises(ValueError, match="Unknown adaptive method"):
            model("sk-sig.evolution.demo", adaptation={"provider": "no.such.dynamic"})

        # Gate custom dynamic against paper_game
        with pytest.raises(ValueError, match="demonstration or deliberate_variant"):
            model(
                "sk-sig.evolution.demo",
                adaptation={"provider": dyn_name},
                source={"kind": "paper_game"},
            )

        m = model(
            "sk-sig.evolution.demo",
            adaptation={"provider": dyn_name, "parameters": {"mutation_rate": 0.05}},
        )
        assert m.to_dict()["adaptation"]["provider"] == dyn_name
        assert m.to_dict()["adaptation"]["parameters"]["mutation_rate"] == 0.05

        if HAS_SCIPY:
            sys = m.instantiate(seed=7)
            assert len(sys.trace(2)) == 2
            sys.advance(3.0)
            ev = sys.evaluate()
            assert ev["success_probability"] > 0.5
            snap = sys.snapshot()
            restored = System.restore(snap)
            assert restored.snapshot() == snap
            sys.advance(1.0)
            restored.advance(1.0)
            assert restored.evaluate()["success_probability"] == pytest.approx(
                sys.evaluate()["success_probability"]
            )

            res = run(experiment(m, seeds=[0, 1], budget=2.0), directory=tmp_path)
            assert res.verify()["valid"]
            assert len(res.compare()) == 1
    finally:
        unregister_population_dynamic(dyn_name)

    with pytest.raises(ValueError, match="Unknown adaptive method"):
        model("sk-sig.evolution.demo", adaptation={"provider": dyn_name})
