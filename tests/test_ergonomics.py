"""Unit tests for v0.2 ergonomics: repr, summary, System.branch, CLI text, and ECG learner."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

import self_assembling_games as sg
from self_assembling_games import Run, System, experiment, model, run
from self_assembling_games.cli import main
from self_assembling_games.situated import LocalAdaptation, LocalController


# ---------------------------------------------------------------------------
# Model, Experiment, System, Run __repr__ and .summary()
# ---------------------------------------------------------------------------


def test_model_repr_and_summary_do_not_construct_backends(monkeypatch):
    from self_assembling_games import builtin

    monkeypatch.setattr(
        builtin,
        "create_backend",
        lambda *args, **kwargs: pytest.fail("Model.summary() must not construct backends"),
    )
    for preset in ("sig.demo", "sk-sig.r1.demo", "ml-coord.deterministic.demo", "ecg.demo"):
        spec = model(preset)
        r = repr(spec)
        s = spec.summary()
        assert f"Model(id={preset!r}" in r
        assert f"Model: {preset}" in s
        assert "Interaction:" in s
        assert "Realisation:" in s
        assert "Adaptation:" in s
        assert "Execution:" in s


def test_experiment_repr_for_schema2_and_schema3():
    s2 = experiment("sig.demo", seeds=[0, 1], budget=5)
    assert repr(s2) == "Experiment(schema=2, conditions=1, seeds=2, workers=1)"

    s3 = experiment(
        seeds=[0],
        phases=[
            {"id": "p1", "preset": "cue.demo", "budget": 2},
            {
                "id": "p2",
                "preset": "sig.demo",
                "budget": 2,
                "start": {
                    "kind": "carry",
                    "phase": "p1",
                    "transition": {"kind": "release_fixed", "fixed_weight": 9, "other_weight": 1},
                },
            },
        ],
    )
    assert repr(s3) == "Experiment(schema=3, conditions=1, seeds=1, workers=1)"


def test_system_repr_and_summary_do_not_perturb_state_or_rng():
    first = model("sig.demo").instantiate(seed=31).advance(15)
    twin = model("sig.demo").instantiate(seed=31).advance(15)
    before = first.snapshot()

    text_repr = repr(first)
    text_summary = first.summary()
    text_no_eval = first.summary(evaluate=False)

    assert "System(model='sig.demo', seed=31, clock='encounters', position=15" in text_repr
    assert "System: sig.demo (seed=31" in text_summary
    assert "Evaluation:" in text_summary
    assert "success_probability=" in text_summary
    assert "Evaluation:" not in text_no_eval

    # Neither repr() nor summary() perturbs state or RNG.
    assert first.snapshot() == before
    first.advance(20)
    twin.advance(20)
    assert first.snapshot() == twin.snapshot()


def test_system_summary_works_on_situated_and_sampled_models():
    ecg = model("ecg.demo").instantiate(seed=5).advance(2)
    before_ecg = ecg.snapshot()
    ecg_summary = ecg.summary()
    assert "System: ecg.demo (seed=5" in ecg_summary
    assert "ecg_success_rate=" in ecg_summary
    assert ecg.snapshot() == before_ecg

    inv = model("inv.demo").instantiate(seed=5).advance(3)
    before_inv = inv.snapshot()
    inv_summary = inv.summary(evaluation={"samples": 4, "seed": 0})
    assert "protocol=sampled" in inv_summary
    assert inv.snapshot() == before_inv


def test_run_repr_and_summary_schema2_and_schema3(tmp_path):
    study2 = run(experiment("sig.demo", seeds=[0, 1], budget=4), directory=tmp_path / "s2")
    assert "schema=2" in repr(study2)
    assert "status='complete'" in repr(study2)
    summary2 = study2.summary()
    assert "schema 2, status=complete" in summary2
    assert "Trials: 2 total (2 complete)" in summary2
    assert "success_probability=" in summary2
    assert study2.verify()["valid"]

    study3 = run(
        experiment(
            seeds=[0],
            phases=[
                {"id": "precursor", "preset": "cue.demo", "budget": 3},
                {
                    "id": "released",
                    "preset": "sig.demo",
                    "budget": 3,
                    "start": {
                        "kind": "carry",
                        "phase": "precursor",
                        "transition": {"kind": "release_fixed", "fixed_weight": 9, "other_weight": 1},
                    },
                },
            ],
        ),
        directory=tmp_path / "s3",
    )
    assert "schema=3" in repr(study3)
    summary3 = study3.summary()
    assert "schema 3, status=complete" in summary3
    assert "precursor" in summary3 and "released" in summary3
    assert study3.verify()["valid"]

    # Nonexistent Run path still has a safe repr.
    missing = Run(tmp_path / "does-not-exist")
    assert "Run(path=" in repr(missing)


# ---------------------------------------------------------------------------
# System.branch() isolation and contracts
# ---------------------------------------------------------------------------


def test_system_branch_isolation_rng_identity_and_interventions():
    parent = model("cue.demo").instantiate(seed=11).advance(40)
    twin = model("cue.demo").instantiate(seed=11).advance(40)
    pre_snapshot = parent.snapshot()

    sig = model("sig.demo")
    release = {"kind": "release_fixed", "fixed_weight": 9, "other_weight": 1}

    def inplace_advance(child: System) -> None:
        child.advance(30)

    outcomes = parent.branch(
        {
            "release_a": lambda s: s.transition(sig, release).advance(30),
            "release_b": lambda s: s.transition(sig, release).advance(30),
            "acquired_frozen": lambda s: (
                s.transition(sig, release).set_trainable(["receiver"], False).advance(30)
            ),
            "inplace_retained": inplace_advance,
        }
    )

    # Parent state and RNG are completely untouched by branching.
    assert parent.snapshot() == pre_snapshot
    parent.advance(15)
    twin.advance(15)
    assert parent.snapshot() == twin.snapshot()

    # Identical interventions from the same branch checkpoint produce identical state & eval.
    assert (
        outcomes["release_a"]["system"].snapshot()["state"]
        == outcomes["release_b"]["system"].snapshot()["state"]
    )
    assert outcomes["release_a"]["evaluation"] == outcomes["release_b"]["evaluation"]

    # Mutating one branch afterward never affects a sibling branch.
    snap_b = outcomes["release_b"]["system"].snapshot()
    outcomes["release_a"]["system"].advance(10)
    assert outcomes["release_b"]["system"].snapshot() == snap_b

    # In-place callback returning None yields the mutated forked System.
    assert outcomes["inplace_retained"]["system"].position == 70
    assert outcomes["inplace_retained"]["system"].lineage["operation"] == "branch"
    assert outcomes["inplace_retained"]["system"].lineage["branch"] == "inplace_retained"
    assert outcomes["inplace_retained"]["evaluation"]["protocol"] == "exact"

    # Frozen receiver arm actually kept receiver weights identical to pre-release.
    frozen_tables = outcomes["acquired_frozen"]["system"].snapshot()["state"]["runtime"]["tables"]
    pre_tables = pre_snapshot["state"]["runtime"]["tables"]
    for addr, row in pre_tables.items():
        if row["module"] == "receiver":
            assert frozen_tables[addr]["weights"] == row["weights"]


def test_system_branch_without_evaluate_and_validation_errors():
    parent = model("sig.demo").instantiate(seed=3).advance(5)

    no_eval = parent.branch({"stay": lambda s: s.advance(5)}, evaluate=False)
    assert no_eval["stay"]["evaluation"] is None
    assert no_eval["stay"]["system"].position == 10

    with pytest.raises(ValueError, match="non-empty"):
        parent.branch({})
    with pytest.raises(ValueError, match="nonempty"):
        parent.branch({"": lambda s: s})
    with pytest.raises(TypeError, match="callable"):
        parent.branch({"bad": "not_callable"})  # type: ignore[dict-item]
    with pytest.raises(TypeError, match="System or None"):
        parent.branch({"bad_return": lambda s: 123})  # type: ignore[dict-item,return-value]
    with pytest.raises(ValueError, match="not the parent"):
        parent.branch({"parent_leak": lambda s: parent})


# ---------------------------------------------------------------------------
# CLI --format text vs default --format json
# ---------------------------------------------------------------------------


def test_cli_format_text_and_json_default_compatibility(tmp_path, capsys):
    # Default remains valid JSON.
    assert main(["describe", "sig.demo"]) == 0
    assert json.loads(capsys.readouterr().out)["id"] == "sig.demo"

    # Both flag positions (`sg --format text <cmd>` and `sg <cmd> --format text`) work.
    assert main(["describe", "sig.demo", "--format", "text"]) == 0
    desc_text = capsys.readouterr().out
    assert "Model: sig.demo" in desc_text
    assert "Interaction:" in desc_text

    assert main(["--format", "text", "describe", "HIER"]) == 0
    hier_text = capsys.readouterr().out
    assert "Game: HIER" in hier_text
    assert "Modules:" in hier_text

    assert main(["catalogue", "--summary", "--family", "extensions", "--format", "text"]) == 0
    cat_text = capsys.readouterr().out
    assert "Games (2):" in cat_text
    assert "LC-LOG" in cat_text
    assert "Presets (" in cat_text

    assert main(["catalogue", "--summary", "--kind", "presets", "--family", "situated", "--format", "text"]) == 0
    presets_text = capsys.readouterr().out
    assert "ecg.demo" in presets_text

    # Workspace lifecycle with --format text.
    assert main(["init", str(tmp_path), "--budget", "3", "--format", "text"]) == 0
    init_text = capsys.readouterr().out
    assert "Workspace:" in init_text
    config = tmp_path / "experiment.toml"

    assert main(["resolve", str(config), "--format", "text"]) == 0
    assert "Experiment (schema 2)" in capsys.readouterr().out

    assert main(["run", str(config), "--workspace", str(tmp_path), "--format", "text"]) == 0
    assert "status=complete" in capsys.readouterr().out

    study = next(path.parent for path in tmp_path.glob("*/manifest.json"))

    assert main(["status", str(study), "--format", "text"]) == 0
    assert "Trials: 1 total" in capsys.readouterr().out

    # Ensure --format before path on evaluate/resume stays routed to v0.2 CLI.
    assert main(["evaluate", "--format", "text", str(study)]) == 0
    eval_text = capsys.readouterr().out
    assert "Evaluation:" in eval_text
    assert "success_probability=" in eval_text

    assert main(["verify", str(study), "--format", "text"]) == 0
    assert capsys.readouterr().out.startswith("VALID:")

    # Tampering still returns exit code 1 under --format text.
    (study / "resolved.toml").write_text("tampered = true\n", encoding="utf-8")
    assert main(["verify", str(study), "--format", "text"]) == 1
    bad_text = capsys.readouterr().out
    assert bad_text.startswith("INVALID:")
    assert "resolved.toml" in bad_text


# ---------------------------------------------------------------------------
# Minimal situated tabular reinforcement controller + adapter example
# ---------------------------------------------------------------------------


def test_situated_tabular_controller_protocol_restore_and_learning(monkeypatch):
    repo_root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(repo_root))
    from examples import v02_situated_ecg as ecg_example

    controller = ecg_example.make_tabular_controller({"initial_weight": 1.0})
    adapter = ecg_example.make_tabular_adaptation({"step_size": 2.0, "initial_weight": 1.0})
    assert isinstance(controller, LocalController)
    assert isinstance(adapter, LocalAdaptation)

    # End-to-end mid-encounter snapshot/restore determinism via v0.2 System.
    adaptive_model = ecg_example.build_adaptive_ecg_model(
        tick_cap=12, initial_weight=1.0, step_size=1.5
    )
    first = adaptive_model.instantiate(seed=13)
    first.advance(5)
    first.step_stage()
    saved = json.loads(json.dumps(first.snapshot()))
    restored = System.restore(saved)

    first.advance(8)
    restored.advance(8)
    assert restored.snapshot() == first.snapshot()

    # Verify positive terminal reward updates acted (context, action) weights cleanly.
    rng = np.random.default_rng(0)
    obs = {
        "board": ["red", "blue", "green", "yellow"],
        "size": 2,
        "positions": {"A": 0, "B": 1},
        "finished": {"A": False, "B": False},
        "tick": 0,
    }
    view = {"actor": "A", "encounter": 0, "stage": "tick", "observation": obs, "history": []}
    legal = ("up", "down", "left", "right", "wait", "finish")
    action, c_state = controller.choose(view, legal, None, rng)
    ctx = c_state["last_context"]
    assert c_state["weights"][ctx][action] == pytest.approx(1.0)

    # Rewarding termination increments only the acted option by step_size and clears trace.
    event_win = {
        "encounter": 0,
        "stage": "tick",
        "observation": obs,
        "acted": True,
        "action": action,
        "feedback": {"reward": 1},
        "terminated": True,
        "truncated": False,
    }
    c_after, a_after = adapter.update(event_win, c_state, None, rng)
    assert c_after["weights"][ctx][action] == pytest.approx(3.0)
    for other in legal:
        if other != action:
            assert c_after["weights"][ctx][other] == pytest.approx(1.0)
    assert a_after["episodes_updated"] == 1
    assert a_after["reward_sum"] == pytest.approx(1.0)
    assert a_after["episode_trace"] == []

    # Truncated encounter records episode completion without altering policy weights.
    event_trunc = {
        "encounter": 1,
        "stage": "tick",
        "observation": obs,
        "acted": True,
        "action": action,
        "feedback": {},
        "terminated": False,
        "truncated": True,
    }
    c_trunc, a_trunc = adapter.update(event_trunc, c_after, a_after, rng)
    assert c_trunc["weights"] == c_after["weights"]
    assert a_trunc["episodes_updated"] == 2
    assert a_trunc["reward_sum"] == pytest.approx(1.0)
    assert a_trunc["episode_trace"] == []


def test_public_front_door_exports_intact():
    front_door = {
        "Model",
        "Experiment",
        "Run",
        "System",
        "Trace",
        "Comparison",
        "model",
        "experiment",
        "load",
        "save",
        "resolve",
        "run",
        "evaluate",
        "resume",
        "export_component",
        "define_game",
        "unregister_finite_game",
        "register_learning_rule",
        "unregister_learning_rule",
        "register_population_dynamic",
        "unregister_population_dynamic",
    }
    assert front_door <= set(sg.__all__)
    for name in sg.__all__:
        assert hasattr(sg, name)
