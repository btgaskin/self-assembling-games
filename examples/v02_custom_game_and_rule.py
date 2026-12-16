"""v0.2 guided walkthrough: custom finite game, learning rule, and population dynamic.

Demonstrates the three v0.2 extensibility doors together:
  1. `define_game(...)`: define a 2-stage serial-composition ("polymerization")
     relay game (`sender -> relay -> receiver`), inspect `System.trace(3)`, and
     compare conditional urns vs. complete plans with `Run.compare()`.
  2. `register_learning_rule(...)`: register an aspiration-weighted conditional
     update rule (`ASPIRATION_BM`) and compare it against `R1` on `sig.demo`.
  3. `register_population_dynamic(...)`: register a continuous logit dynamic
     (`logit.eta4`) on the strategy simplex and compare it against replicator
     dynamics on `sk-sig.evolution.demo` (when SciPy is installed).

Run with:
    .venv/bin/python examples/v02_custom_game_and_rule.py
"""

from __future__ import annotations

import importlib.util
import tempfile

import numpy as np

from self_assembling_games import (
    Experiment,
    ParticipantOutcome,
    define_game,
    experiment,
    model,
    register_learning_rule,
    register_population_dynamic,
    run,
)


def serial_relay_encounter(provider, parameters):
    state = provider.chance(parameters["state_probabilities"])
    token = provider.decide("sender", f"state:{state}")
    signal = provider.decide("relay", f"token:{token}")
    action = provider.decide("receiver", f"signal:{signal}")
    success = action == state
    payoff = float(parameters["reward"]) if success else 0.0
    return ParticipantOutcome(success=success, returns=(payoff, payoff, payoff))


def aspiration_update(runtime, table, feedback):
    """Aspiration-adjusted reinforcement moving weights toward above-reference options."""
    cfg = table.learner
    alpha = float(cfg.get("alpha", 0.3))
    floor = float(cfg.get("floor", 0.1))
    idx = table.index(feedback.address.option)
    delta = feedback.payoff - table.reference
    table.weights[idx] = max(floor, table.weights[idx] + alpha * delta)
    table.reference = (1.0 - alpha) * table.reference + alpha * feedback.payoff


def logit_simplex_field(frequencies, fitness, mutation_rate):
    """Continuous-time logit best-response dynamic on the simplex (eta=12)."""
    eta = 12.0
    shifted = eta * (fitness - np.max(fitness))
    weights = np.exp(shifted)
    choice = weights / weights.sum()
    return choice - frequencies


def run_custom_serial_game(tmp_root: str) -> None:
    print("=== 1. Custom 2-stage serial-composition game via define_game() ===")
    define_game(
        "DEMO-SERIAL-RELAY",
        roles=("sender", "relay", "receiver"),
        decisions=[
            ("sender", "state:0", (0, 1)),
            ("sender", "state:1", (0, 1)),
            ("relay", "token:0", (0, 1)),
            ("relay", "token:1", (0, 1)),
            ("receiver", "signal:0", (0, 1)),
            ("receiver", "signal:1", (0, 1)),
        ],
        encounter=serial_relay_encounter,
        default_parameters={"state_probabilities": [0.5, 0.5], "reward": 1.0},
        description="Two-stage serial signaling relay (sender -> relay -> receiver)",
        overwrite=True,
    )

    sample_sys = model("DEMO-SERIAL-RELAY").instantiate(seed=7)
    print(sample_sys.trace(3))

    study = Experiment.from_dict(
        {
            "conditions": [
                {
                    "name": "conditional_urns",
                    "model": model("DEMO-SERIAL-RELAY").to_dict(),
                    "budget": 300,
                },
                {
                    "name": "complete_plans",
                    "model": model(
                        "DEMO-SERIAL-RELAY",
                        realisation={"provider": "finite.complete_plan"},
                        adaptation={"provider": "reinforcement.strategy.R1"},
                    ).to_dict(),
                    "budget": 300,
                },
            ],
            "seeds": [0, 1, 2],
            "analysis": {"bootstrap_samples": 200, "bootstrap_seed": 0},
        }
    )
    result = run(study, directory=f"{tmp_root}/serial")
    assert result.verify()["valid"]
    print()
    print(result.compare())


def run_custom_learning_rule(tmp_root: str) -> None:
    print("\n=== 2. Custom learning rule via register_learning_rule() ===")
    register_learning_rule(
        "ASPIRATION_BM",
        aspiration_update,
        defaults={"alpha": 0.3, "floor": 0.1},
        overwrite=True,
    )
    study = experiment(
        "sig.demo",
        seeds=[0, 1, 2],
        budget=250,
        conditions={
            "R1": {},
            "ASPIRATION_BM": {
                "realisation": {"parameters": {"initial_weight": 2.0, "initial_reference": 0.5}},
                "adaptation": {"parameters": {"rule": "ASPIRATION_BM", "alpha": 0.35}},
            },
        },
        analysis={"bootstrap_samples": 200, "bootstrap_seed": 0},
    )
    result = run(study, directory=f"{tmp_root}/rule")
    assert result.verify()["valid"]
    print(result.compare())


def run_custom_population_dynamic(tmp_root: str) -> None:
    print("\n=== 3. Custom population dynamic via register_population_dynamic() ===")
    register_population_dynamic(
        "demo.logit.eta12",
        logit_simplex_field,
        description="Continuous logit best-response dynamic (eta=12)",
        overwrite=True,
    )
    if importlib.util.find_spec("scipy") is None:
        print(
            "  [skipped] SciPy not installed; install `pip install -e '.[evolution]'` "
            "to integrate continuous population dynamics."
        )
        return

    study = experiment(
        "sk-sig.evolution.demo",
        seeds=[0, 1, 2],
        budget=8.0,
        conditions={
            "replicator": {},
            "logit_eta12": {"adaptation": {"provider": "demo.logit.eta12"}},
        },
        analysis={"bootstrap_samples": 200, "bootstrap_seed": 0},
    )
    result = run(study, directory=f"{tmp_root}/dynamic")
    assert result.verify()["valid"]
    print(result.compare())


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        run_custom_serial_game(tmp)
        run_custom_learning_rule(tmp)
        run_custom_population_dynamic(tmp)


if __name__ == "__main__":
    main()
