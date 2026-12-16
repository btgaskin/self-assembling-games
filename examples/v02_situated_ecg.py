"""v0.2 guided walkthrough: situated colour-board coordination (ECG) & local adaptation.

Demonstrates:
  1. Driving the built-in `ecg.demo` fixture through the clean v0.2 `model()` / `System`
     lifecycle (`step_stage()`, `snapshot()`, `System.restore()`, `advance()`, `evaluate()`).
  2. Implementing a minimal, generic tabular reinforcement `LocalController` and
     `LocalAdaptation` pair following the situated protocol in `docs/situated-interactions.md`:
       - All policy weights live in JSON-serializable `controller_state`.
       - Within-episode action traces and counters live in JSON-serializable `adaptation_state`.
       - Controllers read only their own actor-local observation (`view["observation"]`).
     This is a minimal protocol example, not a model of human recognition of signalhood.

Run with:
    .venv/bin/python examples/v02_situated_ecg.py
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import numpy as np

from self_assembling_games import Model, System, model


def _observation_key(actor: str, observation: dict[str, Any] | None) -> str:
    """Encode an actor-local context key using only fields visible to that actor."""
    if not isinstance(observation, dict):
        return "none"
    board = observation.get("board", [])
    positions = observation.get("positions", {})
    finished = observation.get("finished", {})
    own_pos = positions.get(actor, -1)
    own_colour = board[own_pos] if isinstance(own_pos, int) and 0 <= own_pos < len(board) else "?"
    other_finished = any(
        bool(flag) for other, flag in finished.items() if other != actor
    )
    return f"c={own_colour}|p={own_pos}|other_done={int(other_finished)}"


class TabularReinforcementController:
    """Stateless local policy object; all retained weights live in ``state``."""

    def __init__(self, parameters: dict[str, Any] | None = None) -> None:
        params = parameters or {}
        self.initial_weight = float(params.get("initial_weight", 1.0))
        if self.initial_weight <= 0:
            raise ValueError("initial_weight must be positive")

    def choose(
        self,
        view: dict[str, Any],
        legal_actions: tuple[str, ...] | list[str],
        state: dict[str, Any] | None,
        rng: np.random.Generator,
    ) -> tuple[str, dict[str, Any]]:
        if len(legal_actions) == 0:
            raise ValueError("An active actor requires at least one legal action")
        memory = {"weights": {}, "last_context": None} if state is None else copy.deepcopy(state)
        context = _observation_key(view["actor"], view["observation"])
        row = memory["weights"].setdefault(
            context, {str(action): self.initial_weight for action in legal_actions}
        )
        weights = np.array(
            [float(row.get(str(action), self.initial_weight)) for action in legal_actions],
            dtype=float,
        )
        probabilities = weights / weights.sum()
        index = int(rng.choice(len(legal_actions), p=probabilities))
        memory["last_context"] = context
        return legal_actions[index], memory


class TabularReinforcementAdaptation:
    """Reward-driven tabular credit updater; all retained state is JSON-serializable."""

    def __init__(self, parameters: dict[str, Any] | None = None) -> None:
        params = parameters or {}
        self.step_size = float(params.get("step_size", 1.0))
        self.initial_weight = float(params.get("initial_weight", 1.0))
        self.floor = float(params.get("floor", 0.1))

    def update(
        self,
        event: dict[str, Any],
        controller_state: dict[str, Any] | None,
        adaptation_state: dict[str, Any] | None,
        rng: np.random.Generator,
    ) -> tuple[dict[str, Any] | None, dict[str, Any]]:
        del rng  # Deterministic credit update given episode trace and terminal reward.
        memory = (
            {"weights": {}, "last_context": None}
            if controller_state is None
            else copy.deepcopy(controller_state)
        )
        trace_state = (
            {"episode_trace": [], "episodes_updated": 0, "reward_sum": 0.0}
            if adaptation_state is None
            else copy.deepcopy(adaptation_state)
        )
        if event.get("acted") and memory.get("last_context") is not None:
            trace_state["episode_trace"].append(
                [memory["last_context"], str(event["action"])]
            )

        if event.get("terminated") or event.get("truncated"):
            feedback = event.get("feedback") or {}
            reward = float(feedback.get("reward", 0.0)) if event.get("terminated") else 0.0
            if event.get("terminated") and reward != 0.0:
                for ctx, action in trace_state["episode_trace"]:
                    if ctx in memory["weights"] and action in memory["weights"][ctx]:
                        updated = memory["weights"][ctx][action] + self.step_size * reward
                        memory["weights"][ctx][action] = max(self.floor, float(updated))
            trace_state["episodes_updated"] += 1
            trace_state["reward_sum"] += reward
            trace_state["episode_trace"] = []

        return memory, trace_state


def make_tabular_controller(parameters: dict[str, Any]) -> TabularReinforcementController:
    return TabularReinforcementController(parameters)


def make_tabular_adaptation(parameters: dict[str, Any]) -> TabularReinforcementAdaptation:
    return TabularReinforcementAdaptation(parameters)


def _provider_module() -> str:
    """Return an importable module name whether run as a script or imported."""
    if __name__ != "__main__":
        return __name__
    return Path(__file__).stem


def build_adaptive_ecg_model(
    *,
    tick_cap: int = 16,
    initial_weight: float = 1.0,
    step_size: float = 1.0,
) -> Model:
    """Resolve an ECG model wired to the local tabular controller and adapter."""
    module_name = _provider_module()
    return model(
        "ecg.demo",
        interaction={"parameters": {"tick_cap": tick_cap}},
        realisation={
            "provider": f"{module_name}:make_tabular_controller",
            "parameters": {"initial_weight": initial_weight},
        },
        adaptation={
            "provider": f"{module_name}:make_tabular_adaptation",
            "parameters": {"step_size": step_size, "initial_weight": initial_weight},
        },
        source={
            "kind": "constructed_variant",
            "assumptions": [
                "Discrete synchronous ticks replace continuous interaction.",
                "Minimal tabular reinforcement local controller and adapter exercise the situated protocol.",
            ],
        },
    )


def run_builtin_ecg_walkthrough(seed: int = 12) -> None:
    print("=== 1. Built-in ecg.demo via v0.2 System API ===")
    ecg = model("ecg.demo")
    print(ecg.summary())

    system = ecg.instantiate(seed=seed)
    system.step_stage()  # mid-encounter simultaneous tick
    saved = json.loads(json.dumps(system.snapshot()))
    resumed = System.restore(saved)

    system.advance(5)
    resumed.advance(5)
    assert resumed.snapshot() == system.snapshot()
    print(f"\nMid-encounter restore verified exact after 5 encounters:\n{system.summary()}")


def run_adaptive_ecg_walkthrough(seed: int = 7) -> None:
    print("\n=== 2. Minimal tabular reinforcement controller + adapter on ECG ===")
    adaptive_model = build_adaptive_ecg_model(tick_cap=16, initial_weight=1.0, step_size=1.0)
    print(adaptive_model.summary())

    system = adaptive_model.instantiate(seed=seed)
    system.advance(20)
    # Verify mid-encounter snapshot/restore determinism with live learned memory.
    system.step_stage()
    checkpoint = json.loads(json.dumps(system.snapshot()))
    restored = System.restore(checkpoint)

    system.advance(15)
    restored.advance(15)
    assert restored.snapshot() == system.snapshot()

    ev = system.evaluate()
    state = system.snapshot()["state"]
    print(f"\nAfter {system.position} encounters ({ev['stages']} ticks):")
    print(system.summary())
    for actor in ("A", "B"):
        c_state = state["controller_states"][actor]
        a_state = state["adaptation_states"][actor]
        total_weight = sum(
            sum(row.values()) for row in c_state["weights"].values()
        )
        print(
            f"  actor {actor}: contexts={len(c_state['weights'])}, "
            f"total_weight={total_weight:.1f}, "
            f"episodes_updated={a_state['episodes_updated']}, "
            f"reward_sum={a_state['reward_sum']:.1f}"
        )


def main() -> None:
    run_builtin_ecg_walkthrough()
    run_adaptive_ecg_walkthrough()


if __name__ == "__main__":
    main()
