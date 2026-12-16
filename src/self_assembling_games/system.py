"""One lifecycle for bound state, execution, inspection and checkpointing."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import copy
import hashlib
import inspect
import json
from pathlib import Path
from typing import Any

from .domain import Model, provider
from .simulation import atomic_json, digest, provenance


def _identity(runtime: str) -> dict[str, str | None]:
    module = provider(runtime)
    path = inspect.getsourcefile(module)
    return {
        "module": module.__name__,
        "sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest() if path else None,
    }


def _format_metric_value(value: Any) -> str:
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def format_evaluation_line(evaluation: Mapping[str, Any]) -> str:
    """Format key scalar fields from a detached evaluation dictionary."""
    preferred = (
        "protocol",
        "success_probability",
        "expected_net_payoff",
        "ecg_success_rate",
        "completion_rate",
        "mean_reward",
        "mean_reproduction_fitness",
        "candidate_classification",
        "stages",
        "terminated",
        "truncated",
    )
    parts: list[str] = []
    seen: set[str] = set()
    for key in preferred:
        if key in evaluation:
            value = evaluation[key]
            if isinstance(value, (str, int, float, bool)):
                parts.append(f"{key}={_format_metric_value(value)}")
                seen.add(key)
    if not parts:
        for key in sorted(evaluation):
            if key in seen:
                continue
            value = evaluation[key]
            if isinstance(value, (str, int, float, bool)):
                parts.append(f"{key}={_format_metric_value(value)}")
                if len(parts) >= 6:
                    break
    return ", ".join(parts) if parts else "no scalar metrics"


def _format_weights(values: Sequence[float]) -> str:
    return "[" + ", ".join(f"{v:g}" for v in values) + "]"


def _format_scalar(value: Any) -> str:
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, float):
        return f"{value:.4f}"
    if isinstance(value, Mapping):
        inner = ", ".join(f"{k}:{_format_scalar(v)}" for k, v in value.items())
        return "{" + inner + "}"
    return str(value)


class Trace(Sequence[dict[str, Any]]):
    """Structured, printable step-by-step trace returned by ``System.trace()``."""

    def __init__(
        self,
        model_id: str,
        seed: int,
        clock: str,
        realisation: str,
        steps: list[dict[str, Any]],
        *,
        detached: bool = True,
    ) -> None:
        self.model_id = model_id
        self.seed = seed
        self.clock = clock
        self.realisation = realisation
        self._steps = copy.deepcopy(steps)
        self.detached = detached

    @property
    def steps(self) -> list[dict[str, Any]]:
        """Return a detached list of structured step dictionaries."""
        return copy.deepcopy(self._steps)

    def to_dict(self) -> dict[str, Any]:
        """Return a detached, JSON-serializable trace dictionary."""
        return {
            "model": self.model_id,
            "seed": self.seed,
            "clock": self.clock,
            "realisation": self.realisation,
            "detached": self.detached,
            "steps": self.steps,
        }

    def __len__(self) -> int:
        return len(self._steps)

    def __getitem__(self, index: int | slice) -> Any:
        return copy.deepcopy(self._steps[index])

    def __repr__(self) -> str:
        mode = "detached" if self.detached else "advanced"
        return (
            f"Trace(model={self.model_id!r}, seed={self.seed}, "
            f"clock={self.clock!r}, steps={len(self._steps)}, mode={mode!r})"
        )

    def __str__(self) -> str:
        mode = "detached" if self.detached else "advanced"
        unit = "step" if len(self._steps) == 1 else "steps"
        lines = [
            f"Trace: {self.model_id} (seed={self.seed}, clock={self.clock}, {len(self._steps)} {unit}, {mode})"
        ]
        for step in self._steps:
            pos = step.get("position")
            pos_str = f"{pos:.4g}" if isinstance(pos, float) else str(pos)
            if "decisions" in step:
                lines.append(f"[Encounter {pos_str}]")
                chances = step.get("chances", [])
                if chances:
                    chance_parts = [
                        f"{c['label']}={c['value'] if 'value' in c else c.get('index')}"
                        for c in chances
                    ]
                    lines.append("  chance:  " + ", ".join(chance_parts))
                decisions = step.get("decisions", [])
                if decisions:
                    dec_parts = [
                        f"{d['module']}(obs={d['observation']}) -> {d['option']}"
                        for d in decisions
                    ]
                    lines.append("  decide:  " + " | ".join(dec_parts))
                outcome = step.get("outcome", {})
                out_parts = [
                    f"success={outcome.get('success')}",
                    f"payoff={_format_scalar(outcome.get('payoff', 0.0))}",
                ]
                if "owner_returns" in outcome:
                    out_parts.append(
                        f"owner_returns={_format_scalar(outcome['owner_returns'])}"
                    )
                lines.append("  outcome: " + ", ".join(out_parts))
                updates = []
                for fb in step.get("feedback", []):
                    tag = f"{fb['table']}[{fb['option']}]"
                    if not fb.get("applied", True):
                        updates.append(f"{tag} (frozen)")
                    elif "weights_before" in fb and "weights_after" in fb:
                        if fb["weights_before"] != fb["weights_after"]:
                            updates.append(
                                f"{tag} {_format_weights(fb['weights_before'])} -> {_format_weights(fb['weights_after'])}"
                            )
                        elif fb.get("current_before") != fb.get("current_after"):
                            updates.append(
                                f"{tag} assign {fb.get('current_before')} -> {fb.get('current_after')}"
                            )
                        else:
                            updates.append(f"{tag} payoff={fb['payoff']:g} (no change)")
                if updates:
                    lines.append("  update:  " + "; ".join(updates))
            elif "draws" in step:
                lines.append(f"[Encounter {pos_str}]")
                draws = step.get("draws", [])
                if draws:
                    draw_parts = [
                        f"{d['role']}({d['context']}) -> {d['option']}"
                        for d in draws
                    ]
                    lines.append("  draws:   " + " | ".join(draw_parts))
                if "plan_indices" in step:
                    lines.append(
                        "  plans:   " + _format_scalar(step["plan_indices"])
                    )
                outcome = step.get("outcome", {})
                lines.append(
                    f"  outcome: success={outcome.get('success')}, returns={_format_scalar(outcome.get('returns', {}))}"
                )
                updates = [
                    f"{u['address']} {_format_weights(u['weights_before'])} -> {_format_weights(u['weights_after'])}"
                    for u in step.get("updates", [])
                ]
                if updates:
                    lines.append("  update:  " + "; ".join(updates))
            elif "stages" in step:
                stages = step["stages"]
                end_label = (
                    "terminated"
                    if step.get("terminated")
                    else "truncated"
                    if step.get("truncated")
                    else "open"
                )
                info = step.get("info", {})
                reward_note = f", reward={info['reward']}" if "reward" in info else ""
                lines.append(
                    f"[Encounter {pos_str}] ({len(stages)} stage(s), {end_label}{reward_note})"
                )
                shown = (
                    stages
                    if len(stages) <= 6
                    else stages[:3] + [None] + stages[-2:]
                )
                for idx_offset, st in enumerate(shown):
                    if st is None:
                        lines.append(f"  ... ({len(stages) - 5} intermediate stages) ...")
                        continue
                    act_str = ", ".join(
                        f"{actor}={action}" for actor, action in st["actions"].items()
                    )
                    suffix = ""
                    if st.get("terminated"):
                        suffix = " -> terminated"
                    elif st.get("truncated"):
                        suffix = " -> truncated"
                    lines.append(f"  stage {st['stage_index']} ({st['stage']}): {act_str}{suffix}")
            else:
                pos_before = step.get("position_before")
                before_str = (
                    f"{pos_before:.4g}"
                    if isinstance(pos_before, float)
                    else str(pos_before)
                )
                label = "Generation" if self.clock == "generations" else "Step"
                lines.append(
                    f"[{label} {step['step']}] {self.clock} {before_str} -> {pos_str}"
                )
                deltas = step.get("deltas", {})
                if deltas:
                    for key, info in deltas.items():
                        sign = "+" if info["delta"] >= 0 else ""
                        lines.append(
                            f"  {key}: {info['before']:.4f} -> {info['after']:.4f} ({sign}{info['delta']:.4f})"
                        )
                else:
                    lines.append(
                        f"  eval:    {format_evaluation_line(step.get('evaluation', {}))}"
                    )
        return "\n".join(lines)


class System:
    """Bound running state for a resolved Model, with inspection and checkpoints."""

    def __init__(
        self,
        model: Model | dict[str, Any],
        seed: int = 0,
        protocol: dict[str, Any] | None = None,
    ) -> None:
        if type(seed) is not int or seed < 0:
            raise ValueError("Seed must be a nonnegative integer")
        self.model = model if isinstance(model, Model) else Model.from_dict(model)
        self.seed = seed
        self.protocol = copy.deepcopy(protocol or {})
        data = self.model.to_dict()
        self._backend = provider(data["runtime"]).create_backend(
            data, seed, self.protocol
        )

    @property
    def clock(self) -> str:
        """Return the native simulation clock name (encounters, generations, or time)."""
        return self._backend.clock

    @property
    def position(self) -> int | float:
        """Return the current elapsed position on the native simulation clock."""
        return self._backend.position

    @property
    def status(self) -> str:
        """Return the current lifecycle status of the underlying backend."""
        return self._backend.status

    def advance(self, amount: int | float) -> System:
        """Advance the system by ``amount`` native clock units and return ``self``."""
        self._backend.advance(amount)
        return self

    def step_stage(self) -> System:
        """Execute one interaction stage on staged backends and return ``self``."""
        self._backend.step_stage()
        return self

    def inspect(self) -> dict[str, Any]:
        """Return a detached inspection snapshot of the current system state."""
        result = copy.deepcopy(self._backend.inspect())
        if hasattr(self, "lineage"):
            result["lifecycle"] = copy.deepcopy(self.lineage)
        return result

    def fork(self) -> System:
        """Create an independent restored copy recording parent checkpoint lineage."""
        snapshot = self.snapshot()
        child = type(self).restore(snapshot)
        child.lineage = {"parent_checkpoint_hash": snapshot["checkpoint_hash"],
                         "operation": "fork"}
        return child

    def branch(
        self,
        interventions: Mapping[str, Callable[[System], System | None]],
        *,
        evaluate: bool = True,
        evaluation: dict[str, Any] | None = None,
    ) -> dict[str, dict[str, Any]]:
        """Fork independent copies from this checkpoint and apply named interventions.

        Each callable receives a freshly restored copy of ``self`` (preserving the
        exact pre-branch state and RNG) and may mutate it in place (returning ``None``
        or the child ``System``) or return a transitioned ``System``. ``self`` is
        never mutated.

        Returns a dict mapping each branch name to
        ``{"system": <System>, "evaluation": <detached dict or None>}``.
        """
        if not isinstance(interventions, Mapping) or not interventions:
            raise ValueError("branch() requires a non-empty mapping of named interventions")
        for name, fn in interventions.items():
            if not isinstance(name, str) or not name:
                raise ValueError("Branch names must be nonempty strings")
            if not callable(fn):
                raise TypeError(f"Branch intervention {name!r} must be callable")
        parent_snapshot = self.snapshot()
        eval_kwargs = dict(evaluation or {})
        outcomes: dict[str, dict[str, Any]] = {}
        for name, fn in interventions.items():
            child = type(self).restore(parent_snapshot)
            returned = fn(child)
            if returned is None:
                outcome = child
            elif isinstance(returned, System):
                if returned is self:
                    raise ValueError(
                        f"Branch intervention {name!r} must act on its forked System, not the parent"
                    )
                outcome = returned
            else:
                raise TypeError(
                    f"Branch intervention {name!r} must return a System or None"
                )
            if outcome is child:
                outcome.lineage = {
                    "parent_checkpoint_hash": parent_snapshot["checkpoint_hash"],
                    "operation": "branch",
                    "branch": name,
                }
            else:
                existing = (
                    copy.deepcopy(outcome.lineage)
                    if isinstance(getattr(outcome, "lineage", None), Mapping)
                    else {
                        "parent_checkpoint_hash": parent_snapshot["checkpoint_hash"],
                        "operation": "branch",
                    }
                )
                existing["branch"] = name
                outcome.lineage = existing
            outcomes[name] = {
                "system": outcome,
                "evaluation": outcome.evaluate(**eval_kwargs) if evaluate else None,
            }
        return outcomes

    def set_trainable(self, modules: Sequence[str], enabled: bool) -> System:
        """Enable or disable learning on named modules and return ``self``."""
        from .transitions import set_trainable

        set_trainable(self, modules, enabled)
        return self

    def transition(
        self, target_model: Model | dict[str, Any], transition: dict[str, Any]
    ) -> System:
        """Carry state into ``target_model`` via ``transition`` without mutating ``self``."""
        from .transitions import transition_system

        return transition_system(self, target_model, transition)

    def snapshot(self) -> dict[str, Any]:
        """Return a detached, integrity-hashed checkpoint dictionary."""
        data = self.model.to_dict()
        result = {
            "schema_version": 2,
            "model": data,
            "model_hash": digest(data),
            "seed": self.seed,
            "protocol": copy.deepcopy(self.protocol),
            "provenance": provenance(),
            "provider": _identity(data["runtime"]),
            "state": self._backend.snapshot(),
        }
        if hasattr(self, "lineage"):
            result["lineage"] = copy.deepcopy(self.lineage)
        result["checkpoint_hash"] = digest(result)
        return copy.deepcopy(result)

    def checkpoint(self, path: str | Path) -> Path:
        """Write an integrity-hashed checkpoint JSON file atomically to ``path``."""
        atomic_json(Path(path), self.snapshot())
        return Path(path)

    @classmethod
    def restore(cls, snapshot: str | Path | dict[str, Any]) -> System:
        """Restore a bound System from a checkpoint dictionary or JSON file path."""
        value = (
            json.loads(Path(snapshot).read_text(encoding="utf-8"))
            if isinstance(snapshot, (str, Path))
            else copy.deepcopy(snapshot)
        )
        if value.get("schema_version") != 2:
            raise ValueError("Unsupported System checkpoint schema")
        expected = value.pop("checkpoint_hash", None)
        if digest(value) != expected or digest(value["model"]) != value["model_hash"]:
            raise ValueError("Checkpoint integrity mismatch")
        current = provenance()
        for key in ("package_version", "source_hash", "numpy"):
            if value["provenance"][key] != current[key]:
                raise ValueError(f"Checkpoint provenance mismatch: {key}")
        if value["provider"] != _identity(value["model"]["runtime"]):
            raise ValueError("Checkpoint provider mismatch")
        instance = cls.__new__(cls)
        instance.model = Model.from_dict(value["model"])
        instance.seed, instance.protocol = value["seed"], value["protocol"]
        if "lineage" in value:
            instance.lineage = copy.deepcopy(value["lineage"])
        instance._backend = provider(value["model"]["runtime"]).restore_backend(
            value["model"], value["state"]
        )
        return instance

    def evaluate(
        self, protocol: str | None = None, **parameters: Any
    ) -> dict[str, Any]:
        """Evaluate a detached copy of the current state without mutating RNG or policy."""
        # Evaluation owns a restored copy, including its RNG and controller state.
        data = self.model.to_dict()
        if protocol is not None:
            parameters["protocol"] = protocol
        elif data["runtime"] == "builtin" and "evaluate.exact" not in data.get(
            "capabilities", []
        ):
            parameters["protocol"] = "sampled"
        detached = type(self).restore(self.snapshot())
        return copy.deepcopy(detached._backend.evaluate(**parameters))

    def trace(self, encounters: int = 3, *, advance: bool = False) -> Trace:
        """Run ``encounters`` steps and return a readable step-by-step ``Trace``.

        By default (``advance=False``), executes on a detached restored copy so
        ``self`` and its RNG remain untouched. Pass ``advance=True`` to advance
        ``self`` in place while recording the trace.
        """
        if type(encounters) is not int or encounters < 1:
            raise ValueError("encounters must be a positive integer")
        if type(advance) is not bool:
            raise ValueError("advance must be a Boolean")
        data = self.model.to_dict()
        realisation_id = str(data["realisation"].get("provider", "unknown"))
        target = self if advance else type(self).restore(self.snapshot())
        steps: list[dict[str, Any]] = []

        from .finite_learning import ReinforcementSimulation
        from .simulation import Simulation
        from .situated import SituatedBackend

        sim = getattr(target._backend, "simulation", None)
        if isinstance(sim, Simulation):
            old_record = sim.runtime.record
            sim.runtime.record = True
            try:
                for step_idx in range(1, encounters + 1):
                    before_tables = {
                        tid: (t.weights.copy(), copy.deepcopy(t.current))
                        for tid, t in sim.runtime.tables.items()
                    }
                    outcome = sim.step()
                    events = copy.deepcopy(sim.runtime.events)
                    chances = [
                        {
                            "label": e["label"],
                            **(
                                {"value": e["value"]}
                                if "value" in e
                                else {"index": e.get("index")}
                            ),
                        }
                        for e in events
                        if e.get("event") == "chance"
                        and not str(e.get("label", "")).startswith(
                            ("decision:", "initial_assignment:", "resample:")
                        )
                    ]
                    decisions = [
                        {
                            "module": e["module"],
                            "table": e["table"],
                            "observation": e["observation"],
                            "option": e["option"],
                        }
                        for e in events
                        if e.get("event") == "decision"
                    ]
                    feedback_entries = []
                    for e in events:
                        if e.get("event") != "feedback":
                            continue
                        tid = e["table"]
                        entry: dict[str, Any] = {
                            "table": tid,
                            "option": e["option"],
                            "success": e["success"],
                            "payoff": e["payoff"],
                            "applied": e["applied"],
                        }
                        if tid in before_tables:
                            entry["weights_before"] = before_tables[tid][0].tolist()
                            entry["current_before"] = before_tables[tid][1]
                        if tid in sim.runtime.tables:
                            after_table = sim.runtime.tables[tid]
                            entry["weights_after"] = after_table.weights.tolist()
                            entry["current_after"] = copy.deepcopy(after_table.current)
                        feedback_entries.append(entry)
                    outcome_dict: dict[str, Any] = {
                        "success": bool(outcome.success),
                        "payoff": float(outcome.payoff),
                        "base_reward": float(outcome.base_reward),
                        "cost": float(outcome.cost),
                        "status": outcome.status,
                    }
                    if outcome.owner_returns is not None:
                        outcome_dict["owner_returns"] = {
                            k: float(v) for k, v in outcome.owner_returns.items()
                        }
                    steps.append(
                        {
                            "step": step_idx,
                            "clock": "encounters",
                            "position": sim.runtime.clocks["play"],
                            "chances": chances,
                            "decisions": decisions,
                            "outcome": outcome_dict,
                            "feedback": feedback_entries,
                            "events": events,
                        }
                    )
                    if outcome.status == "resource_limit":
                        break
            finally:
                sim.runtime.record = old_record
                if not old_record:
                    sim.runtime.events.clear()
        elif isinstance(sim, ReinforcementSimulation):
            start_plays = sim.plays
            for step_idx in range(1, encounters + 1):
                entry = sim.step_traced()
                steps.append({"step": step_idx, **entry})
            sim.status = "complete"
            sim.history.append(
                {"phase": "learning_segment", "start": start_plays, "end": sim.plays}
            )
        elif isinstance(target._backend, SituatedBackend):
            backend = target._backend
            for step_idx in range(1, encounters + 1):
                stage_records = []
                stage_num = 0
                receipt: dict[str, Any] = {}
                while True:
                    stage_num += 1
                    receipt = backend.step_stage()
                    stage_obs = {
                        actor: copy.deepcopy(
                            backend.observed_histories[actor][-1]["observation"]
                        )
                        for actor in receipt["actions"]
                        if backend.observed_histories.get(actor)
                    }
                    stage_records.append(
                        {
                            "stage_index": stage_num,
                            "stage": receipt["stage"],
                            "actions": receipt["actions"],
                            "observations": stage_obs,
                            "feedback": receipt["feedback"],
                            "terminated": receipt["terminated"],
                            "truncated": receipt["truncated"],
                            "info": receipt["info"],
                        }
                    )
                    if receipt["terminated"] or receipt["truncated"]:
                        break
                steps.append(
                    {
                        "step": step_idx,
                        "clock": "encounters",
                        "position": backend.position,
                        "stages": stage_records,
                        "terminated": bool(receipt.get("terminated")),
                        "truncated": bool(receipt.get("truncated")),
                        "info": copy.deepcopy(receipt.get("info", {})),
                    }
                )
        else:
            step_amount: int | float = (
                float(data["execution"].get("parameters", {}).get("sample_interval", 1.0))
                if target.clock == "time"
                else 1
            )
            tracked_keys = (
                "success_probability",
                "mean_fitness",
                "mean_reproduction_fitness",
                "expected_net_payoff",
                "ecg_success_rate",
                "mean_reward",
            )
            for step_idx in range(1, encounters + 1):
                pos_before = target.position
                eval_before = target.evaluate()
                target.advance(step_amount)
                pos_after = target.position
                eval_after = target.evaluate()
                deltas: dict[str, dict[str, float]] = {}
                for key in tracked_keys:
                    b_val = eval_before.get(key)
                    a_val = eval_after.get(key)
                    if (
                        isinstance(b_val, (int, float))
                        and not isinstance(b_val, bool)
                        and isinstance(a_val, (int, float))
                        and not isinstance(a_val, bool)
                    ):
                        deltas[key] = {
                            "before": float(b_val),
                            "after": float(a_val),
                            "delta": float(a_val - b_val),
                        }
                steps.append(
                    {
                        "step": step_idx,
                        "clock": target.clock,
                        "position_before": pos_before,
                        "position": pos_after,
                        "evaluation_before": eval_before,
                        "evaluation": eval_after,
                        "deltas": deltas,
                    }
                )

        return Trace(
            data["id"],
            self.seed,
            self.clock,
            realisation_id,
            steps,
            detached=not advance,
        )

    def summary(
        self,
        *,
        evaluate: bool = True,
        evaluation: dict[str, Any] | None = None,
    ) -> str:
        """Return a read-only, human-readable summary without mutating state or RNG."""
        data = self.model.to_dict()
        game = data["interaction"].get("game", data["interaction"].get("provider"))
        pos = (
            f"{self.position:.4g}"
            if isinstance(self.position, float)
            else str(self.position)
        )
        lines = [
            f"System: {data['id']} (seed={self.seed}, status={self.status})",
            f"  Clock:       {self.clock} (position={pos})",
            (
                f"  Mechanisms:  interaction={game}, "
                f"realisation={data['realisation'].get('provider')}, "
                f"adaptation={data['adaptation'].get('provider')}"
            ),
        ]
        lineage = getattr(self, "lineage", None)
        if isinstance(lineage, Mapping):
            op = lineage.get("operation", "derived")
            detail = []
            if "branch" in lineage:
                detail.append(f"branch={lineage['branch']}")
            if isinstance(lineage.get("transition"), Mapping):
                detail.append(f"kind={lineage['transition'].get('kind')}")
            suffix = f" ({', '.join(detail)})" if detail else ""
            lines.append(f"  Lineage:     {op}{suffix}")
        if evaluate:
            measured = self.evaluate(**(evaluation or {}))
            lines.append(f"  Evaluation:  {format_evaluation_line(measured)}")
        return "\n".join(lines)

    def __repr__(self) -> str:
        return (
            f"System(model={self.model.id!r}, seed={self.seed}, "
            f"clock={self.clock!r}, position={self.position}, status={self.status!r})"
        )


def evaluate(system: System, **parameters: Any) -> dict[str, Any]:
    """Evaluate a bound System on detached state."""
    return system.evaluate(**parameters)
