"""One lifecycle for bound state, execution, inspection and checkpointing."""

from __future__ import annotations

from collections.abc import Sequence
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


def evaluate(system: System, **parameters: Any) -> dict[str, Any]:
    """Evaluate a bound System on detached state."""
    return system.evaluate(**parameters)
