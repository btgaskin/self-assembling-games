"""Generic adaptive profiles, finite game factories, and author-family listings."""

from __future__ import annotations

import copy
import inspect
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Callable

from .adaptive import adaptive_method, is_custom_population_dynamic
from .finite import FiniteDecision, FiniteGame, ParticipantOutcome


@dataclass
class AdaptiveProfile:
    id: str
    model: str
    parameters: dict[str, Any] = field(default_factory=dict)
    method: str = "replicator.continuous"
    population: dict[str, Any] = field(default_factory=dict)
    protocol: dict[str, Any] = field(default_factory=dict)
    fixed_decisions: dict[str, list[float]] = field(default_factory=dict)
    resources: dict[str, int] = field(default_factory=dict)
    kind: str = "demonstration"
    assumptions: list[str] = field(default_factory=list)
    lineage: dict[str, Any] = field(default_factory=dict)
    genetics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        result = copy.deepcopy(vars(self))
        if not result["genetics"]:
            result.pop("genetics")
        return result

    def validate(self) -> None:
        method = adaptive_method(self.method)
        if method.method_class != "population_generations" and self.genetics:
            raise ValueError("Genetics belongs to multilocus generation methods")
        if self.kind == "historical_reproduction":
            raise ValueError(
                "Historical adaptive reproduction protocols remain gated; SKQ1"
            )
        if self.kind not in {"demonstration", "deliberate_variant", "paper_game"}:
            raise ValueError("Unknown adaptive profile kind")
        if method.method_class == "reinforcement" and self.population:
            raise ValueError(
                "Reinforcement profiles use role participants, not population inheritance"
            )
        allowed = {
            "duration",
            "plays",
            "initialization",
            "initial_weight",
            "solver",
            "rtol",
            "atol",
            "max_step",
            "sample_interval",
            "mutation_rate",
            "window",
            "generations",
        }
        if self.protocol.keys() - allowed:
            raise ValueError(
                "Unknown protocol fields: "
                + ", ".join(sorted(self.protocol.keys() - allowed))
            )
        class_allowed = (
            {"generations", "initialization", "sample_interval"}
            if method.method_class == "population_generations"
            else {
                "duration",
                "initialization",
                "solver",
                "rtol",
                "atol",
                "max_step",
                "sample_interval",
                "mutation_rate",
            }
            if method.method_class == "population_evolution"
            else {"plays", "initial_weight", "window"}
        )
        if self.protocol.keys() - class_allowed:
            raise ValueError(f"Protocol fields do not belong to {method.method_class}")
        if method.method_class == "population_generations":
            generations = self.protocol.get("generations", 100)
            interval = self.protocol.get("sample_interval", 1)
            if (
                not isinstance(generations, int)
                or isinstance(generations, bool)
                or generations < 0
            ):
                raise ValueError("generations must be a nonnegative integer")
            if (
                not isinstance(interval, int)
                or isinstance(interval, bool)
                or interval <= 0
            ):
                raise ValueError(
                    "Generation sample_interval must be a positive integer"
                )
        for name in {
            "duration",
            "initial_weight",
            "rtol",
            "atol",
            "max_step",
            "sample_interval",
        }:
            if name in self.protocol and (
                not isinstance(self.protocol[name], (int, float))
                or not math.isfinite(self.protocol[name])
                or self.protocol[name] <= 0
            ):
                raise ValueError(f"{name} must be finite and positive")
        for name in {"plays", "window"}:
            if name in self.protocol and (
                not isinstance(self.protocol[name], int)
                or isinstance(self.protocol[name], bool)
                or self.protocol[name] <= 0
            ):
                raise ValueError(f"{name} must be a positive integer")
        mutation = self.protocol.get("mutation_rate", 0)
        if (
            not isinstance(mutation, (int, float))
            or not math.isfinite(mutation)
            or not 0 <= mutation <= 1
        ):
            raise ValueError("mutation_rate must be in [0,1]")
        if self.kind == "paper_game" and is_custom_population_dynamic(self.method):
            raise ValueError(
                "Custom population dynamics require demonstration or deliberate_variant source kind"
            )
        if (
            self.method != "replicator_mutator.birth_uniform"
            and not is_custom_population_dynamic(self.method)
            and mutation
        ):
            raise ValueError("mutation_rate belongs to the birth-mutation method")
        allowed_budgets = {
            "max_role_strategies",
            "max_population_strategies",
            "max_leaves",
            "max_mask_entries",
            "max_measurements",
            "max_field_evaluations",
        }
        if method.method_class == "population_generations":
            allowed_budgets = {
                "max_role_strategies",
                "max_leaves",
                "max_mask_entries",
                "max_measurements",
                "max_haplotypes",
                "max_recombination_patterns",
                "max_transmission_work",
                "max_genotype_mask_entries",
                "max_history_entries",
                "max_generation_work",
            }
        if self.resources.keys() - allowed_budgets:
            raise ValueError("Unknown resource budgets")
        if any(
            not isinstance(v, int) or isinstance(v, bool) or v <= 0
            for v in self.resources.values()
        ):
            raise ValueError("Resource budgets must be positive integers")


_CUSTOM_FACTORIES: dict[str, tuple[Callable[..., FiniteGame], dict[str, Any]]] = {}
_CUSTOM_DEFAULTS: dict[str, dict[str, Any]] = {}


def is_custom_finite_game(identifier: str | None) -> bool:
    """Return True if ``identifier`` is a registered custom finite game."""
    return isinstance(identifier, str) and identifier in _CUSTOM_FACTORIES


def custom_game_defaults(identifier: str) -> dict[str, Any]:
    """Return a detached copy of default parameters for a custom finite game."""
    return copy.deepcopy(_CUSTOM_DEFAULTS.get(identifier, {}))


def register_finite_game(
    identifier: str,
    factory: Callable[..., FiniteGame],
    *,
    family: str,
    description: str,
    source: str,
    overwrite: bool = False,
) -> None:
    """Register an additional declared game without changing adaptive backends.

    Factories accept parameters, fixed_decisions, and finite resource budgets.
    They must be registered again before restoring their checkpoints.
    """
    from .registry import catalogue

    if (
        identifier.startswith(("SK-", "ML-"))
        or identifier in {g["id"] for g in catalogue()}
        or (identifier in _CUSTOM_FACTORIES and not overwrite)
    ):
        raise ValueError(f"Game already registered/reserved: {identifier}")
    if not identifier or not callable(factory) or not family or not source:
        raise ValueError(
            "A game registration needs an identifier, factory, family and source"
        )
    _CUSTOM_FACTORIES[identifier] = (
        factory,
        {"id": identifier, "family": family, "name": description, "source": source},
    )


def unregister_finite_game(identifier: str) -> None:
    """Remove a previously registered custom finite game."""
    if identifier not in _CUSTOM_FACTORIES:
        raise KeyError(f"Unknown custom finite game: {identifier}")
    del _CUSTOM_FACTORIES[identifier]
    _CUSTOM_DEFAULTS.pop(identifier, None)


def _normalize_decisions(items: Sequence[Any]) -> tuple[FiniteDecision, ...]:
    normalized: list[FiniteDecision] = []
    for item in items:
        if isinstance(item, FiniteDecision):
            normalized.append(item)
        elif isinstance(item, (tuple, list)) and len(item) == 3:
            role, context, options = item
            normalized.append(
                FiniteDecision(str(role), str(context), tuple(options), str(role))
            )
        elif isinstance(item, (tuple, list)) and len(item) == 4:
            role, context, options, module = item
            normalized.append(
                FiniteDecision(str(role), str(context), tuple(options), str(module))
            )
        else:
            raise ValueError(
                "Each decision must be a FiniteDecision or a (role, context, options[, module]) tuple"
            )
    return tuple(normalized)


def _encounter_accepts_parameters(fn: Callable[..., Any]) -> bool:
    sig = inspect.signature(fn)
    positional = [
        p
        for p in sig.parameters.values()
        if p.kind
        in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        )
    ]
    has_varargs = any(
        p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values()
    )
    return has_varargs or len(positional) >= 2


def define_game(
    name: str,
    *,
    roles: Sequence[str],
    decisions: Sequence[Any] | Callable[[dict[str, Any]], Sequence[Any]],
    encounter: Callable[..., ParticipantOutcome],
    description: str = "",
    default_parameters: dict[str, Any] | None = None,
    source: str = "custom",
    overwrite: bool = False,
) -> str:
    """Define and register a custom finite game usable across all finite realisations.

    Works immediately with ``model(name, ...)`` across ``finite.conditional``,
    ``finite.complete_plan``, ``population.complete_plan``, and
    ``population.multilocus``.
    """
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Game name must be a nonempty string")
    role_tuple = tuple(roles)
    if not role_tuple or any(not isinstance(r, str) or not r for r in role_tuple):
        raise ValueError("roles must be a nonempty sequence of nonempty strings")
    if not callable(encounter):
        raise TypeError("encounter must be callable")
    defaults = copy.deepcopy(default_parameters or {})
    if not isinstance(defaults, dict):
        raise ValueError("default_parameters must be a dictionary")
    accepts_params = _encounter_accepts_parameters(encounter)
    if not callable(decisions):
        static_decisions = _normalize_decisions(decisions)
    else:
        static_decisions = None

    def factory(
        parameters: dict[str, Any] | None = None,
        *,
        fixed_decisions: dict[str, list[float]] | None = None,
        **budgets: Any,
    ) -> FiniteGame:
        merged = copy.deepcopy(defaults)
        if parameters:
            merged.update(copy.deepcopy(parameters))
        resolved_decisions = (
            _normalize_decisions(decisions(copy.deepcopy(merged)))
            if static_decisions is None
            else static_decisions
        )

        def interaction(provider: Any) -> ParticipantOutcome:
            if accepts_params:
                return encounter(provider, merged)
            return encounter(provider)

        return FiniteGame(
            id=name,
            roles=role_tuple,
            decisions=resolved_decisions,
            interaction=interaction,
            parameters=merged,
            fidelity={
                "game": {
                    "status": "explicit_custom",
                    "source": [source],
                    "questions": [],
                }
            },
            fixed_decisions=copy.deepcopy(fixed_decisions or {}),
            **budgets,
        )

    # Validate construction once up front against default parameters.
    factory(defaults)
    register_finite_game(
        name,
        factory,
        family="custom",
        description=description or f"Custom finite game {name}",
        source=source,
        overwrite=overwrite,
    )
    _CUSTOM_DEFAULTS[name] = defaults
    return name


def finite_catalogue(family: str | None = None) -> list[dict[str, Any]]:
    from .finite_adapters import _LEGACY_FINITE
    from .registry import catalogue
    from .skyrms import SKYRMS_SOURCE

    descriptions = {
        "SK-SIG": "Dyadic signalling and labelled costs",
        "SK-COMP": "Complementary partial observations",
        "SK-VOTE": "Independent observation errors and signal-count aggregation",
        "SK-TEAM": "Addressed signals and coordinated receiver actions",
        "SK-CHAIN": "Relay and frozen-endpoint translation",
        "SK-DIALOGUE": "Queries select the relevant observation partition",
    }
    entries = [
        {
            "id": identifier,
            "family": "skyrms",
            "name": name,
            "source": SKYRMS_SOURCE,
            "source_questions": ["SKQ1", "SKQ4"]
            if identifier == "SK-DIALOGUE"
            else ["SKQ1", "SKQ2", "SKQ3"]
            if identifier == "SK-SIG"
            else ["SKQ1"],
            "support": "finite_game",
            "historical_reproduction": "gated",
        }
        for identifier, name in descriptions.items()
    ]
    entries += [
        {
            "id": g["id"],
            "family": "barrett",
            "name": g["name"],
            "source_questions": g["source_questions"],
            "support": "finite_adapter_with_resource_checks",
        }
        for g in catalogue()
        if g["id"] in _LEGACY_FINITE
    ]
    entries += [copy.deepcopy(value[1]) for value in _CUSTOM_FACTORIES.values()]
    from .multilocus_games import multilocus_catalogue

    entries += multilocus_catalogue()
    return [e for e in entries if family is None or e["family"] == family]


def finite_game(profile: AdaptiveProfile) -> FiniteGame:
    profile.validate()
    budgets = {
        k: v
        for k, v in profile.resources.items()
        if k
        not in {
            "max_population_strategies",
            "max_measurements",
            "max_field_evaluations",
            "max_haplotypes",
            "max_recombination_patterns",
            "max_transmission_work",
            "max_genotype_mask_entries",
            "max_history_entries",
            "max_generation_work",
        }
    }
    if profile.model.startswith("ML-"):
        from .multilocus_games import multilocus_game

        game = multilocus_game(
            profile.model,
            profile.parameters,
            fixed_decisions=profile.fixed_decisions,
            **budgets,
        )
    elif profile.model.startswith("SK-"):
        from .skyrms import skyrms_game

        game = skyrms_game(
            profile.model,
            profile.parameters,
            fixed_decisions=profile.fixed_decisions,
            **budgets,
        )
    elif profile.model in _CUSTOM_FACTORIES:
        game = _CUSTOM_FACTORIES[profile.model][0](
            copy.deepcopy(profile.parameters),
            fixed_decisions=copy.deepcopy(profile.fixed_decisions),
            **budgets,
        )
        if game.id != profile.model:
            raise ValueError("Registered factory returned a different game identifier")
    else:
        from .finite_adapters import barrett_game

        if set(profile.parameters) != {"profile"}:
            raise ValueError(
                "Barrett finite adapters require parameters={'profile': source_profile}"
            )
        game = barrett_game(profile.parameters["profile"], **budgets)
        if game.id != profile.model:
            raise ValueError("Barrett source profile and model disagree")
        if profile.fixed_decisions:
            game.fixed_decisions.update(copy.deepcopy(profile.fixed_decisions))
            game.__post_init__()
    validate_finite_game(profile, game)
    return game


def validate_finite_game(profile, game):
    if profile.kind == "paper_game" and game.fidelity.get("game", {}).get("questions"):
        raise ValueError(
            "Paper-game profile needs source resolution: "
            + ", ".join(game.fidelity["game"]["questions"])
        )
    if profile.kind == "paper_game" and game.fidelity.get("game", {}).get(
        "status", ""
    ).startswith("explicit"):
        raise ValueError(
            "Paper-game profiles require a source-defined game; label this a deliberate_variant"
        )
    if profile.fixed_decisions:
        game.fidelity["fixed_components"] = {
            "status": "explicit_phase_choice",
            "decisions": copy.deepcopy(profile.fixed_decisions),
        }
    return game


def adaptive_profiles(family: str | None = None) -> list[dict[str, Any]]:
    profiles = []
    from .multilocus_games import multilocus_profiles
    from .conflict_profiles import conflict_adaptive_profiles

    profiles += multilocus_profiles()
    profiles += conflict_adaptive_profiles()
    for game in finite_catalogue("skyrms"):
        identifier = game["id"]
        slug = identifier.lower()
        parameters = (
            {"reply_binding": "partition_cell", "state_probabilities": [0.25] * 4}
            if identifier == "SK-DIALOGUE"
            else {}
        )
        for suffix, method in [
            ("evolution", "replicator.continuous"),
            ("r1", "reinforcement.conditional.R1"),
            ("strategy-r1", "reinforcement.strategy.R1"),
        ]:
            profiles.append(
                AdaptiveProfile(
                    f"{slug}.{suffix}.demo",
                    identifier,
                    parameters,
                    method=method,
                    assumptions=[
                        "Library demonstration protocol; historical reproduction remains gated."
                    ],
                ).to_dict()
            )
    profiles += [
        AdaptiveProfile(
            "sk-sig.shared.demo",
            "SK-SIG",
            population={"groups": {"population": ["sender", "receiver"]}},
        ).to_dict(),
        AdaptiveProfile(
            "sk-sig.biased.demo", "SK-SIG", {"state_probabilities": [1 / 3, 2 / 3]}
        ).to_dict(),
        AdaptiveProfile(
            "sk-sig.mutation.demo",
            "SK-SIG",
            {"state_probabilities": [1 / 3, 2 / 3]},
            method="replicator_mutator.birth_uniform",
            protocol={"mutation_rate": 0.01},
        ).to_dict(),
        AdaptiveProfile("sk-sig.n3.demo", "SK-SIG", {"states": 3}).to_dict(),
        AdaptiveProfile(
            "sk-comp.grouped.demo",
            "SK-COMP",
            population={"groups": {"senders": ["A", "B"], "receivers": ["receiver"]}},
            assumptions=[
                "Senders inherit distinct plans for both observational roles; SKQ5."
            ],
        ).to_dict(),
        AdaptiveProfile(
            "sk-chain.translator.demo",
            "SK-CHAIN",
            fixed_decisions={
                "sender/state:0": [1, 0],
                "sender/state:1": [0, 1],
                "receiver/signal:0": [0, 1],
                "receiver/signal:1": [1, 0],
            },
            assumptions=[
                "Constructed source translator fixture; endpoints remain fixed."
            ],
        ).to_dict(),
        AdaptiveProfile(
            "sk-dialogue.query-cell.demo",
            "SK-DIALOGUE",
            {"reply_binding": "query_cell", "state_probabilities": [0.25] * 4},
            kind="deliberate_variant",
        ).to_dict(),
    ]
    for case in ["sending", "listening", "state_specific"]:
        for interpretation in ["prose_derived", "table_literal"]:
            for suffix, method in [
                ("evolution", "replicator.continuous"),
                ("strategy-r1", "reinforcement.strategy.R1"),
            ]:
                profiles.append(
                    AdaptiveProfile(
                        f"sk-sig.cost-{case}.{interpretation}.{suffix}.demo",
                        "SK-SIG",
                        {"cost_case": case, "cost_interpretation": interpretation},
                        method=method,
                        kind="deliberate_variant",
                    ).to_dict()
                )
    for slug, model in [("sig", "SIG"), ("cod", "COD"), ("nand", "NAND")]:
        profiles.append(
            AdaptiveProfile(
                f"barrett.{slug}.evolution.demo", model, {"profile": f"{slug}.demo"}
            ).to_dict()
        )
    models = {e["id"] for e in finite_catalogue(family)}
    return [copy.deepcopy(p) for p in profiles if p["model"] in models]


def load_adaptive_profile(
    value: str | dict[str, Any] | AdaptiveProfile,
) -> AdaptiveProfile:
    from pathlib import Path
    import json

    if isinstance(value, AdaptiveProfile):
        result = copy.deepcopy(value)
    elif isinstance(value, dict):
        result = AdaptiveProfile(**copy.deepcopy(value))
    elif Path(value).is_file():
        result = AdaptiveProfile(**json.loads(Path(value).read_text(encoding="utf-8")))
    else:
        matches = [p for p in adaptive_profiles() if p["id"] == value]
        if not matches:
            raise ValueError(
                f"Unknown adaptive profile {value}; use sg list --family all"
            )
        result = AdaptiveProfile(**matches[0])
    result.validate()
    return result
