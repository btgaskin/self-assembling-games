"""Named method classes independent of source families and numerical solvers."""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any, Callable

import numpy as np


_CUSTOM_DYNAMICS: dict[str, Callable[[np.ndarray, np.ndarray, float], np.ndarray]] = {}


@dataclass(frozen=True)
class AdaptiveMethod:
    id: str
    method_class: str
    representation: str
    description: str
    nonnegative_returns: bool
    source: str

    def field(
        self, frequencies: np.ndarray, fitness: np.ndarray, mutation_rate: float = 0
    ) -> np.ndarray:
        frequencies = np.asarray(frequencies, dtype=float)
        fitness = np.asarray(fitness, dtype=float)
        if (
            frequencies.ndim != 1
            or not len(frequencies)
            or fitness.shape != frequencies.shape
            or not np.isfinite(fitness).all()
            or not np.isfinite(frequencies).all()
        ):
            raise ValueError(
                "The field needs equally sized finite fitness and frequency vectors"
            )
        if not np.isfinite(mutation_rate) or not 0 <= mutation_rate <= 1:
            raise ValueError("mutation_rate must be in [0,1]")
        if self.method_class != "population_evolution":
            raise ValueError("Only continuous population methods supply a vector field")
        mean = float(frequencies @ fitness)
        if self.id == "replicator.continuous":
            if mutation_rate != 0:
                raise ValueError("Pure replicator selection has no mutation parameter")
            # A common payoff offset cancels on the simplex. Choose a
            # nonnegative gauge so rounding in sum(x) is damped, rather than
            # amplified by a negative mean in full-coordinate ODE solvers.
            minimum = float(np.min(fitness))
            if minimum < 0:
                relative = fitness - minimum
                return frequencies * (relative - float(frequencies @ relative))
            return frequencies * (fitness - mean)
        if self.id == "replicator_mutator.birth_uniform":
            if np.any(fitness < 0):
                raise ValueError(
                    "Birth mutation requires nonnegative reproduction fitness"
                )
            return (
                (1 - mutation_rate) * frequencies * fitness
                + mutation_rate * mean / len(frequencies)
                - frequencies * mean
            )
        if self.id in _CUSTOM_DYNAMICS:
            if self.nonnegative_returns and np.any(fitness < 0):
                raise ValueError(
                    f"{self.id} requires nonnegative reproduction fitness"
                )
            result = np.asarray(
                _CUSTOM_DYNAMICS[self.id](
                    frequencies.copy(), fitness.copy(), float(mutation_rate)
                ),
                dtype=float,
            )
            if result.shape != frequencies.shape or not np.isfinite(result).all():
                raise ValueError(
                    f"Custom population dynamic {self.id} must return a finite vector matching frequencies shape"
                )
            return result
        raise ValueError(f"No vector field for {self.id}")


_METHODS = {
    m.id: m
    for m in (
        AdaptiveMethod(
            "haplotype.deterministic",
            "population_generations",
            "haplotypes",
            "Discrete haploid selection, declared recombination, and locus mutation",
            False,
            "https://doi.org/10.1093/genetics/161.4.1727",
        ),
        AdaptiveMethod(
            "wright_fisher.haploid",
            "population_generations",
            "haplotypes",
            "Multilocus haploid Wright–Fisher census after selection and transmission",
            False,
            "https://doi.org/10.1534/genetics.104.032821#appendix-a",
        ),
        AdaptiveMethod(
            "replicator.continuous",
            "population_evolution",
            "complete_inherited_plans",
            "Continuous-time relative selection with random matching",
            False,
            "https://doi.org/10.1098/rstb.2008.0258#section-3",
        ),
        AdaptiveMethod(
            "replicator_mutator.birth_uniform",
            "population_evolution",
            "complete_inherited_plans",
            "Uniform mutation at reproduction, including the parental type",
            True,
            "https://doi.org/10.1098/rstb.2008.0258#section-3",
        ),
        AdaptiveMethod(
            "reinforcement.conditional.R1",
            "reinforcement",
            "conditional_decisions",
            "Add addressed nonnegative returns to each participating decision occurrence",
            True,
            "Barrett B2; library instantiation for other source families",
        ),
        AdaptiveMethod(
            "reinforcement.strategy.R1",
            "reinforcement",
            "complete_role_plans",
            "Sample a complete plan and reinforce it once per individual encounter",
            True,
            "Explicit library counterpart; no historical Skyrms protocol asserted",
        ),
    )
}


_BUILTIN_METHODS = frozenset(_METHODS)


def register_population_dynamic(
    name: str,
    field_fn: Callable[[np.ndarray, np.ndarray, float], np.ndarray],
    *,
    description: str = "",
    nonnegative_returns: bool = False,
    source: str = "custom",
    overwrite: bool = False,
) -> str:
    """Register a custom continuous population dynamic on the strategy simplex.

    ``field_fn(frequencies, fitness, mutation_rate)`` returns ``df/dt`` as a 1-D
    array matching ``frequencies.shape``.
    """
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Population dynamic name must be a nonempty string")
    if not callable(field_fn):
        raise TypeError("Population dynamic field_fn must be callable")
    if not isinstance(description, str):
        raise ValueError("Population dynamic description must be a string")
    if type(nonnegative_returns) is not bool:
        raise ValueError("nonnegative_returns must be a Boolean")
    if not isinstance(source, str) or not source.strip():
        raise ValueError("Population dynamic source must be a nonempty string")
    if name in _BUILTIN_METHODS:
        raise ValueError(f"Built-in population dynamic cannot be overwritten: {name}")
    if name in _METHODS and not overwrite:
        raise ValueError(f"Population dynamic already registered: {name}")
    _METHODS[name] = AdaptiveMethod(
        name,
        "population_evolution",
        "complete_inherited_plans",
        description or f"Custom continuous population dynamic {name}",
        nonnegative_returns,
        source,
    )
    _CUSTOM_DYNAMICS[name] = field_fn
    return name


def unregister_population_dynamic(name: str) -> None:
    """Remove a previously registered custom continuous population dynamic."""
    if name in _BUILTIN_METHODS:
        raise ValueError(f"Built-in population dynamic cannot be unregistered: {name}")
    if name not in _CUSTOM_DYNAMICS:
        raise KeyError(f"Unknown custom population dynamic: {name}")
    del _CUSTOM_DYNAMICS[name]
    del _METHODS[name]


def is_custom_population_dynamic(name: str | None) -> bool:
    """Return True if ``name`` is a currently registered custom population dynamic."""
    return isinstance(name, str) and name in _CUSTOM_DYNAMICS


def adaptive_methods(method_class: str | None = None) -> list[dict[str, Any]]:
    """Methods are listed by mathematical/learning class, separately from games."""
    if method_class is not None and method_class not in {
        "population_evolution",
        "reinforcement",
        "population_generations",
    }:
        raise ValueError("Unknown adaptive method class")
    return [
        asdict(m)
        for m in _METHODS.values()
        if method_class is None or m.method_class == method_class
    ]


def adaptive_method(identifier: str) -> AdaptiveMethod:
    try:
        return _METHODS[identifier]
    except KeyError:
        raise ValueError(
            f"Unknown adaptive method {identifier}; use sg methods"
        ) from None
