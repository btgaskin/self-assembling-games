"""Self-assembling games with inspectable learning and evolutionary dynamics.

Primary v0.2 public API
-----------------------
Declarative models, bound systems, archived runs, and extensibility doors:
    Model, Experiment, Run, System, Trace, Comparison,
    model, experiment, load, save, resolve, run, evaluate, resume,
    export_component, define_game, register_learning_rule,
    register_population_dynamic

Lower-level kernel & compatibility APIs
---------------------------------------
Direct encounter kernels, finite/evolutionary adapters, multilocus genetics,
and v0.1 profile/checkpoint helpers remain exported below for compatibility
and fine-grained mechanism studies.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

__version__ = "0.2.0"

if TYPE_CHECKING:
    from pathlib import Path

# --- Primary v0.2 public workflow & extensibility doors ---------------------
from .adaptive import (
    AdaptiveMethod,
    adaptive_method,
    adaptive_methods,
    register_population_dynamic,
    unregister_population_dynamic,
)
from .component_artifacts import export_component
from .config import load, save
from .domain import Experiment, Model, experiment, model, resolve
from .experiments import Comparison, Run, resume as _resume_study, run
from .finite_profiles import (
    AdaptiveProfile,
    adaptive_profiles,
    define_game,
    finite_catalogue,
    finite_game,
    load_adaptive_profile,
    register_finite_game,
    unregister_finite_game,
)
from .learners import register_learning_rule, unregister_learning_rule
from .system import System, Trace

# --- Lower-level encounter, finite, evolutionary, and multilocus kernels ----
from .adaptive_experiments import adaptive_ensemble
from .adaptive_runtime import build_adaptive, restore_adaptive
from .artifacts import export_template, replay_trace
from .core import Address, Decision, Feedback, Outcome, Runtime, Table
from .definitions import GameDefinition, game_definition
from .evolution import EvolutionSimulation, PopulationSpec
from .finite import FiniteDecision, FiniteGame, ParticipantOutcome
from .finite_adapters import barrett_game
from .finite_artifacts import import_frozen_decisions
from .finite_learning import ReinforcementSimulation
from .genetics import ExpressionMap, GenomeSpec, Locus, TransmissionSpec
from .metrics import (
    conventional_kinds,
    evaluate as _kernel_evaluate,
    held_out_ordering,
    nand_transfer_closure,
)
from .model import ModelInstance
from .multilocus import MultilocusRealisation, MultilocusSimulation
from .organisation import MultilocusPopulationSpec, Organisation
from .realisations import FiniteReinforcementRealisation, PopulationRealisation
from .registry import Profile, catalogue, load_profile, profiles, reproduction_protocols
from .simulation import (
    Simulation,
    benchmark,
    build,
    read_snapshot,
    resume as _resume_kernel,
    run_ensemble,
)
from .skyrms import skyrms_game
from .specification import (
    ModelSpecification,
    RealisationDefinition,
    SourceDeclaration,
    realisation_definition,
)


def resume(path: str | Path, **parameters: Any) -> Any:
    """Resume an archived schema 2/3 Run directory or a v0.1 checkpoint."""
    from pathlib import Path

    target = Path(path)
    if (target / "manifest.json").is_file():
        import json

        if (
            json.loads((target / "manifest.json").read_text(encoding="utf-8")).get(
                "schema_version"
            )
            in {2, 3}
        ):
            return _resume_study(target, **parameters)
    return _resume_kernel(path, **parameters)


def evaluate(subject: Any, *args: Any, **parameters: Any) -> dict[str, Any]:
    """Evaluate a bound System on detached state, or a numerical kernel."""
    if isinstance(subject, System):
        return subject.evaluate(*args, **parameters)
    return _kernel_evaluate(subject, *args, **parameters)


__all__ = [
    # Primary v0.2 public workflow & extensibility doors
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
    # Multilocus genetics
    "Locus",
    "GenomeSpec",
    "ExpressionMap",
    "TransmissionSpec",
    "MultilocusPopulationSpec",
    "MultilocusRealisation",
    "MultilocusSimulation",
    # Kernel specifications and organisation
    "GameDefinition",
    "game_definition",
    "ModelSpecification",
    "RealisationDefinition",
    "SourceDeclaration",
    "realisation_definition",
    "ModelInstance",
    "Organisation",
    # Finite and evolutionary dynamics
    "FiniteReinforcementRealisation",
    "PopulationRealisation",
    "AdaptiveMethod",
    "AdaptiveProfile",
    "EvolutionSimulation",
    "FiniteDecision",
    "FiniteGame",
    "ParticipantOutcome",
    "PopulationSpec",
    "ReinforcementSimulation",
    "adaptive_method",
    "adaptive_methods",
    "adaptive_profiles",
    "barrett_game",
    "build_adaptive",
    "finite_catalogue",
    "finite_game",
    "load_adaptive_profile",
    "register_finite_game",
    "restore_adaptive",
    "skyrms_game",
    "adaptive_ensemble",
    "import_frozen_decisions",
    # Lower-level encounter runtime and v0.1 compatibility helpers
    "Address",
    "Decision",
    "Feedback",
    "Outcome",
    "Profile",
    "Runtime",
    "Simulation",
    "Table",
    "benchmark",
    "build",
    "catalogue",
    "conventional_kinds",
    "export_template",
    "held_out_ordering",
    "load_profile",
    "nand_transfer_closure",
    "profiles",
    "read_snapshot",
    "replay_trace",
    "reproduction_protocols",
    "run_ensemble",
]
