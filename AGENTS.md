# Agent & Contributor Guide

This repository provides a source-grounded laboratory for studying **self-assembling games**—how organized interactions, signaling conventions, compositionality, computation, and inquiry assemble recursively from adaptive decisions across conditional reinforcement, evolutionary dynamics, multilocus genetics, situated worlds, and toy chemistry.

## Scientific Invariants

Follow these contracts whenever adding, modifying, or experimenting with models:

- **Preserve source semantics**: Keep each model's observations, option sets, feedback recipients, timing, and adaptive rules intact. Any deliberate departure must be declared explicitly as `demonstration` or `deliberate_variant` in configuration and documentation.
- **Distinguish organism, module, and role**: Several models place multiple functional modules inside one organism (`owners`), separate from encounter slots (`roles`). Do not collapse ownership into role names.
- **Keep policy distinct from disposition**: Equal immediate choice probabilities can arise from different urn masses, complete-plan correlations, persistent assignments, inherited haplotype linkage, or chemical histories. Always treat full realised state—not just normalized policies—as the checkpoint.
- **Treat source gaps as named questions**: Unresolved operational choices (`Q1–Q13` in `docs/sources.md` and `SKQ1–SKQ6` in `docs/finite-dynamics.md`) stay gated against `book_literal`, `source_resolved`, and `paper_game` declarations until a supporting source resolves them.
- **Keep pretrained state and feedback explicit**: Specify which modules are frozen or trainable in each phase, and remember that thawing a module only enables learning when the interaction routes feedback to its decisions.
- **Separate measurements and clocks**: Report cumulative training accuracy, windowed accuracy, detached exact/sampled policy evaluation, participant utility, and reproductive fitness by their actual definitions. Never equate native clocks (`encounters`, evolutionary `time`, `generations`, chemical updates).
- **Retain provenance**: Archive resolved declarations, seeds, source identifiers, component hashes, and phase histories with experimental outputs.
- **Write concretely and conservatively**: Describe purpose, mechanism, conditions, and observed results positively while preserving material uncertainty and *how-possible* explanatory scope.

## Fast Discovery Commands (Agent-Friendly)

All `sg` commands emit JSON and use deterministic exit codes (`0` success, `1` verification or trial failure, `2` configuration/usage error):

```sh
# Compact overview without dumping ~168 KB of parameter tables
sg catalogue --summary
sg catalogue --summary --kind presets --family skyrms
sg catalogue --summary --kind presets --family extensions
sg catalogue --summary --kind games --family barrett
sg describe HIER

# Machine-readable declaration schemas for v0.2 models and schema 2/3 experiments
sg schema model
sg schema experiment
sg schema phase

# Resolve and validate a preset or TOML declaration without running
sg resolve sig.demo
sg resolve runs/assembly-lifecycle/cue-release/experiment.toml

# Bibliographic register
sg sources
```

## Primary v0.2 Python & Study Workflow

Prefer the v0.2 public workflow (`Model`, `Experiment`, `System`, `Run`, `model`, `experiment`, `load`, `save`, `resolve`, `run`, `evaluate`, `resume`, `export_component`) for all new experiments and scripts:

```python
from self_assembling_games import model, experiment, run

study = experiment("sig.demo", seeds=[0, 1, 2], budget=1000)
result = run(study, workspace="example")
assert result.verify()["valid"]
```

For multi-phase assembly studies (`fresh`, `carry`, `compose`, `release_fixed`, trainability interventions), use schema 3 TOML declarations or `experiment(..., phases=[...])`. See `docs/experiments.md` and `runs/assembly-*`.

## Validation & Baseline Contracts

Run before committing changes:

```sh
ruff check .
pytest -q
```

- `tests/data/domain_refactor_baseline.json` pins SHA-256 digests of initial/final state, RNG, metrics, and events for 63 discrete pre-refactor profiles, and `tests/data/evolution_refactor_baseline.json` pins exact structural digests and tolerance-bounded numerical trajectories for the 22 continuous ODE (`EvolutionSimulation`) profiles. Do not alter existing preset defaults or execution orders unintentionally.
- `tests/test_toylife_coverage.py` enforces 100% coverage of all registered game IDs in `src/self_assembling_games/toylife/coverage.py`.
- `tests/test_source_register.py` enforces synchronization between `sources/chapters.json` and `src/self_assembling_games/data/chapters.json`, and checks that every registered preset resolves bibliographic references via `data/sources.json`.
