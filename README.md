# Self-Assembling Games

A research library for studying **self-assembling games**: how organized interactions—coordination, information-carrying meaning, compositionality, modular computation, turn-taking, and inquiry—assemble recursively from modest local adaptive decisions, and how the material carrier of those dispositions shapes what can emerge.

Rather than treating games as fixed payoff arenas handed down from outside, self-assembling games study how one acquired convention or functional module becomes a building block inside a larger interaction. For an accessible, method-first overview of the framework, the material perspective, and the questions it opens up, start with **[Self-Assembling Games: A Method for Studying Emergent Organization](docs/introduction.md)**.

## Quickstart

Install the package (add `evolution` for continuous replicator dynamics with SciPy; optional `toylife` chemical realisations on Python 3.12–3.13 may require a local editable checkout of `toyLIFE2` per [docs/toylife.md](docs/toylife.md)):

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[dev,evolution]'
```

Run a declarative multi-seed study in Python (`Model` $\to$ `Experiment` $\to$ `Run`):

```python
from self_assembling_games import model, experiment, run

signalling = model("sig.demo")
study = experiment(signalling, seeds=[0, 1, 2], budget=1000)
result = run(study)  # archives config, checkpoints, summaries under runs/<timestamp-id>/
assert result.verify()["valid"]
```

Or treat assembly itself as an explicit experimental operation—acquiring a one-sided cue response, releasing the fixed sender with declared initial propensities, and evaluating the detached policy:

```python
from self_assembling_games import model

acquired = model("cue.demo").instantiate(seed=7).advance(100)
released = acquired.transition(
    model("sig.demo"),
    {"kind": "release_fixed", "fixed_weight": 9, "other_weight": 1},
)
released.advance(100)
print(released.evaluate())
```

Or drive reproducible TOML studies from the `sg` CLI (every command emits JSON by default; pass `--format text` for compact terminal summaries):

```sh
sg catalogue --summary                        # compact overview of games, presets, coverage
sg catalogue --summary --kind presets --family skyrms
sg catalogue --summary --kind presets --family extensions
sg describe HIER --format text                # readable summary of a game, preset, or TOML file
sg schema phase                               # machine-readable schema for phased studies
sg init runs/example --model sig.demo --budget 100
sg run runs/example/experiment.toml --workspace example
sg verify runs/example/<timestamp>
```

## Architecture & v0.2 workflow

```text
Model  (Interaction + Organisation + Realisation + Adaptation)
  │    immutable resolved declaration — validated before any RNG draw
  ▼    model("sig.demo") / load("model.toml") -> .instantiate(seed=...)
System (bound running state on its native clock)
  │    .advance()  .step_stage()  .inspect()  .summary()
  │    .evaluate()  .transition()  .fork()  .branch()  .snapshot()
  ▼    experiment(...) -> run(...)
Experiment / Run (reproducible archive)
       conditions × seeds × phases -> verified checkpoints, trajectories & summaries
```

The primary v0.2 Python front door exports 13 symbols from `self_assembling_games`: `Model`, `Experiment`, `Run`, `System`, `model`, `experiment`, `load`, `save`, `resolve`, `run`, `evaluate`, `resume`, and `export_component`. Lower-level kernel APIs (`ModelSpecification`, `Simulation`, `Runtime`, finite/evolutionary and multilocus classes) remain importable from the package root for compatibility and fine-grained mechanism studies.

For runnable walkthroughs of this API, start with [examples/README.md](examples/README.md); for reusable TOML study workspaces, see [runs/README.md](runs/README.md).

## Questions you can explore

| Research question | Mechanisms & comparisons | Starting presets / workspaces |
|---|---|---|
| **Ritualization**: When does a one-sided habit become a mutual convention—and what comes from acquired history vs. release bias? | `CUE`/`MAN` $\to$ `SIG` state carry with `release_fixed`, frozen-side counterfactuals, and zero-acquisition controls | `cue.demo`, `man.demo`, [runs/assembly-lifecycle](runs/assembly-lifecycle/README.md) |
| **Modular composition & reuse**: When does reusing an imperfect learned component beat learning from scratch? | Export immutable stochastic `NAND`/`ORD`/`ADD` artifacts into `TR-LOG`, `COMP-NAND`, `TR-ORD`, `TR-PART`, `ADD-COMP` | `nand.demo`, `tr-log.demo`, `comp-nand.2.demo`, [runs/assembly-lifecycle](runs/assembly-lifecycle/README.md) |
| **Attention, salience & hierarchy**: How do agents learn *what to attend to* alongside *what signals mean*? | `SCOD`, `HIER`, `ATT-R`, `ATT-B`, and LaCroix's stipulated vs. role-free contextual logic (`LC-LOG`) | `scod.demo`, `hier.demo`, `lacroix.logic.role-free`, [runs/assembly-coadaptation](runs/assembly-coadaptation/README.md) |
| **Generalization vs. discrimination**: How does cross-context reinforcement spread trade speed for precision? | Single-agent binary & Gaussian similarity kernels with unnormalized vs. `column_sum`-normalized updates (`GEN-APPROX`) | `oconnor.generalization.binary`, `oconnor.generalization.gaussian`, [runs/assembly-generalization](runs/assembly-generalization/README.md) |
| **Conflict & costly signaling**: How much utility divergence or cost can informative coordination survive? | Separate owner utilities and local feedback; Martínez–Godfrey-Smith Table 1, Zollman–Bergstrom–Huttegger costs, `SCOD` utility mixtures | `gm16.table1.r1`, `zbh13.separating.signed`, [runs/assembly-conflict](runs/assembly-conflict/README.md) |
| **Discourse, networks & inquiry**: How do agents learn turn-taking, partner selection, epistemic trust, and learning rules? | `ASK`, `DIAL`, `VIS`, `STAG`, `FFSR`, `INQ`, `BOX`, `CHANGE`, `INV`, `HYB`, `BAND`, `META-RULE`, `META-ORACLE` | `dial-restricted.demo`, `inq.demo`, `ffsr.demo`, `meta-rule.demo` |
| **Realisation, inheritance & substrate**: Holding the task fixed, how do realised state, inheritance, and physical substrate alter what can assemble? | Conditional urns vs. complete plans (matched mass), continuous replicator dynamics, haploid multilocus Wright–Fisher genetics, situated boards (`ECG`), and persistent chemical pools (`toyLIFE`) | `sk-sig.evolution.demo`, `ml-transfer.wf.demo`, `ecg.demo`, `toylife.boolean.nand`, [examples/README.md](examples/README.md) |

## Four-component design and epistemic hygiene

Every `Model` resolves four explicit scientific components before any random choice is drawn:

- **Interaction**: observations, legal actions, turn order, world transitions, scalar success, and feedback targets.
- **Organisation**: organism ownership (`owners`), functional modules, encounter slots, and population matching.
- **Realisation**: the live material state producing behavior—conditional propensity tables, persistent assignments, complete plans, inherited haplotypes, local controller memory, or a shared chemical pool.
- **Adaptation**: how experience or reproduction modifies that state—table update rules (`R1`–`R4`, `R6`, `SIGNED`, `BOUNDED`, `DISCOUNT`, `WSLS`/`WSLR`), structural signal invention (`R5`), nested outer reinforcement over inner rules or advisers (`R7`), continuous replicator and birth-mutation dynamics, deterministic haplotype recursions, finite haploid Wright–Fisher sampling, or organism-level molecular selection.

Key design invariants enforced across the runtime:
- **Policy $\neq$ disposition**: equal present choice probabilities can hide different urn masses, plan correlations, haplotype linkage, or chemical histories; checkpoints preserve full adaptive state and RNG state.
- **Source fidelity stays gated**: unresolved operational questions from the literature—`Q1–Q13` in [docs/sources.md](docs/sources.md) and `SKQ1–SKQ6` in [docs/finite-dynamics.md](docs/finite-dynamics.md)—are runtime validation gates. Demonstrations, deliberate variants, constructed assays, and source reproductions stay explicitly labeled.
- **Native clocks and detached evaluation**: encounters, continuous evolutionary time, discrete generations, and chemical updates are reported on their own clocks. Cumulative training performance is always separated from detached exact or sampled policy evaluation.

## What is included

| Family / Layer | Inventory | Primary guide |
|---|---|---|
| **Encounter models** (Barrett B1–B13, LaCroix 2022, O'Connor 2017, conflict comparators) | **41 catalogue entries** (34 executable, 7 analysis/proposal), **58 encounter profiles** | [docs/catalogue.md](docs/catalogue.md), [docs/games/](docs/games/signaling.md) |
| **Finite & evolutionary models** (Skyrms 2009, Barrett adapters, constructed multilocus assays) | **28 finite catalogue entries** (6 Skyrms, 19 Barrett adapters, 3 multilocus), **49 adaptive profiles** | [docs/finite-dynamics.md](docs/finite-dynamics.md), [docs/multilocus.md](docs/multilocus.md) |
| **Situated interactions** (ECG-inspired discrete private-board coordination) | **1 situated fixture** (`ecg.demo`, `ecg.scripted`) with custom `Interaction`/`LocalController`/`LocalAdaptation` protocol | [docs/situated-interactions.md](docs/situated-interactions.md) |
| **Chemical realisations** (optional `toyLIFE2` single-pool adapter) | **20 molecular presets** across 16 task interfaces; **51-case coverage inventory** | [docs/toylife.md](docs/toylife.md), [docs/toylife-tasks.md](docs/toylife-tasks.md) |
| **Bibliographic register** (`sg sources`) | **35 source entries** (Barrett B1–B13, Skyrms 2009, Kirkpatrick–Johnson–Barton, Barton–Otto, extensions & roadmap) | [docs/sources.md](docs/sources.md), [sources/chapters.json](sources/chapters.json) |

## Documentation map

- **Start here (conceptual & walkthroughs)**: [Introduction](docs/introduction.md) · [Architecture](docs/architecture.md) · [Guided Examples](examples/README.md) · [Study Workspaces](runs/README.md) · [Assembly Extensions](docs/assembly-extension.md)
- **Running studies**: [TOML Experiments & Ordered Phases](docs/experiments.md) · [Lower-Level Domain Model](docs/model.md) · [Low-Level Kernel & Legacy v0.1 CLI](docs/runtime.md)
- **Model & method specifications**: [Complete Catalogue](docs/catalogue.md) · [Learning Rules](docs/learning-rules.md) · [Finite Dynamics](docs/finite-dynamics.md) · [Multilocus Genetics](docs/multilocus.md) · [Situated Interactions](docs/situated-interactions.md) · [toyLIFE Chemistry](docs/toylife.md)
- **Game specification sheets**: [Signaling](docs/games/signaling.md) · [Transfer & Salience](docs/games/transfer.md) · [Computation & Discourse](docs/games/computation-discourse.md) · [Networks & Inquiry](docs/games/networks-inquiry.md) · [Adaptive Learning](docs/games/adaptive-learning.md) · [LaCroix Composition](docs/games/lacroix.md)
- **Provenance & agent guidance**: [Source Register](docs/sources.md) · [Agent & Contributor Guide](AGENTS.md)

Reusable TOML study workspaces are indexed in [runs/README.md](runs/README.md) (`runs/signalling/`, `runs/assembly-*`, `runs/embodied/`, `runs/toylife-*`). Guided v0.2 walkthroughs and lower-level bounded study drivers are indexed in [examples/README.md](examples/README.md). Larger empirical research campaigns and retained evidence archives are maintained separately from this library repository.

## Development & citation

```sh
.venv/bin/ruff check .
.venv/bin/pytest -q
```

Released under the [MIT License](LICENSE). Citation metadata are provided in [CITATION.cff](CITATION.cff).
