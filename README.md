# Self-Assembling Games

A source-grounded Python laboratory for studying **self-assembling games**: how organized interactions—signaling conventions, salience and compositionality, template transfer, modular computation, turn-taking discourse, and epistemic inquiry—assemble recursively from local adaptive decisions, following Jeffrey A. Barrett (*Self-Assembling Games: Language, Learning, and Inquiry*, 2025) and the Lewis–Skyrms tradition.

Rather than treating games as fixed payoff arenas handed down from outside, self-assembling games ask how an acquired convention or functional module becomes a building block inside a larger interaction—and how **material realisations** (urn propensities, persistent assignments, complete plans, recombining multilocus genetics, and situated controllers) interact with adaptive dynamics to shape what can emerge, stabilize, or transfer. For a method-first overview, see [docs/introduction.md](docs/introduction.md).

## Quickstart

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[dev,evolution]'   # `evolution` adds SciPy for continuous replicator ODEs
```

**1. Watch and run a game:** inspect live encounters on a detached copy, advance, and summarize:

```python
from self_assembling_games import model

sys = model("sig.demo").instantiate(seed=7)
print(sys.trace(3))          # detached step-by-step trace; leaves state & RNG untouched
sys.advance(200)
print(sys.summary())         # compact state + exact detached policy evaluation
```

**2. Compare conditions across seeds:**

```python
import tempfile
from self_assembling_games import experiment, run

study = experiment(
    "sig.demo",
    seeds=[0, 1, 2],
    budget=200,
    conditions={
        "mass_1": {"realisation": {"parameters": {"initial_weight": 1.0}}},
        "mass_100": {"realisation": {"parameters": {"initial_weight": 100.0}}},
    },
)
with tempfile.TemporaryDirectory() as tmp:
    result = run(study, directory=tmp)
    print(result.compare())
```

**3. Ritualization and matched counterfactual branching:**

```python
from self_assembling_games import model

acquired = model("cue.demo").instantiate(seed=7).advance(100)
sig = model("sig.demo")
release = {"kind": "release_fixed", "fixed_weight": 9, "other_weight": 1}

branches = acquired.branch({
    "mutual": lambda s: s.transition(sig, release).advance(100),
    "receiver_frozen": lambda s: s.transition(sig, release).set_trainable(["receiver"], False).advance(100),
})
for name, outcome in branches.items():
    print(name, outcome["evaluation"]["success_probability"])
```

## The Core Spine

Seven rungs trace the recursive assembly ladder from basic signaling to situated worlds:

| Rung | Focus | Anchor games & presets | Key mechanism / question |
|---|---|---|---|
| **1. Signaling & Conflict** | Conventions under common interest, divergent utilities, and signal costs | `SIG`, `sk-sig.*`, `gm16.table1.*`, `zbh13.*` | Reinforcement vs. replicator dynamics; pooling, cost, and interest divergence |
| **2. Precursors & Ritualization** | One-sided habits becoming mutual signaling | `CUE`, `MAN` → `SIG` (`cue.demo`, `man.demo`) | `release_fixed` carry transitions; acquired history vs. release bias |
| **3. Salience & Compositionality** | Learning *what to attend to* alongside *what signals mean* | `SCOD`, `HIER`, `ATT-R` (`scod.demo`, `hier.demo`, `att-r.demo`) | Executive activation, receiver attention, and utility-mixture conflict |
| **4. Template Transfer** | Reusing an acquired ordering or logic game on fresh domains | `ORD` → `TR-ORD` / `TR-PART`, `NAND` → `TR-LOG` | Learned stochastic components vs. perfect fixtures; held-out generalization |
| **5. Modular Composition / Polymerization** | Routing and chaining functional modules into larger circuits | `COMP-NAND` (`comp-nand.2.demo`) + `define_game` serial-chaining recipe | Selector routing over frozen modules and custom multi-stage pipelines |
| **6. Discourse & Epistemic Networks** | Turn-taking questions, replies, and consultation networks | `ASK`, `DIAL`, `INQ` (`dial-restricted.demo`, `inq.demo`) | Dialogue termination under cost; empirical vs. social reliability |
| **7. Plasticity, Inheritance & Situated Worlds** | Dynamic repertoires, shifting payoffs, genetics, and embodied boards | `INV`, `CHANGE`, `ML-*`, `ECG` (`ml-transfer.wf.demo`, `ecg.demo`) | Signal invention, forgetting, haploid recombination/drift, and private worlds |

All **51 source-grounded games** across Barrett's chapters B1–B13, LaCroix (2022), O'Connor (2017), Skyrms (2009), constructed multilocus assays, and situated worlds remain available and indexed in [docs/catalogue.md](docs/catalogue.md).

## Architecture & Extensibility

```text
Model  (Interaction + Organisation + Realisation + Adaptation)
  │    immutable resolved declaration — validated before any RNG draw
  ▼    model("sig.demo") / load("model.toml") -> .instantiate(seed=...)
System (bound running state on its native clock)
  │    .trace()  .advance()  .step_stage()  .inspect()  .summary()
  │    .evaluate()  .transition()  .fork()  .branch()  .snapshot()
  ▼    experiment(...) -> run(...)
Experiment / Run (reproducible archive)
       conditions × seeds × phases -> verified checkpoints, .compare(), trajectories & summaries
```

**Python front door** (`self_assembling_games`):
- Core workflow: `Model`, `Experiment`, `Run`, `System`, `model`, `experiment`, `load`, `save`, `resolve`, `run`, `evaluate`, `resume`, `export_component`
- Extensibility doors: `define_game` (custom finite games working across conditional urns, complete plans, replicator ODEs, and multilocus genetics), `register_learning_rule` (custom conditional table updates), and `register_population_dynamic` (custom continuous simplex vector fields), plus the situated `Interaction` / `LocalController` / `LocalAdaptation` protocols. See [docs/extending.md](docs/extending.md) for copy-pasteable recipes.

**CLI quick examples** (JSON by default; pass `--format text` for compact terminal tables):

```sh
sg catalogue --summary --format text
sg catalogue --summary --kind presets --family skyrms
sg describe HIER --format text
sg init runs/example --model sig.demo --budget 100
sg run runs/example/experiment.toml --workspace example --format text
sg verify runs/example/<timestamp> --format text
```

For runnable walkthroughs, see [examples/README.md](examples/README.md); for reusable TOML study workspaces, see [runs/README.md](runs/README.md).

## Design Invariants

- **Present policy ≠ adaptive disposition**: equal conditional choice probabilities can hide different urn masses, complete-plan correlations, persistent assignments, or inherited haplotype linkage; checkpoints preserve full realised state and RNG state.
- **Explicit source gates**: unresolved operational choices from the literature (`Q1–Q13` in [docs/sources.md](docs/sources.md), `SKQ1–SKQ6` in [docs/finite-dynamics.md](docs/finite-dynamics.md)) stay gated against `book_literal`, `source_resolved`, and `paper_game` declarations; demonstrations and deliberate variants declare their assumptions explicitly.
- **Native clocks and detached evaluation**: encounters, continuous evolutionary time, and discrete generations are never equated, and cumulative training accuracy is always reported separately from detached exact or sampled policy evaluation.

## Documentation Map

- **Start here**: [Introduction](docs/introduction.md) · [Architecture](docs/architecture.md) · [Extending the Library](docs/extending.md) · [Guided Examples](examples/README.md) · [Study Workspaces](runs/README.md)
- **Running studies**: [TOML Experiments & Ordered Phases](docs/experiments.md) · [Assembly Extensions](docs/assembly-extension.md) · [Lower-Level Domain Model](docs/model.md) · [Low-Level Kernel & Legacy CLI](docs/runtime.md)
- **Specifications**: [Complete Catalogue](docs/catalogue.md) · [Learning Rules](docs/learning-rules.md) · [Finite Dynamics](docs/finite-dynamics.md) · [Multilocus Genetics](docs/multilocus.md) · [Situated Interactions](docs/situated-interactions.md) · [Source Register](docs/sources.md)
- **Game sheets**: [Signaling](docs/games/signaling.md) · [Transfer & Salience](docs/games/transfer.md) · [Computation & Discourse](docs/games/computation-discourse.md) · [Networks & Inquiry](docs/games/networks-inquiry.md) · [Adaptive Learning](docs/games/adaptive-learning.md) · [LaCroix Composition](docs/games/lacroix.md)

## Development & Citation

```sh
.venv/bin/ruff check .
.venv/bin/pytest -q
```

Released under the [MIT License](LICENSE). Citation metadata are provided in [CITATION.cff](CITATION.cff).
