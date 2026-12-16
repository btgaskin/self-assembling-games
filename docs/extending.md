# Extending Self-Assembling Games

New studies should first vary existing mechanisms through declared model overrides (`model("sig.demo", ...)` or TOML `[overrides]`). When you need a new interaction, conditional update rule, continuous population dynamic, or situated environment, four explicit extension doors plug directly into the `Model` → `System` → `Experiment` / `Run` lifecycle without modifying library internals.

## 1. Define a custom finite game (`define_game`)

`define_game(...)` registers a finite game that works immediately across all four finite realisations: conditional urns (`finite.conditional`), complete-plan reinforcement (`finite.complete_plan`), continuous replicator dynamics (`population.complete_plan`), and haploid multilocus genetics (`population.multilocus`).

Each decision can be declared as a concise `(role, context, options)` or `(role, context, options, module)` tuple (or a `FiniteDecision`), and `encounter` can take `(provider)` or `(provider, parameters)`.

### Example: 2-stage serial composition (polymerization)

Here an upstream sender encodes one of two world states into an intermediate token, a relay module translates that token into a downstream signal, and a receiver acts on the relayed signal. All three stages assemble together—or one stage can be frozen via `fixed_decisions`:

```python
from self_assembling_games import ParticipantOutcome, define_game, model

def serial_relay_encounter(provider, parameters):
    state = provider.chance(parameters["state_probabilities"])
    token = provider.decide("sender", f"state:{state}")
    signal = provider.decide("relay", f"token:{token}")
    action = provider.decide("receiver", f"signal:{signal}")
    success = action == state
    payoff = float(parameters["reward"]) if success else 0.0
    return ParticipantOutcome(success=success, returns=(payoff, payoff, payoff))

define_game(
    "SERIAL-RELAY",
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

# Conditional urns (default)
urns = model("SERIAL-RELAY").instantiate(seed=7)
print(urns.trace(2))
urns.advance(500)
print(urns.summary())

# Complete-plan reinforcement on the exact same interaction
plans = model(
    "SERIAL-RELAY",
    realisation={"provider": "finite.complete_plan"},
    adaptation={"provider": "reinforcement.strategy.R1"},
).instantiate(seed=7).advance(500)

# Continuous replicator dynamics (requires optional SciPy extra)
evo = model(
    "SERIAL-RELAY",
    realisation={"provider": "population.complete_plan"},
    adaptation={"provider": "replicator.continuous"},
).instantiate(seed=7).advance(25.0)
```

For checkpoint restoration or multiprocessing (`workers > 1`), register the game from an importable module before calling `System.restore(...)` or `Run.load(...)`. Use `unregister_finite_game(name)` to remove a dynamically registered game in tests.

## 2. Register a custom conditional learning rule (`register_learning_rule`)

`register_learning_rule(name, update_fn, *, defaults=None, uses_assignment=False, overwrite=False)` registers a table-level update rule for `barrett.conditional` models.

`update_fn(runtime, table, feedback)` mutates `table.weights`, `table.current`, and/or `table.reference` in place. `Table.validate()` runs automatically afterward to ensure finite, nonnegative weights with positive total mass and finite reference points. Custom rules are gated against `book_literal` and `source_resolved` declarations and run freely under `demonstration` and `deliberate_variant`.

```python
import numpy as np
from self_assembling_games import model, register_learning_rule

def aspiration_reinforcement(runtime, table, feedback):
    cfg = table.learner
    alpha = float(cfg.get("alpha", 0.25))
    floor = float(cfg.get("floor", 0.1))
    idx = table.index(feedback.address.option)
    delta = feedback.payoff - table.reference
    table.weights[idx] = max(floor, table.weights[idx] + alpha * delta)
    table.reference = (1.0 - alpha) * table.reference + alpha * feedback.payoff

register_learning_rule(
    "ASPIRATION",
    aspiration_reinforcement,
    defaults={"alpha": 0.25, "floor": 0.1},
    overwrite=True,
)

sys = model(
    "sig.demo",
    realisation={"parameters": {"initial_weight": 2.0, "initial_reference": 0.5}},
    adaptation={"parameters": {"rule": "ASPIRATION", "alpha": 0.3}},
).instantiate(seed=7)
sys.advance(300)
print(sys.summary())
```

Set `uses_assignment=True` if your rule maintains a persistent `table.current` assignment (as in `R6`, `WSLS`, or `WSLR`). Use `unregister_learning_rule(name)` to clean up after tests.

## 3. Register a custom continuous population dynamic (`register_population_dynamic`)

`register_population_dynamic(name, field_fn, *, description="", nonnegative_returns=False, source="custom", overwrite=False)` registers a continuous simplex vector field for `population.complete_plan` models.

`field_fn(frequencies, fitness, mutation_rate)` receives 1-D NumPy arrays `frequencies` (on the simplex) and `fitness`, plus `mutation_rate` in `[0, 1]`, and returns `df/dt` as a finite 1-D array of the same shape that keeps trajectories on the simplex (`sum(df/dt) = 0`).

```python
import numpy as np
from self_assembling_games import model, register_population_dynamic

def logit_dynamic(frequencies, fitness, mutation_rate):
    eta = 4.0
    shifted = eta * (fitness - np.max(fitness))
    weights = np.exp(shifted)
    choice = weights / weights.sum()
    return choice - frequencies

register_population_dynamic(
    "logit.eta4",
    logit_dynamic,
    description="Continuous-time logit best-response dynamic (eta=4)",
    overwrite=True,
)

evo = model(
    "sk-sig.evolution.demo",
    adaptation={"provider": "logit.eta4"},
).instantiate(seed=7)
evo.advance(10.0)
print(evo.summary())
```

Custom dynamics work with `System`, `advance()`, `evaluate()`, `trace()`, `snapshot()`, `System.restore()`, `experiment()`, and `run()`, and stay gated against `paper_game` declarations. Use `unregister_population_dynamic(name)` for test cleanup.

## 4. Situated worlds, controllers, and external runtimes

When an interaction needs private observations, simultaneous multi-stage actions, or per-actor local controller memory—without pre-assigned signal channels or complete-plan enumeration—implement the `Interaction`, `LocalController`, and `LocalAdaptation` protocols from `self_assembling_games.situated` and reference them by `module:factory` string in `Model`:

- Full protocol specification and checkpointing contracts: [Situated Interactions](situated-interactions.md)
- Working adaptive tabular controller + adapter walkthrough: [examples/v02_situated_ecg.py](../examples/v02_situated_ecg.py)

For completely separate substrates or external packages, `Model` also accepts any importable module path as `runtime = "my_pkg.my_runtime"` implementing `resolve_model(identifier, overrides)`, `create_backend(model_dict, seed, protocol)`, and `restore_backend(model_dict, snapshot)`. See [Architecture](architecture.md).
