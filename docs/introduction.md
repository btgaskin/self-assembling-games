# Self-Assembling Games: A Method for Studying Emergent Organization

## How games assemble other games

In many parts of biology, cognitive science, and philosophy, we encounter systems that coordinate, exchange information, combine signals into structured expressions, compute functions, take turns in dialogue, and decide whom to consult. A longstanding challenge is explaining how such organized interactive capacities can arise without building the target solution directly into the model. Every formal experiment still stipulates its causal opportunities—observation and action alphabets, candidate module interfaces, feedback routes, and phase-transition triggers—so the scientific task is to keep that stipulated frame explicit while showing how conventions, saliences, translations, partner networks, and meta-weights actually assemble through adaptive dynamics.

Evolutionary game theory already shows how strategies adapt within a fixed strategic setting. **Self-assembling games**, developed in the tradition running from David Lewis and Brian Skyrms to Jeffrey A. Barrett (*Self-Assembling Games: Language, Learning, and Inquiry*, 2025), ask a more specific and recursive question: *how can interactive structure itself be built out of simpler adaptive decisions?*

Rather than treating a game as an immutable arena handed down from outside, this method studies how one acquired pattern of coordinated behavior becomes a building block inside a larger interaction:

- Arbitrary conditional acts coordinate into a **signaling convention** that carries information about states of the world and elicits useful action.
- Separate conventions combine into **compositional expressions** when multiple senders encode complementary features or when an executive component learns which senders to activate.
- An already-acquired game becomes a **reusable template or computational module** when new components learn how to translate fresh inputs into its domain or route its output into another module.
- Sequential choices assemble **turn-taking and discourse**—learning when to ask a question, how to reply, and when to stop and act.
- Partner and source choices assemble **social and epistemic networks**—learning whom to visit, whom to trust, and when to consult nature versus peers.
- At a further remove, an outer adaptive process can learn **which inner learning rule or adviser** fits a given environment.

Seen this way, the framework forms a graded sequence of models running from simple local decisions to coordination, information-carrying meaning, compositionality, modular computation, organized inquiry, and—in schematic form—elements of cognitive architecture. In the library's schema 3 experiment engine, some transitions are already chained directly across phases—releasing a one-sided precursor (`CUE`/`MAN`) into mutual signaling (`SIG`), or exporting a learned `NAND`, `ORD`, or `ADD` module into downstream transfer and composition—while other rungs remain separate comparative models examined under controlled structural variations.

The explanatory aim is deliberately modest and precise. Following Barrett, these models supply **how-possible explanations**: they establish concrete, minimal conditions under which a capacity *can* assemble, while making equally visible where simple adaptive dynamics stall—in pooling equilibria, biased environments, costly signaling, divergent interests, or shifting payoff structures.

---

## Thinking in terms of dispositions, not just policies

One of the central lessons of studying self-assembling games computationally is that **an agent's current behavior does not tell you how it will adapt next**.

Consider the simplest possible case: a sender choosing between two signals with equal probability, 50/50. Two urn learners with propensity weights `(1, 1)` and `(100, 100)` produce the exact same observable choices on the current encounter. Yet a single successful play shifts the first learner to `67/33`, while barely nudging the second to `50.2/49.8`. One is still plastic; the other is heavily committed.

This small contrast points toward a broader methodological lesson that spans three distinct strata. Rather than collapsing implementation weight and physical chemistry under a single undifferentiated metaphor, it helps to separate the three levels at which realised state shapes what can assemble:

1. **Algorithmic and representational state.** Even within classical reinforcement models, the internal state storing an agent's dispositions alters convergence speed and vulnerability to traps: accumulated urn mass (`R1`), subtractive punishment (`R2`), alternating reward-and-punishment phases (`R3`), moving reference points (`R4`), dynamically invented signal types (`R5`), persistent conditional assignments held until failure forces a resample (`R6`), or complete-plan mixtures that preserve correlations across decision contexts.
2. **Organisational and genetic transmission.** Holding the functional task fixed while changing how dispositions are grouped and inherited alters which conventions are reachable and how reliably they persist. Multiple functional modules can reside inside a single organism (`owners`—for instance, an executive module and two basic senders sharing one body) or belong to separate individuals sampled from distinct populations. In the library's genetic assays, conditional acts are expressed from **haploid** multilocus genotypes whose alleles are shuffled by recombination and sampled by finite-population Wright–Fisher drift, coupling traits that independent urn learners update separately.
3. **Physical and situated substrate.** Classical signaling games stipulate observation channels, roles, and signal alphabets in advance. Moving to a situated world or a chemical system changes the substrate itself: in discrete-time colour-board coordination (`ECG`, inspired by Scott-Phillips, Kirby, and Ritchie, 2009), all actions are unlabeled ordinary movements with no built-in `send` action, raising the question of how communication can be recruited from ordinary world behavior; in optional `toyLIFE` assays, a single persistent protein pool spans observation, delay, and feedback phases within one organism, raising the question of how cue retention and conditional control arise from chemistry never labeled as "memory" or "gates."

To keep these distinctions explicit without creating terminological tangles, every model in this framework declares four separate things:

| Component | What it specifies | Why keeping it separate matters |
|---|---|---|
| **Interaction** | Observations, legal actions, turn order, world transitions, task success, and feedback targets | Separates what participants can actually see and do from what the researcher inspects |
| **Organisation** | Organism ownership (`owners`), functional modules, encounter slots, and population matching | Distinguishes one animal hosting several modules from separate agents sampled from populations |
| **Realisation** | What holds the live state that produces behavior (urns, complete plans, haplotypes, local memory, chemical pools) | Keeps observable policy distinct from adaptive state (mass, correlations, linkage, chemical history) |
| **Adaptation** | How experience or reproduction alters realised state | Keeps reinforcement credit, participant utility, scalar task success, and reproductive fitness distinct |

---

## Questions you can ask with this method

Framing coordination and cognition through self-assembling games turns broad conceptual questions into controlled experiments. Here are seven families of questions you can investigate directly:

### 1. From one-sided habits to mutual conventions (Ritualization)
Suppose a receiver already learns to exploit a fixed cue from the world (`CUE`), or a sender learns to exploit a fixed receiver reflex (`MAN`). What happens when that fixed side becomes plastic and both sides adapt together (`SIG`)? Does prior one-sided organization speed up mutual signaling, stabilize it, or lock it in—and how much of the observed benefit comes from *acquired history* versus the *propensity weights chosen at release*? Comparing precursor release against a zero-acquisition release control separates those two effects cleanly.

### 2. Modular reuse and the cost of imperfect components
When an agent has already acquired a logical or ordering game (`NAND`, `ORD`, `ADD`), it can reuse that frozen module inside a new task through learned translators (`TR-LOG`, `TR-ORD`, `TR-PART`) or learned routing selectors (`COMP-NAND`, `ADD-COMP`). Comparing an **actually learned stochastic component** against a **constructed perfect fixture**—and against learning the target task from scratch under both online and total-budget accounting—reveals how component reliability bottlenecks downstream assembly and when modular reuse pays off.

### 3. Attention, salience, and hierarchical control
In many problems, agents do not start knowing which features matter or which partner to heed. Self-assembling coding (`SCOD`), attention games (`ATT-R`, `ATT-B`), hierarchical control (`HIER`), and LaCroix's contextual logic games (`LC-LOG`) let you ask how agents learn *what to attend to* simultaneously with *what signals mean*, and how stipulated sender roles compare with role-free relevance under shared or restricted observation.

### 4. Generalization versus discrimination
In a **single-agent** stimulus-action approximation task where reinforcement spreads across similar stimuli (`GEN-APPROX`, following O'Connor, 2017), an agent can learn faster across large state spaces at the risk of blurring distinctions. Comparing binary and Gaussian similarity kernels—and separating **unnormalized kernels** (where wider spread also injects more total reinforcement mass per reward) from **`column_sum`-normalized kernels** (which hold the total kernel weight sum constant at `1.0` per unit of earned payoff across destination contexts)—isolates spatial spread from effective reinforcement rate.

### 5. Divergent interests, costly signals, and dynamics
Communication does not always occur under pure common interest. Comparing divergent-utility signaling games (Martínez & Godfrey-Smith, 2016), differential-cost signaling (Zollman, Bergstrom, & Huttegger, 2013), and utility-mixture gradients in `SCOD` tests how much conflict or cost informative coordination can withstand—and where conditional reinforcement learning and continuous population replicator dynamics converge to different conventions.

### 6. Turn-taking, partner networks, inquiry, and learning to learn
Beyond single-shot signaling, you can ask when agents learn to ask questions and terminate discourse under turn costs or restricted answer vocabularies (`ASK`, `DIAL`), how partner choice coevolves with conventions (`VIS`, `STAG`, `FFSR`), how empirical and social reliability shape epistemic consultation networks (`INQ`), and when an outer learner discovers which inner learning rule suits a fixed versus changing environment (`BOX`, `CHANGE`, `META-RULE`, `META-ORACLE`).

### 7. Holding the task fixed while varying realisation and substrate
Using the shared finite core, haploid multilocus genetics, situated worlds, and optional `toyLIFE` chemistry, you can hold an interaction constant and ask what changes when dispositions are realized as conditional urns vs. complete plans (under matched role or table mass), deterministic haplotype recursions vs. finite haploid Wright–Fisher drift under varying recombination (`ML-COORD`, `ML-TRANSFER`, `ML-COMPOSE`), or persistent vs. phase-reset chemical pools.

---

## A concrete example: assembly as an experimental operation

In many simulation scripts, pretraining a component and reusing it—or releasing a fixed precursor into mutual learning—happens through ad hoc glue code that blurs budgets, random streams, and controls. Treating lifecycle transitions as explicit experimental operations makes them auditable.

For example, acquiring a one-sided cue response and releasing the fixed sender into mutual signaling under explicit `9:1` initial propensities takes four lines in Python:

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

Here, the receiver retains its exact learned propensities, clocks, and random generator state; the formerly fixed sender becomes plastic under a declared, inspectable prior; and `released.evaluate()` measures the exact frozen policy on a detached copy without touching training state. In a multi-phase TOML study (`schema_version = 3`), you can branch a frozen-receiver counterfactual and a zero-acquisition release control from the same declaration and verify every checkpoint hash afterward.

Two concrete controls from the bundled studies show why making these transitions and normalization choices explicit matters in practice:

- **Separating precursor history from release bias (`CUE`/`MAN` → `SIG`)**: When a released precursor converges faster or more stably than a fresh `SIG` pair, that gain could reflect either the partner's learned dispositions or the imposed `9:1` propensity prior placed on the newly plastic side. Including the `release-without-acquisition` arm—which runs a zero-budget precursor phase and applies the same `9:1` release rule—isolates what acquired precursor history actually contributes beyond the imposed bias.
- **Separating spatial spread from effective reinforcement rate (`GEN-APPROX`)**: On a twenty-state finite line with an unnormalized Gaussian kernel, widening the kernel simultaneously spreads credit to farther stimuli and increases the total reinforcement mass added per unit of earned payoff. Comparing unnormalized updates against `column_sum` normalization—which scales each source-context column so its weights sum to `1.0` per unit of earned payoff—prevents a shift in effective reinforcement rate from being misattributed to spatial spread alone.

---

## The library as a workbench for inquiry

`self-assembling-games` is built as a secondary instrument to make this mode of inquiry concrete, reproducible, and accessible to both human researchers and AI agents:

- **One unified workflow (`Model` $\to$ `Experiment` $\to$ `Run`)**: Python and TOML resolve to identical immutable declarations before any random draw occurs. Every run archives original inputs, resolved configurations, crash-safe checkpoints, hash-linked verification receipts, and replicate summaries.
- **Broad source-grounded coverage**: 41 encounter catalogue entries (34 executable, 58 profiles) spanning Barrett's chapters B1–B13 plus LaCroix, O'Connor, and conflict comparators; 28 finite-game entries (49 adaptive profiles) spanning Skyrms (2009), Barrett adapters, and haploid multilocus genetic assays; a situated private-board fixture (`ECG`); and 20 `toyLIFE` molecular presets mapped across all 51 catalogue cases.
- **Executable epistemic hygiene**: Open operational questions from the literature—`Q1–Q13` in [docs/sources.md](sources.md) and `SKQ1–SKQ6` in [docs/finite-dynamics.md](finite-dynamics.md)—are enforced as runtime gates; source-reproduction profiles cannot silently adopt unverified defaults, and demonstrations or deliberate variants carry their assumptions explicitly.
- **Honest measurements and clocks**: Cumulative training accuracy, bounded windows, and detached exact or sampled policy evaluations are reported separately. Native clocks (encounters, continuous evolutionary time, discrete generations, chemical updates) are never silently equated.

---

## Boundaries and open frontiers

Keeping the method honest means stating clearly what this framework does *not* yet settle:

- **Emergent signalhood without pre-assigned channels**: The situated colour-board fixture (`ecg.demo`) establishes private observations, synchronous movement, and restorable mid-encounter state with random and scripted controllers. Demonstrating acquired signalhood requires adding adaptive local controllers and causal sensitivity interventions on how partners use each other's actions.
- **Multicellular chemical organisation**: The optional `toyLIFE` adapter evolves one genome with a single shared protein pool per organism. Chemically realized sender–receiver conventions and modular composition require an explicit multi-compartment or multi-participant organisational model.
- **Thawed-component coadaptation**: Freezing and thawing modules is explicit, but thawing an imported module only causes it to learn when the enclosing interaction also routes feedback to its decisions—an explicit design choice for coadaptation studies.
- **Long book-horizon reproductions**: Historical benchmark profiles with million- to hundred-million-play horizons remain registered with their open protocol parameters rather than asserted as completed reproductions.

These boundaries are invitations. Whether you approach self-assembling games from philosophy of science, evolutionary biology, cognitive science, artificial life, or multi-agent learning—or work alongside an AI research agent—the goal is the same: to have a clean, inspectable place where hypotheses about how organized interactive capacities assemble can be stated plainly, tested cleanly, and compared without hidden assumptions.

---

## Where to go next

- [README](../README.md) — installation, quickstart, and documentation map
- [Architecture](architecture.md) — the four-component model, state vs. policy, and extension contracts
- [Catalogue](catalogue.md) — complete index of all 51 games across Barrett, Skyrms, extensions, multilocus, situated, and molecular families
- [Experiments & Phases](experiments.md) — TOML workflows, schema 3 lifecycle phases, and verification receipts
- [Source Register](sources.md) — chapter bibliographic anchors, antecedents, and named open questions (`Q1–Q13`)
- [Finite Dynamics](finite-dynamics.md) — Skyrms finite games, replicator and complete-plan comparators, and named questions (`SKQ1–SKQ6`)
