# Catalogue of games and assembly mechanisms

This catalogue indexes all **51 registered game models** across Barrett's thirteen chapters, adjacent literature extensions, Skyrms' multi-sender/receiver finite games, constructed multilocus assays, and the situated colour-board fixture.

## The 7-rung Core Spine

If you are navigating the library for the first time, these seven anchor rungs span the recursive assembly ladder and cross-realisation comparisons:

| Rung | Focus | Anchor games & presets |
|---|---|---|
| **1. Signaling & Conflict** | Conventions under common interest, divergent utilities, and signal costs | `SIG`, `sk-sig.*`, `gm16.table1.*`, `zbh13.*` |
| **2. Precursors & Ritualization** | One-sided habits released into mutual signaling | `CUE`, `MAN` → `SIG` (`cue.demo`, `man.demo`) |
| **3. Salience & Compositionality** | Jointly learning attention, activation, and compositional meaning | `SCOD`, `HIER`, `ATT-R` |
| **4. Template Transfer** | Reusing frozen ordering and logic modules on fresh domains | `ORD` → `TR-ORD` / `TR-PART`, `NAND` → `TR-LOG` |
| **5. Modular Composition / Polymerization** | Routing and chaining functional modules into larger circuits | `COMP-NAND` + `define_game` serial-chaining recipe ([Extending](extending.md)) |
| **6. Discourse & Epistemic Networks** | Turn-taking questions, replies, and consultation networks | `ASK`, `DIAL`, `INQ` |
| **7. Plasticity, Inheritance & Situated Worlds** | Signal invention, shifting payoffs, haploid genetics, and embodied boards | `INV`, `CHANGE`, `ML-*`, `ECG` |

The complete 51-game reference tables follow below.

In the Barrett chapter table below:
- **Executable** indicates a runnable encounter model and registered demonstration/variant profiles exist.
- **Clarify** marks an executable or catalogued model with named open source questions (`Q1–Q13` in [sources.md](sources.md)) whose operational choices are stated explicitly in demonstrations while canonical reproductions remain gated.
- **Analysis** marks a policy-analysis tool (`KIND` via `conventional_kinds`) operating on learned game states.
- **Proposal / Later dynamics** retains qualitative or non-urn mechanisms from the book so their place in the framework remains visible.

Use `sg catalogue --summary` (or filter with `--family` and `--kind`) for the machine-readable inventory.

## Chapter map

| Chapter | Role in the framework | Specification |
|---|---|---|
| B1 — Self-Assembly and Games | Decisions, adaptive dispositions, explanatory aim | [Introduction](introduction.md), [Architecture](architecture.md) |
| B2 — Learning to Signal | Core learner; simple signaling; pooling; alternative dynamics | [Signaling](games/signaling.md), [Learning rules](learning-rules.md) |
| B3 — Generalized Signaling Games | Coding, NAND, hierarchical expression and control | [Signaling](games/signaling.md) |
| B4 — Assembling Games from Decisions | Ritualization, cue reading, sensory manipulation | [Transfer](games/transfer.md) |
| B5 — Rule Following and Template Transfer | Ordering, analogy, incomplete training, logical transfer | [Transfer](games/transfer.md) |
| B6 — Modular Composition and the Evolution of Salience | Chains, source selection, self-assembling coding | [Transfer](games/transfer.md), [Finite dynamics](finite-dynamics.md) |
| B7 — The Self-Assembly of Computation | Composed NAND; arithmetic and comparison | [Computation](games/computation-discourse.md) |
| B8 — Learning to Take Turns | Questions, dialogue, learned timing | [Discourse](games/computation-discourse.md) |
| B9 — The Evolution of Networks | Partner choice, strategies, subscriptions and bargaining | [Networks](games/networks-inquiry.md) |
| B10 — The Self-Assembly of Inquiry | Empirical and social source choice | [Inquiry](games/networks-inquiry.md) |
| B11 — The Ways of Learning | Punishment, phases, reference points, invention, hybrids | [Learning rules](learning-rules.md), [Adaptive learning](games/adaptive-learning.md) |
| B12 — Learning How to Learn | Bandits, meta-learning, generalization, attention | [Adaptive learning](games/adaptive-learning.md) |
| B13 — Self-Assembling Games and Explanation | Interpretive synthesis and how-possible explanations | [Introduction](introduction.md), [Sources](sources.md) |

## Barrett encounter models (39 entries; 32 executable)

| ID | Model or mechanism | Adaptive choices | Learning | Status |
|---|---|---|---|---|
| SIG | Lewis–Skyrms `n×n×n`; general `i×j×k`; biased nature; conflict & cost comparators | Signals and acts | R1, R2, SIGNED, R3, R6, WSLR, STRATEGY_WSLR, BOUNDED, DISCOUNT | Executable |
| COD | Four-state coding | Two signals, joint act | R1/R2/SIGNED/R3/BOUNDED/DISCOUNT | Executable |
| NAND | Binary truth-function game | Two signals, truth act | R1/R2/SIGNED/R3/BOUNDED/DISCOUNT | Executable |
| HIER | Hierarchical composition | Activation, signals, interpretation, act | Signed reward, floor one | Executable |
| CUE | Cue reading | Receiver response | R1; fixed sender | Executable precursor |
| MAN | Sensory manipulation | Sender behavior | R1; fixed receiver | Executable precursor |
| ORD | Seven-stimulus ordering | Invented signals and relation | R5 | Executable (clarify Q3 first-failure rows) |
| TR-ORD | New ordering via old template | Old input selection | R2; frozen template | Executable |
| TR-PART | Adjacent-only transfer training | Old input selection | R2 then held-out evaluation | Executable (clarify Q11 pair sampler) |
| TR-LOG | NAND/OR template transfer | Old truth-input selection | R1; frozen template | Executable (Q5 broader closure open) |
| KIND | Conventional concepts/kinds | Analysis of learned partitions | Existing game learner | Analysis (`conventional_kinds`) |
| POLY | Polymerization of interactions | Candidate connections | Task-dependent | Proposal (Q10) |
| SCOD | Self-assembling coding (plus utility-mixture conflict comparators) | Signals, attention, act | R1/SIGNED | Executable |
| COMP-NAND | One- and two-selector computational composition | Module input source | R1; frozen modules | Executable |
| ADD | Small-cardinal addition | Invented signals, sum act | R5 | Executable (clarify Q3) |
| ADD-COMP | Addition–comparison composition | Translation into old comparison | R2; frozen modules | Executable (clarify Q4 ties/pretraining) |
| ASK | Slab/block question | Start/continue/act, answer | R1/SIGNED, exchange cost | Executable (clarify Q1 repeated-question costs) |
| DIAL | Four-material dialogue | Questions, replies, action | R1/R2 | Executable finite variant |
| DIAL-restricted | Two-answer dialogue | Same, two answers | R1 | Executable finite variant |
| DIAL-costly | Costly unlimited dialogue | Continue/stop | Cost-adjusted feedback | Executable (clarify Q1 history and negative returns) |
| VIS | Visiting networks | Host | Payoff reinforcement | Executable |
| STAG | Fixed stag/hare visiting | Host | Reciprocal reinforcement | Executable (imitation extension clarify Q10) |
| FFSR | Signaling/partner coevolution | Host and complete strategy | Expected payoff + exploration | Executable (clarify Q6 forgetting/error) |
| SUB | Information subscriptions | Link set | Source-dependent | Catalogued (Q10; best-response comparator) |
| DISC | Bargaining and discrimination | Partners and bargaining strategy | Best response | Catalogued later dynamics (Q10) |
| INQ | Epistemic-network inquiry | Nature, self, other agent | R1 on true belief | Executable |
| BOX | Fixed/random reward boxes | Box | R1; WSLS comparator | Executable |
| CHANGE | Sequentially changing coding payoff | Signal partitions/interpretation | Bounded/discounted reinforcement | Executable (clarify Q7 bounding rule) |
| INV | Signal invention/forgetting | Signal, new type, act | R5 plus forgetting | Executable (forgetting clarify Q3) |
| HYB | WSLRwR signaling | Current assignments on failure | R6 | Executable |
| BAND | Reinforced bandits | Machine | R1/R4 weighted by payoff | Executable (distribution supplied per experiment) |
| META-RULE | Learning-rule selection | Inner learner | R7 | Executable (clarify Q9 trial profile) |
| META-ORACLE | Adviser selection | Oracle | R7 (R1/R4) | Executable (clarify Q9 answer process) |
| MH | Monty Hall | Stay/switch | R1 | Executable (clarify Q13 host protocol) |
| GEN | Generalization | Similar circumstances/options | Spread reinforcement | Catalogued (Q10; see `GEN-APPROX` below) |
| SET | Learning sets and self-tuning | Rule strength/salience | Adaptive learning schedule | Proposal/cited clarification (Q7) |
| ATT-R | Receiver attention | Signal, feature, act | R1 | Executable (clarify Q8 distractor law) |
| ATT-B | Both agents learn attention | Source/feature, signal, act | R1 | Executable (clarify Q8 table sharing/distractors) |
| RIT | Ritualization of learning | Saliences and adaptive dispositions | Primitive dynamics unspecified | Proposal (Q10) |

## Adjacent literature encounter extensions (2 entries; executable)

| ID | Model or mechanism | Source | Presets | Specification |
|---|---|---|---|---|
| LC-LOG | Contextual logical composition with stipulated or acquired sender roles | LaCroix (2022), [doi:10.1093/bjps/axz049](https://doi.org/10.1093/bjps/axz049) | `lacroix.logic.stipulated`, `lacroix.logic.role-free`, `lacroix.logic.observation-control` | [LaCroix](games/lacroix.md), [Assembly extension](assembly-extension.md) |
| GEN-APPROX | Binary and finite-line Gaussian cross-context reinforcement generalization | O'Connor (2017), [doi:10.1093/bjps/axv038](https://doi.org/10.1093/bjps/axv038) | `oconnor.generalization.binary`, `oconnor.generalization.gaussian` | [Assembly extension](assembly-extension.md) |

Conflict comparators (Martínez & Godfrey-Smith, 2016; Zollman, Bergstrom, & Huttegger, 2013; and SCOD utility mixtures) run on the `SIG` and `SCOD` encounter kernels with explicit separate `owner_payoffs`, `feedback_payoffs`, and `sender_signal_costs`.

## Skyrms (2009) finite games (6 entries; executable)

All six games support continuous-time replicator dynamics (`replicator.continuous`), birth-mutation replicator dynamics (`replicator_mutator.birth_uniform`), conditional reinforcement (`reinforcement.conditional.R1`), and complete-plan reinforcement (`reinforcement.strategy.R1`). See [Finite dynamics](finite-dynamics.md).

| ID | Game | Roles | Source status |
|---|---|---|---|
| SK-SIG | Sender–receiver signaling (`n×m×k`, plus paper sending/listening/state-specific cost cases) | `sender`, `receiver` | Paper-defined game; cost interpretation explicit (`SKQ2`) |
| SK-COMP | Complementary information (two partial observers, four states) | `A`, `B`, `receiver` | Paper-defined game |
| SK-VOTE | Three-sender voting with observation error (majority benchmark `0.972`) | `A`, `B`, `C`, `receiver` | Paper-defined game |
| SK-TEAM | One sender coordinating two receivers | `sender`, `R1`, `R2` | Paper-defined game |
| SK-CHAIN | Serial relay with sender, translator, and receiver | `sender`, `translator`, `receiver` | Paper-defined game |
| SK-DIALOGUE | Two-participant query/reply interaction | `observer`, `decider` | Reply information-set binding explicit (`SKQ4`) |

Nineteen Barrett games also expose finite-game adapters (`barrett.*` profiles) for cross-method comparisons.

## Constructed multilocus genetic assays (3 entries; executable)

All three assays support deterministic haplotype recursions (`haplotype.deterministic`) and finite haploid Wright–Fisher sampling (`wright_fisher.haploid`) with explicit genotype-to-plan expression, recombination, and locus mutation. See [Multilocus methods](multilocus.md).

| ID | Assay | Individual bindings | Source status |
|---|---|---|---|
| ML-COORD | Intracellular two-code coordination | Shared `cell` binding (`sender`, `receiver`) | Explicit constructed assay |
| ML-TRANSFER | Fixed NAND template with two inherited input adapters | Shared `cell` binding (`adapter1`, `adapter2`) | Explicit constructed assay |
| ML-COMPOSE | Three preformed interface variants with parity compatibility | Shared `cell` binding across interface slots | Explicit constructed assay |

## Situated constructed variants (1 entry; executable)

| ID | Preset | Interaction | Source status |
|---|---|---|---|
| ECG | `ecg.demo`, `ecg.scripted` | Two private colour boards; synchronous ordinary movement and finish actions | Constructed discrete-time variant inspired by Scott-Phillips, Kirby and Ritchie (2009), [doi:10.1016/j.cognition.2009.08.009](https://doi.org/10.1016/j.cognition.2009.08.009) |

The [situated interaction guide](situated-interactions.md) defines board sampling, private observations, termination and truncation, local controller state, and exact checkpoint continuation.
