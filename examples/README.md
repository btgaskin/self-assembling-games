# Examples & Walkthroughs

All scripts can be executed from the repository root with an installed environment (for example `.venv/bin/python examples/<script>.py`).

## Start here: v0.2 Guided Walkthroughs

These self-contained scripts introduce the primary v0.2 public API (`Model`, `Experiment`, `Run`, `System`, `model`, `experiment`, `run`, `export_component`, `define_game`, `register_learning_rule`, `register_population_dynamic`) and write no files into the working tree:

| Script | What it demonstrates | Optional dependencies | Command |
|---|---|---|---|
| [v02_signaling_dispositions.py](v02_signaling_dispositions.py) | Resolving `sig.demo`, inspecting `System.trace(3)`, advancing and summarizing a `System`, checking snapshot/restore exactness, and contrasting `initial_weight` `1` vs. `100` directly on `sig.demo` from identical 50/50 starting policies (`present policy ≠ adaptive disposition`) | None | `.venv/bin/python examples/v02_signaling_dispositions.py` |
| [v02_common_interest_and_conflict.py](v02_common_interest_and_conflict.py) | Sweeping utility alignment from common interest to conflict (`SCOD` utility mixtures `lambda` `0.0` / `0.5` / `1.0`, `gm16.table1.r1` vs. `gm16.table1.evolution`, and `zbh13` costly signaling) with `run()` and `Run.compare()` | `evolution` (`SciPy`) for `gm16.table1.evolution` *(skipped gracefully if absent)* | `.venv/bin/python examples/v02_common_interest_and_conflict.py` |
| [v02_lifecycle_and_transfer.py](v02_lifecycle_and_transfer.py) | Precursor ritualization (`cue.demo` → `sig.demo` via `transition(..., release_fixed)`) with matched counterfactual branching (`System.branch()`), plus exporting a learned `nand.demo` component (`export_component()`) into `tr-log.demo` | None | `.venv/bin/python examples/v02_lifecycle_and_transfer.py` |
| [v02_cross_substrate.py](v02_cross_substrate.py) | Comparing signaling and coordination across conditional urns (`sk-sig.r1.demo`), complete-plan reinforcement (`sk-sig.strategy-r1.demo`), continuous replicator ODE (`sk-sig.evolution.demo`), and multilocus deterministic recursion (`ml-coord.deterministic.demo`), each on its own native clock | `evolution` (`SciPy`) for the replicator ODE row *(skipped gracefully if absent)* | `.venv/bin/python examples/v02_cross_substrate.py` |
| [v02_situated_ecg.py](v02_situated_ecg.py) | Driving `ecg.demo` through `model()` / `System` (`step_stage()`, `snapshot()`, `System.restore()`, `advance()`, `evaluate()`), plus a minimal generic tabular reinforcement `LocalController` and `LocalAdaptation` pair following [docs/situated-interactions.md](../docs/situated-interactions.md) | None | `.venv/bin/python examples/v02_situated_ecg.py` |
| [v02_custom_game_and_rule.py](v02_custom_game_and_rule.py) | Defining a custom 2-stage serial-composition relay game via `define_game()`, registering a custom conditional learning rule (`register_learning_rule()`) and continuous logit dynamic (`register_population_dynamic()`), inspecting `System.trace(3)`, and comparing convergence with `Run.compare()` | `evolution` (`SciPy`) for the continuous dynamic comparison *(skipped gracefully if absent)* | `.venv/bin/python examples/v02_custom_game_and_rule.py` |

## Low-Level Kernel & Bounded Study Drivers

These scripts exercise lower-level kernel objects (`ModelSpecification`, `Runtime`, `AdaptiveProfile`, `build`, `build_adaptive`, `situated` backend primitives) or serve as standalone bounded exploratory study drivers that archive JSON/JSONL protocols to an explicit `--output` path:

| Script | Focus & usage |
|---|---|
| [realised_dispositions.py](realised_dispositions.py) | Direct `Runtime` table mass contrast (`1` vs. `100`) and a custom `ASSOCIATION-ASSAY` finite game illustrating correlated vs. anticorrelated complete plans (`ModelSpecification`, `build`). |
| [situated_ecg.py](situated_ecg.py) | Low-level `situated.create_backend` / `restore_backend` mid-encounter checkpoint round-trip on scripted `ecg.demo` with `reward_trace`. |
| [multilocus_assays.py](multilocus_assays.py) | Direct `load_adaptive_profile` / `build` comparisons across `ml-coord`, `ml-compose`, and `ml-transfer` (recombination fractions, stage breakdowns, separable vs. coupled encodings). |
| [adaptive_dispositions_study.py](adaptive_dispositions_study.py) | Bounded multi-seed study driver comparing initial disposition mass (`0.1`, `1.0`, `10.0`) across conditional vs. role-matched and table-matched complete-plan `SK-SIG` learners (`--output <new-dir>`). |
| [inherited_accessibility_study.py](inherited_accessibility_study.py) | Bounded deterministic and finite Wright–Fisher (`--wright-fisher`) multilocus assay driver archiving protocol, per-generation trajectories, and summaries (`--output <path.json>`). |
