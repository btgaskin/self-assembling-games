# Reusable TOML Study Workspaces

Each tracked directory under `runs/` declares a reproducible schema 2 or schema 3 study configuration (`experiment.toml`, and where noted a longer `pilot.toml` proposal). Loading or resolving any declaration validates every parameter, seed, and source gate without constructing state or drawing random numbers:

```sh
sg resolve runs/signalling/experiment.toml --format text
sg run runs/signalling/experiment.toml --workspace signalling
sg verify runs/signalling/<timestamp> --format text
```

Running a study writes a new timestamped archive directory under `runs/<workspace>/<timestamp>-<id>/` containing the exact input TOML, canonical resolved configuration, per-trial checkpoints, detached evaluations, and integrity hashes. See [docs/experiments.md](../docs/experiments.md) for full archive semantics and resumption contracts.

## Workspace index

| Workspace | Schema | Research question & arms | Optional dependencies | Run command |
|---|---|---|---|---|
| [signalling](signalling/experiment.toml) | 2 | Symmetric vs. biased nature (`[0.8, 0.2]`) in 2×2 conditional signaling (`sig.demo`) | None | `sg run runs/signalling/experiment.toml --workspace signalling` |
| [assembly-lifecycle](assembly-lifecycle/README.md) (`cue-release`, `man-release`, `nand-transfer`, `nand-compose`) | 3 | Multi-phase precursor ritualization (`CUE`/`MAN` → `SIG` with `release_fixed` & frozen-side controls), learned `NAND` → `OR` transfer (`TR-LOG`), and 2-module `NAND` composition (`COMP-NAND`). Each sub-workspace has a bounded smoke tier (`experiment.toml`) and a 4-seed `pilot.toml`. | None | `sg run runs/assembly-lifecycle/cue-release/experiment.toml --workspace assembly-lifecycle/cue-release` *(same pattern for `man-release`, `nand-transfer`, `nand-compose`)* |
| [assembly-coadaptation](assembly-coadaptation/README.md) | 2 | How information access and relevance constraints shape hierarchical logical composition (`lacroix.logic.stipulated`, `role-free`, `observation-control`) | None | `sg run runs/assembly-coadaptation/experiment.toml --workspace assembly-coadaptation` |
| [assembly-generalization](assembly-generalization/README.md) | 2 | How cross-context reinforcement spread couples learning histories across binary `alpha` (`0`, `0.1`, `1`) and Gaussian widths (`0`, `0.5`, `2`) on `GEN-APPROX` | None | `sg run runs/assembly-generalization/experiment.toml --workspace assembly-generalization` |
| [assembly-conflict](assembly-conflict/README.md) | 2 | How divergent utilities and signaling costs alter coordination across Martínez–Godfrey-Smith Table 1 (`gm16.table1.*`), costly signaling equilibria (`zbh13.*`), and `SCOD` utility mixtures | `evolution` (`SciPy`) for the continuous replicator arms | `sg run runs/assembly-conflict/experiment.toml --workspace assembly-conflict` |
| [embodied](embodied/experiment.toml) | 2 | Situated discrete-time private-board coordination fixture comparing `ecg.demo` (random) and `ecg.scripted` controllers | None | `sg run runs/embodied/experiment.toml --workspace embodied` |
| [toylife-apparatus](toylife-apparatus/experiment.toml) | 2 | Sensitivity of chemical `toylife.boolean.nand` readout to declared vs. permuted output apparatus (`permutation = [1, 0]`) | `toylife` (`toyLIFE2`, Python 3.12–3.13) | `sg run runs/toylife-apparatus/experiment.toml --workspace toylife-apparatus` |
| [toylife-capacity](toylife-capacity/experiment.toml) | 2 | Two-gene vs. four-gene capacity comparison on `toylife.boolean.nand` | `toylife` (`toyLIFE2`, Python 3.12–3.13) | `sg run runs/toylife-capacity/experiment.toml --workspace toylife-capacity` |
| [toylife-experience](toylife-experience/experiment.toml) | 2 | Immediate vs. 8-update delay vs. between-phase chemistry reset on `toylife.delay` | `toylife` (`toyLIFE2`, Python 3.12–3.13) | `sg run runs/toylife-experience/experiment.toml --workspace toylife-experience` |
| [toylife-transfer](toylife-transfer/experiment.toml) | 2 | All-pairs vs. adjacent-pairs training with `held_out` split evaluation on `toylife.ordering` | `toylife` (`toyLIFE2`, Python 3.12–3.13) | `sg run runs/toylife-transfer/experiment.toml --workspace toylife-transfer` |

## Execution notes

- Most tracked `experiment.toml` files use bounded smoke budgets and small seed sets to verify end-to-end mechanics and illustrate declaration syntax. They are starting protocols rather than powered empirical campaigns; inspect each workspace's `README.md` and `docs/assembly-extension.md` before drawing comparative inferences.
- Install optional dependencies as needed: `pip install -e '.[evolution]'` for SciPy continuous ODE models, and see [docs/toylife.md](../docs/toylife.md) for `toyLIFE2` chemical realisations.
