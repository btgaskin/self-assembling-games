"""v0.2 guided walkthrough: ritualization branching and modular component transfer.

Demonstrates:
  1. Acquiring a one-sided cue response (`cue.demo`), then using `System.branch()`
     to compare matched counterfactual interventions from the exact same checkpoint:
       - `release`: release the fixed sender with 9:1 initial propensities; both adapt
       - `acquired_side_frozen`: same release, but freeze the acquired receiver
       - `fixed_side_retained`: continue `cue.demo` without releasing the sender
     alongside fresh `sig.demo` controls.
  2. Training a binary `nand.demo` module, exporting an immutable frozen component
     artifact via `export_component()`, and installing it into `tr-log.demo` where
     only the new input translators learn while the imported tables remain frozen.

Run with:
    .venv/bin/python examples/v02_lifecycle_and_transfer.py
"""

from __future__ import annotations

from pathlib import Path
import tempfile

from self_assembling_games import export_component, model


def run_cue_release_counterfactuals(seed: int = 7) -> None:
    print("=== 1. Precursor ritualization & matched counterfactuals (CUE -> SIG) ===")
    acquired = model("cue.demo").instantiate(seed=seed).advance(150)
    pre_snapshot = acquired.snapshot()
    print("Acquired precursor checkpoint:")
    print(acquired.summary())

    sig = model("sig.demo")
    release_rule = {"kind": "release_fixed", "fixed_weight": 9, "other_weight": 1}

    branches = acquired.branch(
        {
            "release": lambda s: s.transition(sig, release_rule).advance(200),
            "acquired_side_frozen": lambda s: (
                s.transition(sig, release_rule)
                .set_trainable(["receiver"], False)
                .advance(200)
            ),
            "fixed_side_retained": lambda s: s.advance(200),
        }
    )

    # Branching never mutates the parent System or its RNG.
    assert acquired.snapshot() == pre_snapshot

    # Fresh signaling controls for comparison (matched online vs. total encounter budgets).
    fresh_online = sig.instantiate(seed=seed).advance(200)
    fresh_total = sig.instantiate(seed=seed).advance(350)

    print("\nCounterfactual arms (detached exact success_probability):")
    for name, outcome in branches.items():
        sys_obj = outcome["system"]
        ev = outcome["evaluation"]
        print(
            f"  {name:<22s} model={sys_obj.model.id:<8s} "
            f"pos={sys_obj.position:<4d} success={ev['success_probability']:.4f}"
        )
    for name, sys_obj in (("fresh_online (200)", fresh_online), ("fresh_total (350)", fresh_total)):
        ev = sys_obj.evaluate()
        print(
            f"  {name:<22s} model={sys_obj.model.id:<8s} "
            f"pos={sys_obj.position:<4d} success={ev['success_probability']:.4f}"
        )


def run_nand_export_and_transfer(seed: int = 2) -> None:
    print("\n=== 2. Learned NAND export -> TR-LOG modular reuse ===")
    nand = model("nand.demo").instantiate(seed=seed).advance(1500)
    print("Trained source component (single-seed illustration; use multi-seed studies for inference):")
    print(nand.summary())

    with tempfile.TemporaryDirectory() as tmp:
        artifact_path = export_component(nand, Path(tmp) / "nand_component.json")
        transfer_model = model(
            "tr-log.demo",
            interaction={
                "parameters": {
                    "template_mode": "artifact",
                    "templates": {"template": str(artifact_path)},
                }
            },
            source={
                "kind": "deliberate_variant",
                "assumptions": [
                    "Frozen stochastic NAND component exported from a learned nand.demo checkpoint."
                ],
            },
        )
        transfer = transfer_model.instantiate(seed=seed)

        before_frozen = {
            k: v
            for k, v in transfer.snapshot()["state"]["runtime"]["tables"].items()
            if v["frozen"]
        }
        start_eval = transfer.evaluate()
        transfer.advance(1000)
        end_eval = transfer.evaluate()
        after_frozen = {
            k: v
            for k, v in transfer.snapshot()["state"]["runtime"]["tables"].items()
            if v["frozen"]
        }

        assert before_frozen == after_frozen
        print(
            f"\nImported {len(before_frozen)} frozen NAND tables (verified unchanged after training)."
        )
        print(
            f"TR-LOG detached success: start={start_eval['success_probability']:.4f} "
            f"-> after 1000 encounters={end_eval['success_probability']:.4f}"
        )
        print(transfer.summary())


def main() -> None:
    run_cue_release_counterfactuals()
    run_nand_export_and_transfer()


if __name__ == "__main__":
    main()
