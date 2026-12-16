"""v0.2 guided walkthrough: signaling lifecycle, live trace, and disposition mass.

Demonstrates:
  1. Resolving `sig.demo`, inspecting a detached 3-encounter `System.trace(3)`,
     advancing a bound `System`, reading `.summary()`, and checking snapshot/restore
     exactness.
  2. Holding the initial 50/50 encounter policy fixed while varying initial
     propensity mass (`initial_weight` = 1 vs. 100) directly on `sig.demo`,
     showing why present choice probabilities alone do not determine adaptive
     trajectories (`present policy != adaptive disposition`).

Run with:
    .venv/bin/python examples/v02_signaling_dispositions.py
"""

from __future__ import annotations

from self_assembling_games import System, model


def run_signaling_basics(seed: int = 7) -> None:
    print("=== 1. Signaling basics & live trace (sig.demo) ===")
    signalling = model("sig.demo")
    print(signalling.summary())

    system = signalling.instantiate(seed=seed)
    before = system.snapshot()
    print("\nDetached 3-encounter trace (leaves state & RNG untouched):")
    print(system.trace(3))
    assert system.snapshot() == before

    initial_eval = system.evaluate()
    print(f"\nBefore training: {system!r}")
    print(f"  detached success_probability = {initial_eval['success_probability']:.4f}")

    system.advance(200)
    print(f"\nAfter 200 encounters:\n{system.summary()}")

    # Snapshot and restore preserve full adaptive state and RNG exactness.
    saved = system.snapshot()
    resumed = System.restore(saved)
    system.advance(50)
    resumed.advance(50)
    assert resumed.snapshot() == system.snapshot()
    print(
        "  snapshot/restore check passed "
        f"(position={system.position}, success={system.evaluate()['success_probability']:.4f})"
    )


def compare_initial_propensity_mass(seed: int = 7) -> None:
    print(
        "\n=== 2. Present policy vs. adaptive disposition: initial_weight 1 vs. 100 (sig.demo) ==="
    )
    low_model = model("sig.demo", realisation={"parameters": {"initial_weight": 1.0}})
    high_model = model("sig.demo", realisation={"parameters": {"initial_weight": 100.0}})

    low = low_model.instantiate(seed=seed)
    high = high_model.instantiate(seed=seed)

    # Confirm both start from identical 50/50 encounter policies despite 100x different urn mass.
    low_mass = sum(low.inspect()["tables"]["sender/0"]["weights"])
    high_mass = sum(high.inspect()["tables"]["sender/0"]["weights"])
    print(
        f"Initial sender/0 mass: low={low_mass:.1f}, high={high_mass:.1f} "
        f"(both start at exact success={low.evaluate()['success_probability']:.4f} "
        f"vs {high.evaluate()['success_probability']:.4f})"
    )

    checkpoints = (0, 25, 100, 300)
    print("\n  encounters | low mass (w=1) | high mass (w=100)")
    print("  -----------+----------------+------------------")
    elapsed = 0
    for target in checkpoints:
        step = target - elapsed
        if step:
            low.advance(step)
            high.advance(step)
            elapsed = target
        low_p = low.evaluate()["success_probability"]
        high_p = high.evaluate()["success_probability"]
        print(f"  {target:>10d} | {low_p:>14.4f} | {high_p:>17.4f}")

    print("\nFinal summaries:")
    print(low.summary())
    print(high.summary())


def main() -> None:
    run_signaling_basics()
    compare_initial_propensity_mass()


if __name__ == "__main__":
    main()
