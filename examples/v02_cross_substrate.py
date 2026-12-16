"""v0.2 guided walkthrough: comparing signaling and coordination across substrates.

Holds simple two-state signaling/coordination tasks across distinct realisations
and adaptive dynamics, reporting each model on its own native clock:
  - Conditional urn reinforcement (`sk-sig.r1.demo`, clock: encounters)
  - Complete-plan reinforcement (`sk-sig.strategy-r1.demo`, clock: encounters)
  - Continuous replicator ODE (`sk-sig.evolution.demo`, clock: time; requires SciPy)
  - Multilocus deterministic haplotype recursion (`ml-coord.deterministic.demo`, clock: generations)

Native clocks (`encounters`, continuous `time`, discrete `generations`) have
distinct meanings and are reported separately rather than equated.

Run with:
    .venv/bin/python examples/v02_cross_substrate.py
"""

from __future__ import annotations

import importlib.util

from self_assembling_games import model


def run_cross_substrate_comparison(seed: int = 7) -> None:
    print("=== Cross-substrate signaling & coordination comparison ===")
    has_scipy = importlib.util.find_spec("scipy") is not None

    specs: list[tuple[str, str, int | float]] = [
        ("Conditional urns (R1)", "sk-sig.r1.demo", 300),
        ("Complete-plan urns (R1)", "sk-sig.strategy-r1.demo", 300),
        ("Continuous replicator ODE", "sk-sig.evolution.demo", 10.0),
        ("Multilocus deterministic", "ml-coord.deterministic.demo", 15),
    ]

    rows: list[tuple[str, str, str, str, float, float]] = []
    systems = []

    for label, preset, amount in specs:
        if preset == "sk-sig.evolution.demo" and not has_scipy:
            print(
                f"  [skipped] {label} ({preset}): install optional dependency "
                "`pip install -e '.[evolution]'` (SciPy) to run continuous ODE models."
            )
            continue
        spec = model(preset)
        system = spec.instantiate(seed=seed)
        start_p = system.evaluate()["success_probability"]
        system.advance(amount)
        end_p = system.evaluate()["success_probability"]
        pos_str = f"{system.position:g} {system.clock}"
        rows.append(
            (
                label,
                spec.to_dict()["realisation"]["provider"],
                spec.to_dict()["adaptation"]["provider"],
                pos_str,
                start_p,
                end_p,
            )
        )
        systems.append(system)

    print(
        "\n  Substrate                 | Realisation              | "
        "Position            | Start  | Final"
    )
    print(
        "  --------------------------+--------------------------+-"
        "--------------------+--------+-------"
    )
    for label, realisation, _adapt, pos_str, start_p, end_p in rows:
        print(
            f"  {label:<25s} | {realisation:<24s} | "
            f"{pos_str:<19s} | {start_p:6.4f} | {end_p:6.4f}"
        )

    print("\nDetailed System summaries (each on its native clock):")
    for system in systems:
        print()
        print(system.summary())


def main() -> None:
    run_cross_substrate_comparison()


if __name__ == "__main__":
    main()
