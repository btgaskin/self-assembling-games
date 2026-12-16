"""v0.2 guided walkthrough: common interest, divergent utilities, and costly signals.

Demonstrates `Experiment` / `experiment()` + `run()` + `Run.compare()` across:
  1. SCOD utility-mixture sweep from pure common interest (`lambda=0`) through
     partial alignment (`lambda=0.5`) to full conflict (`lambda=1`).
  2. Martínez & Godfrey-Smith (2016) Table 1 divergent-utility signaling under
     conditional R1 reinforcement (`gm16.table1.r1`) vs. two-population
     continuous replicator dynamics (`gm16.table1.evolution`, when SciPy is installed).
  3. Zollman, Bergstrom & Huttegger (2013) costly signaling comparators
     (`zbh13.separating.signed` and `zbh13.hybrid-equilibrium.signed`).

All temporary run archives are written inside a `TemporaryDirectory` so the
repository working tree stays untouched.

Run with:
    .venv/bin/python examples/v02_common_interest_and_conflict.py
"""

from __future__ import annotations

import importlib.util
import tempfile

from self_assembling_games import Experiment, model, run


def run_scod_conflict_sweep(tmp_root: str) -> None:
    print("=== 1. SCOD utility-mixture sweep (common interest -> conflict) ===")
    study = Experiment.from_dict(
        {
            "conditions": [
                {
                    "name": "scod_lambda_0.0",
                    "model": model("scod.conflict.lambda-0.r1").to_dict(),
                    "budget": 200,
                },
                {
                    "name": "scod_lambda_0.5",
                    "model": model("scod.conflict.lambda-0.5.r1").to_dict(),
                    "budget": 200,
                },
                {
                    "name": "scod_lambda_1.0",
                    "model": model("scod.conflict.lambda-1.r1").to_dict(),
                    "budget": 200,
                },
            ],
            "seeds": [0, 1, 2],
            "analysis": {
                "sample_interval": 200,
                "threshold": 0.35,
                "threshold_metric": "success_probability",
                "bootstrap_samples": 200,
                "bootstrap_seed": 0,
            },
        }
    )
    result = run(study, directory=f"{tmp_root}/scod")
    assert result.verify()["valid"]
    print(result.compare())


def run_gm16_and_zbh13(tmp_root: str) -> None:
    print("\n=== 2. Divergent utilities (GM16) & costly signaling (ZBH13) ===")
    has_scipy = importlib.util.find_spec("scipy") is not None

    conditions = [
        {
            "name": "gm16_table1_r1",
            "model": model("gm16.table1.r1").to_dict(),
            "budget": 300,
        },
        {
            "name": "zbh13_separating_signed",
            "model": model("zbh13.separating.signed").to_dict(),
            "budget": 300,
        },
        {
            "name": "zbh13_hybrid_signed",
            "model": model("zbh13.hybrid-equilibrium.signed").to_dict(),
            "budget": 300,
        },
    ]
    if has_scipy:
        conditions.insert(
            1,
            {
                "name": "gm16_table1_evolution",
                "model": model("gm16.table1.evolution").to_dict(),
                "budget": 5.0,
            },
        )
    else:
        print(
            "  [note] SciPy not installed; skipping gm16.table1.evolution "
            "(install `pip install -e '.[evolution]'` to include continuous ODEs)."
        )

    study = Experiment.from_dict(
        {
            "conditions": conditions,
            "seeds": [0, 1, 2],
            "analysis": {"bootstrap_samples": 200, "bootstrap_seed": 0},
        }
    )
    result = run(study, directory=f"{tmp_root}/conflict")
    assert result.verify()["valid"]
    print(result.compare())


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        run_scod_conflict_sweep(tmp)
        run_gm16_and_zbh13(tmp)


if __name__ == "__main__":
    main()
