"""The CLI resolves the same Model, Experiment and System objects as Python."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


EXTENSION_IDS = frozenset({"LC-LOG", "GEN-APPROX"})
_V02_COMMANDS = frozenset(
    {
        "catalogue",
        "sources",
        "schema",
        "describe",
        "resolve",
        "init",
        "run",
        "status",
        "verify",
        "evaluate",
        "resume",
    }
)


def _legacy(argv: list[str]) -> bool:
    """Keep existing numerical-kernel command forms readable during migration."""
    idx = 0
    while idx < len(argv):
        token = argv[idx]
        if token == "--format":
            idx += 2
            continue
        if token.startswith("--format="):
            idx += 1
            continue
        break
    command = argv[idx] if idx < len(argv) else ""
    rest = argv[idx + 1 :]
    if command in _V02_COMMANDS and any(flag in rest for flag in ("-h", "--help")):
        return False
    if command in {"list", "methods", "inspect", "ensemble", "benchmark", "replay"}:
        return True
    if command in {"run", "resume"} and any(
        flag in rest
        for flag in (
            "--plays",
            "--time",
            "--generations",
            "--trace",
            "--checkpoint-every",
        )
    ):
        return True
    if command == "run" and "--output" in rest:
        return True
    if command == "describe" and "--resolved" in rest:
        return True
    if command in {"resume", "evaluate"}:
        positional = None
        j = 0
        while j < len(rest):
            token = rest[j]
            if token in {"--format", "--additional-budget"}:
                j += 2
                continue
            if token.startswith(("--format=", "--additional-budget=")):
                j += 1
                continue
            if token.startswith("-"):
                j += 1
                continue
            positional = token
            break
        if positional is not None:
            path = Path(positional)
            return not (path / "manifest.json").is_file() and not (
                path.is_file() and path.suffix == ".toml"
            )
    return False


def _subject(value: str):
    from .config import load
    from .domain import model

    path = Path(value)
    return load(path) if path.is_file() else model(value)


def _describe_game(identifier: str) -> dict | None:
    """Return a registered game catalogue entry matching ``identifier``, if any."""
    from .finite_profiles import finite_catalogue
    from .registry import catalogue
    from .situated import situated_catalogue

    for entries in (catalogue(), finite_catalogue(), situated_catalogue()):
        for entry in entries:
            if entry.get("id") == identifier:
                return entry
    return None


def _schemas() -> dict:
    """Machine-readable structural schemas for v0.2 models and experiments."""
    return {
        "model": {
            "schema_version": 2,
            "kind": "model",
            "compact_fields": ["schema_version", "kind", "preset", "model", "overrides"],
            "resolved_fields": [
                "schema_version",
                "kind",
                "id",
                "runtime",
                "interaction",
                "organisation",
                "realisation",
                "adaptation",
                "source",
                "execution",
                "resources",
                "capabilities",
            ],
            "runtimes": ["builtin", "situated", "self_assembling_games.toylife"],
            "clocks": ["encounters", "generations", "time"],
            "source_kinds": [
                "demonstration",
                "deliberate_variant",
                "book_literal",
                "source_resolved",
                "paper_game",
                "constructed_variant",
            ],
            "source_fields": [
                "kind",
                "identifiers",
                "assumptions",
                "questions",
                "references",
                "contract",
            ],
        },
        "experiment": {
            "schema_version": 2,
            "kind": "experiment",
            "compact_fields": [
                "schema_version",
                "kind",
                "preset",
                "model",
                "overrides",
                "seeds",
                "budget",
                "workers",
                "protocol",
                "conditions",
                "analysis",
            ],
            "condition_fields": ["name", "preset", "model", "overrides", "budget", "protocol"],
            "analysis_fields": [
                "evaluation",
                "sample_interval",
                "bootstrap_samples",
                "bootstrap_seed",
                "confidence",
                "threshold",
                "threshold_metric",
            ],
        },
        "phase": {
            "schema_version": 3,
            "kind": "experiment",
            "compact_fields": [
                "schema_version",
                "kind",
                "preset",
                "model",
                "overrides",
                "seeds",
                "budget",
                "workers",
                "protocol",
                "analysis",
                "phases",
                "conditions",
            ],
            "phase_fields": [
                "id",
                "preset",
                "model",
                "overrides",
                "budget",
                "start",
                "interventions",
                "protocol",
                "analysis",
            ],
            "condition_fields": [
                "name",
                "phases",
                "preset",
                "model",
                "overrides",
                "budget",
                "protocol",
                "analysis",
            ],
            "start_kinds": {
                "fresh": ["kind"],
                "carry": ["kind", "phase", "transition"],
                "compose": ["kind", "bindings"],
            },
            "compose_binding_fields": ["phase", "export"],
            "carry_transitions": {
                "identity": ["kind"],
                "release_fixed": ["kind", "fixed_weight", "other_weight"],
            },
            "interventions": {
                "trainability": ["kind", "modules", "enabled"],
            },
        },
    }


def _catalogue_payload(summary: bool, kind: str, family: str):
    from .registry import catalogue, profiles
    from .finite_profiles import adaptive_profiles, finite_catalogue
    from .situated import ECG_MODEL, situated_catalogue
    from .toylife import (
        presets as molecular_presets,
        coverage as molecular_coverage,
    )

    encounter_games = catalogue()
    finite_barrett_ids = {g["id"] for g in finite_catalogue("barrett")}
    skyrms_games = finite_catalogue("skyrms")
    constructed_games = finite_catalogue("constructed")
    situated_games = situated_catalogue()

    encounter_presets = profiles()
    all_adaptive = adaptive_profiles()
    barrett_adaptive = [
        p
        for p in all_adaptive
        if not p["model"].startswith(("SK-", "ML-"))
        and p["model"] not in EXTENSION_IDS
    ]
    skyrms_presets = [p for p in all_adaptive if p["model"].startswith("SK-")]
    constructed_presets = [p for p in all_adaptive if p["model"].startswith("ML-")]
    situated_presets = [
        {"id": ECG_MODEL["id"], "model": "ECG", "runtime": "situated"},
        {"id": "ecg.scripted", "model": "ECG", "runtime": "situated"},
    ]
    toylife_presets = molecular_presets()

    if family == "barrett":
        games = [g for g in encounter_games if g["id"] not in EXTENSION_IDS]
        preset_rows = [
            p for p in encounter_presets if p["model"] not in EXTENSION_IDS
        ] + barrett_adaptive
    elif family == "extensions":
        games = [g for g in encounter_games if g["id"] in EXTENSION_IDS]
        preset_rows = [p for p in encounter_presets if p["model"] in EXTENSION_IDS]
    elif family == "skyrms":
        games = skyrms_games
        preset_rows = skyrms_presets
    elif family == "constructed":
        games = constructed_games
        preset_rows = constructed_presets
    elif family == "situated":
        games = situated_games
        preset_rows = situated_presets
    elif family == "toylife":
        games = []
        preset_rows = toylife_presets
    else:
        games = encounter_games + finite_catalogue() + situated_games
        preset_rows = (
            encounter_presets
            + all_adaptive
            + situated_presets
            + toylife_presets
        )

    coverage_rows = molecular_coverage()
    if family != "all" and family != "toylife":
        game_ids = {g["id"] for g in games}
        coverage_rows = [row for row in coverage_rows if row["id"] in game_ids]

    if summary:
        seen_ids: set[str] = set()
        summarized_games = []
        for g in games:
            game_id = g["id"]
            if game_id in seen_ids:
                continue
            seen_ids.add(game_id)
            game_family = (
                "extensions"
                if game_id in EXTENSION_IDS
                else "situated"
                if game_id == "ECG"
                else g.get("family", "barrett")
            )
            summarized_games.append(
                {
                    "id": game_id,
                    "name": g.get("name"),
                    "family": game_family,
                    "implemented": g.get("implemented", True),
                    **({"support": g["support"]} if "support" in g else {}),
                    **(
                        {"finite_adapter": True}
                        if game_id in finite_barrett_ids
                        else {}
                    ),
                }
            )
        games = summarized_games
        preset_rows = [
            {
                "id": p["id"],
                **({"model": p["model"]} if "model" in p else {}),
                **(
                    {"runtime": p["runtime"]}
                    if "runtime" in p
                    else {"runtime": "builtin"}
                ),
                **({"method": p["method"]} if "method" in p else {}),
                **({"kind": p["kind"]} if "kind" in p else {}),
            }
            for p in preset_rows
        ]
        coverage_rows = [
            {"id": c["id"], "support": c["support"], "tasks": c["tasks"]}
            for c in coverage_rows
        ]

    if kind == "games":
        return games
    if kind == "presets":
        return preset_rows
    if kind == "coverage":
        return coverage_rows
    return {
        "games": games,
        "presets": preset_rows,
        "molecular_coverage": coverage_rows,
    }


def _format_games_text(rows: list[dict]) -> list[str]:
    lines = [f"Games ({len(rows)}):"]
    for row in rows:
        game_id = str(row.get("id", "?"))
        family = str(row.get("family", "barrett"))
        status = "implemented" if row.get("implemented", True) else "proposal"
        name = str(row.get("name", ""))
        lines.append(f"  {game_id:<16} {family:<12} {status:<12} {name}")
    return lines


def _format_presets_text(rows: list[dict]) -> list[str]:
    lines = [f"Presets ({len(rows)}):"]
    for row in rows:
        preset_id = str(row.get("id", "?"))
        model_id = str(row.get("model", "-"))
        runtime = str(row.get("runtime", "builtin"))
        if runtime == "self_assembling_games.toylife":
            runtime = "toylife"
        extra = [
            str(row[key])
            for key in ("method", "kind")
            if key in row and row[key] is not None
        ]
        suffix = f" ({', '.join(extra)})" if extra else ""
        lines.append(f"  {preset_id:<44} {model_id:<14} {runtime:<9}{suffix}")
    return lines


def _format_coverage_text(rows: list[dict]) -> list[str]:
    lines = [f"Molecular coverage ({len(rows)}):"]
    for row in rows:
        game_id = str(row.get("id", "?"))
        support = str(row.get("support", "?"))
        tasks = ", ".join(row.get("tasks", [])) or "-"
        lines.append(f"  {game_id:<16} {support:<18} {tasks}")
    return lines


def _format_experiment_text(data: dict) -> str:
    schema = data.get("schema_version", 2)
    conditions = data.get("conditions", [])
    seeds = data.get("seeds", [])
    lines = [
        (
            f"Experiment (schema {schema}): {len(conditions)} condition(s), "
            f"{len(seeds)} seed(s), workers={data.get('workers', 1)}"
        ),
        f"  Seeds: {', '.join(str(s) for s in seeds)}",
        "  Conditions:",
    ]
    for cond in conditions:
        if "phases" in cond:
            phase_parts = [
                f"{p['id']}={p['model']['id']}:{p['budget']}[{p['start']['kind']}]"
                for p in cond["phases"]
            ]
            lines.append(f"    - {cond['name']}: " + " -> ".join(phase_parts))
        else:
            m = cond["model"]
            clock = m["execution"]["clock"]
            lines.append(
                f"    - {cond['name']}: {m['id']} (clock={clock}, budget={cond['budget']})"
            )
    return "\n".join(lines)


def _format_game_entry_text(entry: dict) -> str:
    lines = [f"Game: {entry.get('id', '?')} — {entry.get('name', '')}"]
    family = entry.get("family", "barrett")
    implemented = entry.get("implemented", True)
    lines.append(f"  Family:     {family} (implemented={implemented})")
    for label, key in (
        ("Choices", "adaptive_choices"),
        ("Learning", "source_learning"),
        ("Status", "mechanism_status"),
        ("Profile", "profile"),
    ):
        if entry.get(key):
            lines.append(f"  {label + ':':<11} {entry[key]}")
    if entry.get("modules"):
        modules = entry["modules"]
        mod_names = ", ".join(sorted(modules)) if isinstance(modules, dict) else str(modules)
        lines.append(f"  Modules:    {mod_names}")
    if entry.get("source_questions"):
        lines.append("  Questions:  " + ", ".join(entry["source_questions"]))
    return "\n".join(lines)


def _format_status_text(result: dict) -> str:
    schema = result.get("schema_version", "?")
    overall = result.get("status", "?")
    trials = result.get("trials", [])
    header = (
        f"Run: {result['path']} (schema {schema}, status={overall})"
        if "path" in result
        else f"Run status: {overall} (schema {schema})"
    )
    counts: dict[str, int] = {}
    for trial in trials:
        st = trial.get("status", "unknown")
        counts[st] = counts.get(st, 0) + 1
    breakdown = ", ".join(f"{c} {s}" for s, c in sorted(counts.items()))
    lines = [
        header,
        f"  Trials: {len(trials)} total" + (f" ({breakdown})" if breakdown else ""),
    ]
    for trial in trials:
        if "phases" in trial:
            phase_summary = ", ".join(
                f"{p['id']}:{p.get('phase_position', p.get('position', 0))}/{p.get('budget', '?')}({p.get('status', '?')})"
                for p in trial["phases"]
            )
            lines.append(
                f"    - {trial['condition']} [seed={trial['seed']}]: "
                f"{trial.get('status', '?')} [{phase_summary}]"
            )
        else:
            lines.append(
                f"    - {trial['condition']} [seed={trial['seed']}]: "
                f"{trial.get('status', '?')} "
                f"(position={trial.get('position', 0)}/{trial.get('budget', '?')})"
            )
    return "\n".join(lines)


def _format_evaluate_text(result: dict) -> str:
    from .system import format_evaluation_line

    lines = [f"Evaluation: {result.get('path', '?')}"]
    trials = result.get("trials", [])
    if not trials:
        lines.append("  (no evaluated checkpoints)")
        return "\n".join(lines)
    for trial in trials:
        cond, seed = trial.get("condition", "?"), trial.get("seed", "?")
        if "phases" in trial:
            for phase in trial["phases"]:
                summary = format_evaluation_line(phase.get("evaluation", {}))
                lines.append(
                    f"  - {cond} [seed={seed}] / {phase['id']} (pos={phase.get('position', '?')}): {summary}"
                )
        else:
            summary = format_evaluation_line(trial.get("evaluation", {}))
            lines.append(f"  - {cond} [seed={seed}]: {summary}")
    return "\n".join(lines)


def _format_text(command: str, result, args) -> str:
    from .domain import format_model_summary

    if command == "catalogue":
        if isinstance(result, list):
            if args.kind == "games":
                return "\n".join(_format_games_text(result))
            if args.kind == "presets":
                return "\n".join(_format_presets_text(result))
            return "\n".join(_format_coverage_text(result))
        sections = [
            "\n".join(_format_games_text(result.get("games", []))),
            "\n".join(_format_presets_text(result.get("presets", []))),
            "\n".join(_format_coverage_text(result.get("molecular_coverage", []))),
        ]
        return "\n\n".join(sections)
    if command in {"describe", "resolve"} and isinstance(result, dict):
        if result.get("kind") == "model":
            return format_model_summary(result)
        if result.get("kind") == "experiment":
            return _format_experiment_text(result)
        return _format_game_entry_text(result)
    if command == "verify" and isinstance(result, dict):
        status = "VALID" if result.get("valid") else "INVALID"
        lines = [f"{status}: {result.get('path', '?')}"]
        for err in result.get("errors", []):
            lines.append(f"  - {err}")
        return "\n".join(lines)
    if command in {"status", "run", "resume"} and isinstance(result, dict):
        return _format_status_text(result)
    if command == "evaluate" and isinstance(result, dict):
        return _format_evaluate_text(result)
    if command == "sources" and isinstance(result, list):
        lines = [f"Sources ({len(result)}):"]
        for entry in result:
            sid = entry.get("id", "?")
            title = entry.get("title") or entry.get("citation") or entry.get("work", "")
            locator = entry.get("doi") or entry.get("url") or entry.get("pages", "")
            suffix = f" ({locator})" if locator else ""
            lines.append(f"  [{sid}] {title}{suffix}")
        return "\n".join(lines)
    if command == "init" and isinstance(result, dict):
        return (
            f"Workspace:     {result.get('workspace', '?')}\n"
            f"Configuration: {result.get('configuration', '?')}"
        )
    if command == "schema" and isinstance(result, dict):
        lines = []
        for key, value in result.items():
            if isinstance(value, dict):
                lines.append(f"[{key}]")
                for subk, subv in value.items():
                    lines.append(f"  {subk}: {subv}")
            else:
                lines.append(f"{key}: {value}")
        return "\n".join(lines)
    return json.dumps(result, indent=2, allow_nan=False)


def _emit(command: str, result, args) -> None:
    if args.format == "text":
        print(_format_text(command, result, args))
    else:
        print(json.dumps(result, indent=2, allow_nan=False))


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if _legacy(argv):
        from ._legacy_cli import main as legacy_main

        return legacy_main(argv)
    from . import __version__

    parser = argparse.ArgumentParser(
        prog="sg",
        description="Resolve, run and archive self-assembling games",
        epilog=(
            "Legacy v0.1 kernel commands (list, methods, inspect, ensemble, "
            "benchmark, replay) also remain supported."
        ),
    )
    parser.add_argument(
        "-V",
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    parser.add_argument(
        "--format",
        choices=["json", "text"],
        default="json",
        help="Output format (default: json)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def _add_format(cmd):
        cmd.add_argument(
            "--format",
            choices=["json", "text"],
            default=argparse.SUPPRESS,
            help="Output format (default: json)",
        )
        return cmd

    cat_cmd = _add_format(
        sub.add_parser(
            "catalogue",
            help="List source-grounded built-in, situated and molecular entries",
        )
    )
    cat_cmd.add_argument(
        "--summary",
        action="store_true",
        help="Emit compact metadata without full parameter tables",
    )
    cat_cmd.add_argument(
        "--kind",
        choices=["all", "games", "presets", "coverage"],
        default="all",
        help="Return only games, presets, molecular coverage, or all",
    )
    cat_cmd.add_argument(
        "--family",
        choices=[
            "all",
            "barrett",
            "extensions",
            "skyrms",
            "constructed",
            "situated",
            "toylife",
        ],
        default="all",
        help="Filter catalogue output to one source or runtime family",
    )
    _add_format(sub.add_parser("sources", help="List cited sources and protocol locators"))
    schema_cmd = _add_format(
        sub.add_parser(
            "schema",
            help="Print machine-readable schemas for model and experiment declarations",
        )
    )
    schema_cmd.add_argument(
        "target",
        nargs="?",
        choices=["all", "model", "experiment", "phase"],
        default="all",
    )
    describe_cmd = _add_format(
        sub.add_parser(
            "describe", help="Inspect a game ID, preset, or TOML declaration"
        )
    )
    describe_cmd.add_argument(
        "subject", help="Game ID, preset identifier, or TOML path"
    )
    resolve_cmd = _add_format(
        sub.add_parser(
            "resolve", help="Resolve a preset or TOML declaration into canonical JSON"
        )
    )
    resolve_cmd.add_argument("subject", help="Preset identifier or TOML path")
    init = _add_format(
        sub.add_parser(
            "init", help="Create workspace directories and an editable experiment TOML"
        )
    )
    init.add_argument("directory", nargs="?", default=".")
    init.add_argument("--model", default="sig.demo")
    init.add_argument("--budget", type=int, default=100)
    running = _add_format(
        sub.add_parser(
            "run", help="Run a model or TOML study in a new timestamped directory"
        )
    )
    running.add_argument("subject")
    running.add_argument("--directory", default="runs")
    running.add_argument("--workspace")
    running.add_argument("--budget", type=float)
    running.add_argument("--seeds", type=int, nargs="+")
    running.add_argument("--workers", type=int)
    for name, help_text in (
        ("status", "Inspect the status of an archived study directory"),
        ("verify", "Verify archived file hashes and checkpoint consistency"),
        ("evaluate", "Evaluate archived trial checkpoints on detached state"),
    ):
        _add_format(sub.add_parser(name, help=help_text)).add_argument("directory")
    continuing = _add_format(
        sub.add_parser(
            "resume", help="Continue archived trials, optionally adding budget"
        )
    )
    continuing.add_argument("directory")
    continuing.add_argument("--additional-budget", type=float)
    args = parser.parse_args(argv)
    try:
        from .config import save
        from .domain import Experiment, experiment
        from .experiments import Run, Workspace, resume, run

        if args.command == "sources":
            from .sources import bibliography

            result = bibliography()
        elif args.command == "schema":
            schemas = _schemas()
            result = schemas if args.target == "all" else schemas[args.target]
        elif args.command == "catalogue":
            result = _catalogue_payload(args.summary, args.kind, args.family)
        elif args.command == "describe":
            game = None if Path(args.subject).is_file() else _describe_game(args.subject)
            result = game if game is not None else _subject(args.subject).to_dict()
        elif args.command == "resolve":
            result = _subject(args.subject).to_dict()
        elif args.command == "init":
            destination = Path(args.directory)
            target = destination / "experiment.toml"
            if target.exists():
                raise ValueError(f"Configuration already exists: {target}")
            Workspace(destination).init()
            save(
                {
                    "schema_version": 2,
                    "kind": "experiment",
                    "preset": args.model,
                    "seeds": [0],
                    "budget": args.budget,
                },
                target,
            )
            result = {"workspace": str(destination), "configuration": str(target)}
        elif args.command == "run":
            subject = _subject(args.subject)
            if not isinstance(subject, Experiment):
                subject = experiment(subject)
            if (
                args.budget is not None
                or args.seeds is not None
                or args.workers is not None
            ):
                data = subject.to_dict()
                if args.budget is not None:
                    for condition in data["conditions"]:
                        target = condition["phases"][-1] if "phases" in condition else condition
                        target["budget"] = (
                            int(args.budget)
                            if args.budget.is_integer()
                            else args.budget
                        )
                if args.seeds is not None:
                    data["seeds"] = args.seeds
                if args.workers is not None:
                    data["workers"] = args.workers
                subject = Experiment.from_dict(data)
            elif Path(args.subject).is_file():
                subject = args.subject
            original = (
                Path(args.subject).read_text(encoding="utf-8")
                if Path(args.subject).is_file()
                else None
            )
            study = run(
                subject,
                directory=args.directory,
                workspace=args.workspace,
                original=original,
            )
            result = {"path": str(study.path), **study.status()}
        elif args.command == "resume":
            amount = args.additional_budget
            if amount is not None and amount.is_integer():
                amount = int(amount)
            study = resume(args.directory, additional_budget=amount)
            result = {"path": str(study.path), **study.status()}
        elif args.command == "status":
            result = Run.load(args.directory).status()
        elif args.command == "verify":
            result = Run.load(args.directory).verify()
            _emit(args.command, result, args)
            return 0 if result["valid"] else 1
        else:
            result = Run.load(args.directory).evaluate()
    except (ValueError, KeyError, OSError, TypeError, ImportError) as error:
        print(f"sg: {error}", file=sys.stderr)
        return 2
    _emit(args.command, result, args)
    return (
        1
        if isinstance(result, dict) and result.get("status") == "complete_with_failures"
        else 0
    )


if __name__ == "__main__":
    raise SystemExit(main())
