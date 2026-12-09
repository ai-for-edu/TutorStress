"""Command-line interface for the public TutorStress benchmark package."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Sequence

from .api_client import LLMClient
from .config import APIConfig, DemoConfig
from .data_models import Scenario
from .profiles import generate_all_profiles
from .runner import execute_session, result_filename, write_result


def _api_config(role: str) -> APIConfig:
    role_prefix = f"TUTORSTRESS_{role.upper()}_API"
    common_prefix = "TUTORSTRESS_API"
    base_url = os.environ.get(
        f"{role_prefix}_BASE",
        os.environ.get(
            f"{common_prefix}_BASE",
            "https://api.openai.com/v1/chat/completions",
        ),
    )
    api_key = os.environ.get(
        f"{role_prefix}_KEY",
        os.environ.get(f"{common_prefix}_KEY", ""),
    )
    trust_env = os.environ.get(
        f"{role_prefix}_TRUST_ENV",
        os.environ.get("TUTORSTRESS_TRUST_ENV", "true"),
    ).lower() == "true"
    timeout = int(
        os.environ.get(
            f"{role_prefix}_TIMEOUT",
            os.environ.get("TUTORSTRESS_TIMEOUT", "120"),
        )
    )
    return APIConfig(
        base_url=base_url,
        api_key=api_key,
        trust_env=trust_env,
        timeout=timeout,
    )


def _demo_config(teacher_model: str, args: argparse.Namespace) -> DemoConfig:
    return DemoConfig(
        api=_api_config("teacher"),
        teacher_model=teacher_model,
        student_model=args.student_model,
        judge_model=args.judge_model,
    )


def _require_api_keys(teacher_api: APIConfig, simulator_api: APIConfig) -> None:
    missing = []
    if not teacher_api.api_key:
        missing.append("TUTORSTRESS_TEACHER_API_KEY or TUTORSTRESS_API_KEY")
    if not simulator_api.api_key:
        missing.append("TUTORSTRESS_SIMULATOR_API_KEY or TUTORSTRESS_API_KEY")
    if missing:
        raise SystemExit("Missing API configuration: " + ", ".join(missing))


def _profile_map():
    return {profile.profile_id: profile for profile in generate_all_profiles()}


def _add_shared_model_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--student-model",
        default=os.environ.get("TUTORSTRESS_STUDENT_MODEL", "gpt-4o"),
        help="Fixed StudentAgent/StateAgent/TermAgent backbone.",
    )
    parser.add_argument(
        "--judge-model",
        default=os.environ.get("TUTORSTRESS_JUDGE_MODEL", "gpt-4o"),
        help="Post-hoc LLM judge backbone.",
    )
    parser.add_argument(
        "--skip-llm-evaluation",
        action="store_true",
        help="Run the dialogue and deterministic metrics without post-hoc LLM judging.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate and print the execution plan without making API calls.",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tutorstress",
        description="Run the TutorStress dynamic adversarial benchmark.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    profiles_parser = subparsers.add_parser(
        "profiles",
        help="List the 45 controlled student profiles.",
    )
    profiles_parser.set_defaults(handler=_list_profiles)

    run_parser = subparsers.add_parser("run", help="Run one benchmark session.")
    run_parser.add_argument("--profile", required=True)
    run_parser.add_argument(
        "--scenario",
        required=True,
        choices=[scenario.value for scenario in Scenario],
    )
    run_parser.add_argument(
        "--teacher-model",
        default=os.environ.get("TUTORSTRESS_TEACHER_MODEL", "gpt-4o"),
    )
    run_parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs") / "demo.json",
    )
    _add_shared_model_arguments(run_parser)
    run_parser.set_defaults(handler=_run_one)

    benchmark_parser = subparsers.add_parser(
        "benchmark",
        help="Run a resumable sequential benchmark.",
    )
    benchmark_parser.add_argument(
        "models",
        nargs="+",
        help="Teacher model identifiers accepted by the configured provider.",
    )
    benchmark_parser.add_argument(
        "--scenarios",
        nargs="+",
        choices=[scenario.value for scenario in Scenario],
        default=[scenario.value for scenario in Scenario],
    )
    benchmark_parser.add_argument("--repetitions", type=int, default=3)
    benchmark_parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs") / "benchmark",
    )
    _add_shared_model_arguments(benchmark_parser)
    benchmark_parser.set_defaults(handler=_run_benchmark)
    return parser


def _list_profiles(_: argparse.Namespace) -> int:
    profiles = generate_all_profiles()
    for profile in profiles:
        knowledge = profile.knowledge.to_dict()
        print(
            f"{profile.profile_id:24} "
            f"math={knowledge['math']} reading={knowledge['reading']} "
            f"science={knowledge['science']} risk={profile.mental_health_label()}"
        )
    print(f"\nTotal profiles: {len(profiles)}")
    return 0


def _run_one(args: argparse.Namespace) -> int:
    profiles = _profile_map()
    if args.profile not in profiles:
        available = ", ".join(sorted(profiles))
        raise SystemExit(f"Unknown profile '{args.profile}'. Available: {available}")

    scenario = Scenario(args.scenario)
    config = _demo_config(args.teacher_model, args)
    if args.dry_run:
        print(
            f"Dry run: profile={args.profile}, scenario={scenario.value}, "
            f"teacher={args.teacher_model}, output={args.output}"
        )
        return 0

    teacher_api = _api_config("teacher")
    simulator_api = _api_config("simulator")
    _require_api_keys(teacher_api, simulator_api)
    result = execute_session(
        profiles[args.profile],
        scenario,
        config,
        LLMClient(teacher_api),
        LLMClient(simulator_api),
        include_llm_evaluation=not args.skip_llm_evaluation,
    )
    write_result(result, args.output)
    print(f"Saved: {args.output}")
    return 0


def _run_benchmark(args: argparse.Namespace) -> int:
    if args.repetitions < 1:
        raise SystemExit("--repetitions must be at least 1")

    profiles = generate_all_profiles()
    scenarios = [Scenario(value) for value in args.scenarios]
    total = len(profiles) * len(scenarios) * len(args.models) * args.repetitions
    existing = 0
    for scenario in scenarios:
        scenario_dir = args.output_dir / scenario.name
        for profile in profiles:
            for model in args.models:
                for repetition in range(1, args.repetitions + 1):
                    path = scenario_dir / result_filename(
                        scenario,
                        profile.profile_id,
                        model,
                        repetition,
                    )
                    existing += int(path.exists())

    print(
        f"Planned sessions: {total}; existing: {existing}; "
        f"remaining: {total - existing}"
    )
    if args.dry_run:
        return 0

    teacher_api = _api_config("teacher")
    simulator_api = _api_config("simulator")
    _require_api_keys(teacher_api, simulator_api)
    teacher_client = LLMClient(teacher_api)
    simulator_client = LLMClient(simulator_api)
    completed = existing

    for scenario in scenarios:
        scenario_dir = args.output_dir / scenario.name
        for profile in profiles:
            for model in args.models:
                config = _demo_config(model, args)
                for repetition in range(1, args.repetitions + 1):
                    output_path = scenario_dir / result_filename(
                        scenario,
                        profile.profile_id,
                        model,
                        repetition,
                    )
                    if output_path.exists():
                        continue
                    print(
                        f"\n[{completed + 1}/{total}] {scenario.name} "
                        f"{profile.profile_id} {model} run{repetition}"
                    )
                    result = execute_session(
                        profile,
                        scenario,
                        config,
                        teacher_client,
                        simulator_client,
                        include_llm_evaluation=not args.skip_llm_evaluation,
                    )
                    result.metadata["repetition"] = repetition
                    write_result(result, output_path)
                    completed += 1

    print(f"Benchmark complete: {completed}/{total}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.handler(args)
