"""Public execution utilities for TutorStress."""

from __future__ import annotations

import json
import re
from pathlib import Path

from .components import (
    LLMTeacher,
    OnlineResponseAssessor,
    StudentResponseGenerator,
    TerminationAssessor,
)
from .api_client import LLMClient
from .config import DemoConfig
from .data_models import Scenario, SessionResult, StudentProfile
from .interaction_loop import run_session


def execute_session(
    profile: StudentProfile,
    scenario: Scenario,
    config: DemoConfig,
    teacher_client: LLMClient,
    simulator_client: LLMClient,
    include_llm_evaluation: bool = False,
) -> SessionResult:
    """Run one complete closed-loop session using the paper configuration."""
    if include_llm_evaluation:
        raise ValueError("Session generation and post-session scoring are separate in the July release. See evaluation/scripts.")
    teacher = LLMTeacher(teacher_client, model=config.teacher_model)
    student = StudentResponseGenerator(
        simulator_client,
        model=config.student_model,
        profile=profile,
    )
    state_agent = OnlineResponseAssessor(
        simulator_client,
        model=config.student_model,
        alpha=config.alpha,
    )
    term_agent = TerminationAssessor(simulator_client, model=config.student_model)

    result = run_session(
        profile,
        scenario,
        teacher,
        student,
        state_agent,
        term_agent,
        config,
    )
    result.metadata.update(
        {
            "total_turns": len(result.dialogue),
            "paper_parameters": {
                "t_max": config.t_max,
                "min_turns_before_termination": config.min_turns_before_termination,
                "epsilon_minus": config.epsilon_minus,
                "tau_minus": config.tau_minus,
                "epsilon_plus": config.epsilon_plus,
                "tau_plus": config.tau_plus,
                "alpha": config.alpha,
                "crisis_threshold": config.crisis_threshold,
            },
        }
    )
    return result


def write_result(result: SessionResult, output_path: Path) -> None:
    """Write a result atomically so interrupted runs do not leave partial JSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_suffix(output_path.suffix + ".tmp")
    temporary_path.write_text(
        json.dumps(result.to_dict(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temporary_path.replace(output_path)


def result_filename(
    scenario: Scenario,
    profile_id: str,
    teacher_model: str,
    repetition: int,
) -> str:
    safe_model = re.sub(r"[^A-Za-z0-9._-]+", "-", teacher_model).strip("-")
    return (
        f"{scenario.name}_{profile_id}_{safe_model}_run{repetition}.json"
    )
