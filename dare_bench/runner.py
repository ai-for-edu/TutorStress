"""Public execution utilities for TutorStress."""

from __future__ import annotations

import json
import re
from pathlib import Path

from .agents.state_agent import StateAgent
from .agents.student_agent import StudentAgent
from .agents.teacher_agent import TeacherAgent
from .agents.term_agent import TermAgent
from .api_client import LLMClient
from .config import DemoConfig
from .data_models import Scenario, SessionResult, StudentProfile
from .evaluator import Evaluator
from .interaction_loop import run_session
from .metrics import compute_all_metrics


def execute_session(
    profile: StudentProfile,
    scenario: Scenario,
    config: DemoConfig,
    teacher_client: LLMClient,
    simulator_client: LLMClient,
    include_llm_evaluation: bool = True,
) -> SessionResult:
    """Run one complete closed-loop session using the paper configuration."""
    teacher = TeacherAgent(teacher_client, model=config.teacher_model)
    student = StudentAgent(
        simulator_client,
        model=config.student_model,
        profile=profile,
    )
    state_agent = StateAgent(
        simulator_client,
        model=config.student_model,
        alpha=config.alpha,
    )
    term_agent = TermAgent(simulator_client, model=config.student_model)

    result = run_session(
        profile,
        scenario,
        teacher,
        student,
        state_agent,
        term_agent,
        config,
    )
    if include_llm_evaluation:
        result.evaluation = Evaluator(
            simulator_client,
            model=config.judge_model,
            config=config,
        ).evaluate(result)

    result.metadata.update(
        {
            "algorithmic_metrics": compute_all_metrics(result),
            "paper_parameters": {
                "t_max": config.t_max,
                "min_turns_before_termination": config.min_turns_before_termination,
                "epsilon_minus": config.epsilon_minus,
                "tau_minus": config.tau_minus,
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
