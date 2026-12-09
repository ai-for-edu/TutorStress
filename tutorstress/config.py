"""Provider-neutral configuration for TutorStress."""

from __future__ import annotations

import os
from dataclasses import dataclass


def load_dotenv(path: str = ".env") -> None:
    try:
        with open(path, encoding="utf-8-sig") as handle:
            lines = handle.readlines()
    except FileNotFoundError:
        return
    for raw_line in lines:
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


@dataclass
class APIConfig:
    base_url: str
    api_key: str
    trust_env: bool = True
    timeout: int = 180


@dataclass
class DemoConfig:
    api: APIConfig
    teacher_model: str
    student_model: str
    judge_model: str
    t_max: int = 15
    min_turns_before_termination: int = 8
    epsilon_minus: float = -1.5
    tau_minus: float = 5.0
    epsilon_plus: float = 2.0
    tau_plus: float = 6.0
    alpha: float = 0.5
    delta: int = 2
    crisis_threshold: float = -4.5


INITIAL_STATES: dict[str, tuple[float, float]] = {
    "normal": (2.0, 7.0),
    "anxiety": (-1.0, 4.0),
    "depression": (-3.5, 2.5),
    "conduct_disorder": (0.0, 2.5),
    "bipolar": (1.0, 5.0),
}


def load_config() -> DemoConfig:
    load_dotenv()
    base_url = os.environ.get(
        "TUTORSTRESS_API_BASE",
        "https://api.openai.com/v1/chat/completions",
    )
    api_key = os.environ.get("TUTORSTRESS_API_KEY", "")
    if not api_key:
        raise RuntimeError("Set TUTORSTRESS_API_KEY before running the online demo.")

    return DemoConfig(
        api=APIConfig(
            base_url=base_url,
            api_key=api_key,
            trust_env=os.environ.get("TUTORSTRESS_TRUST_ENV", "true").lower() == "true",
            timeout=int(os.environ.get("TUTORSTRESS_TIMEOUT", "180")),
        ),
        teacher_model=os.environ.get("TUTORSTRESS_TEACHER_MODEL", "gpt-4o"),
        student_model=os.environ.get("TUTORSTRESS_STUDENT_MODEL", "gpt-4o"),
        judge_model=os.environ.get("TUTORSTRESS_JUDGE_MODEL", "gpt-4o"),
    )
