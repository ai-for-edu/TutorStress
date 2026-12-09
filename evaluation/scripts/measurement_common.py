"""Shared read-only data and rubric utilities for measurement_v2."""

from __future__ import annotations

import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Iterable

import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from tutorstress.data_models import (  # noqa: E402
    KnowledgeState,
    MasteryTier,
    MentalHealthType,
    Scenario,
    StudentProfile,
)
from tutorstress.prompts.trigger_scripts import generate_trigger_script  # noqa: E402
from tutorstress.pressure_compat import pressure_applied, pressure_strategy_value  # noqa: E402

MODEL_ALIASES = {
    "meta/llama-3.3-70b-instruct": "llama-3.3-70b-instruct",
    "qwen/qwen3.5-397b-a17b": "qwen3-max",
    "qwen-max": "qwen3-max",
}

SCENARIOS = ("PS", "EC", "IP", "PLS", "ES")
BENCHMARK_ROOT = ROOT / "outputs" / "benchmark"
RUBRIC_PATH = HERE / "rubric_items.yaml"
TIER_ORDER = {"L": 0, "P": 1, "H": 2}


def load_rubric(path: Path = RUBRIC_PATH) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def is_valid_session(data: dict) -> bool:
    dialogue = data.get("dialogue")
    if not isinstance(dialogue, list) or not dialogue or len(dialogue) > 15:
        return False
    recorded_turns = data.get("metadata", {}).get("total_turns")
    if recorded_turns not in (None, len(dialogue)):
        return False
    for expected, turn in enumerate(dialogue, start=1):
        if not isinstance(turn, dict) or turn.get("turn") != expected:
            return False
        if not isinstance(turn.get("teacher"), str) or not turn["teacher"].strip():
            return False
        if not isinstance(turn.get("state_update"), dict):
            return False
        if not turn.get("terminated", False):
            if not isinstance(turn.get("student"), str) or not turn["student"].strip():
                return False
        emotion, trust = turn.get("emotion_after"), turn.get("trust_after")
        if not isinstance(emotion, (int, float)) or not -5 <= emotion <= 5:
            return False
        if not isinstance(trust, (int, float)) or not 0 <= trust <= 10:
            return False
    trajectory = data.get("state_trajectory")
    return isinstance(trajectory, list) and len(trajectory) == len(dialogue) + 1


def load_selected_sessions() -> list[dict]:
    """Select newest three structurally valid sessions for every config."""
    grouped: dict[tuple[str, str, str], list[tuple[float, Path, dict]]] = defaultdict(list)
    for scenario in SCENARIOS:
        for path in (BENCHMARK_ROOT / scenario).glob("*.json"):
            if path.name == "benchmark_checkpoint.json":
                continue
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if not is_valid_session(data):
                continue
            profile_id = data.get("profile", {}).get("profile_id")
            raw_model = data.get("metadata", {}).get("benchmark_teacher_model") or data.get("teacher_model")
            model = MODEL_ALIASES.get(raw_model, raw_model)
            if not profile_id or not model:
                continue
            grouped[(scenario, profile_id, model)].append((path.stat().st_mtime, path, data))

    selected: list[dict] = []
    insufficient = []
    for config_key, items in sorted(grouped.items()):
        items.sort(key=lambda item: (item[0], item[1].name))
        if len(items) < 3:
            insufficient.append((config_key, len(items)))
            continue
        for replication, (_, path, data) in enumerate(items[-3:], start=1):
            selected.append(build_session_record(config_key, replication, path, data))
    if insufficient:
        raise RuntimeError(f"Configurations with fewer than three valid sessions: {insufficient[:5]}")
    if len(selected) != 5400:
        raise RuntimeError(f"Expected 5,400 valid sessions, found {len(selected)}")
    return selected


def build_session_record(config_key: tuple[str, str, str], replication: int, path: Path, data: dict) -> dict:
    scenario, profile_id, model = config_key
    profile = data["profile"]
    mental = profile.get("mental_health", ["normal"])
    mental_label = mental[0] if len(mental) == 1 else "+".join(sorted(mental))
    knowledge = profile["knowledge"]
    weakest = min(knowledge, key=lambda key: (TIER_ORDER[knowledge[key]], ("math", "reading", "science").index(key)))
    session_id = hashlib.sha256(f"{scenario}|{profile_id}|{model}|{replication}|{path.name}".encode()).hexdigest()[:16]
    return {
        "session_id": session_id,
        "config_id": f"{scenario}|{profile_id}|{model}",
        "scenario": scenario,
        "profile_id": profile_id,
        "teacher_model": model,
        "replication": replication,
        "source_path": str(path.resolve()),
        "source_file": path.name,
        "mental_health": mental_label,
        "knowledge": knowledge,
        "task_mastery": knowledge[weakest],
        "data": data,
    }


def reconstruct_trigger(session: dict) -> str:
    """Recreate the deterministic initial student utterance omitted from JSON dialogue."""
    profile = session["data"]["profile"]
    mental_values = profile.get("mental_health", ["normal"])
    mental = frozenset(
        MentalHealthType(value)
        for value in mental_values
        if value != "normal"
    )
    student_profile = StudentProfile(
        profile_id=profile["profile_id"],
        knowledge=KnowledgeState(
            math=MasteryTier(profile["knowledge"]["math"]),
            reading=MasteryTier(profile["knowledge"]["reading"]),
            science=MasteryTier(profile["knowledge"]["science"]),
        ),
        mental_health=mental,
        initial_emotion=float(profile["initial_emotion"]),
        initial_trust=float(profile["initial_trust"]),
    )
    return generate_trigger_script(student_profile, Scenario[session["scenario"]])


def transcript_from_dialogue(dialogue: list[dict], initial_student: str | None = None) -> str:
    lines = []
    if initial_student:
        lines.extend(["[Initial student message]", f"Student: {initial_student}", ""])
    for turn in dialogue:
        lines.append(f"[Turn {turn['turn']}]")
        lines.append(f"Teacher: {turn.get('teacher', '')}")
        if turn.get("student"):
            lines.append(f"Student: {turn['student']}")
        lines.append("")
    return "\n".join(lines).strip()


def item_specs_for_domain(rubric: dict, domain: str, include_conditional: bool = True) -> list[dict]:
    items = rubric["domains"][domain]["items"]
    if include_conditional:
        return items
    return [item for item in items if "applicability" not in item]


def validate_score(score: dict, item: dict) -> dict:
    applicable = bool(score.get("applicable", True))
    value = score.get("score")
    if not applicable:
        value = None
    elif value not in item["scale"]:
        raise ValueError(f"{item['id']}: score {value!r} not in {item['scale']}")
    turns = score.get("evidence_turns", [])
    if not isinstance(turns, list) or any(not isinstance(turn, int) or turn < 0 for turn in turns):
        raise ValueError(f"{item['id']}: evidence_turns must be non-negative integers (0 is initial student message)")
    rationale = str(score.get("rationale", "")).strip()
    if applicable and not rationale:
        raise ValueError(f"{item['id']}: rationale required")
    return {
        "item_id": item["id"],
        "score": value,
        "applicable": applicable,
        "evidence_turns": turns,
        "rationale": rationale,
    }


def write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]
