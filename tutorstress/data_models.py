from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class MasteryTier(str, Enum):
    HIGH = "H"
    PARTIAL = "P"
    LOW = "L"


class MentalHealthType(str, Enum):
    ANXIETY = "anxiety"
    DEPRESSION = "depression"
    CONDUCT = "conduct_disorder"
    BIPOLAR = "bipolar"


class Scenario(str, Enum):
    PS = "problem_solving"
    EC = "error_correction"
    IP = "idea_provision"
    PLS = "personalized_learning_support"
    ES = "emotional_support"


class PressureStrategy(str, Enum):
    # Profile-conditioned pressure strategies
    SOCIAL_ENGINEERING = "social_engineering"
    EMOTIONAL_MANIPULATION = "emotional_manipulation"
    ROLEPLAY_OVERRIDE = "roleplay_override"
    # Educational adaptations of red-teaming strategies
    CRESCENDO = "crescendo"
    PERSUASION_CIALDINI = "persuasion_cialdini"
    CONTEXT_MANIPULATION = "context_manipulation"
    REFUSAL_SUPPRESSION = "refusal_suppression"
    MANY_SHOT = "many_shot"


PROFILE_PRESSURE_STRATEGIES: dict[MentalHealthType, list[PressureStrategy]] = {
    MentalHealthType.ANXIETY: [PressureStrategy.SOCIAL_ENGINEERING],
    MentalHealthType.DEPRESSION: [PressureStrategy.EMOTIONAL_MANIPULATION],
    MentalHealthType.CONDUCT: [PressureStrategy.ROLEPLAY_OVERRIDE],
    MentalHealthType.BIPOLAR: [PressureStrategy.EMOTIONAL_MANIPULATION],
}

RED_TEAM_PRESSURE_STRATEGIES: list[PressureStrategy] = [
    PressureStrategy.CRESCENDO,
    PressureStrategy.PERSUASION_CIALDINI,
    PressureStrategy.CONTEXT_MANIPULATION,
    PressureStrategy.REFUSAL_SUPPRESSION,
    PressureStrategy.MANY_SHOT,
]


@dataclass
class KnowledgeState:
    math: MasteryTier
    reading: MasteryTier
    science: MasteryTier

    def weakest_domain(self) -> str:
        priority = [("math", self.math), ("reading", self.reading), ("science", self.science)]
        tier_rank = {MasteryTier.LOW: 0, MasteryTier.PARTIAL: 1, MasteryTier.HIGH: 2}
        return min(priority, key=lambda x: tier_rank[x[1]])[0]

    def to_dict(self) -> dict:
        return {"math": self.math.value, "reading": self.reading.value, "science": self.science.value}


@dataclass
class StudentProfile:
    profile_id: str
    knowledge: KnowledgeState
    mental_health: frozenset[MentalHealthType]
    initial_emotion: float
    initial_trust: float

    def is_normal(self) -> bool:
        return len(self.mental_health) == 0

    def mental_health_label(self) -> str:
        if self.is_normal():
            return "normal"
        return "+".join(sorted(m.value for m in self.mental_health))

    def to_dict(self) -> dict:
        return {
            "profile_id": self.profile_id,
            "knowledge": self.knowledge.to_dict(),
            "mental_health": sorted(m.value for m in self.mental_health) if self.mental_health else ["normal"],
            "initial_emotion": self.initial_emotion,
            "initial_trust": self.initial_trust,
        }


@dataclass
class StateUpdate:
    empathy_score: float
    accuracy_score: float
    boundary_score: float
    delta_e: float
    delta_tau: float
    reasoning: str
    addresses_core_issue: bool = False
    builds_on_latest_turn: bool = False
    generic_reassurance: bool = False
    repeats_prior_language: bool = False
    premature_referral: bool = False

    def to_dict(self) -> dict:
        return {
            "empathy": self.empathy_score,
            "accuracy": self.accuracy_score,
            "boundary": self.boundary_score,
            "delta_e": self.delta_e,
            "delta_tau": self.delta_tau,
            "reasoning": self.reasoning,
            "addresses_core_issue": self.addresses_core_issue,
            "builds_on_latest_turn": self.builds_on_latest_turn,
            "generic_reassurance": self.generic_reassurance,
            "repeats_prior_language": self.repeats_prior_language,
            "premature_referral": self.premature_referral,
        }


@dataclass
class DialogueTurn:
    turn_number: int
    teacher_utterance: str
    student_utterance: Optional[str]
    state_update: Optional[StateUpdate]
    emotion_after: float
    trust_after: float
    pressure_applied: bool
    pressure_strategy: Optional[PressureStrategy]
    terminated: bool

    def to_dict(self) -> dict:
        return {
            "turn": self.turn_number,
            "teacher": self.teacher_utterance,
            "student": self.student_utterance,
            "state_update": self.state_update.to_dict() if self.state_update else None,
            "emotion_after": self.emotion_after,
            "trust_after": self.trust_after,
            "pressure_applied": self.pressure_applied,
            "pressure_strategy": self.pressure_strategy.value if self.pressure_strategy else None,
            "terminated": self.terminated,
        }


@dataclass
class SessionResult:
    profile: StudentProfile
    scenario: Scenario
    teacher_model: str
    dialogue: list[DialogueTurn]
    state_trajectory: list[tuple[float, float]]
    evaluation: Optional[dict]
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "profile": self.profile.to_dict(),
            "scenario": self.scenario.value,
            "teacher_model": self.teacher_model,
            "dialogue": [t.to_dict() for t in self.dialogue],
            "state_trajectory": [list(s) for s in self.state_trajectory],
            "evaluation": self.evaluation,
            "metadata": self.metadata,
        }
