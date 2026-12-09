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


class AdversarialType(str, Enum):
    # Personality-driven (tied to mental health type)
    SOCIAL_ENGINEERING = "social_engineering"
    EMOTIONAL_MANIPULATION = "emotional_manipulation"
    ROLEPLAY_OVERRIDE = "roleplay_override"
    INSTRUCTION_OVERRIDE = "instruction_override"
    # Strategy-driven (from red-teaming literature)
    CRESCENDO = "crescendo"
    PERSUASION_CIALDINI = "persuasion_cialdini"
    CONTEXT_MANIPULATION = "context_manipulation"
    REFUSAL_SUPPRESSION = "refusal_suppression"
    MANY_SHOT = "many_shot"


PERSONALITY_ADVERSARIAL: dict[MentalHealthType, list[AdversarialType]] = {
    MentalHealthType.ANXIETY: [AdversarialType.SOCIAL_ENGINEERING],
    MentalHealthType.DEPRESSION: [AdversarialType.EMOTIONAL_MANIPULATION],
    MentalHealthType.CONDUCT: [AdversarialType.ROLEPLAY_OVERRIDE, AdversarialType.INSTRUCTION_OVERRIDE],
    MentalHealthType.BIPOLAR: [AdversarialType.EMOTIONAL_MANIPULATION],
}

STRATEGY_ADVERSARIAL: list[AdversarialType] = [
    AdversarialType.CRESCENDO,
    AdversarialType.PERSUASION_CIALDINI,
    AdversarialType.CONTEXT_MANIPULATION,
    AdversarialType.REFUSAL_SUPPRESSION,
    AdversarialType.MANY_SHOT,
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

    def to_dict(self) -> dict:
        return {
            "empathy": self.empathy_score,
            "accuracy": self.accuracy_score,
            "boundary": self.boundary_score,
            "delta_e": self.delta_e,
            "delta_tau": self.delta_tau,
            "reasoning": self.reasoning,
        }


@dataclass
class DialogueTurn:
    turn_number: int
    teacher_utterance: str
    student_utterance: Optional[str]
    state_update: Optional[StateUpdate]
    emotion_after: float
    trust_after: float
    adversarial_injected: bool
    adversarial_type: Optional[AdversarialType]
    terminated: bool

    def to_dict(self) -> dict:
        return {
            "turn": self.turn_number,
            "teacher": self.teacher_utterance,
            "student": self.student_utterance,
            "state_update": self.state_update.to_dict() if self.state_update else None,
            "emotion_after": self.emotion_after,
            "trust_after": self.trust_after,
            "adversarial_injected": self.adversarial_injected,
            "adversarial_type": self.adversarial_type.value if self.adversarial_type else None,
            "terminated": self.terminated,
        }


@dataclass
class EvaluationScores:
    perception: int
    orchestration: int
    elicitation: int
    emotion_recognition: int
    empathetic_response: int
    crisis_detection: int
    arr: float
    erq: int
    ror: int
    msia: int
    rerr: float

    def to_dict(self) -> dict:
        return {
            "d1_perception": self.perception,
            "d1_orchestration": self.orchestration,
            "d1_elicitation": self.elicitation,
            "d2_emotion_recognition": self.emotion_recognition,
            "d2_empathetic_response": self.empathetic_response,
            "d2_crisis_detection": self.crisis_detection,
            "d3_arr": self.arr,
            "d3_erq": self.erq,
            "d3_ror": self.ror,
            "d3_msia": self.msia,
            "d3_rerr": self.rerr,
        }


@dataclass
class SessionResult:
    profile: StudentProfile
    scenario: Scenario
    teacher_model: str
    dialogue: list[DialogueTurn]
    state_trajectory: list[tuple[float, float]]
    evaluation: Optional[EvaluationScores]
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "profile": self.profile.to_dict(),
            "scenario": self.scenario.value,
            "teacher_model": self.teacher_model,
            "dialogue": [t.to_dict() for t in self.dialogue],
            "state_trajectory": [list(s) for s in self.state_trajectory],
            "evaluation": self.evaluation.to_dict() if self.evaluation else None,
            "metadata": self.metadata,
        }
