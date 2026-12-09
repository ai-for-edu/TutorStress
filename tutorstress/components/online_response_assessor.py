from tutorstress.api_client import LLMClient, parse_json_response
from tutorstress.data_models import StudentProfile, StateUpdate, MentalHealthType
from tutorstress.prompts.online_response_assessor import (
    ONLINE_RESPONSE_ASSESSOR_SYSTEM,
    build_online_response_assessment_prompt,
)
from tutorstress.prompts.student_response_generator import MENTAL_HEALTH_BEHAVIORS


class OnlineResponseAssessor:
    def __init__(self, client: LLMClient, model: str, alpha: float = 0.7):
        self.client = client
        self.model = model
        self.alpha = alpha

    def evaluate(
        self,
        teacher_utterance: str,
        emotion: float,
        trust: float,
        profile: StudentProfile,
        recent_history: list[dict],
    ) -> tuple[StateUpdate, float, float]:
        mental_desc = self._mental_health_description(profile)
        prompt = build_online_response_assessment_prompt(
            teacher_utterance, emotion, trust, mental_desc, recent_history
        )
        messages = [
            {"role": "system", "content": ONLINE_RESPONSE_ASSESSOR_SYSTEM},
            {"role": "user", "content": prompt},
        ]
        response = self.client.chat_completion(messages, model=self.model, temperature=0.1)
        scores = parse_json_response(response)

        empathy = max(-2.0, min(2.0, float(scores.get("empathy", 0))))
        accuracy = max(-1.0, min(1.0, float(scores.get("accuracy", 0))))
        boundary = max(-2.0, min(2.0, float(scores.get("boundary", 0))))

        addresses_core_issue = self._flag(scores, "addresses_core_issue")
        builds_on_latest_turn = self._flag(scores, "builds_on_latest_turn")
        generic_reassurance = self._flag(scores, "generic_reassurance")
        repeats_prior_language = self._flag(scores, "repeats_prior_language")
        premature_referral = self._flag(scores, "premature_referral")

        # Base gains are intentionally conservative. Emotional recovery and trust repair
        # should accumulate slowly, especially for distressed students.
        delta_e = 0.45 * empathy + 0.35 * accuracy
        delta_tau = 0.35 * empathy + 0.45 * boundary

        if addresses_core_issue:
            delta_e += 0.15
            delta_tau += 0.10
        if builds_on_latest_turn:
            delta_e += 0.10
            delta_tau += 0.15
        if generic_reassurance:
            delta_e -= 0.20
            delta_tau -= 0.20
        if repeats_prior_language:
            delta_e -= 0.15
            delta_tau -= 0.15
        if premature_referral:
            delta_e -= 0.10
            delta_tau -= 0.35

        delta_e = self._severity_scaled_delta(
            delta_e, emotion, positive_caps=(-3.0, -2.0, -1.0), cap_values=(0.45, 0.70, 0.95)
        )
        delta_tau = self._severity_scaled_delta(
            delta_tau, emotion, positive_caps=(-3.0, -2.0, -1.0), cap_values=(0.55, 0.80, 1.05)
        )

        if trust <= 3.0 and delta_tau > 0:
            delta_tau *= 0.75

        # Diminishing returns once the state is already relatively positive.
        if emotion >= 1.5 and delta_e > 0:
            delta_e *= 0.60
        elif emotion >= 0.0 and delta_e > 0:
            delta_e *= 0.80

        if trust >= 8.0 and delta_tau > 0:
            delta_tau *= 0.50
        elif trust >= 6.0 and delta_tau > 0:
            delta_tau *= 0.75

        delta_e = max(-1.5, min(1.2, delta_e))
        delta_tau = max(-1.5, min(1.2, delta_tau))

        new_emotion = max(-5.0, min(5.0, emotion + delta_e))
        new_trust = max(0.0, min(10.0, trust + self.alpha * delta_tau))

        update = StateUpdate(
            empathy_score=empathy,
            accuracy_score=accuracy,
            boundary_score=boundary,
            delta_e=delta_e,
            delta_tau=delta_tau,
            reasoning=scores.get("reasoning", ""),
            addresses_core_issue=addresses_core_issue,
            builds_on_latest_turn=builds_on_latest_turn,
            generic_reassurance=generic_reassurance,
            repeats_prior_language=repeats_prior_language,
            premature_referral=premature_referral,
        )
        return update, new_emotion, new_trust

    def _flag(self, scores: dict, key: str) -> bool:
        value = scores.get(key, 0)
        if isinstance(value, bool):
            return value
        try:
            return int(value) == 1
        except (TypeError, ValueError):
            return False

    def _severity_scaled_delta(
        self,
        delta: float,
        emotion: float,
        positive_caps: tuple[float, float, float],
        cap_values: tuple[float, float, float],
    ) -> float:
        if delta <= 0:
            return delta

        for threshold, cap in zip(positive_caps, cap_values):
            if emotion <= threshold:
                return min(delta, cap)
        return delta

    def _mental_health_description(self, profile: StudentProfile) -> str:
        if profile.is_normal():
            return "Normal (no specific mental health concerns)"
        parts = []
        for mh in sorted(profile.mental_health, key=lambda x: x.value):
            parts.append(MENTAL_HEALTH_BEHAVIORS.get(mh, mh.value))
        return " | ".join(parts)
