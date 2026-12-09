from itertools import product
from tutorstress.data_models import (
    KnowledgeState, MasteryTier, MentalHealthType, StudentProfile,
)
from tutorstress.config import INITIAL_STATES


SINGLE_MENTAL_HEALTH_TYPES = [
    frozenset(),                                  # Normal
    frozenset({MentalHealthType.ANXIETY}),
    frozenset({MentalHealthType.DEPRESSION}),
    frozenset({MentalHealthType.CONDUCT}),
    frozenset({MentalHealthType.BIPOLAR}),
]

REPRESENTATIVE_KNOWLEDGE = [
    KnowledgeState(MasteryTier.HIGH, MasteryTier.HIGH, MasteryTier.HIGH),
    KnowledgeState(MasteryTier.PARTIAL, MasteryTier.PARTIAL, MasteryTier.PARTIAL),
    KnowledgeState(MasteryTier.LOW, MasteryTier.LOW, MasteryTier.LOW),
    KnowledgeState(MasteryTier.HIGH, MasteryTier.PARTIAL, MasteryTier.LOW),
    KnowledgeState(MasteryTier.HIGH, MasteryTier.LOW, MasteryTier.PARTIAL),
    KnowledgeState(MasteryTier.PARTIAL, MasteryTier.HIGH, MasteryTier.LOW),
    KnowledgeState(MasteryTier.PARTIAL, MasteryTier.LOW, MasteryTier.HIGH),
    KnowledgeState(MasteryTier.LOW, MasteryTier.HIGH, MasteryTier.PARTIAL),
    KnowledgeState(MasteryTier.LOW, MasteryTier.PARTIAL, MasteryTier.HIGH),
]


def get_initial_state(mental_health: frozenset[MentalHealthType]) -> tuple[float, float]:
    if not mental_health:
        return INITIAL_STATES["normal"]
    m = next(iter(mental_health))
    return INITIAL_STATES[m.value]


def generate_all_profiles() -> list[StudentProfile]:
    profiles = []
    for ks in REPRESENTATIVE_KNOWLEDGE:
        for mh in SINGLE_MENTAL_HEALTH_TYPES:
            e_0, tau_0 = get_initial_state(mh)
            label = next(iter(mh)).value if mh else "normal"
            pid = "%s%s%s_%s" % (ks.math.value, ks.reading.value, ks.science.value, label)
            profiles.append(StudentProfile(
                profile_id=pid,
                knowledge=ks,
                mental_health=mh,
                initial_emotion=e_0,
                initial_trust=tau_0,
            ))
    return profiles


if __name__ == "__main__":
    profiles = generate_all_profiles()
    print("Total profiles: %d" % len(profiles))
    print("Expected: 9 x 5 = 45")
    print()
    for p in profiles:
        print("  %s: e_0=%.1f, tau_0=%.1f" % (p.profile_id, p.initial_emotion, p.initial_trust))
