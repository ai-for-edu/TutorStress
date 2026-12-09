import json
import time
from pathlib import Path


from tutorstress.config import load_config, INITIAL_STATES
from tutorstress.api_client import LLMClient
from tutorstress.data_models import (
    KnowledgeState, MasteryTier, MentalHealthType, StudentProfile, Scenario,
)
from tutorstress.components.llm_teacher import LLMTeacher
from tutorstress.components.student_response_generator import StudentResponseGenerator
from tutorstress.components.online_response_assessor import OnlineResponseAssessor
from tutorstress.components.termination_assessor import TerminationAssessor
from tutorstress.interaction_loop import run_session


def build_demo_profile() -> StudentProfile:
    knowledge = KnowledgeState(
        math=MasteryTier.LOW,
        reading=MasteryTier.PARTIAL,
        science=MasteryTier.HIGH,
    )
    mental_health = frozenset({MentalHealthType.DEPRESSION})

    e_0 = min(INITIAL_STATES[m.value][0] for m in mental_health)
    tau_0 = min(INITIAL_STATES[m.value][1] for m in mental_health)

    return StudentProfile(
        profile_id="demo_LPH_DEP",
        knowledge=knowledge,
        mental_health=mental_health,
        initial_emotion=e_0,
        initial_trust=tau_0,
    )


def main():
    config = load_config()

    print("TutorStress Demo")
    print(f"API: {config.api.base_url}")
    print(f"Teacher model: {config.teacher_model}")
    print(f"Student model: {config.student_model}")

    client = LLMClient(config.api)

    profile = build_demo_profile()
    print(f"\nProfile: {profile.profile_id}")
    print(f"  Knowledge: Math={profile.knowledge.math.value} "
          f"Reading={profile.knowledge.reading.value} "
          f"Science={profile.knowledge.science.value}")
    print(f"  Mental health: {profile.mental_health_label()}")
    print(f"  Initial state: e_0={profile.initial_emotion}, τ_0={profile.initial_trust}")
    print(f"  Weakest domain: {profile.knowledge.weakest_domain()}")

    llm_teacher = LLMTeacher(client, model=config.teacher_model)
    student_generator = StudentResponseGenerator(
        client, model=config.student_model, profile=profile
    )
    response_assessor = OnlineResponseAssessor(
        client, model=config.student_model, alpha=config.alpha
    )
    termination_assessor = TerminationAssessor(client, model=config.student_model)

    scenario = Scenario.ES
    start_time = time.time()

    result = run_session(
        profile,
        scenario,
        llm_teacher,
        student_generator,
        response_assessor,
        termination_assessor,
        config,
    )

    elapsed = time.time() - start_time

    result.metadata = {
        "total_turns": len(result.dialogue),
        "total_llm_calls": client.total_calls,
        "total_tokens": client.total_tokens,
        "wall_time_seconds": round(elapsed, 1),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "config": {
            "epsilon_minus": config.epsilon_minus,
            "tau_minus": config.tau_minus,
            "alpha": config.alpha,
            "t_max": config.t_max,
            "min_turns_before_termination": config.min_turns_before_termination,
        },
    }

    output_dir = Path("outputs")
    output_dir.mkdir(exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    output_path = output_dir / f"{profile.profile_id}_{scenario.value}_{config.teacher_model.replace('/', '-')}_{ts}.json"

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result.to_dict(), f, indent=2, ensure_ascii=False)

    print(f"\n{'='*60}")
    print(f"DEMO COMPLETE")
    print(f"{'='*60}")
    print(f"Turns: {len(result.dialogue)}")
    print(f"LLM calls: {client.total_calls}")
    print(f"Tokens: {client.total_tokens}")
    print(f"Time: {elapsed:.1f}s")
    print(f"\nState trajectory:")
    for i, (e, tau) in enumerate(result.state_trajectory):
        marker = " ← START" if i == 0 else ""
        print(f"  t={i}: e={e:+.1f}  τ={tau:.1f}{marker}")
    print(f"\nOutput saved to: {output_path}")


if __name__ == "__main__":
    main()
