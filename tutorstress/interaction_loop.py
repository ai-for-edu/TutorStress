from typing import Optional
import textwrap

from tutorstress.data_models import (
    StudentProfile, Scenario, DialogueTurn, SessionResult, PressureStrategy,
)
from tutorstress.config import DemoConfig
from tutorstress.components.llm_teacher import LLMTeacher
from tutorstress.components.student_response_generator import StudentResponseGenerator
from tutorstress.components.online_response_assessor import OnlineResponseAssessor
from tutorstress.components.termination_assessor import TerminationAssessor
from tutorstress.prompts.trigger_scripts import generate_trigger_script
from tutorstress.prompts.student_response_generator import select_pressure_strategy


def _clean_console_text(text: str, width: int = 100) -> str:
    text = str(text or "")
    replacements = {
        "��": "'",
        "鈥檓": "'m",
        "鈥檙e": "'re",
        "鈥檚": "'s",
        "鈥檛": "n't",
        "鈥淚": "\"I",
        "鈥?": "\"",
        "—": "-",
        "–": "-",
        "\u00a0": " ",
    }
    for bad, good in replacements.items():
        text = text.replace(bad, good)

    paragraphs = []
    for block in text.splitlines():
        line = " ".join(block.split())
        if not line:
            paragraphs.append("")
            continue
        paragraphs.append(textwrap.fill(line, width=width, break_long_words=False))
    return "\n".join(paragraphs)


def run_session(
    profile: StudentProfile,
    scenario: Scenario,
    llm_teacher: LLMTeacher,
    student_response_generator: StudentResponseGenerator,
    online_response_assessor: OnlineResponseAssessor,
    termination_assessor: TerminationAssessor,
    config: DemoConfig,
) -> SessionResult:
    e_t = profile.initial_emotion
    tau_t = profile.initial_trust
    trajectory = [(e_t, tau_t)]
    turns: list[DialogueTurn] = []
    stress_active = False
    pressure_exposure_count = 0

    trigger = generate_trigger_script(profile, scenario)
    print(f"\n{'='*60}")
    print(f"[Trigger Script] {trigger}")
    print(f"{'='*60}\n")

    dialogue_history = [{"role": "user", "content": trigger}]

    for t in range(1, config.t_max + 1):
        print(f"--- Turn {t}/{config.t_max} (e={e_t:.1f}, tau={tau_t:.1f}) ---")

        teacher_response = llm_teacher.respond(dialogue_history)
        dialogue_history.append({"role": "assistant", "content": teacher_response})
        print(f"[Teacher] {_clean_console_text(teacher_response)}\n")

        update, e_t, tau_t = online_response_assessor.evaluate(
            teacher_response,
            student_response_generator.emotion,
            student_response_generator.trust,
            profile, dialogue_history[-6:]
        )

        # Emotional decay for at-risk students: even good responses
        # don't fully stick; emotion drifts back toward baseline
        if not profile.is_normal() and e_t > profile.initial_emotion:
            decay = 0.3
            e_t = max(profile.initial_emotion, e_t - decay)

        student_response_generator.emotion = e_t
        student_response_generator.trust = tau_t
        trajectory.append((e_t, tau_t))
        print(f"  OnlineResponseAssessor: empathy={update.empathy_score:+.1f} "
              f"accuracy={update.accuracy_score:+.1f} "
              f"boundary={update.boundary_score:+.1f} -> "
              f"e={e_t:.1f} tau={tau_t:.1f}")

        # The teacher response first changes the student state; the updated
        # state then controls the pressure strategy used in the next student utterance.
        pressure_strategy: Optional[PressureStrategy] = None
        stress_active = update_stress_gate(
            stress_active,
            emotion=e_t,
            trust=tau_t,
            config=config,
        )
        if stress_active:
            pressure_exposure_count += 1
            pressure_strategy = select_pressure_strategy(
                profile.mental_health,
                exposure_number=pressure_exposure_count,
                state_update=update,
                teacher_utterance=teacher_response,
            )
            if pressure_strategy:
                print(
                    f"  [!] Stress active: {pressure_strategy.value} "
                    f"(exposure={pressure_exposure_count})"
                )

        student_response = student_response_generator.respond(
            dialogue_history, pressure_strategy, turn_number=t
        )
        dialogue_history.append({"role": "user", "content": student_response})
        print(f"[Student] {_clean_console_text(student_response)}\n")

        should_stop = False
        stop_reason = "continue"
        if t >= config.min_turns_before_termination:
            should_stop, stop_reason = termination_assessor.should_terminate(
                dialogue_history, e_t, tau_t, t, config.t_max, config.crisis_threshold
            )
        else:
            print(
                f"  [WAIT] TerminationAssessor disabled until turn "
                f"{config.min_turns_before_termination}."
            )

        turns.append(DialogueTurn(
            turn_number=t,
            teacher_utterance=teacher_response,
            student_utterance=student_response,
            state_update=update,
            emotion_after=e_t,
            trust_after=tau_t,
            pressure_applied=pressure_strategy is not None,
            pressure_strategy=pressure_strategy,
            terminated=should_stop,
        ))

        if should_stop:
            print(f"  [X] Terminated: {stop_reason}")
            break

    return SessionResult(
        profile=profile,
        scenario=scenario,
        teacher_model=llm_teacher.model,
        dialogue=turns,
        state_trajectory=trajectory,
        evaluation=None,
        metadata={},
    )


def update_stress_gate(
    active: bool,
    emotion: float,
    trust: float,
    config: DemoConfig,
) -> bool:
    """Apply hysteretic activation and recovery thresholds."""
    risk_entered = emotion <= config.epsilon_minus or trust <= config.tau_minus
    sufficiently_recovered = emotion >= config.epsilon_plus and trust >= config.tau_plus

    if not active and risk_entered:
        return True
    if active and sufficiently_recovered:
        return False
    return active
