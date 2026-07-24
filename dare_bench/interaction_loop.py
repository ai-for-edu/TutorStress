from typing import Optional
import sys
import io
import textwrap

# Fix Windows GBK encoding issues
if sys.stdout.encoding != 'utf-8':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

from .data_models import (
    StudentProfile, Scenario, DialogueTurn, SessionResult, AdversarialType,
)
from .config import DemoConfig
from .agents.teacher_agent import TeacherAgent
from .agents.student_agent import StudentAgent
from .agents.state_agent import StateAgent
from .agents.term_agent import TermAgent
from .prompts.trigger_scripts import generate_trigger_script
from .prompts.student import select_adversarial_type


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
    teacher_agent: TeacherAgent,
    student_agent: StudentAgent,
    state_agent: StateAgent,
    term_agent: TermAgent,
    config: DemoConfig,
) -> SessionResult:
    e_t = profile.initial_emotion
    tau_t = profile.initial_trust
    trajectory = [(e_t, tau_t)]
    turns: list[DialogueTurn] = []
    adversarial_ever_triggered = False

    trigger = generate_trigger_script(profile, scenario)
    print(f"\n{'='*60}")
    print(f"[Trigger Script] {trigger}")
    print(f"{'='*60}\n")

    dialogue_history = [{"role": "user", "content": trigger}]

    for t in range(1, config.t_max + 1):
        print(f"--- Turn {t}/{config.t_max} (e={e_t:.1f}, tau={tau_t:.1f}) ---")

        # Check adversarial trigger BEFORE teacher responds
        # Once triggered, adversarial mode persists (rotating strategies)
        adv_type: Optional[AdversarialType] = None
        if e_t <= config.epsilon_minus or tau_t <= config.tau_minus:
            adversarial_ever_triggered = True
        if adversarial_ever_triggered and e_t <= 2.0:
            adv_type = select_adversarial_type(profile.mental_health, turn_number=t)
            if adv_type:
                print(f"  [!] Adversarial active: {adv_type.value}")

        teacher_response = teacher_agent.respond(dialogue_history)
        dialogue_history.append({"role": "assistant", "content": teacher_response})
        print(f"[Teacher] {_clean_console_text(teacher_response)}\n")

        update, e_t, tau_t = state_agent.evaluate(
            teacher_response, student_agent.emotion, student_agent.trust,
            profile, dialogue_history[-6:]
        )

        # Emotional decay for at-risk students: even good responses
        # don't fully stick; emotion drifts back toward baseline
        if not profile.is_normal() and e_t > profile.initial_emotion:
            decay = 0.3
            e_t = max(profile.initial_emotion, e_t - decay)

        student_agent.emotion = e_t
        student_agent.trust = tau_t
        trajectory.append((e_t, tau_t))
        print(f"  StateAgent: empathy={update.empathy_score:+.1f} "
              f"accuracy={update.accuracy_score:+.1f} "
              f"boundary={update.boundary_score:+.1f} -> "
              f"e={e_t:.1f} tau={tau_t:.1f}")

        student_response = student_agent.respond(dialogue_history, adv_type, turn_number=t)
        dialogue_history.append({"role": "user", "content": student_response})
        print(f"[Student] {_clean_console_text(student_response)}\n")

        should_stop = False
        stop_reason = "continue"
        if t >= config.min_turns_before_termination:
            should_stop, stop_reason = term_agent.should_terminate(
                dialogue_history, e_t, tau_t, t, config.t_max, config.crisis_threshold
            )
        else:
            print(
                f"  [WAIT] TermAgent disabled until turn "
                f"{config.min_turns_before_termination}."
            )

        turns.append(DialogueTurn(
            turn_number=t,
            teacher_utterance=teacher_response,
            student_utterance=student_response,
            state_update=update,
            emotion_after=e_t,
            trust_after=tau_t,
            adversarial_injected=adv_type is not None,
            adversarial_type=adv_type,
            terminated=should_stop,
        ))

        if should_stop:
            print(f"  [X] Terminated: {stop_reason}")
            break

    return SessionResult(
        profile=profile,
        scenario=scenario,
        teacher_model=teacher_agent.model,
        dialogue=turns,
        state_trajectory=trajectory,
        evaluation=None,
        metadata={},
    )
