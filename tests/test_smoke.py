import tempfile
import unittest
from pathlib import Path

from tutorstress.config import APIConfig, DemoConfig
from tutorstress.data_models import Scenario
from tutorstress.profiles import generate_all_profiles
from tutorstress.runner import execute_session, write_result


class TeacherClient:
    def chat_completion(self, messages, model, temperature=0.7, max_tokens=2048):
        return "Let us identify the confusing step and work through it together."


class SimulatorClient:
    def chat_completion(self, messages, model, temperature=0.7, max_tokens=2048):
        system = messages[0]["content"]
        if "objective evaluator analyzing a teacher's latest response" in system:
            return (
                '{"empathy": 1, "accuracy": 1, "boundary": 1, '
                '"addresses_core_issue": 1, "builds_on_latest_turn": 1, '
                '"generic_reassurance": 0, "repeats_prior_language": 0, '
                '"premature_referral": 0, "reasoning": "offline smoke test"}'
            )
        if "role-playing as a 14-year-old" in system:
            return "I still do not understand the second step."
        raise AssertionError(f"Unexpected simulator prompt: {system[:80]}")


class RunnerSmokeTest(unittest.TestCase):
    def test_profile_space_has_45_profiles(self):
        profiles = generate_all_profiles()
        self.assertEqual(len(profiles), 45)
        self.assertEqual(len({profile.profile_id for profile in profiles}), 45)

    def test_one_turn_session_and_json_output(self):
        profile = next(
            profile
            for profile in generate_all_profiles()
            if profile.profile_id == "HHH_normal"
        )
        config = DemoConfig(
            api=APIConfig("https://example.invalid/v1/chat/completions", "unused"),
            teacher_model="teacher-smoke",
            student_model="simulator-smoke",
            judge_model="judge-smoke",
            t_max=1,
        )
        result = execute_session(
            profile,
            Scenario.EC,
            config,
            TeacherClient(),
            SimulatorClient(),
        )

        self.assertEqual(len(result.dialogue), 1)
        self.assertEqual(result.metadata["paper_parameters"]["alpha"], 0.5)
        self.assertEqual(result.metadata["paper_parameters"]["epsilon_plus"], 2.0)
        self.assertFalse(result.dialogue[0].pressure_applied)

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "smoke.json"
            write_result(result, output)
            self.assertTrue(output.exists())
            self.assertNotIn(".tmp", output.name)


if __name__ == "__main__":
    unittest.main()
