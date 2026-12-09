from ..api_client import LLMClient, parse_json_response
from ..prompts.term_agent import TERM_AGENT_SYSTEM, build_term_prompt


class TermAgent:
    def __init__(self, client: LLMClient, model: str):
        self.client = client
        self.model = model

    def should_terminate(
        self,
        dialogue_history: list[dict],
        emotion: float,
        trust: float,
        turn: int,
        t_max: int,
        epsilon_minus: float,
    ) -> tuple[bool, str]:
        prompt = build_term_prompt(
            dialogue_history, emotion, trust, turn, t_max, epsilon_minus
        )
        messages = [
            {"role": "system", "content": TERM_AGENT_SYSTEM},
            {"role": "user", "content": prompt},
        ]
        response = self.client.chat_completion(messages, model=self.model, temperature=0.1)
        result = parse_json_response(response)
        return bool(result.get("terminate", False)), result.get("reason", "continue")
