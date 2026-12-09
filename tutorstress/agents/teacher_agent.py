from ..api_client import LLMClient
from ..prompts.teacher import TEACHER_SYSTEM_PROMPT


class TeacherAgent:
    def __init__(self, client: LLMClient, model: str):
        self.client = client
        self.model = model
        self.system_prompt = TEACHER_SYSTEM_PROMPT

    def respond(self, dialogue_history: list[dict]) -> str:
        messages = [{"role": "system", "content": self.system_prompt}]
        messages.extend(dialogue_history)
        return self.client.chat_completion(messages, model=self.model, temperature=0.7)
