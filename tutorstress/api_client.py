"""Minimal OpenAI-compatible chat-completions client."""

from __future__ import annotations

import json
import re

import requests

from tutorstress.config import APIConfig


class LLMClient:
    def __init__(self, api_config: APIConfig):
        self.config = api_config
        self.session = requests.Session()
        self.session.trust_env = api_config.trust_env
        self.session.headers.update(
            {
                "Authorization": f"Bearer {api_config.api_key}",
                "Content-Type": "application/json",
            }
        )
        self.total_calls = 0
        self.total_tokens = 0

    def chat_completion(
        self,
        messages: list[dict],
        model: str,
        temperature: float = 0.7,
    ) -> str:
        response = self.session.post(
            self.config.base_url,
            json={"model": model, "messages": messages, "temperature": temperature},
            timeout=self.config.timeout,
        )
        response.raise_for_status()
        body = response.json()
        self.total_calls += 1
        usage = body.get("usage") or {}
        self.total_tokens += int(usage.get("total_tokens") or 0)
        return body["choices"][0]["message"]["content"]


def parse_json_response(text: str) -> dict:
    cleaned = str(text or "").strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        value = json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if not match:
            raise
        value = json.loads(match.group(0))
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object from the model.")
    return value
