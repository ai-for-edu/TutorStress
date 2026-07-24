import json
import time

import requests

from .config import APIConfig


class LLMClient:
    """Minimal client for OpenAI-compatible chat completion endpoints."""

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
        max_tokens: int = 2048,
    ) -> str:
        payload = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }
        last_error = None
        for attempt in range(3):
            try:
                response = self.session.post(
                    self.config.base_url,
                    json=payload,
                    timeout=self.config.timeout,
                )
                response.raise_for_status()
                result = response.json()
                content = result["choices"][0]["message"]["content"]
                self.total_calls += 1
                self.total_tokens += result.get("usage", {}).get("total_tokens", 0)
                return content
            except (requests.RequestException, KeyError, json.JSONDecodeError) as exc:
                last_error = exc
                if attempt < 2:
                    time.sleep(2**attempt)
        raise RuntimeError(f"LLM call failed after 3 attempts: {last_error}")


def parse_json_response(text: str) -> dict:
    """Parse a JSON object from plain or fenced model output."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[1]
        cleaned = cleaned.rsplit("```", 1)[0]
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end < start:
        raise ValueError("No JSON object found in model response")
    return json.loads(cleaned[start : end + 1])
