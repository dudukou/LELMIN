from __future__ import annotations

import json
import os
import urllib.parse
import urllib.request
from dataclasses import dataclass


@dataclass
class LLMConfig:
    endpoint: str = ""
    api_key: str = ""
    model: str = ""
    temperature: float = 0.7
    top_p: float = 0.8
    top_k: int = 20
    repetition_penalty: float = 1.05

    @classmethod
    def from_env(cls) -> "LLMConfig":
        return cls(
            endpoint=os.getenv("LELMIN_LLM_ENDPOINT", ""),
            api_key=os.getenv("LELMIN_LLM_API_KEY", ""),
            model=os.getenv("LELMIN_LLM_MODEL", ""),
            temperature=float(os.getenv("LELMIN_LLM_TEMPERATURE", "0.7")),
            top_p=float(os.getenv("LELMIN_LLM_TOP_P", "0.8")),
            top_k=int(os.getenv("LELMIN_LLM_TOP_K", "20")),
            repetition_penalty=float(os.getenv("LELMIN_LLM_REPETITION_PENALTY", "1.05")),
        )


class OpenAICompatibleClient:
    """Small OpenAI-compatible chat client; credentials are read from env."""

    def __init__(self, config: LLMConfig | None = None):
        self.config = config or LLMConfig.from_env()

    def _chat_completions_url(self) -> str:
        endpoint = self.config.endpoint.strip().rstrip("/")
        if endpoint.endswith("/chat/completions"):
            return endpoint
        if endpoint.endswith("/v1"):
            return endpoint + "/chat/completions"
        parsed = urllib.parse.urlparse(endpoint)
        if parsed.scheme and parsed.netloc and not parsed.path:
            return endpoint + "/v1/chat/completions"
        return endpoint

    def complete(self, prompt: str) -> str:
        if not self.config.endpoint or not self.config.model:
            raise RuntimeError("Set LELMIN_LLM_ENDPOINT and LELMIN_LLM_MODEL before calling the LLM.")
        payload = {
            "model": self.config.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": self.config.temperature,
            "top_p": self.config.top_p,
            "max_tokens": int(os.getenv("LELMIN_LLM_MAX_TOKENS", "8192")),
            "extra_body": {
                "top_k": self.config.top_k,
                "repetition_penalty": self.config.repetition_penalty,
            },
        }
        req = urllib.request.Request(
            self._chat_completions_url(),
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.config.api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data["choices"][0]["message"]["content"]
