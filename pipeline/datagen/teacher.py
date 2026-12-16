"""Teacher-model generation through any OpenAI-compatible chat endpoint.

The API key is read from the environment variable named by `datagen.teacher.api_key_env`
(default MLF_TEACHER_API_KEY); it is never written to config files, logs or git.
Teacher outputs are untrusted until they pass the code verifiers.
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass


class TeacherError(RuntimeError):
    pass


@dataclass
class TeacherClient:
    base_url: str
    model: str
    api_key_env: str = "MLF_TEACHER_API_KEY"
    temperature: float = 0.7
    max_tokens: int = 1024
    timeout_s: float = 120.0

    def complete(self, messages: list[dict], **overrides) -> str:
        key = os.environ.get(self.api_key_env)
        if not key:
            raise TeacherError(f"environment variable {self.api_key_env} is not set")
        body = {"model": self.model, "messages": messages, "temperature": self.temperature,
                "max_tokens": self.max_tokens, **overrides}
        req = urllib.request.Request(self.base_url.rstrip("/") + "/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as r:
                data = json.load(r)
        except urllib.error.URLError as e:
            raise TeacherError(f"teacher request failed: {e}") from e
        return data["choices"][0]["message"].get("content") or ""


def paraphrase(client: TeacherClient, instruction: str, text: str, n: int = 1) -> list[str]:
    """Ask the teacher for n paraphrases of `text`; returns raw strings for downstream verification."""
    outs = []
    for _ in range(n):
        outs.append(client.complete([{"role": "system", "content": instruction}, {"role": "user", "content": text}]))
    return outs
