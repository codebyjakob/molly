"""JSON-returning LLM calls through any OpenAI-compatible chat-completions endpoint (OpenAI, NVIDIA
Build, vLLM, Ollama, a university proxy, ...), with an on-disk cache and a thread pool.

    llm = LLM(cache="runs/llm.jsonl")             # endpoint, key and model from the environment
    llm.json('Return {"answer": ...} for ...')    # -> dict
    llm.map(prompts)                               # many requests in parallel

The endpoint follows the first API key set in the environment (`ENDPOINTS`); `OPENAI_BASE_URL`
(e.g. a local vLLM) and `MOLLY_LLM_MODEL` override the URL and model. Every distinct request is
answered once and kept in the cache, so the pipelines that generate text banks or judge thousands
of answers can be rerun and resumed without paying twice.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ENDPOINTS = {  # API-key variable -> (base URL, default model)
    "OPENAI_API_KEY": (None, "gpt-5-mini"),  # None: $OPENAI_BASE_URL or api.openai.com
    "NVIDIA_API_KEY": ("https://integrate.api.nvidia.com/v1", "nvidia/nemotron-3.5-super-vl-120b-a12b"),
}


class LLM:
    def __init__(
        self,
        model: str | None = None,
        cache: str | Path | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        workers: int = 16,
        temperature: float | None = None,  # None: the endpoint's default (reasoning models need it)
        attempts: int = 3,
    ) -> None:
        from openai import OpenAI

        env = next((k for k in ENDPOINTS if os.environ.get(k)), "OPENAI_API_KEY")
        default_url, default_model = ENDPOINTS[env]
        self.model = model or os.environ.get("MOLLY_LLM_MODEL", default_model)
        base_url = base_url or os.environ.get("OPENAI_BASE_URL") or default_url
        # Free tiers queue or rate-limit bursts: retry with backoff rather than fail a long run.
        self.client = OpenAI(base_url=base_url, api_key=api_key or os.environ.get(env), max_retries=8)
        self.workers, self.temperature, self.attempts = workers, temperature, attempts
        self.cache_path = Path(cache) if cache else None
        self._cache: dict[str, dict] = {}
        self._lock = threading.Lock()
        if self.cache_path and self.cache_path.exists():
            for line in self.cache_path.read_text().splitlines():
                entry = json.loads(line)
                self._cache[entry["key"]] = entry["value"]

    def json(self, prompt: str, system: str | None = None, variant: int = 0) -> dict:
        """One JSON object answering `prompt` (`variant` asks the same prompt again, uncached)."""
        key = hashlib.sha1(json.dumps([self.model, system, prompt, self.temperature, variant]).encode()).hexdigest()
        if key in self._cache:
            return self._cache[key]
        messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
        extra = {} if self.temperature is None else {"temperature": self.temperature}
        for attempt in range(self.attempts):
            reply = self.client.chat.completions.create(
                model=self.model, messages=messages, response_format={"type": "json_object"}, **extra
            )
            try:
                value = json.loads(reply.choices[0].message.content)
                break
            except json.JSONDecodeError, TypeError:
                if attempt + 1 == self.attempts:
                    raise
        with self._lock:
            self._cache[key] = value
            if self.cache_path:
                self.cache_path.parent.mkdir(parents=True, exist_ok=True)
                with self.cache_path.open("a") as f:
                    f.write(json.dumps({"key": key, "value": value}) + "\n")
        return value

    def map(self, prompts: Sequence[str], system: str | None = None, variants: Sequence[int] = ()) -> list[dict]:
        variants = variants or [0] * len(prompts)
        with ThreadPoolExecutor(self.workers) as pool:
            return list(pool.map(lambda pv: self.json(pv[0], system, pv[1]), zip(prompts, variants, strict=True)))
