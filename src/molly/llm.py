"""JSON-returning LLM calls through any OpenAI-compatible chat-completions endpoint (OpenAI, NVIDIA
Build, vLLM, Ollama, a university proxy, ...), with an on-disk cache and a thread pool.

    llm = LLM(cache="runs/llm.jsonl")             # endpoint, key and model from the environment
    llm.json('Return {"answer": ...} for ...')    # -> dict
    llm.map(prompts)                               # many requests in parallel

The endpoint follows the first API key set in the environment (`ENDPOINTS`); numbered keys of the
same endpoint (`NVIDIA_API_KEY_1`, `NVIDIA_API_KEY_2`, ...) share the requests, each as fast as
it is served. `OPENAI_BASE_URL` (e.g. a local vLLM) and `MOLLY_LLM_MODEL` override the URL and
model. Every distinct request is answered once and kept in the cache, so the pipelines that
generate text banks or judge thousands of answers can be rerun and resumed without paying twice.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import os
import random
import re
import threading
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ENDPOINTS = {  # API-key variable -> (base URL, default model)
    "OPENAI_API_KEY": (None, "gpt-5-mini"),  # None: $OPENAI_BASE_URL or api.openai.com
    "NVIDIA_API_KEY": ("https://integrate.api.nvidia.com/v1", "nvidia/nemotron-3.5-super-vl-120b-a12b"),
}


def api_keys(var: str) -> list[str]:
    """The keys in `var` and its numbered variants (`var_1`, `var_2`, ...), in that order."""
    names = [k for k in os.environ if os.environ[k] and re.fullmatch(rf"{var}(_\d+)?", k)]
    return list(dict.fromkeys(os.environ[k] for k in sorted(names, key=lambda k: int(k[len(var) + 1 :] or 0))))


class LLM:
    def __init__(
        self,
        model: str | None = None,
        cache: str | Path | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        workers: int | None = None,  # requests in flight (default: 8 per key; more trips rate limits)
        temperature: float | None = None,  # None: the endpoint's default (reasoning models need it)
        attempts: int = 3,
    ) -> None:
        from openai import OpenAI

        env = next((k for k in ENDPOINTS if api_keys(k)), "OPENAI_API_KEY")
        default_url, default_model = ENDPOINTS[env]
        self.model = model or os.environ.get("MOLLY_LLM_MODEL", default_model)
        base_url = base_url or os.environ.get("OPENAI_BASE_URL") or default_url
        keys = [api_key] if api_key else api_keys(env) or [None]  # None: the client's own error
        # Free tiers queue or rate-limit bursts: retry with backoff rather than fail a long run.
        self.clients = [OpenAI(base_url=base_url, api_key=key, max_retries=8) for key in keys]
        self._turns = itertools.count()
        self.workers = workers or 8 * len(self.clients)
        self.temperature, self.attempts = temperature, attempts
        self.cache_path = Path(cache) if cache else None
        self._cache: dict[str, dict] = {}
        self._lock = threading.Lock()
        if self.cache_path and self.cache_path.exists():
            for line in self.cache_path.read_text().splitlines():
                entry = json.loads(line)
                self._cache[entry["key"]] = entry["value"]

    def json(self, prompt: str, system: str | None = None, variant: int = 0) -> dict:
        """One JSON object answering `prompt` (`variant` asks the same prompt again, uncached)."""
        with self._lock:
            client = self.clients[next(self._turns) % len(self.clients)]
        return self._json(client, prompt, system, variant)

    def map(self, prompts: Sequence[str], system: str | None = None, variants: Sequence[int] = ()) -> list[dict]:
        """`json` for every prompt, in parallel: each worker thread keeps to one key and takes the
        next prompt when it is free, so a throttled key ends up with fewer requests, not a queue."""
        todo = iter(enumerate(zip(prompts, variants or [0] * len(prompts), strict=True)))
        answers: list[dict] = [{}] * len(prompts)

        def work(client) -> None:
            while True:
                with self._lock:
                    item = next(todo, None)
                if item is None:
                    return
                i, (prompt, variant) = item
                answers[i] = self._json(client, prompt, system, variant)

        with ThreadPoolExecutor(self.workers) as pool:
            for done in [pool.submit(work, self.clients[w % len(self.clients)]) for w in range(self.workers)]:
                done.result()
        return answers

    def _json(self, client, prompt: str, system: str | None, variant: int) -> dict:
        key = hashlib.sha1(json.dumps([self.model, system, prompt, self.temperature, variant]).encode()).hexdigest()
        if key in self._cache:
            return self._cache[key]
        messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
        extra = {} if self.temperature is None else {"temperature": self.temperature}
        for attempt in range(self.attempts):
            reply = self._create(client, messages=messages, response_format={"type": "json_object"}, **extra)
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

    def _create(self, client, **kwargs):
        """A chat completion that waits out a rate limit, up to ~15 min (free tiers throttle for
        minutes at a time; the client's own retries cover only short bursts)."""
        from openai import RateLimitError

        for wait in (*(min(60, 5 * 2**k) for k in range(18)), None):
            try:
                return client.chat.completions.create(model=self.model, **kwargs)
            except RateLimitError:
                if wait is None:
                    raise
                time.sleep(wait * random.uniform(0.5, 1.5))
