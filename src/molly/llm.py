"""JSON-returning LLM calls through Claude on Amazon Bedrock or any OpenAI-compatible chat-completions
endpoint (OpenAI, NVIDIA Build, Gemini, Vertex AI, vLLM, Ollama, a university proxy, ...), with an
on-disk cache, a thread pool and an optional spending cap.

    llm = LLM(cache="runs/llm.jsonl")             # endpoint, key and model from the environment
    llm.json('Return {"answer": ...} for ...')    # -> dict
    llm.map(prompts)                               # many requests in parallel

The endpoint follows the first API key set in the environment (`ENDPOINTS`), or the one named by
`MOLLY_LLM_ENDPOINT`. The paid ones are never picked implicitly: `AWS_BEARER_TOKEN_BEDROCK`,
`GEMINI_API_KEY`, and `GOOGLE_CLOUD_PROJECT` for Vertex AI, which authenticates with gcloud's
application-default credentials and defaults to gcloud's project. Numbered keys of the same endpoint
(`NVIDIA_API_KEY_1`, `NVIDIA_API_KEY_2`, ...) share the requests, each as fast as it is served.
`OPENAI_BASE_URL` (e.g. a local vLLM) and `MOLLY_LLM_MODEL` override the URL and model. A Bedrock
API key (`AWS_BEARER_TOKEN_BEDROCK`) calls Claude through the Messages API in `AWS_REGION` (default
us-east-1), thinking off; other models think as little as they allow (`MODEL_FIELDS`).
`MOLLY_LLM_BUDGET` (USD) stops a process from spending more on models with known prices (`PRICES`).
`MOLLY_LLM_OFFLINE=<file>` calls no endpoint at all: answers come from the cache only, and every
prompt the cache lacks is appended to `<file>` (JSON lines: `key`, `prompt`, `system`) and answered
with `{}` for now. Whoever answers those prompts (e.g. a person or an agent with another model)
appends `{"key": ..., "value": {...}}` lines to the cache (`add_answers`), and a rerun finds them.
Every distinct request is answered once and kept in the cache, so the pipelines that generate text
banks or judge thousands of answers can be rerun and resumed without paying twice.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import os
import random
import re
import subprocess
import sys
import threading
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ENDPOINTS = {  # API-key variable -> (base URL, default model); the first variable set wins
    "AWS_BEARER_TOKEN_BEDROCK": ("https://bedrock-mantle.{region}.api.aws/anthropic", "anthropic.claude-haiku-5-5"),
    "OPENAI_API_KEY": (None, "gpt-5-mini"),  # None: $OPENAI_BASE_URL or api.openai.com
    "NVIDIA_API_KEY": ("https://integrate.api.nvidia.com/v1", "nvidia/nemotron-3.5-super-vl-120b-a12b"),
    "GEMINI_API_KEY": ("https://generativelanguage.googleapis.com/v1beta/openai/", "gemini-3.8-flash"),
    "GOOGLE_CLOUD_PROJECT": ("https://aiplatform.googleapis.com/v1/projects/{project}/locations/global/endpoints/openapi",
                             "deepseek-ai/deepseek-v4.1-flash-maas"),
}  # fmt: skip
MODEL_FIELDS = {  # extra chat-completions fields per model: the least thinking each accepts
    "gemini-3.8-flash": {"reasoning_effort": "low"},  # can't be turned off; low is its minimum
    "google/gemini-3.5-flash-lite": {"reasoning_effort": "minimal"},
    "nvidia/nemotron-3.5-super-vl-120b-a12b": {"extra_body": {"chat_template_kwargs": {"enable_thinking": False}}},
    "deepseek-ai/deepseek-v4.1-flash-maas": {"extra_body": {"chat_template_kwargs": {"thinking": False}}},
    "deepseek-ai/deepseek-v4.1-flash-1017-maas": {"extra_body": {"chat_template_kwargs": {"thinking": False}}},
}
# Paid, no free fallback: only through $MOLLY_LLM_ENDPOINT (a key left in `.env` must not start a bill).
EXPLICIT = {"AWS_BEARER_TOKEN_BEDROCK", "GEMINI_API_KEY", "GOOGLE_CLOUD_PROJECT"}
GOOGLE_CLOUD = {"GOOGLE_CLOUD_PROJECT"}  # the variable names a project; requests carry a gcloud access token
MESSAGES_API = {"AWS_BEARER_TOKEN_BEDROCK"}  # Claude's Messages API; the others speak chat completions
PRICES = {  # USD per 1M input / output tokens (output includes thinking)
    "anthropic.claude-haiku-5-5": (0.10, 0.50),  # prompts up to 100K tokens
    "gemini-3.8-flash": (0.75, 3.75),  # introductory, through 2026-12-31 ($1.50 / $7.50 after)
    "google/gemini-3.5-flash-lite": (0.30, 2.50),
    "deepseek-ai/deepseek-v4.1-flash-maas": (0.30, 1.20),
    "deepseek-ai/deepseek-v4.1-flash-1017-maas": (0.30, 1.20),  # (assumed as the above; not checked)
}
JSON_ONLY = "Answer with one JSON object and nothing else."

_spent = {"usd": 0.0, "calls": 0, "input_tokens": 0, "output_tokens": 0, "unanswered": 0}  # this process
_spent_lock = threading.Lock()


class BudgetExceeded(RuntimeError):
    pass


def spent() -> dict:
    """What this process's requests have cost so far (models in `PRICES` only)."""
    with _spent_lock:
        return dict(_spent)


def _gcloud(*args: str) -> str:
    return subprocess.run(["gcloud", *args], capture_output=True, text=True, check=True).stdout.strip()


def _gcloud_token() -> str:
    try:
        return _gcloud("auth", "application-default", "print-access-token")
    except subprocess.CalledProcessError:
        return _gcloud("auth", "print-access-token")


def api_keys(var: str) -> list[str]:
    """The keys in `var` and its numbered variants (`var_1`, `var_2`, ...), in that order."""
    names = [k for k in os.environ if os.environ[k] and re.fullmatch(rf"{var}(_\d+)?", k)]
    return list(dict.fromkeys(os.environ[k] for k in sorted(names, key=lambda k: int(k[len(var) + 1 :] or 0))))


def add_answers(cache: str | Path, answers: dict[str, dict]) -> int:
    """Append answers (`key` -> JSON object, keys as `MOLLY_LLM_OFFLINE` wrote them) to an LLM cache,
    skipping keys it already has. Returns how many were added."""
    cache = Path(cache)
    have = set()
    if cache.exists():
        have = {json.loads(line)["key"] for line in cache.read_text().splitlines() if line}
    new = {k: v for k, v in answers.items() if k not in have and isinstance(v, dict) and v}
    cache.parent.mkdir(parents=True, exist_ok=True)
    with cache.open("a") as f:
        f.writelines(json.dumps({"key": k, "value": v}) + "\n" for k, v in new.items())
    return len(new)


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
        budget: float | None = None,  # USD this process may spend (default: $MOLLY_LLM_BUDGET, else no cap)
    ) -> None:
        self.offline = Path(os.environ["MOLLY_LLM_OFFLINE"]) if os.environ.get("MOLLY_LLM_OFFLINE") else None
        self.temperature, self.attempts = temperature, attempts
        self.cache_path = Path(cache) if cache else None
        self._cache: dict[str, dict] = {}
        self._lock = threading.Lock()
        if self.cache_path and self.cache_path.exists():
            for line in self.cache_path.read_text().splitlines():
                entry = json.loads(line)
                self._cache[entry["key"]] = entry["value"]
        self._turns = itertools.count()
        self.budget = None
        if self.offline is not None:
            self.model = model or os.environ.get("MOLLY_LLM_MODEL", "gpt-6-luna")
            self.request_fields, self.clients, self.workers = {}, [None], workers or 1
            self.messages_api = self.google_cloud = False
            self._pending: set[str] = set()
            if self.offline.exists():
                self._pending = {json.loads(line)["key"] for line in self.offline.read_text().splitlines() if line}
            return
        implicit = (k for k in ENDPOINTS if k not in EXPLICIT and api_keys(k))
        env = os.environ.get("MOLLY_LLM_ENDPOINT") or next(implicit, "OPENAI_API_KEY")
        default_url, default_model = ENDPOINTS[env]
        self.model = model or os.environ.get("MOLLY_LLM_MODEL", default_model)
        self.request_fields = MODEL_FIELDS.get(self.model, {})
        keys = [api_key] if api_key else api_keys(env) or [None]  # None: the client's own error
        self.messages_api = env in MESSAGES_API
        # Free tiers queue or rate-limit bursts: retry with backoff rather than fail a long run.
        if self.messages_api:
            from anthropic import Anthropic, RateLimitError

            base_url = base_url or default_url.format(region=os.environ.get("AWS_REGION", "us-east-1"))
            self.clients = [Anthropic(base_url=base_url, api_key=key, max_retries=8) for key in keys]
        elif env in GOOGLE_CLOUD:
            from openai import OpenAI, RateLimitError

            base_url = base_url or default_url.format(project=keys[0] or _gcloud("config", "get-value", "project"))
            token, self._token_time = _gcloud_token(), time.time()
            self.clients = [OpenAI(base_url=base_url, api_key=token, max_retries=8)]
        else:
            from openai import OpenAI, RateLimitError

            base_url = base_url or os.environ.get("OPENAI_BASE_URL") or default_url
            self.clients = [OpenAI(base_url=base_url, api_key=key, max_retries=4, timeout=45.0) for key in keys]
        self._rate_limited = RateLimitError
        self.google_cloud = env in GOOGLE_CLOUD
        env_budget = os.environ.get("MOLLY_LLM_BUDGET")
        self.budget = budget if budget is not None else float(env_budget) if env_budget else None
        self.workers = workers or 8 * len(self.clients)

    def json(self, prompt: str, system: str | None = None, variant: int = 0) -> dict:
        """One JSON object answering `prompt` (`variant` asks the same prompt again, uncached). A prompt
        never answered in JSON comes back as `{}`, uncached and counted in `spent()["unanswered"]`, so
        one bad reply cannot sink a run of thousands."""
        with self._lock:
            client = self.clients[next(self._turns) % len(self.clients)]
        return self._json(client, prompt, system, variant)

    def map(self, prompts: Sequence[str], system: str | None = None, variants: Sequence[int] = ()) -> list[dict]:
        """`json` for every prompt, in parallel: each worker thread keeps to one key and takes the
        next prompt when it is free, so a throttled key ends up with fewer requests, not a queue."""
        requests = list(zip(prompts, variants or [0] * len(prompts), strict=True))
        indices = {request: i for i, request in enumerate(dict.fromkeys(requests))}
        todo = iter(indices.items())
        answers: list[dict] = [{} for _ in indices]

        def work(client) -> None:
            while True:
                with self._lock:
                    item = next(todo, None)
                if item is None:
                    return
                (prompt, variant), i = item
                answers[i] = self._json(client, prompt, system, variant)

        with ThreadPoolExecutor(self.workers) as pool:
            for done in [pool.submit(work, self.clients[w % len(self.clients)]) for w in range(self.workers)]:
                done.result()
        return [answers[indices[request]] for request in requests]

    def _json(self, client, prompt: str, system: str | None, variant: int) -> dict:
        key = hashlib.sha1(json.dumps([self.model, system, prompt, self.temperature, variant]).encode()).hexdigest()
        if key in self._cache:
            return self._cache[key]
        if getattr(self, "offline", None) is not None:
            with self._lock:
                if key not in self._pending:
                    self._pending.add(key)
                    self.offline.parent.mkdir(parents=True, exist_ok=True)
                    with self.offline.open("a") as f:
                        f.write(json.dumps({"key": key, "prompt": prompt, "system": system}) + "\n")
            with _spent_lock:
                _spent["unanswered"] += 1
            return {}
        decoder = json.JSONDecoder()
        for _ in range(self.attempts):
            text = self._complete(client, prompt, system) or ""
            # Providers may wrap the object in prose or a code fence. Only the outermost object is
            # the answer: when it is cut short, an object nested in it parses but is not one.
            start = text.find("{")
            if start < 0:
                continue
            try:
                value, _ = decoder.raw_decode(text, start)
                break
            except json.JSONDecodeError:
                continue
        else:
            with _spent_lock:
                _spent["unanswered"] += 1
            print(f"LLM: no JSON after {self.attempts} attempts for: {prompt[:80]!r}", file=sys.stderr, flush=True)
            return {}
        with self._lock:
            self._cache[key] = value
            if self.cache_path:
                self.cache_path.parent.mkdir(parents=True, exist_ok=True)
                with self.cache_path.open("a") as f:
                    f.write(json.dumps({"key": key, "value": value}) + "\n")
        return value

    def _complete(self, client, prompt: str, system: str | None) -> str:
        """The reply text to one prompt, its cost counted against the budget."""
        if self.budget is not None and spent()["usd"] >= self.budget:
            raise BudgetExceeded(f"LLM budget of ${self.budget:.2f} reached: {spent()}")
        extra = {**self.request_fields, **({} if self.temperature is None else {"temperature": self.temperature})}
        if self.google_cloud:
            self._refresh_token()
        if self.messages_api:
            reply = self._create(
                client.messages.create,
                max_tokens=1024,
                system=JSON_ONLY if system is None else f"{system}\n\n{JSON_ONLY}",
                messages=[{"role": "user", "content": prompt}],
                thinking={"type": "disabled"},
                **extra,
            )
            self._charge(reply.usage.input_tokens or 0, reply.usage.output_tokens or 0)
            return "".join(block.text for block in reply.content if block.type == "text")
        messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
        reply = self._create(
            client.chat.completions.create, messages=messages, response_format={"type": "json_object"}, **extra
        )
        if usage := reply.usage:
            prompt_tokens, total = usage.prompt_tokens, usage.total_tokens
            output = total - prompt_tokens if total is not None and prompt_tokens is not None else None
            reported_output = getattr(usage, "completion_tokens", None) or 0
            self._charge(prompt_tokens or 0, max(0, reported_output if output is None else output))
        return (reply.choices[0].message.content or "") if reply.choices else ""

    def _refresh_token(self, force: bool = False) -> None:
        """A fresh gcloud access token for the clients every 30 min (or immediately on 401)."""
        with self._lock:
            if force or time.time() - self._token_time > 1800:
                token = _gcloud_token()
                for client in self.clients:
                    client.api_key = token
                self._token_time = time.time()

    def _charge(self, input_tokens: int, output_tokens: int) -> None:
        price_in, price_out = PRICES.get(self.model, (0.0, 0.0))
        with _spent_lock:
            _spent["usd"] += (input_tokens * price_in + output_tokens * price_out) / 1e6
            _spent["calls"] += 1
            _spent["input_tokens"] += input_tokens
            _spent["output_tokens"] += output_tokens

    def _create(self, create, **kwargs):
        """A completion that waits out a rate limit, up to ~15 min (free tiers throttle for minutes
        at a time; the client's own retries cover only short bursts)."""
        for wait in (*(min(60, 5 * 2**k) for k in range(18)), None):
            try:
                return create(model=self.model, **kwargs)
            except Exception as e:
                if self.google_cloud and (
                    "authentication" in type(e).__name__.lower() or "401" in str(e) or "UNAUTHENTICATED" in str(e)
                ):
                    self._refresh_token(force=True)
                    if wait is not None:
                        time.sleep(2.0)
                        continue
                if wait is None or not (
                    isinstance(e, self._rate_limited) or "timeout" in type(e).__name__.lower() or "connection" in type(e).__name__.lower()
                ):
                    raise
                time.sleep(wait * random.uniform(0.5, 1.5))
