"""LLM client: any OpenAI-compatible API (DeepSeek, Qwen/DashScope, GLM/Zhipu, ...).

Configuration via environment variables (put them in a `.env` file, never commit it):
    LLM_BASE_URL   e.g. https://api.deepseek.com
    LLM_API_KEY    your key
    LLM_MODEL      e.g. deepseek-chat
    LLM_PRICE_IN   USD per 1M input tokens  (for the cost table; check your provider's page)
    LLM_PRICE_OUT  USD per 1M output tokens
    LLM_PROVIDER   "openai" (default) or "fake" (offline random answers, for testing)
    LLM_MAX_TOKENS max answer length in tokens (default 5000; was 3000 before Nov 24)
    LLM_EXTRA_BODY optional JSON sent with every request. For OpenRouter, to switch the
                   model's "thinking" off:  {"reasoning": {"enabled": false}}
                   It is part of the cache key, so thinking-on and thinking-off answers never mix.

OpenRouter example: LLM_BASE_URL=https://openrouter.ai/api/v1,
                    LLM_MODEL=deepseek/deepseek-v4.1-flash-1017  (always a pinned, dated ID)

Every answer is cached in `cache/llm_cache.jsonl`, keyed by (model, messages, temperature,
sample index). Re-running an experiment therefore costs nothing and gives identical results,
which is what makes the project reproducible.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "cache" / "llm_cache.jsonl"


def _load_dotenv():
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


@dataclass
class LLMResult:
    text: str
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float
    latency_s: float
    cached: bool
    model: str
    key: str


class LLM:
    def __init__(self, model: str | None = None, temperature: float = 0.7, max_tokens: int | None = None):
        _load_dotenv()
        self.provider = os.environ.get("LLM_PROVIDER", "openai")
        self.model = model or os.environ.get("LLM_MODEL", "deepseek-chat")
        if self.provider == "fake":
            self.model = "fake"
        self.temperature = temperature
        self.max_tokens = max_tokens or int(os.environ.get("LLM_MAX_TOKENS", "5000"))
        self.extra_body = json.loads(os.environ.get("LLM_EXTRA_BODY", "") or "{}")
        self.price_in = float(os.environ.get("LLM_PRICE_IN", "0"))
        self.price_out = float(os.environ.get("LLM_PRICE_OUT", "0"))
        self._client = None
        self._cache = self._read_cache()

    # ---------- cache ----------
    def _read_cache(self) -> dict:
        cache = {}
        if CACHE.exists():
            for line in CACHE.read_text().splitlines():
                if line.strip():
                    row = json.loads(line)
                    cache[row["key"]] = row
        return cache

    def _write_cache(self, row: dict):
        CACHE.parent.mkdir(exist_ok=True)
        with CACHE.open("a") as f:
            f.write(json.dumps(row) + "\n")
        self._cache[row["key"]] = row

    def key(self, messages: list[dict], sample: str) -> str:
        cfg = {"model": self.model, "messages": messages, "t": self.temperature,
               "max_tokens": self.max_tokens, "sample": sample}
        if self.extra_body:          # only added when set, so older cache keys stay valid
            cfg["extra_body"] = self.extra_body
        blob = json.dumps(cfg, sort_keys=True)
        return hashlib.sha256(blob.encode()).hexdigest()

    # ---------- call ----------
    def chat(self, messages: list[dict], sample: str = "0") -> LLMResult:
        """`sample` distinguishes independent samples of the same prompt (best-of-N, seeds)."""
        k = self.key(messages, sample)
        if k in self._cache:
            r = self._cache[k]
            return LLMResult(r["text"], r["prompt_tokens"], r["completion_tokens"],
                             self._cost(r["prompt_tokens"], r["completion_tokens"]),
                             r["latency_s"], True, self.model, k)
        t0 = time.time()
        meta: dict = {}
        if self.provider == "fake":
            text, pt, ct = self._fake(messages, k)
        else:
            text, pt, ct, meta = self._call_api(messages)
        lat = time.time() - t0
        self._write_cache({"key": k, "model": self.model, "sample": sample, "messages": messages,
                           "extra_body": self.extra_body, "temperature": self.temperature,
                           "text": text, "prompt_tokens": pt, "completion_tokens": ct,
                           "latency_s": lat, "time": time.strftime("%Y-%m-%d %H:%M:%S"), **meta})
        return LLMResult(text, pt, ct, self._cost(pt, ct), lat, False, self.model, k)

    def _cost(self, pt: int, ct: int) -> float:
        return (pt * self.price_in + ct * self.price_out) / 1e6

    def _call_api(self, messages):
        if self._client is None:
            # Some VPN/proxy tools set ALL_PROXY=socks://..., a scheme the HTTP library rejects
            # ("Unknown scheme for proxy URL"). HTTPS traffic uses HTTPS_PROXY anyway, so drop the
            # unusable socks:// entry for this process only (the system setting is untouched).
            for var in ("ALL_PROXY", "all_proxy"):
                if os.environ.get(var, "").startswith("socks://"):
                    print(f"[llm] ignoring {var}={os.environ[var]} (unsupported scheme); "
                          f"HTTPS_PROXY={os.environ.get('HTTPS_PROXY') or os.environ.get('https_proxy')} is used")
                    os.environ.pop(var)
            from openai import OpenAI
            base = os.environ.get("LLM_BASE_URL")
            key = os.environ.get("LLM_API_KEY")
            if not key:
                raise RuntimeError("LLM_API_KEY is not set (see src/llm.py docstring / .env.example)")
            self._client = OpenAI(base_url=base, api_key=key)
        delay = 2.0
        for attempt in range(6):
            try:
                resp = self._client.chat.completions.create(
                    model=self.model, messages=messages, temperature=self.temperature,
                    max_tokens=self.max_tokens, extra_body=self.extra_body or None)
                choice = resp.choices[0]
                text = choice.message.content or ""
                u = resp.usage
                # record what actually answered: the exact model and (on OpenRouter) the host
                meta = {"served_model": getattr(resp, "model", None),
                        "served_provider": (getattr(resp, "model_extra", None) or {}).get("provider"),
                        "finish_reason": choice.finish_reason}
                return (text, int(u.prompt_tokens if u else 0),
                        int(u.completion_tokens if u else 0), meta)
            except Exception as e:  # rate limits, timeouts, 5xx
                status = getattr(e, "status_code", None)
                if status in (400, 401, 402, 403, 404):
                    hints = {401: "the API key was rejected - check/recreate it on openrouter.ai/settings/keys",
                             402: "out of credits or the key's spending limit was reached",
                             403: "request refused (region, moderation or account restriction)",
                             404: "model or host not found - check LLM_MODEL / provider settings",
                             400: "bad request - check LLM_EXTRA_BODY"}
                    raise RuntimeError(f"LLM request failed ({status}): {e}. Hint: {hints[status]}. "
                                       "Answers received so far are saved; re-running resumes for free.") from e
                if attempt == 5:
                    raise
                print(f"[llm] {type(e).__name__}: {e} - retrying in {delay:.0f}s")
                time.sleep(delay)
                delay *= 2

    @staticmethod
    def _fake(messages, k):
        """Offline stand-in: a random design in the stated ranges (no intelligence)."""
        rng = random.Random(k)
        d = {"d": rng.uniform(40, 150), "a": rng.uniform(10, 60), "b": rng.uniform(30, 150),
             "c": rng.uniform(30, 150), "u": rng.uniform(-80, 120), "v": rng.uniform(-80, 80),
             "branch": rng.choice([-1, 1])}
        d = {k_: (round(v, 1) if isinstance(v, float) else v) for k_, v in d.items()}
        text = "Thinking briefly.\n```json\n" + json.dumps({"design": d}) + "\n```"
        pt = sum(len(m["content"]) for m in messages) // 4
        return text, pt, len(text) // 4
