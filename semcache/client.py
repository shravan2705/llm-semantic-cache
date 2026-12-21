"""Put the cache in front of a model: one `ask()` that checks the cache first and records savings."""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Dict, Optional

from .cache import Lookup, SemanticCache, namespace
from .llm import SYSTEM, cost


@dataclass
class Answer:
    text: str
    cached: bool
    lookup: Lookup
    latency_ms: float
    input_tokens: int = 0
    output_tokens: int = 0
    source_intent: Optional[str] = None     # offline only: which intent produced the text (for scoring)


class CachedLLM:
    def __init__(self, llm, cache: SemanticCache, system: str = SYSTEM, model: str = "", user: str = ""):
        self.llm, self.cache, self.system = llm, cache, system
        self.ns = namespace(model or getattr(llm, "model", llm.label), system, user)
        self.totals = {"llm_calls": 0, "input_tokens": 0, "output_tokens": 0, "tokens_saved": 0,
                       "cost": 0.0, "cost_saved": 0.0, "latency_ms": 0.0, "latency_saved_ms": 0.0}

    def ask(self, prompt: str) -> Answer:
        t0 = time.perf_counter()
        found = self.cache.lookup(prompt, self.ns)
        if found.hit:
            ms = (time.perf_counter() - t0) * 1000
            m: Dict[str, Any] = found.entry.meta
            self.totals["tokens_saved"] += m["input_tokens"] + m["output_tokens"]
            self.totals["cost_saved"] += cost(m["input_tokens"], m["output_tokens"])
            self.totals["latency_saved_ms"] += m["latency_ms"] - ms
            self.totals["latency_ms"] += ms
            return Answer(found.entry.response, True, found, ms, source_intent=m.get("intent"))
        r = self.llm.complete(self.system, prompt)
        lookup_ms = (time.perf_counter() - t0) * 1000 if "intent" in r else 0.0
        ms = r["latency_ms"] + lookup_ms
        self.totals["llm_calls"] += 1
        self.totals["input_tokens"] += r["input_tokens"]
        self.totals["output_tokens"] += r["output_tokens"]
        self.totals["cost"] += cost(r["input_tokens"], r["output_tokens"])
        self.totals["latency_ms"] += ms
        if r.get("cacheable", True):            # never cache refusals, truncations or "I don't know"
            self.cache.store(prompt, r["text"], self.ns, input_tokens=r["input_tokens"],
                             output_tokens=r["output_tokens"], latency_ms=r["latency_ms"], intent=r.get("intent"))
        return Answer(r["text"], False, found, ms, r["input_tokens"], r["output_tokens"], r.get("intent"))
