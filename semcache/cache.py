"""A semantic cache: reuse an LLM answer when a new prompt *means* the same as a cached one.

    cache = SemanticCache(threshold=0.6)
    found = cache.lookup("How can I cancel the Pro subscription?", namespace=ns)
    if found.hit: answer = found.entry.response
    else:        answer = call_llm(...); cache.store(prompt, answer, namespace=ns)

Three safety rules on top of plain similarity search:
1. Namespaces: answers are only shared between calls with the same model and system prompt
   (and, for personal data, the same user). See `namespace()`.
2. The guard: a candidate above the threshold is still rejected if numbers, negation, plan, region,
   format, on/off or topic differ ("refund within 14 days" vs "within 30 days").
3. TTL and size limit, so stale answers age out and memory stays bounded (least recently used goes first).
"""
from __future__ import annotations

import hashlib
import itertools
import re
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from .embed import embed as default_embed, cosine, facts_conflict, key_facts


def namespace(model: str, system: str = "", user: str = "") -> str:
    """Cache partition key. Pass `user` when answers depend on who is asking."""
    return hashlib.sha256(f"{model}\x00{system}\x00{user}".encode()).hexdigest()[:16]


def _norm(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9']+", text.lower()))


@dataclass
class Entry:
    id: int
    prompt: str
    response: str
    namespace: str
    vec: List[float]
    facts: Dict[str, Any]
    created: float
    hits: int = 0
    meta: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Lookup:
    hit: bool
    entry: Optional[Entry] = None
    score: float = 0.0
    reason: str = ""             # why it missed, or what the guard blocked
    blocked: List[str] = field(default_factory=list)


class SemanticCache:
    def __init__(self, threshold: float = 0.6, guard: bool = True, ttl: Optional[float] = None,
                 max_entries: int = 1000, embed: Callable[[str], List[float]] = default_embed,
                 clock: Callable[[], float] = time.time):
        if not 0 < threshold <= 1:
            raise ValueError("threshold must be in (0, 1]")
        self.threshold, self.guard, self.ttl, self.max_entries = threshold, guard, ttl, max_entries
        self.embed, self.clock = embed, clock
        self.entries: "OrderedDict[int, Entry]" = OrderedDict()
        self._ids = itertools.count(1)
        self.stats = {"lookups": 0, "hits": 0, "exact_hits": 0, "misses": 0, "guard_blocks": 0, "expired": 0, "evicted": 0}

    def _expire(self) -> None:
        if self.ttl is None:
            return
        now = self.clock()
        for k in [k for k, e in self.entries.items() if now - e.created > self.ttl]:
            del self.entries[k]
            self.stats["expired"] += 1

    def lookup(self, prompt: str, namespace: str = "default") -> Lookup:
        self.stats["lookups"] += 1
        self._expire()
        pool = [e for e in self.entries.values() if e.namespace == namespace]
        norm = _norm(prompt)
        for e in pool:                                   # exact repeat: cheapest possible hit
            if _norm(e.prompt) == norm:
                return self._hit(e, 1.0, "exact match", exact=True)
        if not pool:
            self.stats["misses"] += 1
            return Lookup(False, reason="cache empty")
        vec, facts = self.embed(prompt), key_facts(prompt)
        scored = sorted(((cosine(vec, e.vec), e) for e in pool), key=lambda x: -x[0])
        blocked = []
        for score, e in scored:
            if score < self.threshold:
                break
            why = facts_conflict(facts, e.facts) if self.guard else ""
            if why:
                blocked.append(f"{e.prompt!r} ({score:.2f}): {why}")
                continue
            return self._hit(e, score, f"similar to {e.prompt!r}", blocked=blocked)
        self.stats["misses"] += 1
        if blocked:
            self.stats["guard_blocks"] += 1
            return Lookup(False, score=scored[0][0], reason="guard blocked " + "; ".join(blocked), blocked=blocked)
        return Lookup(False, score=scored[0][0],
                      reason=f"closest {scored[0][1].prompt!r} at {scored[0][0]:.2f} < {self.threshold}")

    def _hit(self, e: Entry, score: float, reason: str, exact: bool = False, blocked=None) -> Lookup:
        e.hits += 1
        self.entries.move_to_end(e.id)
        self.stats["hits"] += 1
        self.stats["exact_hits"] += exact
        return Lookup(True, e, score, reason, blocked or [])

    def store(self, prompt: str, response: str, namespace: str = "default", **meta) -> Entry:
        e = Entry(next(self._ids), prompt, response, namespace, self.embed(prompt), key_facts(prompt), self.clock(), meta=meta)
        self.entries[e.id] = e
        while len(self.entries) > self.max_entries:
            self.entries.popitem(last=False)
            self.stats["evicted"] += 1
        return e

    def hit_rate(self) -> float:
        return self.stats["hits"] / self.stats["lookups"] if self.stats["lookups"] else 0.0
