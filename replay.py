"""Replay a day of made-up support traffic through different cache settings and compare.

Traffic: 500 requests over 19 questions, popular ones asked far more often (Zipf), each asked in
any of its phrasings, including 24 held-out phrasings that were never used to tune the guard.
A "wrong answer" is a cache hit whose answer was written for a different question.

    python replay.py
    python replay.py --requests 2000 --seed 7
"""
import argparse
import json
import random
from pathlib import Path

from semcache.cache import SemanticCache
from semcache.client import CachedLLM
from semcache.llm import OfflineLLM

DATA = Path(__file__).resolve().parent / "data"
CONFIGS = [("no cache", None, False), ("similarity only, strict (0.80)", 0.80, False),
           ("similarity only, loose (0.50)", 0.50, False), ("similarity + guard (0.60)", 0.60, True)]


def traffic(n: int, seed: int):
    intents = json.loads((DATA / "intents.json").read_text())
    phrasings = {k: list(v["questions"]) for k, v in intents.items()}
    for h in json.loads((DATA / "heldout.json").read_text()):
        phrasings[h["intent"]].append(h["question"])
    rng = random.Random(seed)
    names = sorted(phrasings)
    rng.shuffle(names)
    weights = [1 / (rank + 1) for rank in range(len(names))]
    for _ in range(n):
        intent = rng.choices(names, weights)[0]
        yield intent, rng.choice(phrasings[intent])


def run(n: int = 500, seed: int = 42):
    rows = []
    for name, threshold, guard in CONFIGS:
        llm = OfflineLLM()
        cache = SemanticCache(threshold=threshold or 1.0, guard=guard)
        bot = CachedLLM(llm, cache)
        hits = wrong = 0
        lat = []
        for intent, q in traffic(n, seed):
            if threshold is None:
                r = llm.complete(bot.system, q)
                lat.append(r["latency_ms"])
                continue
            a = bot.ask(q)
            lat.append(a.latency_ms)
            if a.cached:
                hits += 1
                wrong += a.source_intent != intent
        t = bot.totals
        calls = n if threshold is None else t["llm_calls"]
        lat.sort()
        rows.append({"config": name, "hit_rate": hits / n, "wrong": wrong, "llm_calls": calls,
                     "p50_ms": lat[len(lat) // 2], "mean_ms": sum(lat) / n})
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--requests", type=int, default=500)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    rows = run(a.requests, a.seed)
    base = rows[0]["llm_calls"]
    print(f"{a.requests} requests, seed {a.seed}. Model latency is simulated.\n")
    print(f"{'config':32} {'hit rate':>8} {'wrong answers':>14} {'model calls':>12} {'calls saved':>12} {'mean latency':>13}")
    for r in rows:
        print(f"{r['config']:32} {r['hit_rate']:8.0%} {r['wrong']:14d} {r['llm_calls']:12d} "
              f"{1 - r['llm_calls'] / base:12.0%} {r['mean_ms']:11,.0f} ms")
    Path("results").mkdir(exist_ok=True)
    Path("results/replay.json").write_text(json.dumps(rows, indent=1))
