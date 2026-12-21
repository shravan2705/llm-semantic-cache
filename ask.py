"""Watch the cache decide, question by question.

    python ask.py --demo                       # scripted sequence: hits, misses and guard blocks
    python ask.py "How do I reset my password?" "reset password steps"
    python ask.py --live --demo                # Claude answers the misses
    python ask.py --threshold 0.8 --no-guard --demo
"""
import argparse

from semcache.cache import SemanticCache
from semcache.client import CachedLLM
from semcache.llm import ClaudeLLM, OfflineLLM

DEMO = ["How do I cancel my Pro plan?",
        "How can I cancel the Pro subscription?",
        "How do I cancel my Team plan?",
        "Can I get a refund within 14 days?",
        "Do I get my money back within 14 days?",
        "Can I get a refund within 30 days?",
        "How do I turn on two-factor authentication?",
        "How do I turn off two-factor authentication?",
        "How do I export my notes to PDF?",
        "Can I export notes as Markdown?",
        "How do I cancel my Pro plan?"]

p = argparse.ArgumentParser()
p.add_argument("prompts", nargs="*")
p.add_argument("--demo", action="store_true")
p.add_argument("--live", action="store_true", help="use Claude for cache misses")
p.add_argument("--threshold", type=float, default=0.6)
p.add_argument("--no-guard", action="store_true", help="similarity only (see how lookalikes slip through)")
a = p.parse_args()

llm = ClaudeLLM() if a.live else OfflineLLM()
bot = CachedLLM(llm, SemanticCache(threshold=a.threshold, guard=not a.no_guard))
print(f"threshold {a.threshold}, guard {'off' if a.no_guard else 'on'}, model: {llm.label}\n")
for q in (a.prompts if a.prompts and not a.demo else DEMO):
    r = bot.ask(q)
    if r.cached:
        tag = f"HIT  {r.lookup.score:.2f}"
        why = r.lookup.reason
    elif r.lookup.blocked:
        tag = "BLOCK"
        why = r.lookup.reason
    else:
        tag = "MISS"
        why = r.lookup.reason
    print(f"[{tag:9}] {q}\n            {why}\n            -> {r.text}  ({r.latency_ms:,.0f} ms)\n")
t, s = bot.totals, bot.cache.stats
print(f"{s['hits']}/{s['lookups']} served from cache, {s['guard_blocks']} lookalike(s) blocked by the guard, "
      f"{t['llm_calls']} model calls, {t['tokens_saved']:,} tokens and {t['latency_saved_ms'] / 1000:,.1f} s saved")
