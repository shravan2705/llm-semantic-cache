"""Pick a threshold with data, not by feel.

For every pair of questions we know whether they should share an answer (same intent) or not.
For each threshold we count:
  recall      share of same-meaning pairs the cache would serve (higher = more savings)
  false hits  different-meaning pairs it would serve (each one is a wrong answer to a user)
on the pairs the guard was tuned on, and separately on held-out phrasings it never saw.

    python benchmark.py
"""
import itertools
import json
from pathlib import Path

from semcache.embed import cosine, embed, facts_conflict, key_facts

DATA = Path(__file__).resolve().parent / "data"
THRESHOLDS = [0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90]


def pairs():
    intents = json.loads((DATA / "intents.json").read_text())
    seen = [(k, q) for k, v in intents.items() for q in v["questions"]]
    held = [(h["intent"], h["question"]) for h in json.loads((DATA / "heldout.json").read_text())]
    tuned = list(itertools.combinations(seen, 2))
    heldout = [(h, s) for h in held for s in seen]
    return tuned, heldout


def score(pair_list):
    cache = {}

    def feats(q):
        if q not in cache:
            cache[q] = (embed(q), key_facts(q))
        return cache[q]

    rows = []
    for (ka, a), (kb, b) in pair_list:
        (va, fa), (vb, fb) = feats(a), feats(b)
        rows.append((ka == kb, cosine(va, vb), not facts_conflict(fa, fb)))
    return rows


def sweep(rows):
    pos = sum(1 for same, _, _ in rows if same)
    out = []
    for t in THRESHOLDS:
        line = {"threshold": t}
        for guard in (False, True):
            served = [(same) for same, s, ok in rows if s >= t and (ok or not guard)]
            key = "guard" if guard else "plain"
            line[key] = {"recall": sum(served) / pos, "false_hits": len(served) - sum(served)}
        out.append(line)
    return out


def best(table, key):
    """Lowest threshold (most savings) with zero false hits."""
    return next((r["threshold"] for r in table if r[key]["false_hits"] == 0), None)


if __name__ == "__main__":
    tuned, heldout = pairs()
    results = {}
    for name, pl in [("tuning pairs", tuned), ("held-out pairs", heldout)]:
        rows = score(pl)
        table = sweep(rows)
        results[name] = table
        npos = sum(r[0] for r in rows)
        print(f"\n{name}: {len(rows):,} pairs ({npos} same meaning, {len(rows) - npos:,} different)\n")
        print(f"{'threshold':>9} | {'similarity only':^24} | {'similarity + guard':^24}")
        print(f"{'':>9} | {'recall':>10} {'false hits':>12} | {'recall':>10} {'false hits':>12}")
        for r in table:
            print(f"{r['threshold']:9.2f} | {r['plain']['recall']:10.0%} {r['plain']['false_hits']:12d} | "
                  f"{r['guard']['recall']:10.0%} {r['guard']['false_hits']:12d}")
        for key, label in [("plain", "similarity only"), ("guard", "similarity + guard")]:
            t = best(table, key)
            rec = next(r[key]["recall"] for r in table if r["threshold"] == t) if t else 0
            print(f"  {label}: lowest safe threshold {t}, recall {rec:.0%}")
    Path("results").mkdir(exist_ok=True)
    Path("results/benchmark.json").write_text(json.dumps(results, indent=1))
