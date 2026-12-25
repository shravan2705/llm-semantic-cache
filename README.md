# llm-semantic-cache: cut LLM calls without serving wrong answers

[![ci](https://github.com/shravan2705/llm-semantic-cache/actions/workflows/ci.yml/badge.svg)](https://github.com/shravan2705/llm-semantic-cache/actions/workflows/ci.yml)

Support bots and internal assistants get the same questions all day in different words. A **semantic
cache** answers "How can I cancel the Pro subscription?" with the stored answer to "How do I cancel my Pro
plan?" instead of paying for another model call.

The catch: questions that *look* alike can need different answers.

```
"Can I get a refund within 14 days?"   vs  "...within 30 days?"           similarity 0.62
"How do I turn on two-factor auth?"     vs  "How do I turn off two-factor auth?"   similarity 0.59
```

Plain similarity search happily serves the 14-day answer to the 30-day question. This project adds a
**guard** that refuses a cache hit when numbers, negation, plan, region, format, on/off or topic differ,
and it **measures** the trade-off so you pick a threshold with data instead of by feel.

Python standard library only. Runs offline with a simulated model; add `--live` to put Claude behind the cache.

<picture>
  <source media="(prefers-color-scheme: dark) and (max-width: 600px)" srcset="docs/flow-dark-narrow.svg">
  <source media="(max-width: 600px)" srcset="docs/flow-light-narrow.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/flow-dark.svg">
  <img src="docs/flow-light.svg" width="100%" alt="A question is matched to the nearest cached question. A guard compares numbers, plan, region, on or off, and topic. Safe matches return the cached answer; lookalikes are rejected and go to the model instead.">
</picture>

---

## Quick start

You need Python 3.9 or newer. Nothing to install for the offline mode.

```bash
git clone https://github.com/shravan2705/llm-semantic-cache
cd llm-semantic-cache

python3 ask.py --demo                          # watch hits, misses and guard blocks
python3 ask.py --demo --no-guard --threshold 0.5   # watch wrong answers get through
python3 replay.py                              # 500 requests through 4 cache settings
python3 benchmark.py                           # threshold sweep, tuning vs held-out
python3 -m unittest discover -s tests -v       # 10 tests
```

All questions and answers are about a **made-up** note-taking app.

## Real output

### 1. The guard at work

`python3 ask.py --demo --threshold 0.5` (shortened):

```text
[MISS     ] How do I cancel my Pro plan?
            cache empty
            -> Settings > Billing > Cancel Pro. You keep Pro until the end of the paid period.  (1,180 ms)

[HIT  1.00] How can I cancel the Pro subscription?
            similar to 'How do I cancel my Pro plan?'
            -> Settings > Billing > Cancel Pro. You keep Pro until the end of the paid period.  (0 ms)

[HIT  1.00] Do I get my money back within 14 days?
            similar to 'Can I get a refund within 14 days?'

[BLOCK    ] Can I get a refund within 30 days?
            guard blocked 'Can I get a refund within 14 days?' (0.62): numbers differ: {30} vs {14}
            -> After 14 days refunds are pro-rated; at 30 days you get a credit, not cash.  (1,160 ms)
```

Same run with `--no-guard`: the user who asks how to turn 2FA **off** is told how to turn it **on**.

```text
[HIT  0.62] Can I get a refund within 30 days?
            -> Yes. Within 14 days of purchase you get a full refund, no questions asked.
[HIT  0.59] How do I turn off two-factor authentication?
            -> Settings > Security > Two-factor authentication > Turn on, then scan the QR code.
```

### 2. A day of traffic

<picture>
  <source media="(prefers-color-scheme: dark) and (max-width: 600px)" srcset="docs/results-dark-narrow.svg">
  <source media="(max-width: 600px)" srcset="docs/results-light-narrow.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/results-dark.svg">
  <img src="docs/results-light.svg" width="100%" alt="Model calls for 500 requests: strict 53, loose 23, guarded 37. Wrong answers: strict 0, loose 28, guarded 0.">
</picture>

`python3 replay.py`: 500 requests over 19 questions, popular ones asked more often, each in any of its
phrasings (including 24 held-out phrasings never used to tune the guard). A *wrong answer* is a cache hit
whose answer was written for a different question.

```text
config                           hit rate  wrong answers  model calls  calls saved  mean latency
no cache                               0%              0          500           0%       1,147 ms
similarity only, strict (0.80)        89%              0           53          89%         122 ms
similarity only, loose (0.50)         95%             28           23          95%          54 ms
similarity + guard (0.60)             93%              0           37          93%          85 ms
```

- **Loose** saves the most calls but gives **28 users a wrong answer** (291 out of 2,000 with `--requests 2000 --seed 7`).
- **Strict** is safe but makes 43% more model calls than the guarded cache.
- **Guarded** gets **zero wrong answers** with 30% fewer model calls than strict.

Model latency in the offline run is simulated (800 ms + 20 ms per output token). Cache lookups are real.
Hit rates are high because exact repeats are common in support traffic; the comparison between rows is the point.

### 3. Choosing the threshold

`python3 benchmark.py` scores every pair of questions: should they share an answer, and would the cache serve it?

```text
held-out pairs: 1,800 pairs (96 same meaning, 1,704 different)

threshold |     similarity only      |    similarity + guard
          |     recall   false hits |     recall   false hits
     0.50 |        82%           42 |        82%            4
     0.60 |        62%           11 |        62%            0
     0.70 |        54%            1 |        54%            0
     0.75 |        47%            0 |        47%            0
  similarity only: lowest safe threshold 0.75, recall 47%
  similarity + guard: lowest safe threshold 0.6, recall 62%
```

On the pairs the guard was tuned on, it is safe down to **0.45** (86% recall, against 0.80 and 34% without it).
On **held-out** phrasings it needs **0.60**. The 4 false hits at 0.50 all come from one phrasing,
"How do I **stop** my Pro subscription?": the guard's topic list knows *cancel* but not *stop*, so it could
not tell this apart from a Pro pricing question. That's the general lesson: **a guard is only as good as its
vocabulary, so keep a margin above the tuned threshold and re-run the benchmark on real traffic.**

## Use Claude (`--live`)

```bash
pip install -r requirements.txt     # the anthropic SDK, only needed for --live
ant auth login                      # or: export ANTHROPIC_API_KEY=...  (ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart)
python3 ask.py --live "How do I cancel my Pro plan?" "How can I cancel the Pro subscription?"
```

This calls the Claude API, which is billed to your account.

## How it works

```
prompt ─► namespace (model + system prompt [+ user]) ─► exact match? ─► nearest cached prompts ≥ threshold
                                                                            │
                                              guard: numbers / negation / plan / region / format / on-off / topic
                                                                            │
                                              first candidate that passes ─► HIT    none ─► call model, store answer
```

| Rule | Why |
|---|---|
| **Namespaces** | Never share answers across models, system prompts, or (for personal data) users |
| **The guard** | High similarity isn't the same meaning: one number or one word ("off") flips the answer |
| **Fall through** | If the closest entry is blocked, the next safe one can still hit |
| **Don't cache failures** | Refusals and "I don't know" answers are not stored |
| **TTL + LRU** | Answers expire (prices change) and memory stays bounded |

```python
from semcache.cache import SemanticCache
from semcache.client import CachedLLM
from semcache.llm import ClaudeLLM

bot = CachedLLM(ClaudeLLM(), SemanticCache(threshold=0.6, ttl=24 * 3600))
print(bot.ask("How do I reset my password?").text)        # model call
print(bot.ask("reset password steps").cached)             # True
```

## About the embedding

`semcache/embed.py` is a deliberately simple, dependency-free embedding: hashed word unigrams, bigrams and
character trigrams, plus a small synonym table. It handles paraphrases that share words and misses ones that
don't ("Will my notes open when I'm offline?" vs "offline mode" scores 0.26). A neural embedding model is much
better at that. Pass any `embed(text) -> list[float]` to `SemanticCache(embed=...)` to use one. **The guard and
the benchmark stay just as necessary**, because even strong embeddings put "within 14 days" and
"within 30 days" close together.

## Security view

How this project maps to the [OWASP Top 10 for Agentic Applications](https://genai.owasp.org/resource/owasp-top-10-for-agentic-applications-for-2026/), including what it does **not** cover.

| Risk | Control in this repo | Proof | Not covered |
|---|---|---|---|
| **ASI03 Identity and Privilege Abuse** | Answers are only shared within the same model, system prompt and (optionally) user | `test_namespaces_do_not_share` | You have to pass `user` for personal answers; it isn't automatic |
| **ASI06 Memory and Context Poisoning** | Refusals and unknown answers are never stored, and entries can expire | `test_savings_and_uncacheable_answers`, `test_ttl_and_lru` | A wrong answer that gets cached is repeated until it expires |

## Project layout

```
semcache/
  embed.py     embedding, key facts, the guard's comparison
  cache.py     SemanticCache: namespaces, guard, fall-through, TTL, LRU, stats
  client.py    CachedLLM: cache in front of a model, tracks tokens/latency saved
  llm.py       Claude (claude-opus-5-5) and the offline simulated model
data/
  intents.json   19 made-up support questions, 75 phrasings, answers
  heldout.json   24 extra phrasings, never used for tuning
ask.py         interactive / scripted demo
replay.py      traffic simulation across cache settings
benchmark.py   threshold sweep, tuning vs held-out
tests/         10 tests, including a mocked Claude API round trip
```

## License

MIT
