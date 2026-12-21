"""The model behind the cache: Claude, or an offline stand-in with the same interface.

    llm.complete(system, prompt) -> {"text": str, "input_tokens": int, "output_tokens": int, "latency_ms": float}
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, Optional

MODEL = "claude-opus-5-5"
SYSTEM = ("You are the support assistant for a note-taking app. Answer in one or two sentences. "
          "If you don't know a product detail, say so instead of guessing.")
DATA = Path(__file__).resolve().parent.parent / "data"
# Illustrative USD per million tokens (input, output), used only to estimate savings. Set your model's real prices.
PRICE_PER_MTOK = (5.0, 25.0)


def cost(input_tokens: int, output_tokens: int) -> float:
    return (input_tokens * PRICE_PER_MTOK[0] + output_tokens * PRICE_PER_MTOK[1]) / 1e6


class ClaudeLLM:
    label = "Claude"

    def __init__(self, model: str = MODEL, client=None):
        if client is None:
            import anthropic  # only needed for --live
            client = anthropic.Anthropic()   # ANTHROPIC_API_KEY or an `ant auth login` profile
        self.client, self.model = client, model

    def complete(self, system: str, prompt: str) -> Dict[str, Any]:
        t0 = time.perf_counter()
        resp = self.client.beta.messages.create(
            model=self.model, max_tokens=16000, system=system,
            messages=[{"role": "user", "content": prompt}],
            thinking={"type": "adaptive"},
            betas=["server-side-fallback-2026-07-01"], fallbacks="default",
        )
        if resp.stop_reason == "refusal":
            text = "[the model declined this request]"
        else:
            text = "".join(b.text for b in resp.content if b.type == "text").strip()
        return {"text": text, "input_tokens": resp.usage.input_tokens, "output_tokens": resp.usage.output_tokens,
                "latency_ms": (time.perf_counter() - t0) * 1000, "cacheable": resp.stop_reason == "end_turn"}


class OfflineLLM:
    """Answers from data/intents.json. Latency is simulated (not slept) so the demo runs instantly:
    a fixed 800 ms plus 20 ms per output token, a rough shape of a hosted model call."""
    label = "offline model (simulated)"

    def __init__(self, oracle: Optional[Dict[str, str]] = None):
        self.intents = json.loads((DATA / "intents.json").read_text())
        self.by_question = {q: k for k, v in self.intents.items() for q in v["questions"]}
        self.by_question.update(oracle or {})
        for h in json.loads((DATA / "heldout.json").read_text()):
            self.by_question.setdefault(h["question"], h["intent"])
        self.calls = 0

    def complete(self, system: str, prompt: str) -> Dict[str, Any]:
        self.calls += 1
        intent = self.by_question.get(prompt)
        text = self.intents[intent]["answer"] if intent else "I'm not sure; let me connect you with support."
        out_tokens = max(8, len(text) // 4)
        return {"text": text, "input_tokens": (len(system) + len(prompt)) // 4 + 8, "output_tokens": out_tokens,
                "latency_ms": 800.0 + 20.0 * out_tokens, "intent": intent, "cacheable": intent is not None}
