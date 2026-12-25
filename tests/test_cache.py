import json
import unittest

import benchmark
import replay
from semcache.cache import SemanticCache, namespace
from semcache.client import CachedLLM
from semcache.embed import cosine, embed, facts_conflict, key_facts
from semcache.llm import ClaudeLLM, OfflineLLM


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


class EmbedTest(unittest.TestCase):
    def test_normalised_and_deterministic(self):
        v = embed("How do I reset my password?")
        self.assertAlmostEqual(cosine(v, v), 1.0, places=6)
        self.assertEqual(v, embed("How do I reset my password?"))
        self.assertGreater(cosine(v, embed("reset password steps")), cosine(v, embed("Pro plan price")))

    def test_key_facts(self):
        self.assertEqual(key_facts("How can I enable 2FA?")["numbers"], frozenset())
        self.assertEqual(key_facts("refund within 30 days")["numbers"], {"30"})
        self.assertIn("off", key_facts("turn off two-factor")["switch"])
        self.assertEqual(key_facts("What is the storage limit on the Pro plan?")["switch"], frozenset())
        self.assertEqual(key_facts("Does it work without internet?")["negation"], {"not"})
        self.assertIn("numbers differ", facts_conflict(key_facts("within 14 days"), key_facts("within 30 days")))
        self.assertIn("plan differ", facts_conflict(key_facts("cancel Pro"), key_facts("cancel Team")))
        self.assertIn("topic differ", facts_conflict(key_facts("Pro plan price"), key_facts("Pro plan storage limit")))
        self.assertEqual(facts_conflict(key_facts("Can I get a refund if I cancel?"), key_facts("refund please")), "")


class CacheTest(unittest.TestCase):
    def test_paraphrase_hits_and_lookalike_is_blocked(self):
        c = SemanticCache(threshold=0.5)
        c.store("Can I get a refund within 14 days?", "Yes, full refund.")
        self.assertTrue(c.lookup("Do I get my money back within 14 days?").hit)
        r = c.lookup("Can I get a refund within 30 days?")
        self.assertFalse(r.hit)
        self.assertIn("numbers differ", r.reason)

    def test_skips_a_blocked_candidate_for_a_safe_one(self):
        c = SemanticCache(threshold=0.4)
        c.store("How do I export my notes to PDF?", "pdf answer")
        c.store("export notes to Markdown", "md answer")
        r = c.lookup("Can I export notes as Markdown?")
        self.assertEqual(r.entry.response, "md answer")

    def test_namespaces_do_not_share(self):
        c = SemanticCache()
        c.store("How do I reset my password?", "a", namespace=namespace("model-a", "sys"))
        self.assertFalse(c.lookup("How do I reset my password?", namespace("model-b", "sys")).hit)
        self.assertFalse(c.lookup("How do I reset my password?", namespace("model-a", "sys", user="u2")).hit)
        self.assertTrue(c.lookup("how do i reset my password", namespace("model-a", "sys")).hit)

    def test_ttl_and_lru(self):
        clock = Clock()
        c = SemanticCache(ttl=60, max_entries=2, clock=clock)
        c.store("reset password", "1")
        c.store("Pro plan price", "2")
        self.assertTrue(c.lookup("reset password").hit)      # now most recently used
        c.store("Team plan price", "3")                       # evicts "Pro plan price"
        self.assertFalse(c.lookup("Pro plan price").hit)
        self.assertEqual(c.stats["evicted"], 1)
        clock.t += 61
        self.assertFalse(c.lookup("reset password").hit)
        self.assertEqual(c.stats["expired"], 2)
        with self.assertRaises(ValueError):
            SemanticCache(threshold=0)


class ClientTest(unittest.TestCase):
    def test_savings_and_uncacheable_answers(self):
        bot = CachedLLM(OfflineLLM(), SemanticCache())
        first = bot.ask("How do I cancel my Pro plan?")
        second = bot.ask("How can I cancel the Pro subscription?")
        self.assertFalse(first.cached)
        self.assertTrue(second.cached)
        self.assertEqual(second.text, first.text)
        self.assertEqual(bot.totals["tokens_saved"], first.input_tokens + first.output_tokens)
        bot.ask("What's the weather?")                       # unknown -> "I'm not sure": not cached
        self.assertFalse(bot.ask("What's the weather?").cached)
        self.assertEqual(bot.totals["llm_calls"], 3)


class ExperimentTest(unittest.TestCase):
    def test_replay_guard_is_safe_and_loose_is_not(self):
        rows = {r["config"]: r for r in replay.run(300, seed=1)}
        self.assertEqual(rows["similarity + guard (0.60)"]["wrong"], 0)
        self.assertGreater(rows["similarity only, loose (0.50)"]["wrong"], 0)
        self.assertLess(rows["similarity + guard (0.60)"]["llm_calls"], rows["similarity only, strict (0.80)"]["llm_calls"])

    def test_benchmark_guard_allows_a_lower_threshold(self):
        tuned, _ = benchmark.pairs()
        table = benchmark.sweep(benchmark.score(tuned))
        self.assertLess(benchmark.best(table, "guard"), benchmark.best(table, "plain"))


class LiveShapeTest(unittest.TestCase):
    def test_claude_call_shape(self):
        try:
            import anthropic
        except ImportError:
            self.skipTest("anthropic not installed")
        try:
            import httpx2 as httpx     # anthropic 1.0 and later
        except ImportError:
            import httpx               # anthropic 0.x, the last to support Python 3.9
        sent = []

        def handler(req):
            sent.append(json.loads(req.content))
            return httpx.Response(200, json={
                "id": "m", "type": "message", "role": "assistant", "model": "claude-opus-5-5", "stop_reason": "end_turn",
                "stop_sequence": None, "usage": {"input_tokens": 40, "output_tokens": 12},
                "content": [{"type": "thinking", "thinking": "", "signature": "s"},
                            {"type": "text", "text": "Settings > Account > Reset password."}]})

        client = anthropic.Anthropic(api_key="t", http_client=httpx.Client(transport=httpx.MockTransport(handler)))
        bot = CachedLLM(ClaudeLLM(client=client), SemanticCache())
        a = bot.ask("How do I reset my password?")
        b = bot.ask("What are the steps to reset my password?")
        self.assertEqual(a.text, "Settings > Account > Reset password.")
        self.assertTrue(b.cached)
        self.assertEqual(len(sent), 1)
        self.assertEqual(sent[0]["model"], "claude-opus-5-5")
        self.assertEqual(bot.totals["tokens_saved"], 52)


if __name__ == "__main__":
    unittest.main()
