"""A small, dependency-free text embedding, plus the "key facts" the guard compares.

The embedding hashes word unigrams, word bigrams and character trigrams into a fixed-size vector
(the "hashing trick") and L2-normalises it, so cosine similarity is a dot product. It is good at
paraphrases that reuse words and weak at ones that don't. A neural embedding model does much better;
pass any `embed(text) -> list[float]` function to SemanticCache to use one. The cache logic is the same.
"""
from __future__ import annotations

import math
import re
import zlib
from typing import Dict, FrozenSet, List

DIM = 2048
STOP = set("a an the i my me we our you your is are am be do does did can could how what which where when "
           "to of for in on at it this that there with and or if so get got want please way will would "
           "should s some any".split())
# The same idea said in different words. Small on purpose: a real embedding model learns these.
SYNONYMS = {"remove": "delete", "erase": "delete", "close": "delete", "stop": "cancel", "terminate": "cancel",
            "subscription": "plan", "plans": "plan", "cost": "price", "pricing": "price", "much": "price",
            "save": "export", "download": "export", "files": "file", "notes": "note", "enable": "on", "setup": "on",
            "set": "on", "disable": "off", "2fa": "twofactor", "two": "twofactor", "factor": "", "authentication": "",
            "money": "refund", "back": "", "keep": "store", "stored": "store", "location": "store",
            "region": "store", "stores": "store", "colleague": "someone", "access": "share", "give": "share"}

NEGATION = {"not", "no", "never", "without", "dont", "don't", "cant", "can't", "cannot", "isnt", "isn't",
            "doesnt", "doesn't", "wont", "won't"}
# Words that change the answer completely even though they barely change the embedding.
KEY_TERMS = {
    "plan": {"free", "pro", "team", "enterprise"},
    "region": {"eu", "us", "uk", "apac"},
    "format": {"pdf", "markdown", "word", "html", "csv"},
}
# What the question is about. Two questions about different topics never share an answer.
TOPICS = {
    "price": r"\b(price|pricing|cost|how much (is|are|does|do)\b)",
    "storage": r"\bstorage\b",
    "cancel": r"\b(cancel|terminate)",
    "refund": r"\b(refund|money back)",
    "export": r"\b(export|save .* as)\b",
    "delete": r"\b(delete|remove|close)\b",
    "share": r"\b(share|give .* access)\b",
    "password": r"\bpassword\b",
    "data location": r"\b(stored?|stores|keep|region|location)\b",
}


def tokens(text: str) -> List[str]:
    out = []
    for w in re.findall(r"[a-z0-9']+", text.lower()):
        w = SYNONYMS.get(w, w)
        if w and w not in STOP:
            out.append(w)
    return out


def _hash(feature: str) -> int:
    return zlib.crc32(feature.encode())


def embed(text: str) -> List[float]:
    vec = [0.0] * DIM
    toks = tokens(text)
    feats: Dict[str, float] = {}
    for t in toks:
        feats["w:" + t] = feats.get("w:" + t, 0) + 1.0
        padded = f"#{t}#"
        for i in range(len(padded) - 2):
            feats["c:" + padded[i:i + 3]] = feats.get("c:" + padded[i:i + 3], 0) + 0.25
    for a, b in zip(toks, toks[1:]):
        feats[f"b:{a}_{b}"] = feats.get(f"b:{a}_{b}", 0) + 1.0
    for f, w in feats.items():
        h = _hash(f)
        vec[h % DIM] += w if (h >> 16) & 1 else -w
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def cosine(a: List[float], b: List[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def key_facts(text: str) -> Dict[str, FrozenSet[str]]:
    """Numbers, negation and domain key terms: if these differ, the cached answer is probably wrong."""
    words = re.findall(r"[a-z0-9']+", text.lower())
    mapped = [SYNONYMS.get(w, w) for w in words]
    low = text.lower()
    switch = set()
    if re.search(r"\b(turn|switch)(ed|ing)? on\b|\benabl", low):
        switch.add("on")
    if re.search(r"\b(turn|switch)(ed|ing)? off\b|\bdisabl|\bdeactivat", low):
        switch.add("off")
    facts = {"numbers": frozenset(re.findall(r"\b\d+(?:\.\d+)?\b", text)),
             "negation": frozenset({"not"} if NEGATION & set(words) else set()),
             "switch": frozenset(switch),
             "topic": frozenset(t for t, pat in TOPICS.items() if re.search(pat, low))}
    for kind, terms in KEY_TERMS.items():
        facts[kind] = frozenset(terms & set(mapped))
    return facts


def facts_conflict(a: Dict[str, FrozenSet[str]], b: Dict[str, FrozenSet[str]]) -> str:
    """Return the reason two prompts must not share an answer, or '' if they may."""
    for kind in a:
        if kind == "topic":                     # only a conflict when both name a topic and none is shared
            if a[kind] and b[kind] and not a[kind] & b[kind]:
                return f"topic differ: {{{', '.join(sorted(a[kind]))}}} vs {{{', '.join(sorted(b[kind]))}}}"
            continue
        if a[kind] != b[kind]:
            show = lambda s: "{" + ", ".join(sorted(s)) + "}" if s else "none"
            return f"{kind} differ: {show(a[kind])} vs {show(b[kind])}"
    return ""
