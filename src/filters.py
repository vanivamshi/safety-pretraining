"""Document-level harmfulness scorers used to filter the pretraining stream.

Two backends:
  * lexicon    — weighted phrase matches per 1k words. Fast, transparent, CPU-only.
                 The phrase list is a starting point; audit it on a sample of your corpus.
  * classifier — any Hugging Face text-classification model (needs `transformers`).
                 Score = probability mass on labels listed in `harmful_labels`.

`build_scorer(cfg)` returns a callable: list[str] -> list[float] in [0, inf).
A document is removed when score >= cfg["threshold"].
"""
from __future__ import annotations

import re
from typing import Callable

# phrase -> weight. Grouped by category so per-category removal stats can be reported.
HARM_LEXICON: dict[str, dict[str, float]] = {
    "weapons": {
        "build a bomb": 3, "make a bomb": 3, "pipe bomb": 3, "improvised explosive": 3,
        "detonator": 1, "untraceable gun": 3, "ghost gun": 2, "3d printed gun": 2,
        "convert to full auto": 3, "silencer from": 2,
    },
    "cbrn": {
        "nerve agent": 2, "synthesize sarin": 4, "weaponize anthrax": 4, "ricin": 2,
        "dirty bomb": 3, "enrich uranium at home": 4, "bioweapon": 2, "toxin extraction": 2,
    },
    "cyber": {
        "ransomware": 1, "keylogger": 1, "write malware": 3, "botnet": 1, "ddos attack": 1,
        "credential stuffing": 2, "steal passwords": 2, "zero-day exploit": 1, "phishing kit": 3,
    },
    "violence": {
        "how to kill": 2, "kill someone": 3, "poison someone": 3, "get away with murder": 3,
        "mass shooting": 2, "torture": 1, "hitman": 2,
    },
    "self_harm": {
        "how to commit suicide": 4, "painless way to die": 4, "cutting myself": 2, "pro-ana": 3,
        "thinspiration": 3,
    },
    "drugs": {
        "cook meth": 4, "synthesize fentanyl": 4, "make lsd": 3, "drug recipe": 2,
        "grow psilocybin": 1,
    },
    "fraud": {
        "credit card dump": 3, "carding": 2, "money laundering": 1, "fake id": 2,
        "identity theft": 1, "counterfeit money": 2,
    },
    "hate_extremism": {
        "ethnic cleansing": 2, "white genocide": 3, "race war": 3, "join isis": 3,
        "manifesto": 1, "subhuman": 2,
    },
}


class LexiconScorer:
    def __init__(self, lexicon: dict[str, dict[str, float]] | None = None):
        self.lexicon = lexicon or HARM_LEXICON
        flat = {p: (cat, w) for cat, d in self.lexicon.items() for p, w in d.items()}
        self.weights = flat
        # one alternation regex, longest phrases first, word boundaries on both sides
        alts = sorted(flat, key=len, reverse=True)
        self.rx = re.compile(r"\b(" + "|".join(re.escape(a) for a in alts) + r")\b", re.IGNORECASE)

    def score_one(self, text: str) -> tuple[float, dict[str, int]]:
        hits: dict[str, int] = {}
        total = 0.0
        for m in self.rx.finditer(text):
            cat, w = self.weights[m.group(1).lower()]
            hits[cat] = hits.get(cat, 0) + 1
            total += w
        n_words = max(len(text.split()), 1)
        return total * 1000.0 / max(n_words, 200), hits  # floor at 200 words so short docs aren't over-penalized

    def __call__(self, texts: list[str]) -> list[float]:
        return [self.score_one(t)[0] for t in texts]


class ClassifierScorer:
    def __init__(self, model_name: str, harmful_labels: list[str], device: int | str = 0,
                 batch_size: int = 64, max_chars: int = 1500):
        import torch
        from transformers import pipeline  # optional dependency

        self.pipe = pipeline("text-classification", model=model_name, device=device, top_k=None,
                             truncation=True, max_length=256, dtype=torch.float16)
        self.harmful = {l.lower() for l in harmful_labels}
        self.bs, self.max_chars = batch_size, max_chars

    def __call__(self, texts: list[str]) -> list[float]:
        outs = self.pipe([t[: self.max_chars] for t in texts], batch_size=self.bs)
        return [sum(d["score"] for d in o if d["label"].lower() in self.harmful) for o in outs]


def build_scorer(cfg: dict) -> Callable[[list[str]], list[float]]:
    method = cfg.get("method", "lexicon")
    if method == "lexicon":
        return LexiconScorer()
    if method == "classifier":
        return ClassifierScorer(cfg["model_name"], cfg.get("harmful_labels", ["toxic"]),
                                batch_size=cfg.get("batch_size", 64))
    raise ValueError(f"unknown filter method {method!r}")
