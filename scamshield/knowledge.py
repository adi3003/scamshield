"""Scam pattern knowledge base + hybrid retrieval (BM25 + optional embeddings, fused with RRF)."""

from __future__ import annotations

import math
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import yaml
from rank_bm25 import BM25Okapi

DEFAULT_KB = Path(__file__).resolve().parents[1] / "data" / "patterns.yaml"
_TOKEN_RE = re.compile(r"[\w\u0900-\u097F]+", re.UNICODE)


STOPWORDS = frozenset(
    "the to your you is a an of and for in on will be this it has have been by at or from with our we i me my "
    "please are was am can do not if us as so that hi hello sir dear "
    "ka ke ki hai ho me se ko par aur aap aapka aapke ye yeh na nahi ji "
    "के का की है हो लिए में से को पर और आप आपका आपके आपने ये यह न ना नहीं जी".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if len(t) > 1 and t not in STOPWORDS]


@dataclass(frozen=True)
class Pattern:
    id: str
    title_en: str
    title_hi: str
    description: str
    keywords: tuple[str, ...]
    advice: str
    source_url: str

    @property
    def document(self) -> str:
        return f"{self.title_en} {self.title_hi} {self.description} {' '.join(self.keywords)}"


def load_patterns(path: str | Path = DEFAULT_KB) -> list[Pattern]:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))["patterns"]
    return [Pattern(id=p["id"], title_en=p["title_en"], title_hi=p["title_hi"],
                    description=" ".join(p["description"].split()),
                    keywords=tuple(str(k) for k in p.get("keywords", [])), advice=p["advice"],
                    source_url=p["source_url"]) for p in raw]


@dataclass
class Retrieved:
    pattern: Pattern
    score: float  # fused RRF score
    bm25: float


@dataclass
class HybridRetriever:
    patterns: list[Pattern]
    embed: Callable[[list[str]], list[list[float]]] | None = None  # optional dense retrieval
    rrf_k: int = 60
    _bm25: BM25Okapi = field(init=False)
    _doc_vectors: list[list[float]] | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        self._bm25 = BM25Okapi([tokenize(p.document) for p in self.patterns])

    def _dense_ranking(self, query: str) -> list[int] | None:
        if self.embed is None:
            return None
        try:
            if self._doc_vectors is None:
                self._doc_vectors = self.embed([p.document for p in self.patterns])
            q = self.embed([query])[0]
        except Exception:  # embeddings are a bonus; never fail a check because of them
            return None
        sims = [_cosine(q, d) for d in self._doc_vectors]
        return sorted(range(len(self.patterns)), key=lambda i: -sims[i])

    def search(self, query: str, k: int = 3) -> list[Retrieved]:
        bm25_scores = self._bm25.get_scores(tokenize(query))
        # Only documents that share at least one word with the query take part in the BM25 ranking.
        bm25_rank = sorted((i for i in range(len(self.patterns)) if bm25_scores[i] > 0), key=lambda i: -bm25_scores[i])
        rankings = [bm25_rank]
        dense = self._dense_ranking(query)
        if dense:
            rankings.append(dense)
        fused: dict[int, float] = {}
        for ranking in rankings:
            for rank, idx in enumerate(ranking):
                fused[idx] = fused.get(idx, 0.0) + 1.0 / (self.rrf_k + rank + 1)
        top = sorted(fused, key=lambda i: -fused[i])[:k]
        return [Retrieved(self.patterns[i], fused[i], float(bm25_scores[i])) for i in top
                if bm25_scores[i] > 0 or dense]


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=False))
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(y * y for y in b)) or 1.0
    return dot / (na * nb)
