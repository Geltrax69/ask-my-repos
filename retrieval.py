"""Hybrid BM25 + TF-IDF retrieval over the Ask My Repos index (schema v1).

Pure Python standard library. No network, no API key, no third-party code.

Index schema v1 (built by ingest into ``data/index.json``)::

    {
      "version": 1, "generated": "<ISO date>", "owner": "Geltrax69",
      "stats": {"repos": N, "files": N, "chunks": N},
      "branches": {"<repo>": "<default branch>"},
      "avg_len": <float>, "df": {"term": docfreq},
      "chunks": [{"id": 0, "repo": "...", "path": "rel/path", "start": 1,
                  "end": 58, "lang": "markdown", "len": <token count>,
                  "text": "...", "tf": {"term": count}}]
    }

Ingest may prune ``tf`` terms (rare terms dropped, per-chunk cap), so this
module copes gracefully with terms missing from ``tf`` and/or ``df``: a query
term absent from ``df`` gets its document frequency counted from the chunks
that still carry it, and a term absent everywhere simply matches nothing.

Scoring
-------
For each chunk matching at least one query term:

* **BM25** with k1=1.5, b=0.75 and the Robertson idf
  ``log(1 + (N - df + 0.5) / (df + 0.5))`` (always positive).
* **TF-IDF cosine** with sublinear term frequency ``1 + ln(tf)`` on both the
  query and document side, and smoothed idf ``log((1 + N) / (1 + df)) + 1``.
* **Combined** = ``w_bm25 * (bm25 / max_bm25_in_result_set) + w_tfidf * cosine``
  with default weights 0.6 / 0.4 (tunable; normalised to sum to 1).

Low confidence
--------------
Because BM25 is normalised by the best score in the result set, the top
result's combined score is always at least ``w_bm25`` whenever *anything*
matches -- a threshold on the combined score alone can therefore never
detect a weak match. So an answer is only treated as confident when the best
combined score is at least ``LOW_CONFIDENCE_THRESHOLD`` (0.15) **and** the
best TF-IDF cosine clears an absolute floor, ``MIN_COSINE`` (0.10), and
the top chunk covers at least ``MIN_COVERAGE`` (half) of the distinct
query terms. The cosine floor and coverage gate are what actually separate
"one incidental word in a long chunk" from a chunk that is genuinely about
the question; both constants match the web UI exactly. Below that, the
answer says plainly that the repos don't seem to cover it. Nothing is ever
fabricated: answers are extractive excerpts of real chunks, with citations.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

__all__ = [
    "STOPWORDS",
    "tokenize",
    "load_index",
    "Result",
    "Retriever",
    "citation",
    "github_url",
    "is_low_confidence",
    "format_answer",
    "LOW_CONFIDENCE_THRESHOLD",
    "MIN_COSINE",
    "MIN_COVERAGE",
    "DEFAULT_W_BM25",
    "DEFAULT_W_TFIDF",
]

# Must match ingest exactly.
STOPWORDS = frozenset(
    """
    the a an and or of to in is it for on with as by at from this that be are
    was were will would can could should has have had not but if then else
    when where which who what how all any each other some such no nor only
    own same so than too very just into over after before between through
    during out up down about against below above under again further once
    here there why am do does did doing i you he she we they me him her us
    them my your his its our their
    """.split()
)

DEFAULT_W_BM25 = 0.6
DEFAULT_W_TFIDF = 0.4
LOW_CONFIDENCE_THRESHOLD = 0.15
MIN_COSINE = 0.10
MIN_COVERAGE = 0.5

_RAW_TOKEN = re.compile(r"[A-Za-z0-9_]+")
# Camel-case / acronym / digit-run splitter for one underscore-free piece:
# "CampfireCooking" -> Campfire, Cooking; "HTTPServer" -> HTTP, Server;
# "sha256" -> sha, 256.
_SUB_TOKEN = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z][a-z]+|[a-z]+|[0-9]+")


def _keep(token: str) -> bool:
    return len(token) >= 2 and token not in STOPWORDS and any(
        ch.isalnum() for ch in token
    )


def tokenize(text: str) -> list[str]:
    """Tokenise exactly as ingest does.

    Lowercase; split on anything that is not ``[a-z0-9_]``; also split
    snake_case and camelCase identifiers into sub-tokens and emit those
    alongside the whole token; drop tokens shorter than 2 characters and
    drop stopwords.

    >>> tokenize("How does Campfire_Cooking simulation work?")
    ['campfire_cooking', 'campfire', 'cooking', 'simulation', 'work']
    >>> tokenize("wallpaper")
    ['wallpaper']
    """
    tokens: list[str] = []
    for raw in _RAW_TOKEN.findall(text or ""):
        whole = raw.lower()
        if _keep(whole):
            tokens.append(whole)
        for piece in raw.split("_"):
            for sub in _SUB_TOKEN.findall(piece):
                sub = sub.lower()
                if sub != whole and _keep(sub):
                    tokens.append(sub)
    return tokens


def load_index(path: str | Path) -> dict:
    """Load and sanity-check an index JSON file (schema v1)."""
    with open(path, encoding="utf-8") as fh:
        index = json.load(fh)
    if not isinstance(index, dict) or "chunks" not in index:
        raise ValueError(f"{path}: not an Ask My Repos index (no 'chunks')")
    version = index.get("version", 1)
    if version != 1:
        raise ValueError(f"{path}: unsupported index version {version!r}")
    return index


@dataclass
class Result:
    """One retrieved chunk with its full score breakdown."""

    chunk: dict
    bm25: float
    tfidf: float  # TF-IDF cosine similarity
    combined: float
    norm_bm25: float = 0.0  # bm25 / max bm25 in the result set
    matched_terms: tuple[str, ...] = field(default_factory=tuple)
    query_term_count: int = 0  # distinct query terms (for coverage gate)

    @property
    def repo(self) -> str:
        return self.chunk.get("repo", "")

    @property
    def path(self) -> str:
        return self.chunk.get("path", "")

    @property
    def start(self) -> int:
        return int(self.chunk.get("start", 1))

    @property
    def end(self) -> int:
        return int(self.chunk.get("end", self.start))

    @property
    def breakdown(self) -> dict[str, float]:
        return {
            "bm25": self.bm25,
            "norm_bm25": self.norm_bm25,
            "tfidf": self.tfidf,
            "combined": self.combined,
        }


def citation(result: Result) -> str:
    """``repo/path:start-end`` citation for a result."""
    return f"{result.repo}/{result.path}:{result.start}-{result.end}"


def github_url(index: dict, result: Result) -> str:
    """Exact GitHub blob URL (with line anchor) for a result."""
    owner = index.get("owner", "Geltrax69")
    branch = (index.get("branches") or {}).get(result.repo, "main")
    return (
        f"https://github.com/{owner}/{result.repo}/blob/{branch}/"
        f"{result.path}#L{result.start}-L{result.end}"
    )


class Retriever:
    """Hybrid BM25 + TF-IDF retriever over one loaded index dict."""

    def __init__(
        self,
        index: dict,
        w_bm25: float = DEFAULT_W_BM25,
        w_tfidf: float = DEFAULT_W_TFIDF,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        if w_bm25 < 0 or w_tfidf < 0 or (w_bm25 + w_tfidf) <= 0:
            raise ValueError("weights must be non-negative and not both zero")
        total = w_bm25 + w_tfidf
        self.w_bm25 = w_bm25 / total
        self.w_tfidf = w_tfidf / total
        self.k1 = k1
        self.b = b
        self.index = index
        self.chunks: list[dict] = list(index.get("chunks") or [])
        self.n_docs = len(self.chunks)
        self.df: dict[str, int] = dict(index.get("df") or {})
        avg_len = index.get("avg_len")
        if not avg_len:
            lengths = [c.get("len") or 0 for c in self.chunks]
            avg_len = (sum(lengths) / len(lengths)) if lengths else 1.0
        self.avg_len = float(avg_len) or 1.0
        # Inverted index term -> chunk positions, plus TF-IDF doc norms.
        self._postings: dict[str, list[int]] = {}
        self._doc_norms: list[float] = []
        for pos, chunk in enumerate(self.chunks):
            tf = chunk.get("tf") or {}
            for term in tf:
                self._postings.setdefault(term, []).append(pos)
            self._doc_norms.append(
                math.sqrt(
                    sum((self._tfidf_weight(count, term)) ** 2
                        for term, count in tf.items())
                )
            )

    # -- idf helpers -------------------------------------------------------
    def _doc_freq(self, term: str) -> int:
        """df from the index, falling back to counting chunks carrying it.

        Ingest may prune ``df``/``tf``; never crash on a missing term.
        """
        df = self.df.get(term)
        if df:
            return int(df)
        return len(self._postings.get(term, ()))

    def _bm25_idf(self, term: str) -> float:
        df = self._doc_freq(term)
        return math.log(1.0 + (self.n_docs - df + 0.5) / (df + 0.5))

    def _tfidf_idf(self, term: str) -> float:
        df = self._doc_freq(term)
        return math.log((1.0 + self.n_docs) / (1.0 + df)) + 1.0

    def _tfidf_weight(self, count: float, term: str) -> float:
        if count <= 0:
            return 0.0
        return (1.0 + math.log(count)) * self._tfidf_idf(term)

    # -- scoring -----------------------------------------------------------
    def bm25_score(self, query_terms: Counter, chunk: dict) -> float:
        tf = chunk.get("tf") or {}
        length = chunk.get("len") or sum(tf.values()) or 1
        norm = 1.0 - self.b + self.b * (length / self.avg_len)
        score = 0.0
        for term in query_terms:
            count = tf.get(term, 0)
            if not count:
                continue
            score += self._bm25_idf(term) * (
                count * (self.k1 + 1.0) / (count + self.k1 * norm)
            )
        return score

    def tfidf_cosine(self, query_terms: Counter, chunk: dict, pos: int) -> float:
        tf = chunk.get("tf") or {}
        doc_norm = self._doc_norms[pos] if 0 <= pos < len(self._doc_norms) else 0.0
        if not doc_norm:
            return 0.0
        dot = 0.0
        query_norm_sq = 0.0
        for term, q_count in query_terms.items():
            q_weight = self._tfidf_weight(q_count, term)
            query_norm_sq += q_weight ** 2
            d_count = tf.get(term, 0)
            if d_count:
                dot += q_weight * self._tfidf_weight(d_count, term)
        if not query_norm_sq or not dot:
            return 0.0
        return dot / (math.sqrt(query_norm_sq) * doc_norm)

    def search(self, query: str, top: int = 5) -> list[Result]:
        """Return the top-``top`` chunks for ``query``, best first.

        Only chunks matching at least one query term are candidates; a query
        whose terms match nothing returns an empty list.
        """
        query_terms = Counter(tokenize(query))
        if not query_terms or top <= 0 or not self.chunks:
            return []
        candidate_positions: set[int] = set()
        for term in query_terms:
            candidate_positions.update(self._postings.get(term, ()))
        if not candidate_positions:
            return []

        scored: list[Result] = []
        for pos in candidate_positions:
            chunk = self.chunks[pos]
            tf = chunk.get("tf") or {}
            matched = tuple(sorted(t for t in query_terms if tf.get(t)))
            scored.append(
                Result(
                    chunk=chunk,
                    bm25=self.bm25_score(query_terms, chunk),
                    tfidf=self.tfidf_cosine(query_terms, chunk, pos),
                    combined=0.0,
                    matched_terms=matched,
                    query_term_count=len(query_terms),
                )
            )
        max_bm25 = max((r.bm25 for r in scored), default=0.0)
        for result in scored:
            result.norm_bm25 = (result.bm25 / max_bm25) if max_bm25 else 0.0
            result.combined = (
                self.w_bm25 * result.norm_bm25 + self.w_tfidf * result.tfidf
            )
        scored.sort(
            key=lambda r: (
                -r.combined,
                -r.bm25,
                r.repo,
                r.path,
                r.start,
            )
        )
        return scored[:top]


def is_low_confidence(results: list[Result]) -> bool:
    """True when the results are too weak to answer from.

    See the module docstring: combined-score threshold plus an absolute
    cosine floor (max-normalised BM25 alone cannot detect a weak match).
    """
    if not results:
        return True
    best = results[0]
    coverage = (
        len(best.matched_terms) / best.query_term_count
        if best.query_term_count else 1.0
    )
    return (
        best.combined < LOW_CONFIDENCE_THRESHOLD
        or best.tfidf < MIN_COSINE
        or coverage < MIN_COVERAGE
    )


def _excerpt(result: Result, max_lines: int = 8, max_chars: int = 700) -> str:
    """Extractive excerpt: lines mentioning matched terms first, else head."""
    text = (result.chunk.get("text") or "").strip("\n")
    if not text.strip():
        return "(no text stored for this chunk)"
    lines = text.splitlines()
    matched = set(result.matched_terms)
    hits = [
        line for line in lines
        if matched and matched.intersection(tokenize(line))
    ]
    chosen = hits[:max_lines] if hits else lines[:max_lines]
    excerpt = "\n".join(chosen).strip()
    if len(excerpt) > max_chars:
        excerpt = excerpt[:max_chars].rstrip() + " …"
    if len(lines) > len(chosen):
        excerpt += "\n…"
    return excerpt


def format_answer(
    query: str,
    results: list[Result],
    index: dict,
    breakdown: bool = False,
) -> str:
    """Render an extractive, cited answer (or an honest no-coverage note)."""
    if is_low_confidence(results):
        return (
            f"I searched the indexed repos for {query!r}, but they don't "
            "seem to cover it — no chunk matched strongly enough to answer "
            "from. Try different keywords, or a repo/project name."
        )
    out = [f"Top matches for {query!r} (extractive, cited):", ""]
    for rank, result in enumerate(results, start=1):
        out.append(f"[{rank}] {citation(result)}")
        out.append(f"    {github_url(index, result)}")
        if breakdown:
            b = result.breakdown
            out.append(
                "    scores: combined={combined:.3f} "
                "bm25={bm25:.3f} (norm {norm_bm25:.3f}) "
                "tfidf={tfidf:.3f}  matched: {terms}".format(
                    terms=", ".join(result.matched_terms) or "-",
                    **b,
                )
            )
        for line in _excerpt(result).splitlines():
            out.append(f"    {line}")
        out.append("")
    return "\n".join(out).rstrip()
