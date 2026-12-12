#!/usr/bin/env python3
"""Ask My Repos CLI — cited, extractive answers over the indexed repos.

Usage::

    python3 ask.py "how does the campfire cooking simulation work?"
    python3 ask.py --top 3 --breakdown "colour palette"
    python3 ask.py --index data/index.json "wallpaper"

By default this is fully offline and extractive: it prints the best-matching
chunks with ``repo/path:start-end`` citations and GitHub URLs, and says
plainly when the repos don't seem to cover the question. No API key is ever
required.

Optional LLM generation (off by default)
----------------------------------------
If -- and only if -- the environment variable ``ASK_MY_REPOS_LLM_KEY`` is
set, the retrieved chunks are also sent to an OpenAI-compatible
chat-completions endpoint to draft a prose answer grounded in those chunks
(with citations). Configure with:

* ``ASK_MY_REPOS_LLM_KEY``   -- API key (enables the feature)
* ``ASK_MY_REPOS_LLM_URL``   -- endpoint (default: OpenAI chat completions)
* ``ASK_MY_REPOS_LLM_MODEL`` -- model name (default: ``gpt-4o-mini``)

The key is read from the environment only, never printed or stored. Any LLM
error falls back to the extractive answer. Low-confidence questions never
reach the LLM: there is nothing grounded to generate from.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request

from retrieval import (
    DEFAULT_W_BM25,
    DEFAULT_W_TFIDF,
    Retriever,
    citation,
    format_answer,
    github_url,
    is_low_confidence,
    load_index,
)

DEFAULT_INDEX = "data/index.json"
LLM_KEY_ENV = "ASK_MY_REPOS_LLM_KEY"
LLM_URL_ENV = "ASK_MY_REPOS_LLM_URL"
LLM_MODEL_ENV = "ASK_MY_REPOS_LLM_MODEL"
DEFAULT_LLM_URL = "https://api.openai.com/v1/chat/completions"
DEFAULT_LLM_MODEL = "gpt-4o-mini"


def llm_answer(query: str, results: list, index: dict) -> str | None:
    """Optional grounded generation. Returns None unless a key is set.

    Clearly separated from retrieval: stdlib ``urllib`` only, called only
    when ``ASK_MY_REPOS_LLM_KEY`` is present in the environment, and only
    with chunks that already passed the confidence check.
    """
    key = os.environ.get(LLM_KEY_ENV)
    if not key or is_low_confidence(results):
        return None
    sources = "\n\n".join(
        f"[{i}] {citation(r)} ({github_url(index, r)})\n"
        f"{(r.chunk.get('text') or '')[:2000]}"
        for i, r in enumerate(results, start=1)
    )
    payload = {
        "model": os.environ.get(LLM_MODEL_ENV, DEFAULT_LLM_MODEL),
        "messages": [
            {
                "role": "system",
                "content": (
                    "Answer only from the numbered source chunks provided. "
                    "Cite every claim with its [n] source number. If the "
                    "sources do not answer the question, say so plainly. "
                    "Never invent details that are not in the sources."
                ),
            },
            {
                "role": "user",
                "content": f"Question: {query}\n\nSources:\n{sources}",
            },
        ],
        "temperature": 0,
    }
    request = urllib.request.Request(
        os.environ.get(LLM_URL_ENV, DEFAULT_LLM_URL),
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {key}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            data = json.load(response)
        return data["choices"][0]["message"]["content"].strip()
    except (urllib.error.URLError, KeyError, IndexError, ValueError) as exc:
        print(f"(LLM generation failed: {exc}; showing extractive answer)",
              file=sys.stderr)
        return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="ask",
        description="Ask questions over Geltrax's indexed public repos. "
                    "Extractive answers with citations; no API key needed.",
    )
    parser.add_argument("question", nargs="+", help="the question to ask")
    parser.add_argument("--top", type=int, default=5,
                        help="number of chunks to show (default: 5)")
    parser.add_argument("--index", default=DEFAULT_INDEX,
                        help=f"index path (default: {DEFAULT_INDEX})")
    parser.add_argument("--breakdown", action="store_true",
                        help="show bm25/tfidf/combined scores per result")
    parser.add_argument("--w-bm25", type=float, default=DEFAULT_W_BM25,
                        help=f"BM25 weight (default: {DEFAULT_W_BM25})")
    parser.add_argument("--w-tfidf", type=float, default=DEFAULT_W_TFIDF,
                        help=f"TF-IDF weight (default: {DEFAULT_W_TFIDF})")
    args = parser.parse_args(argv)
    query = " ".join(args.question)

    try:
        index = load_index(args.index)
    except FileNotFoundError:
        print(
            f"Index not found: {args.index}\n"
            "Build it first (ingest writes data/index.json), or pass "
            "--index PATH.",
            file=sys.stderr,
        )
        return 2
    except (ValueError, json.JSONDecodeError) as exc:
        print(f"Could not load index {args.index}: {exc}", file=sys.stderr)
        return 2

    try:
        retriever = Retriever(index, w_bm25=args.w_bm25, w_tfidf=args.w_tfidf)
    except ValueError as exc:
        parser.error(str(exc))
        return 2  # unreachable; parser.error exits

    results = retriever.search(query, top=args.top)
    generated = llm_answer(query, results, index)
    if generated:
        print(generated)
        print("\nSources:")
        for rank, result in enumerate(results, start=1):
            print(f"[{rank}] {citation(result)}")
            print(f"    {github_url(index, result)}")
        if args.breakdown:
            print()
            print(format_answer(query, results, index, breakdown=True))
    else:
        print(format_answer(query, results, index, breakdown=args.breakdown))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
