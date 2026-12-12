"""Tests for retrieval.py / ask.py.

Fixture tests use a tiny hand-made index (explicit tf/df, independent of
ingest chunking). Known-question tests run against the real
``data/index.json`` and are skipped until ingest has built it.
"""

import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from collections import Counter
from unittest import mock
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import ask as ask_cli  # noqa: E402
from retrieval import (  # noqa: E402
    Retriever,
    citation,
    format_answer,
    github_url,
    is_low_confidence,
    load_index,
    tokenize,
)


def chunk(cid, repo, path, tf, start=1, end=10, text="", length=None):
    return {
        "id": cid,
        "repo": repo,
        "path": path,
        "start": start,
        "end": end,
        "lang": "markdown",
        "len": length if length is not None else sum(tf.values()),
        "text": text,
        "tf": tf,
    }


def fixture_index():
    chunks = [
        chunk(
            0, "Campfire_Cooking", "README.md",
            {"campfire": 3, "cooking": 2, "simulation": 2, "fire": 1,
             "recipe": 1},
            start=1, end=58,
            text="Campfire cooking simulation.\n"
                 "The simulation models fire and cooking over a campfire.",
        ),
        chunk(
            1, "Crazy_Wallpaper", "README.md",
            {"wallpaper": 4, "gallery": 2, "image": 2, "colour": 1,
             "palette": 1},
            start=5, end=40,
            text="A wallpaper gallery.\nBrowse wallpaper images.",
        ),
        chunk(
            2, "ColourCombos", "README.md",
            {"colour": 3, "palette": 3, "combination": 2, "wallpaper": 1},
            start=1, end=30,
            text="Colour palette combinations.\nPick a colour palette.",
        ),
        chunk(
            3, "SomeBackend", "docs/db.md",
            {"database": 3, "postgres": 2, "migration": 2, "query": 1},
            start=10, end=44,
            text="Database migrations with postgres.",
        ),
    ]
    df = {}
    for c in chunks:
        for term in c["tf"]:
            df[term] = df.get(term, 0) + 1
    return {
        "version": 1,
        "generated": "2026-12-12",
        "owner": "Geltrax69",
        "stats": {"repos": 4, "files": 4, "chunks": len(chunks)},
        "branches": {
            "Campfire_Cooking": "main",
            "Crazy_Wallpaper": "main",
            "ColourCombos": "master",
            "SomeBackend": "main",
        },
        "avg_len": sum(c["len"] for c in chunks) / len(chunks),
        "df": df,
        "chunks": chunks,
    }


class TokenizerTests(unittest.TestCase):
    def test_snake_case_whole_plus_subtokens(self):
        self.assertEqual(
            tokenize("Campfire_Cooking"),
            ["campfire_cooking", "campfire", "cooking"],
        )

    def test_camel_case_whole_plus_subtokens(self):
        self.assertEqual(
            tokenize("ColourCombos app"),
            ["colourcombos", "colour", "combos", "app"],
        )

    def test_stopwords_and_short_tokens_dropped(self):
        self.assertEqual(
            tokenize("How does the simulation work? a I x"),
            ["simulation", "work"],
        )

    def test_punctuation_and_digits(self):
        tokens = tokenize("BM25, TF-IDF! v2 sha256")
        self.assertIn("bm25", tokens)
        self.assertIn("tf", tokens)
        self.assertIn("idf", tokens)
        self.assertIn("v2", tokens)
        self.assertIn("sha256", tokens)

    def test_single_word_not_duplicated(self):
        self.assertEqual(tokenize("wallpaper wallpaper"),
                         ["wallpaper", "wallpaper"])


class ScoringTests(unittest.TestCase):
    def setUp(self):
        self.index = fixture_index()
        self.retriever = Retriever(self.index)

    def test_bm25_order_more_mentions_rank_higher(self):
        # "wallpaper": Crazy_Wallpaper tf=4 beats ColourCombos tf=1.
        results = self.retriever.search("wallpaper")
        self.assertEqual([r.repo for r in results],
                         ["Crazy_Wallpaper", "ColourCombos"])
        self.assertGreater(results[0].bm25, results[1].bm25)

    def test_bm25_length_normalisation(self):
        # Same tf, shorter chunk wins under BM25 b=0.75.
        index = fixture_index()
        index["chunks"] = [
            chunk(0, "Short", "a.md", {"zebra": 1, "apple": 1}, length=2),
            chunk(1, "Long", "b.md", {"zebra": 1, "filler": 98}, length=99),
        ]
        index["df"] = {"zebra": 2, "apple": 1, "filler": 1}
        index["avg_len"] = 50.5
        results = Retriever(index).search("zebra")
        self.assertEqual(results[0].repo, "Short")
        self.assertGreater(results[0].bm25, results[1].bm25)

    def test_tfidf_cosine_bounds_and_identity(self):
        query = Counter({"campfire": 3, "cooking": 2, "simulation": 2,
                         "fire": 1, "recipe": 1})
        exact = self.retriever.tfidf_cosine(
            query, self.index["chunks"][0], 0)
        self.assertAlmostEqual(exact, 1.0, places=6)
        orthogonal = self.retriever.tfidf_cosine(
            Counter({"database": 1}), self.index["chunks"][0], 0)
        self.assertEqual(orthogonal, 0.0)
        for result in self.retriever.search("campfire cooking simulation"):
            self.assertGreaterEqual(result.tfidf, 0.0)
            self.assertLessEqual(result.tfidf, 1.0)

    def test_hybrid_ranking_and_breakdown(self):
        results = self.retriever.search("colour palette")
        self.assertEqual(results[0].repo, "ColourCombos")
        top = results[0]
        self.assertAlmostEqual(
            top.combined,
            0.6 * top.norm_bm25 + 0.4 * top.tfidf,
            places=9,
        )
        self.assertEqual(set(top.breakdown),
                         {"bm25", "norm_bm25", "tfidf", "combined"})
        self.assertEqual(top.matched_terms, ("colour", "palette"))

    def test_weights_are_tunable_and_change_ranking(self):
        # "Repeated" hammers the rare term alpha (BM25 favourite, but its
        # filler terms dilute the cosine); "Balanced" is exactly the query
        # (cosine 1.0). Eight extra chunks make beta common, alpha rare.
        index = fixture_index()
        chunks = [
            chunk(0, "Repeated", "a.md",
                  {"alpha": 5, **{f"filler{i}": 1 for i in range(5)}},
                  length=10),
            chunk(1, "Balanced", "b.md", {"alpha": 1, "beta": 1}, length=2),
        ]
        chunks += [
            chunk(2 + i, f"Other{i}", "c.md", {"beta": 1, "other": 3},
                  length=4)
            for i in range(8)
        ]
        index["chunks"] = chunks
        index["df"] = {}
        for c in chunks:
            for term in c["tf"]:
                index["df"][term] = index["df"].get(term, 0) + 1
        index["avg_len"] = sum(c["len"] for c in chunks) / len(chunks)
        bm25_only = Retriever(index, w_bm25=1.0, w_tfidf=0.0)
        tfidf_only = Retriever(index, w_bm25=0.0, w_tfidf=1.0)
        self.assertEqual(
            bm25_only.search("alpha beta")[0].repo, "Repeated")
        self.assertEqual(
            tfidf_only.search("alpha beta")[0].repo, "Balanced")

    def test_invalid_weights_rejected(self):
        with self.assertRaises(ValueError):
            Retriever(self.index, w_bm25=0.0, w_tfidf=0.0)
        with self.assertRaises(ValueError):
            Retriever(self.index, w_bm25=-1.0)

    def test_missing_terms_are_graceful(self):
        # Term pruned from df but still present in a chunk's tf.
        index = fixture_index()
        del index["df"]["campfire"]
        results = Retriever(index).search("campfire")
        self.assertEqual(results[0].repo, "Campfire_Cooking")
        # Term absent everywhere: no results, no crash.
        self.assertEqual(self.retriever.search("kubernetes"), [])
        # Stopword-only query: nothing to search for.
        self.assertEqual(self.retriever.search("how does it work".replace(
            "work", "the")), [])


class AnswerTests(unittest.TestCase):
    def setUp(self):
        self.index = fixture_index()
        self.retriever = Retriever(self.index)

    def test_citation_and_exact_url(self):
        results = self.retriever.search("colour palette")
        top = results[0]
        self.assertEqual(citation(top), "ColourCombos/README.md:1-30")
        self.assertEqual(
            github_url(self.index, top),
            "https://github.com/Geltrax69/ColourCombos/blob/master/"
            "README.md#L1-L30",
        )

    def test_url_branch_fallback_is_main(self):
        index = fixture_index()
        index["branches"] = {}
        top = self.retriever.search("wallpaper")[0]
        self.assertEqual(
            github_url(index, top),
            "https://github.com/Geltrax69/Crazy_Wallpaper/blob/main/"
            "README.md#L5-L40",
        )

    def test_extractive_answer_contains_citation_and_excerpt(self):
        results = self.retriever.search("campfire cooking simulation")
        answer = format_answer(
            "campfire cooking simulation", results, self.index)
        self.assertIn("Campfire_Cooking/README.md:1-58", answer)
        self.assertIn(
            "https://github.com/Geltrax69/Campfire_Cooking/blob/main/"
            "README.md#L1-L58",
            answer,
        )
        self.assertIn("simulation models fire", answer)

    def test_low_confidence_no_match(self):
        results = self.retriever.search("quantum blockchain hedging")
        self.assertEqual(results, [])
        self.assertTrue(is_low_confidence(results))
        answer = format_answer("quantum blockchain hedging", results,
                               self.index)
        self.assertIn("don't seem to cover it", answer)

    def test_low_confidence_weak_incidental_match(self):
        # One query term appears once inside a long, unrelated chunk, and
        # the rest of the question matches nothing: cosine floor trips.
        index = fixture_index()
        filler = {f"term{i}": 2 for i in range(120)}
        filler["zebra"] = 1
        index["chunks"] = [
            chunk(0, "Huge", "big.md", filler, length=sum(filler.values())),
        ]
        index["df"] = {term: 1 for term in filler}
        index["avg_len"] = float(sum(filler.values()))
        retriever = Retriever(index)
        results = retriever.search(
            "zebra quantum blockchain hedging derivatives arbitrage")
        self.assertEqual(len(results), 1)  # it did match something...
        self.assertTrue(is_low_confidence(results))  # ...but too weakly
        answer = format_answer("zebra quantum", results, index)
        self.assertIn("don't seem to cover it", answer)


class CliTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.index_path = str(Path(self.tmp.name) / "index.json")
        Path(self.index_path).write_text(
            json.dumps(fixture_index()), encoding="utf-8")

    def run_cli(self, argv):
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            code = ask_cli.main(argv)
        return code, stdout.getvalue()

    def test_cli_prints_cited_answer(self):
        code, out = self.run_cli(
            ["--index", self.index_path, "campfire", "cooking"])
        self.assertEqual(code, 0)
        self.assertIn("Campfire_Cooking/README.md:1-58", out)

    def test_cli_breakdown_flag(self):
        code, out = self.run_cli(
            ["--index", self.index_path, "--breakdown", "--top", "1",
             "wallpaper"])
        self.assertEqual(code, 0)
        self.assertIn("combined=", out)
        self.assertIn("bm25=", out)
        self.assertIn("tfidf=", out)

    def test_cli_missing_index_is_clear_error(self):
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            code = ask_cli.main(
                ["--index", str(Path(self.tmp.name) / "nope.json"), "hi"])
        self.assertEqual(code, 2)
        self.assertIn("Index not found", stderr.getvalue())

    def test_llm_off_by_default_no_key_needed(self):
        index = fixture_index()
        results = Retriever(index).search("wallpaper")
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertIsNone(ask_cli.llm_answer("wallpaper", results, index))
        # And the CLI answers extractively with no key in the environment.
        with mock.patch.dict(os.environ, {}, clear=True):
            code, out = self.run_cli(
                ["--index", self.index_path, "wallpaper"])
        self.assertEqual(code, 0)
        self.assertIn("Crazy_Wallpaper", out)


REAL_INDEX = ROOT / "data" / "index.json"


@unittest.skipUnless(REAL_INDEX.exists(),
                     "data/index.json not built yet (ingest slice)")
class KnownQuestionTests(unittest.TestCase):
    """Against the real index: the obvious repo must be in the top 3."""

    @classmethod
    def setUpClass(cls):
        cls.retriever = Retriever(load_index(REAL_INDEX))

    def top_repos(self, query, n=3):
        repos = []
        for result in self.retriever.search(query, top=25):
            if result.repo not in repos:
                repos.append(result.repo)
            if len(repos) == n:
                break
        return repos

    def test_campfire_cooking_simulation(self):
        self.assertIn("Campfire_Cooking",
                      self.top_repos("campfire cooking simulation"))

    def test_wallpaper(self):
        self.assertIn("Crazy_Wallpaper", self.top_repos("wallpaper"))

    def test_colour_palette(self):
        self.assertIn("ColourCombos", self.top_repos("colour palette"))


if __name__ == "__main__":
    unittest.main()
