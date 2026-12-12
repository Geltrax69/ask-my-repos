"""Tests for ingest.py using a tiny synthetic corpus (no real clones)."""

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import ingest  # noqa: E402


def make_repo(root: Path, name: str, files: dict, branch="main"):
    repo = root / name
    (repo / ".git").mkdir(parents=True)
    (repo / ".git" / "HEAD").write_text(
        f"ref: refs/heads/{branch}\n", encoding="utf-8")
    for rel, content in files.items():
        path = repo / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, bytes):
            path.write_bytes(content)
        else:
            path.write_text(content, encoding="utf-8")
    return repo


class IngestTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.corpus = Path(self.tmp.name)

    def test_branch_read_from_head_text(self):
        repo = make_repo(self.corpus, "Demo", {"README.md": "# Demo\n"},
                         branch="develop")
        self.assertEqual(ingest.read_branch(repo), "develop")
        (repo / ".git" / "HEAD").write_text("abc123\n", encoding="utf-8")
        self.assertEqual(ingest.read_branch(repo), "main")  # detached

    def test_secrets_binaries_and_lockfiles_never_indexed(self):
        make_repo(self.corpus, "Demo", {
            "README.md": "# Demo\nA demo project about widgets.\n",
            ".env": "API_KEY=supersecretvalue\n",
            "config/credentials.json": '{"token": "supersecretvalue"}',
            "cert.pem": "-----BEGIN PRIVATE KEY-----\nxyz\n",
            "package-lock.json": '{"name": "demo"}',
            "blob.py": b"\x00\x01binary",
            "node_modules/pkg/index.js": "module.exports = 'widget';\n",
            "notes.md": "token ghp_1234567890abcdefghijklmnopqrstuv here\n",
        })
        index = ingest.build_index(self.corpus)
        paths = {c["path"] for c in index["chunks"]}
        self.assertEqual(paths, {"README.md"})
        blob = str(index)
        self.assertNotIn("supersecretvalue", blob)
        self.assertNotIn("ghp_", blob)

    def test_chunk_lines_overlap_and_schema(self):
        body = "\n".join(f"line {i} widget" for i in range(1, 141)) + "\n"
        make_repo(self.corpus, "Demo", {"src/app.py": body})
        index = ingest.build_index(self.corpus)
        self.assertEqual(index["version"], 1)
        self.assertEqual(index["owner"], "Geltrax69")
        self.assertEqual(index["branches"], {"Demo": "main"})
        chunks = sorted(index["chunks"], key=lambda c: c["start"])
        self.assertEqual(chunks[0]["start"], 1)
        self.assertLessEqual(chunks[0]["end"] - chunks[0]["start"] + 1, 60)
        # 10-line overlap between consecutive chunks.
        self.assertEqual(chunks[1]["start"], chunks[0]["end"] - 9)
        self.assertEqual(chunks[-1]["end"], 140)
        for chunk in chunks:
            self.assertEqual(chunk["lang"], "python")
            self.assertGreater(chunk["len"], 0)
            self.assertIn("widget", chunk["tf"])
        self.assertEqual(index["stats"]["chunks"], len(chunks))
        self.assertEqual(index["df"]["widget"], len(chunks))

    def test_exact_duplicate_chunks_indexed_once(self):
        shared = "# Shared\nIdentical boilerplate about gadgets.\n"
        make_repo(self.corpus, "Alpha", {"README.md": shared})
        make_repo(self.corpus, "Beta", {"README.md": shared})
        index = ingest.build_index(self.corpus)
        self.assertEqual(len(index["chunks"]), 1)

    def test_title_weighting_boosts_repo_name_terms(self):
        make_repo(self.corpus, "WidgetFactory",
                  {"README.md": "# Hello\nSome prose without the name.\n"})
        index = ingest.build_index(self.corpus)
        tf = index["chunks"][0]["tf"]
        self.assertGreaterEqual(tf.get("widget", 0), 3)
        self.assertGreaterEqual(tf.get("factory", 0), 3)


if __name__ == "__main__":
    unittest.main()
