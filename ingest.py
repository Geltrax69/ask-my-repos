"""Ingest local clones of the public repos into ``data/index.json`` (schema v1).

Pure Python standard library. The corpus directory (default
``~/workspace/checked``) holds one clone per public repo and is treated as
**read-only**: this module never writes to it and never runs git inside it
(the checked-out branch is read from ``.git/HEAD`` as plain text).

What gets indexed
-----------------
README + source/docs text via an extension allowlist (see ``LANG_BY_EXT``).
Excluded: VCS/dependency/build directories, binaries, lockfiles, minified
files (very long average line length), files over 200 KB, files that fail
UTF-8 decoding or contain NUL bytes, and anything secret-named
(``.env*``, ``*credential*``, ``*secret*``, ``*.pem``/``*.key``,
service-account / google-services files, ...). Chunks containing a strong
credential pattern (private-key header, ``ghp_``/``github_pat_``/``sk-``
token shapes, AWS access-key ids) are dropped as a second line of defence.
JSON/XML are only indexed for a few manifest names (``package.json``,
``AndroidManifest.xml``, ...) -- bulk JSON is usually data, not prose/code,
and bloats the index. Loose files sitting directly in the corpus root are
skipped: they belong to no GitHub repo, so no honest citation URL exists.

Chunking / tokenising
---------------------
Each file is split into windows of at most 60 lines and ~280 tokens
(whichever comes first, so dense prose and sparse code produce chunks of
comparable token length for BM25 length normalisation) with a 10-line
overlap. ``start`` /
``end`` are exact 1-based line numbers. ``len`` and ``tf`` come from
``retrieval.tokenize`` imported directly, so ingest and query tokenisation
cannot drift apart.

Size pruning (trade-offs, measured against the real corpus)
------------------------------------------------------------
The raw corpus is ~44 MB of eligible text across ~5,400 files, which would
produce a 30 MB+ index -- too slow to fetch/parse in the browser demo.
Target is <= ~12 MB (hard cap ~15 MB), reached by, in order:

1. **Chunk budget with per-repo quotas.** At most ``MAX_CHUNKS`` chunks are
   kept. Each repo gets a quota proportional to ``sqrt(its candidate
   chunks)`` (min ``MIN_REPO_CHUNKS``, max ``MAX_REPO_CHUNKS``), so every
   repo is represented but big repos still get more room. Within a repo,
   chunks are taken by priority: root README > other README > docs/*.md >
   other Markdown > root config > shallow source > deep source > tests,
   earlier chunks of a file before later ones. Trade-off: deep source in
   huge repos is sampled, not exhaustive; READMEs/docs (what questions are
   usually about) are kept whole.
2. **Stored text cap.** ``text`` is capped at ``TEXT_CAP`` characters;
   ``tf``/``len`` are computed over the *full* chunk and citations stay
   exact. Trade-off: excerpts can only quote the stored head of a chunk.
3. **Per-chunk tf cap.** Only the best terms are kept (``TF_CAP`` for
   code, ``TF_CAP_PROSE`` for markdown/text, whose vocabulary is richer
   and which natural-language questions mostly target), ranked by
   frequency in the chunk with corpus-commonness as tie-break -- real
   vocabulary survives over one-off identifiers/typos. Pure-digit or
   >32-char tokens (hashes, ids) are dropped. Trade-off: a term mentioned
   once in a dense chunk may not be searchable there.
4. **Ultra-common term pruning.** Terms appearing in more than
   ``MAX_DF_FRACTION`` of kept chunks (``import``, ``function``, ...) are
   removed from ``tf`` -- they carry almost no idf weight anyway and
   inflate document norms.
5. **Exact-duplicate chunks** (copied boilerplate / agent logs present in
   several repos) are indexed once, keeping the highest-priority
   occurrence, so duplicates cannot crowd the result list or waste the
   chunk budget. Trade-off: the duplicate is cited under one repo only.
6. **Title field weighting** (BM25F-style, approximated in ``tf``): repo
   name + file-path tokens are added to each chunk's ``tf`` with weight
   3 for READMEs, 2 for other prose, 1 for code, so "which project does
   X" questions find the project whose name/path says X. ``len`` and
   ``text`` still describe the chunk body only.
7. ``df`` is emitted for exactly the terms surviving in some chunk's
   ``tf`` (the web UI needs it; pruning it further would zero idf there).
   Compact JSON separators throughout.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

from retrieval import tokenize

__all__ = ["build_index", "write_index", "read_branch", "iter_repo_files"]

OWNER = "Geltrax69"

# --- pruning knobs (see module docstring) ---------------------------------
MAX_CHUNKS = 5200
MIN_REPO_CHUNKS = 25
MAX_REPO_CHUNKS = 400
TEXT_CAP = 700
TF_CAP = 70
TF_CAP_PROSE = 150  # markdown/text: richer vocabulary, natural-language queries
MAX_DF_FRACTION = 0.40
CHUNK_LINES = 60
CHUNK_OVERLAP = 10
CHUNK_MAX_TOKENS = 280  # dense prose/code hits this before 60 lines
MAX_FILE_BYTES = 200_000
MAX_AVG_LINE = 300  # chars; above this a file is treated as minified/data

LANG_BY_EXT = {
    ".md": "markdown", ".mdx": "markdown", ".markdown": "markdown",
    ".rst": "rst", ".txt": "text",
    ".py": "python", ".js": "javascript", ".mjs": "javascript",
    ".cjs": "javascript", ".ts": "typescript", ".tsx": "tsx",
    ".jsx": "jsx", ".dart": "dart", ".go": "go", ".java": "java",
    ".kt": "kotlin", ".kts": "kotlin", ".swift": "swift",
    ".c": "c", ".h": "c", ".cpp": "cpp", ".cc": "cpp", ".cxx": "cpp",
    ".hpp": "cpp", ".cs": "csharp", ".html": "html", ".htm": "html",
    ".css": "css", ".scss": "scss", ".sass": "sass", ".less": "less",
    ".sh": "shell", ".bash": "shell", ".zsh": "shell",
    ".yml": "yaml", ".yaml": "yaml", ".toml": "toml", ".sql": "sql",
    ".rs": "rust", ".php": "php", ".rb": "ruby", ".vue": "vue",
    ".svelte": "svelte", ".gradle": "gradle",  # .properties excluded: config, secret-prone
    ".lua": "lua", ".pl": "perl", ".r": "r", ".scala": "scala",
    ".ex": "elixir", ".exs": "elixir", ".erl": "erlang", ".hs": "haskell",
    ".ml": "ocaml", ".clj": "clojure", ".groovy": "groovy",
    ".ps1": "powershell", ".bat": "batch", ".cmd": "batch",
    ".tf": "terraform", ".proto": "protobuf", ".graphql": "graphql",
    ".gql": "graphql", ".prisma": "prisma",
}
# Manifests worth indexing despite their bulk-data extensions.
LANG_BY_NAME = {
    "package.json": "json", "composer.json": "json",
    "manifest.json": "json", "tsconfig.json": "json",
    "androidmanifest.xml": "xml", "pom.xml": "xml",
    "readme": "markdown", "dockerfile": "dockerfile",
    "makefile": "makefile", "cmakelists.txt": "cmake",
}

SKIP_DIRS = frozenset({
    ".git", ".hg", ".svn", "node_modules", "vendor", "build", "dist",
    "target", "Pods", ".dart_tool", ".next", ".nuxt", "out", "bin", "obj",
    ".venv", "venv", "__pycache__", ".gradle", "DerivedData", "coverage",
    ".cache", ".terraform", "Library", "Temp", "Logs", ".idea", ".vscode",
    "bower_components", "third_party", "extern", ".tox", ".mypy_cache",
    ".pytest_cache", "site-packages", "Pods", "Carthage", ".build",
    "intermediates", "generated", ".angular", ".svelte-kit", ".agents", ".Muse",
})

LOCKFILES = frozenset({
    "package-lock.json", "yarn.lock", "pnpm-lock.yaml", "pubspec.lock",
    "cargo.lock", "go.sum", "composer.lock", "gemfile.lock", "poetry.lock",
    "pipfile.lock", "flake.lock", "bun.lockb",
})

# Secret-named files are never indexed, whatever their extension.
_SECRET_NAME = re.compile(
    r"(^\.env($|\.)|credential|secret|\.pem$|\.key$|\.p12$|\.keystore$|"
    r"^id_rsa|^id_ed25519|service[-_]?account|google-services|"
    r"api[-_]?key|access[-_]?token|private[-_]?key|\.keystore|"
    r"keystore\.properties|local\.properties$)",
    re.IGNORECASE,
)
# Strong credential shapes inside chunk text: drop the chunk outright.
_SECRET_CONTENT = re.compile(
    r"(-----BEGIN [A-Z ]*PRIVATE KEY-----|ghp_[A-Za-z0-9]{20,}|"
    r"github_pat_[A-Za-z0-9_]{20,}|sk-[A-Za-z0-9]{20,}|"
    r"AKIA[0-9A-Z]{16}|xox[baprs]-[A-Za-z0-9-]{10,})"
)
# Quoted credential assignments, e.g. password = "hunter2hunter2".
# Placeholder/fixture values are allowed through.
_CREDENTIAL_ASSIGN = re.compile(
    r"""(?i)(?:api[_-]?key|secret|password|passwd|access[_-]?token|token)"""
    r"""\s*[:=]\s*["']([A-Za-z0-9_\-+/=]{12,})["']"""
)
_PLACEHOLDER = re.compile(
    r"(?i)(your|example|placeholder|xxxx|change|test|fake|dummy|mock|"
    r"sample|demo|todo|insert|replace|redacted|firebase_|_here|\.\.\.)"
)


def _has_secret(body: str) -> bool:
    if _SECRET_CONTENT.search(body):
        return True
    return any(not _PLACEHOLDER.search(m.group(1))
               for m in _CREDENTIAL_ASSIGN.finditer(body))
_GENERATED_NAME = re.compile(
    r"(\.min\.(js|css)$|\.map$|\.g\.dart$|\.freezed\.dart$|\.snap$|"
    r"\.bundle\.js$|_pb2\.py$|\.pb\.go$)",
    re.IGNORECASE,
)


def read_branch(repo_dir: Path) -> str:
    """Checked-out branch from ``.git/HEAD`` as plain text (no git run)."""
    try:
        head = (repo_dir / ".git" / "HEAD").read_text(
            encoding="utf-8", errors="strict").strip()
    except (OSError, UnicodeDecodeError):
        return "main"
    prefix = "ref: refs/heads/"
    if head.startswith(prefix) and head[len(prefix):]:
        return head[len(prefix):]
    return "main"  # detached HEAD / unexpected content


def _lang_for(path: Path) -> str | None:
    name = path.name.lower()
    if name in LANG_BY_NAME:
        return LANG_BY_NAME[name]
    return LANG_BY_EXT.get(path.suffix.lower())


def _is_indexable_name(path: Path) -> bool:
    name = path.name
    lower = name.lower()
    if lower in LOCKFILES or _GENERATED_NAME.search(lower):
        return False
    if _SECRET_NAME.search(name):
        return False
    # .env.example / .env.sample document variable *names*; still skip --
    # the .env* rule above already caught them, deliberately.
    return _lang_for(path) is not None


def iter_repo_files(repo_dir: Path):
    """Yield indexable file paths under one repo clone (read-only walk)."""
    for dirpath, dirnames, filenames in os.walk(repo_dir):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
        for filename in sorted(filenames):
            path = Path(dirpath) / filename
            if _is_indexable_name(path):
                yield path


def _read_text(path: Path) -> str | None:
    """File text, or None if too big / binary / not UTF-8 / minified."""
    try:
        if path.stat().st_size > MAX_FILE_BYTES:
            return None
        raw = path.read_bytes()
    except OSError:
        return None
    if b"\x00" in raw:
        return None
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return None
    if text:
        lines = text.count("\n") + 1
        if len(text) / lines > MAX_AVG_LINE:
            return None  # minified bundle or data dump
    return text


def _priority(rel_path: str, lang: str, chunk_index: int) -> float:
    """Higher = keep first when a repo's quota forces sampling."""
    parts = rel_path.split("/")
    name = parts[-1].lower()
    depth = len(parts) - 1
    if depth == 0 and name.startswith("readme"):
        base = 100.0
    elif name.startswith("readme"):
        base = 90.0
    elif lang == "markdown" and ("docs" in parts or "doc" in parts):
        base = 80.0
    elif lang == "markdown":
        base = 70.0
    elif depth == 0 and lang in ("yaml", "toml", "gradle", "json", "text"):
        base = 60.0
    elif any(p in ("test", "tests", "__tests__", "spec") for p in parts):
        base = 25.0
    elif lang in ("css", "scss", "sass", "less", "html"):
        base = 35.0
    elif depth <= 2:
        base = 50.0
    else:
        base = 40.0
    return base - depth * 2.0 - chunk_index * 0.5


def _chunk_file(repo: str, rel_path: str, lang: str, text: str) -> list[dict]:
    lines = text.splitlines()
    chunks = []
    index = 0
    start = 0
    while start < len(lines):
        # Grow the window to at most CHUNK_LINES lines / CHUNK_MAX_TOKENS
        # tokens (always at least one line, however dense).
        end = start
        approx_tokens = 0
        while end < len(lines) and end - start < CHUNK_LINES:
            approx_tokens += len(tokenize(lines[end]))
            end += 1
            if approx_tokens >= CHUNK_MAX_TOKENS:
                break
        window = lines[start:end]
        if not window:
            break
        body = "\n".join(window)
        tokens = tokenize(body)
        if tokens and not _has_secret(body):
            tf = Counter(tokens)
            # Title field weighting (see module docstring, pruning #6).
            name = rel_path.split("/")[-1].lower()
            weight = 3 if name.startswith("readme") else (
                2 if lang in ("markdown", "text", "rst") else 1)
            stem = rel_path.rsplit(".", 1)[0].replace("/", " ")
            for token in tokenize(f"{repo} {stem}"):
                tf[token] += weight
            chunks.append({
                "repo": repo,
                "path": rel_path,
                "start": start + 1,
                "end": start + len(window),
                "lang": lang,
                "len": len(tokens),
                "text": body[:TEXT_CAP],
                "_tf": tf,
                "_body_hash": hashlib.sha1(body.encode("utf-8")).hexdigest(),
                "_priority": _priority(rel_path, lang, index),
            })
        index += 1
        if end >= len(lines):
            break
        start = max(start + 1, end - CHUNK_OVERLAP)
    return chunks


def _select(candidates_by_repo: dict[str, list[dict]],
            max_chunks: int) -> list[dict]:
    """Per-repo sqrt quotas, priority order inside each repo."""
    total = sum(len(v) for v in candidates_by_repo.values())
    if total <= max_chunks:
        selected = [c for v in candidates_by_repo.values() for c in v]
    else:
        weights = {repo: math.sqrt(len(v))
                   for repo, v in candidates_by_repo.items() if v}
        weight_sum = sum(weights.values()) or 1.0
        selected = []
        leftovers = []
        for repo, chunks in candidates_by_repo.items():
            ordered = sorted(
                chunks,
                key=lambda c: (-c["_priority"], c["path"], c["start"]))
            quota = int(round(max_chunks * weights.get(repo, 0) / weight_sum))
            quota = max(MIN_REPO_CHUNKS, min(MAX_REPO_CHUNKS, quota))
            quota = min(quota, len(ordered))
            selected.extend(ordered[:quota])
            leftovers.extend(ordered[quota:])
        # Quotas are approximate: trim/fill to the exact budget by priority.
        if len(selected) > max_chunks:
            selected.sort(key=lambda c: (-c["_priority"], c["repo"],
                                         c["path"], c["start"]))
            # Never trim a repo below its floor while others keep more.
            counts = Counter(c["repo"] for c in selected)
            kept, excess = [], len(selected) - max_chunks
            for chunk in reversed(selected):
                if excess and counts[chunk["repo"]] > MIN_REPO_CHUNKS:
                    counts[chunk["repo"]] -= 1
                    excess -= 1
                    continue
                kept.append(chunk)
            selected = kept
        elif len(selected) < max_chunks:
            leftovers.sort(key=lambda c: (-c["_priority"], c["repo"],
                                          c["path"], c["start"]))
            counts = Counter(c["repo"] for c in selected)
            for chunk in leftovers:
                if len(selected) >= max_chunks:
                    break
                if counts[chunk["repo"]] >= MAX_REPO_CHUNKS:
                    continue  # per-repo cap holds during fill too
                selected.append(chunk)
                counts[chunk["repo"]] += 1
    selected.sort(key=lambda c: (c["repo"], c["path"], c["start"]))
    return selected


def _prune_tf(chunks: list[dict]) -> dict[str, int]:
    """Apply tf cap + ultra-common pruning in place; return df."""
    df: Counter = Counter()
    for chunk in chunks:
        for term in chunk["_tf"]:
            df[term] += 1
    # Minimum ceiling so tiny corpora do not prune everything.
    ceiling = max(MAX_DF_FRACTION * len(chunks), 20) if chunks else 0
    final_df: Counter = Counter()
    for chunk in chunks:
        items = [
            (term, count) for term, count in chunk["_tf"].items()
            if not term.isdigit() and len(term) <= 32
            and df[term] <= ceiling
        ]
        items.sort(key=lambda kv: (-kv[1], -df[kv[0]], kv[0]))
        cap = (TF_CAP_PROSE if chunk["lang"] in ("markdown", "text", "rst")
               else TF_CAP)
        chunk["tf"] = dict(items[:cap])
        for term in chunk["tf"]:
            final_df[term] += 1
        del chunk["_tf"], chunk["_priority"], chunk["_body_hash"]
    return dict(final_df)


def build_index(corpus: Path, max_chunks: int = MAX_CHUNKS) -> dict:
    """Build the schema-v1 index dict from a directory of repo clones."""
    corpus = Path(corpus)
    repos = sorted(p for p in corpus.iterdir() if p.is_dir())
    branches: dict[str, str] = {}
    candidates: dict[str, list[dict]] = defaultdict(list)
    for repo_dir in repos:
        repo = repo_dir.name
        branches[repo] = read_branch(repo_dir)
        for path in iter_repo_files(repo_dir):
            text = _read_text(path)
            if text is None or not text.strip():
                continue
            rel = path.relative_to(repo_dir).as_posix()
            file_chunks = _chunk_file(repo, rel, _lang_for(path), text)
            if file_chunks:
                candidates[repo].extend(file_chunks)
    # Exact-duplicate chunks indexed once (pruning #5): keep the
    # highest-priority occurrence of each identical chunk body.
    seen: set[str] = set()
    deduped: dict[str, list[dict]] = defaultdict(list)
    all_candidates = [c for v in candidates.values() for c in v]
    all_candidates.sort(key=lambda c: (-c["_priority"], c["repo"],
                                       c["path"], c["start"]))
    for chunk in all_candidates:
        if chunk["_body_hash"] in seen:
            continue
        seen.add(chunk["_body_hash"])
        deduped[chunk["repo"]].append(chunk)
    chunks = _select(dict(deduped), max_chunks)
    df = _prune_tf(chunks)
    for cid, chunk in enumerate(chunks):
        chunk["id"] = cid
        # Stable key order matching the documented schema.
        chunks[cid] = {
            "id": cid, "repo": chunk["repo"], "path": chunk["path"],
            "start": chunk["start"], "end": chunk["end"],
            "lang": chunk["lang"], "len": chunk["len"],
            "text": chunk["text"], "tf": chunk["tf"],
        }
    avg_len = (sum(c["len"] for c in chunks) / len(chunks)) if chunks else 0.0
    return {
        "version": 1,
        "generated": date.today().isoformat(),
        "owner": OWNER,
        # Stats describe what is actually in the index (after pruning),
        # not the larger candidate pool it was sampled from.
        "stats": {
            "repos": len({c["repo"] for c in chunks}),
            "files": len({(c["repo"], c["path"]) for c in chunks}),
            "chunks": len(chunks),
        },
        "branches": branches,
        "avg_len": avg_len,
        "df": df,
        "chunks": chunks,
    }


def write_index(index: dict, out: Path) -> int:
    """Write compact JSON; return byte size."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(index, ensure_ascii=False, separators=(",", ":"))
    out.write_text(payload, encoding="utf-8")
    return len(payload.encode("utf-8"))
