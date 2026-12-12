#!/usr/bin/env python3
"""Build ``data/index.json`` from local clones of the public repos.

Usage::

    python3 build_index.py                      # ~/workspace/checked -> data/index.json
    python3 build_index.py --corpus DIR --out data/index.json
    python3 build_index.py --max-chunks 6500    # size/quality trade-off knob

The corpus is read-only input; see ingest.py for what is indexed, what is
excluded (secrets, binaries, lockfiles, minified files, ...), and the
pruning that keeps the index small enough for the browser demo.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from ingest import MAX_CHUNKS, build_index, write_index

DEFAULT_CORPUS = Path.home() / "workspace" / "checked"
DEFAULT_OUT = Path(__file__).resolve().parent / "data" / "index.json"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="build_index",
        description="Ingest local repo clones into data/index.json (schema v1).",
    )
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS,
                        help=f"directory of repo clones (default: {DEFAULT_CORPUS})")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT,
                        help=f"index output path (default: {DEFAULT_OUT})")
    parser.add_argument("--max-chunks", type=int, default=MAX_CHUNKS,
                        help=f"chunk budget (default: {MAX_CHUNKS})")
    args = parser.parse_args(argv)

    if not args.corpus.is_dir():
        print(f"Corpus not found: {args.corpus}", file=sys.stderr)
        return 2
    index = build_index(args.corpus, max_chunks=args.max_chunks)
    size = write_index(index, args.out)
    stats = index["stats"]
    print(
        f"Wrote {args.out}: {stats['repos']} repos, {stats['files']} files, "
        f"{stats['chunks']} chunks, {size / 1e6:.2f} MB, "
        f"avg_len={index['avg_len']:.1f}, vocab={len(index['df'])} terms"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
