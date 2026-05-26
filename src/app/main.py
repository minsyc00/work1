from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .executor import ARTICLE_DIR, discover_articles, run_articles


def _ensure_project_root_on_path() -> None:
    """
    Ensure the project root (parent of `src`) is on sys.path so that
    runtime imports from `article/` work as expected if needed.
    """
    this_file = Path(__file__).resolve()
    src_dir = this_file.parents[1]
    project_root = src_dir.parent
    root_str = str(project_root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Batch run article scripts from the `article` directory."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--all",
        action="store_true",
        help="Run all article scripts.",
    )
    group.add_argument(
        "--name",
        type=str,
        help="Run a single article script matching the given name (filename without .py).",
    )
    group.add_argument(
        "--pattern",
        type=str,
        help="Run all article scripts whose name contains the given pattern.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    _ensure_project_root_on_path()

    parser = build_parser()
    args = parser.parse_args(argv)

    if args.all:
        tasks = discover_articles()
    elif args.name:
        tasks = discover_articles(name=args.name)
    elif args.pattern:
        tasks = discover_articles(pattern=args.pattern)
    else:
        parser.error("One of --all, --name, or --pattern must be specified.")
        return 1

    if not ARTICLE_DIR.exists():
        print(f"Article directory does not exist: {ARTICLE_DIR}")
        return 1

    run_articles(tasks)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

