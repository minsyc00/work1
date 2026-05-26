from __future__ import annotations

import importlib.util
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Callable, Iterable, List, Optional


PROJECT_ROOT = Path(__file__).resolve().parents[2]
ARTICLE_DIR = PROJECT_ROOT / "article"


@dataclass
class ArticleTask:
    name: str
    path: Path


def discover_articles(pattern: Optional[str] = None, name: Optional[str] = None) -> List[ArticleTask]:
    """
    Discover article scripts under ARTICLE_DIR.

    - Only `.py` files
    - Skip files starting with underscore
    - Optional name/pattern filtering on stem
    """
    if not ARTICLE_DIR.exists():
        return []

    candidates: Iterable[Path] = ARTICLE_DIR.glob("*.py")
    tasks: List[ArticleTask] = []

    for p in candidates:
        if p.name.startswith("_"):
            continue

        stem = p.stem
        if name is not None and stem != name:
            continue
        if pattern is not None and pattern not in stem:
            continue

        tasks.append(ArticleTask(name=stem, path=p))

    tasks.sort(key=lambda t: t.name)
    return tasks


def _import_from_path(path: Path, module_name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot create spec for module '{module_name}' at {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def run_articles(tasks: List[ArticleTask]) -> None:
    """
    Run `run()` in each discovered article module.
    """
    if not tasks:
        print("No article scripts found to run.")
        return

    print("Will run the following article scripts:")
    for t in tasks:
        print(f"  - {t.name} ({t.path})")

    for t in tasks:
        print(f"\n=== Running article: {t.name} ===")
        start = time.time()
        try:
            module_name = f"article_{t.name}"
            module = _import_from_path(t.path, module_name)
            runner = getattr(module, "run", None)
            if not callable(runner):
                print(f"  [SKIP] No callable 'run' found in {t.path}")
            else:
                runner()
        except Exception as exc:  # noqa: BLE001
            print(f"  [ERROR] Exception while running {t.name}: {exc}")
        finally:
            elapsed = time.time() - start
            print(f"=== Finished {t.name} in {elapsed:.3f}s ===")

