"""Small maintenance helpers.

Run as a module::

    python -m entopt.tools strip notebooks/
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

__all__ = ["strip_notebook_outputs"]


def strip_notebook_outputs(path: str | Path) -> bool:
    """Clear stored outputs and execution counts from one notebook.

    Returns ``True`` if the file changed.  Keeping notebooks output-free is what
    makes their diffs readable; running them locally is expected to dirty them,
    so this is a step to take before committing rather than a rule to obey while
    working.
    """
    path = Path(path)
    notebook = json.loads(path.read_text(encoding="utf-8"))

    changed = False
    for cell in notebook.get("cells", []):
        if cell.get("cell_type") != "code":
            continue
        if cell.get("outputs"):
            cell["outputs"] = []
            changed = True
        if cell.get("execution_count") is not None:
            cell["execution_count"] = None
            changed = True

    if changed:
        path.write_text(json.dumps(notebook, indent=1) + "\n", encoding="utf-8")
    return changed


def _main(argv: list[str]) -> int:  # pragma: no cover - thin CLI
    if len(argv) < 2 or argv[0] != "strip":
        print("usage: python -m entopt.tools strip <notebook-or-directory> ...")
        return 2

    targets: list[Path] = []
    for argument in argv[1:]:
        path = Path(argument)
        targets.extend(sorted(path.glob("*.ipynb")) if path.is_dir() else [path])

    for target in targets:
        print(("stripped " if strip_notebook_outputs(target) else "clean    ") + str(target))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(_main(sys.argv[1:]))
