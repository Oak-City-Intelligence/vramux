"""The front is its own program: it imports nothing of vramux, and reaches
it through one module that speaks HTTP."""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent.parent / "workflow_front"


def test_no_module_of_the_front_imports_vramux():
    sources = sorted(PACKAGE.glob("*.py"))
    assert len(sources) > 5, PACKAGE
    for path in sources:
        for node in ast.walk(ast.parse(path.read_text())):
            names = []
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and not node.level:
                names = [node.module or ""]
            assert not [n for n in names if n.split(".")[0] == "vramux"], path.name


def test_the_front_runs_where_vramux_is_not_installed():
    # In a fresh interpreter with only the front on the path: everything
    # imports, and vramux was never loaded on the way.
    code = (
        "import sys\n"
        "import workflow_front.__main__, workflow_front.serve, workflow_front.front\n"
        "assert not [m for m in sys.modules if m.split('.')[0] == 'vramux'], 'vramux loaded'\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], cwd=PACKAGE.parent,
                          capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


def test_only_one_module_talks_to_vramux():
    # Its routes are spelled in core.py and nowhere else: the rest of the
    # front asks core.py. (The scheduler's side of the port is vramux
    # calling the front, not the other way round.)
    for path in sorted(PACKAGE.glob("*.py")):
        if path.name == "core.py":
            continue
        text = path.read_text()
        assert "/gpu/" not in text.split('"""', 2)[2], path.name
