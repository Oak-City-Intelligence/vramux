"""The front is its own program: it imports nothing of vramux, and reaches
it through one module that speaks HTTP."""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

import pytest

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


@pytest.mark.parametrize("module", ["peers.py", "private.py"])
def test_what_both_programs_must_agree_on_is_a_copy_kept_in_step(module):
    # The front shares no code with vramux, so the two modules both need —
    # the reader that tells callers apart, and the names of the socket files
    # they reach each other on — are copies. This holds each copy to the
    # original: the same code, docstrings aside.
    vramux_peers = PACKAGE.parent.parent.parent / "vramux" / module

    def code(path: Path) -> dict:
        out = {}
        for node in ast.parse(path.read_text()).body:
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                for inner in ast.walk(node):
                    body = getattr(inner, "body", None)
                    if isinstance(body, list) and body and isinstance(body[0], ast.Expr) \
                            and isinstance(getattr(body[0], "value", None), ast.Constant) \
                            and isinstance(body[0].value.value, str):
                        inner.body = body[1:] or [ast.Pass()]
                out[node.name] = ast.dump(node)
            elif isinstance(node, ast.Assign):
                names = [t.id for t in node.targets if isinstance(t, ast.Name)]
                if names and names[0] != "log":
                    out[names[0]] = ast.dump(node)
        return out

    ours, theirs = code(PACKAGE / module), code(vramux_peers)
    assert set(ours) == set(theirs)
    assert [name for name in ours if ours[name] != theirs[name]] == []
