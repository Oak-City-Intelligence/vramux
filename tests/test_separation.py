"""vramux holds no front: it imports nothing from one, and has none of a
front's modules. What a front needs of it, it asks over HTTP."""

from __future__ import annotations

import ast
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent.parent / "vramux"

# What moved out to a front, by the names it had here.
MOVED = ("standin", "workflow", "validate")


def imports(path: Path) -> set:
    """Every module a file imports, by top-level name, with relative ones
    spelled `.name`."""
    found = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            found |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                names = [node.module] if node.module else [a.name for a in node.names]
                found |= {"." + name.split(".")[0] for name in names}
            elif node.module:
                found.add(node.module.split(".")[0])
    return found


def test_vramux_has_none_of_a_fronts_modules_and_imports_none():
    sources = sorted(PACKAGE.glob("*.py"))
    assert sources, PACKAGE
    assert not [p.name for p in sources if p.stem in MOVED]
    for path in sources:
        mine = imports(path)
        assert "workflow_front" not in mine, path.name
        assert not mine & {"." + name for name in MOVED}, path.name


def test_the_router_serves_no_front_port():
    # A front is another process on its own port. Nothing here binds one.
    from vramux import router

    assert not hasattr(router, "Front")
    assert "TCPSite" not in (PACKAGE / "router.py").read_text()
