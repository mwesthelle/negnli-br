"""Guard against import cycles inside the package.

Function-local imports are counted as edges. A local import that breaks a cycle
only does so until an import sorter hoists it to module scope, at which point the
package stops importing — this suite has twice been bitten by exactly that. So a
dependency is a dependency wherever the `import` statement happens to sit.

Imports under `if TYPE_CHECKING:` are excluded: they never execute, and sorters
leave them in place.
"""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

import pytest

PACKAGE = "negnli"
PACKAGE_DIR = Path(__file__).resolve().parent.parent / PACKAGE
MODULES = sorted(
    path.stem for path in PACKAGE_DIR.glob("*.py") if path.stem != "__init__"
)


def _is_type_checking_block(node: ast.If) -> bool:
    test = node.test
    return (isinstance(test, ast.Name) and test.id == "TYPE_CHECKING") or (
        isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING"
    )


def _internal_imports(module: str) -> set[str]:
    """Package-internal modules imported by `module`, at any nesting depth."""
    tree = ast.parse((PACKAGE_DIR / f"{module}.py").read_text(encoding="utf-8"))
    found: set[str] = set()

    def visit(node: ast.AST) -> None:
        if isinstance(node, ast.If) and _is_type_checking_block(node):
            for child in node.orelse:
                visit(child)
            return
        if isinstance(node, ast.ImportFrom):
            if node.level == 1 and node.module:
                found.add(node.module.split(".")[0])
            elif (
                node.level == 0
                and node.module
                and node.module.startswith(f"{PACKAGE}.")
            ):
                found.add(node.module.split(".")[1])
        for child in ast.iter_child_nodes(node):
            visit(child)

    visit(tree)
    return found & set(MODULES)


def _find_cycle(graph: dict[str, set[str]]) -> list[str] | None:
    visiting: list[str] = []
    done: set[str] = set()

    def walk(node: str) -> list[str] | None:
        if node in visiting:
            return visiting[visiting.index(node) :] + [node]
        if node in done:
            return None
        visiting.append(node)
        for neighbour in sorted(graph[node]):
            cycle = walk(neighbour)
            if cycle is not None:
                return cycle
        visiting.pop()
        done.add(node)
        return None

    for start in sorted(graph):
        cycle = walk(start)
        if cycle is not None:
            return cycle
    return None


def test_internal_import_graph_is_acyclic():
    graph = {module: _internal_imports(module) for module in MODULES}
    cycle = _find_cycle(graph)
    assert cycle is None, "import cycle: " + " -> ".join(cycle or [])


@pytest.mark.parametrize("module", MODULES)
def test_each_module_imports_first_in_a_fresh_interpreter(module):
    """Entering the package through any module must work, not just the usual one.

    `sources` is exempt from actually importing, since it needs `datasets`; it is
    still covered by the acyclicity check above.
    """
    if module == "sources":
        pytest.skip("requires the optional `datasets` dependency")
    result = subprocess.run(
        [sys.executable, "-c", f"import {PACKAGE}.{module}"],
        cwd=PACKAGE_DIR.parent,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
