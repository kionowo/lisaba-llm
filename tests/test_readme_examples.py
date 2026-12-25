"""The README's examples run, and print what the README says they print.

Each ```python block is executed in a fresh interpreter. A `print(...)` line
ending in `# <text>` states its output: the lines printed must be those texts,
in order. A block whose first line starts with `# Needs` calls a real service:
it is not run, but every name it imports from this package must exist, and
every method it calls on an object of this package must exist.
"""

from __future__ import annotations

import ast
import importlib
import re
import subprocess
import sys
from pathlib import Path

import pytest

README = Path(__file__).resolve().parent.parent / "README.md"
PACKAGE = "lisaba_llm"
BLOCKS = re.findall(r"```python\n(.*?)```", README.read_text(encoding="utf-8"), re.S)


def expected_output(code: str) -> list[str]:
    return [line.split("#", 1)[1].strip() for line in code.splitlines()
            if line.lstrip().startswith("print(") and "#" in line]


def test_the_readme_has_examples():
    assert BLOCKS, "README.md has no ```python example"


@pytest.mark.parametrize("code", [b for b in BLOCKS if not b.startswith("# Needs")])
def test_a_runnable_example_prints_what_the_readme_says(code: str, tmp_path: Path):
    run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         cwd=tmp_path, timeout=120)
    assert run.returncode == 0, run.stderr
    expected = expected_output(code)
    if expected:
        assert run.stdout.strip().splitlines() == expected, run.stdout


def test_the_examples_that_need_a_service_name_what_exists():
    for code in (b for b in BLOCKS if b.startswith("# Needs")):
        check_names(code)


def check_names(code: str) -> None:
    tree = ast.parse(code)
    module = importlib.import_module(PACKAGE)
    imported = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.split(".")[0] == PACKAGE:
            source = importlib.import_module(node.module)
            for alias in node.names:
                assert hasattr(source, alias.name), f"{node.module} has no {alias.name}"
                imported[alias.asname or alias.name] = getattr(source, alias.name)
    classes = [v for v in imported.values() if isinstance(v, type)]
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            owner = imported.get(node.value.id)
            if owner is not None:
                assert hasattr(owner, node.attr), f"{node.value.id} has no {node.attr}"
            elif node.value.id not in {"asyncio", "os", "sys"} and classes:
                # An instance of one of this package's classes (``service.x``).
                assert any(hasattr(cls, node.attr) for cls in classes), (
                    f"no class imported from {PACKAGE} has {node.attr}")
