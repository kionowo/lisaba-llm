"""lisaba-llm is a base: it imports nothing of lisaba, in code or in a string.

Read from the installed package, so the suite checks what was shipped. An
import of `lisaba` that only runs on some path would pass every other test in
an environment where lisaba happens to be installed, and fail for a consumer
who installed this library alone. A string naming a lisaba module — for
`importlib`, `patch()` or a template — is the same dependency, spelled so
that no import statement shows it.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import lisaba_llm

PACKAGE = Path(lisaba_llm.__file__).resolve().parent

#: `lisaba` or `lisaba.<module>` as an imported name; `lisaba_llm` is not it.
_LISABA_MODULE = re.compile(r"^lisaba(\.|$)")

#: A dotted path into lisaba written in a string.
_LISABA_PATH = re.compile(r"(?<![\w.])lisaba\.[a-z_]+")


def lisaba_imports(source: str) -> list[str]:
    found = []
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found += [f"{node.lineno}: import {a.name}" for a in node.names if _LISABA_MODULE.match(a.name)]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module and _LISABA_MODULE.match(node.module):
            found.append(f"{node.lineno}: from {node.module} import ...")
    return found


def lisaba_module_strings(source: str) -> list[str]:
    """Strings that are a lisaba module path, outside docstrings: a docstring
    may say where an idea comes from, a string used as a path may not."""
    tree = ast.parse(source)
    docstrings = {
        id(node.body[0].value)
        for node in ast.walk(tree)
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
        and node.body and isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant)
    }
    return [
        f"{node.lineno}: {node.value!r}"
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
        and id(node) not in docstrings and _LISABA_PATH.search(node.value)
    ]


def _sources():
    files = sorted(PACKAGE.rglob("*.py"))
    assert files, f"no source found under {PACKAGE}"
    return [(path, path.read_text(encoding="utf-8")) for path in files]


def test_no_module_of_lisaba_is_imported():
    found = [f"{path.name}:{hit}" for path, text in _sources() for hit in lisaba_imports(text)]
    assert found == []


def test_no_string_names_a_module_of_lisaba():
    found = [f"{path.name}:{hit}" for path, text in _sources() for hit in lisaba_module_strings(text)]
    assert found == []


def test_the_checks_see_what_they_are_for():
    planted = (
        '"""Mentions lisaba.core in a docstring, which is allowed."""\n'
        "import lisaba\n"
        "from lisaba.core import x\n"
        "import lisaba_llm\n"
        "from . import retry\n"
        "target = 'lisaba.core.utils.errors'\n"
    )
    assert lisaba_imports(planted) == ["2: import lisaba", "3: from lisaba.core import ..."]
    assert lisaba_module_strings(planted) == ["6: 'lisaba.core.utils.errors'"]
