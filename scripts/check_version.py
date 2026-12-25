#!/usr/bin/env python3
"""One version, and it must agree everywhere it is written.

`pyproject.toml` carries the version of the distribution; the package may
carry `__version__` too, and a release is cut by pushing a `vX.Y.Z` tag.

* `python3 scripts/check_version.py` — pyproject.toml and `__version__` agree.
* `python3 scripts/check_version.py v0.1.0` — they also equal the tag. The
  release workflow runs this first, before anything is built.

Reads files only: it runs before anything is installed.
"""

from __future__ import annotations

import ast
import pathlib
import sys
import tomllib

ROOT = pathlib.Path(__file__).resolve().parent.parent


def project() -> dict:
    return tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]


def package_version(import_name: str) -> str | None:
    """`__version__` in the package's `__init__.py`, if it assigns one."""
    init = ROOT / "src" / import_name / "__init__.py"
    for node in ast.parse(init.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "__version__" for t in node.targets
        ):
            return ast.literal_eval(node.value)
    return None


def main(argv: list[str]) -> int:
    meta = project()
    version = meta["version"]
    import_name = meta["name"].replace("-", "_")
    in_package = package_version(import_name)
    if in_package is not None and in_package != version:
        print(f"✗ pyproject.toml says {version}, src/{import_name}/__init__.py says {in_package}")
        return 1
    if len(argv) > 1:
        tag = argv[1]
        expected = tag[1:] if tag.startswith("v") else tag
        if expected != version:
            print(f"✗ the tag is {tag} and pyproject.toml says {version}: set the version to {expected}")
            return 1
        print(f"✓ the tag {tag} and the version agree on {version}")
        return 0
    print(f"✓ the version is {version}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
