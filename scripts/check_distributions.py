#!/usr/bin/env python3
"""What the release would upload to PyPI, checked before it is uploaded.

A version on PyPI is permanent: a file uploaded under it can be deleted, never
replaced. So what would make a release wrong is checked on the files
themselves, in the dry run as in the real one:

* one sdist and one pure-Python wheel (`py3-none-any`), and nothing else;
* both named with the version in pyproject.toml;
* the package in the wheel, and its sources in the sdist;
* the licence and the notice in both, and the licence declared as an SPDX
  expression in the metadata.

    python3 scripts/check_distributions.py dist
"""

from __future__ import annotations

import pathlib
import re
import sys
import tarfile
import tomllib
import zipfile

ROOT = pathlib.Path(__file__).resolve().parent.parent


def metadata_field(text: str, field: str) -> str | None:
    found = re.search(rf"^{field}: (.+)$", text, re.MULTILINE)
    return found.group(1).strip() if found else None


def check(dist: pathlib.Path, name: str, version: str) -> list[str]:
    stem = name.replace("-", "_")
    problems: list[str] = []
    files = sorted(p.name for p in dist.iterdir() if p.is_file())
    wheel = f"{stem}-{version}-py3-none-any.whl"
    sdist = f"{stem}-{version}.tar.gz"
    for unexpected in sorted(set(files) - {wheel, sdist}):
        problems.append(f"{unexpected}: not one of the two files a release uploads ({wheel}, {sdist})")
    if wheel not in files:
        problems.append(f"{wheel} is missing")
    else:
        names = zipfile.ZipFile(dist / wheel).namelist()
        info = f"{stem}-{version}.dist-info"
        if f"{stem}/__init__.py" not in names:
            problems.append(f"{wheel}: the package {stem}/ is missing")
        for licence in ("LICENSE", "NOTICE"):
            if f"{info}/licenses/{licence}" not in names:
                problems.append(f"{wheel}: {info}/licenses/{licence} is missing")
        if f"{info}/METADATA" in names:
            metadata = zipfile.ZipFile(dist / wheel).read(f"{info}/METADATA").decode("utf-8")
            if metadata_field(metadata, "License-Expression") != "Apache-2.0":
                problems.append(f"{wheel}: METADATA does not declare License-Expression: Apache-2.0")
        else:
            problems.append(f"{wheel}: {info}/METADATA is missing")
    if sdist not in files:
        problems.append(f"{sdist} is missing")
    else:
        root = f"{stem}-{version}"
        names = set(tarfile.open(dist / sdist).getnames())
        for path in ("LICENSE", "NOTICE", "pyproject.toml", f"src/{stem}/__init__.py"):
            if f"{root}/{path}" not in names:
                problems.append(f"{sdist}: {path} is missing")
    return problems


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__)
        return 2
    meta = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    problems = check(pathlib.Path(argv[1]), meta["name"], meta["version"])
    for problem in problems:
        print(f"✗ {problem}")
    if problems:
        return 1
    print(f"✓ {argv[1]}: the sdist and the wheel of {meta['name']} {meta['version']}, each with its licence")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
