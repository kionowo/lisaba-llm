"""scripts/check_distributions.py refuses what PyPI would make permanent.

A release that passes, and one planted case per check.
"""

from __future__ import annotations

import io
import sys
import tarfile
import zipfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from check_distributions import check  # noqa: E402

NAME = "lisaba-llm"
STEM = "lisaba_llm"
V = "0.1.0"


def wheel(dist: Path, *, version: str = V, tag: str = "py3-none-any", package: bool = True,
          licences=("LICENSE", "NOTICE"), expression: str | None = "Apache-2.0") -> Path:
    path = dist / f"{STEM}-{version}-{tag}.whl"
    info = f"{STEM}-{version}.dist-info"
    with zipfile.ZipFile(path, "w") as z:
        if package:
            z.writestr(f"{STEM}/__init__.py", "")
        for licence in licences:
            z.writestr(f"{info}/licenses/{licence}", "text")
        metadata = f"Metadata-Version: 2.4\nName: {NAME}\n"
        if expression:
            metadata += f"License-Expression: {expression}\n"
        z.writestr(f"{info}/METADATA", metadata)
    return path


def sdist(dist: Path, *, version: str = V, leave_out: str | None = None) -> Path:
    path = dist / f"{STEM}-{version}.tar.gz"
    with tarfile.open(path, "w:gz") as t:
        for name in ("LICENSE", "NOTICE", "pyproject.toml", f"src/{STEM}/__init__.py"):
            if name == leave_out:
                continue
            member = tarfile.TarInfo(f"{STEM}-{version}/{name}")
            member.size = 1
            t.addfile(member, io.BytesIO(b"x"))
    return path


@pytest.fixture
def dist(tmp_path: Path) -> Path:
    wheel(tmp_path)
    sdist(tmp_path)
    return tmp_path


def only(problems: list[str], fragment: str) -> None:
    assert len(problems) == 1 and fragment in problems[0], problems


def test_a_complete_release_passes(dist: Path):
    assert check(dist, NAME, V) == []


def test_another_file_beside_them_is_refused(dist: Path):
    (dist / "bandit.json").write_text("{}")
    only(check(dist, NAME, V), "bandit.json")


def test_a_wheel_of_another_version_is_refused(tmp_path: Path):
    wheel(tmp_path, version="0.2.0")
    sdist(tmp_path)
    problems = check(tmp_path, NAME, V)
    assert any("0.2.0" in p for p in problems) and any("is missing" in p for p in problems), problems


def test_a_platform_wheel_is_refused(tmp_path: Path):
    wheel(tmp_path, tag="cp312-cp312-linux_x86_64")
    sdist(tmp_path)
    problems = check(tmp_path, NAME, V)
    assert any("linux_x86_64" in p for p in problems), problems


def test_a_wheel_without_the_package_is_refused(tmp_path: Path):
    wheel(tmp_path, package=False)
    sdist(tmp_path)
    only(check(tmp_path, NAME, V), "package")


def test_a_wheel_without_the_notice_is_refused(tmp_path: Path):
    wheel(tmp_path, licences=("LICENSE",))
    sdist(tmp_path)
    only(check(tmp_path, NAME, V), "licenses/NOTICE")


def test_a_wheel_without_the_licence_expression_is_refused(tmp_path: Path):
    wheel(tmp_path, expression=None)
    sdist(tmp_path)
    only(check(tmp_path, NAME, V), "License-Expression")


def test_an_sdist_without_the_sources_is_refused(tmp_path: Path):
    wheel(tmp_path)
    sdist(tmp_path, leave_out=f"src/{STEM}/__init__.py")
    only(check(tmp_path, NAME, V), "__init__.py is missing")


def test_no_sdist_is_refused(tmp_path: Path):
    wheel(tmp_path)
    only(check(tmp_path, NAME, V), ".tar.gz is missing")
