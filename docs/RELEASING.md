# Releasing

A release is a `vX.Y.Z` tag. The tag builds and tests the distributions and
attaches them to a GitHub release; PyPI is a second, deliberate step, rehearsed
first. Everything runs in `.github/workflows/release.yml`.

## Once, before the first upload

PyPI uploads use Trusted Publishing: no token exists. On
<https://pypi.org/manage/account/publishing/>, a pending publisher for the
project `lisaba-llm`: owner `kionowo`, repository `lisaba-llm`, workflow
`release.yml`, no environment. The first upload creates the project.

## Each release

1. **The version.** `pyproject.toml` carries it, and
   `python3 scripts/check_version.py` checks the package agrees. Date the
   release in `CHANGELOG.md` and write `docs/RELEASE-NOTES-X.Y.Z.md`.
2. **The tag.**

   ```bash
   git tag -a vX.Y.Z -m "lisaba-llm X.Y.Z" && git push origin vX.Y.Z
   ```

   The workflow refuses a tag that differs from the version, runs the CI,
   builds the sdist and the wheel, installs and tests the wheel on Linux,
   Windows and macOS, and creates the GitHub release. Nothing reaches PyPI.
3. **The rehearsal**, on the tag, with the default `dry_run`:

   ```bash
   gh workflow run release.yml --ref vX.Y.Z
   ```

   The `PyPI preflight` job checks the files exactly as they would be
   uploaded: `twine check --strict`, then `scripts/check_distributions.py`.
   `Publish to PyPI` is skipped.
4. **The upload**, once the rehearsal is green:

   ```bash
   gh workflow run release.yml --ref vX.Y.Z -f dry_run=false
   ```

   The files the wheel jobs tested and the preflight checked go to PyPI. A
   run from a branch instead of a tag is refused. A version on PyPI is
   permanent: a file can be deleted, never replaced.
5. **After.** Check <https://pypi.org/project/lisaba-llm/>, then
   `pip install lisaba-llm` in a clean environment.
