# Development

## Tests

```bash
uv sync --extra dev                              # install pytest (dev extra)
uv run --no-sync pytest                          # fast suite (no model needed)
RUN_MLX=1 HF_HUB_OFFLINE=1 uv run --no-sync pytest   # adds real-model tests (model must be cached)
```

## Version bump policy

Bump `version` in pyproject.toml and `__version__` in localrag/__init__.py together (a test enforces equality), run `uv lock` (uv.lock records the project version), add a CHANGELOG section, then follow the release runbook. Semantic versioning: patch = fixes, minor = features, major = breaking config/data changes.

## Releasing

Releases are built with `scripts/release.sh`. In order:

1. Check that the version and CHANGELOG are ready:

```bash
scripts/release.sh check <version>
```

2. Tag the release and push the tag:

```bash
git tag -a v<version> -m "LocalRAG <version>"
git push origin v<version>
```

3. Compute the tarball sha256, read-only:

```bash
scripts/release.sh sha <version>
```

4. Write the release URL and sha256 into the tap formula:

```bash
scripts/release.sh formula <version> <sha256> <path to the tap's Formula/localrag.rb>
```

5. Publish the GitHub release with the CHANGELOG section and a `Formula sha256:` line.

6. Push the tap repository, then check the install as the README describes it: `brew test`, `localrag --version` and `localrag start --no-browser`. If that check fails, fix the formula in the tap and push again. Do not move the tag.
