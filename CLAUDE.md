# Repository rules for AI coding tools

These rules apply to any AI coding assistant that works in this repository.

## Attribution

1. Do not name the assistant, or the company that makes it, in any commit message, pull request title or body, issue, code comment, documentation page, or other file in this repository.
2. Do not add co-author lines, "generated with" footers, or other tool-attribution lines to commits or pull requests.
3. The repository owner is the only author of commits and pull requests.
4. Do not claim authorship or contributor credit in any text, and do not add contributors to files such as AUTHORS or CONTRIBUTORS.

## Working in the repository

5. Do not commit, push, merge or tag unless the owner asks for that step in the current request.
6. Do not rewrite published history on `main`. Use a new branch and a pull request.
7. Run the test suite before proposing a commit: `uv run --no-sync pytest`.
8. Keep secrets, local data and personal configuration out of commits. `data/`, `config.local.yaml` and `.env` files are ignored.
9. Report failing tests with their output. Do not describe work as verified unless it was run.
