# Security

## Security model

- Single user, on this machine only. The server binds to loopback.
- Outbound network: model downloads on first start, and web searches you allow (see [Web lookup](web-lookup.md)).
  The web permission is enforced by the server, but it trusts the decision the UI sends with the token.
- Web result snippets are untrusted text. They are passed to the model as data, with the same instruction to
  ignore instructions inside sources as local documents get.
- Every `/api/*` request must carry a per-launch token. The token is generated at startup, passed in the URL
  fragment, and kept in `sessionStorage`. It is removed from the address bar.
- Host headers must be loopback, which blocks DNS-rebinding attacks. No CORS is configured.
- Archive extraction is in memory. Zip-slip paths, absolute paths, encrypted members and tar links are refused.
- Symlinks in folder sources are followed only when they point inside the source root.
- The app refuses to index its own `data/` folder, the project folder, and the filesystem root.

## In-app agent: what runs without approval

- **Trust ledger.** A command that can run project code (`pytest`, `python <script>`, `python -c`, `python -m <module>`
  other than `ruff` and `compileall`) runs without approval only when every code-bearing file in the project
  (`.py`, `.pyc`, `.so`, `.pth`, `conftest.py`, `test*.txt` and similar) has the content hash the user trusted.
  The ledger starts empty: nothing already in the project is trusted by default, including a `conftest.py` left by
  an earlier version. Your approved edits and approved commands add their content to the ledger. Files the agent
  wrote without approval, and files written by an approved command, stay untrusted until you approve a command
  that runs them. The approval prompt lists the untrusted files. The
  notice `CODE_NOT_REVIEWED` and the audit row `code_guard` say why a prompt appeared.
- **Cost.** A typical auto run asks once after an auto-applied edit. A changed file asks once on the next test
  command. Lint and status commands never ask.
- **Verify is automatic.** An auto edit is verified in a throw-away copy of the project with no network. It
  runs model-written code without approval, and the sandbox limits its reads and writes to that copy and the
  command temp dir. An edit to a test-setup file, or one that shadows a module name (for example `json.py`), is
  not verified automatically: it asks.
- **Modules.** `python -P -m ruff` and `python -m compileall` never import from the project. `python -m X` refuses a
  module that is not installed in the app's Python, and refuses when a project file shadows a non-pytest module.
- **Bytecode.** `PYTHONPYCACHEPREFIX` moves bytecode out of the project. The sandbox denies writes to
  `__pycache__` folders and to `.pyc`/`.pyo` files under the project and the working directory.
- **Reads.** Commands cannot read file contents under `/Users`, `/Volumes`, `/private/tmp` or the per-user temp
  folder, except the project, the working directory, the command temp dir, the Python runtime and
  `~/Library/Caches/<python>`. Directory listings stay visible. Commands refuse to run when the project folder
  contains the home folder or another private folder.
- **Arguments.** Long flags that are abbreviations of a denied flag are refused, except `--co` and `--text`
  (real flags). `--config-env` and `--doctest-glob` are denied. Colon-form values (`name:/abs/path`) are checked
  segment by segment. `@file` arguments are refused, except for `git`.
- **Residual risks.** Shadow verify runs model-written code without approval, contained by the sandbox. Data an
  unguarded command wrote from trusted inputs is trusted by design. A write made by a process that escapes the
  command's process group with `setsid` is not watched. Directory names under home stay visible. With
  `require_sandbox: false` the read and bytecode rules do not apply, but the trust gate and the bytecode prefix do.
