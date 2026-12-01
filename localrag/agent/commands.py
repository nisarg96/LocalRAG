"""Command runner: argv allowlist plus a macOS sandbox-exec wrapper.

Rules:
- argv is a list of strings, never joined and never passed to a shell (asyncio.create_subprocess_exec only).
- classify() is the single gate. run() refuses anything classify() calls REFUSE. ASK is enforced by the caller.
- The sandbox profile (sandbox_profile) is the final text below. Checked by real subprocess tests:
  network (outbound, inbound, bind) is denied; file writes are denied except the write roots and /dev/null,
  /dev/tty and /dev/fd; protected paths are denied after the allow (last matching SBPL rule wins); a protected
  path that contains a write root is re-allowed for that root; credential directories are not readable.
  Unix sockets stay allowed. File contents under the data folders and secret-looking files under the project
  root, the cwd and the home folder are not readable; the shadow cwd and the Python runtime are re-allowed.
  File contents under /Users, /Volumes, /private/tmp and the per-user temp folder are unreadable except the
  project, the cwd, the command temp dir, the Python runtime and ~/Library/Caches/<python>. Directory listings
  stay visible. __pycache__ folders and .pyc/.pyo files cannot be written under the project or the cwd.
"""
from __future__ import annotations

import asyncio
import fnmatch
import functools
import importlib.machinery
import json
import os
import re
import shutil
import signal
import subprocess
import sysconfig
import sys
import tempfile
import time
from collections.abc import Collection, Sequence
from pathlib import Path, PurePosixPath

from localrag.agent.contracts import AgentError, CommandPolicy, CommandResult, CommandTier
from localrag.agent.sandbox import SandboxError, Workspace

EXECUTABLES: tuple[str, ...] = ("python", "git", "ruff", "pytest")
DENIED_FLAGS: frozenset[str] = frozenset({
    # pytest
    "-c", "--config-file", "--rootdir", "--basetemp", "-p", "--pyargs", "-o", "--override-ini", "--confcutdir",
    "--doctest-glob",  # E7: would turn any file into a doctest, which is code
    # ruff
    "--config", "--cache-dir", "--output-file",
    # git
    "-C", "-O", "--output", "--exec-path", "--git-dir", "--work-tree", "--upload-pack", "--ext-diff",
    "--textconv", "--no-index", "--namespace", "--super-prefix",
    "--config-env",  # env-sourced git config, the same class as -c
})
# Real flags that are proper prefixes of a denied long flag (E8): pytest --co (--collect-only), git --text.
ABBREV_EXEMPT: frozenset[str] = frozenset({"--co", "--text"})
SAFE_PATH = "/usr/bin:/bin:/usr/sbin:/sbin"
SANDBOX_EXEC = "/usr/bin/sandbox-exec"
MAX_ARG_CHARS = 1000
MAX_ARGS = 64
KILL_GRACE_S = 2.0
CREDENTIAL_DIRS = (".ssh", ".gnupg", ".aws", "Library/Keychains")


def resolve_executable(name: str) -> str | None:
    """python → sys.executable; ruff/pytest → next to sys.executable; git → SAFE_PATH lookup.
    Never consults the inherited PATH."""
    if name == "python":
        return sys.executable
    if name in ("ruff", "pytest"):
        candidate = Path(sys.executable).parent / name
        return str(candidate) if candidate.exists() else None
    if name == "git":
        return shutil.which("git", path=SAFE_PATH)
    return None


def flag_hit(arg: str, flags: Collection[str]) -> str | None:
    """Return the member of `flags` that `arg` sets, or None. `arg` starts with "-".
    Long form: the name before "=" must equal a flag, or (unless it is in ABBREV_EXEMPT) be a prefix of a long
    flag, because argparse and git accept unique abbreviations. Any such prefix is refused or asked, whatever
    its length.
    Short form: every character after the single "-" is checked, because short flags cluster
    (-qp NAME, -xcFILE) and take attached values (-pNAME, -oKEY=V, -O/abs)."""
    if arg in ("-", "--"):
        return None
    if arg.startswith("--"):
        name = arg.split("=", 1)[0]
        if name in flags:
            return name
        if len(name) > 2 and name not in ABBREV_EXEMPT:
            for flag in sorted(flags):
                if flag.startswith("--") and flag.startswith(name):
                    return flag
        return None
    for ch in arg[1:]:
        if "-" + ch in flags:
            return "-" + ch
    return None


def _flag_value(arg: str) -> str | None:
    """The value attached to a flag: after "=" for --name=value, after the first letter for -Xvalue."""
    if arg.startswith("--"):
        return arg.split("=", 1)[1] if "=" in arg else None
    return arg[2:] if len(arg) > 2 else None


def _check_path(value: str, workspace: Workspace) -> None:
    """The positional path rule; flag values use it too. Every segment of a colon, comma or equals form
    (for example --cov-report=xml:/abs/x.xml) is checked, not only the start of the whole value."""
    target = value.split("::", 1)[0]  # pytest node id suffix
    for seg in re.split(r"[:,=]", target):
        if not seg:
            continue
        if seg.startswith("/") or seg.startswith("~"):
            raise AgentError("COMMAND_REFUSED", "absolute paths and ~ are not allowed in commands")
        if ".." in Path(seg).parts:
            raise AgentError("COMMAND_REFUSED", "'..' is not allowed in commands")
        try:
            workspace.resolve(seg)
        except SandboxError as exc:
            raise AgentError("COMMAND_REFUSED", str(exc)) from exc


def matches_prefix(argv: Sequence[str], prefix: Sequence[str]) -> bool:
    return len(argv) >= len(prefix) and tuple(argv[:len(prefix)]) == tuple(prefix)


def _best_match(argv: Sequence[str], policy: CommandPolicy) -> tuple[tuple[str, ...], CommandTier] | None:
    """Longest matching prefix across allow and ask. On a tie, ASK wins."""
    best: tuple[tuple[str, ...], CommandTier] | None = None
    for tier, prefixes in ((CommandTier.ALLOW, policy.allow), (CommandTier.ASK, policy.ask)):
        for prefix in prefixes:
            if not matches_prefix(argv, prefix):
                continue
            if best is None or len(prefix) > len(best[0]) or (len(prefix) == len(best[0]) and tier is CommandTier.ASK):
                best = (tuple(prefix), tier)
    return best


def validate_args(argv: Sequence[str], workspace: Workspace, skip: int = 0) -> None:
    """Refuse malformed argv. `skip` is the length of the matched policy prefix; flag and path checks
    apply only after it, so the policy can allow flags it names itself (for example `python -c`)."""
    if not argv:
        raise AgentError("COMMAND_REFUSED", "the command is empty")
    if len(argv) > MAX_ARGS:
        raise AgentError("COMMAND_REFUSED", f"more than {MAX_ARGS} arguments")
    for arg in argv:
        if not isinstance(arg, str):
            raise AgentError("COMMAND_REFUSED", "every argument must be a string")
        if "\x00" in arg:
            raise AgentError("COMMAND_REFUSED", "arguments may not contain NUL bytes")
        if len(arg) > MAX_ARG_CHARS:
            raise AgentError("COMMAND_REFUSED", f"an argument is longer than {MAX_ARG_CHARS} characters")
    if argv[0] not in EXECUTABLES:
        raise AgentError("COMMAND_REFUSED", f"'{argv[0]}' is not an allowed executable")
    if resolve_executable(argv[0]) is None:
        raise AgentError("COMMAND_REFUSED", f"'{argv[0]}' is not installed")
    for arg in argv[max(skip, 1):]:
        if arg.startswith("@") and argv[0] != "git":  # pytest and others read argument files (E6)
            raise AgentError("COMMAND_REFUSED", "argument files (@file) are not allowed")
        if arg.startswith("-"):
            hit = flag_hit(arg, DENIED_FLAGS)
            if hit is not None:
                raise AgentError("COMMAND_REFUSED",
                                 f"the flag '{hit}' is not allowed (short flags are checked letter by letter; "
                                 "pass a flag's value as a separate argument)")
            value = _flag_value(arg)
            if value:
                _check_path(value, workspace)
            continue
        _check_path(arg, workspace)


def classify(argv: Sequence[str], policy: CommandPolicy, workspace: Workspace) -> tuple[CommandTier, str]:
    """Return (tier, reason). Order: argument validation → REFUSE; longest matching prefix in allow/ask
    (ask wins a tie); no match → REFUSE; ALLOW plus an ask flag → ASK."""
    match = _best_match(argv, policy) if argv else None
    skip = len(match[0]) if match else 0
    try:
        validate_args(argv, workspace, skip=skip)
        if (name := python_module(argv)) is not None:
            # Shadow check only here; the installed-module check runs in SandboxedCommandRunner.run().
            check_module(name, workspace.root, shadow_check=name in NON_EXEC_MODULES, installed_check=False)
    except AgentError as exc:
        return CommandTier.REFUSE, exc.message
    if match is None:
        return CommandTier.REFUSE, "this command is not in the allowlist"
    tier = match[1]
    if tier is CommandTier.ALLOW and any(
            a.startswith("-") and flag_hit(a, policy.ask_flags) is not None for a in argv[skip:]):
        return CommandTier.ASK, "a flag in this command writes files and needs approval"
    if tier is CommandTier.ASK:
        return CommandTier.ASK, "this command needs approval"
    return CommandTier.ALLOW, "allowed"


TEST_SETUP_NAMES = frozenset({"conftest.py", "setup.cfg", "pytest.ini", ".pytest.ini", "tox.ini", "pyproject.toml",
                              "sitecustomize.py", "usercustomize.py"})
TEST_SETUP_GLOBS = ("test_*.py", "*_test.py", "*.pth")
TEST_SETUP_DIRS = frozenset({"tests", "test"})


def is_test_setup_path(rel: str) -> bool:
    """True for files that change what a test run executes before or while collecting (compared in lower case)."""
    parts = [p.lower() for p in PurePosixPath(rel).parts]
    if not parts:
        return False
    name = parts[-1]
    if name in TEST_SETUP_NAMES or any(fnmatch.fnmatchcase(name, g) for g in TEST_SETUP_GLOBS):
        return True
    return any(p in TEST_SETUP_DIRS for p in parts[:-1])


NON_EXEC_MODULES: frozenset[str] = frozenset({"ruff", "compileall"})  # run with -P; never import project code


@functools.lru_cache(maxsize=1)
def installed_dirs() -> tuple[str, ...]:
    """stdlib, lib-dynload, platstdlib, purelib, platlib of sys.executable's environment, realpath'd, deduped.
    These come before any .pth-added entry on sys.path, so a module found here is the one `python -P -m` loads."""
    p = sysconfig.get_paths()
    cands = [p["stdlib"], os.path.join(p["stdlib"], "lib-dynload"), p["platstdlib"],
             os.path.join(p["platstdlib"], "lib-dynload"), p["purelib"], p["platlib"]]
    return tuple(dict.fromkeys(_real(c) for c in cands if os.path.isdir(c)))


def python_module(argv: Sequence[str]) -> str | None:
    """The module of `python -m X ...`, else None."""
    return argv[2] if len(argv) >= 3 and argv[0] == "python" and argv[1] == "-m" else None


def check_module(name: str, cwd: Path, *, shadow_check: bool = True, installed_check: bool = True) -> None:
    """Refuse `python -m name` unless name is a plain module installed in the app's Python (installed_check)
    and, when shadow_check, cwd holds no module or package of that name."""
    if not name.isidentifier():  # refuses dotted names and junk
        raise AgentError("COMMAND_REFUSED", "python -m takes a plain module name")
    if installed_check:
        spec = importlib.machinery.PathFinder.find_spec(name, list(installed_dirs()))
        if spec is None or spec.origin is None:  # origin None: namespace package, refused
            raise AgentError("COMMAND_REFUSED", f"python -m {name}: '{name}' is not installed in the app's Python")
    if shadow_check and importlib.machinery.PathFinder.find_spec(name, [str(cwd)]) is not None:
        raise AgentError("COMMAND_REFUSED", f"a file in the project folder shadows the module '{name}'")


def carries_code(argv: Sequence[str]) -> bool:
    """python -c CODE or python - (code from stdin): the argv itself is code. Scans interpreter options only."""
    if not argv or argv[0] != "python":
        return False
    for a in argv[1:]:
        if a == "-" or (a.startswith("-c") and not a.startswith("--")):
            return True
        if a == "-m" or not a.startswith("-"):
            return False
    return False


def runs_project_code(argv: Sequence[str]) -> bool:
    """True when the command can execute code from the project: pytest, python <script>, python -c,
    python -m <module not in NON_EXEC_MODULES>. NON_EXEC_MODULES run with -P (see launch_argv)."""
    if not argv:
        return False
    if argv[0] == "pytest":
        return True
    if argv[0] != "python":
        return False
    return python_module(argv) not in NON_EXEC_MODULES


def launch_argv(argv: Sequence[str], exe: str) -> list[str]:
    """The real argv. NON_EXEC_MODULES get -P (cwd not on sys.path). pytest keeps cwd on sys.path."""
    if python_module(argv) in NON_EXEC_MODULES:
        return [exe, "-P", *argv[1:]]
    return [exe, *argv[1:]]


def _real(path: Path | str) -> str:
    return os.path.realpath(str(path))


DIR_EXCLUDE = "(require-not (vnode-type DIRECTORY))"
SECRET_NAME_RE = (
    r"(\.[Ee][Nn][Vv][^/]*"
    r"|[^/]*\.([Pp][Ee][Mm]|[Kk][Ee][Yy]|[Pp]12|[Pp][Ff][Xx]|[Kk][Dd][Bb][Xx])"
    r"|[Ii][Dd]_([Rr][Ss][Aa]|[Ee][Dd]25519)[^/]*"
    r"|[Cc][Rr][Ee][Dd][Ee][Nn][Tt][Ii][Aa][Ll][Ss][^/]*"
    r"|[^/]*\.[Kk][Ee][Yy][Cc][Hh][Aa][Ii][Nn][^/]*"
    r"|\.[Nn][Ee][Tt][Rr][Cc]|\.[Nn][Pp][Mm][Rr][Cc]|\.[Pp][Yy][Pp][Ii][Rr][Cc]|\.[Pp][Gg][Pp][Aa][Ss][Ss]"
    r"|\.[Gg][Ii][Tt]-[Cc][Rr][Ee][Dd][Ee][Nn][Tt][Ii][Aa][Ll][Ss]"
    r"|[Cc][Oo][Nn][Ff][Ii][Gg]\.[Ll][Oo][Cc][Aa][Ll]\.[Yy][Aa][Mm][Ll])"
)


def _ere_escape(path: str) -> str:
    return "".join("\\" + ch if ch in ".^$|?*+()[]{}" else ch for ch in path)


def _ci(text: str) -> str:
    return "".join(f"[{c.upper()}{c.lower()}]" if c.isalpha() else _ere_escape(c) for c in text)


def _within(path: str, base: str) -> bool:
    return path == base or path.startswith(base.rstrip("/") + "/")


def sandbox_profile(write_roots: Sequence[Path], protected: Sequence[Path] = (), *,
                    read_denied: Sequence[Path] = (), data_roots: Sequence[Path] = (),
                    secret_roots: Sequence[Path] = (), runtime_dirs: Sequence[Path] = (),
                    code_roots: Sequence[Path] = (), read_private: Sequence[Path] = (),
                    read_allowed: Sequence[Path] = ()) -> str:
    """SBPL text for sandbox-exec -p. See the module docstring for the verified behaviour.
    read_denied: folders whose file contents are unreadable. data_roots: folders whose `data/` child (any case)
    is unreadable. secret_roots: folders under which secret-looking files are unreadable at any depth.
    runtime_dirs: folders re-allowed for reading after the denies (the Python runtime).
    read_private: folders whose file contents are unreadable (deny by default). read_allowed: folders re-allowed
    for reading after read_private (the project, the cwd, the command temp dir, the Python runtime)."""
    roots, prot, reads, datas, secrets, runtimes, privates, allowed = (
        list(dict.fromkeys(_real(p) for p in group))
        for group in (write_roots, protected, read_denied, data_roots, secret_roots, runtime_dirs,
                      read_private, read_allowed)
    )
    for path in roots + prot + reads + datas + secrets + runtimes + privates + allowed:
        if '"' in path or "\\" in path or "\n" in path:
            raise ValueError("sandbox paths may not contain quotes, backslashes or newlines")
    home = _real(Path.home())
    lines = [
        "(version 1)",
        "(allow default)",
        "(deny network-outbound (remote ip))",
        "(deny network-inbound (local ip))",
        "(deny network-bind (local ip))",
        "(deny file-write*)",
        "(allow file-write* "
        + " ".join(f'(subpath "{r}")' for r in roots)
        + ' (literal "/dev/null") (literal "/dev/tty") (regex #"^/dev/fd/"))',
    ]
    if prot:
        lines.append("(deny file-write* " + " ".join(f'(subpath "{p}")' for p in prot) + ")")
        # A root inside a protected path stays writable (last matching rule wins).
        for root in roots:
            if any(root == p or root.startswith(p.rstrip("/") + "/") for p in prot):
                lines.append(f'(allow file-write* (subpath "{root}"))')
    # Bytecode is code: no __pycache__ folder and no .pyc/.pyo file may be written under the code roots (E5).
    # Lower case is enough: sandbox-exec matches case-insensitively on this macOS build (locked by a test).
    for c in dict.fromkeys(_real(p) for p in code_roots):
        lines.append(f'(deny file-write* (regex #"^{_ere_escape(c)}/(.*/)?(__pycache__(/|$)|[^/]*\\.py[co]$)"))')
    # Deny by default outside the project: file contents under the private roots are unreadable, then the
    # allowed folders are re-allowed (last matching rule wins). Directory listings stay visible.
    for p in privates:
        lines.append(f'(deny file-read-data (require-all {DIR_EXCLUDE} (subpath "{p}")))')
    for a in allowed:
        lines.append(f'(allow file-read-data (subpath "{a}"))')
    lines.append(
        "(deny file-read* " + " ".join(f'(subpath "{home}/{d}")' for d in CREDENTIAL_DIRS) + ")"
    )
    # File contents only (file-read-data): stat and directory listing stay allowed, so file names stay visible
    # and pytest can still collect while data/ and .env exist.
    data_name = _ci("data")
    for d in reads:  # A. data folders: contents of files are unreadable (subpath and case-folded regex)
        lines.append(f'(deny file-read-data (require-all {DIR_EXCLUDE} (subpath "{d}")))')
    for s in datas:
        lines.append(f'(deny file-read-data (require-all {DIR_EXCLUDE} '
                     f'(regex #"^{_ere_escape(s)}/{data_name}(/|$)")))')
    data_dirs = reads + [s + "/data" for s in datas]
    for w in roots:  # B. a write root inside a denied data folder stays readable (last matching rule wins)
        if any(_within(w.lower(), x.lower()) for x in data_dirs):
            lines.append(f'(allow file-read-data (subpath "{w}"))')
    for s in secrets:  # C. secret-looking files at any depth under these folders
        lines.append(f'(deny file-read-data (require-all {DIR_EXCLUDE} '
                     f'(regex #"^{_ere_escape(s)}/(.*/)?{SECRET_NAME_RE}$")))')
    for r in runtimes:  # D. the Python runtime stays readable (certifi cacert.pem etc. inside .venv)
        lines.append(f'(allow file-read-data (subpath "{r}"))')
    return "\n".join(lines) + "\n"


def cap_output(text: str, cap: int) -> tuple[str, bool]:
    """Keep the head and the tail of text, joined by an omission marker, when text is longer than cap."""
    if len(text) <= cap:
        return text, False
    half = cap // 2
    omitted = len(text) - 2 * half
    return f"{text[:half]}\n...[{omitted} chars omitted]...\n{text[-half:] if half else ''}", True


class _OutputBuffer:
    """Bounded stream buffer: the first `cap` bytes and a rolling tail of `cap` bytes."""

    def __init__(self, cap: int):
        self.cap = cap
        self.head = b""
        self.tail = b""
        self.total = 0

    def feed(self, data: bytes) -> None:
        self.total += len(data)
        if len(self.head) < self.cap:
            take = self.cap - len(self.head)
            self.head += data[:take]
            data = data[take:]
        if data:
            self.tail = (self.tail + data)[-self.cap:]

    def text(self) -> tuple[str, bool]:
        head = self.head.decode("utf-8", errors="replace")
        tail = self.tail.decode("utf-8", errors="replace")
        omitted = self.total - len(self.head) - len(self.tail)
        if omitted <= 0:
            return head + tail, False
        return f"{head}\n...[{omitted} chars omitted]...\n{tail}", True


def _group_alive(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _send_group(pgid: int, sig: int) -> None:
    try:
        os.killpg(pgid, sig)
    except ProcessLookupError:
        pass


async def _terminate_group(proc: asyncio.subprocess.Process) -> None:
    """SIGTERM the whole process group, wait up to KILL_GRACE_S, then SIGKILL."""
    pgid = proc.pid
    _send_group(pgid, signal.SIGTERM)
    deadline = time.monotonic() + KILL_GRACE_S
    while time.monotonic() < deadline and _group_alive(pgid):
        await asyncio.sleep(0.05)
    if _group_alive(pgid):
        _send_group(pgid, signal.SIGKILL)
    await proc.wait()


def default_private_roots() -> list[Path]:
    """Folders whose file contents commands cannot read: other users' and the home folder (credentials
    anywhere under home), external volumes, /private/tmp and the per-user temp folder."""
    roots = [Path("/Users"), Path("/Volumes"), Path("/private/tmp"), Path(_real(Path.home()))]
    t = Path(_real(tempfile.gettempdir()))
    if str(t).startswith("/private/var/folders/") and len(t.parts) >= 6:
        roots.append(Path(*t.parts[:6]))  # /private/var/folders/<a>/<b> (T and C)
    return [r for r in dict.fromkeys(roots) if r.exists()]


@functools.lru_cache(maxsize=1)
def interpreter_dirs() -> tuple[str, ...]:
    """sys.path of sys.executable as a fresh `python -I` sees it (no cwd, no PYTHONPATH), plus the prefixes."""
    try:
        out = subprocess.run([sys.executable, "-I", "-c", "import sys, json; print(json.dumps(sys.path))"],
                             capture_output=True, text=True, timeout=20, cwd=tempfile.gettempdir(),
                             env={"PATH": SAFE_PATH})
        paths = json.loads(out.stdout) if out.returncode == 0 else list(sys.path[1:])
    except (OSError, subprocess.SubprocessError, ValueError):
        paths = list(sys.path[1:])
    return tuple(dict.fromkeys(_real(p) for p in [*paths, sys.prefix, sys.base_prefix] if p and os.path.isdir(p)))


class SandboxedCommandRunner:  # implements contracts.CommandRunner
    def __init__(self, workspace: Workspace, policy: CommandPolicy, *,
                 extra_cwd_roots: Sequence[Path] = (), protected_paths: Sequence[Path] = (),
                 sandbox_exec: str | None = SANDBOX_EXEC, read_private_roots: Sequence[Path] | None = None):
        self.workspace = workspace
        self.policy = policy
        self.extra_cwd_roots = tuple(Path(_real(p)) for p in extra_cwd_roots)
        self.protected_paths = tuple(Path(_real(p)) for p in protected_paths)
        self.sandbox_exec = sandbox_exec
        self.read_private_roots = (default_private_roots() if read_private_roots is None
                                   else [Path(_real(p)) for p in read_private_roots])

    def _private_roots(self) -> list[Path]:
        return list(self.read_private_roots)

    def _read_allowed(self, cwd: Path, tmpdir: Path) -> list[Path]:
        home = _real(Path.home()).lower()
        root = str(self.workspace.root).lower()
        denied = [str(p).lower() for p in self._read_denied()]
        out = [self.workspace.root, cwd, tmpdir]
        exe_names = {os.path.basename(sys.executable), os.path.basename(_real(sys.executable))}
        out += [Path(_real(Path.home())) / "Library" / "Caches" / n for n in sorted(exe_names)]  # Vision OCR (E10)
        for c in interpreter_dirs():
            low = c.lower()
            if _within(home, low) or _within(root, low) or any(_within(d, low) for d in denied):
                continue  # never re-allow home, an ancestor of the project, or a data folder
            out.append(Path(c))
        return list(dict.fromkeys(out))

    def classify(self, argv: Sequence[str]) -> CommandTier:
        return classify(argv, self.policy, self.workspace)[0]

    def explain_refusal(self, argv: Sequence[str]) -> str:
        return classify(argv, self.policy, self.workspace)[1]

    def _protected_for(self, cwd: Path) -> list[Path]:
        protected = [cwd / ".git"]
        protected += [cwd / name for name in (".venv", "venv") if (cwd / name).is_dir()]
        protected += [Path(_real(sys.prefix)), Path(_real(sys.base_prefix))]
        protected += list(self.protected_paths)
        return protected

    def _read_denied(self) -> list[Path]:
        return [Path(_real(p)) for p in self.workspace.extra_refused] + [Path(_real(self.workspace.root / "data"))]

    def _data_roots(self, cwd: Path) -> list[Path]:
        return list(dict.fromkeys([self.workspace.root, cwd]))

    def _secret_roots(self, cwd: Path) -> list[Path]:
        # Home is included so code cannot read ~/.netrc, ~/.git-credentials, ~/.pypirc etc. by absolute path
        # (HOME is set to the temp dir, but absolute paths still work). Runtime dirs under home (uv, pyenv)
        # are re-allowed by rule D.
        return list(dict.fromkeys([self.workspace.root, cwd, Path(_real(Path.home()))]))

    def _runtime_dirs(self, cwd: Path) -> list[Path]:
        cands = [Path(sys.prefix), Path(sys.base_prefix)]
        cands += [base / n for base in (self.workspace.root, cwd) for n in (".venv", "venv") if (base / n).is_dir()]
        denied = [str(p).lower() for p in self._read_denied()]
        root = str(self.workspace.root).lower()
        out: list[Path] = []
        for c in cands:
            real = _real(c)
            low = real.lower()
            if _within(root, low) or any(_within(d, low) for d in denied):
                continue  # never re-allow a folder that contains the project root or a data folder
            if Path(real) not in out:
                out.append(Path(real))
        return out

    def _cwd(self, cwd: Path | None) -> Path:
        root = self.workspace.root
        if cwd is None:
            return root
        real = Path(_real(cwd))
        if real == root:
            return real
        if any(real == r or r in real.parents for r in self.extra_cwd_roots):
            return real
        raise AgentError("COMMAND_REFUSED", "the working directory is outside the allowed roots")

    async def run(self, argv: Sequence[str], *, timeout_s: float | None = None, cwd: Path | None = None,
                  cancel: "asyncio.Event | None" = None) -> CommandResult:
        argv = list(argv)
        tier, reason = classify(argv, self.policy, self.workspace)
        if tier is CommandTier.REFUSE:
            raise AgentError("COMMAND_REFUSED", reason)
        work_dir = self._cwd(cwd)
        if self.policy.require_sandbox and (
                self.sandbox_exec is None or not os.path.exists(self.sandbox_exec)):
            raise AgentError("COMMAND_SANDBOX_UNAVAILABLE", "the macOS sandbox is required but unavailable")
        exe = resolve_executable(argv[0])
        assert exe is not None  # validate_args has already checked it
        timeout = min(timeout_s or self.policy.timeout_s, self.policy.max_timeout_s)

        if (name := python_module(argv)) is not None:
            # Refuse modules this Python does not have, and shadowing files in the cwd for -P modules.
            check_module(name, work_dir, shadow_check=name in NON_EXEC_MODULES)

        privates = self._private_roots()
        root_low = str(self.workspace.root).lower()
        if any(_within(str(p).lower(), root_low) for p in privates) or root_low in ("/", "/users"):
            raise AgentError("COMMAND_REFUSED", "commands cannot run when the project folder contains your home "
                                                "folder or another private folder")

        tmpdir = Path(tempfile.mkdtemp(prefix="localrag-cmd-"))
        try:
            cmd = launch_argv(argv, exe)
            if self.policy.require_sandbox:
                profile = sandbox_profile(
                    [work_dir, tmpdir], self._protected_for(work_dir),
                    read_denied=self._read_denied(), data_roots=self._data_roots(work_dir),
                    secret_roots=self._secret_roots(work_dir), runtime_dirs=self._runtime_dirs(work_dir),
                    code_roots=[self.workspace.root, work_dir], read_private=privates,
                    read_allowed=self._read_allowed(work_dir, tmpdir))
                cmd = [self.sandbox_exec, "-p", profile, *cmd]
            env = {
                "PATH": f"{os.path.dirname(sys.executable)}:{SAFE_PATH}",
                "HOME": str(tmpdir),
                "TMPDIR": str(tmpdir),
                "LANG": "en_US.UTF-8",
                "PYTHONDONTWRITEBYTECODE": "1",
                "PYTHONPYCACHEPREFIX": str(tmpdir / "pycache"),
                "PYTHONNOUSERSITE": "1",
                "NO_COLOR": "1",
                "GIT_TERMINAL_PROMPT": "0",
                "GIT_CONFIG_NOSYSTEM": "1",
                "GIT_CONFIG_GLOBAL": "/dev/null",
                "PIP_NO_INDEX": "1",
                "HF_HUB_OFFLINE": "1",
            }
            started = time.monotonic()
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
                start_new_session=True,
                cwd=str(work_dir),
                env=env,
            )
            buf = _OutputBuffer(self.policy.output_cap_chars)

            async def pump() -> None:
                assert proc.stdout is not None
                while True:
                    chunk = await proc.stdout.read(65536)
                    if not chunk:
                        break
                    buf.feed(chunk)

            reader = asyncio.ensure_future(pump())
            proc_wait = asyncio.ensure_future(proc.wait())
            cancel_wait = asyncio.ensure_future(cancel.wait()) if cancel is not None else None
            watch = {proc_wait} | ({cancel_wait} if cancel_wait is not None else set())
            try:
                done, _ = await asyncio.wait(watch, timeout=timeout, return_when=asyncio.FIRST_COMPLETED)
            except asyncio.CancelledError:
                await _terminate_group(proc)
                reader.cancel()
                raise
            timed_out = not done
            cancelled = not timed_out and proc_wait not in done
            if timed_out or cancelled:
                await _terminate_group(proc)
            else:
                _send_group(proc.pid, signal.SIGKILL)  # reap any background leftovers in the group
            if cancel_wait is not None and not cancel_wait.done():
                cancel_wait.cancel()
            try:
                await asyncio.wait_for(reader, timeout=KILL_GRACE_S)
            except (asyncio.TimeoutError, Exception):
                reader.cancel()
            text, truncated = buf.text()
            killed = timed_out or cancelled
            return CommandResult(
                argv=tuple(argv),
                exit_code=None if killed else proc.returncode,
                timed_out=timed_out,
                cancelled=cancelled,
                output=text,
                truncated=truncated,
                duration_ms=int((time.monotonic() - started) * 1000),
            )
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)
