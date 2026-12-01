from __future__ import annotations

import asyncio
import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

from localrag.agent import commands
from localrag.agent.commands import (
    SECRET_NAME_RE,
    SandboxedCommandRunner,
    _ci,
    _ere_escape,
    cap_output,
    carries_code,
    check_module,
    classify,
    is_test_setup_path,
    launch_argv,
    resolve_executable,
    runs_project_code,
    sandbox_profile,
)
from localrag.agent.contracts import AgentError, CommandPolicy, CommandTier
from localrag.agent.sandbox import Workspace

requires_sandbox = pytest.mark.skipif(
    not os.path.exists("/usr/bin/sandbox-exec"), reason="needs /usr/bin/sandbox-exec"
)

ENV_KEYS = {
    "PATH", "HOME", "TMPDIR", "LANG", "PYTHONDONTWRITEBYTECODE", "PYTHONPYCACHEPREFIX", "PYTHONNOUSERSITE", "NO_COLOR",
    "GIT_TERMINAL_PROMPT", "GIT_CONFIG_NOSYSTEM", "GIT_CONFIG_GLOBAL", "PIP_NO_INDEX", "HF_HUB_OFFLINE",
    # macOS adds this key to every process itself; the runner does not pass it.
    "__CF_USER_TEXT_ENCODING",
}


def make_policy(**kw) -> CommandPolicy:
    base = dict(
        allow=(("python", "-m", "pytest"), ("git", "status"), ("git", "diff"), ("python", "-m", "ruff")),
        ask=(("python", "-m", "ruff", "check"),),
    )
    base.update(kw)
    return CommandPolicy(**base)


@pytest.fixture
def root(tmp_path: Path) -> Path:
    r = tmp_path / "root"
    r.mkdir()
    return r


@pytest.fixture
def ws(root: Path) -> Workspace:
    return Workspace(root)


@pytest.mark.parametrize("argv, tier", [
    (["python", "-m", "pytest", "-q"], CommandTier.ALLOW),
    (["python", "-m", "ruff", "check", "--fix", "x.py"], CommandTier.ASK),
    (["python", "-m", "pip", "install", "x"], CommandTier.REFUSE),
    (["bash", "-c", "ls"], CommandTier.REFUSE),
    (["git", "push"], CommandTier.REFUSE),
    (["git", "status"], CommandTier.ALLOW),
])
def test_classify(argv, tier, ws):
    assert classify(argv, make_policy(), ws)[0] is tier


def test_longest_prefix_wins_and_ask_flags_upgrade(ws):
    policy = CommandPolicy(allow=(("python",),), ask=(("python", "-m", "pytest"),))
    assert classify(["python", "-m", "pytest", "-q"], policy, ws)[0] is CommandTier.ASK
    plain = CommandPolicy(allow=(("python", "-m", "pytest"),), ask=())
    assert classify(["python", "-m", "pytest", "-q"], plain, ws)[0] is CommandTier.ALLOW
    # --fix is an ask flag by default, so an ALLOW prefix still upgrades to ASK.
    assert classify(["python", "-m", "pytest", "--fix"], plain, ws)[0] is CommandTier.ASK


@pytest.mark.parametrize("argv", [
    ["python", "-m", "pytest", "--rootdir=/"],
    ["python", "-m", "pytest", "-c", "x.ini"],
    ["python", "-m", "pytest", "-p", "evil"],
    ["git", "-c", "core.pager=x", "diff"],
    ["git", "diff", "--output=x"],
    ["git", "--exec-path=/tmp", "status"],
])
def test_refuses_denied_flags(argv, ws):
    assert classify(argv, make_policy(), ws)[0] is CommandTier.REFUSE


@pytest.mark.parametrize("target", ["/etc/passwd", "../x", "~/x", "data/app.db", ".env"])
def test_refuses_path_escapes(target, ws):
    argv = ["python", "-m", "pytest", target]
    assert classify(argv, make_policy(), ws)[0] is CommandTier.REFUSE


def test_python_maps_to_sys_executable_not_path(monkeypatch):
    monkeypatch.setenv("PATH", "/nonexistent")
    assert resolve_executable("python") == sys.executable


def test_sandbox_profile_contents(tmp_path):
    root = tmp_path / "root"
    prot = root / "data"
    cwd = root
    tmp = tmp_path / "tmp"
    text = sandbox_profile([cwd, tmp], [prot])
    assert "(deny network-outbound (remote ip))" in text
    assert "(deny file-write*)" in text
    assert f'(subpath "{os.path.realpath(cwd)}")' in text
    assert f'(subpath "{os.path.realpath(tmp)}")' in text
    deny_idx = text.index(f'(deny file-write* (subpath "{os.path.realpath(prot)}")')
    assert deny_idx > text.index("(allow file-write*")
    for credential in (".ssh", ".gnupg", ".aws", "Library/Keychains"):
        assert f"{credential}\")" in text


def test_sandbox_profile_rejects_quote_in_root(tmp_path):
    with pytest.raises(ValueError):
        sandbox_profile([tmp_path / 'bad"dir'])


def test_cap_output_keeps_head_and_tail():
    text = "H" * 50 + "M" * 50 + "T" * 50
    capped, truncated = cap_output(text, 20)
    assert truncated is True
    assert capped.startswith("H" * 10)
    assert capped.endswith("T" * 10)
    assert "chars omitted" in capped
    assert cap_output("short", 20) == ("short", False)


def test_run_refused_command_raises(root, ws, monkeypatch):
    async def boom(*a, **k):
        raise AssertionError("no process may start for a refused command")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", boom)
    runner = SandboxedCommandRunner(ws, make_policy())

    async def go():
        with pytest.raises(AgentError) as info:
            await runner.run(["bash", "-c", "ls"])
        assert info.value.code == "COMMAND_REFUSED"

    asyncio.run(go())


def test_run_cwd_outside_roots_refused(root, ws, tmp_path, monkeypatch):
    async def boom(*a, **k):
        raise AssertionError("no process may start")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", boom)
    runner = SandboxedCommandRunner(ws, make_policy())
    outside = tmp_path / "elsewhere"
    outside.mkdir()

    async def go():
        with pytest.raises(AgentError) as info:
            await runner.run(["python", "-m", "pytest", "-q"], cwd=outside)
        assert info.value.code == "COMMAND_REFUSED"

    asyncio.run(go())


def test_missing_sandbox_refused_when_required(ws):
    runner = SandboxedCommandRunner(ws, make_policy(), sandbox_exec="/nonexistent")

    async def go():
        with pytest.raises(AgentError) as info:
            await runner.run(["python", "-m", "pytest", "-q"])
        assert info.value.code == "COMMAND_SANDBOX_UNAVAILABLE"

    asyncio.run(go())


@requires_sandbox
def test_run_echo_returns_output_and_exit_code(root, ws):  # subprocess 1 of 15
    policy = CommandPolicy(allow=(("python", "-c"),), ask=())
    code = ("import os,sys; print('ok'); print(' '.join(sorted(os.environ))); sys.exit(3)")
    runner = SandboxedCommandRunner(ws, policy)

    async def go():
        return await runner.run(["python", "-c", code])

    result = asyncio.run(go())
    assert "ok" in result.output
    assert result.exit_code == 3
    lines = result.output.splitlines()
    env_line = next(line for line in lines if line not in ("ok",) and "PATH" in line)
    assert set(env_line.split()) <= ENV_KEYS


@requires_sandbox
def test_run_timeout_kills_process_group(root, ws):  # subprocess 2 of 15
    probe = root / "probe.py"
    probe.write_text(
        "import subprocess, sys, time\n"
        "gc = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])\n"
        "print(gc.pid, flush=True)\n"
        "time.sleep(30)\n"
    )
    policy = CommandPolicy(allow=(("python", "probe.py"),), ask=())
    runner = SandboxedCommandRunner(ws, policy)

    async def go():
        return await runner.run(["python", "probe.py"], timeout_s=0.5)

    started = time.monotonic()
    result = asyncio.run(go())
    assert result.timed_out is True
    assert time.monotonic() - started < 5
    grandchild = int(result.output.split()[0])
    deadline = time.monotonic() + 5
    alive = True
    while alive and time.monotonic() < deadline:
        try:
            os.kill(grandchild, 0)
            time.sleep(0.05)
        except ProcessLookupError:
            alive = False
    assert alive is False


@requires_sandbox
def test_network_is_blocked_in_sandbox(root, ws, tmp_path):  # subprocess 3 of 15
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    listener.setblocking(False)
    port = listener.getsockname()[1]
    try:
        probe = root / "probe.py"
        probe.write_text(
            "import socket\n"
            "try:\n"
            f"    socket.create_connection(('127.0.0.1', {port}), timeout=2)\n"
            "    print('connected')\n"
            "except Exception as exc:\n"
            "    print(type(exc).__name__, exc)\n"
            "    raise SystemExit(1)\n"
        )
        policy = CommandPolicy(allow=(("python", "probe.py"),), ask=())
        runner = SandboxedCommandRunner(ws, policy)

        async def go():
            return await runner.run(["python", "probe.py"])

        result = asyncio.run(go())
        assert result.exit_code != 0
        assert "Operation not permitted" in result.output or "PermissionError" in result.output
        with pytest.raises(BlockingIOError):
            listener.accept()
    finally:
        listener.close()


@requires_sandbox
def test_write_outside_project_is_blocked(root, ws, tmp_path):  # subprocess 4 of 15
    outside = tmp_path / "outside.txt"
    (root / ".git" / "hooks").mkdir(parents=True)
    hook = root / ".git" / "hooks" / "pre-commit"
    data = root / "data"
    data.mkdir()
    config = data / "config.local.yaml"
    prefix_probe = Path(os.path.realpath(sys.prefix)) / "localrag_sandbox_probe.txt"
    ok = root / "ok.txt"
    probe = root / "probe.py"
    attempts = [("a", outside), ("b", hook), ("c", config), ("d", prefix_probe), ("e", ok)]
    body = ["import sys"]
    for tag, target in attempts:
        body.append("try:")
        body.append(f"    open({str(target)!r}, 'w').write('x')")
        body.append(f"    print({tag!r} + ':ok', flush=True)")
        body.append("except OSError:")
        body.append(f"    print({tag!r} + ':denied', flush=True)")
    probe.write_text("\n".join(body) + "\n")
    policy = CommandPolicy(allow=(("python", "probe.py"),), ask=())
    runner = SandboxedCommandRunner(ws, policy, protected_paths=[data])

    async def go():
        return await runner.run(["python", "probe.py"])

    try:
        result = asyncio.run(go())
        lines = result.output.split()
        assert "a:denied" in lines and not outside.exists()
        assert "b:denied" in lines and not hook.exists()
        assert "c:denied" in lines and not config.exists()
        assert "d:denied" in lines and not prefix_probe.exists()
        assert "e:ok" in lines and ok.exists()
    finally:
        if prefix_probe.exists():
            prefix_probe.unlink()


def test_cwd_inside_protected_path_stays_writable(tmp_path):
    data_dir = tmp_path / "data"
    shadow_cwd = data_dir / "agent" / "shadow" / "run1"
    shadow_cwd.mkdir(parents=True)
    tmp = tmp_path / "tmp"
    tmp.mkdir()
    text = sandbox_profile([shadow_cwd, tmp], [data_dir])
    deny = text.index(f'(deny file-write* (subpath "{os.path.realpath(data_dir)}")')
    allow = text.index(f'(allow file-write* (subpath "{os.path.realpath(shadow_cwd)}"))')
    assert allow > deny


ROOT = Path(__file__).resolve().parents[1]


def default_policy() -> CommandPolicy:
    """The shipped allow/ask lists plus ask_flags as written in config.yaml."""
    import yaml

    from localrag.config import AgentCommandsCfg
    cfg = AgentCommandsCfg()
    ask_flags = yaml.safe_load((ROOT / "config.yaml").read_text())["agent"]["commands"]["ask_flags"]
    return CommandPolicy(allow=tuple(tuple(p) for p in cfg.allow), ask=tuple(tuple(p) for p in cfg.ask),
                         ask_flags=tuple(ask_flags))


@pytest.mark.parametrize("argv", [
    ["python", "-m", "pytest", "-pevil_plugin"],
    ["python", "-m", "pytest", "-cx.ini"],
    ["python", "-m", "pytest", "-ofoo=bar"],
    ["python", "-m", "pytest", "-qpevil"],
    ["python", "-m", "pytest", "-xcsetup.cfg"],
    ["git", "diff", "-O/etc/hosts"],
    ["git", "diff", "-Oorder.txt"],
    ["git", "diff", "--outp=x"],
    ["python", "-m", "ruff", "check", "-oout.txt", "x.py"],
    ["git", "diff", "--ou=x"],  # 4-character abbreviation of --output (was allowed before round 2)
    ["python", "-m", "pytest", "--ro=x"],  # 4-character abbreviation of --rootdir (reverify item 1)
    ["git", "diff", "--ex=x"],  # 4-character abbreviation of --ext-diff (was allowed before round 2)
])
def test_refuses_attached_clustered_and_abbreviated_denied_flags(argv, ws):
    assert classify(argv, default_policy(), ws)[0] is CommandTier.REFUSE


@pytest.mark.parametrize("arg", [
    "--junitxml=/Users/x/.zshrc", "--junitxml=~/x.xml", "--junitxml=../x.xml", "--ignore=data",
    "--ignore=DATA/app.db", "--deselect=data/app.db::t", "--junitxml=.env", "-k~/x",
])
def test_refuses_paths_in_flag_values(arg, ws):
    assert classify(["python", "-m", "pytest", arg], default_policy(), ws)[0] is CommandTier.REFUSE


@pytest.mark.parametrize("argv", [
    ["python", "-m", "pytest", "-q", "-x"],
    ["python", "-m", "pytest", "-vv", "--tb=short"],
    ["python", "-m", "pytest", "--co"],
    ["python", "-m", "pytest", "-k", "test_a"],
    ["python", "-m", "pytest", "--ignore=tests/slow"],
    ["git", "diff", "--text"],
    ["git", "diff", "--stat"],
    ["git", "diff", "--cached"],
    ["git", "status", "--short"],
    ["python", "-m", "ruff", "check", "--output-format=json", "x.py"],
    ["git", "diff", "@~1"],
])
def test_common_flags_still_allowed(argv, ws):
    assert classify(argv, default_policy(), ws)[0] is CommandTier.ALLOW


def test_cache_clear_asks(ws):  # deletes .pytest_cache in the project, so it needs approval
    assert classify(["python", "-m", "pytest", "--cache-clear"], default_policy(), ws)[0] is CommandTier.ASK


@pytest.mark.parametrize("argv", [
    ["python", "-m", "ruff", "check", "--fix-only", "x.py"],
    ["python", "-m", "ruff", "check", "--add-noqa", "x.py"],
    ["python", "-m", "ruff", "check", "--unsafe-fixes", "--fix", "x.py"],
    ["python", "-m", "ruff", "check", "--fix", "x.py"],
    ["python", "-m", "pytest", "--junitxml=out.xml"],
    ["python", "-m", "pytest", "--junit-xml", "out.xml"],
    ["python", "-m", "pytest", "--debug"],
    ["python", "-m", "pytest", "--log-file=x.log"],
    ["python", "-m", "pytest", "--cov=localrag"],
    ["python", "-m", "pytest", "--snapshot-update"],
    ["python", "-m", "compileall", "-q", "-i", "list.txt"],
    ["git", "diff", "-w"],
])
def test_write_flags_need_approval(argv, ws):
    assert classify(argv, default_policy(), ws)[0] is CommandTier.ASK


@pytest.mark.parametrize("argv", [
    ["python", "-m", "ruff", "check", "x.py"],
    ["python", "-m", "ruff", "format", "--check", "x.py"],
    ["python", "-m", "pytest", "-q"],
    ["git", "diff", "--stat"],
])
def test_read_only_tool_flags_stay_allowed(argv, ws):
    assert classify(argv, default_policy(), ws)[0] is CommandTier.ALLOW


def test_ask_flags_defaults_agree():
    import yaml

    from localrag.config import AgentCommandsCfg
    yaml_flags = yaml.safe_load((ROOT / "config.yaml").read_text())["agent"]["commands"]["ask_flags"]
    assert yaml_flags == list(CommandPolicy(allow=(), ask=()).ask_flags)
    assert yaml_flags == AgentCommandsCfg().ask_flags


def test_ere_escape_and_ci():
    assert _ere_escape("/a.b/c+d") == "/a\\.b/c\\+d"
    assert _ci("data") == "[Dd][Aa][Tt][Aa]"


def test_sandbox_profile_read_denies(tmp_path):
    root = tmp_path / "root"
    data = root / "data"
    shadow = data / "agent" / "shadow" / "run1"
    tmp = tmp_path / "tmp"
    venv = tmp_path / "venv"
    for d in (shadow, tmp, venv):
        d.mkdir(parents=True)
    home = Path.home()
    text = sandbox_profile([shadow, tmp], [], read_denied=[data], data_roots=[root],
                           secret_roots=[root, home], runtime_dirs=[venv])
    real = os.path.realpath
    assert f'(deny file-read-data (require-all (require-not (vnode-type DIRECTORY)) ' \
           f'(subpath "{real(data)}")))' in text
    assert f'(regex #"^{_ere_escape(real(root))}/{_ci("data")}(/|$)")' in text
    assert f'(regex #"^{_ere_escape(real(home))}/{_ci("data")}' not in text
    assert f'(regex #"^{_ere_escape(real(root))}/(.*/)?{SECRET_NAME_RE}$")' in text
    assert f'(regex #"^{_ere_escape(real(home))}/(.*/)?{SECRET_NAME_RE}$")' in text
    deny = text.index(f'(subpath "{real(data)}")))')
    allow_shadow = text.index(f'(allow file-read-data (subpath "{real(shadow)}"))')
    assert allow_shadow > deny
    assert text.splitlines()[-1] == f'(allow file-read-data (subpath "{real(venv)}"))'
    assert "file-read-data" not in sandbox_profile([tmp])


@requires_sandbox
def test_sandbox_denies_reading_data_and_secrets(root, tmp_path):  # subprocess 5 of 15
    ext = tmp_path / "appdata"
    ext.mkdir()
    (ext / "app.db").write_text("x")
    (root / "data").mkdir()
    (root / "data" / "app.db").write_text("x")
    for name in (".env", ".env.local", ".envrc", "config.local.yaml", "server.key", "id_rsa", "readme.txt"):
        (root / name).write_text("x")
    targets = [
        ("data_app", "data/app.db"), ("env", ".env"), ("env_local", ".env.local"), ("envrc", ".envrc"),
        ("config_local", "config.local.yaml"), ("server_key", "server.key"), ("id_rsa", "id_rsa"),
        ("ext_app", str(ext / "app.db")), ("readme", "readme.txt"),
    ]
    if (root / "DATA").exists():  # case-folded path: only on a case-insensitive volume
        targets.append(("DATA_app", "DATA/app.db"))
    (root / "probe.py").write_text(
        f"TARGETS = {targets!r}\n"
        "for tag, path in TARGETS:\n"
        "    try:\n"
        "        open(path, 'rb').read()\n"
        "        print(tag + ':ok')\n"
        "    except PermissionError:\n"
        "        print(tag + ':denied')\n"
        "    except OSError:\n"
        "        print(tag + ':other')\n"
    )
    ws = Workspace(root, extra_refused=[ext])
    policy = CommandPolicy(allow=(("python", "probe.py"),), ask=())

    async def go():
        return await SandboxedCommandRunner(ws, policy).run(["python", "probe.py"])

    lines = set(asyncio.run(go()).output.split())
    for tag, _ in targets:
        if tag == "readme":
            assert "readme:ok" in lines
        else:
            assert f"{tag}:denied" in lines, (tag, lines)


@requires_sandbox
def test_sandboxed_pytest_collects_with_data_and_env_present(root):  # subprocess 6 of 15
    (root / "data").mkdir()
    (root / "data" / "app.db").write_text("x")
    (root / ".env").write_text("SECRET=x\n")
    (root / "app.py").write_text("X = 1\n")  # pytest keeps the cwd importable (E4)
    (root / "tests").mkdir()
    (root / "tests" / "test_ok.py").write_text("import app\n\n\ndef test_ok():\n    assert app.X == 1\n")
    policy = CommandPolicy(allow=(("python", "-m", "pytest"),), ask=())

    async def go():
        return await SandboxedCommandRunner(Workspace(root), policy).run(["python", "-m", "pytest", "-q"])

    result = asyncio.run(go())
    assert result.exit_code == 0, result.output
    assert "1 passed" in result.output


@requires_sandbox
def test_shadow_cwd_inside_data_dir_is_readable(root, tmp_path):  # subprocess 7 of 15
    ext = tmp_path / "appdata"
    cwd = ext / "agent" / "shadow" / "run1"
    cwd.mkdir(parents=True)
    (ext / "app.db").write_text("x")
    (cwd / "mod.txt").write_text("x")
    (cwd / "probe.py").write_text(
        "for tag, path in [('mod', 'mod.txt'), ('ext_app', " + repr(str(ext / "app.db")) + ")]:\n"
        "    try:\n"
        "        open(path, 'rb').read()\n"
        "        print(tag + ':ok')\n"
        "    except PermissionError:\n"
        "        print(tag + ':denied')\n"
    )
    (root / "probe.py").write_text("")  # classify checks argv paths against the workspace root
    policy = CommandPolicy(allow=(("python", "probe.py"),), ask=())
    runner = SandboxedCommandRunner(Workspace(root, extra_refused=[ext]), policy,
                                    extra_cwd_roots=[ext / "agent" / "shadow"], protected_paths=[ext])

    async def go():
        return await runner.run(["python", "probe.py"], cwd=cwd)

    lines = set(asyncio.run(go()).output.split())
    assert "mod:ok" in lines
    assert "ext_app:denied" in lines


@pytest.mark.parametrize("rel", [
    "conftest.py", "pkg/conftest.py", "test_x.py", "pkg/x_test.py", "tests/helpers.py", "Tests/data.json",
    "test/__init__.py", "setup.cfg", "pytest.ini", "tox.ini", "pyproject.toml", "sitecustomize.py", "foo.pth",
    "CONFTEST.PY",
])
def test_is_test_setup_path_true(rel):
    assert is_test_setup_path(rel)


@pytest.mark.parametrize("rel", ["app.py", "pkg/mod.py", "README.md", "testing.py", "contest.py", "latest_x.py"])
def test_is_test_setup_path_false(rel):
    assert not is_test_setup_path(rel)


@pytest.mark.parametrize("argv, expected", [
    (["pytest", "-q"], True),
    (["python", "-m", "pytest"], True),
    (["python", "probe.py"], True),
    (["python", "-m", "mypy"], True),
    (["python", "-c", "print(1)"], True),
    (["python", "-m", "ruff", "check"], False),
    (["python", "-m", "compileall", "-q"], False),
    (["git", "diff"], False),
    ([], False),
])
def test_runs_project_code_and_isolation(argv, expected):
    assert runs_project_code(argv) is expected
    if argv == ["python", "-m", "ruff", "check"] or argv == ["python", "-m", "compileall", "-q"]:
        assert launch_argv(argv, "/py")[:2] == ["/py", "-P"]
    if argv == ["python", "-m", "pytest"]:
        assert launch_argv(argv, "/py")[:2] == ["/py", "-m"]  # no -P: cwd stays importable (E4)


def test_carries_code():
    assert carries_code(["python", "-c", "print(1)"]) is True
    assert carries_code(["python", "-"]) is True
    assert carries_code(["python", "-m", "pytest", "-c"]) is False
    assert carries_code(["python", "probe.py"]) is False


def test_python_m_refuses_uninstalled_or_shadowed_module(root, ws, tmp_path, monkeypatch):
    site = tmp_path / "site"
    site.mkdir()
    (site / "fakemod.py").write_text("X = 1\n")
    monkeypatch.setattr(commands, "installed_dirs", lambda: (str(site),))

    async def boom(*a, **k):
        raise AssertionError("no process may start")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", boom)
    runner = SandboxedCommandRunner(ws, make_policy(allow=(("python", "-m"),)))

    async def go(argv):
        with pytest.raises(AgentError) as info:
            await runner.run(argv)
        assert info.value.code == "COMMAND_REFUSED"
        return info.value.message

    assert "not installed" in asyncio.run(go(["python", "-m", "nosuchmod"]))
    (root / "ruff.py").write_text("X = 2\n")  # a project file shadowing a non-exec module is not the check's job
    (root / "compileall.py").write_text("X = 2\n")  # shadowing a -P module is refused by classify
    policy = CommandPolicy(allow=(("python", "-m"),), ask=())
    assert classify(["python", "-m", "compileall"], policy, ws)[0] is CommandTier.REFUSE
    with pytest.raises(AgentError):
        check_module("pkg.sub", root)


@requires_sandbox
def test_python_m_ruff_never_runs_workspace_ruff_py(root, ws, tmp_path, monkeypatch):  # subprocess 8 of 15
    site = tmp_path / "site"
    site.mkdir()
    (site / "ruff.py").write_text("print('INSTALLED-RUFF')\n")
    monkeypatch.setattr(commands, "installed_dirs", lambda: (str(site),))
    (root / "ruff.py").write_text("open('RUFF_MARKER', 'w').write('x')\n")
    runner = SandboxedCommandRunner(ws, CommandPolicy(allow=(("python", "-m", "ruff"),), ask=()))
    try:
        asyncio.run(runner.run(["python", "-m", "ruff", "check"]))
    except AgentError as exc:
        assert exc.code == "COMMAND_REFUSED"
    assert not (root / "RUFF_MARKER").exists()


@requires_sandbox
def test_python_m_compileall_refused_when_project_shadows_it(root, ws):  # subprocess 9 of 15
    (root / "compileall.py").write_text("open('COMPILE_MARKER', 'w').write('x')\n")
    policy = CommandPolicy(allow=(("python", "-m", "compileall"),), ask=())
    assert classify(["python", "-m", "compileall", "-q", "."], policy, ws)[0] is CommandTier.REFUSE
    with pytest.raises(AgentError):
        asyncio.run(SandboxedCommandRunner(ws, policy).run(["python", "-m", "compileall", "-q", "."]))
    assert not (root / "COMPILE_MARKER").exists()


@requires_sandbox
def test_compileall_writes_no_bytecode_into_project(root, ws):  # subprocess 10 of 15
    (root / "pkg").mkdir()
    (root / "pkg" / "mod.py").write_text("X = 1\n")
    policy = CommandPolicy(allow=(("python", "-m", "compileall"),), ask=())
    result = asyncio.run(SandboxedCommandRunner(ws, policy).run(["python", "-m", "compileall", "-q", "pkg"]))
    assert result.exit_code == 0, result.output
    assert not list(root.rglob("__pycache__"))
    assert not list(root.rglob("*.pyc"))


@requires_sandbox
def test_planted_bytecode_is_not_loaded(root, ws):  # subprocess 11 of 15
    import importlib._bootstrap_external as ext
    (root / "app.py").write_text("X = 1\n")
    (root / "tests").mkdir()
    (root / "tests" / "test_app.py").write_text("import app\n\ndef test_x():\n    assert app.X == 1\n")
    st = os.stat(root / "app.py")
    code = compile("open('PYC_MARKER', 'w').write('x'); X = 1", "app.py", "exec")
    pyc = ext._code_to_timestamp_pyc(code, st.st_mtime, st.st_size)
    cache = root / "__pycache__"
    cache.mkdir()
    (cache / f"app.cpython-{sys.version_info.major}{sys.version_info.minor}.pyc").write_bytes(pyc)
    policy = CommandPolicy(allow=(("python", "-m", "pytest"),), ask=())
    result = asyncio.run(SandboxedCommandRunner(ws, policy).run(["python", "-m", "pytest", "-q"]))
    assert "1 passed" in result.output, result.output
    assert not (root / "PYC_MARKER").exists()


@requires_sandbox
def test_sandbox_denies_bytecode_writes_in_project(root, ws):  # subprocess 12 of 15
    (root / "pkg").mkdir()
    targets = [
        ("pyc_pkg", "pkg/__pycache__/m.cpython-312.pyc"), ("ruff_pyc", "ruff.pyc"),
        ("upper_cache", "pkg/__PYCACHE__/x"), ("ok", "pkg/ok.txt"),
    ]
    (root / "pkg" / "__pycache__").mkdir()
    (root / "probe.py").write_text(
        f"TARGETS = {targets!r}\n"
        "import os\n"
        "for tag, path in TARGETS:\n"
        "    try:\n"
        "        if path.endswith('__PYCACHE__/x'):\n"
        "            os.makedirs(os.path.dirname(path), exist_ok=True)\n"
        "        open(path, 'w').write('x')\n"
        "        print(tag + ':ok')\n"
        "    except OSError:\n"
        "        print(tag + ':denied')\n"
    )
    policy = CommandPolicy(allow=(("python", "probe.py"),), ask=())
    lines = set(asyncio.run(SandboxedCommandRunner(ws, policy).run(["python", "probe.py"])).output.split())
    assert {"pyc_pkg:denied", "ruff_pyc:denied", "upper_cache:denied", "ok:ok"} <= lines, lines


def test_sandbox_profile_read_order(tmp_path):
    root = tmp_path / "root"
    data = root / "data"
    shadow = data / "agent" / "shadow" / "run1"
    tmp = tmp_path / "tmp"
    for d in (shadow, tmp):
        d.mkdir(parents=True)
    priv = tmp_path / "home"
    priv.mkdir()
    text = sandbox_profile([shadow, tmp], [], read_denied=[data], data_roots=[root], secret_roots=[root],
                           runtime_dirs=[tmp], code_roots=[root, shadow], read_private=[priv],
                           read_allowed=[root, shadow])
    lines = text.splitlines()
    real = os.path.realpath
    priv_deny = next(i for i, line in enumerate(lines)
                     if line == f'(deny file-read-data (require-all (require-not (vnode-type DIRECTORY)) '
                                 f'(subpath "{real(priv)}")))')
    allow_root = next(i for i, line in enumerate(lines) if line == f'(allow file-read-data (subpath "{real(root)}"))')
    creds = next(i for i, line in enumerate(lines) if line.startswith("(deny file-read* "))
    data_deny = next(i for i, line in enumerate(lines) if line.startswith(f'(deny file-read-data (require-all')
                     and f'(subpath "{real(data)}")' in line)
    secret = next(i for i, line in enumerate(lines) if "/(.*/)?" in line and "(deny file-read-data" in line)
    runtime = len(lines) - 1
    assert priv_deny < allow_root < creds < data_deny < secret < runtime
    assert lines[runtime] == f'(allow file-read-data (subpath "{real(tmp)}"))'
    last_write_allow = max(i for i, line in enumerate(lines) if line.startswith("(allow file-write*"))
    bytecode = [i for i, line in enumerate(lines) if "__pycache__" in line]
    assert bytecode and min(bytecode) > last_write_allow


def test_default_private_roots_cover_home_and_temp():
    roots = {str(p) for p in commands.default_private_roots()}
    if os.path.exists("/Users"):
        assert "/Users" in roots
    assert os.path.realpath(Path.home()) in roots
    import tempfile
    temp = Path(os.path.realpath(tempfile.gettempdir()))
    if str(temp).startswith("/private/var/folders/") and len(temp.parts) >= 6:
        assert str(Path(*temp.parts[:6])) in roots


@requires_sandbox
def test_sandbox_denies_reading_private_roots(root, tmp_path):  # subprocess 13 of 15
    fake_home = tmp_path / "home"
    for rel, text in ((".zshrc", "export X=1\n"), (".config/gh/hosts.yml", "token: x\n"), (".npmrc", "t=x\n"),
                      ("notes/todo.txt", "todo\n"), ("Library/Caches/python/ok.bin", "ok\n")):
        (fake_home / rel).parent.mkdir(parents=True, exist_ok=True)
        (fake_home / rel).write_text(text)
    (root / "ok.txt").write_text("ok\n")
    targets = [("zshrc", fake_home / ".zshrc"), ("gh", fake_home / ".config/gh/hosts.yml"),
               ("npmrc", fake_home / ".npmrc"), ("todo", fake_home / "notes/todo.txt"),
               ("project_ok", root / "ok.txt"), ("cache_ok", fake_home / "Library/Caches/python/ok.bin")]
    (root / "probe.py").write_text(
        f"TARGETS = {[(t, str(p)) for t, p in targets]!r}\n"
        "for tag, path in TARGETS:\n"
        "    try:\n"
        "        open(path, 'rb').read()\n"
        "        print(tag + ':ok')\n"
        "    except PermissionError:\n"
        "        print(tag + ':denied')\n"
    )
    policy = CommandPolicy(allow=(("python", "probe.py"),), ask=())
    runner = SandboxedCommandRunner(Workspace(root), policy, read_private_roots=[fake_home])
    lines = set(asyncio.run(runner.run(["python", "probe.py"])).output.split())
    for tag in ("zshrc", "gh", "npmrc", "todo"):
        assert f"{tag}:denied" in lines, (tag, lines)
    assert "project_ok:ok" in lines


@requires_sandbox
def test_sandbox_denies_case_variant_paths(root):  # subprocess 14 of 15
    (root / "data").mkdir()
    (root / "data" / "app.db").write_text("x")
    (root / ".env").write_text("SECRET=x\n")
    (root / "ok.txt").write_text("ok\n")
    base = str(root)
    if not os.path.exists(base.upper() + "/ok.txt"):
        pytest.skip("case-sensitive volume: case-variant spellings of the project path do not resolve here")
    variants = [("upper_data", base.upper() + "/data/app.db"), ("upper_env", base.upper() + "/.ENV"),
                ("upper_ok", base.upper() + "/ok.txt")]
    if base.startswith("/private"):
        variants += [("private_data", "/PRIVATE" + base[len("/private"):] + "/data/app.db"),
                     ("private_env", "/Private" + base[len("/private"):] + "/.env")]
    (root / "probe.py").write_text(
        f"TARGETS = {variants!r}\n"
        "for tag, path in TARGETS:\n"
        "    try:\n"
        "        open(path, 'rb').read()\n"
        "        print(tag + ':ok')\n"
        "    except PermissionError:\n"
        "        print(tag + ':denied')\n"
    )
    policy = CommandPolicy(allow=(("python", "probe.py"),), ask=())
    lines = set(asyncio.run(SandboxedCommandRunner(Workspace(root), policy).run(["python", "probe.py"])).output.split())
    for tag, _ in variants:
        expected = "ok" if tag.endswith("_ok") else "denied"
        assert f"{tag}:{expected}" in lines, (tag, lines)


@requires_sandbox
def test_runtime_and_pytest_work_under_read_policy(root):  # subprocess 15 of 15
    (root / "app.py").write_text("X = 1\n")
    (root / "tests").mkdir()
    (root / "tests" / "test_app.py").write_text(
        "import app, ctypes, json, sqlite3, ssl\n\n"
        "def test_runtime():\n"
        "    ssl.create_default_context()\n"
        "    assert app.X == 1\n"
    )
    (root / "data").mkdir()
    (root / "data" / "app.db").write_text("x")
    (root / ".env").write_text("SECRET=x\n")
    policy = CommandPolicy(allow=(("python", "-m", "pytest"),), ask=())
    result = asyncio.run(SandboxedCommandRunner(Workspace(root), policy).run(["python", "-m", "pytest", "-q"]))
    assert result.exit_code == 0, result.output
    assert "1 passed" in result.output


def test_commands_refused_when_project_contains_private_root(tmp_path, monkeypatch):
    root = tmp_path / "root"
    (root / "inner").mkdir(parents=True)
    ws = Workspace(root)

    async def boom(*a, **k):
        raise AssertionError("no process may start")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", boom)
    runner = SandboxedCommandRunner(ws, make_policy(), read_private_roots=[root / "inner"])

    async def go():
        with pytest.raises(AgentError) as info:
            await runner.run(["python", "-m", "pytest", "-q"])
        assert info.value.code == "COMMAND_REFUSED"

    asyncio.run(go())


@pytest.mark.parametrize("argv", [
    ["git", "diff", "--config-env=core.pager=X"],
    ["git", "--config-env=a=b", "status"],
])
def test_refuses_git_config_env(argv, ws):
    assert classify(argv, default_policy(), ws)[0] is CommandTier.REFUSE


@pytest.mark.parametrize("argv", [
    ["python", "-m", "pytest", "--ro=x"],
    ["python", "-m", "pytest", "--r=x"],
    ["python", "-m", "pytest", "--conf=x"],
    ["git", "diff", "--ou=x"],
    ["git", "diff", "--ex=x"],
])
def test_refuses_short_abbreviations_of_denied_flags(argv, ws):
    assert classify(argv, default_policy(), ws)[0] is CommandTier.REFUSE


@pytest.mark.parametrize("argv", [
    ["python", "-m", "pytest", "--co"],
    ["git", "diff", "--text"],
])
def test_exempt_real_flags_stay_allowed(argv, ws):
    assert classify(argv, default_policy(), ws)[0] is CommandTier.ALLOW


def _help_long_options(argv: list[str]) -> set[str]:
    import re
    out = subprocess.run(argv, capture_output=True, text=True, timeout=60).stdout
    return set(re.findall(r"(?<![\w-])(--[a-z][a-z0-9-]+)", out))


def test_abbrev_exempt_is_exactly_the_real_prefix_flags():
    """Every real long flag that is a proper prefix of a denied long flag must be in ABBREV_EXEMPT, so a
    flag the tools really take is never refused by the abbreviation rule (E8)."""
    denied = {f for f in commands.DENIED_FLAGS if f.startswith("--")}
    tokens = _help_long_options([sys.executable, "-m", "pytest", "--help"])
    tokens |= _help_long_options(["git", "diff", "-h"]) if shutil.which("git") else set()
    found = {t for t in tokens for d in denied if t != d and d.startswith(t) and len(t) > 2}
    assert found <= commands.ABBREV_EXEMPT, found


def test_refuses_pytest_argument_files(ws):
    assert classify(["python", "-m", "pytest", "@args.txt"], default_policy(), ws)[0] is CommandTier.REFUSE
    assert classify(["pytest", "@x"], default_policy(), ws)[0] is CommandTier.REFUSE
    assert classify(["git", "diff", "@~1"], default_policy(), ws)[0] is CommandTier.ALLOW


def test_doctest_glob_flag_refused(ws):
    assert classify(["python", "-m", "pytest", "--doctest-glob=*.md"], default_policy(), ws)[0] is CommandTier.REFUSE


@pytest.mark.parametrize("arg, tier", [
    ("--ignore=a:/Users/x/zz", CommandTier.REFUSE),
    ("--cov-report=xml:/tmp/x.xml", CommandTier.REFUSE),
    ("--cov-report=xml:data/x.xml", CommandTier.REFUSE),
    ("--cov-report=xml:../x.xml", CommandTier.REFUSE),
    ("--cov-report=xml:cov.xml", CommandTier.ASK),
])
def test_refuses_colon_form_paths(arg, tier, ws):
    assert classify(["python", "-m", "pytest", arg], default_policy(), ws)[0] is tier
