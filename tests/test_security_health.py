from tests.conftest import TOKEN


def test_health_with_token(client):
    r = client.get("/api/health", headers={"X-LocalRAG-Token": TOKEN})
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_api_without_token_is_403(client):
    r = client.get("/api/health")
    assert r.status_code == 403
    assert r.json()["error"]["code"] == "BAD_TOKEN"


def test_api_wrong_token_is_403(client):
    r = client.get("/api/health", headers={"X-LocalRAG-Token": "nope"})
    assert r.status_code == 403


def test_api_non_ascii_token_is_403(client):
    r = client.get("/api/health", headers={"X-LocalRAG-Token": "caf\u00e9".encode("latin-1")})
    assert r.status_code == 403
    assert r.json()["error"]["code"] == "BAD_TOKEN"


def test_bad_host_is_403(client):
    r = client.get("/api/health", headers={"X-LocalRAG-Token": TOKEN, "Host": "evil.example"})
    assert r.status_code == 403
    assert r.json()["error"]["code"] == "BAD_HOST"


def test_index_page_served_without_token(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "LocalRAG" in r.text


def test_restrict_data_permissions(tmp_path):
    import os
    import stat

    from localrag.__main__ import _restrict_data_permissions

    d = tmp_path / "data"
    (d / "logs").mkdir(parents=True)
    (d / "app.db").write_text("x")
    os.chmod(d / "app.db", 0o644)
    os.chmod(d / "logs", 0o755)
    os.chmod(d, 0o755)
    prev = os.umask(0o022)
    try:
        _restrict_data_permissions(d)
        assert stat.S_IMODE(os.stat(d).st_mode) == 0o700
        assert stat.S_IMODE(os.stat(d / "logs").st_mode) == 0o700
        assert stat.S_IMODE(os.stat(d / "app.db").st_mode) == 0o600
        (d / "new.txt").write_text("y")
        assert stat.S_IMODE(os.stat(d / "new.txt").st_mode) & 0o077 == 0
    finally:
        os.umask(prev)


def test_index_page_has_csp_that_blocks_remote_loads(client):
    """Answers are rendered Markdown; a prompt-injected <img src=https://...> must not reach the network."""
    csp = client.get("/").headers.get("content-security-policy", "")
    directives = dict(d.strip().split(" ", 1) for d in csp.split(";") if d.strip())
    assert directives.get("default-src") == "'self'"
    assert directives.get("img-src") == "'self' data:"
    assert directives.get("connect-src") == "'self'"
    assert "'unsafe-eval'" not in csp and "http" not in csp
