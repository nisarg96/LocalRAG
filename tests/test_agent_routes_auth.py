import pytest

RUN = "0" * 32

ROUTES = [
    ("POST", "/api/agent/runs"),
    ("GET", "/api/agent/runs"),
    ("GET", f"/api/agent/runs/{RUN}"),
    ("GET", f"/api/agent/runs/{RUN}/events"),
    ("POST", f"/api/agent/runs/{RUN}/decisions"),
    ("POST", f"/api/agent/runs/{RUN}/mode"),
    ("POST", f"/api/agent/runs/{RUN}/cancel"),
    ("POST", f"/api/agent/runs/{RUN}/resume"),
    ("POST", f"/api/agent/runs/{RUN}/discard"),
    ("POST", f"/api/agent/runs/{RUN}/undo"),
    ("GET", "/api/agent/skills"),
    ("GET", "/api/agent/settings"),
    ("GET", "/api/agent/audit"),
    ("POST", "/api/agent/run"),
]


@pytest.mark.parametrize("method,path", ROUTES)
def test_new_routes_require_token(client, method, path):
    r = client.request(method, path)
    assert r.status_code == 403
    assert r.json()["error"]["code"] == "BAD_TOKEN"
