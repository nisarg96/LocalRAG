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


def test_bad_host_is_403(client):
    r = client.get("/api/health", headers={"X-LocalRAG-Token": TOKEN, "Host": "evil.example"})
    assert r.status_code == 403
    assert r.json()["error"]["code"] == "BAD_HOST"


def test_index_page_served_without_token(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "LocalRAG" in r.text
