

def test_static_assets_are_revalidated_not_heuristically_cached(client):
    r = client.get("/static/js/chat.js")
    assert r.status_code == 200
    assert r.headers.get("cache-control") == "no-cache"


def test_index_page_is_revalidated(client):
    r = client.get("/")
    assert r.status_code == 200
    assert r.headers.get("cache-control") == "no-cache"
