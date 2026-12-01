import json
import threading

from localrag import db
from localrag.config import Settings
from localrag.train import dataset
from localrag.train.manager import TrainManager
from localrag.train.recipe import iters_for, profile_for
from tests.conftest import HEADERS

SOURCE_TEXT = "Our refund policy allows returns within 30 days of purchase. Refunds go to the original payment method."


def _prompt(question, block=SOURCE_TEXT):
    return [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": f"SOURCES:\n[1] (policy.md)\n{block}\n\nQUESTION: {question}"},
    ]


def _seed(conn, n, *, kind, chat_prefix, correction=None, rating=1):
    for i in range(n):
        chat_id = f"{chat_prefix}{i}"
        q = f"{chat_prefix} question {i}?"
        conn.execute("INSERT OR IGNORE INTO chats(id,title,created_at,updated_at) VALUES (?, 't', 'now', 'now')", (chat_id,))
        mid = f"{chat_id}-u"
        aid = f"{chat_id}-a"
        conn.execute("INSERT INTO messages(id,chat_id,seq,role,content,status,created_at) VALUES (?,?,1,'user',?, 'complete','now')",
                     (mid, chat_id, q))
        conn.execute("INSERT INTO messages(id,chat_id,seq,role,content,status,prompt_json,created_at) "
                     "VALUES (?,?,2,'assistant',?, 'complete', ?, 'now')",
                     (aid, chat_id, f"answer {i}", json.dumps(_prompt(q))))
        conn.execute("INSERT INTO feedback(message_id,chat_id,rating,correction,prompt_json,answer,grounded_score,kind,"
                     "excluded,created_at,updated_at) VALUES (?,?,?,?,?,?,?,?,0,'now','now')",
                     (aid, chat_id, rating, correction, json.dumps(_prompt(q)), f"answer {i}",
                      1.0 if kind == "style" else None, kind))


def test_feedback_classifies_and_indexes_knowledge(client, settings):
    conn = db.connect(settings.db_path)
    conn.execute("INSERT INTO chats(id,title,created_at,updated_at) VALUES ('c','t','now','now')")
    conn.execute("INSERT INTO messages(id,chat_id,seq,role,content,status,prompt_json,created_at) VALUES "
                 "('m1','c',1,'assistant','old answer','complete',?,'now')", (json.dumps(_prompt("How many days?")),))
    conn.execute("INSERT INTO messages(id,chat_id,seq,role,content,status,created_at) VALUES "
                 "('m2','c',2,'assistant','partial','streaming','now')")

    r = client.put("/api/messages/m1/feedback", json={"rating": -1, "correction": "Returns are accepted within 30 days of purchase for a full refund"}, headers=HEADERS)
    assert r.status_code == 200, r.text
    fb = r.json()["feedback"]
    assert fb["kind"] == "style" and fb["grounded_score"] >= 0.5

    r = client.put("/api/messages/m1/feedback", json={"rating": -1, "correction": "The Berlin flagship store opens at nine"}, headers=HEADERS)
    fb = r.json()["feedback"]
    assert fb["kind"] == "knowledge"
    uri = f"localrag://correction/{fb['id']}"
    assert conn.execute("SELECT COUNT(*) FROM documents WHERE uri = ?", (uri,)).fetchone()[0] == 1
    # built-in corrections source is hidden from the sources list
    assert all(not s["path"].startswith("localrag://") for s in client.get("/api/sources", headers=HEADERS).json())

    assert client.put("/api/messages/m2/feedback", json={"rating": 1}, headers=HEADERS).status_code == 400
    assert client.delete("/api/messages/m1/feedback", headers=HEADERS).status_code == 204
    assert conn.execute("SELECT COUNT(*) FROM documents WHERE uri = ?", (uri,)).fetchone()[0] == 0

    chat = client.get("/api/chats/c", headers=HEADERS).json()
    assert chat["messages"][0]["feedback"] is None


def test_patch_excludes_from_training(client, settings):
    conn = db.connect(settings.db_path)
    _seed(conn, 1, kind="style", chat_prefix="x", correction="Returns are accepted within 30 days of purchase for a full refund")
    fid = conn.execute("SELECT id FROM feedback").fetchone()[0]
    r = client.patch(f"/api/feedback/{fid}", json={"excluded": True}, headers=HEADERS)
    assert r.status_code == 200 and r.json()["feedback"]["excluded"] is True
    assert client.get("/api/train/preview", headers=HEADERS).json()["counts"]["style_corrections"] == 0


def test_train_refused_with_reasons_when_data_insufficient(client):
    r = client.post("/api/train", headers=HEADERS)
    assert r.status_code == 422 and r.json()["error"]["code"] == "INSUFFICIENT_DATA"
    assert "style corrections" in r.json()["error"]["message"]


def test_dataset_split_by_chat_with_refusal_anchors(settings, tmp_path):
    conn = db.connect(settings.db_path)
    _seed(conn, 20, kind="style", chat_prefix="s", correction="Returns are accepted within 30 days of purchase for a full refund")
    _seed(conn, 20, kind="unknown", chat_prefix="u", correction=None, rating=1)
    plan = dataset.select(conn, settings)
    assert plan.ready, plan.reasons
    counts = dataset.build(conn, settings, plan, tmp_path)
    assert counts["n_anchor"] > 0 and counts["n_valid"] >= settings.feedback.min_valid_examples
    train = [json.loads(l) for l in (tmp_path / "train.jsonl").read_text().splitlines()]
    valid = [json.loads(l) for l in (tmp_path / "valid.jsonl").read_text().splitlines()]
    assert all(set(ex) == {"messages"} for ex in train + valid)
    assert any(ex["messages"][-1]["content"] == dataset.REFUSAL for ex in train + valid)
    # thumbs-up examples capped at the number of corrections (1:1)
    ups = [ex for ex in train + valid if ex["messages"][-1]["content"].startswith("answer")]
    assert len(ups) <= plan.counts["style_corrections"]


def test_thumbs_up_cap_and_dedupe(settings):
    conn = db.connect(settings.db_path)
    _seed(conn, 15, kind="style", chat_prefix="s", correction="Returns are accepted within 30 days of purchase for a full refund")
    _seed(conn, 40, kind="unknown", chat_prefix="u", correction=None, rating=1)
    plan = dataset.select(conn, settings)
    assert len(plan.thumbs_up) == 15


def test_knowledge_and_thumbs_down_never_in_training(settings):
    conn = db.connect(settings.db_path)
    _seed(conn, 16, kind="style", chat_prefix="s", correction="Returns are accepted within 30 days of purchase for a full refund")
    _seed(conn, 5, kind="knowledge", chat_prefix="k", correction="Stores open at nine", rating=-1)
    _seed(conn, 5, kind="unknown", chat_prefix="d", correction=None, rating=-1)
    plan = dataset.select(conn, settings)
    assert plan.counts["style_corrections"] == 16 and plan.thumbs_up == []


def test_gate_requires_validation_improvement(settings, tmp_path):
    import mlx.core as mx

    adir = tmp_path / "adapter"
    adir.mkdir()
    mx.save_safetensors(str(adir / "adapters.safetensors"), {"w": mx.zeros((2, 2))})
    mgr = TrainManager(settings, threading.Lock())
    mgr.state = {"val_history": [{"iter": 0, "val_loss": 2.0}, {"iter": 10, "val_loss": 1.2}]}
    assert mgr._gate(adir)[0] == "ready"
    mgr.state = {"val_history": [{"iter": 0, "val_loss": 2.0}, {"iter": 10, "val_loss": 1.95}]}
    assert mgr._gate(adir)[0] == "rejected"  # only 2.5% better: below the 3% bar
    mgr.state = {"val_history": []}
    assert mgr._gate(adir)[0] == "rejected"
    mgr.state = {"val_history": [{"iter": 0, "val_loss": 2.0}, {"iter": 10, "val_loss": 1.0}]}
    assert mgr._gate(tmp_path / "missing")[0] == "rejected"  # no weights file: no trainable adapter


def test_recipe_iters_clamped_and_profile_auto():
    s = Settings()  # defaults, not data/config.local.yaml (which the user may override)
    p = profile_for(s)
    assert p.num_layers == 16
    assert iters_for(1, 2, p) == p.min_iters
    assert iters_for(100000, 2, p) == p.max_iters
    assert iters_for(40, 2, p) == 60


def test_activation_guards(client, settings):
    conn = db.connect(settings.db_path)
    assert client.post("/api/adapters/activate", json={"version": "v999"}, headers=HEADERS).status_code == 404
    conn.execute("INSERT INTO adapters(version, base_model, path, status, created_at) "
                 "VALUES ('v001','other/model','/x','ready','now')")
    r = client.post("/api/adapters/activate", json={"version": "v001"}, headers=HEADERS)
    assert r.status_code == 409 and r.json()["error"]["code"] == "ADAPTER_INCOMPATIBLE"
    conn.execute("UPDATE adapters SET status='training', base_model=? WHERE version='v001'", (settings.model.id,))
    r = client.post("/api/adapters/activate", json={"version": "v001"}, headers=HEADERS)
    assert r.status_code == 400


def test_quality_check_rejects_empty_and_repetitive():
    from localrag.train import quality

    assert quality.check(["Returns are accepted within 30 days of purchase."])["passed"]
    assert not quality.check([""])["passed"]
    assert not quality.check(["loop " * 40])["passed"]


def test_chat_423_and_activation_409_while_training(client, monkeypatch):
    from localrag.train.manager import TrainManager

    monkeypatch.setattr(TrainManager, "running", property(lambda self: True))
    r = client.post("/api/chat", json={"message": "hi"}, headers=HEADERS)
    assert r.status_code == 423 and r.json()["error"]["code"] == "CHAT_PAUSED_TRAINING"
    r = client.post("/api/adapters/activate", json={"version": None}, headers=HEADERS)
    assert r.status_code == 409
    r = client.post("/api/sources", json={"path": "/tmp", "index_now": True}, headers=HEADERS)
    assert r.status_code in (201, 409)  # indexing while training must not start a second heavy job
    r = client.post("/api/index", json={}, headers=HEADERS)
    assert r.status_code == 409 and r.json()["error"]["code"] == "JOB_RUNNING"


def test_second_training_start_refused_while_heavy_slot_held(settings):
    import threading

    from localrag.train.manager import TrainManager

    settings.feedback.min_style_corrections = 4
    settings.feedback.min_user_examples = 8
    heavy = threading.Lock()
    heavy.acquire()
    mgr = TrainManager(settings, heavy)
    conn = db.connect(settings.db_path)
    _seed(conn, 8, kind="style", chat_prefix="s", correction="Returns are accepted within 30 days of purchase for a full refund")
    _seed(conn, 8, kind="unknown", chat_prefix="u", correction=None, rating=1)
    import pytest as _pytest
    with _pytest.raises(RuntimeError):
        mgr.start()


def test_preview_counts_examples_dropped_for_length(settings):
    class FakeTok:
        def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=False):
            return {"input_ids": [0] * (5000 if any("LONG" in m["content"] for m in messages) else 100)}

    conn = db.connect(settings.db_path)
    _seed(conn, 16, kind="style", chat_prefix="s", correction="Returns are accepted within 30 days of purchase for a full refund")
    conn.execute("UPDATE messages SET content = 'LONG' WHERE id = 's0-u'")  # question text only affects the prompt
    conn.execute("UPDATE feedback SET prompt_json = replace(prompt_json, 'question 0?', 'LONG question') WHERE id = 1")
    plan = dataset.select(conn, settings, tokenizer=FakeTok())
    assert plan.counts["dropped_too_long"] == 1
    assert plan.counts["style_corrections"] == 15


def test_rename_and_delete_chat_keeps_feedback(client, settings):
    conn = db.connect(settings.db_path)
    _seed(conn, 1, kind="style", chat_prefix="z", correction="Returns are accepted within 30 days of purchase for a full refund")
    r = client.patch("/api/chats/z0", json={"title": "Refund questions"}, headers=HEADERS)
    assert r.status_code == 200 and r.json()["title"] == "Refund questions"
    assert client.delete("/api/chats/z0", headers=HEADERS).status_code == 204
    assert client.get("/api/chats/z0", headers=HEADERS).status_code == 404
    assert conn.execute("SELECT COUNT(*) FROM feedback").fetchone()[0] == 1  # kept for training
    assert conn.execute("SELECT COUNT(*) FROM feedback WHERE message_id IS NULL").fetchone()[0] == 1
    assert client.patch("/api/chats/nope", json={"title": "x"}, headers=HEADERS).status_code == 404


def test_corrections_view_lists_knowledge_corrections(client, settings):
    conn = db.connect(settings.db_path)
    _seed(conn, 1, kind="knowledge", chat_prefix="k", correction="The Berlin store opens at nine", rating=-1)
    data = client.get("/api/corrections", headers=HEADERS).json()
    assert data["read_only"] is True and data["count"] == 1
    assert data["items"][0]["correction"] == "The Berlin store opens at nine"


def test_tokens_counts_batchencoding_like_results():
    from collections import UserDict

    class Tok:
        def apply_chat_template(self, messages, tokenize, add_generation_prompt):
            return UserDict({"input_ids": [0] * 3000, "attention_mask": [1] * 3000})

    assert dataset._tokens(Tok(), {"messages": [{"role": "user", "content": "q"}]}) == 3000


def test_holdout_question_is_not_also_trained(settings):
    conn = db.connect(settings.db_path)
    _seed(conn, 6, kind="style", chat_prefix="s",
          correction="Returns are accepted within 30 days of purchase for a full refund")
    ids = [r["id"] for r in conn.execute("SELECT id FROM feedback ORDER BY id")]
    conn.execute("UPDATE feedback SET prompt_json = (SELECT prompt_json FROM feedback WHERE id = ?) WHERE id = ?",
                 (ids[0], ids[4]))
    plan = dataset.select(conn, settings)
    train_keys = {dataset._question_key(r["prompt"]) for r in plan.style}
    held_keys = {dataset._question_key(r["prompt"]) for r in plan.holdout}
    assert not (train_keys & held_keys)
    assert plan.counts["style_corrections"] == 6


def test_holdout_probe_failure_is_reported_not_raised(settings, tmp_path, monkeypatch):
    mgr = TrainManager(settings, threading.Lock())
    monkeypatch.setattr(mgr, "_generate_for", lambda adir, label, prompts, adapter_path: ([], {}))
    held = mgr._holdout(tmp_path, [{"prompt": [{"role": "user", "content": "q"}],
                                    "correction": "returns accepted within thirty days"}])
    assert held["signal"] == "probe_failed"


def test_holdout_adapter_probe_failure_is_reported(settings, tmp_path, monkeypatch):
    mgr = TrainManager(settings, threading.Lock())

    def fake(adir, label, prompts, adapter_path):
        return (["zzz"], {}) if label == "holdout_base" else ([], {})

    monkeypatch.setattr(mgr, "_generate_for", fake)
    held = mgr._holdout(tmp_path, [{"prompt": [{"role": "user", "content": "q"}],
                                    "correction": "returns accepted within thirty days"}])
    assert held["signal"] == "probe_failed"


def _two_active_ready(conn, settings):
    conn.execute("INSERT INTO adapters(version, base_model, path, status, is_active, created_at) "
                 "VALUES ('v001', ?, '/a1', 'ready', 1, 'now')", (settings.model.id,))
    conn.execute("INSERT INTO adapters(version, base_model, path, status, is_active, created_at) "
                 "VALUES ('v002', ?, '/a2', 'ready', 0, 'now')", (settings.model.id,))


def test_failed_activation_restores_previous_adapter(client, settings, monkeypatch):
    conn = db.connect(settings.db_path)
    _two_active_ready(conn, settings)
    loads = []

    async def fake(adapter_path=None, adapter=None):
        if adapter == "v002":
            raise RuntimeError("corrupt")
        loads.append(adapter)
        client.app.state.engine.state.adapter = adapter

    monkeypatch.setattr(client.app.state.engine, "load", fake)
    r = client.post("/api/adapters/activate", json={"version": "v002"}, headers=HEADERS)
    assert r.status_code == 503
    assert client.get("/api/adapters", headers=HEADERS).json()["active"] == "v001"
    assert loads[-1] == "v001"


def test_failed_activation_without_previous_clears_flag(client, settings, monkeypatch):
    conn = db.connect(settings.db_path)
    _two_active_ready(conn, settings)

    async def fake(adapter_path=None, adapter=None):
        if adapter in ("v002", "v001"):
            raise RuntimeError("corrupt")

    monkeypatch.setattr(client.app.state.engine, "load", fake)
    r = client.post("/api/adapters/activate", json={"version": "v002"}, headers=HEADERS)
    assert r.status_code == 503
    assert client.get("/api/adapters", headers=HEADERS).json()["active"] == "v000"


def test_tokenizer_follows_a_model_switch(settings, monkeypatch):
    import threading

    from localrag.train import manager

    monkeypatch.setattr(manager, "_load_tokenizer", lambda model_id: f"tok:{model_id}")
    mgr = manager.TrainManager(settings, threading.Lock())
    assert mgr.tokenizer() == f"tok:{settings.model.id}"
    settings.model.id = "mlx-community/Llama-3.2-3B-Instruct-4bit"
    assert mgr.tokenizer() == "tok:mlx-community/Llama-3.2-3B-Instruct-4bit"


def test_activation_refused_while_model_is_loading(client, monkeypatch):
    from localrag.api import routes_models

    monkeypatch.setattr(routes_models, "_busy", lambda app: "a model is loading")
    r = client.post("/api/adapters/activate", json={"version": None}, headers=HEADERS)
    assert r.status_code == 409 and r.json()["error"]["code"] == "JOB_RUNNING"
