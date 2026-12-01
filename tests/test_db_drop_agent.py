import sqlite3

from localrag import db
from localrag.config import Settings


def test_fresh_db_has_no_agent_tables_and_is_v7(tmp_path):
    path = tmp_path / "fresh.db"
    assert db.migrate(path) == 7
    conn = sqlite3.connect(path)
    try:
        tables = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name LIKE 'agent_%'").fetchall()
        version = conn.execute("SELECT value FROM meta WHERE key='schema_version'").fetchone()[0]
    finally:
        conn.close()
    assert tables == []
    assert version == "7"


def test_legacy_agent_config_section_still_loads():
    # Older config.local.yaml files may still carry an agent: section; unknown keys are ignored.
    Settings.model_validate({"agent": {"backend": "mlx"}})
