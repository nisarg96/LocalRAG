-- Coding agent: runs, their event log, server-held pending actions, checkpoints and the audit log.
CREATE TABLE agent_runs(
  id              TEXT PRIMARY KEY,
  created_at      TEXT NOT NULL,
  updated_at      TEXT NOT NULL,
  task            TEXT NOT NULL,
  mode            TEXT NOT NULL CHECK(mode IN ('plan','manual','auto')),
  status          TEXT NOT NULL CHECK(status IN ('queued','running','waiting','done','stopped','failed','interrupted','discarded')),
  stop_reason     TEXT,
  final_text      TEXT,
  steps           INTEGER NOT NULL DEFAULT 0,
  tokens_in       INTEGER NOT NULL DEFAULT 0,
  tokens_out      INTEGER NOT NULL DEFAULT 0,
  project_root    TEXT NOT NULL,
  roles_json      TEXT NOT NULL DEFAULT '{}',
  budget_json     TEXT NOT NULL DEFAULT '{}',
  transcript_json TEXT NOT NULL DEFAULT '[]',
  last_seq        INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX ix_agent_runs_created ON agent_runs(created_at);
CREATE INDEX ix_agent_runs_status ON agent_runs(status);
CREATE TABLE agent_events(
  run_id     TEXT NOT NULL REFERENCES agent_runs(id) ON DELETE CASCADE,
  seq        INTEGER NOT NULL,
  created_at TEXT NOT NULL,
  type       TEXT NOT NULL,
  agent_id   TEXT NOT NULL DEFAULT 'main',
  data_json  TEXT NOT NULL,
  PRIMARY KEY(run_id, seq)
);
CREATE TABLE agent_actions(
  id           TEXT PRIMARY KEY,
  run_id       TEXT NOT NULL REFERENCES agent_runs(id) ON DELETE CASCADE,
  created_at   TEXT NOT NULL,
  kind         TEXT NOT NULL CHECK(kind IN ('edit','command')),
  payload_json TEXT NOT NULL,
  status       TEXT NOT NULL CHECK(status IN ('pending','approved','rejected','expired')),
  decided_at   TEXT,
  decided_by   TEXT,
  hunks_json   TEXT,
  note         TEXT NOT NULL DEFAULT ''
);
CREATE INDEX ix_agent_actions_run ON agent_actions(run_id, status);
CREATE TABLE agent_checkpoints(
  id         TEXT PRIMARY KEY,
  run_id     TEXT NOT NULL UNIQUE REFERENCES agent_runs(id) ON DELETE CASCADE,
  created_at TEXT NOT NULL,
  dir        TEXT NOT NULL,
  status     TEXT NOT NULL CHECK(status IN ('active','undone','partial')),
  undone_at  TEXT
);
-- No foreign key: the audit record outlives a deleted run.
CREATE TABLE agent_audit(
  id          INTEGER PRIMARY KEY,
  created_at  TEXT NOT NULL,
  run_id      TEXT,
  agent_id    TEXT NOT NULL DEFAULT 'main',
  mode        TEXT NOT NULL,
  role        TEXT,
  model       TEXT,
  action      TEXT NOT NULL,
  target      TEXT,
  outcome     TEXT NOT NULL,
  detail_json TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX ix_agent_audit_run ON agent_audit(run_id, id);
CREATE INDEX ix_agent_audit_created ON agent_audit(created_at);
