-- Content hashes the user has trusted, per project folder, and the paths the agent wrote without approval.
CREATE TABLE agent_trust_roots(
  project_root TEXT PRIMARY KEY,           -- trust.project_key(root)
  baselined_at TEXT NOT NULL
);
CREATE TABLE agent_trust(
  project_root TEXT NOT NULL,
  path         TEXT NOT NULL,              -- workspace-relative posix path
  digest       TEXT NOT NULL,              -- sha256 hex, 'link:...' or 'dirlink:...'
  source       TEXT NOT NULL CHECK(source IN ('baseline','approved_edit','approved_command')),
  run_id       TEXT,
  trusted_at   TEXT NOT NULL,
  PRIMARY KEY(project_root, path)
);
CREATE TABLE agent_watch(
  project_root TEXT NOT NULL,
  path         TEXT NOT NULL,
  reason       TEXT NOT NULL CHECK(reason IN ('auto_edit','command_write')),
  run_id       TEXT,
  added_at     TEXT NOT NULL,
  PRIMARY KEY(project_root, path)
);
