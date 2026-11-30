-- Web lookup: app-wide settings (web policy) and an audit log of every search request that left the machine.
CREATE TABLE app_settings(
  key   TEXT PRIMARY KEY,
  value TEXT NOT NULL
);
-- No foreign key to chats: deleting a chat must not erase the record of what was sent.
CREATE TABLE web_requests(
  id           INTEGER PRIMARY KEY,
  created_at   TEXT NOT NULL,
  chat_id      TEXT,
  query        TEXT NOT NULL,
  decision     TEXT NOT NULL,        -- once | session | always (how the request was allowed)
  result_count INTEGER NOT NULL DEFAULT 0,
  status       TEXT NOT NULL         -- pending | ok | no_results | error | timeout
);
CREATE INDEX ix_web_requests_created ON web_requests(created_at);
