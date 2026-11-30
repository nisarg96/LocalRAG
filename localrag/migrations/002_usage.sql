-- Token usage events: one row per model call (chat answer, training run, probe, self-anchor generation).
CREATE TABLE usage_events(
  id          INTEGER PRIMARY KEY,
  created_at  TEXT NOT NULL,
  kind        TEXT NOT NULL CHECK(kind IN ('chat','train','probe','anchor')),
  ref         TEXT,                 -- message id, adapter version, or probe/anchor label
  model_id    TEXT,
  adapter     TEXT,
  tokens_in   INTEGER NOT NULL DEFAULT 0,
  tokens_out  INTEGER NOT NULL DEFAULT 0,
  duration_ms INTEGER,
  prompt_tps  REAL,
  gen_tps     REAL,
  peak_mem_gb REAL,
  status      TEXT                  -- complete | cancelled | error | done | failed
);
CREATE INDEX ix_usage_created ON usage_events(created_at);
CREATE INDEX ix_usage_kind ON usage_events(kind);
