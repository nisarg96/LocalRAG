-- LocalRAG schema v1. Applied once by localrag/db.py (tracked in meta.schema_version).
-- PRAGMAs (journal_mode=WAL, foreign_keys=ON, busy_timeout) are set per connection in db.py.

CREATE TABLE meta(
  key   TEXT PRIMARY KEY,
  value TEXT NOT NULL
);

CREATE TABLE sources(
  id             INTEGER PRIMARY KEY,
  path           TEXT NOT NULL UNIQUE,
  kind           TEXT NOT NULL CHECK(kind IN ('dir','file')),
  include_json   TEXT NOT NULL DEFAULT '[]',
  exclude_json   TEXT NOT NULL DEFAULT '[]',
  enabled        INTEGER NOT NULL DEFAULT 1,
  state          TEXT NOT NULL DEFAULT 'new'
                 CHECK(state IN ('new','indexing','ready','unavailable','error')),
  created_at     TEXT NOT NULL,
  last_indexed_at TEXT
);

CREATE TABLE documents(
  id               INTEGER PRIMARY KEY,
  source_id        INTEGER NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
  parent_id        INTEGER REFERENCES documents(id) ON DELETE CASCADE,
  uri              TEXT NOT NULL UNIQUE,
  rel_path         TEXT NOT NULL,
  ext              TEXT,
  loader           TEXT,
  size             INTEGER,
  mtime_ns         INTEGER,
  sha256           TEXT,
  status           TEXT NOT NULL CHECK(status IN ('indexed','skipped','error')),
  reason           TEXT,
  chunk_count      INTEGER NOT NULL DEFAULT 0,
  pipeline_version INTEGER NOT NULL,
  last_seen_job    INTEGER,
  indexed_at       TEXT
);
CREATE INDEX ix_documents_source ON documents(source_id);
CREATE INDEX ix_documents_sha ON documents(sha256);

CREATE TABLE chunks(
  id           INTEGER PRIMARY KEY,
  doc_id       INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
  ord          INTEGER NOT NULL,
  text         TEXT NOT NULL,
  token_count  INTEGER NOT NULL,
  content_hash TEXT NOT NULL,
  page         INTEGER,
  line_start   INTEGER,
  line_end     INTEGER,
  row_start    INTEGER,
  row_end      INTEGER,
  sheet        TEXT,
  section      TEXT,
  ocr          INTEGER NOT NULL DEFAULT 0,
  UNIQUE(doc_id, ord)
);

-- Dimension is fixed at 384 (bge-small). A change of embedding model forces a reindex (see meta.embed_model).
CREATE VIRTUAL TABLE chunks_vec USING vec0(
  chunk_id INTEGER PRIMARY KEY,
  embedding float[384] distance_metric=cosine
);

CREATE VIRTUAL TABLE chunks_fts USING fts5(
  text,
  content='chunks',
  content_rowid='id',
  tokenize='unicode61 remove_diacritics 2'
);

CREATE TRIGGER chunks_ai AFTER INSERT ON chunks BEGIN
  INSERT INTO chunks_fts(rowid, text) VALUES (new.id, new.text);
END;

CREATE TRIGGER chunks_ad AFTER DELETE ON chunks BEGIN
  INSERT INTO chunks_fts(chunks_fts, rowid, text) VALUES ('delete', old.id, old.text);
  DELETE FROM chunks_vec WHERE chunk_id = old.id;
END;

CREATE TABLE chats(
  id         TEXT PRIMARY KEY,
  title      TEXT NOT NULL,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL
);

CREATE TABLE messages(
  id              TEXT PRIMARY KEY,
  chat_id         TEXT NOT NULL REFERENCES chats(id) ON DELETE CASCADE,
  seq             INTEGER NOT NULL,
  role            TEXT NOT NULL CHECK(role IN ('user','assistant')),
  content         TEXT NOT NULL,
  status          TEXT NOT NULL DEFAULT 'complete'
                  CHECK(status IN ('streaming','complete','cancelled','error')),
  error           TEXT,
  model_id        TEXT,
  adapter_version TEXT,
  prompt_json     TEXT,
  sources_json    TEXT,
  gen_json        TEXT,
  tokens_in       INTEGER,
  tokens_out      INTEGER,
  latency_ms      INTEGER,
  created_at      TEXT NOT NULL,
  UNIQUE(chat_id, seq)
);

CREATE TABLE feedback(
  id             INTEGER PRIMARY KEY,
  message_id     TEXT UNIQUE REFERENCES messages(id) ON DELETE SET NULL,
  chat_id        TEXT,
  rating         INTEGER NOT NULL CHECK(rating IN (-1, 1)),
  correction     TEXT,
  prompt_json    TEXT NOT NULL,      -- snapshot: survives chat deletion
  answer         TEXT NOT NULL,      -- snapshot
  grounded_score REAL,
  kind           TEXT CHECK(kind IN ('style','knowledge','unknown')),
  excluded       INTEGER NOT NULL DEFAULT 0,
  created_at     TEXT NOT NULL,
  updated_at     TEXT NOT NULL
);

CREATE TABLE jobs(
  id            INTEGER PRIMARY KEY,
  kind          TEXT NOT NULL CHECK(kind IN ('index','purge','train')),
  status        TEXT NOT NULL CHECK(status IN
                  ('queued','running','succeeded','failed','cancelled','interrupted')),
  params_json   TEXT,
  progress_json TEXT,
  error         TEXT,
  created_at    TEXT NOT NULL,
  started_at    TEXT,
  finished_at   TEXT
);

CREATE TABLE adapters(
  id               INTEGER PRIMARY KEY,
  version          TEXT NOT NULL UNIQUE,
  base_model       TEXT NOT NULL,
  path             TEXT NOT NULL,
  status           TEXT NOT NULL CHECK(status IN
                     ('training','evaluating','ready','rejected','failed','cancelled')),
  is_active        INTEGER NOT NULL DEFAULT 0,
  job_id           INTEGER REFERENCES jobs(id),
  dataset_sha      TEXT,
  n_train          INTEGER,
  n_valid          INTEGER,
  n_anchor         INTEGER,
  hyperparams_json TEXT,
  metrics_json     TEXT,
  best_iter        INTEGER,
  error            TEXT,
  created_at       TEXT NOT NULL,
  finished_at      TEXT
);
CREATE UNIQUE INDEX ux_one_active_adapter ON adapters(is_active) WHERE is_active = 1;

CREATE TABLE training_examples(
  adapter_id  INTEGER NOT NULL REFERENCES adapters(id) ON DELETE CASCADE,
  feedback_id INTEGER NOT NULL REFERENCES feedback(id) ON DELETE CASCADE,
  split       TEXT NOT NULL CHECK(split IN ('train','valid')),
  PRIMARY KEY(adapter_id, feedback_id)
);
