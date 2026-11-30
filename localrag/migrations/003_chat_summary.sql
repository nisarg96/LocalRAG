-- Auto-compaction: a running summary of older turns per chat, and the last message seq it covers.
ALTER TABLE chats ADD COLUMN summary TEXT;
ALTER TABLE chats ADD COLUMN summary_upto INTEGER NOT NULL DEFAULT 0;
