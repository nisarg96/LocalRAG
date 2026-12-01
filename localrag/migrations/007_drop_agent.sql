-- Drops the tables of the removed in-app coding agent (migrations 005 and 006).
-- Child tables are dropped before parents; indexes go with their tables.
DROP TABLE IF EXISTS agent_audit;
DROP TABLE IF EXISTS agent_checkpoints;
DROP TABLE IF EXISTS agent_actions;
DROP TABLE IF EXISTS agent_events;
DROP TABLE IF EXISTS agent_runs;
DROP TABLE IF EXISTS agent_watch;
DROP TABLE IF EXISTS agent_trust;
DROP TABLE IF EXISTS agent_trust_roots;
