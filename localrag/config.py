"""Configuration: config.yaml (committed defaults) merged with data/config.local.yaml."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_FILE = ROOT / "config.yaml"
# Homebrew sets LOCALRAG_DATA_DIR (default ~/Library/Application Support/LocalRAG) so data survives upgrades.
DATA_DIR = Path(os.environ["LOCALRAG_DATA_DIR"]).expanduser() if os.environ.get("LOCALRAG_DATA_DIR") else ROOT / "data"
LOCAL_FILE = DATA_DIR / "config.local.yaml"


class ServerCfg(BaseModel):
    host: str = "127.0.0.1"
    port: int = 8765
    open_browser: bool = True


class ModelCfg(BaseModel):
    id: str = "mlx-community/Qwen2.5-3B-Instruct-4bit"
    context_window: int = 32768   # tokens the model can attend to; used for context-usage analysis
    max_new_tokens: int = 768
    temperature: float = 0.2
    top_p: float = 0.9
    unload_during_training: str = "auto"
    cache_limit_gb: float = 1.0


class EmbeddingCfg(BaseModel):
    id: str = "BAAI/bge-small-en-v1.5"
    dim: int = 384
    backend: str = "mlx"
    batch_size: int = 32
    batch_tokens: int = 1536      # MLX: cap on padded tokens per GPU batch (bounds peak memory); 0 = no cap
    query_prefix: str = "Represent this sentence for searching relevant passages: "


class OcrCfg(BaseModel):
    engine: str = "vision"
    min_page_chars: int = 20


class ArchivesCfg(BaseModel):
    max_depth: int = 2
    max_members: int = 10000
    max_total_mb: int = 2048
    max_ratio: int = 100


class IngestCfg(BaseModel):
    chunk_tokens: int = 400
    overlap_tokens: int = 60
    code_lines: int = 60
    code_overlap: int = 10
    table_rows: int = 25
    max_rows_per_table: int = 50000
    max_file_mb: int = 50
    index_duty: float = 0.5       # share of wall time an index job may work; it sleeps the rest (1.0 = full speed)
    index_qos: str = "utility"    # macOS thread QoS for index jobs: utility | background | default
    min_free_disk_gb: float = 2.0
    respect_gitignore: bool = True
    ocr: OcrCfg = Field(default_factory=OcrCfg)
    archives: ArchivesCfg = Field(default_factory=ArchivesCfg)


class RetrievalCfg(BaseModel):
    top_k: int = 6
    candidate_k: int = 30
    rrf_k: int = 60
    context_tokens: int = 3500
    history_turns: int = 4


class FeedbackCfg(BaseModel):
    min_style_corrections: int = 15
    min_user_examples: int = 25
    min_valid_examples: int = 4
    grounding_threshold: float = 0.5


class TrainProfile(BaseModel):
    num_layers: int
    max_seq_length: int
    rank: int = 8
    scale: float = 20.0
    dropout: float = 0.05
    learning_rate: float = 2e-5
    epochs: int = 3
    min_iters: int = 50
    max_iters: int = 400


def _default_profiles() -> dict[str, TrainProfile]:
    return {
        "3b": TrainProfile(num_layers=16, max_seq_length=4096, rank=8, scale=20.0, dropout=0.05,
                           learning_rate=2e-5, epochs=3, min_iters=30, max_iters=400),
        "7b": TrainProfile(num_layers=8, max_seq_length=3072, rank=8, scale=20.0, dropout=0.05,
                           learning_rate=2e-5, epochs=3, min_iters=30, max_iters=400),
    }


class TrainingCfg(BaseModel):
    profile: str = "auto"
    profiles: dict[str, TrainProfile] = Field(default_factory=_default_profiles)
    anchor_ratio_refusal: float = 0.2
    anchor_ratio_self: float = 0.2
    seed: int = 0


_AGENT_EXECUTABLES = {"python", "git", "ruff", "pytest"}
_PY_MODULES = {"pytest", "ruff", "compileall", "unittest", "mypy"}
_GIT_SUBCOMMANDS = {"status", "diff", "log", "show"}
_ROLE_NAMES = ("planner", "explorer", "editor", "reviewer")


def _check_prefix(prefix: list[str]) -> list[str]:
    if not prefix:
        raise ValueError("command prefix must not be empty")
    if prefix[0] not in _AGENT_EXECUTABLES:
        raise ValueError(f"command {prefix[0]!r} is not allowlistable")
    if prefix[0] == "python" and (len(prefix) < 3 or prefix[1] != "-m" or prefix[2] not in _PY_MODULES):
        raise ValueError(f"python prefix must be ['python', '-m', <one of {sorted(_PY_MODULES)}>]: {prefix}")
    if prefix[0] == "git" and (len(prefix) < 2 or prefix[1] not in _GIT_SUBCOMMANDS):
        raise ValueError(f"git prefix must name one of {sorted(_GIT_SUBCOMMANDS)}: {prefix}")
    return prefix


def _longest_prefix(argv: list[str], prefixes: list[list[str]]) -> list[str] | None:
    best: list[str] | None = None
    for prefix in prefixes:
        if argv[: len(prefix)] == prefix and (best is None or len(prefix) > len(best)):
            best = prefix
    return best


class AgentCommandsCfg(BaseModel):
    allow: list[list[str]] = Field(default_factory=lambda: [
        ["python", "-m", "pytest"], ["python", "-m", "ruff", "check"],
        ["python", "-m", "ruff", "format", "--check"], ["python", "-m", "compileall", "-q"],
        ["pytest"], ["ruff", "check"], ["git", "status"], ["git", "diff"],
    ])
    ask: list[list[str]] = Field(default_factory=lambda: [
        ["python", "-m", "ruff", "check", "--fix"], ["python", "-m", "ruff", "format"], ["git", "log"],
    ])
    ask_flags: list[str] = Field(default_factory=lambda: [
        "--fix", "--fix-only", "--add-noqa", "--unsafe-fixes", "--write", "-w", "-i",
        "--junitxml", "--junit-xml", "--debug", "--log-file", "--resultlog", "--result-log", "--report-log",
        "--html", "--cov", "--cov-report", "--snapshot-update", "--update-snapshots", "--cache-clear"])
    timeout_s: float = 120.0
    max_timeout_s: float = 600.0
    output_cap_chars: int = 12000
    require_sandbox: bool = True

    @field_validator("allow", "ask")
    @classmethod
    def _valid_prefixes(cls, value: list[list[str]]) -> list[list[str]]:
        for prefix in value:
            _check_prefix(prefix)
        return value


class AgentRoleCfg(BaseModel):
    backend: str = ""          # "" | mlx | openai
    model: str = ""
    base_url: str = ""
    fallback: str = "default"  # default | none


def _default_roles() -> dict[str, AgentRoleCfg]:
    return {r: AgentRoleCfg() for r in _ROLE_NAMES}


class AgentCfg(BaseModel):
    # mlx: the in-process model. openai: a local OpenAI-compatible server (Ollama, LM Studio, llama.cpp).
    backend: str = "mlx"
    default_mode: str = "manual"      # plan | manual | auto
    project_root: str = ""            # empty = this repository
    max_steps: int = Field(default=25, ge=1, le=100)
    max_seconds: float = 900.0
    max_total_tokens: int = 120000
    context_tokens: int = 12000
    max_tokens: int = 900
    temperature: float = 0.1
    openai_base_url: str = "http://127.0.0.1:11434/v1"
    openai_model: str = "qwen2.5-coder:7b"
    approval_timeout_s: float = 1800.0
    max_active_runs: int = Field(default=1, ge=1, le=4)
    max_parallel_subagents: int = Field(default=3, ge=1, le=8)
    max_explorers_per_call: int = Field(default=4, ge=1, le=4)
    explorer_max_steps: int = 6
    explorer_max_seconds: float = 120.0
    explorer_context_tokens: int = 6000
    review_edits: bool = True
    verify_argv: list[str] = Field(default_factory=lambda: ["python", "-m", "pytest", "-q", "-x"])
    verify_timeout_s: float = 300.0
    shadow_max_mb: int = 300
    skills_user_dir: str = "~/.localrag/skills"
    allow_mlx_swap: bool = False
    commands: AgentCommandsCfg = Field(default_factory=AgentCommandsCfg)
    roles: dict[str, AgentRoleCfg] = Field(default_factory=_default_roles)

    @model_validator(mode="after")
    def _check_agent(self) -> "AgentCfg":
        if self.backend not in ("mlx", "openai"):
            raise ValueError("agent.backend must be mlx or openai")
        if self.default_mode not in ("plan", "manual", "auto"):
            raise ValueError("agent.default_mode must be plan, manual or auto")
        unknown = set(self.roles) - set(_ROLE_NAMES)
        if unknown:
            raise ValueError(f"unknown agent roles: {sorted(unknown)}")
        for name in _ROLE_NAMES:
            self.roles.setdefault(name, AgentRoleCfg())
        for name, role in self.roles.items():
            if role.backend not in ("", "mlx", "openai"):
                raise ValueError(f"agent.roles.{name}.backend must be '', mlx or openai")
            if role.fallback not in ("default", "none"):
                raise ValueError(f"agent.roles.{name}.fallback must be default or none")
        if self.verify_argv and _longest_prefix(self.verify_argv, self.commands.allow) is None:
            raise ValueError("agent.verify_argv must start with a prefix listed in agent.commands.allow")
        return self


class Settings(BaseModel):
    server: ServerCfg = Field(default_factory=ServerCfg)
    model: ModelCfg = Field(default_factory=ModelCfg)
    embedding: EmbeddingCfg = Field(default_factory=EmbeddingCfg)
    ingest: IngestCfg = Field(default_factory=IngestCfg)
    retrieval: RetrievalCfg = Field(default_factory=RetrievalCfg)
    feedback: FeedbackCfg = Field(default_factory=FeedbackCfg)
    training: TrainingCfg = Field(default_factory=TrainingCfg)
    agent: AgentCfg = Field(default_factory=AgentCfg)

    @property
    def data_dir(self) -> Path:
        return DATA_DIR

    @property
    def db_path(self) -> Path:
        return DATA_DIR / "app.db"


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def _deep_merge(base: dict[str, Any], over: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for key, val in over.items():
        if isinstance(val, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], val)
        else:
            out[key] = val
    return out


def load_settings(extra: dict[str, Any] | None = None) -> Settings:
    merged = _deep_merge(_read_yaml(DEFAULT_FILE), _read_yaml(LOCAL_FILE))
    if extra:
        merged = _deep_merge(merged, extra)
    settings = Settings.model_validate(merged)
    if settings.server.host not in ("127.0.0.1", "localhost"):
        raise ValueError("server.host must be loopback (127.0.0.1 or localhost)")
    return settings
