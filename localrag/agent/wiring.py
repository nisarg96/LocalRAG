"""Builds the agent's services from settings. Only app.py and the agent routes import this module."""
from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from fastapi import FastAPI

from localrag.agent.approvals import Broker
from localrag.agent.checkpoint import FileCheckpointer
from localrag.agent.commands import SandboxedCommandRunner
from localrag.agent.contracts import Budget, CommandPolicy, Mode, Role, RoleSpec
from localrag.agent.edits import EditEngine
from localrag.agent.manager import RunManager
from localrag.agent.roles import MlxGate, RoleRouter
from localrag.agent.runner import RunDeps
from localrag.agent.sandbox import SandboxError, Workspace
from localrag.agent.search import CodeSearcher
from localrag.agent.shadow import ShadowVerifier
from localrag.agent.skills import FileSkillLibrary
from localrag.agent.store import SqliteRunStore
from localrag.agent.subagents import ExplorerPool
from localrag.config import ROOT, AgentCfg, Settings
from localrag.errors import AppError


def role_specs(cfg: AgentCfg) -> dict[Role, RoleSpec]:
    specs: dict[Role, RoleSpec] = {}
    for name, role in cfg.roles.items():
        specs[Role(name)] = RoleSpec(
            role=Role(name),
            backend=role.backend or cfg.backend,  # type: ignore[arg-type]
            model=role.model,
            base_url=role.base_url,
            fallback=role.fallback,  # type: ignore[arg-type]
        )
    return specs


def command_policy(cfg: AgentCfg) -> CommandPolicy:
    c = cfg.commands
    return CommandPolicy(
        allow=tuple(tuple(p) for p in c.allow),
        ask=tuple(tuple(p) for p in c.ask),
        ask_flags=tuple(c.ask_flags),
        timeout_s=c.timeout_s,
        max_timeout_s=c.max_timeout_s,
        output_cap_chars=c.output_cap_chars,
        require_sandbox=c.require_sandbox,
    )


def budget(cfg: AgentCfg) -> Budget:
    return Budget(
        max_steps=cfg.max_steps,
        max_seconds=cfg.max_seconds,
        max_total_tokens=cfg.max_total_tokens,
        context_tokens=cfg.context_tokens,
        max_tokens_per_reply=cfg.max_tokens,
        temperature=cfg.temperature,
    )


def explorer_budget(cfg: AgentCfg) -> Budget:
    return Budget(
        max_steps=cfg.explorer_max_steps,
        max_seconds=cfg.explorer_max_seconds,
        max_total_tokens=cfg.max_total_tokens,
        context_tokens=cfg.explorer_context_tokens,
        max_tokens_per_reply=cfg.max_tokens,
        temperature=cfg.temperature,
    )


def _make_workspace(settings: Settings, root: Path) -> Workspace:
    try:
        return Workspace(root, extra_refused=[settings.data_dir])
    except SandboxError as exc:
        raise AppError("WORKSPACE_INVALID", 400, str(exc)) from exc


def _project_root(settings: Settings) -> Path:
    cfg = settings.agent
    if cfg.project_root == "" and "/Cellar/" in str(ROOT):
        # Homebrew: ROOT is the installed keg, which the agent must never edit.
        raise AppError("WORKSPACE_INVALID", 400,
                       "set agent.project_root in config.local.yaml in the data folder to the project the agent "
                       "should work on; the installed app folder is never edited")
    return Path(cfg.project_root).expanduser() if cfg.project_root else ROOT


def project_workspace(settings: Settings) -> Workspace:
    return _make_workspace(settings, _project_root(settings))


def build_manager(app: FastAPI) -> RunManager:
    settings: Settings = app.state.settings
    cfg = settings.agent
    data_dir = settings.data_dir
    agent_dir = data_dir / "agent"
    checkpoint_dir = agent_dir / "checkpoints"
    shadow_dir = agent_dir / "shadow"

    store = SqliteRunStore(settings.db_path)
    broker = Broker(store)
    semaphore = asyncio.Semaphore(cfg.max_parallel_subagents)
    app.state.agent_semaphore = semaphore
    gate = MlxGate(
        app.state.engine,
        busy=lambda: any(k.startswith("msg:") for k in app.state.cancels),
        on_swap=lambda model: setattr(app.state, "agent_model_override", model),
        on_restore=lambda: setattr(app.state, "agent_model_override", None),
    )
    policy = command_policy(cfg)

    def deps_factory(run_id: str, mode: Mode) -> RunDeps:
        row: dict[str, Any] | None = store.get_run(run_id)
        if row is not None:
            workspace = _make_workspace(settings, Path(row["project_root"]))
        else:
            workspace = project_workspace(settings)
        runner = SandboxedCommandRunner(
            workspace, policy,
            extra_cwd_roots=[shadow_dir],
            protected_paths=[data_dir, checkpoint_dir, shadow_dir],
        )
        router = RoleRouter(
            role_specs(cfg),
            engine=app.state.engine,
            gate=gate,
            default=RoleSpec(Role.PLANNER, cfg.backend),  # type: ignore[arg-type]
            top_p=settings.model.top_p,
            openai_base_url=cfg.openai_base_url,
            openai_model=cfg.openai_model,
            allow_mlx_swap=cfg.allow_mlx_swap,
            backend_factory=app.state.agent_backend_factory,
        )
        searcher = CodeSearcher(workspace, db_path=settings.db_path,
                                embed_query=app.state.embedder.embed_query)
        pool = ExplorerPool(router, workspace, searcher, semaphore=semaphore,
                            budget=explorer_budget(cfg), max_per_call=cfg.max_explorers_per_call)
        return RunDeps(
            store=store,
            workspace=workspace,
            edits=EditEngine(workspace),
            checkpoints=FileCheckpointer(checkpoint_dir, workspace),
            commands=runner,
            verifier=ShadowVerifier(workspace, shadow_dir, runner, verify_argv=cfg.verify_argv,
                                    timeout_s=cfg.verify_timeout_s,
                                    max_bytes=cfg.shadow_max_mb * 1_000_000),
            skills=FileSkillLibrary(
                workspace,
                user_dir=Path(cfg.skills_user_dir).expanduser() if cfg.skills_user_dir else None,
            ),
            models=router,
            search=searcher,
            broker=broker,
            subagents=pool,
            budget=budget(cfg),
            approval_timeout_s=cfg.approval_timeout_s,
            review_edits=cfg.review_edits,
        )

    return RunManager(
        store, broker, deps_factory,
        cancels=app.state.cancels,
        background=app.state.background,
        max_active_runs=cfg.max_active_runs,
        default_mode=Mode(cfg.default_mode),
    )
