"""A start nobody prompted is not resumed, and a process with MCP off waits for no report.

Two costs a switch on an unused chat paid before its first reply:

* An agent, model or workspace switch on a chat whose session no turn ever
  prompted (an eager prewarm) reset that session but kept its resume pointer. The
  replacement then refused its own eager start as a resume and the first turn
  tried a ``session/load`` of a session with no turn in it, which the load
  refuses, before starting fresh. ``reset(forget_unused_start=True)`` drops that
  pointer, and only for a session still holding its fresh first-turn observation.
  The same switch landing while the prewarm's handshake was still in flight reached
  neither that reset nor that refusal: the eager spawn itself removed the
  mismatched prewarm (``remove``), the pointer stayed, and the first turn's
  ``session/load`` of the empty session was HONOURED by a harness that restores
  it, so the turn ran as a slim resume without the agent prompt (#44615, a
  headless chat started with ``--model``). ``remove(forget_unused_start=True)``
  and the population cap's ``remove_if_unclaimed`` drop the pointer under the
  same rule.
* A KAS process spawned for a tool-less agent has MCP switched off, so no server
  can report; the post-``set_mode`` drain still held for a first report until its
  ceiling. It now passes no ceiling for such a process.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from kiro_crew.acp import runtime_session_load
from kiro_crew.acp.runtime import AcpRuntime
from kiro_crew.acp.types import ACP_BACKEND_KAS
from kiro_crew.config import KiroCrewConfig
from kiro_crew.session import FirstTurnState, SessionManager, _Session
from kiro_crew.start_priority import StartPriority

_KEY = "dashboard:unused-start"


def _provider() -> MagicMock:
    provider = MagicMock()
    provider.is_process_alive = lambda: True
    provider.is_alive = lambda: True
    provider.has_active_turn = lambda: False
    provider.has_unfinished_turn = lambda: False
    provider.shutdown = AsyncMock()
    return provider


def _manager_with(first_turn: FirstTurnState) -> SessionManager:
    manager = SessionManager(KiroCrewConfig(), provider_factory=lambda **_: _provider())
    manager._session_map.set(_KEY, "sid-of-the-start")
    manager._sessions[_KEY] = _Session(provider=_provider(), first_turn=first_turn)
    return manager


def _stored_sid(manager: SessionManager) -> str | None:
    return (manager._session_map._data.get(_KEY) or {}).get("sid") or None


@pytest.mark.asyncio
async def test_a_start_no_turn_prompted_loses_its_resume_pointer() -> None:
    manager = _manager_with(FirstTurnState.FRESH)

    assert await manager.reset(_KEY, skip_if_busy=True, forget_unused_start=True) is True

    assert _stored_sid(manager) is None
    # Nothing was thrown away, so the successor's first turn is not made amnesiac.
    assert _KEY not in manager._lifecycle_boundary()._suppress_replay


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "first_turn",
    [FirstTurnState.NOTHING_ARMED, FirstTurnState.RESUMED],
    ids=["a-turn-claimed-it", "a-resumed-conversation"],
)
async def test_a_session_with_a_conversation_keeps_its_resume_pointer(
    first_turn: FirstTurnState,
) -> None:
    manager = _manager_with(first_turn)

    assert await manager.reset(_KEY, skip_if_busy=True, forget_unused_start=True) is True

    assert _stored_sid(manager) == "sid-of-the-start"


@pytest.mark.asyncio
async def test_a_plain_reset_keeps_the_pointer_of_an_unused_start() -> None:
    manager = _manager_with(FirstTurnState.FRESH)

    assert await manager.reset(_KEY, skip_if_busy=True) is True

    assert _stored_sid(manager) == "sid-of-the-start"


@pytest.mark.asyncio
async def test_a_removed_start_no_turn_prompted_loses_its_resume_pointer() -> None:
    """The eager spawn's own teardown of a prewarm whose bindings moved mid-handshake."""
    manager = _manager_with(FirstTurnState.FRESH)

    await manager.remove(_KEY, forget_unused_start=True)

    assert _KEY not in manager._sessions
    assert _stored_sid(manager) is None
    assert _KEY not in manager._lifecycle_boundary()._suppress_replay


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "first_turn",
    [FirstTurnState.NOTHING_ARMED, FirstTurnState.RESUMED],
    ids=["a-turn-claimed-it", "a-resumed-conversation"],
)
async def test_a_removed_session_with_a_conversation_keeps_its_resume_pointer(
    first_turn: FirstTurnState,
) -> None:
    manager = _manager_with(first_turn)

    await manager.remove(_KEY, forget_unused_start=True)

    assert _stored_sid(manager) == "sid-of-the-start"


@pytest.mark.asyncio
async def test_a_plain_remove_keeps_the_pointer_of_an_unused_start() -> None:
    manager = _manager_with(FirstTurnState.FRESH)

    await manager.remove(_KEY)

    assert _stored_sid(manager) == "sid-of-the-start"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("first_turn", "kept"),
    [(FirstTurnState.FRESH, False), (FirstTurnState.RESUMED, True)],
    ids=["a-fresh-prewarm-the-cap-evicts", "a-resumed-prefetch-the-ttl-ends"],
)
async def test_an_unclaimed_removal_keeps_only_a_conversation_pointer(
    first_turn: FirstTurnState, kept: bool
) -> None:
    manager = _manager_with(first_turn)

    assert await manager.remove_if_unclaimed(_KEY) is True

    assert (_stored_sid(manager) == "sid-of-the-start") is kept


@pytest.mark.asyncio
async def test_the_first_turn_after_a_removed_prewarm_starts_fresh(tmp_path, monkeypatch) -> None:
    """The #44615 sequence on a real ``SessionManager``: an eager (speculative)
    start registers and maps its sid; the eager spawn removes it as mismatched;
    the real first turn claims and must cold-start, not ``session/load`` the
    empty session the pointer named."""
    sid = "sid-of-the-prewarm"
    sessions_dir = tmp_path / "kiro-sessions"
    sessions_dir.mkdir()
    monkeypatch.setattr("kiro_crew.session_map._kiro_sessions_dir", lambda: sessions_dir)
    (sessions_dir / f"{sid}.json").write_text("{}")
    (sessions_dir / f"{sid}.jsonl").write_text("x" * 32)
    monkeypatch.setattr("kiro_crew.providers.acp.AcpProvider", object)
    loads: list[str] = []

    def factory(*_args: Any, **_kwargs: Any) -> MagicMock:
        m = _provider()
        m.start = AsyncMock()
        m.cwd = str(tmp_path)
        m.disown_work_dir = MagicMock()
        m.spawn_identity = ""
        m._runtime = None
        m.client = MagicMock()
        m.client.resumed = False
        m.client._session_id = sid

        def _set_resume(resume_sid: str) -> None:
            loads.append(resume_sid)
            m.client.resumed = True  # a harness that restores the empty session

        m.client.set_resume_session_id = _set_resume
        return m

    manager = SessionManager(KiroCrewConfig(), provider_factory=factory)
    _provider_, is_new, resumed = await manager.get_or_create(_KEY, speculative=True)
    assert (is_new, resumed) == (True, False)
    assert _stored_sid(manager) == sid

    await manager.remove(_KEY, forget_unused_start=True)
    provider, is_new, resumed = await manager.get_or_create(_KEY)

    assert loads == [], "the first turn loaded the prewarm's empty native session"
    assert (is_new, resumed) == (True, False)
    manager.release(_KEY)
    await manager.close_all()


@pytest.mark.asyncio
async def test_a_declined_reset_keeps_the_pointer() -> None:
    manager = _manager_with(FirstTurnState.FRESH)
    await manager._sessions[_KEY].semaphore.acquire()  # a turn holds the session

    assert await manager.reset(_KEY, skip_if_busy=True, forget_unused_start=True) is False

    assert _stored_sid(manager) == "sid-of-the-start"


_NO_SERVERS: dict[str, Any] = {
    "mcpServers": [],
    "_meta": {"kiro": {"customAgents": [{"id": "lite", "tools": [], "includeMcpJson": False}]}},
}


@pytest.fixture
def runtime(tmp_path, monkeypatch) -> AcpRuntime:
    monkeypatch.setattr(runtime_session_load, "_declared_governed", lambda: False)
    return AcpRuntime(work_dir=tmp_path / "ws", sandbox_mode="off", acp_backend=ACP_BACKEND_KAS)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("switched_off", "ceiling"),
    [(True, 0.0), (False, None)],
    ids=["mcp-switched-off", "mcp-on"],
)
async def test_the_drain_holds_for_a_report_only_where_one_can_come(
    runtime: AcpRuntime, switched_off: bool, ceiling: float | None
) -> None:
    runtime._mcp_switched_off = switched_off
    handle = MagicMock()
    handle.drain_init = AsyncMock()
    handle.settle_kas_model_select = AsyncMock()

    await runtime._wait_managed_mcp(handle, _NO_SERVERS, "lite", 1.0, 0, StartPriority.FOREGROUND)

    handle.drain_init.assert_awaited_once_with(stale_report_frames=0, no_report_ceiling=ceiling)
