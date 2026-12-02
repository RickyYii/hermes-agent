"""A card whose branch another live worktree holds waits; it is not charged.

Regression for #161487. Git allows a branch in one worktree at a time, so
``git worktree add`` for a card whose branch is checked out elsewhere is
refused until that checkout goes away. The dispatcher recorded the refusal as
an ordinary ``spawn_failed``, so two ticks spent ``kanban.failure_limit`` and
parked a card that had never run and could not fix the condition.

Real git, real ``dispatch_once``: only the worker launch is a stub.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd

BRANCH = "feature/shared"


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    """Isolated HERMES_HOME with an empty kanban DB."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


def _git(cwd: Path, *args: str) -> str:
    return subprocess.run(
        [
            "git", "-C", str(cwd),
            "-c", "user.name=Test User",
            "-c", "user.email=test@example.com",
            "-c", "commit.gpgsign=false",
            *args,
        ],
        check=True, capture_output=True, text=True,
    ).stdout


@pytest.fixture
def repo(tmp_path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(
        ["git", "init", "-b", "main", str(repo)],
        check=True, capture_output=True, text=True,
    )
    (repo / "README.md").write_text("base\n", encoding="utf-8")
    _git(repo, "add", "README.md")
    _git(repo, "commit", "-m", "init")
    return repo


@pytest.fixture
def holder(repo, tmp_path) -> Path:
    """Another checkout that has ``BRANCH`` checked out."""
    holder = tmp_path / "holder"
    _git(repo, "worktree", "add", str(holder), "-b", BRANCH, "HEAD")
    return holder


class _Spawner:
    """Stands in for the worker launch; records the workspaces it was given."""

    def __init__(self) -> None:
        self.workspaces: list[str] = []

    def __call__(self, task, workspace, board=None) -> None:
        self.workspaces.append(workspace)


def _card(conn, repo: Path, branch: str = BRANCH) -> str:
    return kb.create_task(
        conn, title="work on the shared branch", assignee="a",
        workspace_kind="worktree", workspace_path=str(repo), branch_name=branch,
    )


def _state(conn, tid: str):
    return conn.execute(
        "SELECT status, consecutive_failures, last_failure_error FROM tasks WHERE id = ?",
        (tid,),
    ).fetchone()


def _runs(conn, tid: str) -> list[tuple[str, dict]]:
    return [
        (r["outcome"], json.loads(r["metadata"] or "{}"))
        for r in conn.execute(
            "SELECT outcome, metadata FROM task_runs WHERE task_id = ? ORDER BY id", (tid,),
        )
    ]


def test_held_branch_defers_the_card_without_charging_it(
    kanban_home, repo, holder, monkeypatch, all_assignees_spawnable,
):
    monkeypatch.setenv("HERMES_KANBAN_RATE_LIMIT_COOLDOWN_SECONDS", "0")
    spawn = _Spawner()

    with kbc.connect() as conn:
        tid = _card(conn, repo)
        for _ in range(3):  # one more attempt than the limit allows a failing card
            res = kbd.dispatch_once(conn, spawn_fn=spawn, failure_limit=2)
            assert res.auto_blocked == []

        row = _state(conn, tid)
        assert (row["status"], row["consecutive_failures"]) == ("ready", 0)
        # The card names the checkout to free.
        assert str(holder.resolve()) in row["last_failure_error"]
        runs = _runs(conn, tid)
        assert [outcome for outcome, _ in runs] == ["spawn_failed"] * 3
        assert all(meta.get("infrastructure") is True for _, meta in runs)
        assert spawn.workspaces == []

        # Retries are spaced by the shared cooldown, not attempted every tick.
        monkeypatch.setenv("HERMES_KANBAN_RATE_LIMIT_COOLDOWN_SECONDS", "300")
        assert kbd.check_respawn_guard(conn, tid) == "infrastructure_cooldown"
        res = kbd.dispatch_once(conn, spawn_fn=spawn, failure_limit=2)
        assert res.respawn_guarded == [(tid, "infrastructure_cooldown")]
        assert len(_runs(conn, tid)) == 3


def test_card_spawns_once_the_holder_releases_the_branch(
    kanban_home, repo, holder, monkeypatch, all_assignees_spawnable,
):
    monkeypatch.setenv("HERMES_KANBAN_RATE_LIMIT_COOLDOWN_SECONDS", "0")
    spawn = _Spawner()

    with kbc.connect() as conn:
        tid = _card(conn, repo)
        for _ in range(3):
            kbd.dispatch_once(conn, spawn_fn=spawn, failure_limit=2)
        assert spawn.workspaces == []

        _git(repo, "worktree", "remove", str(holder))
        res = kbd.dispatch_once(conn, spawn_fn=spawn, failure_limit=2)

        workspace = repo.resolve() / ".worktrees" / tid
        assert res.spawned == [(tid, "a", str(workspace))]
        assert spawn.workspaces == [str(workspace)]
        assert _git(workspace, "branch", "--show-current").strip() == BRANCH
        assert _state(conn, tid)["status"] == "running"


def test_branch_registered_to_a_deleted_checkout_still_trips_the_breaker(
    kanban_home, repo, holder, monkeypatch, all_assignees_spawnable,
):
    """Git refuses this add with the same message, but no live checkout will
    ever release the branch: the card needs an operator, so it is still charged."""
    monkeypatch.setenv("HERMES_KANBAN_RATE_LIMIT_COOLDOWN_SECONDS", "0")
    shutil.rmtree(holder)
    spawn = _Spawner()

    with kbc.connect() as conn:
        tid = _card(conn, repo)
        first = kbd.dispatch_once(conn, spawn_fn=spawn, failure_limit=2)
        second = kbd.dispatch_once(conn, spawn_fn=spawn, failure_limit=2)

        assert (first.auto_blocked, second.auto_blocked) == ([], [tid])
        row = _state(conn, tid)
        assert (row["status"], row["consecutive_failures"]) == ("blocked", 2)
        assert [outcome for outcome, _ in _runs(conn, tid)] == ["spawn_failed", "gave_up"]
        assert spawn.workspaces == []


def test_unrelated_worktree_failure_still_trips_the_breaker(
    kanban_home, repo, holder, monkeypatch, all_assignees_spawnable,
):
    """A live checkout holding some other branch exempts nothing."""
    monkeypatch.setenv("HERMES_KANBAN_RATE_LIMIT_COOLDOWN_SECONDS", "0")
    spawn = _Spawner()

    with kbc.connect() as conn:
        tid = _card(conn, repo, branch="not..a..valid..branch")
        first = kbd.dispatch_once(conn, spawn_fn=spawn, failure_limit=2)
        second = kbd.dispatch_once(conn, spawn_fn=spawn, failure_limit=2)

        assert (first.auto_blocked, second.auto_blocked) == ([], [tid])
        row = _state(conn, tid)
        assert (row["status"], row["consecutive_failures"]) == ("blocked", 2)
        runs = _runs(conn, tid)
        assert [outcome for outcome, _ in runs] == ["spawn_failed", "gave_up"]
        assert not any(meta.get("infrastructure") for _, meta in runs)
        assert spawn.workspaces == []
