"""``hermes kanban create`` / ``swarm`` run from an agent turn record the session that ordered the card.

An agent (or a helper script it starts) runs the CLI through its terminal tool, whose child env
carries the turn's ``HERMES_SESSION_ID``. The card names that session the way a ``kanban_create``
card does: only an id with a ``sessions`` row in the active profile, a dispatcher worker's owning
card first, and never the env mirror of a process that hosts several sessions (#161940).
"""
import argparse
import json
from pathlib import Path

import pytest

import gateway.session_context as sc
from hermes_cli import kanban as kc
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_session

TURN = "turn-session"
OTHER = "other-session"


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    """A board and two persisted sessions, in a process that binds no session of its own
    (the standalone CLI child of a terminal command)."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    for name in ("HERMES_SESSION_ID", "HERMES_KANBAN_TASK", "HERMES_DELEGATED_CHILD_CONTEXT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(sc, "_session_context_engaged", False)
    sc.reset_session_vars()
    kb.init_db()
    state = open_persistence(profile_scope(home=home), eager=True)
    for sid in (TURN, OTHER):
        seed_session(state, sid, "cli")
    state.close()
    yield home
    sc.reset_session_vars()


def _cli_json(capsys, *argv) -> dict:
    parser = argparse.ArgumentParser()
    kc.build_parser(parser.add_subparsers(dest="command"))
    capsys.readouterr()
    assert kc.kanban_command(parser.parse_args(["kanban", *argv, "--json"])) == 0
    return json.loads(capsys.readouterr().out)


def _sessions(*task_ids) -> set:
    with kbc.connect_closing() as conn:
        return {kb.get_task(conn, tid).session_id for tid in task_ids}


@pytest.mark.parametrize(("ambient", "recorded"), [
    (TURN, TURN),              # what the terminal tool hands the CLI child of a turn
    (None, None),              # a shell outside any session
    ("never-persisted", None),
    ("   ", None),
])
def test_cli_cards_record_only_a_persisted_calling_session(kanban_home, monkeypatch, capsys, ambient, recorded):
    if ambient is not None:
        monkeypatch.setenv("HERMES_SESSION_ID", ambient)
    card = _cli_json(capsys, "create", "probe", "--assignee", "developer")
    swarm = _cli_json(capsys, "swarm", "ship it", "--worker", "developer:build",
                      "--verifier", "reviewer", "--synthesizer", "writer")
    assert _sessions(card["id"], swarm["root_id"], *swarm["worker_ids"],
                     swarm["verifier_id"], swarm["synthesizer_id"]) == {recorded}


@pytest.mark.parametrize("owner_session", ["durable-origin", None])
def test_worker_create_prefers_the_owning_cards_origin(kanban_home, monkeypatch, capsys, owner_session):
    """A dispatcher worker's own session is transient; its card's origin is the lineage.
    A card that has none falls back to the worker's session, as ``kanban_create`` does."""
    with kbc.connect_closing() as conn:
        owner = kb.create_task(conn, title="owner", assignee="developer", session_id=owner_session)
    monkeypatch.setenv("HERMES_KANBAN_TASK", owner)
    monkeypatch.setenv("HERMES_SESSION_ID", TURN)
    card = _cli_json(capsys, "create", "child", "--assignee", "developer")
    assert _sessions(card["id"]) == {owner_session or TURN}


def test_a_session_host_never_records_its_env_mirror(kanban_home, monkeypatch):
    """``/kanban create`` runs this handler inside the gateway, where ``os.environ`` names the
    last agent built: only a session bound in the calling context is the caller."""
    monkeypatch.setattr(sc, "_session_context_engaged", True)
    monkeypatch.setenv("HERMES_SESSION_ID", OTHER)
    kc.run_slash("create unbound --assignee developer")
    with sc.scoped_current_session_id(TURN):
        kc.run_slash("create bound --assignee developer")
    with kbc.connect_closing() as conn:
        by_title = {task.title: task.session_id for task in kb.list_tasks(conn)}
    assert by_title == {"unbound": None, "bound": TURN}
