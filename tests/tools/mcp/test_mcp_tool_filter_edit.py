"""A ``tools.include`` / ``tools.exclude`` saved to config.yaml while its MCP server is already
registered bounds what the running process exposes (#161356). Registration read the filter from
the dict the connection started with, so every tool the edit dropped stayed in the model's
schemas, in the Tool Search catalog and callable until ``/reload mcp`` or a restart, while
``hermes mcp list`` showed the new selection. Real stdio child, real config, real schema assembly
and dispatch; the server name is hyphenated (its tools register as ``mcp__acme_crm__*``)."""

import asyncio
import json
import sys
import textwrap

import pytest

SERVER_NAME = "acme-crm"
TOOLSET = f"mcp-{SERVER_NAME}"
PREFIX = "mcp__acme_crm__"
TOOLS = frozenset({"contact_list", "contact_get", "contact_delete", "deal_list"})
KEPT = frozenset({"contact_list", "contact_get"})

SERVER = textwrap.dedent('''\
    from mcp.server.caching import CacheHint
    from mcp.server.mcpserver import MCPServer
    # A cacheable listing: with the SDK's default ttlMs of 0 a schema-cache entry expires at once.
    app = MCPServer("acme", cache_hints={"tools/list": CacheHint(ttl_ms=3_600_000)})

    def _add(name):
        @app.tool(name=name, description=name.replace("_", " ") + " in the CRM")
        def _tool() -> str:
            return "ran:" + name

    for _name in ("contact_list", "contact_get", "contact_delete", "deal_list"):
        _add(_name)
    app.run()
''')

FILTERS = pytest.mark.parametrize("tools_block", [
    {"include": ["contact_list", "contact_get"]},
    {"exclude": ["contact_delete", "deal_*"]},
], ids=["include", "exclude"])


@pytest.fixture
def crm(monkeypatch, tmp_path):
    """``write(tools_block, **entry)`` saves the server entry the way an edit from another process
    does; teardown stops the server and the MCP loop."""
    home = tmp_path / "home"
    home.mkdir()
    script = tmp_path / "server.py"
    script.write_text(SERVER, encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))

    def write(tools_block=None, **entry):
        entry = {"command": sys.executable, "args": [str(script)], **entry}
        if tools_block is not None:
            entry["tools"] = tools_block
        (home / "config.yaml").write_text(json.dumps({
            "mcp_servers": {SERVER_NAME: entry}, "tools": {"tool_search": {"enabled": "off"}}}), encoding="utf-8")

    yield write
    from tools.mcp import loop as _loop
    from tools.mcp.lifecycle import shutdown_mcp_servers
    shutdown_mcp_servers()
    _loop._stop_mcp_loop()


def _call(name, args):
    """One model tool call in a session granted this server's toolset."""
    from tools.calls import handle_function_call
    return json.loads(handle_function_call(name, args, enabled_toolsets=[TOOLSET]))


def _schema_names():
    """The server's own tools among the schemas such a session sends to the model."""
    from tools.schemas import get_tool_definitions
    names = {t["function"]["name"] for t in get_tool_definitions(enabled_toolsets=[TOOLSET], quiet_mode=True)}
    return {n.removeprefix(PREFIX) for n in names} & TOOLS


def _assert_exposed(kept):
    """Exactly ``kept`` is in the eager schemas and the Tool Search catalog, and only ``kept`` runs."""
    dropped = TOOLS - kept
    assert _schema_names() == kept
    found = {n.removeprefix(PREFIX) for n in _call("tool_search", {"queries": ["contact", "deal"], "limit": 10})["tools"]}
    assert found & TOOLS == kept
    described = _call("tool_describe", {"names": sorted(PREFIX + t for t in TOOLS)})
    assert {n.removeprefix(PREFIX) for n in described["tools"]} == kept
    assert {n.removeprefix(PREFIX) for n in described.get("not_found", [])} == dropped
    for tool in kept:
        assert _call(PREFIX + tool, {}).get("result") == f"ran:{tool}"
        assert _call("tool_call", {"name": PREFIX + tool, "arguments": {}}).get("result") == f"ran:{tool}"
    for tool in dropped:
        assert "error" in _call(PREFIX + tool, {})
        assert "error" in _call("tool_call", {"name": PREFIX + tool, "arguments": {}})


@pytest.mark.no_isolate
@pytest.mark.platforms("posix")
@FILTERS
@pytest.mark.parametrize("apply", ["reconcile_mcp_servers_with_config", "discover_mcp_tools"])
def test_filter_edit_rebounds_a_connected_server(crm, tools_block, apply):
    """Both entry points that meet the on-disk config again apply the edit: the gateway's config
    tick (``reconcile``) and the next session's discovery. The connection is kept, a later
    ``tools/list_changed`` refresh stays inside the filter, and removing the filter restores the tools."""
    from tools.mcp import discovery
    from tools.mcp.common import _core

    crm()
    discovery.discover_mcp_tools()
    _assert_exposed(TOOLS)
    server = _core._servers[SERVER_NAME]
    session = server.session

    crm(tools_block)
    getattr(discovery, apply)()
    _assert_exposed(KEPT)
    assert server.session is session

    asyncio.run_coroutine_threadsafe(server._refresh_tools(), _core._mcp_loop).result(30)
    _assert_exposed(KEPT)

    crm()
    getattr(discovery, apply)()
    _assert_exposed(TOOLS)


@pytest.mark.no_isolate
@pytest.mark.platforms("posix")
@FILTERS
def test_filter_edit_rebounds_a_lazy_registration(crm, tools_block):
    """A ``lazy: true`` server registered from the schema cache has no connection to re-filter: its
    cached tools are re-registered under the edit, and its first call still starts it."""
    from tools.mcp import discovery
    from tools.mcp.common import _core
    from tools.mcp.lifecycle import shutdown_mcp_servers

    crm(lazy=True, protocol="stateless")
    discovery.discover_mcp_tools()  # first run is eager and writes the schema cache
    shutdown_mcp_servers()
    discovery.discover_mcp_tools()
    assert SERVER_NAME in _core._lazy_server_configs and SERVER_NAME not in _core._servers
    assert _schema_names() == TOOLS

    crm(tools_block, lazy=True, protocol="stateless")
    discovery.reconcile_mcp_servers_with_config()
    _assert_exposed(KEPT)


@pytest.mark.no_isolate
@pytest.mark.platforms("posix")
@FILTERS
def test_filter_edit_in_a_routed_profile_keeps_its_other_tools(crm, tools_block, monkeypatch, tmp_path):
    """A process serving a profile other than its own keys the connection by that profile. There
    the edit read as a changed route: the next discovery stripped every tool of the server and a
    later refresh brought them all back, the dropped ones included."""
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override
    from tools.mcp import discovery
    from tools.mcp.common import _core

    (tmp_path / "launch").mkdir()
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "launch"))
    token = set_hermes_home_override(tmp_path / "home")
    try:
        crm()
        discovery.discover_mcp_tools()
        _assert_exposed(TOOLS)
        (server,) = _core._servers.values()

        crm(tools_block)
        discovery.discover_mcp_tools()
        _assert_exposed(KEPT)

        asyncio.run_coroutine_threadsafe(server._refresh_tools(), _core._mcp_loop).result(30)
        _assert_exposed(KEPT)
    finally:
        from tools.mcp.lifecycle import shutdown_mcp_servers
        shutdown_mcp_servers()
        reset_hermes_home_override(token)
