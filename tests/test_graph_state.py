import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gaia_agent.core import graph_nodes, state_key
from tests.test_historical_roster import URL, decision


@pytest.mark.asyncio
async def test_independent_nodes_roundtrip():
    client = SimpleNamespace(call_tool=AsyncMock(return_value=SimpleNamespace(
        data={"hits": [{"url": URL, "excerpt": "summary"}]})))
    tools = {name: SimpleNamespace(inputSchema={}) for name in ("web_search", "open_source")}
    search = decision("web_search", query="records")
    nodes, *_ = graph_nodes(client, "Records?", "", 5, [], tools, [], False,
                            AsyncMock(return_value=search))
    plan, act, ground, verify = nodes
    assert [fn.__name__ for fn in nodes] == ["plan", "act", "ground", "verify"]
    initial = dict(facts=[], steps=0, stalls=0, seen={}, leads={}, automatic_reads={}, blocked=[])
    update = await act(dict(initial, decision=search))
    assert initial["seen"] == {} and initial["leads"] == {} and initial["blocked"] == []
    restored = {**initial, **json.loads(json.dumps(update))}
    key = state_key("web_search", {"query": "records"})
    assert restored["seen"][key] == 1 and restored["leads"]["1"][URL] == "summary"
    result = await plan(restored)
    assert result["decision"].tool == "open_source"
    assert result["automatic_reads"][key] == 1 and restored["automatic_reads"] == {}
    assert (await plan(initial))["decision"].tool == "web_search"
