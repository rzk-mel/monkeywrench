"""Wrapped tools must keep the schema that agent frameworks derive from them."""

import pytest

from monkeywrench import Chaos, InjectedError, error


def lookup(city: str, days: int = 1) -> str:
    """Look up the weather."""
    return "sunny"


def test_langchain_tool() -> None:
    tools = pytest.importorskip("langchain_core.tools")
    tool = tools.tool(Chaos([error(limit=1)]).wrap(lookup))
    assert set(tool.args) == {"city", "days"}
    with pytest.raises(InjectedError):
        tool.invoke({"city": "Dubai"})
    assert tool.invoke({"city": "Dubai"}) == "sunny"


def test_openai_agents_tool() -> None:
    agents = pytest.importorskip("agents")
    tool = agents.function_tool(Chaos().wrap(lookup))
    assert set(tool.params_json_schema["properties"]) == {"city", "days"}
