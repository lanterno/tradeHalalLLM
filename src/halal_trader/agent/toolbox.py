"""A tool the agent can call: its schema for the model and the code behind it."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any

from halal_trader.core.llm.tools import Tool

MAX_OUTPUT_CHARS = 14_000

Handler = Callable[[dict[str, Any]], Awaitable[str]]


class ToolError(Exception):
    """What was asked cannot be done; the message goes back to the model."""


@dataclass(frozen=True, slots=True)
class AgentTool:
    tool: Tool
    run: Handler

    @property
    def name(self) -> str:
        return self.tool.name


def define(name: str, description: str, run: Handler, **properties: dict[str, Any]) -> AgentTool:
    """Every property is required: a strict schema with few optional parts stays
    within the API's limits, and "nothing here" is said with null."""
    return AgentTool(
        Tool(
            name=name,
            description=description,
            input_schema={
                "type": "object",
                "properties": properties,
                "required": list(properties),
                "additionalProperties": False,
            },
        ),
        run,
    )


def string(description: str, choices: Sequence[str] = ()) -> dict[str, Any]:
    out: dict[str, Any] = {"type": "string", "description": description}
    return out | {"enum": list(choices)} if choices else out


def number(description: str, *, nullable: bool = False) -> dict[str, Any]:
    return {"type": ["number", "null"] if nullable else "number", "description": description}


def integer(description: str) -> dict[str, Any]:
    return {"type": "integer", "description": description}


def clip(text: str, limit: int = MAX_OUTPUT_CHARS) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n[cut here: {len(text) - limit} more characters]"


def table(header: Sequence[str], rows: Iterable[Sequence[Any]]) -> str:
    """Tab-separated: the cheapest table a model reads well."""

    def cell(x: Any) -> str:
        if x is None:
            return "-"
        return f"{x:g}" if isinstance(x, float) else str(x)

    return "\n".join("\t".join(cell(x) for x in row) for row in [header, *rows])
