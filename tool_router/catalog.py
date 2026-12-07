"""Tool catalog loading and token estimates."""

from __future__ import annotations

import json
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    domain: str
    parameters: Mapping[str, Any]
    aliases: tuple[str, ...] = ()

    def prompt_text(self) -> str:
        """Text typically injected into an agent prompt for this tool."""
        schema = json.dumps(self.parameters, sort_keys=True, separators=(",", ":"))
        return f"Tool: {self.name}\nDescription: {self.description}\nParameters: {schema}"

    def embed_text(self) -> str:
        extra = " ".join(self.aliases)
        return f"{self.name} {self.domain} {self.description} {extra}".strip()


@dataclass(frozen=True)
class Catalog:
    tools: tuple[Tool, ...]

    def __post_init__(self) -> None:
        names = [t.name for t in self.tools]
        if len(names) != len(set(names)):
            raise ValueError("duplicate tool names in catalog")

    def __len__(self) -> int:
        return len(self.tools)

    def by_name(self) -> dict[str, Tool]:
        return {t.name: t for t in self.tools}

    def select(self, names: Iterable[str]) -> list[Tool]:
        index = self.by_name()
        return [index[n] for n in names if n in index]


@dataclass(frozen=True)
class Turn:
    id: str
    user: str
    gold: tuple[str, ...]
    history: tuple[str, ...] = ()


def estimate_tokens(text: str) -> int:
    """Rough prompt-token estimate: ceil(chars / 4), matching common heuristics."""
    if not text:
        return 0
    return (len(text) + 3) // 4


def tools_prompt_tokens(tools: Sequence[Tool]) -> int:
    if not tools:
        return 0
    return estimate_tokens("\n\n".join(t.prompt_text() for t in tools))


def _load_json(path: Path | None, package_name: str) -> dict[str, Any]:
    if path is not None:
        return json.loads(path.read_text(encoding="utf-8"))
    ref = resources.files("tool_router").joinpath("fixtures", package_name)
    with resources.as_file(ref) as p:
        return json.loads(p.read_text(encoding="utf-8"))


def load_catalog(path: Path | None = None) -> Catalog:
    data = _load_json(path, "catalog.json")
    tools = tuple(
        Tool(
            name=t["name"],
            description=t["description"],
            domain=t.get("domain", ""),
            parameters=t.get("parameters", {}),
            aliases=tuple(t.get("aliases", [])),
        )
        for t in data["tools"]
    )
    return Catalog(tools=tools)


def load_turns(path: Path | None = None) -> list[Turn]:
    data = _load_json(path, "turns.json")
    return [
        Turn(
            id=t["id"],
            user=t["user"],
            gold=tuple(t["gold"]),
            history=tuple(t.get("history", [])),
        )
        for t in data["turns"]
    ]
