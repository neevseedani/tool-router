"""Tool routers: baseline (all tools) and embedding top-k."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from tool_router.catalog import Catalog, Tool
from tool_router.embed import HashEmbedder, cosine_topk, fit_tool_matrix


class Router(ABC):
    @abstractmethod
    def select(self, user_text: str, history: Sequence[str] = ()) -> list[Tool]:
        raise NotImplementedError

    @property
    @abstractmethod
    def name(self) -> str:
        raise NotImplementedError


@dataclass
class BaselineRouter(Router):
    """Expose the entire catalog every turn."""

    catalog: Catalog

    @property
    def name(self) -> str:
        return "baseline_all"

    def select(self, user_text: str, history: Sequence[str] = ()) -> list[Tool]:
        del user_text, history
        return list(self.catalog.tools)


@dataclass
class TopKRouter(Router):
    """Rank tools by embedding similarity and expose the top k."""

    catalog: Catalog
    k: int
    embedder: HashEmbedder
    matrix: np.ndarray

    @classmethod
    def build(
        cls,
        catalog: Catalog,
        k: int,
        dim: int = 256,
    ) -> TopKRouter:
        embedder, matrix = fit_tool_matrix(
            (t.embed_text() for t in catalog.tools),
            HashEmbedder(dim=dim),
        )
        return cls(catalog=catalog, k=k, embedder=embedder, matrix=matrix)

    @property
    def name(self) -> str:
        return f"topk_k{self.k}"

    def _query_text(self, user_text: str, history: Sequence[str]) -> str:
        if not history:
            return user_text
        # Prefer the latest user turn; append a short history suffix.
        recent = " ".join(history[-2:])
        return f"{user_text} {recent}"

    def select(self, user_text: str, history: Sequence[str] = ()) -> list[Tool]:
        q = self.embedder.embed(self._query_text(user_text, history))
        ranked = cosine_topk(q, self.matrix, self.k)
        return [self.catalog.tools[i] for i, _ in ranked]


def coverage(selected_names: Sequence[str], gold: Sequence[str]) -> float:
    """Fraction of gold tools present in the selected set (recall)."""
    if not gold:
        return 1.0
    selected = set(selected_names)
    hits = sum(1 for g in gold if g in selected)
    return hits / len(gold)


def hit_at_least_one(selected_names: Sequence[str], gold: Sequence[str]) -> bool:
    if not gold:
        return True
    selected = set(selected_names)
    return any(g in selected for g in gold)
