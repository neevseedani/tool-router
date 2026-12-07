"""Eval harness: coverage vs tools exposed and estimated prompt tokens."""

from __future__ import annotations

import argparse
import json
import platform
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

from tool_router.catalog import (
    Catalog,
    Turn,
    load_catalog,
    load_turns,
    tools_prompt_tokens,
)
from tool_router.router import BaselineRouter, Router, TopKRouter, coverage, hit_at_least_one


@dataclass
class TurnResult:
    turn_id: str
    selected: list[str]
    gold: list[str]
    recall: float
    hit: bool
    n_tools: int
    prompt_tokens: int
    route_ms: float


@dataclass
class RouterSummary:
    router: str
    n_turns: int
    mean_recall: float
    hit_rate: float
    mean_tools: float
    mean_prompt_tokens: float
    token_savings_vs_baseline: float
    tools_savings_vs_baseline: float
    mean_route_ms: float
    machine: str


def machine_label() -> str:
    sysname = platform.system()
    machine = platform.machine()
    # Keep short and stable for README tables.
    return f"{sysname} {machine}"


def evaluate_router(
    router: Router,
    turns: Sequence[Turn],
    baseline_tokens: float,
    baseline_tools: float,
) -> tuple[list[TurnResult], RouterSummary]:
    results: list[TurnResult] = []
    for turn in turns:
        t0 = time.perf_counter()
        selected = router.select(turn.user, turn.history)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        names = [t.name for t in selected]
        results.append(
            TurnResult(
                turn_id=turn.id,
                selected=names,
                gold=list(turn.gold),
                recall=coverage(names, turn.gold),
                hit=hit_at_least_one(names, turn.gold),
                n_tools=len(selected),
                prompt_tokens=tools_prompt_tokens(selected),
                route_ms=elapsed_ms,
            )
        )

    n = len(results)
    mean_recall = sum(r.recall for r in results) / n
    hit_rate = sum(1 for r in results if r.hit) / n
    mean_tools = sum(r.n_tools for r in results) / n
    mean_tokens = sum(r.prompt_tokens for r in results) / n
    mean_ms = sum(r.route_ms for r in results) / n
    token_savings = (
        0.0
        if baseline_tokens <= 0
        else (baseline_tokens - mean_tokens) / baseline_tokens
    )
    tools_savings = (
        0.0
        if baseline_tools <= 0
        else (baseline_tools - mean_tools) / baseline_tools
    )
    summary = RouterSummary(
        router=router.name,
        n_turns=n,
        mean_recall=mean_recall,
        hit_rate=hit_rate,
        mean_tools=mean_tools,
        mean_prompt_tokens=mean_tokens,
        token_savings_vs_baseline=token_savings,
        tools_savings_vs_baseline=tools_savings,
        mean_route_ms=mean_ms,
        machine=machine_label(),
    )
    return results, summary


def run_pareto(
    catalog: Catalog,
    turns: Sequence[Turn],
    ks: Sequence[int],
    dim: int = 256,
) -> list[RouterSummary]:
    baseline = BaselineRouter(catalog)
    base_tools = float(len(catalog))
    base_tokens = float(tools_prompt_tokens(list(catalog.tools)))
    _, base_summary = evaluate_router(baseline, turns, base_tokens, base_tools)
    # Baseline savings are definitionally zero.
    base_summary = RouterSummary(
        router=base_summary.router,
        n_turns=base_summary.n_turns,
        mean_recall=base_summary.mean_recall,
        hit_rate=base_summary.hit_rate,
        mean_tools=base_summary.mean_tools,
        mean_prompt_tokens=base_summary.mean_prompt_tokens,
        token_savings_vs_baseline=0.0,
        tools_savings_vs_baseline=0.0,
        mean_route_ms=base_summary.mean_route_ms,
        machine=base_summary.machine,
    )

    summaries = [base_summary]
    for k in ks:
        router = TopKRouter.build(catalog, k=k, dim=dim)
        _, summary = evaluate_router(router, turns, base_tokens, base_tools)
        summaries.append(summary)
    return summaries


def format_markdown_table(summaries: Sequence[RouterSummary]) -> str:
    headers = [
        "Router",
        "Recall",
        "Hit rate",
        "Mean tools",
        "Mean tokens",
        "Token save",
        "Route p mean ms",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for s in summaries:
        lines.append(
            "| "
            + " | ".join(
                [
                    s.router,
                    f"{s.mean_recall:.3f}",
                    f"{s.hit_rate:.3f}",
                    f"{s.mean_tools:.1f}",
                    f"{s.mean_prompt_tokens:.0f}",
                    f"{100.0 * s.token_savings_vs_baseline:.1f}%",
                    f"{s.mean_route_ms:.3f}",
                ]
            )
            + " |"
        )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate tool routers.")
    parser.add_argument("--catalog", type=Path, default=None)
    parser.add_argument("--turns", type=Path, default=None)
    parser.add_argument(
        "--k",
        type=int,
        nargs="+",
        default=[1, 3, 5, 8, 12, 20, 40],
        help="Top-k values for the Pareto sweep",
    )
    parser.add_argument("--dim", type=int, default=256)
    parser.add_argument("--json-out", type=Path, default=None)
    parser.add_argument("--md-out", type=Path, default=None)
    args = parser.parse_args(list(argv) if argv is not None else None)

    catalog = load_catalog(args.catalog)
    turns = load_turns(args.turns)
    summaries = run_pareto(catalog, turns, ks=args.k, dim=args.dim)
    table = format_markdown_table(summaries)
    machine = summaries[0].machine if summaries else machine_label()

    print(f"catalog={len(catalog)} turns={len(turns)} machine={machine}")
    print(table)

    payload = {
        "machine": machine,
        "catalog_size": len(catalog),
        "n_turns": len(turns),
        "summaries": [asdict(s) for s in summaries],
    }
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    if args.md_out:
        args.md_out.parent.mkdir(parents=True, exist_ok=True)
        body = (
            f"# tool-router eval\n\n"
            f"Catalog size {len(catalog)}, {len(turns)} labeled turns. "
            f"Machine: {machine}. "
            f"Tokens estimated as ceil(chars/4) over tool name+description+schema.\n\n"
            f"{table}\n"
        )
        args.md_out.write_text(body, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
