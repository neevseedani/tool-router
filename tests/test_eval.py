from tool_router.catalog import load_catalog, load_turns, tools_prompt_tokens
from tool_router.eval import evaluate_router, format_markdown_table, run_pareto
from tool_router.router import BaselineRouter, TopKRouter


def test_baseline_perfect_recall():
    catalog = load_catalog()
    turns = load_turns()
    baseline = BaselineRouter(catalog)
    base_tokens = float(tools_prompt_tokens(list(catalog.tools)))
    _, summary = evaluate_router(baseline, turns, base_tokens, float(len(catalog)))
    assert summary.mean_recall == 1.0
    assert summary.hit_rate == 1.0
    assert summary.mean_tools == float(len(catalog))
    assert summary.token_savings_vs_baseline == 0.0


def test_pareto_monotonic_tools_and_table():
    catalog = load_catalog()
    turns = load_turns()
    summaries = run_pareto(catalog, turns, ks=[3, 8, 20], dim=128)
    assert summaries[0].router == "baseline_all"
    by_name = {s.router: s for s in summaries}
    assert by_name["topk_k3"].mean_tools == 3.0
    assert by_name["topk_k8"].mean_tools == 8.0
    assert by_name["topk_k20"].mean_tools == 20.0
    # Larger k should not reduce hit rate on this fixture (soft check: k20 >= k3).
    assert by_name["topk_k20"].hit_rate >= by_name["topk_k3"].hit_rate
    table = format_markdown_table(summaries)
    assert "baseline_all" in table
    assert "topk_k8" in table


def test_topk_beats_random_on_hit_rate():
    """Hashing top-k should beat exposing a random fixed-size subset on average.

    We approximate 'random' by always taking the first k catalog tools (adversarial
    to domain order), and require top-k hit rate to be strictly higher.
    """
    catalog = load_catalog()
    turns = load_turns()
    k = 5
    router = TopKRouter.build(catalog, k=k, dim=256)
    base_tokens = float(tools_prompt_tokens(list(catalog.tools)))
    _, topk_summary = evaluate_router(router, turns, base_tokens, float(len(catalog)))

    first_k = {t.name for t in catalog.tools[:k]}
    naive_hits = sum(
        1 for turn in turns if any(g in first_k for g in turn.gold)
    ) / len(turns)
    assert topk_summary.hit_rate > naive_hits
