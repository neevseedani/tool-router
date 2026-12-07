import numpy as np

from tool_router.catalog import load_catalog
from tool_router.embed import HashEmbedder, cosine_topk, tokenize
from tool_router.router import BaselineRouter, TopKRouter, coverage, hit_at_least_one


def test_tokenize_deterministic():
    assert tokenize("Read-File path") == tokenize("read file path")


def test_hash_embedder_deterministic():
    emb = HashEmbedder(dim=64)
    a = emb.embed("weather forecast Seattle")
    b = emb.embed("weather forecast Seattle")
    assert np.allclose(a, b)
    assert abs(np.linalg.norm(a) - 1.0) < 1e-9


def test_cosine_topk_stable():
    matrix = np.array(
        [
            [1.0, 0.0],
            [0.9, 0.1],
            [0.0, 1.0],
        ],
        dtype=np.float64,
    )
    # normalize rows for cosine via dot with unit query
    query = np.array([1.0, 0.0])
    ranked = cosine_topk(query, matrix, k=2)
    assert [i for i, _ in ranked] == [0, 1]


def test_baseline_exposes_all():
    catalog = load_catalog()
    router = BaselineRouter(catalog)
    selected = router.select("anything")
    assert len(selected) == len(catalog)
    assert {t.name for t in selected} == set(catalog.by_name())


def test_topk_returns_k_and_is_deterministic():
    catalog = load_catalog()
    router = TopKRouter.build(catalog, k=5, dim=128)
    a = [t.name for t in router.select("What is the weather in Seattle?")]
    b = [t.name for t in router.select("What is the weather in Seattle?")]
    assert a == b
    assert len(a) == 5


def test_topk_weather_prefers_weather_tools():
    catalog = load_catalog()
    router = TopKRouter.build(catalog, k=5, dim=256)
    names = [t.name for t in router.select("What is the weather in San Francisco right now?")]
    assert any(n.startswith("weather_") for n in names)


def test_coverage_helpers():
    assert coverage(["a", "b"], ["a"]) == 1.0
    assert coverage(["a"], ["a", "b"]) == 0.5
    assert coverage([], ["a"]) == 0.0
    assert hit_at_least_one(["x", "a"], ["a", "b"]) is True
    assert hit_at_least_one(["x"], ["a"]) is False
