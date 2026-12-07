# tool-router

A small classifier that picks which tools to expose per agent turn, cutting prompt tokens for large tool catalogs.

## Results

Synthetic catalog of 120 tools, 40 labeled turns. Router is hashed bag-of-words top-k (blake2b feature hashing, dim 256). Baseline exposes every tool. Prompt tokens estimated as `ceil(chars / 4)` over each tool's name, description, and JSON schema. No paid APIs.

Measured on Apple M4, macOS 26.6.2, arm64, Python 3.12 (`python -m tool_router.eval`):

| Router | Recall | Hit rate | Mean tools | Mean tokens | Token save | Mean route ms |
| --- | --- | --- | --- | --- | --- | --- |
| baseline_all | 1.000 | 1.000 | 120.0 | 4907 | 0.0% | 0.001 |
| topk_k1 | 0.863 | 0.875 | 1.0 | 41 | 99.2% | 0.040 |
| topk_k3 | 0.938 | 0.950 | 3.0 | 123 | 97.5% | 0.032 |
| topk_k5 | 0.988 | 1.000 | 5.0 | 206 | 95.8% | 0.031 |
| topk_k8 | 0.988 | 1.000 | 8.0 | 330 | 93.3% | 0.031 |
| topk_k12 | 0.988 | 1.000 | 12.0 | 492 | 90.0% | 0.033 |
| topk_k20 | 1.000 | 1.000 | 20.0 | 822 | 83.2% | 0.032 |
| topk_k40 | 1.000 | 1.000 | 40.0 | 1640 | 66.6% | 0.037 |

Recall is the fraction of gold tools present in the selected set. Hit rate is whether at least one gold tool is exposed. At k=5 the router keeps full hit rate on this fixture while cutting about 96% of tool-schema tokens versus exposing all 120 tools.

## Run

```
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
python -m tool_router.eval --json-out results/eval.json --md-out results/eval.md
```

CI installs the same way and runs `pytest` on Ubuntu and macOS. Fixtures are deterministic JSON; tests need no network and no API keys.

## Layout

```
tool_router/
  catalog.py      # tool + turn loading, token estimate
  embed.py        # hashed n-gram embedder
  router.py       # baseline and top-k routers
  eval.py         # Pareto sweep CLI
  fixtures/       # catalog.json (120 tools), turns.json (40 turns)
tests/
results/          # last local eval outputs
.github/workflows/test.yml
```
