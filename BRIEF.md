# tool-router brief

A small classifier that picks which tools to expose per turn for agents with a large tool catalog, cutting prompt tokens and latency.

## Scope
- Synthetic or public tool catalog (100+ tools with names, short descriptions, and optional schemas). No employer data.
- Router: given the user turn (and optional short history), select a subset of tools to expose. Start with embedding + top-k or a tiny classifier; keep the baseline as "expose all tools".
- Eval harness: accuracy (selected set covers the gold tool(s) for each labeled turn) vs savings (tools exposed, estimated prompt tokens, optional wall latency of a mocked agent turn).
- Report a Pareto-style table: coverage/recall vs mean tools exposed and token savings. Machine noted for any timing numbers.
- Deterministic fixtures for CI; no paid API keys required for tests. Optional real embedding model for benches if small and public.

## Done when
Tests + CI on Linux and macOS; README with one-line summary, real results table, how to run, layout. No invented numbers. Do not rent GPUs or spend API budget without asking.
