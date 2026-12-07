# tool-router progress

**State:** ready for review

**Blocked on:** (none)

## Plan
1. Synthetic catalog (100+ tools) + labeled turns as deterministic fixtures.
2. Routers: baseline (all tools) and hashing/TF-IDF top-k (no paid APIs; CI-safe).
3. Eval: gold-tool coverage/recall vs mean tools exposed and estimated prompt tokens; Pareto over k.
4. Tests + GitHub Actions on Linux and macOS.
5. Run eval on this machine, put real numbers in README, set ready for review.

## Done
- 120-tool synthetic catalog and 40 labeled turns (deterministic JSON fixtures).
- Baseline router + hashed bag-of-words top-k router (numpy only).
- Eval harness with Pareto table (recall / hit rate / tools / tokens / route ms).
- Tests (13) and CI workflow for Linux + macOS.
- README results from a real run on Apple M4, macOS 26.6.2, arm64, Python 3.12.

## Next
- Owner review. Do not push from this agent.
