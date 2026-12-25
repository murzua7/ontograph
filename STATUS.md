<!-- mechanism-card:not-a-mechanism-proposal: repository status summary recording frozen stabilization release -->
# ontograph Status

- **Release / State:** `v0.2.0-frozen` (cleanly archived standalone tool; maintenance/archive mode as of `2026-12-25`).
- **Role:** Standalone scholarly literature knowledge-graph extraction, quality-gating, signed-cycle analysis, simulator-falsification, and causal-evidence toolkit.
- **Runtime isolation:** Zero active runtime dependencies from December 2026 DABS, ODS, or Executable World Models stacks.

## 2026-12-25 Stabilization Summary

- Merged `fix/ontology-observation-contract` (`fb29aec`) into `master`, bringing scoped observation contracts, legacy report provenance handling, and reassessment guards into the main line.
- Pruned the stale Windows worktree and stripped workstation-specific Windows paths from repository documentation.
- Fixed top-priority security, crash, and mathematical correctness bugs across the codebase.
- Slimmed core packaging (`pyproject.toml` and `requirements.txt`): moved heavy optional dependencies (`streamlit`, `streamlit-agraph`, `plotly`, `pandas`) into the `dashboard` extra and `anthropic` into the `llm` extra alongside `openai`, aligned `dev` dependency groups (`pytest>=8.0`), and configured Hatchling wheel packaging to bundle `schemas/` and `vocab/`.
- Updated headless test suite (`tests/test_phase3.py`) to skip the optional `streamlit_agraph` check cleanly when the dashboard extra is not installed.
- Added MIT `LICENSE`, refreshed `README.md` to match the full command-line and module surface, and bumped package version to `0.2.0`.

## Running Checks

```bash
# Headless core test suite (no Streamlit or API keys required)
pytest

# Full environment with optional PDF, LLM, dashboard, and dev extras
uv sync --extra all
```
