# ontograph

> **Status (`v0.2.0-frozen`, archived 2026-12-25):** `ontograph` is maintained in frozen/archive mode as a standalone scholarly literature knowledge-graph and causal-evidence toolkit. Core installation is lightweight and headless; optional PDF parsing, LLM APIs, and the Streamlit dashboard are isolated in extras.

**Extract ontological knowledge graphs from academic papers and documents.**

Feed `ontograph` your research papers or repositories. It reads them, identifies concepts, agents, mechanisms, and constraints grounded in source passages or Python AST symbols, resolves entities across documents, checks graph quality and signed feedback cycles, optionally falsifies mechanism edges against a simulator adapter, and produces interactive 3D/2D viewers and structured exports.

```
Papers (PDF/MD/HTML) + Code (AST) --> Entity & Relation Extraction --> Knowledge Graph --> View / Export / Audit
                                                |                            |
                                         Ontology Schema              Quality gate, signed cycles,
                                         (economics, dabs,            diff, cross-model agreement,
                                          biology, engineering,       3D HTML viewer, Streamlit,
                                          base, or custom)            GraphML/Mermaid/JSON-LD/Canvas
                                                                             |
                                                                      Causal & Falsification Layer
                                                                      (evidence scoring, cascades,
                                                                       simulator falsification,
                                                                       ambiguity calibration)
```

---

## Design Goals

- **Literature reviews are slow.** Reading 50 papers and mentally mapping how models relate to each other takes weeks. `ontograph` builds the structural map in minutes.
- **Typed ontologies with provenance.** Every entity and relation links back to the exact paper, section, and passage (or code anchor) it was extracted from, rather than producing untyped summaries.
- **Auditable sign and cycle semantics.** Edges carry explicit polarity (`+`, `-`, `0`, `±`, `unknown`), lag buckets (`within_step`, `across_step`), and optional simulator-in-the-loop falsification checks.

---

## Quick Start

```bash
# Install lightweight core (CLI, extraction, analysis, 3D HTML viewer, exports)
git clone https://github.com/murzua7/ontograph.git
cd ontograph
uv sync

# Extract a knowledge graph (heuristic mode: instant, no API needed)
uv run ontograph ingest paper.md --schema economics -o graph.json

# Extract with an LLM (higher precision; requires --extra llm or claude-code CLI)
uv run ontograph ingest paper.pdf --schema economics --llm -o graph.json

# Analyze structure and signed cycles
uv run ontograph analyze graph.json --all
uv run ontograph cycle-report graph.json

# Generate a self-contained interactive 3D HTML viewer (no Streamlit required)
uv run ontograph view graph.json

# Or launch the optional Streamlit dashboard (requires --extra dashboard)
uv run ontograph serve --graph graph.json
```

---

## Features

### Domain-Agnostic Ontology Schemas

Define entity types, relation types, extraction hints, AST patterns, and validation policies in YAML (with `extends:` inheritance). Ships with five presets in `schemas/`:

| Schema | Entity Types | Relation Types | For |
|--------|--------------|----------------|-----|
| `economics` | 9 (`agent`, `mechanism`, `state_variable`, `market`, `constraint`, `parameter`, `theory`, `shock`, `identification_strategy`) | 14 (`feeds_into`, `constrains`, `propagates_losses_to`, `creates_feedback_with`, `causes`, `measures`, `implements`, `parameterized_by`, `clears`, `triggers`, `alters`, `amplifies`, `dampens`, `identifies`) | Macro-financial models, empirical identification, policy analysis |
| `dabs` (`extends: economics`) | 13 (inherits `economics` + `data_source`, `evidence_basis`, `bug_fix`, `phase`) | 23 (inherits `economics` + `relaxes`, `asserts`, `implements_as`, `supersedes`, `applied_during`, `executes_after`, `sourced_from`, `embeds`, `distils_into`) | Differentiable agent-based simulator architecture, AST grounding, discipline-v1 quality gates |
| `biology` | 8 (`molecule`, `cell`, `process`, `gene`, `organism`, `disease`, `phenotype`, `technique`) | 11 (`encodes`, `regulates`, `activates`, `inhibits`, `binds_to`, `causes`, `part_of`, `expressed_in`, `associated_with`, `treats`, `measures`) | Molecular biology, genetics, systems biology |
| `engineering` | 8 (`component`, `system`, `signal`, `property`, `requirement`, `failure_mode`, `material`, `standard`) | 9 (`contains`, `connects_to`, `sends_signal`, `constrains`, `causes_failure`, `measures`, `controls`, `made_of`, `complies_with`) | Systems engineering, control theory |
| `base` | 5 (`concept`, `agent`, `process`, `property`, `constraint`) | 5 (`relates_to`, `causes`, `part_of`, `constrains`, `measures`) | Any domain |

Custom schemas are YAML files:

```yaml
name: my_domain
entity_types:
  concept:
    description: "A key concept"
    color: "#4CAF50"
relation_types:
  causes:
    description: "Causal relationship"
```

```bash
uv run ontograph ingest paper.md --schema my_schema.yaml
```

### Extraction Modes and LLM Backends

- **Heuristic** (default): Regex-based pattern matching. Instant, zero API calls, suitable for quick exploration.
- **LLM-powered** (`--llm`): Two-pass extraction grounded on schema types (Pass 1 extracts entities per section; Pass 2 extracts typed, signed relations between known entities).
- **Schema-free** (`--schema-free [--save-schema induced.yaml]`): Open inductive extraction followed by Pass 3 type consolidation into a reusable YAML schema.
- **Offline batch** (`--batch-out prompts.jsonl` / `--batch-in responses.jsonl`): Export extraction prompts to JSONL and import responses later.
- **AST and Dual Extraction** (`--ast-repo <repo> [--dual-extract]`): Extract Python code symbols and anchors alongside text; `--dual-extract` keeps only the LLM x AST agreement set.

Supported LLM backends (`--llm-backend`):
- `anthropic`: Direct Anthropic API (`ANTHROPIC_API_KEY`; requires `--extra llm`)
- `openai`: OpenAI-compatible API (`OPENAI_API_KEY`; requires `--extra llm`)
- `ollama`: Local OpenAI-compatible endpoint (`http://localhost:11434/v1`)
- `claude-code`: Local `claude` CLI pipe mode (uses an existing Claude Code subscription without API billing)
- `mock`: Deterministic responses for automated testing

```bash
uv run ontograph ingest paper.pdf --schema economics --llm --llm-backend anthropic
uv run ontograph ingest paper.pdf --schema economics --llm --llm-backend claude-code
uv run ontograph ingest paper.pdf --schema biology --llm --llm-backend ollama
uv run ontograph ingest paper.pdf --schema engineering --llm --llm-backend openai
```

### Multi-Document Merge and 4-Stage Entity Resolution

Merge multiple extracted graphs with deterministic, logged entity resolution (zero silent fusions, strict same-type discipline):

```bash
uv run ontograph merge g1.json g2.json g3.json -o merged.json --threshold 1.0
```

Entity resolution runs in four stages (preserving polarity and never fusing across distinct `entity_type` values):
1. **Exact match**: Same name (case-insensitive) and same type.
2. **Normalized match**: Same `normalize_label()` form (lowercase, whitespace cleanup, leading-article strip, simple plural fold) and same type.
3. **Alias match**: Hand-reviewed alias assertions from `vocab/canonical_entities.yaml` (or entity alias lists) and same type.
4. **Fuzzy match**: Levenshtein similarity ratio above `--threshold` and same type. For production merges, pass `--threshold 1.0` to disable fuzzy auto-fusion and rely on reviewed entries in `vocab/canonical_entities.yaml` (at `0.85`, fuzzy matching can collide antonyms such as skilled/unskilled, mean/median, HANK/RANK, or liquid/illiquid).

### Quality Gating, Grounding, Auditing, and Falsification

- **Quality gate (`quality`)**: Computes coverage, groundedness, signedness, orphan rate, consistency, within-step/across-step cycle counts, and optional anchor resolution (`--resolve-anchors`, `--anchor-root`, `--doc-root`) against schema targets.
- **Post-hoc grounding (`ground`)**: Attaches AST `CodeAnchor` and JSON bibliography `CitationAnchor` records to an existing graph.
- **Graph diff (`diff`)**: Emits a Markdown report of added, removed, and re-typed entities and relations between two graphs.
- **Dual-extraction cross-check (`cross-check`)**: Runs LLM prose extraction and AST repository extraction, writing the agreement-gated graph and structured merge-bucket report.
- **Cross-model agreement (`cross-model`)**: Computes entity, relation, and sign agreement across two independent extractions (for example, two LLM backends) and writes the intersection graph plus conflict report.
- **Targeted sign re-prompting (`reprompt-signs`)**: Re-queries the LLM on `unknown`-sign relations that carry a grounded passage, updating signs only above `--min-confidence`.
- **Signed cycle enumeration (`cycle-report`)**: Enumerates feedback loops split by `within_step` and `across_step` lag with composed sign products (`+`, `-`, `0`, `±`, `unknown`).
- **Simulator-in-the-loop falsification (`falsify`)**: Evaluates mechanism edges against a user-supplied `SimulatorAdapter` (`module.path:ClassName`) under scoped observation contracts, bucketing edges into `agrees`, `flipped`, `no_response`, and `unknown`.
- **Falsifier-guided re-prompting (`falsifier-reprompt`)**: Re-examines `flipped` edges from a verified falsify report using a simulator-backed prior while keeping the original source passage as ground truth.
- **Ambiguity calibration (`ambiguity-benchmark`)**: Scores a graph against a gold benchmark of `decisive_positive`, `decisive_negative`, `ambiguous`, and `silent` cases (accuracy, overconfidence rate, decisive recall, silence recall, sign errors).

### Visualization: `ontograph view` vs `ontograph serve`

`ontograph` provides two distinct visualization interfaces:

1. **Standalone HTML Viewer (`ontograph view <graph.json>`)** (included in core, no Streamlit needed):
   - Generates a self-contained interactive **3D force-directed HTML viewer** (`3d-force-graph` / Three.js) by default.
   - Nodes are colored by entity type; edges are colored by sign (`+`/`-`/`±`) with animated directional particles. Includes a right-side encyclopedia panel with inline search, per-node descriptions, aliases, code anchors, and neighbor navigation.
   - Supports visual diff overlays against a baseline graph (`--base old.json`), community-coarsened rendering for large graphs (`--cluster auto|on|off`, `--cluster-threshold 5000`), and a legacy 2D Cytoscape.js viewer via `--legacy-2d`.

2. **Streamlit Dashboard (`ontograph serve [--port 8501] [--graph graph.json] [--schema base]`)** (requires `uv sync --extra dashboard`):
   - Runs a local Streamlit web application (`streamlit`, `streamlit-agraph`, `plotly`, `pandas`) with sidebar upload, heuristic document extraction, and five tabs:
     - **Graph Explorer**: Interactive 2D `streamlit-agraph` network with entity/relation filters and node detail panel.
     - **Entities**: Searchable, sortable entity table with type filters.
     - **Relations**: Filterable relation table.
     - **Analysis**: Cycle list, degree centrality ranking, connected components, cascade depth, and Plotly entity/relation distribution bar charts.
     - **Export**: Download buttons for JSON, Mermaid, JSON-LD, and GraphML plus Mermaid preview.

### Export Formats

| Format | Use Case | Command |
|--------|----------|---------|
| JSON | Portable, re-importable | Default output of `ingest` / `merge` |
| GraphML | Gephi, yEd, Cytoscape desktop | `ontograph export graph.json -f graphml` |
| Mermaid | Embed in Markdown/docs | `ontograph export graph.json -f mermaid` |
| JSON-LD | Linked data / semantic web | `ontograph export graph.json -f jsonld` |
| Canvas | Obsidian Canvas visual board | `ontograph export graph.json -f canvas` |

### Causal Graph Layer

Extract **causal claims** from documents, score their evidence quality, and simulate cascading consequences of shocks through transmission channels:

```bash
# Extract causal claims from a paper
uv run ontograph causal ingest paper.pdf --llm-backend anthropic -o causal_graph.json

# Or build manually
uv run ontograph causal add \
  --source "Oil Price" --target "Inflation" \
  --mechanism energy_cost_passthrough \
  --evidence-type institutional_mechanism \
  --direction positive --assertiveness strong

uv run ontograph causal add \
  --source "Inflation" --target "Policy Rate" \
  --mechanism mandate_response \
  --evidence-type institutional_mechanism \
  --direction positive --assertiveness definitional
```

- **Evidence taxonomy**: 18 macro-appropriate evidence types scored from `accounting_identity` (1.00) to `narrative` (0.15), including `institutional_mechanism`, `natural_experiment`, `historical_precedent`, and `market_implied`.
- **Confidence scoring**: Composite score from five dimensions (evidence quality 0.30, external validity 0.25, mechanism specificity 0.20, evidence diversity 0.15, claim assertiveness 0.10) with temporal precedence as a hard gate.
- **Cascade simulation**: Max-confidence priority traversal, direction sign algebra, regime-conditional edge gating, sign conflict detection, and time-stepped feedback mode.

### MCP Memory Bridge

Sync an extracted knowledge graph into an MCP memory JSONL file for conversational querying:

```bash
uv run ontograph mcp-sync graph.json --prefix thesis
```

---

## Architecture

```
ontograph/
  models.py               # Entity, Relation, KnowledgeGraph, Provenance, CodeAnchor, CitationAnchor
  schema.py               # YAML ontology loader with inheritance (`extends:`) + validation
  parsers/                # Markdown, HTML (BeautifulSoup), PDF (pdfplumber), plain text
  extractor.py            # Heuristic regex extraction
  ast_extractor.py        # Python AST symbol and CodeAnchor extraction
  llm_client.py           # Multi-backend LLM client (anthropic, openai, ollama, claude-code, mock)
  llm_extractor.py        # Two-pass schema-grounded + three-pass schema-free LLM extraction
  provenance.py           # Extraction provenance records (mode, schema/prompt hashes, backend/model)
  resolver.py             # 4-stage entity resolution (exact, normalized, alias, fuzzy) + fusion log
  merge.py                # Dual-extraction (LLM x AST) agreement merger and merge report
  graph.py                # NetworkX MultiDiGraph wrapper with centrality, cycles, cascade depth, subgraphs
  paths.py                # Canonical signed-path algebra (+, -, 0, ±, unknown)
  cycles.py               # Signed cycle enumeration split by lag bucket
  clustering.py           # Community coarsening for large graph visualization
  quality.py              # Discipline-v1 quality gate (coverage, groundedness, signedness, cycles, anchors)
  diff.py                 # Structured knowledge graph comparison helpers
  cross_model.py          # Cross-model agreement intersection and conflict reporting
  reprompt.py             # Targeted LLM sign re-prompting for unknown-sign passages
  falsify.py              # SimulatorAdapter protocol + scoped observation-contract falsifier
  falsifier_prior.py      # Simulator-prior re-prompting on flipped falsify edges
  benchmark_ambiguity.py  # Intentional-ambiguity calibration benchmark scorer
  causal_models.py        # CausalClaim, CausalGraph, evidence taxonomy
  causal_scoring.py       # Composite confidence scoring + temporal precedence gate
  causal_extractor.py     # LLM-powered causal claim extraction
  causal_engine.py        # Cascade simulation engine (priority traversal, feedback)
  export.py               # GraphML, Mermaid, JSON-LD, Obsidian Canvas, and induced-schema exporters
  mcp_bridge.py           # MCP memory JSONL export/import bridge
  dashboard/
    force3d.py            # Self-contained 3D force-graph HTML builder (`ontograph view`)
    cytoscape_viewer.html # Legacy 2D Cytoscape.js HTML template (`ontograph view --legacy-2d`)
    app.py                # Optional Streamlit 5-tab dashboard (`ontograph serve`)
  cli.py                  # Command-line entry point
schemas/
  economics.yaml          # 9 entity types, 14 relation types
  dabs.yaml               # extends economics: 13 entity types, 23 relation types
  biology.yaml            # 8 entity types, 11 relation types
  engineering.yaml        # 8 entity types, 9 relation types
  base.yaml               # 5 entity types, 5 relation types
vocab/
  canonical_entities.yaml # Reviewed canonical vocabulary and alias assertions
```

---

## Full CLI Reference

```
ontograph ingest <file_or_dir> [--schema base] [-o graph.json] [--llm]
                 [--llm-backend anthropic|openai|ollama|claude-code] [--llm-model MODEL]
                 [--schema-free] [--save-schema PATH] [--batch-out PATH] [--batch-in PATH]
                 [--ast-repo PATH] [--dual-extract] [--quality-report PATH]
ontograph merge <g1.json> <g2.json> ... [-o merged.json] [--threshold 0.85]
ontograph analyze <graph.json> [--cycles] [--centrality] [--cascade-depth] [--all]
ontograph export <graph.json> -f graphml|mermaid|jsonld|canvas [-o output]
ontograph extract <graph.json> --root <entity> [--depth 2] [-o subgraph.json]
ontograph view <graph.json> [-o viewer.html] [--no-open] [--legacy-2d]
               [--base old.json] [--cluster auto|on|off] [--cluster-threshold 5000]
ontograph serve [--port 8501] [--graph graph.json] [--schema base]
ontograph quality <graph.json> [--schema base] [--ast-repo PATH] [-o report.json]
                  [--allow-gate-failure] [--resolve-anchors]
                  [--anchor-root NAME=PATH ...] [--doc-root PATH ...]
ontograph ground --kg <graph.json> --ast-repo <repo> [--citation-bib PATH]
                 [--schema base] [--in-place | -o grounded.json]
ontograph diff --old <old.json> --new <new.json> --report <diff.md>
ontograph cross-check <file_or_dir> --ast-repo <repo> [--schema base]
                      [-o agreement.json] [--report merge_report.json]
                      [--llm-backend anthropic|openai|ollama|claude-code] [--llm-model MODEL]
ontograph cross-model <kg_a.json> <kg_b.json> [-o agreement.json] [--report report.json]
ontograph reprompt-signs <graph.json> [-o out.json] [--report report.json]
                         [--min-confidence 0.6]
                         [--llm-backend claude-code|anthropic|openai|ollama|mock] [--llm-model MODEL]
ontograph cycle-report <graph.json> [-o cycles.json] [--max-len 8] [--max-cycles 50]
ontograph falsify --kg <graph.json> --simulator <module.path:ClassName>
                  [--subset mechanism|all] [--report falsify.json]
ontograph falsifier-reprompt --kg <graph.json> --falsify-report <falsify.json>
                             [-o out.json] [--report report.json] [--min-confidence 0.6]
                             [--llm-backend claude-code|anthropic|openai|ollama|mock] [--llm-model MODEL]
ontograph ambiguity-benchmark --kg <graph.json> --gold <gold.json> [--report report.json]
ontograph causal ingest <file_or_dir> [--llm-backend anthropic|openai|ollama|claude-code]
                        [--llm-model MODEL] [-o causal_graph.json]
ontograph causal add --source <entity> --target <entity> --mechanism <name>
                     [--evidence-type narrative] [--direction positive|negative|ambiguous]
                     [--assertiveness definitional|strong|moderate|hedged]
                     [--note TEXT] [-o causal_graph.json]
ontograph mcp-sync <graph.json> [--prefix ontograph] [--overwrite]
```

---

## Install

```bash
git clone https://github.com/murzua7/ontograph.git
cd ontograph
uv sync                      # lightweight core (CLI, analysis, 3D viewer, exports)
uv sync --extra pdf          # + PDF parsing (pdfplumber)
uv sync --extra llm          # + Anthropic & OpenAI API clients
uv sync --extra dashboard    # + Streamlit dashboard (streamlit, streamlit-agraph, plotly, pandas)
uv sync --extra dev          # + pytest
uv sync --extra all          # everything
```

Requires Python 3.10+.

---

## License

MIT (see [LICENSE](LICENSE)).
