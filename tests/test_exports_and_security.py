"""Regression tests for export formats, viewer security/clustering, causal engine, CLI, and MCP."""

from __future__ import annotations

import json
import re
from argparse import Namespace
from pathlib import Path

import networkx as nx
import pytest

from ontograph.graph import OntologyGraph
from ontograph.models import Entity, KnowledgeGraph, Relation


# ── Export: GraphML, JSON-LD, Mermaid ─────────────────────────────────


class TestExportGraphML:
    def test_graphml_roundtrip_with_lists_and_relation_object(self, tmp_path):
        from ontograph.export import export_graphml

        g = OntologyGraph()
        g.add_entity(Entity(
            name="Central Bank",
            entity_type="agent",
            observations=["Sets policy rate", "Manages liquidity"],
            aliases=["CB", "Monetary Authority"],
        ))
        g.add_entity(Entity(
            name="Inflation",
            entity_type="state_variable",
            observations=["CPI YoY"],
            aliases=[],
        ))
        g.add_relation(Relation(
            source="Central Bank",
            target="Inflation",
            relation_type="dampens",
            weight=0.85,
            sign="-",
            lag="across_step",
            form="nonlinear",
            edge_class="mechanism",
            confidence=0.92,
        ))

        out = tmp_path / "graph.graphml"
        export_graphml(g, out)
        assert out.exists()

        loaded = nx.read_graphml(str(out))
        assert set(loaded.nodes()) == {"Central Bank", "Inflation"}
        cb_data = loaded.nodes["Central Bank"]
        assert cb_data["entity_type"] == "agent"
        assert json.loads(cb_data["observations"]) == ["Sets policy rate", "Manages liquidity"]
        assert json.loads(cb_data["aliases"]) == ["CB", "Monetary Authority"]

        edges = list(loaded.edges(data=True))
        assert len(edges) == 1
        u, v, edata = edges[0]
        assert (u, v) == ("Central Bank", "Inflation")
        assert "_relation" not in edata
        assert edata["sign"] == "-"
        assert edata["lag"] == "across_step"
        assert edata["form"] == "nonlinear"
        assert edata["edge_class"] == "mechanism"
        assert float(edata["confidence"]) == pytest.approx(0.92)


class TestExportJsonLD:
    def test_jsonld_has_vocab_and_linked_triples(self):
        from ontograph.export import export_jsonld

        g = OntologyGraph()
        g.add_entity(Entity(name="Firm", entity_type="agent", observations=["Hires labour"]))
        g.add_entity(Entity(name="Wages", entity_type="state_variable"))
        g.add_relation(Relation(
            source="Firm",
            target="Wages",
            relation_type="sets",
            sign="+",
            lag="within_step",
            edge_class="mechanism",
        ))

        doc = json.loads(export_jsonld(g))
        ctx = doc["@context"]
        assert ctx["@vocab"] == "https://ontograph.dev/vocab#"
        assert "entities" in ctx
        assert "relations" in ctx
        assert "observations" in ctx
        assert doc["@type"] == "ontograph:KnowledgeGraph"
        assert len(doc["entities"]) == 2
        assert len(doc["relations"]) == 1

        entity_ids = {e["name"]: e["@id"] for e in doc["entities"]}
        rel = doc["relations"][0]
        assert rel["@type"] == "ontograph:Relation"
        assert rel["source"] == entity_ids["Firm"]
        assert rel["target"] == entity_ids["Wages"]
        assert rel["sign"] == "+"


class TestExportMermaid:
    def test_mermaid_sanitizes_reserved_ids_collisions_and_labels(self):
        from ontograph.export import export_mermaid

        g = OntologyGraph()
        for name in ("end", "A-B", "A B", "Rate (real)", 'Firm "Alpha"', "10y Yield"):
            g.add_entity(Entity(name=name, entity_type="concept"))
        g.add_relation(Relation(source="end", target="A-B", relation_type="causes|affects"))
        g.add_relation(Relation(source="A B", target="Rate (real)", relation_type="feeds_into"))

        mmd = export_mermaid(g)
        lines = mmd.splitlines()
        assert lines[0] == "graph LR"

        node_lines = [ln.strip() for ln in lines[1:] if '["' in ln]
        ids = [ln.split("[", 1)[0] for ln in node_lines]
        # No raw reserved keyword "end", no spaces/hyphens/parens, all unique
        assert "end" not in ids
        assert len(ids) == len(set(ids)) == 6
        for nid in ids:
            assert re.fullmatch(r"[A-Za-z_][0-9A-Za-z_]*", nid), f"unsafe Mermaid ID: {nid!r}"

        # Quotes inside labels are escaped
        assert '&quot;Alpha&quot;' in mmd

        # Pipe inside edge label is escaped so -->|...| is not broken
        edge_lines = [ln.strip() for ln in lines[1:] if "-->|" in ln]
        assert len(edge_lines) == 2
        for eln in edge_lines:
            between_pipes = eln.split("-->|", 1)[1]
            assert between_pipes.count("|") == 1, f"unescaped pipe in edge: {eln}"


# ── Viewer Security, XSS Escaping & Clustered Mode ────────────────────


class TestViewerSecurityAndClustering:
    def test_force3d_escapes_script_breakout_and_title_xss(self, tmp_path):
        from ontograph.dashboard.force3d import build_3d_html

        evil = '</script><img src=x onerror="alert(1)">`$'
        kg = {
            "entities": {
                evil: {
                    "entity_type": "<b>type</b>",
                    "observations": [f"obs {evil}\u2028\u2029"],
                },
                "SafeNode": {"entity_type": "variable"},
            },
            "relations": [
                {
                    "source": evil,
                    "target": "SafeNode",
                    "relation_type": "<a>rel</a>",
                    "sign": "+",
                    "lag": "within_step",
                    "edge_class": "mechanism",
                    "provenance": [{"passage": f"quote {evil}"}],
                }
            ],
        }
        kg_path = tmp_path / 'evil"<svg onload=alert(1)>`$.json'
        out_path = tmp_path / "viewer.html"
        kg_path.write_text(json.dumps(kg), encoding="utf-8")

        build_3d_html(kg_path, out_path)
        html = out_path.read_text(encoding="utf-8")

        # Title is HTML-escaped in <title> and <h3>, and no unescaped </script> inside DATA
        assert "<title>evil&quot;&lt;svg onload=alert(1)&gt;`$" in html
        assert "<h3>evil&quot;&lt;svg onload=alert(1)&gt;`$</h3>" in html

        marker = "const DATA = "
        data_start = html.index(marker) + len(marker)
        data_end = html.index(";\nconst TITLE_PREFIX = ", data_start)
        raw_data_js = html[data_start:data_end]
        assert "</script>" not in raw_data_js.lower()
        assert "\u2028" not in raw_data_js
        assert "\u2029" not in raw_data_js
        # Still 100% valid JSON that decodes back to the exact original payload
        parsed = json.loads(raw_data_js)
        assert evil in parsed["src_entities"]

        # Unescaped DOM sinks now wrap fields in escapeHtml(...)
        assert "escapeHtml(n.id)" in html
        assert "escapeHtml(n.type)" in html
        assert "escapeHtml(l.rel)" in html
        assert "escapeHtml(c.lag)" in html

    def test_force3d_clustered_mode_includes_cluster_type_checkbox_and_guards(self, tmp_path):
        from ontograph.dashboard.force3d import build_3d_html

        kg = KnowledgeGraph()
        for i in range(6):
            kg.add_entity(Entity(name=f"L{i}", entity_type="variable"))
            kg.add_entity(Entity(name=f"R{i}", entity_type="variable"))
        for i in range(6):
            for j in range(6):
                if i != j:
                    kg.add_relation(Relation(source=f"L{i}", target=f"L{j}", relation_type="r", sign="+"))
                    kg.add_relation(Relation(source=f"R{i}", target=f"R{j}", relation_type="r", sign="+"))
        kg.add_relation(Relation(source="L0", target="R0", relation_type="bridge", sign="+"))

        kg_path = tmp_path / "kg.json"
        out_path = tmp_path / "clustered.html"
        kg_path.write_text(kg.to_json(), encoding="utf-8")

        build_3d_html(kg_path, out_path, cluster_mode=True)
        html = out_path.read_text(encoding="utf-8")

        # Cluster type toggle must be present so toggling checkboxes never wipes supernodes
        assert 'class="tgType" data-val="cluster" checked' in html
        # Cycle explorer & visibleSlice guarded for clustered mode
        assert "if (DATA.clustered)" in html
        assert "if (ORIG.clustered)" in html

        marker = "const DATA = "
        s = html.index(marker) + len(marker)
        e = html.index(";\nconst TITLE_PREFIX = ", s)
        payload = json.loads(html[s:e])
        assert payload["clustered"] is True
        assert payload["cycles"] == []

    def test_force3d_compute_sign_product_is_commutative(self, tmp_path):
        from ontograph.dashboard.force3d import build_3d_html

        kg_path = tmp_path / "tiny.json"
        out_path = tmp_path / "tiny.html"
        kg_path.write_text(json.dumps({"entities": {"a": {"entity_type": "v"}}, "relations": []}), encoding="utf-8")
        build_3d_html(kg_path, out_path)
        html = out_path.read_text(encoding="utf-8")
        # Check whitelist + deferred zero check for commutativity (["0", "unknown"] -> "unknown")
        assert "s !== '+' && s !== '-' && s !== '0' && s !== '±'" in html
        assert "let hasZero = false;" in html
        assert "if (hasZero) return '0';" in html

    def test_legacy_2d_view_escapes_script_breakout_and_template_fixes(self, tmp_path):
        from ontograph.cli import cmd_view

        kg_path = tmp_path / "kg.json"
        out_path = tmp_path / "legacy.html"
        kg_path.write_text(
            json.dumps({
                "entities": {"</script><script>alert(1)</script>": {"entity_type": "agent"}},
                "relations": [],
            }),
            encoding="utf-8",
        )
        args = Namespace(input=str(kg_path), output=str(out_path), no_open=True, legacy_2d=True)
        cmd_view(args)

        html = out_path.read_text(encoding="utf-8")
        m = re.search(r'<script id="graph-data" type="application/json">(.*?)</script>', html, re.DOTALL)
        assert m is not None
        embedded = m.group(1)
        assert "</script>" not in embedded.lower()
        assert "</script><script>alert(1)</script>" in json.loads(embedded)["entities"]

        # Template fixes: 'cose' layout, path.length - 1 hops, escapeSelector, escaped error stack
        assert "'cose': {" in html
        assert "Math.max(0, path.length - 1)" in html
        assert "function escapeSelector(" in html
        assert "escapeHtml(err &&" in html


# ── Causal Engine Fixes ───────────────────────────────────────────────


class TestCausalEngineFixes:
    def test_time_lag_max_does_not_double_exponentially(self):
        from ontograph.causal_engine import parse_time_duration, run_cascade
        from ontograph.causal_models import CausalClaim, CausalGraph, CausalMechanism, Shock

        cg = CausalGraph()
        # 4 hops: hop 1 has lag 1 month, hops 2-4 have time_lag_min="1 month", time_lag_max=None
        edges = [("A", "B", "1 month", "1 month"),
                 ("B", "C", "1 month", None),
                 ("C", "D", "1 month", None),
                 ("D", "E", "1 month", None)]
        for src, tgt, lmin, lmax in edges:
            cg.add_claim(CausalClaim(
                id=f"{src}_{tgt}",
                source=src,
                target=tgt,
                confidence=0.95,
                mechanisms=[CausalMechanism(
                    name="hop",
                    description="hop",
                    direction="positive",
                    time_lag_min=lmin,
                    time_lag_max=lmax,
                )],
            ))

        effects = run_cascade(cg, Shock(entity="A", shock_type="t", description="t", direction="positive"))
        # Must be 4 months (120 days), NOT 8 months (2^3) or 16 months!
        assert parse_time_duration(effects["E"].time_horizon_max) == pytest.approx(120.0)

    def test_propagate_direction_whitelists_signs(self):
        from ontograph.causal_engine import propagate_direction

        assert propagate_direction("positive", "positive") == "positive"
        assert propagate_direction("negative", "negative") == "positive"
        assert propagate_direction("positive", "negative") == "negative"
        assert propagate_direction("negative", "positive") == "negative"
        assert propagate_direction("conflicted", "conflicted") == "conflicted"
        assert propagate_direction("conflicted", "positive") == "conflicted"
        assert propagate_direction("positive", "conflicted") == "conflicted"
        assert propagate_direction("positive", "invalid_token") == "ambiguous"
        assert propagate_direction("invalid_a", "invalid_b") == "ambiguous"

    def test_feedback_does_not_inflate_confidence_or_reshock_acyclic_root(self):
        from ontograph.causal_engine import run_cascade_with_feedback
        from ontograph.causal_models import CausalClaim, CausalGraph, CausalMechanism, Shock

        cg = CausalGraph()
        cg.add_claim(CausalClaim(
            id="ab", source="A", target="B", confidence=0.50,
            mechanisms=[CausalMechanism(name="m1", description="m1", direction="positive")],
        ))
        cg.add_claim(CausalClaim(
            id="bc", source="B", target="C", confidence=0.62,
            mechanisms=[CausalMechanism(name="m2", description="m2", direction="positive")],
        ))

        shock = Shock(entity="A", shock_type="t", description="t", direction="positive")
        iterations = run_cascade_with_feedback(cg, shock, n_iterations=3, min_confidence=0.15, feedback_decay=0.7)

        assert iterations[0]["B"].confidence == pytest.approx(0.50)
        assert iterations[0]["C"].confidence == pytest.approx(0.31)
        if len(iterations) > 1:
            # Must NEVER re-shock acyclic root A or inflate C from 0.31 -> 0.70
            assert "A" not in iterations[1]
            for eff in iterations[1].values():
                assert eff.confidence < 0.31

    def test_feedback_propagates_real_cycle_with_decay(self):
        from ontograph.causal_engine import run_cascade_with_feedback
        from ontograph.causal_models import CausalClaim, CausalGraph, CausalMechanism, Shock

        cg = CausalGraph()
        cg.add_claim(CausalClaim(
            id="ab", source="A", target="B", confidence=0.80,
            mechanisms=[CausalMechanism(name="m1", description="m1", direction="positive")],
        ))
        cg.add_claim(CausalClaim(
            id="ba", source="B", target="A", confidence=0.80,
            mechanisms=[CausalMechanism(name="m2", description="m2", direction="positive")],
        ))

        shock = Shock(entity="A", shock_type="t", description="t", direction="positive")
        iterations = run_cascade_with_feedback(cg, shock, n_iterations=3, min_confidence=0.15, feedback_decay=0.7)
        assert len(iterations) >= 2
        # A is reached in iteration 1 through the real cycle B -> A with 0.80 * 0.7 * 0.80 = 0.448
        assert "A" in iterations[1]
        assert iterations[1]["A"].confidence == pytest.approx(0.80 * 0.7 * 0.80, abs=1e-4)

    def test_in_range_parses_negative_bounds(self):
        from ontograph.causal_engine import _evaluate_condition
        from ontograph.causal_models import CausalCondition

        cond_neg = CausalCondition(variable="gdp", operator="in_range", threshold="-5--1")
        assert _evaluate_condition(cond_neg, {"gdp": "-3.0"}) is True
        assert _evaluate_condition(cond_neg, {"gdp": "-6.0"}) is False
        assert _evaluate_condition(cond_neg, {"gdp": "0.5"}) is False

        cond_span = CausalCondition(variable="rate", operator="in_range", threshold="-2.5% - 4.5%")
        assert _evaluate_condition(cond_span, {"rate": "-1.0%"}) is True
        assert _evaluate_condition(cond_span, {"rate": "5.0%"}) is False

    def test_max_expansions_caps_dense_graph(self):
        from ontograph.causal_engine import run_cascade
        from ontograph.causal_models import CausalClaim, CausalGraph, CausalMechanism, Shock

        cg = CausalGraph()
        nodes = [f"N{i}" for i in range(8)]
        for u in nodes:
            for v in nodes:
                if u != v:
                    cg.add_claim(CausalClaim(
                        id=f"{u}_{v}", source=u, target=v, confidence=0.95,
                        mechanisms=[CausalMechanism(name="m", description="m", direction="positive")],
                    ))
        effects = run_cascade(
            cg,
            Shock(entity="N0", shock_type="t", description="t", direction="positive"),
            max_depth=6,
            max_expansions=50,
        )
        assert sum(e.n_incoming_channels for e in effects.values()) <= 50


# ── MCP Bridge, CLI & Dashboard App Fixes ─────────────────────────────


class TestMcpCliAndAppFixes:
    def test_mcp_bridge_creates_parent_dirs_and_respects_env(self, tmp_path, monkeypatch):
        from ontograph.mcp_bridge import export_to_mcp, import_from_mcp

        nested = tmp_path / "deep" / "nested" / "memory.jsonl"
        monkeypatch.setenv("MEMORY_FILE_PATH", str(nested))

        g = OntologyGraph()
        g.add_entity(Entity(name="Bank", entity_type="agent"))
        n = export_to_mcp(g, prefix="test")
        assert n == 1
        assert nested.exists()

        kg = import_from_mcp(prefix="test")
        assert "Bank" in kg.entities

    def test_cli_export_json_and_error_exit_codes(self, tmp_path):
        from ontograph.cli import cmd_export, cmd_extract

        kg = KnowledgeGraph()
        kg.add_entity(Entity(name="A", entity_type="agent"))
        inp = tmp_path / "in.json"
        inp.write_text(kg.to_json(), encoding="utf-8")

        out_json = tmp_path / "out.json"
        rc = cmd_export(Namespace(input=str(inp), format="json", output=str(out_json)))
        assert rc == 0
        assert "A" in json.loads(out_json.read_text(encoding="utf-8"))["entities"]

        rc_bad = cmd_export(Namespace(input=str(inp), format="bogus", output=str(tmp_path / "x")))
        assert rc_bad == 1

        rc_missing = cmd_extract(Namespace(input=str(inp), root="NoSuchNode", depth=1, output=str(tmp_path / "sub.json")))
        assert rc_missing == 1

    def test_cli_diff_reports_relation_sign_changes(self, tmp_path):
        from ontograph.cli import cmd_diff

        old_kg = KnowledgeGraph()
        old_kg.add_entity(Entity(name="Rate", entity_type="variable"))
        old_kg.add_entity(Entity(name="CPI", entity_type="variable"))
        old_kg.add_relation(Relation(source="Rate", target="CPI", relation_type="affects", sign="+"))

        new_kg = KnowledgeGraph()
        new_kg.add_entity(Entity(name="Rate", entity_type="variable"))
        new_kg.add_entity(Entity(name="CPI", entity_type="variable"))
        new_kg.add_relation(Relation(source="Rate", target="CPI", relation_type="affects", sign="-"))

        old_p = tmp_path / "old.json"
        new_p = tmp_path / "new.json"
        rep_p = tmp_path / "diff.md"
        old_p.write_text(old_kg.to_json(), encoding="utf-8")
        new_p.write_text(new_kg.to_json(), encoding="utf-8")

        rc = cmd_diff(Namespace(old=str(old_p), new=str(new_p), report=str(rep_p)))
        assert rc == 0
        md = rep_p.read_text(encoding="utf-8")
        assert "changed:" in md
        assert "sign: + → -" in md

    def test_app_has_clean_main_guard_and_regex_false(self):
        app_src = (Path(__file__).resolve().parent.parent / "ontograph" / "dashboard" / "app.py").read_text(
            encoding="utf-8"
        )
        assert "else:\n    main()" not in app_src
        assert "regex=False" in app_src
        assert "tmp_path.unlink(missing_ok=True)" in app_src
