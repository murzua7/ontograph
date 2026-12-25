"""Phase B — Schema extensions for ontology-extraction-discipline-v1.

Tests written before implementation (TDD).

Covers:
- `extends:` BFS merge (child overrides parent; multi-level chains)
- Cycle detection in extends chain
- `validation:` block on OntologySchema
- `default_sign`, `default_lag`, `default_edge_class`, `default_form` on RelationTypeDef
- Backward compatibility: schemas without extends still load flat
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

FIXTURES = Path(__file__).parent / "fixtures"


# ── Existing schemas unchanged (regression) ──

class TestFlatSchemasStillWork:
    def test_base_still_loads(self):
        from ontograph.schema import load_schema
        s = load_schema("base")
        assert s.name == "base"
        assert "concept" in s.entity_types

    def test_economics_still_loads(self):
        from ontograph.schema import load_schema
        s = load_schema("economics")
        assert "agent" in s.entity_types
        assert "feeds_into" in s.relation_types

    def test_load_schema_no_extends_is_no_op(self):
        """A schema without `extends:` loads exactly as before."""
        from ontograph.schema import load_schema
        s = load_schema("base")
        # base.yaml has 5 entity types and 5 relation types
        assert len(s.entity_types) == 5
        assert len(s.relation_types) == 5


# ── New extends: behaviour ──

class TestExtendsMerge:
    def _write_yaml(self, tmp_path: Path, name: str, body: dict) -> Path:
        p = tmp_path / f"{name}.yaml"
        p.write_text(yaml.safe_dump(body))
        return p

    def test_single_extends_inherits_parent(self, tmp_path):
        from ontograph.schema import load_schema
        parent = self._write_yaml(tmp_path, "parent", {
            "name": "parent",
            "entity_types": {
                "foo": {"description": "parent-foo", "color": "#111111"},
            },
            "relation_types": {
                "rel_a": {"description": "parent rel"},
            },
        })
        child = self._write_yaml(tmp_path, "child", {
            "name": "child",
            "extends": str(parent),
            "entity_types": {
                "bar": {"description": "child-bar"},
            },
        })
        s = load_schema(str(child))
        assert "foo" in s.entity_types      # inherited
        assert "bar" in s.entity_types      # own
        assert "rel_a" in s.relation_types  # inherited
        assert s.name == "child"

    def test_child_overrides_parent_field(self, tmp_path):
        """Child's entity_type definition replaces parent's when names collide."""
        from ontograph.schema import load_schema
        parent = self._write_yaml(tmp_path, "parent", {
            "name": "parent",
            "entity_types": {"foo": {"description": "parent", "color": "#111111"}},
        })
        child = self._write_yaml(tmp_path, "child", {
            "name": "child",
            "extends": str(parent),
            "entity_types": {"foo": {"description": "child override", "color": "#222222"}},
        })
        s = load_schema(str(child))
        assert s.entity_types["foo"].description == "child override"
        assert s.entity_types["foo"].color == "#222222"

    def test_extends_chain_resolves(self, tmp_path):
        """A -> B -> C where A extends B and B extends C: loading A picks up C's types."""
        from ontograph.schema import load_schema
        grand = self._write_yaml(tmp_path, "grand", {
            "name": "grand",
            "entity_types": {"g_ent": {"description": "grand"}},
        })
        mid = self._write_yaml(tmp_path, "mid", {
            "name": "mid",
            "extends": str(grand),
            "entity_types": {"m_ent": {"description": "mid"}},
        })
        leaf = self._write_yaml(tmp_path, "leaf", {
            "name": "leaf",
            "extends": str(mid),
            "entity_types": {"l_ent": {"description": "leaf"}},
        })
        s = load_schema(str(leaf))
        assert "g_ent" in s.entity_types
        assert "m_ent" in s.entity_types
        assert "l_ent" in s.entity_types

    def test_extends_cycle_detected(self, tmp_path):
        """A -> B -> A must raise before attempting infinite recursion."""
        from ontograph.schema import load_schema
        a = tmp_path / "a.yaml"
        b = tmp_path / "b.yaml"
        a.write_text(yaml.safe_dump({
            "name": "a", "extends": str(b),
            "entity_types": {"x": {"description": "x"}},
        }))
        b.write_text(yaml.safe_dump({
            "name": "b", "extends": str(a),
            "entity_types": {"y": {"description": "y"}},
        }))
        with pytest.raises(ValueError, match="[Cc]ycle"):
            load_schema(str(a))

    def test_extends_preset_name_resolution(self, tmp_path):
        """`extends: economics` (bare name) resolves via SCHEMAS_DIR, like load_schema does."""
        from ontograph.schema import load_schema
        child = tmp_path / "child.yaml"
        child.write_text(yaml.safe_dump({
            "name": "child",
            "extends": "economics",
            "entity_types": {"my_custom": {"description": "custom"}},
        }))
        s = load_schema(str(child))
        assert "agent" in s.entity_types   # from economics
        assert "my_custom" in s.entity_types


# ── New validation block ──

class TestValidationBlock:
    def test_default_empty_validation(self):
        from ontograph.schema import load_schema
        s = load_schema("base")
        assert hasattr(s, "validation")
        assert s.validation == {}

    def test_validation_loads_from_yaml(self, tmp_path):
        from ontograph.schema import load_schema
        p = tmp_path / "v.yaml"
        p.write_text(yaml.safe_dump({
            "name": "v",
            "validation": {
                "require_grounding_for": ["mechanism", "parameter"],
                "allow_abstract": ["theory"],
                "cycle_policy": {"within_step": "forbid", "across_step": "allow"},
            },
            "entity_types": {"mechanism": {"description": "m"}},
        }))
        s = load_schema(str(p))
        assert s.validation["require_grounding_for"] == ["mechanism", "parameter"]
        assert s.validation["allow_abstract"] == ["theory"]
        assert s.validation["cycle_policy"]["across_step"] == "allow"

    def test_validation_inherits_via_extends(self, tmp_path):
        from ontograph.schema import load_schema
        parent = tmp_path / "p.yaml"
        parent.write_text(yaml.safe_dump({
            "name": "p",
            "validation": {"require_grounding_for": ["mechanism"]},
        }))
        child = tmp_path / "c.yaml"
        child.write_text(yaml.safe_dump({
            "name": "c",
            "extends": str(parent),
            "validation": {"allow_abstract": ["theory"]},
        }))
        s = load_schema(str(child))
        # Both parent and child keys present; child does not blow away parent unless same key.
        assert s.validation["require_grounding_for"] == ["mechanism"]
        assert s.validation["allow_abstract"] == ["theory"]


# ── New default_* on RelationTypeDef ──

class TestRelationTypeDefaults:
    def test_defaults_are_unknown_when_absent(self):
        from ontograph.schema import load_schema
        s = load_schema("economics")
        r = s.relation_types["feeds_into"]
        assert r.default_sign == "unknown"
        assert r.default_lag == "unknown"
        assert r.default_form == "unknown"
        assert r.default_edge_class == "mechanism"

    def test_defaults_loaded_from_yaml(self, tmp_path):
        from ontograph.schema import load_schema
        p = tmp_path / "r.yaml"
        p.write_text(yaml.safe_dump({
            "name": "r",
            "relation_types": {
                "dampens": {
                    "description": "d",
                    "default_sign": "-",
                    "default_lag": "within_step",
                    "default_form": "monotone",
                    "default_edge_class": "mechanism",
                },
                "equals": {
                    "description": "identity",
                    "default_edge_class": "identity",
                    "default_form": "identity",
                    "default_sign": "+",
                    "default_lag": "within_step",
                },
            },
        }))
        s = load_schema(str(p))
        d = s.relation_types["dampens"]
        assert d.default_sign == "-"
        assert d.default_lag == "within_step"
        assert d.default_form == "monotone"
        eq = s.relation_types["equals"]
        assert eq.default_edge_class == "identity"
        assert eq.default_form == "identity"


# ── Parameter provenance: non-provider bases must be expressible ──

class TestParameterProvenance:
    """A parameter can be grounded on something that is not a data provider.

    Before `evidence_basis`, `sourced_from` ranged only over `data_source`, a named
    empirical data provider, so a parameter that was assumed, set by model design, or
    fitted to an aggregate target could carry no provenance edge at all and read as one
    with no provenance. Sorting the 22 rows of Mahmood et al. 2026 Extended Data Table 1
    found 4 with no home at any level and 6 more with a status but no valid target.

    Extraction is schema-driven (`llm_extractor.py` builds its prompt from these
    definitions), so a vocabulary absent here is one the extractor can never emit. That
    is what makes these assertions behavioural rather than cosmetic.
    """

    def test_evidence_basis_type_exists_with_non_provider_bases(self):
        from ontograph.schema import load_schema
        dabs = load_schema("dabs")
        assert "evidence_basis" in dabs.entity_types
        subs = dabs.entity_types["evidence_basis"].subtypes
        for st in ("direct_measurement", "literature_estimate", "field_estimate",
                   "calibration", "model_design", "assumed"):
            assert st in subs, f"evidence_basis.subtypes missing '{st}'"

    def test_parameter_carries_effective_subtype(self):
        from ontograph.schema import load_schema
        dabs = load_schema("dabs")
        assert "effective" in dabs.entity_types["parameter"].subtypes

    def test_sourced_from_accepts_both_provider_and_basis(self):
        """The widening must not cost the original range."""
        from ontograph.schema import load_schema
        dabs = load_schema("dabs")
        assert dabs.validate_relation("parameter", "sourced_from", "data_source")
        assert dabs.validate_relation("parameter", "sourced_from", "evidence_basis")
        assert dabs.validate_relation("state_variable", "sourced_from", "evidence_basis")

    def test_sourced_from_still_rejects_an_out_of_range_target(self):
        """Widening is not the same as removing the constraint."""
        from ontograph.schema import load_schema
        dabs = load_schema("dabs")
        assert not dabs.validate_relation("parameter", "sourced_from", "mechanism")
        assert not dabs.validate_relation("mechanism", "sourced_from", "evidence_basis")

    def test_evidence_basis_reaches_the_extraction_prompt(self):
        """Schema-driven extraction: absent from the prompt means never emitted."""
        from ontograph.schema import load_schema
        from ontograph.llm_extractor import _format_entity_types, _format_relation_types
        dabs = load_schema("dabs")
        entities = _format_entity_types(dabs)
        assert "evidence_basis" in entities
        assert "assumed" in entities and "model_design" in entities
        assert "effective" in entities
        assert "evidence_basis" in _format_relation_types(dabs)


# ── DABS schema equivalence: extends-based vs self-contained ──

class TestDabsExtendsEquivalence:
    """After the dabs.yaml refactor to `extends: economics`, the loaded schema
    must contain every entity type and relation type the old self-contained file had.

    This is a characterization test (Feathers): it pins behaviour before further change."""

    def test_dabs_inherits_economics_types(self):
        from ontograph.schema import load_schema
        dabs = load_schema("dabs")
        economics = load_schema("economics")
        for ename in economics.entity_types:
            assert ename in dabs.entity_types, f"dabs lost economics entity '{ename}'"
        for rname in economics.relation_types:
            assert rname in dabs.relation_types, f"dabs lost economics relation '{rname}'"

    def test_dabs_keeps_its_own_additions(self):
        from ontograph.schema import load_schema
        dabs = load_schema("dabs")
        # DABS-specific entity additions (see dabs.yaml §entity_types DABS-specific additions)
        for name in ("data_source", "bug_fix", "phase"):
            assert name in dabs.entity_types
        # DABS-specific relation additions
        for name in ("relaxes", "asserts", "implements_as", "supersedes",
                     "applied_during", "executes_after", "sourced_from",
                     "embeds", "distils_into"):
            assert name in dabs.relation_types

    def test_dabs_child_override_preserved(self):
        """DABS extends economics's `mechanism` with extra subtypes (phase, learned_operator, …).
        After extends-merge, dabs.entity_types['mechanism'].subtypes must include them."""
        from ontograph.schema import load_schema
        dabs = load_schema("dabs")
        mech = dabs.entity_types["mechanism"]
        for st in ("phase", "learned_operator", "smooth_operator",
                   "optimizer", "training_regime", "accounting_operator"):
            assert st in mech.subtypes, f"dabs mechanism.subtypes missing '{st}'"


# ── Phase C enablement: extraction_hints preserves arbitrary keys ──

class TestExtractionHintsPreservation:
    """Loader must not whitelist `extraction_hints` sub-keys.

    Phase C (AST extractor) puts its pattern grammar under `extraction_hints.ast_patterns`
    as a list of dicts. A 2-key whitelist (entity_signals, relation_signals) would drop it
    silently — exactly the failure mode `feedback_spec_architectural_claims_verified_against_code`
    warns against."""

    def test_ast_patterns_key_preserved(self, tmp_path):
        from ontograph.schema import load_schema
        p = tmp_path / "hinted.yaml"
        p.write_text(yaml.safe_dump({
            "name": "hinted",
            "entity_types": {"phase": {"description": "p"}},
            "extraction_hints": {
                "ast_patterns": [
                    {"pattern": "def _phase_*", "entity_type": "phase"},
                    {"pattern": "class * (nn.Module)", "entity_type": "learned_operator"},
                ],
            },
        }))
        s = load_schema(str(p))
        assert "ast_patterns" in s.extraction_hints
        patterns = s.extraction_hints["ast_patterns"]
        assert len(patterns) == 2
        assert patterns[0]["pattern"] == "def _phase_*"
        assert patterns[0]["entity_type"] == "phase"
        assert patterns[1]["pattern"] == "class * (nn.Module)"

    def test_canonical_hint_keys_default_to_empty_list(self, tmp_path):
        """Even when a schema only declares `ast_patterns`, the canonical keys
        `entity_signals` and `relation_signals` exist as empty lists so callers
        can index them without guarding."""
        from ontograph.schema import load_schema
        p = tmp_path / "only_ast.yaml"
        p.write_text(yaml.safe_dump({
            "name": "only_ast",
            "extraction_hints": {
                "ast_patterns": [{"pattern": "def foo", "entity_type": "mechanism"}],
            },
        }))
        s = load_schema(str(p))
        assert s.extraction_hints["entity_signals"] == []
        assert s.extraction_hints["relation_signals"] == []
        assert s.extraction_hints["ast_patterns"][0]["entity_type"] == "mechanism"

    def test_arbitrary_hint_keys_preserved(self, tmp_path):
        """Future hint kinds (e.g. `llm_prompts`, `regex_patterns`) pass through untouched."""
        from ontograph.schema import load_schema
        p = tmp_path / "custom.yaml"
        p.write_text(yaml.safe_dump({
            "name": "custom",
            "extraction_hints": {
                "entity_signals": ["phase N:"],
                "custom_kind": ["alpha", "beta"],
            },
        }))
        s = load_schema(str(p))
        assert s.extraction_hints["entity_signals"] == ["phase N:"]
        assert s.extraction_hints["custom_kind"] == ["alpha", "beta"]


# ── 2026-09-06: supply-chain shock subtype and identifying restrictions ──
#
# Added from the deep read of Bai, Fernandez-Villaverde, Li and Zanetti 2025
# (knowledge-vault wiki/literature/bai-2025-global-supply-chain-disruptions).
# The paper separates a supply-chain shock from a capacity shock by the
# opposite signs of spare capacity and tightness, and it names two bases for
# an identifying restriction: derived from a model, or from institutional
# timing. The schemas carried neither distinction before this date.

class TestSupplyChainAndIdentifyingRestriction:
    def test_economics_shock_has_supply_chain_subtype(self):
        from ontograph.schema import load_schema
        s = load_schema("economics")
        assert "supply_chain" in s.entity_types["shock"].subtypes
        # The pre-existing subtypes survive; the addition is additive.
        for old in ("demand", "supply", "financial", "policy", "geopolitical"):
            assert old in s.entity_types["shock"].subtypes

    def test_economics_constraint_has_identifying_restriction(self):
        from ontograph.schema import load_schema
        s = load_schema("economics")
        assert "identifying_restriction" in s.entity_types["constraint"].subtypes

    def test_dabs_constraint_override_carries_identifying_restriction(self):
        """dabs.yaml overrides `constraint` wholesale (no deep merge of
        subtypes), so the subtype must be present there as well or the DABS
        schema silently loses it."""
        from ontograph.schema import load_schema
        s = load_schema("dabs")
        assert "identifying_restriction" in s.entity_types["constraint"].subtypes
        assert "assertion" in s.entity_types["constraint"].subtypes

    def test_dabs_evidence_basis_carries_both_restriction_bases(self):
        from ontograph.schema import load_schema
        s = load_schema("dabs")
        bases = s.entity_types["evidence_basis"].subtypes
        assert "theory_derived" in bases
        assert "institutional_timing" in bases

    def test_dabs_inherits_supply_chain_shock(self):
        """dabs.yaml does not override `shock`, so the subtype must arrive by
        inheritance from economics.yaml."""
        from ontograph.schema import load_schema
        s = load_schema("dabs")
        assert "supply_chain" in s.entity_types["shock"].subtypes

    def test_simulator_channel_names_against_shock_subtypes(self):
        """The simulator's six shock channels (dabs/shocks/vector_shock.py in
        DiffMABM, copied here so this suite stays free of that dependency)
        against the ontology's shock subtypes. `external` and `systemic` have
        no counterpart, and the test pins that gap as a known fact rather
        than letting it drift: if someone adds a counterpart, update the
        expected set here on purpose."""
        from ontograph.schema import load_schema
        s = load_schema("economics")
        subtypes = set(s.entity_types["shock"].subtypes)
        channels = ("monetary", "demand", "supply", "financial", "external", "systemic")
        mapping = {"monetary": "policy", "demand": "demand", "supply": "supply",
                   "financial": "financial"}
        for ch, target in mapping.items():
            assert target in subtypes, (ch, target)
        without = {ch for ch in channels if ch not in mapping}
        assert without == {"external", "systemic"}

    def test_identifying_restriction_implements_identification_strategy(self):
        """Reconciliation of 2026-09-06: a restriction (constraint subtype)
        implements a strategy (its own entity type); it is never the source
        of `identifies`, which stays with the strategy."""
        from ontograph.schema import load_schema
        s = load_schema("economics")
        assert "identification_strategy" in s.entity_types
        impl = s.relation_types["implements"]
        assert "constraint" in impl.domain
        assert "identification_strategy" in impl.range
        ident = s.relation_types["identifies"]
        assert "constraint" not in ident.domain


class TestSchemaIntegrityAndResolution:
    def test_validate_relation_checks_entity_types_even_with_open_domain_range(self):
        from ontograph.schema import load_schema

        s = load_schema("economics")
        assert s.validate_relation("agent", "causes", "state_variable")
        assert not s.validate_relation("nonexistent_type", "causes", "state_variable")
        assert not s.validate_relation("agent", "causes", "nonexistent_type")

    def test_relative_extends_resolves_against_parent_dir(self, tmp_path):
        from ontograph.schema import load_schema

        sub = tmp_path / "nested"
        sub.mkdir()
        (sub / "base_local.yaml").write_text(
            yaml.safe_dump({"name": "base_local", "entity_types": {"alpha": {"description": "a"}}}),
            encoding="utf-8",
        )
        child = sub / "child_local.yaml"
        child.write_text(
            yaml.safe_dump({
                "name": "child_local",
                "extends": "base_local.yaml",
                "entity_types": {"beta": {"description": "b"}},
            }),
            encoding="utf-8",
        )
        s = load_schema(str(child))
        assert {"alpha", "beta"} <= set(s.entity_types)

    def test_directory_path_rejected_by_load_schema(self, tmp_path):
        from ontograph.schema import load_schema

        with pytest.raises(FileNotFoundError):
            load_schema(str(tmp_path))

    def test_builtin_schemas_have_valid_declarations(self):
        from typing import get_args
        from ontograph.models import EdgeClass
        from ontograph.schema import load_schema

        valid_edge_classes = set(get_args(EdgeClass))
        for name in ("base", "economics", "dabs"):
            s = load_schema(name)
            etypes = set(s.entity_types)
            for rname, rdef in s.relation_types.items():
                assert set(rdef.domain) <= etypes, f"{name}.{rname}.domain invalid: {rdef.domain}"
                assert set(rdef.range) <= etypes, f"{name}.{rname}.range invalid: {rdef.range}"
                assert rdef.default_edge_class in valid_edge_classes, (
                    f"{name}.{rname}.default_edge_class invalid: {rdef.default_edge_class}"
                )
            for key in ("require_grounding_for", "allow_abstract"):
                vals = s.validation.get(key) or []
                assert set(vals) <= etypes, f"{name}.validation.{key} invalid: {vals}"
