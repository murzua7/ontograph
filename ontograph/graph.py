"""NetworkX-backed ontology graph with analysis methods."""

from __future__ import annotations

from typing import Any

import networkx as nx

from ontograph.models import Entity, Relation, KnowledgeGraph
from ontograph.schema import OntologySchema


class OntologyGraph:
    """Interactive ontology graph backed by NetworkX."""

    def __init__(self, schema: OntologySchema | None = None):
        # MultiDiGraph: same (source, target) pair may carry several typed
        # relations (e.g. A -causes-> B and A -feeds_into-> B). A DiGraph
        # silently collapses those to one edge and undercounts relations.
        self.g = nx.MultiDiGraph()
        self.schema = schema
        self._entities: dict[str, Entity] = {}

    def add_entity(self, entity: Entity) -> None:
        self._entities[entity.name] = entity
        self.g.add_node(
            entity.name,
            entity_type=entity.entity_type,
            observations=entity.observations,
            aliases=entity.aliases,
        )

    def add_relation(self, relation: Relation) -> None:
        # Stash the full Relation object on the edge so discipline-v1 fields
        # (sign, lag, form, edge_class, conditional_on, provenance) survive
        # the round trip through NetworkX storage into `to_kg()`.
        self.g.add_edge(
            relation.source,
            relation.target,
            relation_type=relation.relation_type,
            weight=relation.weight,
            _relation=relation,
        )

    def get_entity(self, name: str) -> Entity | None:
        return self._entities.get(name)

    @property
    def n_entities(self) -> int:
        return self.g.number_of_nodes()

    @property
    def n_relations(self) -> int:
        return self.g.number_of_edges()

    def entities_by_type(self, entity_type: str) -> list[Entity]:
        return [e for e in self._entities.values() if e.entity_type == entity_type]

    def neighbors(self, name: str, direction: str = "both") -> list[str]:
        if direction == "out":
            return list(self.g.successors(name))
        elif direction == "in":
            return list(self.g.predecessors(name))
        return sorted(set(self.g.successors(name)) | set(self.g.predecessors(name)))

    # --- Analysis ---

    def find_cycles(
        self,
        max_cycles: int = 1000,
        max_len: int | None = 12,
    ) -> list[list[str]]:
        """Find simple cycles in the graph, bounded against dense-graph blowup."""
        if max_cycles <= 0:
            return []
        try:
            try:
                it = (
                    nx.simple_cycles(self.g, length_bound=max_len)
                    if max_len is not None
                    else nx.simple_cycles(self.g)
                )
            except TypeError:
                it = nx.simple_cycles(self.g)
            cycles: list[list[str]] = []
            for cyc in it:
                if max_len is not None and len(cyc) > max_len:
                    continue
                cycles.append(cyc)
                if len(cycles) >= max_cycles:
                    break
            return cycles
        except nx.NetworkXError:
            return []

    def find_chains(self, min_length: int = 3) -> list[list[str]]:
        """Find longest paths (chains without cycles)."""
        chains = []
        for source in self.g.nodes():
            for target in self.g.nodes():
                if source != target:
                    try:
                        for path in nx.all_simple_paths(self.g, source, target, cutoff=10):
                            if len(path) >= min_length:
                                chains.append(path)
                    except nx.NetworkXError:
                        continue
        # Deduplicate and sort by length
        seen = set()
        unique = []
        for chain in sorted(chains, key=len, reverse=True):
            key = tuple(chain)
            if key not in seen:
                seen.add(key)
                unique.append(chain)
        return unique[:20]  # top 20

    def cascade_depth(self, relation_type: str = "propagates_losses_to") -> int:
        """Longest path through edges of a given relation type."""
        subg = nx.DiGraph()
        for u, v, data in self.g.edges(data=True):
            if data.get("relation_type") == relation_type:
                subg.add_edge(u, v)
        if subg.number_of_edges() == 0:
            return 0
        try:
            return nx.dag_longest_path_length(subg)
        except nx.NetworkXUnfeasible:
            # Has cycles — return cycle length as proxy
            cycles = list(nx.simple_cycles(subg))
            return max(len(c) for c in cycles) if cycles else 0

    def degree_centrality(self) -> dict[str, float]:
        return nx.degree_centrality(self.g)

    def connected_components(self) -> list[set[str]]:
        return [c for c in nx.weakly_connected_components(self.g)]

    def subgraph(self, names: list[str]) -> OntologyGraph:
        name_set = set(names)
        sub = OntologyGraph(schema=self.schema)
        for name in name_set:
            if name in self._entities:
                sub.add_entity(self._entities[name])
        for u, v, data in self.g.edges(data=True):
            if u in name_set and v in name_set:
                sub.g.add_edge(u, v, **data)
        return sub

    def subgraph_neighborhood(self, root: str, depth: int = 2) -> OntologyGraph:
        """Extract subgraph within `depth` hops of `root` (bidirectional BFS)."""
        if root not in self._entities:
            raise ValueError(f"Entity '{root}' not found. Available: {list(self._entities.keys())[:10]}")
        visited = {root}
        frontier = {root}
        for _ in range(depth):
            next_frontier = set()
            for node in frontier:
                next_frontier.update(self.g.successors(node))
                next_frontier.update(self.g.predecessors(node))
            next_frontier -= visited
            visited.update(next_frontier)
            frontier = next_frontier
        return self.subgraph(list(visited))

    # --- Serialization ---

    def to_kg(self) -> KnowledgeGraph:
        kg = KnowledgeGraph(schema_name=self.schema.name if self.schema else "base")
        kg.entities = dict(self._entities)
        for u, v, data in self.g.edges(data=True):
            source_entity = self._entities.get(u)
            target_entity = self._entities.get(v)
            if not (source_entity and target_entity):
                continue
            # Prefer the stashed Relation (preserves discipline-v1 fields +
            # provenance); fall back to minimal reconstruction for edges
            # added by code paths that predate the stashing convention.
            rel = data.get("_relation")
            if isinstance(rel, Relation):
                kg.relations.append(rel)
            else:
                kg.relations.append(Relation(
                    source=u, target=v,
                    relation_type=data.get("relation_type", "relates_to"),
                    weight=data.get("weight", 1.0),
                ))
        return kg

    @classmethod
    def from_kg(cls, kg: KnowledgeGraph, schema: OntologySchema | None = None) -> OntologyGraph:
        og = cls(schema=schema)
        for entity in kg.entities.values():
            og.add_entity(entity)
        for relation in kg.relations:
            og.add_relation(relation)
        return og

    def summary(self) -> dict[str, Any]:
        """Quick summary statistics."""
        type_counts = {}
        for e in self._entities.values():
            type_counts[e.entity_type] = type_counts.get(e.entity_type, 0) + 1

        rel_type_counts = {}
        for _, _, data in self.g.edges(data=True):
            rt = data.get("relation_type", "unknown")
            rel_type_counts[rt] = rel_type_counts.get(rt, 0) + 1

        cycles = self.find_cycles(max_cycles=1000, max_len=12)

        return {
            "n_entities": self.n_entities,
            "n_relations": self.n_relations,
            "entity_types": type_counts,
            "relation_types": rel_type_counts,
            "n_cycles": len(cycles),
            "n_components": len(self.connected_components()),
        }
