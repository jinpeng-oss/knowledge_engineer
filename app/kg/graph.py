from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class GraphNode:
    label: str
    node_id: str
    properties: Dict[str, Any] = field(default_factory=dict)


@dataclass
class GraphEdge:
    source_label: str
    source_id: str
    rel_type: str
    target_label: str
    target_id: str
    properties: Dict[str, Any] = field(default_factory=dict)


class KnowledgeGraph:
    def __init__(self) -> None:
        self.nodes: Dict[str, Dict[str, GraphNode]] = {}
        self.edges: List[GraphEdge] = []

    def add_node(self, label: str, node_id: str, **properties: Any) -> GraphNode:
        label_nodes = self.nodes.setdefault(label, {})
        if node_id in label_nodes:
            label_nodes[node_id].properties.update(properties)
            return label_nodes[node_id]
        node = GraphNode(label=label, node_id=node_id, properties=properties)
        label_nodes[node_id] = node
        return node

    def add_edge(
        self,
        source_label: str,
        source_id: str,
        rel_type: str,
        target_label: str,
        target_id: str,
        **properties: Any,
    ) -> None:
        self.edges.append(
            GraphEdge(
                source_label=source_label,
                source_id=source_id,
                rel_type=rel_type,
                target_label=target_label,
                target_id=target_id,
                properties=properties,
            )
        )

    def get_node(self, label: str, node_id: str) -> Optional[GraphNode]:
        return self.nodes.get(label, {}).get(node_id)

    def edges_from(
        self,
        source_label: str,
        source_id: str,
        rel_type: str | None = None,
    ) -> List[GraphEdge]:
        result = []
        for edge in self.edges:
            if edge.source_label != source_label or edge.source_id != source_id:
                continue
            if rel_type and edge.rel_type != rel_type:
                continue
            result.append(edge)
        return result

    def edges_to(
        self,
        target_label: str,
        target_id: str,
        rel_type: str | None = None,
    ) -> List[GraphEdge]:
        result = []
        for edge in self.edges:
            if edge.target_label != target_label or edge.target_id != target_id:
                continue
            if rel_type and edge.rel_type != rel_type:
                continue
            result.append(edge)
        return result

    def summary(self) -> Dict[str, Any]:
        return {
            "node_counts": {label: len(nodes) for label, nodes in self.nodes.items()},
            "edge_count": len(self.edges),
            "relationship_types": sorted({edge.rel_type for edge in self.edges}),
        }
