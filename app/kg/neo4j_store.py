from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List

from app.kg.graph import KnowledgeGraph

try:
    from neo4j import GraphDatabase
except Exception:  # pragma: no cover
    GraphDatabase = None


_LABEL_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _chunks(items: List[Dict[str, Any]], size: int) -> Iterable[List[Dict[str, Any]]]:
    for i in range(0, len(items), size):
        yield items[i : i + size]


def _clean_properties(props: Dict[str, Any]) -> Dict[str, Any]:
    clean: Dict[str, Any] = {}
    for key, value in props.items():
        if value is None:
            continue
        if isinstance(value, list):
            clean[key] = [item for item in value if item is not None]
        else:
            clean[key] = value
    return clean


@dataclass
class Neo4jGraphStore:
    uri: str
    user: str
    password: str
    database: str = "neo4j"

    def __post_init__(self) -> None:
        if GraphDatabase is None:
            raise ImportError("neo4j package is not installed. Please install with: pip install neo4j")
        auth = None if (self.user == "" and self.password == "") else (self.user, self.password)
        self.driver = GraphDatabase.driver(self.uri, auth=auth)

    def close(self) -> None:
        self.driver.close()

    def clear(self) -> None:
        with self.driver.session(database=self.database) as session:
            session.run("MATCH (n) DETACH DELETE n")

    def import_graph(self, graph: KnowledgeGraph, clear_first: bool = False, batch_size: int = 500) -> None:
        if clear_first:
            self.clear()

        self._import_nodes(graph, batch_size=batch_size)
        self._import_edges(graph, batch_size=batch_size)

    def _import_nodes(self, graph: KnowledgeGraph, batch_size: int) -> None:
        with self.driver.session(database=self.database) as session:
            for label, mapping in graph.nodes.items():
                if not _LABEL_PATTERN.match(label):
                    raise ValueError(f"Unsafe label name: {label}")

                rows = [
                    {
                        "id": node.node_id,
                        "properties": _clean_properties(node.properties),
                    }
                    for node in mapping.values()
                ]

                query = f"""
                UNWIND $rows AS row
                MERGE (n:{label} {{id: row.id}})
                SET n += row.properties
                """
                for batch in _chunks(rows, batch_size):
                    session.run(query, rows=batch)

    def _import_edges(self, graph: KnowledgeGraph, batch_size: int) -> None:
        grouped: Dict[tuple[str, str, str], List[Dict[str, Any]]] = {}
        for edge in graph.edges:
            key = (edge.source_label, edge.rel_type, edge.target_label)
            grouped.setdefault(key, []).append(
                {
                    "source_id": edge.source_id,
                    "target_id": edge.target_id,
                    "properties": _clean_properties(edge.properties),
                }
            )

        with self.driver.session(database=self.database) as session:
            for (source_label, rel_type, target_label), rows in grouped.items():
                for symbol in (source_label, rel_type, target_label):
                    if not _LABEL_PATTERN.match(symbol):
                        raise ValueError(f"Unsafe graph symbol name: {symbol}")

                query = f"""
                UNWIND $rows AS row
                MATCH (s:{source_label} {{id: row.source_id}})
                MATCH (t:{target_label} {{id: row.target_id}})
                MERGE (s)-[r:{rel_type}]->(t)
                SET r += row.properties
                """
                for batch in _chunks(rows, batch_size):
                    session.run(query, rows=batch)

    def summary(self) -> Dict[str, Any]:
        with self.driver.session(database=self.database) as session:
            node_rows = session.run(
                """
                MATCH (n)
                UNWIND labels(n) AS label
                RETURN label, count(*) AS cnt
                """
            ).data()
            edge_rows = session.run(
                """
                MATCH ()-[r]->()
                RETURN type(r) AS rel_type, count(*) AS cnt
                """
            ).data()

        node_counts = {row["label"]: int(row["cnt"]) for row in node_rows}
        rel_counts = {row["rel_type"]: int(row["cnt"]) for row in edge_rows}
        return {
            "node_counts": node_counts,
            "edge_count": sum(rel_counts.values()),
            "relationship_types": sorted(rel_counts.keys()),
            "relationship_counts": rel_counts,
        }
