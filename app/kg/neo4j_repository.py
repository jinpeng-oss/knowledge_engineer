from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Set

from app.data.loader import DataCatalog
from app.data.models import DishRecord, EvidenceChunk
from app.kg.graph import KnowledgeGraph


@dataclass
class Neo4jKGRepository:
    catalog: DataCatalog
    graph: KnowledgeGraph
    evidence_chunks: List[EvidenceChunk]
    driver: object
    database: str = "neo4j"
    _evidence_map: Dict[str, EvidenceChunk] = field(default_factory=dict)
    _dish_feature_cache: Dict[str, Set[str]] = field(default_factory=dict)
    _disease_feature_cache: Dict[str, Set[str]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self._evidence_map = {chunk.chunk_id: chunk for chunk in self.evidence_chunks}

    def get_dish(self, dish_name: str) -> DishRecord | None:
        return self.catalog.dishes.get(dish_name)

    def all_dishes(self) -> List[DishRecord]:
        return list(self.catalog.dishes.values())

    def get_dishes_by_meal_slot(self, meal_slot: str) -> List[DishRecord]:
        return [dish for dish in self.catalog.dishes.values() if meal_slot in dish.meal_slots]

    def is_contraindicated(self, dish: DishRecord, diseases: List[str]) -> bool:
        if not diseases:
            return False
        query = """
        MATCH (dish:Dish {id: $dish_name})-[:NOT_RECOMMENDED_FOR]->(d:Disease)
        WHERE d.id IN $diseases
        RETURN count(d) > 0 AS contraindicated
        """
        with self.driver.session(database=self.database) as session:
            record = session.run(query, dish_name=dish.name, diseases=diseases).single()
        return bool(record and record["contraindicated"])

    def get_disease_recommended_features(self, diseases: List[str]) -> Set[str]:
        if not diseases:
            return set()
        key = "|".join(sorted(diseases))
        if key in self._disease_feature_cache:
            return set(self._disease_feature_cache[key])

        query_1 = """
        MATCH (f:Feature)-[:SUITABLE_FOR]->(d:Disease)
        WHERE d.id IN $diseases
        RETURN collect(DISTINCT f.id) AS features
        """
        query_2 = """
        MATCH (d:Disease)-[:HAS_TCM_ADVICE]->(:TCMAdvice)-[:RECOMMENDS_FEATURE]->(f:Feature)
        WHERE d.id IN $diseases
        RETURN collect(DISTINCT f.id) AS features
        """

        with self.driver.session(database=self.database) as session:
            f1 = session.run(query_1, diseases=diseases).single()
            f2 = session.run(query_2, diseases=diseases).single()

        features = set((f1["features"] if f1 else []) or [])
        features.update((f2["features"] if f2 else []) or [])
        self._disease_feature_cache[key] = set(features)
        return features

    def get_dish_feature_set(self, dish: DishRecord) -> Set[str]:
        cached = self._dish_feature_cache.get(dish.name)
        if cached is not None:
            return set(cached)

        dish_level_features = {
            edge.target_id
            for edge in self.graph.edges_from("Dish", dish.name, rel_type="HAS_FEATURE")
        }
        if dish_level_features:
            self._dish_feature_cache[dish.name] = set(dish_level_features)
            return dish_level_features

        ingredient_features: Set[str] = set()
        for ingredient in dish.ingredients:
            for edge in self.graph.edges_from("Ingredient", ingredient, rel_type="HAS_FEATURE"):
                ingredient_features.add(edge.target_id)

        self._dish_feature_cache[dish.name] = set(ingredient_features)
        return ingredient_features

    def dish_graph_score(self, dish: DishRecord, diseases: List[str]) -> float:
        wanted_features = self.get_disease_recommended_features(diseases)
        if not wanted_features:
            return 0.0
        dish_features = self.get_dish_feature_set(dish)
        overlap = wanted_features & dish_features
        if not overlap:
            return 0.0
        overlap_size = len(overlap)
        wanted_size = len(wanted_features)
        dish_size = len(dish_features)
        return round(self._combine_graph_score(overlap_size, wanted_size, dish_size), 4)

    def graph_ranked_dishes(self, meal_slot: str, diseases: List[str], top_k: int) -> List[tuple[str, float]]:
        query = """
        MATCH (dish:Dish)
        WHERE $meal_slot IN coalesce(dish.meal_slots, [])
          AND (
            size($diseases) = 0 OR
            NOT EXISTS {
              MATCH (dish)-[:NOT_RECOMMENDED_FOR]->(d:Disease)
              WHERE d.id IN $diseases
            }
          )
        OPTIONAL MATCH (dish)-[:HAS_FEATURE]->(f1:Feature)
        OPTIONAL MATCH (dish)-[:USES_INGREDIENT]->(:Ingredient)-[:HAS_FEATURE]->(f2:Feature)
        WITH dish, collect(DISTINCT f1.id) + collect(DISTINCT f2.id) AS raw_features
        RETURN dish.id AS dish_name, [x IN raw_features WHERE x IS NOT NULL] AS dish_features
        """
        wanted_features = self.get_disease_recommended_features(diseases)
        wanted_size = len(wanted_features)

        scored: List[tuple[str, float]] = []
        with self.driver.session(database=self.database) as session:
            rows = session.run(query, meal_slot=meal_slot, diseases=diseases).data()

        for row in rows:
            dish_name = row["dish_name"]
            dish_features = set((row.get("dish_features") or []))
            graph_score = 0.0
            if wanted_size > 0 and dish_features:
                overlap_size = len(wanted_features & dish_features)
                graph_score = self._combine_graph_score(overlap_size, wanted_size, len(dish_features))
            scored.append((dish_name, round(graph_score, 4)))

        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]

    def get_evidence_for_diseases(self, diseases: List[str], limit: int = 20) -> List[EvidenceChunk]:
        if not diseases:
            return []

        query = """
        MATCH (e:EvidenceChunk)-[:SUPPORTS]->(d:Disease)
        WHERE d.id IN $diseases
        RETURN DISTINCT e.id AS chunk_id
        LIMIT $limit
        """
        with self.driver.session(database=self.database) as session:
            rows = session.run(query, diseases=diseases, limit=limit).data()

        results: List[EvidenceChunk] = []
        for row in rows:
            chunk = self._evidence_map.get(row["chunk_id"])
            if chunk:
                results.append(chunk)
        return results

    def graph_summary(self) -> Dict[str, object]:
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

    @staticmethod
    def _combine_graph_score(overlap_size: int, wanted_size: int, dish_feature_size: int) -> float:
        if overlap_size <= 0 or wanted_size <= 0 or dish_feature_size <= 0:
            return 0.0
        precision = overlap_size / dish_feature_size
        recall = overlap_size / wanted_size
        return 0.65 * precision + 0.35 * recall
