from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Set

from app.data.loader import DataCatalog
from app.data.models import DishRecord, EvidenceChunk
from app.kg.graph import KnowledgeGraph


@dataclass
class KGRepository:
    catalog: DataCatalog
    graph: KnowledgeGraph
    evidence_chunks: List[EvidenceChunk]
    _dish_feature_cache: Dict[str, Set[str]] = field(default_factory=dict)
    _disease_feature_cache: Dict[str, Set[str]] = field(default_factory=dict)

    def get_dish(self, dish_name: str) -> DishRecord | None:
        return self.catalog.dishes.get(dish_name)

    def all_dishes(self) -> List[DishRecord]:
        return list(self.catalog.dishes.values())

    def get_dishes_by_meal_slot(self, meal_slot: str) -> List[DishRecord]:
        return [d for d in self.catalog.dishes.values() if meal_slot in d.meal_slots]

    def is_contraindicated(self, dish: DishRecord, diseases: List[str]) -> bool:
        return bool(set(dish.contraindications) & set(diseases))

    def get_disease_recommended_features(self, diseases: List[str]) -> Set[str]:
        key = "|".join(sorted(diseases))
        if key in self._disease_feature_cache:
            return set(self._disease_feature_cache[key])

        features: Set[str] = set()

        # Feature -> Disease edges
        for edge in self.graph.edges:
            if edge.rel_type == "SUITABLE_FOR" and edge.target_label == "Disease" and edge.target_id in diseases:
                features.add(edge.source_id)

        # TCM advice linked features
        for edge in self.graph.edges:
            if edge.rel_type == "HAS_TCM_ADVICE" and edge.source_id in diseases:
                advice_id = edge.target_id
                for advice_edge in self.graph.edges_from("TCMAdvice", advice_id, rel_type="RECOMMENDS_FEATURE"):
                    features.add(advice_edge.target_id)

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
        if not diseases:
            return 0.0

        wanted_features = self.get_disease_recommended_features(diseases)
        if not wanted_features:
            return 0.0

        ingredient_features = self.get_dish_feature_set(dish)

        overlap = wanted_features & ingredient_features
        if not overlap:
            return 0.0

        overlap_size = len(overlap)
        wanted_size = len(wanted_features)
        dish_size = len(ingredient_features)
        return round(self._combine_graph_score(overlap_size, wanted_size, dish_size), 4)

    def graph_ranked_dishes(self, meal_slot: str, diseases: List[str], top_k: int) -> List[tuple[str, float]]:
        scored: List[tuple[str, float]] = []
        dishes = self.get_dishes_by_meal_slot(meal_slot)
        for dish in dishes:
            if self.is_contraindicated(dish, diseases):
                continue
            score = self.dish_graph_score(dish, diseases)
            scored.append((dish.name, round(score, 4)))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]

    def get_evidence_for_diseases(self, diseases: List[str], limit: int = 20) -> List[EvidenceChunk]:
        wanted = set(diseases)
        results = [chunk for chunk in self.evidence_chunks if wanted & set(chunk.diseases)]
        return results[:limit]

    def graph_summary(self) -> Dict[str, object]:
        return self.graph.summary()

    @staticmethod
    def _combine_graph_score(overlap_size: int, wanted_size: int, dish_feature_size: int) -> float:
        if overlap_size <= 0 or wanted_size <= 0 or dish_feature_size <= 0:
            return 0.0
        precision = overlap_size / dish_feature_size
        recall = overlap_size / wanted_size
        # Blend precision + recall so score is discriminative and not always near zero.
        return 0.65 * precision + 0.35 * recall
