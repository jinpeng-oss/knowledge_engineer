from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Iterable, List

from app.constants import DISEASE_CANONICAL
from app.data.loader import DataCatalog
from app.data.models import EvidenceChunk
from app.kg.graph import KnowledgeGraph
from app.utils.text import deduplicate_keep_order, split_items


@dataclass
class GraphBuildResult:
    graph: KnowledgeGraph


class GraphBuilder:
    schema_version = "v3-rich-ontology"

    def build(self, catalog: DataCatalog, evidence_chunks: Iterable[EvidenceChunk]) -> GraphBuildResult:
        graph = KnowledgeGraph()

        # Disease nodes
        known_diseases = set(DISEASE_CANONICAL)
        for record in catalog.feature_disease_records:
            known_diseases.update(record.diseases)
        for record in catalog.tcm_advice_records:
            known_diseases.add(record.disease)
        for dish in catalog.dishes.values():
            known_diseases.update(dish.contraindications)

        for disease in sorted(known_diseases):
            graph.add_node("Disease", disease, name=disease)

        # Ingredient + Nutrient + Feature nodes (+ taxonomy)
        for ingredient in catalog.ingredients.values():
            graph.add_node(
                "Ingredient",
                ingredient.name,
                name=ingredient.name,
                base_name=ingredient.base_name,
                category=ingredient.category,
                region=ingredient.region,
                season=ingredient.season,
                description=ingredient.description,
                aliases=ingredient.aliases,
            )
            for nutrient, amount in ingredient.nutrients.items():
                graph.add_node("Nutrient", nutrient, name=nutrient)
                graph.add_edge(
                    "Ingredient",
                    ingredient.name,
                    "HAS_NUTRIENT",
                    "Nutrient",
                    nutrient,
                    amount_per_100g=amount,
                )
            for feature in ingredient.features:
                graph.add_node("Feature", feature, name=feature)
                graph.add_edge("Ingredient", ingredient.name, "HAS_FEATURE", "Feature", feature)

            for category in self._taxonomy_tokens(ingredient.category):
                graph.add_node("IngredientCategory", category, name=category)
                graph.add_edge("Ingredient", ingredient.name, "BELONGS_TO_CATEGORY", "IngredientCategory", category)
            for season in self._taxonomy_tokens(ingredient.season):
                graph.add_node("Season", season, name=season)
                graph.add_edge("Ingredient", ingredient.name, "IN_SEASON", "Season", season)
            for region in self._taxonomy_tokens(ingredient.region):
                graph.add_node("Region", region, name=region)
                graph.add_edge("Ingredient", ingredient.name, "FROM_REGION", "Region", region)

        # Feature->Disease links
        for record in catalog.feature_disease_records:
            graph.add_node("Feature", record.feature, name=record.feature, description=record.description)
            for disease in record.diseases:
                graph.add_edge("Feature", record.feature, "SUITABLE_FOR", "Disease", disease)

        # Dish links (+ explicit dish features + taxonomy)
        for dish in catalog.dishes.values():
            graph.add_node(
                "Dish",
                dish.name,
                name=dish.name,
                description=dish.description,
                dish_category=dish.dish_category,
                cooking_method=dish.cooking_method,
                meal_slots=dish.meal_slots,
                region=dish.region,
            )
            for nutrient, amount in dish.nutrients.items():
                graph.add_node("Nutrient", nutrient, name=nutrient)
                graph.add_edge(
                    "Dish",
                    dish.name,
                    "DISH_HAS_NUTRIENT",
                    "Nutrient",
                    nutrient,
                    amount_per_100g=amount,
                )
            for dish_category in self._taxonomy_tokens(dish.dish_category):
                graph.add_node("DishCategory", dish_category, name=dish_category)
                graph.add_edge("Dish", dish.name, "BELONGS_TO_CATEGORY", "DishCategory", dish_category)
            for method in self._taxonomy_tokens(dish.cooking_method):
                graph.add_node("CookingMethod", method, name=method)
                graph.add_edge("Dish", dish.name, "COOKED_AS", "CookingMethod", method)
            for meal_slot in dish.meal_slots:
                graph.add_node("MealSlot", meal_slot, name=meal_slot)
                graph.add_edge("Dish", dish.name, "SERVED_AT", "MealSlot", meal_slot)
            for region in self._taxonomy_tokens(dish.region):
                graph.add_node("Region", region, name=region)
                graph.add_edge("Dish", dish.name, "FROM_REGION", "Region", region)

            feature_counter: Counter[str] = Counter()
            for idx, ingredient in enumerate(dish.ingredients):
                ratio = dish.ingredient_ratio[idx] if idx < len(dish.ingredient_ratio) else None
                graph.add_edge(
                    "Dish",
                    dish.name,
                    "USES_INGREDIENT",
                    "Ingredient",
                    ingredient,
                    ratio=ratio,
                )
                ingredient_record = catalog.ingredients.get(ingredient)
                if ingredient_record:
                    feature_counter.update(ingredient_record.features)

            denominator = max(1, len(dish.ingredients))
            for feature, count in feature_counter.items():
                graph.add_node("Feature", feature, name=feature)
                graph.add_edge(
                    "Dish",
                    dish.name,
                    "HAS_FEATURE",
                    "Feature",
                    feature,
                    support_count=int(count),
                    support_ratio=round(count / denominator, 4),
                )

            for disease in dish.contraindications:
                graph.add_edge("Dish", dish.name, "NOT_RECOMMENDED_FOR", "Disease", disease)
            for condition in dish.contraindication_conditions:
                graph.add_node("ConditionTag", condition, name=condition)
                graph.add_edge("Dish", dish.name, "NOT_RECOMMENDED_FOR_CONDITION", "ConditionTag", condition)

        # TCM advice
        for idx, advice in enumerate(catalog.tcm_advice_records):
            advice_id = f"TCMAdvice-{idx:04d}"
            graph.add_node(
                "TCMAdvice",
                advice_id,
                disease=advice.disease,
                symptom_text=advice.symptom_text,
                advice_text=advice.advice_text,
            )
            graph.add_edge("Disease", advice.disease, "HAS_TCM_ADVICE", "TCMAdvice", advice_id)
            for feature in advice.recommended_features:
                graph.add_node("Feature", feature, name=feature)
                graph.add_edge("TCMAdvice", advice_id, "RECOMMENDS_FEATURE", "Feature", feature)
            for herb in advice.materia:
                graph.add_node("Ingredient", herb, name=herb, base_name=herb)
                graph.add_edge("TCMAdvice", advice_id, "RECOMMENDS_MATERIA", "Ingredient", herb)

        # Evidence chunk nodes
        for chunk in evidence_chunks:
            graph.add_node(
                "EvidenceChunk",
                chunk.chunk_id,
                source_name=chunk.source_name,
                source_type=chunk.source_type,
                text=chunk.text,
            )
            for disease in chunk.diseases:
                confidence = self._evidence_confidence(chunk.text, disease)
                graph.add_edge("EvidenceChunk", chunk.chunk_id, "SUPPORTS", "Disease", disease, confidence=confidence)

        return GraphBuildResult(graph=graph)

    @staticmethod
    def _taxonomy_tokens(value: str) -> List[str]:
        return deduplicate_keep_order([token.strip() for token in split_items(value) if token.strip()])

    @staticmethod
    def _evidence_confidence(text: str, disease: str) -> float:
        # Explicit disease mention is stronger than keyword-inferred support.
        return 0.84 if disease in (text or "") else 0.72
