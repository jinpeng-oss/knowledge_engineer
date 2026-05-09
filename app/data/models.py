from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List


@dataclass
class IngredientRecord:
    name: str
    base_name: str
    category: str
    region: str
    season: str
    features: List[str] = field(default_factory=list)
    description: str = ""
    nutrients: Dict[str, float] = field(default_factory=dict)
    aliases: List[str] = field(default_factory=list)


@dataclass
class DishRecord:
    name: str
    description: str
    ingredients: List[str]
    ingredient_ratio: List[float]
    dish_category: str
    cooking_method: str
    meal_slots: List[str]
    region: str
    contraindications: List[str] = field(default_factory=list)
    contraindication_conditions: List[str] = field(default_factory=list)
    nutrients: Dict[str, float] = field(default_factory=dict)
    nutrient_source: str = ""
    nutrient_confidence: float = 0.0


@dataclass
class FeatureDiseaseRecord:
    feature: str
    description: str
    diseases: List[str]


@dataclass
class TCMAdviceRecord:
    disease: str
    recommended_features: List[str]
    symptom_text: str
    advice_text: str
    materia: List[str]


@dataclass
class EvidenceChunk:
    chunk_id: str
    source_name: str
    source_type: str
    text: str
    diseases: List[str]
