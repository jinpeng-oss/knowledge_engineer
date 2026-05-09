from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field, field_validator


class PatientPreferences(BaseModel):
    preferred_ingredients: List[str] = Field(default_factory=list)
    disliked_ingredients: List[str] = Field(default_factory=list)
    preferred_dishes: List[str] = Field(default_factory=list)
    disliked_dishes: List[str] = Field(default_factory=list)
    preferred_cooking_methods: List[str] = Field(default_factory=list)
    preferred_regions: List[str] = Field(default_factory=list)


class PatientProfile(BaseModel):
    patient_id: str = Field(..., description="患者唯一ID")
    age: Optional[int] = None
    sex: Optional[str] = None
    diseases: List[str] = Field(default_factory=list)
    unrecognized_diseases: List[str] = Field(default_factory=list)
    symptoms: List[str] = Field(default_factory=list)
    allergies: List[str] = Field(default_factory=list)
    vital_signs: Dict[str, Any] = Field(default_factory=dict)
    preferences: PatientPreferences = Field(default_factory=PatientPreferences)

    @field_validator("diseases")
    @classmethod
    def _strip_diseases(cls, value: List[str]) -> List[str]:
        return [v.strip() for v in value if v and v.strip()]


class PlanGenerateRequest(BaseModel):
    patient: PatientProfile
    days: int = Field(default=7, ge=1, le=7)


class GraphIntent(BaseModel):
    meal_slot: Literal["早餐", "午餐", "晚餐"]
    day: int = Field(default=1, ge=1, le=7)
    disease_focus: List[str] = Field(default_factory=list)
    feature_include: List[str] = Field(default_factory=list)
    feature_exclude: List[str] = Field(default_factory=list)
    ingredient_include: List[str] = Field(default_factory=list)
    ingredient_exclude: List[str] = Field(default_factory=list)
    top_k: int = Field(default=20, ge=1, le=100)


class EvidenceItem(BaseModel):
    source_type: Literal["graph", "pdf", "memory"]
    source_name: str
    quote: str
    relation_path: Optional[str] = None
    confidence: float = 0.0


class DishMeta(BaseModel):
    dish_category: Optional[str] = None
    region: Optional[str] = None
    meal_slots: List[str] = Field(default_factory=list)
    contraindication_conditions: List[str] = Field(default_factory=list)
    ingredient_categories: List[str] = Field(default_factory=list)
    seasons: List[str] = Field(default_factory=list)
    matched_features: List[str] = Field(default_factory=list)
    matched_feature_count: int = 0


class MealRecommendation(BaseModel):
    day: int
    meal_slot: Literal["早餐", "午餐", "晚餐"]
    dish_name: str
    ingredients: List[str] = Field(default_factory=list)
    cooking_method: Optional[str] = None
    reasons: List[str] = Field(default_factory=list)
    nutrients: Dict[str, float] = Field(default_factory=dict)
    dish_meta: Optional[DishMeta] = None
    scoring: Dict[str, float] = Field(default_factory=dict)
    evidence: List[EvidenceItem] = Field(default_factory=list)


class PlanResponse(BaseModel):
    plan_id: str
    patient_id: str
    created_at: datetime
    updated_at: datetime
    diseases: List[str] = Field(default_factory=list)
    meals: List[MealRecommendation] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)


class PlanUpdateRequest(BaseModel):
    plan_id: str
    vital_signs_update: Dict[str, Any] = Field(default_factory=dict)
    disease_update: List[str] = Field(default_factory=list)


class FeedbackRequest(BaseModel):
    patient_id: str
    plan_id: Optional[str] = None
    feedback_type: Literal["like", "dislike", "replace"]
    dish_name: Optional[str] = None
    ingredient_name: Optional[str] = None
    notes: Optional[str] = None


class MemorySnapshot(BaseModel):
    patient_id: str
    liked_dishes: List[str] = Field(default_factory=list)
    disliked_dishes: List[str] = Field(default_factory=list)
    liked_ingredients: List[str] = Field(default_factory=list)
    disliked_ingredients: List[str] = Field(default_factory=list)
    dish_feedback: Dict[str, Literal["like", "dislike", "replace"]] = Field(default_factory=dict)
    ingredient_feedback: Dict[str, Literal["like", "dislike", "replace"]] = Field(default_factory=dict)
    notes: List[str] = Field(default_factory=list)


class GenericMessage(BaseModel):
    message: str


class GraphOverview(BaseModel):
    summary: Dict[str, Any]
    ontology_node_counts: Dict[str, int] = Field(default_factory=dict)
    ontology_relationship_counts: Dict[str, int] = Field(default_factory=dict)
    coverage: Dict[str, float | int] = Field(default_factory=dict)
    condition_tag_counts: Dict[str, int] = Field(default_factory=dict)
    evidence_disease_counts: Dict[str, int] = Field(default_factory=dict)
