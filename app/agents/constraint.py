from __future__ import annotations

from dataclasses import dataclass, field
import json
import logging
import math
import re
from typing import Dict, List, Tuple

from pydantic import BaseModel, Field

from app.constants import DISEASE_HARD_RULES, NUTRIENT_LIMIT_KEY
from app.data.models import DishRecord
from app.diet_rules import (
    expand_forbidden_keywords,
    forbidden_items_from_profile,
    forbidden_match_reason,
)
from app.schemas import PatientProfile

logger = logging.getLogger(__name__)


NUTRIENT_LIMIT_REASONS = {
    "max_sodium": "钠含量偏高",
    "max_carbs": "碳水偏高",
    "max_fat": "脂肪偏高",
    "max_cholesterol": "胆固醇偏高",
    "max_protein": "蛋白质偏高",
}


ENERGY_FACTOR_TABLE = {
    "rest": {
        "underweight": (25.0, 30.0),
        "normal": (20.0, 25.0),
        "overweight_or_obese": (15.0, 20.0),
    },
    "light": {
        "underweight": (35.0, 35.0),
        "normal": (25.0, 30.0),
        "overweight_or_obese": (25.0, 30.0),
    },
    "moderate": {
        "underweight": (40.0, 40.0),
        "normal": (30.0, 35.0),
        "overweight_or_obese": (30.0, 30.0),
    },
    "heavy": {
        "underweight": (45.0, 50.0),
        "normal": (40.0, 40.0),
        "overweight_or_obese": (35.0, 35.0),
    },
}


@dataclass
class ConstraintPack:
    hard_limits: Dict[str, float] = field(default_factory=dict)
    avoid_keywords: List[str] = field(default_factory=list)
    forbidden_items: List[str] = field(default_factory=list)
    nutrition_targets: Dict[str, object] = field(default_factory=dict)
    allergies: List[str] = field(default_factory=list)
    diseases: List[str] = field(default_factory=list)
    disease_priority: List[str] = field(default_factory=list)
    disease_priority_scores: Dict[str, float] = field(default_factory=dict)
    priority_summary: str = ""
    conflict_notes: List[str] = field(default_factory=list)
    nutrient_focus_weights: Dict[str, float] = field(default_factory=dict)


class ConstraintReActRevision(BaseModel):
    thought: str = ""
    add_avoid_keywords: List[str] = Field(default_factory=list)
    add_forbidden_items: List[str] = Field(default_factory=list)
    hard_limit_overrides: Dict[str, float] = Field(default_factory=dict)
    priority_summary: str = ""
    conflict_notes: List[str] = Field(default_factory=list)
    nutrient_focus_weights: Dict[str, float] = Field(default_factory=dict)


@dataclass
class ConstraintAgent:
    def run(self, patient: PatientProfile) -> ConstraintPack:
        hard_limits: Dict[str, float] = {}
        avoid_keywords: List[str] = []
        disease_scores = self._score_diseases(patient)
        disease_priority = sorted(
            list(patient.diseases),
            key=lambda disease: disease_scores.get(disease, 0.0),
            reverse=True,
        )

        for disease in disease_priority:
            rule = DISEASE_HARD_RULES.get(disease, {})
            for key, value in rule.items():
                if key.startswith("max_"):
                    current = hard_limits.get(key)
                    if current is None:
                        hard_limits[key] = float(value)
                    else:
                        hard_limits[key] = min(current, float(value))
                elif key == "avoid_keywords":
                    avoid_keywords.extend(value)

        priority_summary = " > ".join(disease_priority[:3]) if disease_priority else ""
        conflict_notes = self._detect_conflicts(disease_priority)
        nutrient_focus_weights = self._build_nutrient_focus_weights(disease_priority, disease_scores)
        forbidden_items = forbidden_items_from_profile(patient, disease_priority)
        nutrition_targets = self._estimate_nutrition_targets(patient, disease_priority)

        return ConstraintPack(
            hard_limits=hard_limits,
            avoid_keywords=sorted(set(avoid_keywords), key=avoid_keywords.index),
            forbidden_items=sorted(set(forbidden_items), key=forbidden_items.index),
            nutrition_targets=nutrition_targets,
            allergies=patient.allergies,
            diseases=disease_priority,
            disease_priority=disease_priority,
            disease_priority_scores=disease_scores,
            priority_summary=priority_summary,
            conflict_notes=conflict_notes,
            nutrient_focus_weights=nutrient_focus_weights,
        )

    def validate_dish(self, dish: DishRecord, constraints: ConstraintPack) -> Tuple[bool, List[str]]:
        reasons: List[str] = []

        nutrient = dish.nutrients
        for limit_key, nutrient_key in NUTRIENT_LIMIT_KEY.items():
            hard_limit = constraints.hard_limits.get(limit_key)
            if hard_limit is not None and nutrient.get(nutrient_key, 0.0) > hard_limit:
                reasons.append(NUTRIENT_LIMIT_REASONS[limit_key])

        haystack = " ".join([dish.name, dish.description, dish.cooking_method, "、".join(dish.ingredients)])
        for keyword in constraints.avoid_keywords:
            hit = forbidden_match_reason(haystack, keyword)
            if hit:
                reasons.append(f"命中禁忌关键词:{keyword}")
        for forbidden in constraints.forbidden_items:
            hit = forbidden_match_reason(haystack, forbidden)
            if hit:
                reasons.append(f"命中规避项:{forbidden}")
        for allergy in constraints.allergies:
            if allergy and forbidden_match_reason(haystack, allergy):
                reasons.append(f"过敏原:{allergy}")

        for disease in constraints.diseases:
            if disease in dish.contraindications:
                reasons.append(f"该菜对{disease}不推荐")

        return (len(reasons) == 0, reasons)

    def _estimate_nutrition_targets(
        self,
        patient: PatientProfile,
        disease_priority: List[str],
    ) -> Dict[str, object]:
        energy = self._estimate_daily_energy(patient, disease_priority)
        if energy <= 0:
            return {}

        bmi = self._patient_bmi(patient)
        carb_pct, protein_pct, fat_pct = self._macro_percent_ranges(patient, disease_priority, bmi=bmi)
        return {
            "能量": float(energy),
            "碳水化物": [
                round(float(energy) * carb_pct[0] / 4.0, 2),
                round(float(energy) * carb_pct[1] / 4.0, 2),
            ],
            "蛋白质": [
                round(float(energy) * protein_pct[0] / 4.0, 2),
                round(float(energy) * protein_pct[1] / 4.0, 2),
            ],
            "脂肪": [
                round(float(energy) * fat_pct[0] / 9.0, 2),
                round(float(energy) * fat_pct[1] / 9.0, 2),
            ],
        }

    def _estimate_daily_energy(self, patient: PatientProfile, disease_priority: List[str]) -> int:
        vitals = patient.vital_signs or {}
        text = self._profile_text(patient)
        height = self._as_float(vitals.get("height_cm")) or self._first_float(r"身高\s*(\d+(?:\.\d+)?)\s*cm", text)
        weight = self._as_float(vitals.get("weight_kg")) or self._first_float(r"体重\s*(\d+(?:\.\d+)?)\s*kg", text)
        bmi = self._patient_bmi(patient)

        if height:
            ideal_weight = self._standard_weight_kg(float(height), patient.sex)
        elif weight:
            ideal_weight = float(weight)
        else:
            ideal_weight = 60.0

        status = self._body_weight_status(bmi=bmi, weight=weight, standard_weight=ideal_weight)
        activity = self._activity_level(text)
        factor = self._midpoint(ENERGY_FACTOR_TABLE[activity][status])

        energy = ideal_weight * factor
        rounded = int(math.floor(energy / 100.0 + 0.5) * 100)
        return int(min(2800, max(1000, rounded)))

    def _macro_percent_ranges(
        self,
        patient: PatientProfile,
        disease_priority: List[str],
        *,
        bmi: float | None = None,
    ) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float]]:
        text = " ".join(
            list(disease_priority)
            + list(getattr(patient, "unrecognized_diseases", []) or [])
            + list(patient.symptoms or [])
        )
        has_diabetes = any(token in text for token in ("糖尿病", "血糖", "糖耐量", "妊娠"))
        has_gout = any(token in text for token in ("高尿酸", "痛风"))
        has_hypertension = "高血压" in text
        has_overweight_or_obesity = (bmi is not None and bmi >= 24.0) or "肥胖症" in text
        has_obesity_or_metabolic = (bmi is not None and bmi >= 28.0) or "肥胖症" in text or "代谢综合征" in text

        carb_pct = (0.50, 0.65)
        protein_pct = (0.10, 0.15)
        fat_pct = (0.20, 0.30)

        if has_hypertension:
            carb_pct = (0.55, 0.65)
            protein_pct = (0.15, 0.20) if has_overweight_or_obesity else (0.12, 0.15)
            fat_pct = (0.20, 0.30)

        if has_diabetes:
            carb_pct = (0.55, 0.65)
            protein_pct = (0.10, 0.14)
            fat_pct = (0.26, 0.30)

        if has_gout:
            carb_pct = (0.50, min(carb_pct[1], 0.60))
            protein_pct = self._range_overlap(protein_pct, (0.10, 0.20))
            fat_pct = (0.20, 0.25 if has_obesity_or_metabolic else 0.30)

        return carb_pct, protein_pct, fat_pct

    @staticmethod
    def _profile_text(patient: PatientProfile) -> str:
        chunks: List[str] = []
        chunks.extend(patient.diseases or [])
        chunks.extend(getattr(patient, "unrecognized_diseases", []) or [])
        chunks.extend(patient.symptoms or [])
        chunks.extend(patient.allergies or [])
        return " ".join(str(item or "") for item in chunks)

    @classmethod
    def _patient_bmi(cls, patient: PatientProfile) -> float | None:
        vitals = patient.vital_signs or {}
        bmi = cls._as_float(vitals.get("bmi"))
        if bmi is not None:
            return bmi
        height = cls._as_float(vitals.get("height_cm"))
        weight = cls._as_float(vitals.get("weight_kg"))
        if height and weight:
            return weight / ((height / 100.0) ** 2)
        return None

    @classmethod
    def _standard_weight_kg(cls, height_cm: float, sex: str | None) -> float:
        base = (height_cm - 100.0) * 0.9
        if cls._is_female(sex):
            base -= 2.5
        return max(42.0, base)

    @staticmethod
    def _is_female(sex: str | None) -> bool:
        value = str(sex or "").strip().lower()
        return value in {"女", "女性", "female", "f"}

    @staticmethod
    def _body_weight_status(
        *,
        bmi: float | None,
        weight: float | None,
        standard_weight: float,
    ) -> str:
        if bmi is not None:
            if bmi < 18.5:
                return "underweight"
            if bmi < 24.0:
                return "normal"
            return "overweight_or_obese"
        if weight and standard_weight > 0:
            ratio = weight / standard_weight
            if ratio < 0.9:
                return "underweight"
            if ratio < 1.1:
                return "normal"
            return "overweight_or_obese"
        return "normal"

    @staticmethod
    def _activity_level(text: str) -> str:
        if any(token in text for token in ("卧床", "休息状态", "长期卧床")):
            return "rest"
        if any(token in text for token in ("建筑工人", "搬运", "重度体力", "重体力", "体力劳动强度高", "干活出汗多")):
            return "heavy"
        if any(token in text for token in ("中度体力", "中等体力", "电工安装", "一般农活")):
            return "moderate"
        return "light"

    @staticmethod
    def _midpoint(value_range: tuple[float, float]) -> float:
        return (float(value_range[0]) + float(value_range[1])) / 2.0

    @staticmethod
    def _range_overlap(
        first: tuple[float, float],
        second: tuple[float, float],
    ) -> tuple[float, float]:
        low = max(float(first[0]), float(second[0]))
        high = min(float(first[1]), float(second[1]))
        if low <= high:
            return low, high
        return second

    @classmethod
    def _first_float(cls, pattern: str, text: str) -> float | None:
        match = re.search(pattern, text)
        if not match:
            return None
        return cls._as_float(match.group(1))

    @classmethod
    def _expand_forbidden_keywords(cls, forbidden_items: List[str]) -> List[str]:
        return expand_forbidden_keywords(forbidden_items)

    @classmethod
    def _forbidden_violation(cls, dish: DishRecord, forbidden: str) -> bool:
        text = " ".join([dish.name, dish.description, dish.cooking_method, "、".join(dish.ingredients)])
        return bool(forbidden_match_reason(text, forbidden))

    @staticmethod
    def _as_float(value: object) -> float | None:
        if value is None:
            return None
        try:
            return float(str(value).strip())
        except Exception:
            return None

    def _score_diseases(self, patient: PatientProfile) -> Dict[str, float]:
        vitals = patient.vital_signs or {}
        systolic = self._as_float(vitals.get("systolic_bp"))
        diastolic = self._as_float(vitals.get("diastolic_bp"))
        fasting = self._as_float(vitals.get("fasting_glucose"))
        postprandial = self._as_float(vitals.get("postprandial_glucose"))
        uric = self._as_float(vitals.get("uric_acid"))
        bmi = self._as_float(vitals.get("bmi"))
        trig = self._as_float(vitals.get("triglyceride"))
        ldl = self._as_float(vitals.get("ldl"))
        total_chol = self._as_float(vitals.get("total_cholesterol"))
        egfr = self._as_float(vitals.get("egfr"))
        creatinine = self._as_float(vitals.get("creatinine"))

        scores: Dict[str, float] = {}
        for disease in patient.diseases:
            score = 1.0
            if disease == "高血压":
                if (systolic is not None and systolic >= 160) or (diastolic is not None and diastolic >= 100):
                    score += 4.0
                elif (systolic is not None and systolic >= 140) or (diastolic is not None and diastolic >= 90):
                    score += 2.5
            elif disease == "糖尿病":
                if fasting is not None and fasting >= 9.0:
                    score += 4.0
                elif fasting is not None and fasting >= 7.0:
                    score += 2.5
                if postprandial is not None and postprandial >= 13.0:
                    score += 3.0
                elif postprandial is not None and postprandial >= 11.1:
                    score += 1.5
            elif disease == "高尿酸血症":
                if uric is not None and uric >= 540:
                    score += 4.0
                elif uric is not None and uric >= 420:
                    score += 2.5
            elif disease == "肥胖症":
                if bmi is not None and bmi >= 32:
                    score += 3.5
                elif bmi is not None and bmi >= 28:
                    score += 2.0
            elif disease == "高脂血症":
                if (trig is not None and trig >= 2.3) or (ldl is not None and ldl >= 4.1) or (
                    total_chol is not None and total_chol >= 6.2
                ):
                    score += 2.5
            elif disease == "慢性肾病":
                if (egfr is not None and egfr < 60) or (creatinine is not None and creatinine > 110):
                    score += 3.0

            scores[disease] = round(score, 3)
        return scores

    @staticmethod
    def _detect_conflicts(disease_priority: List[str]) -> List[str]:
        diseases = set(disease_priority)
        notes: List[str] = []
        if {"糖尿病", "慢性肾病"} <= diseases:
            notes.append("糖尿病与慢性肾病并存：优先稳糖，其次控制蛋白负担。")
        if {"高血压", "高尿酸血症"} <= diseases:
            notes.append("高血压与高尿酸并存：优先限钠，兼顾低嘌呤。")
        if {"高脂血症", "糖尿病"} <= diseases:
            notes.append("糖脂代谢并存：优先控制精制碳水和饱和脂肪。")
        if {"肥胖症", "糖尿病"} <= diseases:
            notes.append("肥胖与糖尿病并存：总能量控制与血糖波动控制并行。")
        return notes

    @staticmethod
    def _build_nutrient_focus_weights(
        disease_priority: List[str],
        disease_scores: Dict[str, float],
    ) -> Dict[str, float]:
        disease_focus_map: Dict[str, Dict[str, float]] = {
            "高血压": {"钠": -1.6, "钾": 0.4, "膳食纤维": 0.3},
            "糖尿病": {"膳食纤维": 0.8, "蛋白质": -0.4, "脂肪": -0.2},
            "高脂血症": {"脂肪": -1.1, "胆固醇": -1.2, "膳食纤维": 0.5},
            "肥胖症": {"能量": -0.9, "脂肪": -0.7, "膳食纤维": 0.4},
            "高尿酸血症": {"蛋白质": -0.6, "脂肪": -0.3},
            "慢性肾病": {"蛋白质": -1.2, "钠": -0.8},
            "脂肪肝": {"脂肪": -0.9, "碳水化物": -0.5, "膳食纤维": 0.4},
            "高三甘油酯血症": {"脂肪": -1.1, "胆固醇": -1.0, "膳食纤维": 0.5},
            "贫血": {"铁": 0.9, "蛋白质": 0.3},
            "脾胃虚寒": {"膳食纤维": -0.2},
        }
        max_score = max(disease_scores.values()) if disease_scores else 1.0
        focus_weights: Dict[str, float] = {}
        for disease in disease_priority:
            disease_weight = 0.55 + (disease_scores.get(disease, 0.0) / max(max_score, 1e-6)) * 0.45
            for nutrient, weight in disease_focus_map.get(disease, {}).items():
                focus_weights[nutrient] = focus_weights.get(nutrient, 0.0) + weight * disease_weight
        return {k: round(v, 4) for k, v in focus_weights.items()}


@dataclass
class ReActConstraintAgent(ConstraintAgent):
    adapter: object | None = None

    @property
    def enabled(self) -> bool:
        settings = getattr(self.adapter, "settings", None)
        return bool(
            self.adapter
            and getattr(settings, "use_react_planner", False)
            and getattr(settings, "llm_chat_model", "")
        )

    def run(self, patient: PatientProfile) -> ConstraintPack:
        base_pack = super().run(patient)
        if not self.enabled:
            return base_pack
        try:
            revision = self._react_revision(patient, base_pack)
        except Exception as exc:
            logger.warning("react.constraint.fallback patient_id=%s detail=%s", patient.patient_id, exc)
            return base_pack
        return self._merge_revision(base_pack, revision)

    def _react_revision(
        self,
        patient: PatientProfile,
        base_pack: ConstraintPack,
    ) -> ConstraintReActRevision:
        assert self.adapter is not None
        patient_payload = patient.model_dump(mode="json")
        rule_payload = self._pack_payload(base_pack)
        prompt = (
            "你是慢病膳食推荐系统的约束ReAct agent。"
            "请先基于患者慢病、体征、过敏和偏好审查规则引擎给出的约束，再输出保守修正。"
            "只能补充安全相关的禁忌、冲突说明、营养关注权重，或收紧已知max_*硬限制；"
            "不要放宽规则，不要编造诊断，不要直接生成菜谱。"
            f"\n患者={json.dumps(patient_payload, ensure_ascii=False)}"
            f"\n规则引擎约束={json.dumps(rule_payload, ensure_ascii=False)}"
            "\n可用工具思路: rule_engine_result(已给出), conflict_check(多病共存), nutrition_estimator(能量与宏量营养目标)。"
        )
        return self.adapter.chat_json(
            schema_model=ConstraintReActRevision,
            user_prompt=prompt,
            system_prompt=(
                "你只输出JSON。你负责把患者画像转成安全、可检验、保守的饮食约束。"
                "修正必须能被下游查询agent和编排agent执行。"
            ),
            timeout_s=max(1, int(getattr(self.adapter.settings, "llm_graph_intent_timeout", 60))),
            max_retries=0,
            validation_retries=1,
        )

    @staticmethod
    def _pack_payload(pack: ConstraintPack) -> Dict[str, object]:
        return {
            "hard_limits": pack.hard_limits,
            "avoid_keywords": pack.avoid_keywords,
            "forbidden_items": pack.forbidden_items,
            "nutrition_targets": pack.nutrition_targets,
            "allergies": pack.allergies,
            "diseases": pack.diseases,
            "disease_priority": pack.disease_priority,
            "priority_summary": pack.priority_summary,
            "conflict_notes": pack.conflict_notes,
            "nutrient_focus_weights": pack.nutrient_focus_weights,
        }

    @classmethod
    def _merge_revision(
        cls,
        pack: ConstraintPack,
        revision: ConstraintReActRevision,
    ) -> ConstraintPack:
        hard_limits = dict(pack.hard_limits)
        for key, value in revision.hard_limit_overrides.items():
            if not key.startswith("max_"):
                continue
            try:
                numeric = float(value)
            except Exception:
                continue
            if numeric <= 0:
                continue
            current = hard_limits.get(key)
            hard_limits[key] = numeric if current is None else min(float(current), numeric)

        avoid_keywords = cls._merge_unique(pack.avoid_keywords, revision.add_avoid_keywords)
        forbidden_items = cls._merge_unique(pack.forbidden_items, revision.add_forbidden_items)
        conflict_notes = cls._merge_unique(pack.conflict_notes, revision.conflict_notes)

        focus_weights = dict(pack.nutrient_focus_weights)
        for nutrient, weight in revision.nutrient_focus_weights.items():
            try:
                numeric = float(weight)
            except Exception:
                continue
            if nutrient:
                focus_weights[nutrient] = round(numeric, 4)

        return ConstraintPack(
            hard_limits=hard_limits,
            avoid_keywords=avoid_keywords,
            forbidden_items=forbidden_items,
            nutrition_targets=pack.nutrition_targets,
            allergies=pack.allergies,
            diseases=pack.diseases,
            disease_priority=pack.disease_priority,
            disease_priority_scores=pack.disease_priority_scores,
            priority_summary=revision.priority_summary.strip() or pack.priority_summary,
            conflict_notes=conflict_notes,
            nutrient_focus_weights=focus_weights,
        )

    @staticmethod
    def _merge_unique(*groups: List[str]) -> List[str]:
        merged: List[str] = []
        for group in groups:
            for item in group:
                value = str(item or "").strip()
                if value:
                    merged.append(value)
        return list(dict.fromkeys(merged))
