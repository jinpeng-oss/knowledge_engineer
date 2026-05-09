from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Dict, List

from app.constants import MEAL_SLOTS
from app.retrieval.retriever import RetrievalBundle, RetrievedDish
from app.schemas import EvidenceItem, MealRecommendation, PatientProfile, PlanResponse


@dataclass
class PlannerAgent:
    def run(
        self,
        patient: PatientProfile,
        days: int,
        bundles_by_meal: Dict[str, RetrievalBundle],
        warnings: List[str] | None = None,
    ) -> PlanResponse:
        warnings = warnings or []
        used_counter: Dict[str, int] = defaultdict(int)
        ingredient_counter: Dict[str, int] = defaultdict(int)
        meals: List[MealRecommendation] = []

        for day in range(1, days + 1):
            for meal_slot in MEAL_SLOTS:
                bundle = bundles_by_meal.get(meal_slot)
                if bundle is None or len(bundle.dishes) == 0:
                    warnings.append(f"{meal_slot} 无足够候选菜品，已跳过")
                    continue

                chosen = self._choose_dish(bundle.dishes, used_counter, ingredient_counter)
                used_counter[chosen.dish.name] += 1
                for ingredient in chosen.dish.ingredients:
                    ingredient_counter[ingredient] += 1

                reasons = [
                    self._build_primary_reason(patient, chosen),
                    f"综合召回得分:{chosen.score:.4f}",
                    f"图谱路由:{chosen.route_scores.get('route_a_graph', 0.0):.4f}",
                    f"向量路由:{chosen.route_scores.get('route_b_vector', 0.0):.4f}",
                    f"记忆路由:{chosen.route_scores.get('route_d_memory', 0.0):.4f}",
                ]
                evidence = self._build_evidence(bundle, chosen)

                meals.append(
                    MealRecommendation(
                        day=day,
                        meal_slot=meal_slot,
                        dish_name=chosen.dish.name,
                        ingredients=chosen.dish.ingredients,
                        cooking_method=chosen.dish.cooking_method,
                        reasons=reasons,
                        nutrients=chosen.dish.nutrients,
                        evidence=evidence,
                    )
                )

        now = datetime.now(timezone.utc)
        plan_id = f"plan-{patient.patient_id}-{now.strftime('%Y%m%d%H%M%S')}"
        return PlanResponse(
            plan_id=plan_id,
            patient_id=patient.patient_id,
            created_at=now,
            updated_at=now,
            diseases=patient.diseases,
            meals=meals,
            warnings=warnings,
        )

    @staticmethod
    def _choose_dish(
        candidates: List[RetrievedDish],
        used_counter: Dict[str, int],
        ingredient_counter: Dict[str, int],
    ) -> RetrievedDish:
        max_repeat = 2
        eligible = [c for c in candidates if used_counter[c.dish.name] < max_repeat]
        candidate_pool = eligible if eligible else candidates

        best = None
        best_score = -1e9
        for candidate in candidate_pool:
            repeat_penalty = used_counter[candidate.dish.name] * 0.8
            ingredient_penalty = sum(min(ingredient_counter.get(ing, 0), 2) for ing in candidate.dish.ingredients) * 0.03
            score = candidate.score - repeat_penalty - ingredient_penalty
            if score > best_score:
                best = candidate
                best_score = score
        assert best is not None
        return best

    @staticmethod
    def _build_evidence(bundle: RetrievalBundle, selected: RetrievedDish) -> List[EvidenceItem]:
        evidence: List[EvidenceItem] = []
        graph_score = max(float(selected.route_scores.get("route_a_graph", 0.0)), 0.0)
        if graph_score > 0:
            graph_quote = f"菜品{selected.dish.name}与疾病推荐特征存在重合，图谱匹配分{graph_score:.4f}"
        else:
            graph_quote = f"菜品{selected.dish.name}未命中疾病推荐特征，图谱匹配分{graph_score:.4f}"

        evidence.append(
            EvidenceItem(
                source_type="graph",
                source_name="knowledge_graph",
                quote=graph_quote,
                relation_path="Disease<-SUITABLE_FOR-Feature<-HAS_FEATURE-Ingredient<-USES_INGREDIENT-Dish",
                confidence=round(min(graph_score, 1.0), 4),
            )
        )

        if bundle.evidence_hits:
            top = bundle.evidence_hits[0]
            evidence.append(
                EvidenceItem(
                    source_type="pdf",
                    source_name=top.metadata.get("source_name", "expert_consensus"),
                    quote=top.text[:220],
                    relation_path="EvidenceChunk-SUPPORTS-Disease",
                    confidence=max(top.score, 0.0),
                )
            )

        return evidence

    @staticmethod
    def _build_primary_reason(patient: PatientProfile, selected: RetrievedDish) -> str:
        disease_text = "、".join(patient.diseases) if patient.diseases else "慢病管理"
        ingredients = "、".join(selected.dish.ingredients[:2]) if selected.dish.ingredients else selected.dish.name
        cooking_method = selected.dish.cooking_method or "清淡烹调"

        nutrient = selected.dish.nutrients
        focus_metrics: List[str] = []
        diseases = patient.diseases

        if any("高血压" in d for d in diseases):
            if "钠" in nutrient:
                focus_metrics.append(f"钠{nutrient['钠']:.1f}")
        if any("糖尿病" in d for d in diseases):
            if "碳水化物" in nutrient:
                focus_metrics.append(f"碳水{nutrient['碳水化物']:.1f}")
            if "膳食纤维" in nutrient:
                focus_metrics.append(f"膳食纤维{nutrient['膳食纤维']:.1f}")
        if any(("高脂" in d) or ("肥胖" in d) or ("脂肪肝" in d) for d in diseases):
            if "脂肪" in nutrient:
                focus_metrics.append(f"脂肪{nutrient['脂肪']:.1f}")
            if "胆固醇" in nutrient:
                focus_metrics.append(f"胆固醇{nutrient['胆固醇']:.1f}")

        if not focus_metrics:
            for key, label in (("蛋白质", "蛋白质"), ("膳食纤维", "膳食纤维"), ("脂肪", "脂肪")):
                if key in nutrient:
                    focus_metrics.append(f"{label}{nutrient[key]:.1f}")
                if len(focus_metrics) >= 2:
                    break

        metric_text = "，".join(focus_metrics) if focus_metrics else "营养结构较均衡"
        return f"面向{disease_text}管理，优先选择{ingredients}并采用{cooking_method}；重点指标：{metric_text}。"
