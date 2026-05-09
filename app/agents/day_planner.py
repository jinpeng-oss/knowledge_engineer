from __future__ import annotations

from dataclasses import dataclass
from itertools import product
import json
import logging
from typing import Dict, List, Sequence

from pydantic import BaseModel, Field

from app.adapters.openai_compat import OpenAICompatibleAdapter
from app.agents.constraint import ConstraintAgent, ConstraintPack
from app.constants import MEAL_SLOTS, NUTRIENT_LIMIT_KEY
from app.diet_rules import (
    forbidden_exact_triggers,
    forbidden_text_replacements,
    violates_any_forbidden,
)
from app.retrieval.retriever import RetrievalBundle, RetrievedDish
from app.schemas import DishMeta, EvidenceItem, MealRecommendation, PatientProfile

logger = logging.getLogger(__name__)


class DayMealChoice(BaseModel):
    dish_name: str
    reason: str = ""
    evidence_ref: str = ""


class DayPlanChoice(BaseModel):
    breakfast: DayMealChoice
    lunch: DayMealChoice
    dinner: DayMealChoice


@dataclass
class DayPlanResult:
    meals: List[MealRecommendation]
    warnings: List[str]


@dataclass
class DayPlannerAgent:
    adapter: OpenAICompatibleAdapter
    constraint_agent: ConstraintAgent
    max_repeat_per_week: int = 1
    base_soft_tolerance: float = 0.10
    pool_size_per_slot: int = 20
    llm_candidates_per_slot: int = 8
    previous_day_repeat_penalty: float = 0.85
    weekly_repeat_penalty: float = 0.22
    mmr_relevance_weight: float = 0.72
    kg_repo: object | None = None

    def run_day(
        self,
        *,
        patient: PatientProfile,
        day: int,
        constraints: ConstraintPack,
        bundles_by_meal: Dict[str, RetrievalBundle],
        used_counter: Dict[str, int],
        history_meals: Sequence[MealRecommendation],
    ) -> DayPlanResult:
        warnings: List[str] = []
        previous_day_dishes = self._previous_day_dishes(day=day, history_meals=history_meals)
        disease_feature_set = self._safe_get_disease_features(patient.diseases)

        pools_by_slot, active_tolerance, pool_warnings = self._build_candidate_pools(
            day=day,
            constraints=constraints,
            bundles_by_meal=bundles_by_meal,
            used_counter=used_counter,
            previous_day_dishes=previous_day_dishes,
        )
        warnings.extend(pool_warnings)

        llm_choices = self._pick_with_llm(
            patient=patient,
            day=day,
            constraints=constraints,
            pools_by_slot=pools_by_slot,
            bundles_by_slot=bundles_by_meal,
            history_meals=history_meals,
            used_counter=used_counter,
            previous_day_dishes=previous_day_dishes,
        )

        (
            selected_by_slot,
            selected_reason,
            selected_evidence_ref,
            selection_warnings,
        ) = self._select_meal_choices(
            patient=patient,
            day=day,
            constraints=constraints,
            pools_by_slot=pools_by_slot,
            llm_choices=llm_choices,
            used_counter=used_counter,
            previous_day_dishes=previous_day_dishes,
        )
        warnings.extend(selection_warnings)
        repair_warnings = self._repair_selected_choices(
            patient=patient,
            day=day,
            constraints=constraints,
            pools_by_slot=pools_by_slot,
            selected_by_slot=selected_by_slot,
            selected_reason=selected_reason,
            selected_evidence_ref=selected_evidence_ref,
            previous_day_dishes=previous_day_dishes,
        )
        warnings.extend(repair_warnings)

        if active_tolerance > self.base_soft_tolerance:
            warnings.append(
                f"第{day}天已放宽软约束至{int(active_tolerance * 100)}%容忍度，以保证三餐可行。"
            )

        meals, build_warnings = self._build_meal_recommendations(
            patient=patient,
            day=day,
            constraints=constraints,
            bundles_by_meal=bundles_by_meal,
            selected_by_slot=selected_by_slot,
            selected_reason=selected_reason,
            selected_evidence_ref=selected_evidence_ref,
            used_counter=used_counter,
            disease_feature_set=disease_feature_set,
        )
        warnings.extend(build_warnings)

        self._apply_portion_scaled_nutrition(meals, constraints)
        self._sanitize_meal_output_reasons(meals, constraints)
        return DayPlanResult(meals=meals, warnings=warnings)

    @staticmethod
    def _previous_day_dishes(
        *,
        day: int,
        history_meals: Sequence[MealRecommendation],
    ) -> set[str]:
        previous_day = max(1, day - 1)
        return {meal.dish_name for meal in history_meals if int(meal.day) == previous_day}

    def _build_candidate_pools(
        self,
        *,
        day: int,
        constraints: ConstraintPack,
        bundles_by_meal: Dict[str, RetrievalBundle],
        used_counter: Dict[str, int],
        previous_day_dishes: set[str],
    ) -> tuple[Dict[str, List[RetrievedDish]], float, List[str]]:
        tolerance_steps = [self.base_soft_tolerance, 0.2, 0.3, 1.0]
        active_tolerance = tolerance_steps[-1]

        for tolerance in tolerance_steps:
            candidate_pools = self._candidate_pools_at_tolerance(
                constraints=constraints,
                bundles_by_meal=bundles_by_meal,
                used_counter=used_counter,
                soft_tolerance=tolerance,
                previous_day_dishes=previous_day_dishes,
            )
            if all(candidate_pools.get(slot) for slot in MEAL_SLOTS):
                return candidate_pools, tolerance, []

        fallback_pools = self._fallback_candidate_pools(
            constraints=constraints,
            bundles_by_meal=bundles_by_meal,
            used_counter=used_counter,
            previous_day_dishes=previous_day_dishes,
        )
        warnings = [f"第{day}天候选池不足，已仅保留可行候选并尝试继续生成。"]
        return fallback_pools, active_tolerance, warnings

    def _candidate_pools_at_tolerance(
        self,
        *,
        constraints: ConstraintPack,
        bundles_by_meal: Dict[str, RetrievalBundle],
        used_counter: Dict[str, int],
        soft_tolerance: float,
        previous_day_dishes: set[str],
    ) -> Dict[str, List[RetrievedDish]]:
        pools: Dict[str, List[RetrievedDish]] = {}
        for meal_slot in MEAL_SLOTS:
            bundle = bundles_by_meal.get(meal_slot)
            candidates = bundle.dishes if bundle else []
            pools[meal_slot] = self._filter_candidates(
                candidates=candidates,
                constraints=constraints,
                used_counter=used_counter,
                soft_tolerance=soft_tolerance,
                previous_day_dishes=previous_day_dishes,
            )
        return pools

    def _fallback_candidate_pools(
        self,
        *,
        constraints: ConstraintPack,
        bundles_by_meal: Dict[str, RetrievalBundle],
        used_counter: Dict[str, int],
        previous_day_dishes: set[str],
    ) -> Dict[str, List[RetrievedDish]]:
        pools: Dict[str, List[RetrievedDish]] = {}
        for meal_slot in MEAL_SLOTS:
            bundle = bundles_by_meal.get(meal_slot)
            candidates = bundle.dishes if bundle else []
            filtered = self._filter_candidates(
                candidates=candidates,
                constraints=constraints,
                used_counter=used_counter,
                soft_tolerance=1.0,
                previous_day_dishes=previous_day_dishes,
            )
            if filtered:
                pools[meal_slot] = filtered
                continue

            nutritionally_complete = [
                item for item in candidates
                if self._has_core_nutrients(item.dish.nutrients)
            ]
            fallback_pool = nutritionally_complete or list(candidates)
            pools[meal_slot] = list(fallback_pool[: max(1, min(8, self.pool_size_per_slot))])
        return pools

    def _select_meal_choices(
        self,
        *,
        patient: PatientProfile,
        day: int,
        constraints: ConstraintPack,
        pools_by_slot: Dict[str, List[RetrievedDish]],
        llm_choices: Dict[str, Dict[str, str]],
        used_counter: Dict[str, int],
        previous_day_dishes: set[str],
    ) -> tuple[Dict[str, RetrievedDish], Dict[str, str], Dict[str, str], List[str]]:
        warnings: List[str] = []
        selected_by_slot: Dict[str, RetrievedDish] = {}
        selected_reason: Dict[str, str] = {}
        selected_evidence_ref: Dict[str, str] = {}
        llm_preferred_by_slot: Dict[str, RetrievedDish] = {}

        for meal_slot in MEAL_SLOTS:
            pool = pools_by_slot.get(meal_slot, [])
            if not pool:
                warnings.append(f"第{day}天{meal_slot}无满足硬约束的候选。")
                continue

            llm_preferred_by_slot[meal_slot] = self._resolve_choice_from_llm(pool, llm_choices.get(meal_slot))

        optimized_by_slot = self._optimize_daily_combination(
            pools_by_slot=pools_by_slot,
            preferred_by_slot=llm_preferred_by_slot,
            constraints=constraints,
            used_counter=used_counter,
            previous_day_dishes=previous_day_dishes,
        )

        used_today: set[str] = set()
        weekly_blocked = {
            dish_name
            for dish_name, count in used_counter.items()
            if count >= self.max_repeat_per_week
        }

        for meal_slot in MEAL_SLOTS:
            pool = pools_by_slot.get(meal_slot, [])
            if not pool:
                continue

            preferred = llm_preferred_by_slot.get(meal_slot) or pool[0]
            chosen = optimized_by_slot.get(meal_slot) or preferred
            chosen = self._avoid_repeated_choice(
                chosen=chosen,
                pool=pool,
                used_counter=used_counter,
                used_today=used_today,
                weekly_blocked=weekly_blocked,
                previous_day_dishes=previous_day_dishes,
            )
            used_today.add(chosen.dish.name)
            selected_by_slot[meal_slot] = chosen
            llm_reason = (llm_choices.get(meal_slot) or {}).get("reason", "")
            if preferred.dish.name != chosen.dish.name:
                llm_reason = ""
            selected_reason[meal_slot] = self._final_reason(
                patient=patient,
                constraints=constraints,
                picked=chosen,
                llm_reason=llm_reason,
            )
            selected_evidence_ref[meal_slot] = (llm_choices.get(meal_slot) or {}).get("evidence_ref", "")

        return selected_by_slot, selected_reason, selected_evidence_ref, warnings

    def _repair_selected_choices(
        self,
        *,
        patient: PatientProfile,
        day: int,
        constraints: ConstraintPack,
        pools_by_slot: Dict[str, List[RetrievedDish]],
        selected_by_slot: Dict[str, RetrievedDish],
        selected_reason: Dict[str, str],
        selected_evidence_ref: Dict[str, str],
        previous_day_dishes: set[str],
    ) -> List[str]:
        warnings: List[str] = []
        selected_names = {item.dish.name for item in selected_by_slot.values()}
        for meal_slot, selected in list(selected_by_slot.items()):
            valid, reasons = self.constraint_agent.validate_dish(selected.dish, constraints)
            if valid:
                continue

            replacement = None
            for candidate in pools_by_slot.get(meal_slot, []):
                candidate_valid, _ = self.constraint_agent.validate_dish(candidate.dish, constraints)
                if not candidate_valid:
                    continue
                if candidate.dish.name in selected_names and candidate.dish.name != selected.dish.name:
                    continue
                replacement = candidate
                if candidate.dish.name not in previous_day_dishes:
                    break

            if replacement is None:
                warnings.append(f"第{day}天{meal_slot}-{selected.dish.name}触发约束: {';'.join(reasons)}")
                continue

            selected_names.discard(selected.dish.name)
            selected_names.add(replacement.dish.name)
            selected_by_slot[meal_slot] = replacement
            selected_reason[meal_slot] = self._rule_reason_from_dish(patient, constraints, replacement)
            selected_evidence_ref[meal_slot] = ""
            warnings.append(
                f"第{day}天{meal_slot}已将触发约束的{selected.dish.name}替换为{replacement.dish.name}。"
            )
        return warnings

    def _optimize_daily_combination(
        self,
        *,
        pools_by_slot: Dict[str, List[RetrievedDish]],
        preferred_by_slot: Dict[str, RetrievedDish],
        constraints: ConstraintPack,
        used_counter: Dict[str, int],
        previous_day_dishes: set[str],
    ) -> Dict[str, RetrievedDish]:
        if not constraints.nutrition_targets:
            return dict(preferred_by_slot)
        if any(not pools_by_slot.get(slot) for slot in MEAL_SLOTS):
            return dict(preferred_by_slot)

        combo_candidate_limit = max(self.llm_candidates_per_slot, self.pool_size_per_slot)
        slot_candidates = {
            slot: list(pools_by_slot.get(slot, [])[: max(1, combo_candidate_limit)])
            for slot in MEAL_SLOTS
        }
        targets = self._nutrition_target_midpoints(constraints)
        if not targets:
            return dict(preferred_by_slot)

        best_combo: tuple[RetrievedDish, ...] | None = None
        best_score = -1e18
        for combo in product(*(slot_candidates[slot] for slot in MEAL_SLOTS)):
            names = [item.dish.name for item in combo]
            if len(set(names)) < len(names):
                continue

            score = 0.0
            for slot, item in zip(MEAL_SLOTS, combo):
                score += self._candidate_rank_score(
                    item=item,
                    used_counter=used_counter,
                    previous_day_dishes=previous_day_dishes,
                    constraints=constraints,
                )
                preferred = preferred_by_slot.get(slot)
                if preferred and preferred.dish.name == item.dish.name:
                    score += 0.55
                if used_counter.get(item.dish.name, 0) >= self.max_repeat_per_week:
                    score -= 2.0

            nutrition_error = self._projected_day_nutrition_error(combo, constraints)
            score -= 16.0 * nutrition_error
            if score > best_score:
                best_score = score
                best_combo = combo

        if best_combo is None:
            return dict(preferred_by_slot)
        return {slot: item for slot, item in zip(MEAL_SLOTS, best_combo)}

    def _projected_day_nutrition_error(
        self,
        combo: Sequence[RetrievedDish],
        constraints: ConstraintPack,
    ) -> float:
        projected = {key: 0.0 for key in ("能量", "碳水化物", "蛋白质", "脂肪")}
        targets = self._nutrition_target_midpoints(constraints)
        if not targets:
            return 0.0

        slot_weights = {"早餐": 0.20, "午餐": 0.40, "晚餐": 0.40}
        for slot, item in zip(MEAL_SLOTS, combo):
            nutrients = dict(item.dish.nutrients or {})
            energy = self._ensure_energy(nutrients)
            portion_g = self._recommended_portion_g(
                meal_slot=slot,
                nutrients=nutrients,
                energy=energy,
                targets=targets,
                meal_weight=slot_weights.get(slot, 1.0 / len(MEAL_SLOTS)),
                fallback_weight=1.0 / len(MEAL_SLOTS),
            )
            scaled = self._scale_nutrients(nutrients, portion_g)
            for key in projected:
                projected[key] += float(scaled.get(key, 0.0) or 0.0)

        weighted_errors: List[float] = []
        weights: List[float] = []
        for nutrient in ("能量", "碳水化物", "蛋白质", "脂肪"):
            if nutrient not in constraints.nutrition_targets:
                continue
            target = constraints.nutrition_targets[nutrient]
            error = self._nutrition_interval_error(projected[nutrient], target)
            weight = self._nutrition_error_weight(
                nutrient=nutrient,
                value=projected[nutrient],
                target=target,
            )
            weighted_errors.append(error * weight)
            weights.append(weight)
        return sum(weighted_errors) / sum(weights) if weights else 0.0

    @classmethod
    def _nutrition_error_weight(cls, *, nutrient: str, value: float, target: object) -> float:
        direction = cls._nutrition_interval_direction(value, target)
        if nutrient == "蛋白质" and direction == "over":
            return 3.0
        if nutrient == "碳水化物" and direction == "under":
            return 2.2
        if nutrient == "能量" and direction == "under":
            return 1.6
        if nutrient == "脂肪" and direction == "over":
            return 1.5
        if nutrient == "脂肪" and direction == "under":
            return 1.8
        return 1.0

    @staticmethod
    def _nutrition_interval_direction(value: float, target: object) -> str:
        if isinstance(target, (list, tuple)) and len(target) >= 2:
            try:
                low = float(target[0])
                high = float(target[1])
            except Exception:
                return "ok"
            if value < low:
                return "under"
            if value > high:
                return "over"
        return "ok"

    @staticmethod
    def _nutrition_interval_error(value: float, target: object) -> float:
        if isinstance(target, (list, tuple)) and len(target) >= 2:
            try:
                low = float(target[0])
                high = float(target[1])
            except Exception:
                return 0.0
            if low <= value <= high:
                return 0.0
            if value < low:
                return abs(low - value) / max(low, 1e-9)
            return abs(value - high) / max(high, 1e-9)
        try:
            ref = float(str(target).strip())
        except Exception:
            return 0.0
        return abs(value - ref) / max(ref, 1e-9)

    def _avoid_repeated_choice(
        self,
        *,
        chosen: RetrievedDish,
        pool: Sequence[RetrievedDish],
        used_counter: Dict[str, int],
        used_today: set[str],
        weekly_blocked: set[str],
        previous_day_dishes: set[str],
    ) -> RetrievedDish:
        if chosen.dish.name in weekly_blocked:
            chosen = self._fallback_pick(
                pool,
                used_counter=used_counter,
                blocked=used_today | weekly_blocked,
                avoid=previous_day_dishes,
            )
        if chosen.dish.name in used_today:
            chosen = self._fallback_pick(
                pool,
                used_counter=used_counter,
                blocked=used_today | weekly_blocked,
                avoid=previous_day_dishes,
            )
        if chosen.dish.name in previous_day_dishes:
            alternative = self._fallback_pick(
                pool,
                used_counter=used_counter,
                blocked=used_today | weekly_blocked,
                avoid=previous_day_dishes,
            )
            if alternative.dish.name not in previous_day_dishes:
                chosen = alternative
        return chosen

    def _build_meal_recommendations(
        self,
        *,
        patient: PatientProfile,
        day: int,
        constraints: ConstraintPack,
        bundles_by_meal: Dict[str, RetrievalBundle],
        selected_by_slot: Dict[str, RetrievedDish],
        selected_reason: Dict[str, str],
        selected_evidence_ref: Dict[str, str],
        used_counter: Dict[str, int],
        disease_feature_set: set[str],
    ) -> tuple[List[MealRecommendation], List[str]]:
        meals: List[MealRecommendation] = []
        warnings: List[str] = []
        for meal_slot in MEAL_SLOTS:
            selected = selected_by_slot.get(meal_slot)
            if selected is None:
                warnings.append(f"第{day}天{meal_slot}生成失败，已跳过。")
                continue

            used_counter[selected.dish.name] = used_counter.get(selected.dish.name, 0) + 1
            meals.append(
                self._build_meal_recommendation(
                    patient=patient,
                    day=day,
                    meal_slot=meal_slot,
                    constraints=constraints,
                    selected=selected,
                    bundle=bundles_by_meal.get(meal_slot),
                    reason_text=selected_reason.get(meal_slot, ""),
                    llm_evidence_ref=selected_evidence_ref.get(meal_slot, ""),
                    disease_feature_set=disease_feature_set,
                )
            )
        return meals, warnings

    def _build_meal_recommendation(
        self,
        *,
        patient: PatientProfile,
        day: int,
        meal_slot: str,
        constraints: ConstraintPack,
        selected: RetrievedDish,
        bundle: RetrievalBundle | None,
        reason_text: str,
        llm_evidence_ref: str,
        disease_feature_set: set[str],
    ) -> MealRecommendation:
        evidence = self._build_evidence(selected=selected, bundle=bundle)
        reasons = self._selection_reasons(
            patient=patient,
            constraints=constraints,
            selected=selected,
            reason_text=reason_text,
            llm_evidence_ref=llm_evidence_ref,
            evidence=evidence,
        )
        return MealRecommendation(
            day=day,
            meal_slot=meal_slot,  # type: ignore[arg-type]
            dish_name=selected.dish.name,
            ingredients=selected.dish.ingredients,
            cooking_method=selected.dish.cooking_method,
            reasons=reasons,
            nutrients=selected.dish.nutrients,
            dish_meta=self._build_dish_meta(
                selected.dish,
                disease_feature_set=disease_feature_set,
            ),
            scoring=self._meal_scoring(selected),
            evidence=evidence,
        )

    def _selection_reasons(
        self,
        *,
        patient: PatientProfile,
        constraints: ConstraintPack,
        selected: RetrievedDish,
        reason_text: str,
        llm_evidence_ref: str,
        evidence: Sequence[EvidenceItem],
    ) -> List[str]:
        technical_reason = self._build_technical_reason(
            patient=patient,
            constraints=constraints,
            picked=selected,
        )
        reasons = [reason_text]
        if technical_reason:
            reasons.append(technical_reason)

        # Evidence stays attached structurally; keeping snippets out of reasons
        # avoids accidental forbidden-keyword hits from guideline text.
        _ = self._summarize_evidence(
            evidence=evidence,
            llm_evidence_ref=llm_evidence_ref,
        )
        reasons = [self._sanitize_reason_text(reason, constraints) for reason in reasons]
        return [reason for reason in reasons if reason]

    @staticmethod
    def _meal_scoring(selected: RetrievedDish) -> Dict[str, float]:
        return {
            "final": round(float(selected.score), 6),
            "graph": round(float(selected.route_scores.get("route_a_graph", 0.0)), 6),
            "vector": round(float(selected.route_scores.get("route_b_vector", 0.0)), 6),
            "memory": round(float(selected.route_scores.get("route_d_memory", 0.0)), 6),
        }

    def _safe_get_disease_features(self, diseases: List[str]) -> set[str]:
        if not self.kg_repo or not hasattr(self.kg_repo, "get_disease_recommended_features"):
            return set()
        try:
            values = getattr(self.kg_repo, "get_disease_recommended_features")(diseases)
            return set(values or [])
        except Exception:
            logger.exception("day.planner.disease_features.failed")
            return set()

    def _build_dish_meta(self, dish, *, disease_feature_set: set[str]) -> DishMeta:
        ingredient_categories: List[str] = []
        seasons: List[str] = []
        dish_features: set[str] = set()

        if self.kg_repo and hasattr(self.kg_repo, "catalog"):
            try:
                catalog = getattr(self.kg_repo, "catalog")
                ingredients = getattr(catalog, "ingredients", {})
                for ingredient_name in dish.ingredients:
                    ingredient = ingredients.get(ingredient_name)
                    if not ingredient:
                        continue
                    if ingredient.category:
                        ingredient_categories.append(str(ingredient.category).strip())
                    if ingredient.season:
                        seasons.extend([item.strip() for item in str(ingredient.season).split("、") if item.strip()])
            except Exception:
                logger.exception("day.planner.dish_meta.catalog.failed")

        if self.kg_repo and hasattr(self.kg_repo, "get_dish_feature_set"):
            try:
                values = getattr(self.kg_repo, "get_dish_feature_set")(dish)
                dish_features = set(values or [])
            except Exception:
                logger.exception("day.planner.dish_meta.features.failed")

        matched_features = sorted(disease_feature_set & dish_features)
        return DishMeta(
            dish_category=(dish.dish_category or "").strip() or None,
            region=(dish.region or "").strip() or None,
            meal_slots=list(dish.meal_slots or []),
            contraindication_conditions=list(getattr(dish, "contraindication_conditions", []) or []),
            ingredient_categories=list(dict.fromkeys([x for x in ingredient_categories if x])),
            seasons=list(dict.fromkeys([x for x in seasons if x])),
            matched_features=matched_features[:8],
            matched_feature_count=len(matched_features),
        )

    def _filter_candidates(
        self,
        *,
        candidates: Sequence[RetrievedDish],
        constraints: ConstraintPack,
        used_counter: Dict[str, int],
        soft_tolerance: float,
        previous_day_dishes: set[str],
    ) -> List[RetrievedDish]:
        strict: List[RetrievedDish] = []
        relaxed_repeat: List[RetrievedDish] = []
        for candidate in candidates:
            valid, _ = self.constraint_agent.validate_dish(candidate.dish, constraints)
            if not valid:
                continue
            if constraints.nutrition_targets and not self._has_core_nutrients(candidate.dish.nutrients):
                continue
            soft_ratio = self._soft_violation_ratio(candidate, constraints)
            if soft_ratio > soft_tolerance and soft_tolerance < 1.0:
                continue

            if used_counter.get(candidate.dish.name, 0) < self.max_repeat_per_week:
                strict.append(candidate)
            else:
                relaxed_repeat.append(candidate)

        if strict:
            strict.sort(
                key=lambda item: self._candidate_rank_score(
                    item=item,
                    used_counter=used_counter,
                    previous_day_dishes=previous_day_dishes,
                    constraints=constraints,
                ),
                reverse=True,
            )
            return self._diversity_rerank(
                candidates=strict,
                used_counter=used_counter,
                previous_day_dishes=previous_day_dishes,
                constraints=constraints,
                limit=self.pool_size_per_slot,
            )

        relaxed_repeat.sort(
            key=lambda item: self._candidate_rank_score(
                item=item,
                used_counter=used_counter,
                previous_day_dishes=previous_day_dishes,
                constraints=constraints,
            ),
            reverse=True,
        )
        return self._diversity_rerank(
            candidates=relaxed_repeat,
            used_counter=used_counter,
            previous_day_dishes=previous_day_dishes,
            constraints=constraints,
            limit=self.pool_size_per_slot,
        )

    def _pick_with_llm(
        self,
        *,
        patient: PatientProfile,
        day: int,
        constraints: ConstraintPack,
        pools_by_slot: Dict[str, List[RetrievedDish]],
        bundles_by_slot: Dict[str, RetrievalBundle],
        history_meals: Sequence[MealRecommendation],
        used_counter: Dict[str, int],
        previous_day_dishes: set[str],
    ) -> Dict[str, Dict[str, str]]:
        if not self.adapter.settings.llm_chat_model:
            return {}

        prompt = self._day_choice_prompt(
            patient=patient,
            day=day,
            constraints=constraints,
            pools_by_slot=pools_by_slot,
            bundles_by_slot=bundles_by_slot,
            history_meals=history_meals,
            used_counter=used_counter,
            previous_day_dishes=previous_day_dishes,
        )
        try:
            result = self.adapter.chat_json(
                schema_model=DayPlanChoice,
                user_prompt=prompt,
                system_prompt=(
                    "你是慢病食养日配餐规划师。"
                    "你必须只从候选池中选菜，优先保证禁忌/过敏安全、减少重复，并兼顾疾病适配和营养平衡。"
                    "若存在可行替代项，不得选择历史菜单或昨天已出现的同名菜品。"
                    "理由风格：像营养师对患者的简短解释，真实、温和、具体。"
                    "理由不得提及禁忌词本身，不要用“不含/避免/限制”描述禁忌。"
                    "禁止使用“针对XX，结合XX与当前体征，重点关注营养均衡”这类套话。"
                ),
                timeout_s=max(1, int(self.adapter.settings.llm_day_planner_timeout)),
                max_retries=0,
                validation_retries=1,
            )
            return {
                "早餐": result.breakfast.model_dump(mode="json"),
                "午餐": result.lunch.model_dump(mode="json"),
                "晚餐": result.dinner.model_dump(mode="json"),
            }
        except Exception as exc:
            logger.warning(
                "day.planner.llm_fallback day=%s reason=llm_failed detail=%s",
                day,
                exc,
            )
            return {}

    def _day_choice_prompt(
        self,
        *,
        patient: PatientProfile,
        day: int,
        constraints: ConstraintPack,
        pools_by_slot: Dict[str, List[RetrievedDish]],
        bundles_by_slot: Dict[str, RetrievalBundle],
        history_meals: Sequence[MealRecommendation],
        used_counter: Dict[str, int],
        previous_day_dishes: set[str],
    ) -> str:
        slot_payload = self._llm_slot_payload(
            pools_by_slot=pools_by_slot,
            bundles_by_slot=bundles_by_slot,
        )
        history_summary = self._history_menu_summary(history_meals)
        vital_signs = self._visible_vital_signs(patient)
        yesterday_menu = list(previous_day_dishes)
        return (
            f"患者信息: 慢病={patient.diseases}, 补充病症关键词={getattr(patient, 'unrecognized_diseases', [])}, "
            f"症状={patient.symptoms}, 过敏={patient.allergies}, "
            f"偏好食材={patient.preferences.preferred_ingredients}, 不喜欢食材={patient.preferences.disliked_ingredients}, "
            f"不喜欢菜品={patient.preferences.disliked_dishes}。\n"
            f"体征数据={json.dumps(vital_signs, ensure_ascii=False)}。\n"
            f"需规避项={constraints.forbidden_items}; 营养目标(日均)="
            f"{json.dumps(constraints.nutrition_targets, ensure_ascii=False)}; 疾病优先级={constraints.priority_summary}。\n"
            f"今天是第{day}天。历史菜单={json.dumps(history_summary, ensure_ascii=False)}。\n"
            f"昨天已安排菜品={json.dumps(yesterday_menu, ensure_ascii=False)}。\n"
            f"已使用次数={json.dumps(used_counter, ensure_ascii=False)}。\n"
            f"候选池={json.dumps(slot_payload, ensure_ascii=False)}。\n"
            "请在候选池中各选一道早餐/午餐/晚餐，优先参考evidence_context里的内容；若有可替代项，避免与昨天重复同一道菜。"
            "选择顺序: 先排除需规避项和过敏，再避免历史同名菜重复，再确保覆盖全部慢病，再优先选择macro_data_complete=true且能接近日均营养目标的组合。"
            "理由请写成用户能直接看懂的自然口吻，1句即可，避免技术术语和模板化句式。"
            "理由中不要出现需规避项原词、禁忌同义词，也不要写“不含/避免/限制/低/控+禁忌词”的否定式说明。"
            "若有可靠营养数值可引用1-2个；若数值缺失，不要硬写0.0。"
        )

    def _llm_slot_payload(
        self,
        *,
        pools_by_slot: Dict[str, List[RetrievedDish]],
        bundles_by_slot: Dict[str, RetrievalBundle],
    ) -> Dict[str, List[dict]]:
        slot_payload: Dict[str, List[dict]] = {}
        for slot in MEAL_SLOTS:
            bundle = bundles_by_slot.get(slot)
            slot_payload[slot] = [
                {
                    "dish_name": item.dish.name,
                    "description": (item.dish.description or "")[:100],
                    "ingredients": item.dish.ingredients[:4],
                    "cooking_method": item.dish.cooking_method,
                    "score": round(float(item.score), 4),
                    "nutrients": self._all_nutrients(item.dish.nutrients),
                    "macro_data_complete": self._has_core_nutrients(item.dish.nutrients),
                    "evidence_context": self._llm_evidence_context(bundle),
                }
                for item in pools_by_slot.get(slot, [])[: self.llm_candidates_per_slot]
            ]
        return slot_payload

    @staticmethod
    def _llm_evidence_context(bundle: RetrievalBundle | None) -> List[dict]:
        evidence_context: List[dict] = []
        if bundle is not None and bundle.evidence_hits:
            for hit in bundle.evidence_hits[:2]:
                source_name = (hit.metadata or {}).get("source_name", "evidence")
                evidence_context.append(
                    {
                        "source": source_name,
                        "snippet": (hit.text or "")[:90],
                    }
                )
        elif bundle is not None and bundle.raw_evidence_chunks:
            for chunk in bundle.raw_evidence_chunks[:1]:
                evidence_context.append(
                    {
                        "source": chunk.source_name,
                        "snippet": (chunk.text or "")[:90],
                    }
                )
        return evidence_context

    @staticmethod
    def _history_menu_summary(history_meals: Sequence[MealRecommendation]) -> Dict[str, List[str]]:
        history_days: Dict[int, List[str]] = {}
        for meal in history_meals:
            history_days.setdefault(meal.day, []).append(f"{meal.meal_slot}:{meal.dish_name}")
        return {str(day_idx): rows for day_idx, rows in sorted(history_days.items())}

    @staticmethod
    def _visible_vital_signs(patient: PatientProfile) -> Dict[str, object]:
        return {
            k: v
            for k, v in patient.vital_signs.items()
            if v not in (None, "", "null") and not str(k).startswith("_")
        }

    @staticmethod
    def _resolve_choice_from_llm(
        pool: Sequence[RetrievedDish],
        llm_choice: Dict[str, str] | None,
    ) -> RetrievedDish:
        if llm_choice:
            name = (llm_choice.get("dish_name") or "").strip()
            if name:
                for item in pool:
                    if item.dish.name == name or name in item.dish.name or item.dish.name in name:
                        return item
        return pool[0]

    def _fallback_pick(
        self,
        pool: Sequence[RetrievedDish],
        *,
        used_counter: Dict[str, int],
        blocked: set[str],
        avoid: set[str] | None = None,
    ) -> RetrievedDish:
        avoid = avoid or set()
        best = pool[0]
        best_score = -1e18
        for item in pool:
            if item.dish.name in blocked:
                continue
            score = float(item.score)
            score -= self.weekly_repeat_penalty * used_counter.get(item.dish.name, 0)
            if item.dish.name in avoid:
                score -= self.previous_day_repeat_penalty
            if score > best_score:
                best = item
                best_score = score
        return best

    def _candidate_rank_score(
        self,
        *,
        item: RetrievedDish,
        used_counter: Dict[str, int],
        previous_day_dishes: set[str],
        constraints: ConstraintPack,
    ) -> float:
        score = float(item.score)
        score -= self.weekly_repeat_penalty * used_counter.get(item.dish.name, 0)
        if item.dish.name in previous_day_dishes:
            score -= self.previous_day_repeat_penalty
        score += self._focus_adjustment(item, constraints)
        if constraints.nutrition_targets:
            macro_present = sum(
                1
                for key in ("能量", "碳水化物", "蛋白质", "脂肪")
                if float(item.dish.nutrients.get(key, 0.0)) > 0.0
            )
            score += 0.4 * macro_present
            if macro_present < 4:
                score -= 1.8 * (4 - macro_present)
        return score

    def _focus_adjustment(self, item: RetrievedDish, constraints: ConstraintPack) -> float:
        if not constraints.nutrient_focus_weights:
            return 0.0
        adjust = 0.0
        for nutrient, weight in constraints.nutrient_focus_weights.items():
            value = float(item.dish.nutrients.get(nutrient, 0.0))
            normalized = min(max(value, 0.0), 120.0) / 100.0
            adjust += weight * normalized
        return round(adjust * 0.18, 6)

    def _apply_portion_scaled_nutrition(
        self,
        meals: List[MealRecommendation],
        constraints: ConstraintPack,
    ) -> None:
        if not meals or not constraints.nutrition_targets:
            return

        targets = self._nutrition_target_midpoints(constraints)
        if not targets:
            return

        fallback_weight = 1.0 / max(len(meals), 1)
        meal_weights = self._normalized_meal_weights(meals)
        for meal, weight in zip(meals, meal_weights):
            nutrients = dict(meal.nutrients or {})
            energy = self._ensure_energy(nutrients)
            portion_g = self._recommended_portion_g(
                meal_slot=str(meal.meal_slot),
                nutrients=nutrients,
                energy=energy,
                targets=targets,
                meal_weight=weight,
                fallback_weight=fallback_weight,
            )
            scaled_nutrients = self._scale_nutrients(nutrients, portion_g)
            if scaled_nutrients:
                meal.nutrients = scaled_nutrients
            meal.scoring["portion_g"] = round(portion_g, 1)
            meal.scoring["nutrition_scaled_from_dish"] = 1.0
            portion_text = f"建议份量约{int(round(portion_g / 10.0) * 10)}g。"
            if portion_text not in meal.reasons:
                meal.reasons.append(portion_text)

    def _sanitize_meal_output_reasons(
        self,
        meals: Sequence[MealRecommendation],
        constraints: ConstraintPack,
    ) -> None:
        for meal in meals:
            cleaned = [
                self._sanitize_reason_text(reason, constraints)
                for reason in (meal.reasons or [])
            ]
            meal.reasons = [reason for reason in cleaned if reason]

            reason_text = " ".join(meal.reasons)
            violated, forbidden, hit = violates_any_forbidden(reason_text, constraints.forbidden_items)
            if violated:
                meal.reasons = [
                    self._force_remove_forbidden_hit(reason, forbidden=forbidden, hit=hit, constraints=constraints)
                    for reason in meal.reasons
                ]
                meal.reasons = [reason for reason in meal.reasons if reason]

    def _force_remove_forbidden_hit(
        self,
        reason: str,
        *,
        forbidden: str,
        hit: str,
        constraints: ConstraintPack,
    ) -> str:
        text = reason
        for trigger in sorted(forbidden_exact_triggers(forbidden), key=len, reverse=True):
            if trigger:
                text = text.replace(trigger, "")
        if hit:
            text = text.replace(hit, "")
        return self._sanitize_reason_text(text, constraints)

    def _nutrition_target_midpoints(self, constraints: ConstraintPack) -> Dict[str, float]:
        targets = {
            nutrient: self._target_midpoint(raw_target)
            for nutrient, raw_target in constraints.nutrition_targets.items()
        }
        return {
            nutrient: value
            for nutrient, value in targets.items()
            if value is not None and value > 0
        }

    @staticmethod
    def _normalized_meal_weights(meals: Sequence[MealRecommendation]) -> List[float]:
        slot_weights = {"早餐": 0.20, "午餐": 0.40, "晚餐": 0.40}
        fallback_weight = 1.0 / max(len(meals), 1)
        raw_weights = [slot_weights.get(str(meal.meal_slot), fallback_weight) for meal in meals]
        total_weight = sum(raw_weights) or 1.0
        return [value / total_weight for value in raw_weights]

    @staticmethod
    def _ensure_energy(nutrients: Dict[str, float]) -> float:
        energy = float(nutrients.get("能量", 0.0) or 0.0)
        if energy > 0.0:
            return energy
        energy = (
            4.0 * float(nutrients.get("碳水化物", 0.0) or 0.0)
            + 4.0 * float(nutrients.get("蛋白质", 0.0) or 0.0)
            + 9.0 * float(nutrients.get("脂肪", 0.0) or 0.0)
        )
        if energy > 0.0:
            nutrients["能量"] = round(energy, 3)
        return energy

    def _recommended_portion_g(
        self,
        *,
        meal_slot: str,
        nutrients: Dict[str, float],
        energy: float,
        targets: Dict[str, float],
        meal_weight: float,
        fallback_weight: float,
    ) -> float:
        slot_weights = {"早餐": 0.20, "午餐": 0.40, "晚餐": 0.40}
        target_energy = float(targets.get("能量", 0.0) or 0.0) * meal_weight
        if energy > 0.0 and target_energy > 0.0:
            portion_g = max(150.0, min(650.0, target_energy / energy * 100.0))
        elif energy > 0.0:
            portion_g = max(150.0, min(650.0, 250.0))
        else:
            macro_total = sum(float(nutrients.get(key, 0.0) or 0.0) for key in ("碳水化物", "蛋白质", "脂肪"))
            if macro_total > 0:
                portion_g = max(150.0, min(650.0, macro_total * 3.2))
            else:
                portion_g = max(150.0, min(520.0, 320.0 * slot_weights.get(str(meal_slot), fallback_weight)))
        return self._round_portion_g(portion_g)

    @staticmethod
    def _scale_nutrients(nutrients: Dict[str, float], portion_g: float) -> Dict[str, float]:
        scale = portion_g / 100.0
        scaled_nutrients: Dict[str, float] = {}
        for nutrient, value in nutrients.items():
            try:
                numeric = float(value)
            except Exception:
                continue
            scaled_nutrients[nutrient] = round(numeric * scale, 3)
        return scaled_nutrients

    @staticmethod
    def _round_portion_g(portion_g: float) -> float:
        rounded = round(float(portion_g) / 25.0) * 25.0
        return max(150.0, min(650.0, rounded))

    @staticmethod
    def _has_core_nutrients(nutrients: Dict[str, float]) -> bool:
        if not nutrients:
            return False
        carbs = float(nutrients.get("碳水化物", 0.0) or 0.0)
        protein = float(nutrients.get("蛋白质", 0.0) or 0.0)
        fat = float(nutrients.get("脂肪", 0.0) or 0.0)
        energy = float(nutrients.get("能量", 0.0) or 0.0)
        if energy <= 0.0 and any(value > 0.0 for value in (carbs, protein, fat)):
            energy = 4.0 * carbs + 4.0 * protein + 9.0 * fat
        return energy > 0.0 and carbs > 0.0 and protein > 0.0 and fat > 0.0

    @staticmethod
    def _target_midpoint(value: object) -> float | None:
        if isinstance(value, (list, tuple)) and len(value) >= 2:
            try:
                return (float(value[0]) + float(value[1])) / 2.0
            except Exception:
                return None
        try:
            return float(str(value).strip())
        except Exception:
            return None

    def _diversity_rerank(
        self,
        *,
        candidates: Sequence[RetrievedDish],
        used_counter: Dict[str, int],
        previous_day_dishes: set[str],
        constraints: ConstraintPack,
        limit: int,
    ) -> List[RetrievedDish]:
        if not candidates:
            return []
        if len(candidates) <= 2:
            return list(candidates[:limit])

        selected: List[RetrievedDish] = []
        remaining = list(candidates)
        relevance_weight = min(max(self.mmr_relevance_weight, 0.5), 0.92)
        diversity_weight = 1.0 - relevance_weight

        while remaining and len(selected) < limit:
            best_idx = 0
            best_score = -1e18
            for idx, item in enumerate(remaining):
                relevance = self._candidate_rank_score(
                    item=item,
                    used_counter=used_counter,
                    previous_day_dishes=previous_day_dishes,
                    constraints=constraints,
                )
                similarity_penalty = 0.0
                if selected:
                    similarity_penalty = max(
                        self._dish_similarity(item.dish, picked.dish)
                        for picked in selected
                    )
                mmr_score = relevance_weight * relevance - diversity_weight * similarity_penalty
                if mmr_score > best_score:
                    best_score = mmr_score
                    best_idx = idx

            selected.append(remaining.pop(best_idx))
        return selected

    def _dish_similarity(self, left, right) -> float:
        left_ings = self._ingredient_tokens(left.ingredients)
        right_ings = self._ingredient_tokens(right.ingredients)
        ing_similarity = 0.0
        if left_ings and right_ings:
            inter = len(left_ings & right_ings)
            union = len(left_ings | right_ings)
            ing_similarity = inter / max(union, 1)

        method_similarity = 0.2 if (left.cooking_method and left.cooking_method == right.cooking_method) else 0.0
        prefix_similarity = 0.1 if left.name[:2] == right.name[:2] else 0.0
        return min(1.0, ing_similarity * 0.7 + method_similarity + prefix_similarity)

    def _ingredient_tokens(self, ingredients: Sequence[str]) -> set[str]:
        tokens: set[str] = set()
        for raw in ingredients[:8]:
            name = (raw or "").strip()
            if not name:
                continue
            if "(" in name:
                name = name.split("(", 1)[0].strip()
            if "（" in name:
                name = name.split("（", 1)[0].strip()
            if name:
                tokens.add(name)
        return tokens

    def _soft_violation_ratio(self, candidate: RetrievedDish, constraints: ConstraintPack) -> float:
        ratio = 0.0
        for limit_key, nutrient_key in NUTRIENT_LIMIT_KEY.items():
            hard_limit = constraints.hard_limits.get(limit_key)
            if hard_limit is None or hard_limit <= 0:
                continue
            soft_limit = hard_limit * 0.9
            value = float(candidate.dish.nutrients.get(nutrient_key, 0.0))
            if value <= soft_limit:
                continue
            ratio = max(ratio, (value - soft_limit) / max(soft_limit, 1e-6))
        return ratio

    def _final_reason(
        self,
        *,
        patient: PatientProfile,
        constraints: ConstraintPack,
        picked: RetrievedDish,
        llm_reason: str,
    ) -> str:
        reason = (llm_reason or "").strip()
        if reason and self._llm_reason_is_informative(reason):
            reason = reason.replace("\n", " ").strip()
            for sep in ("。", "！", "!", "；", ";"):
                if sep in reason:
                    reason = reason.split(sep, 1)[0]
                    break
            for token in ("图谱", "向量", "记忆", "召回", "路由", "置信", "评分"):
                reason = reason.replace(token, "")
            reason = " ".join(reason.split()).strip()
            if len(reason) > 64:
                reason = reason[:64]
            if reason and not reason.endswith("。"):
                reason += "。"
            return reason

        return self._rule_reason_from_dish(patient, constraints, picked)

    @staticmethod
    def _llm_reason_is_informative(reason: str) -> bool:
        text = (reason or "").strip()
        if len(text) < 10:
            return False
        if any(
            token in text
            for token in (
                "针对",
                "结合菜品描述",
                "当前体征",
                "重点关注营养均衡",
                "图谱命中",
                "语义检索",
                "记忆路由",
            )
        ):
            return False
        return True

    def _rule_reason_from_dish(self, patient: PatientProfile, constraints: ConstraintPack, picked: RetrievedDish) -> str:
        ingredients = self._reason_ingredient_text(picked.dish.ingredients)
        cooking_method = picked.dish.cooking_method or "清淡烹调"
        method_hint = "口味更清爽" if cooking_method in {"蒸", "煮", "炖", "拌", "焯"} else "风味更足且注意了油盐控制"
        return (
            f"这餐安排了{picked.dish.name}（{ingredients}），采用{cooking_method}，{method_hint}，份量已按今日目标调整。"
        )[:88]

    def _sanitize_reason_text(self, reason: str, constraints: ConstraintPack) -> str:
        text = (reason or "").replace("\n", " ").strip()
        if not text:
            return ""

        trigger_replacements = self._forbidden_reason_replacements(constraints.forbidden_items)
        ordered_triggers = sorted(trigger_replacements.items(), key=lambda item: len(item[0]), reverse=True)
        for _ in range(2):
            for trigger, replacement in ordered_triggers:
                if trigger:
                    text = text.replace(trigger, replacement)

        for token in ("不含", "避免", "限制", "排除", "禁忌", "不选择", "不得选择"):
            text = text.replace(token, "")
        for token in ("。。", "，，", "、、", "；；", "：；", "，。", "；。"):
            text = text.replace(token, "。")
        text = " ".join(text.split()).strip(" ，；、。")
        if len(text) < 8:
            text = "这餐搭配清淡，份量已按今日目标调整"
        if len(text) > 96:
            text = text[:96].strip(" ，；、")
        if text and not text.endswith("。"):
            text += "。"
        return text

    @classmethod
    def _forbidden_reason_replacements(cls, forbidden_items: Sequence[str]) -> Dict[str, str]:
        return forbidden_text_replacements(forbidden_items)

    @staticmethod
    def _forbidden_exact_triggers(token: str) -> set[str]:
        return forbidden_exact_triggers(token)

    def _build_technical_reason(
        self,
        *,
        patient: PatientProfile,
        constraints: ConstraintPack,
        picked: RetrievedDish,
    ) -> str:
        details: List[str] = []
        nutrient_focus = self._reason_metric_text(patient, picked.dish.nutrients)
        if nutrient_focus:
            details.append(f"营养参考：每100g约含{nutrient_focus}")
        return "；".join(details)[:180]

    @staticmethod
    def _reason_metric_text(patient: PatientProfile, nutrients: Dict[str, float]) -> str:
        focus: List[str] = []
        diseases = patient.diseases
        if any("高血压" in d for d in diseases) and nutrients.get("钠", 0.0) > 0.05:
            focus.append(f"钠{nutrients['钠']:.1f}")
        if any("糖尿病" in d for d in diseases):
            if nutrients.get("碳水化物", 0.0) > 0.05:
                focus.append(f"碳水{nutrients['碳水化物']:.1f}")
            if nutrients.get("膳食纤维", 0.0) > 0.05:
                focus.append(f"膳食纤维{nutrients['膳食纤维']:.1f}")
        if any(("高脂" in d) or ("肥胖" in d) or ("脂肪肝" in d) for d in diseases):
            if nutrients.get("脂肪", 0.0) > 0.05:
                focus.append(f"脂肪{nutrients['脂肪']:.1f}")
            if nutrients.get("胆固醇", 0.0) > 0.05:
                focus.append(f"胆固醇{nutrients['胆固醇']:.1f}")
        if any(("高尿酸" in d) or ("痛风" in d) for d in diseases):
            if nutrients.get("蛋白质", 0.0) > 0.05:
                focus.append(f"蛋白质{nutrients['蛋白质']:.1f}")
            if nutrients.get("脂肪", 0.0) > 0.05:
                focus.append(f"脂肪{nutrients['脂肪']:.1f}")
        if not focus:
            for key in ("蛋白质", "膳食纤维", "碳水化物", "脂肪"):
                value = float(nutrients.get(key, 0.0))
                if value > 0.05:
                    focus.append(f"{key}{nutrients[key]:.1f}")
                if len(focus) >= 3:
                    break
        return "、".join(focus)

    @staticmethod
    def _reason_ingredient_text(ingredients: List[str]) -> str:
        if not ingredients:
            return "当季食材"
        cleaned: List[str] = []
        for item in ingredients[:3]:
            name = (item or "").strip()
            if not name:
                continue
            if "(" in name:
                name = name.split("(", 1)[0].strip()
            if "（" in name:
                name = name.split("（", 1)[0].strip()
            if name and name not in cleaned:
                cleaned.append(name)
        return "、".join(cleaned) if cleaned else "当季食材"

    @staticmethod
    def _patient_condition_hint(patient: PatientProfile) -> str:
        vital = patient.vital_signs
        hints: List[str] = []
        sbp = vital.get("systolic_bp")
        dbp = vital.get("diastolic_bp")
        fasting = vital.get("fasting_glucose")
        uric = vital.get("uric_acid")
        bmi = vital.get("bmi")
        if sbp is not None:
            hints.append(f"收缩压{sbp}")
        if dbp is not None:
            hints.append(f"舒张压{dbp}")
        if fasting is not None:
            hints.append(f"空腹血糖{fasting}")
        if uric is not None:
            hints.append(f"尿酸{uric}")
        if bmi is not None:
            hints.append(f"BMI{bmi}")
        if not hints and patient.diseases:
            return "慢病稳定管理期"
        return "，".join(hints[:3]) if hints else "体征信息有限"

    def _build_evidence(
        self,
        *,
        selected: RetrievedDish,
        bundle: RetrievalBundle | None,
    ) -> List[EvidenceItem]:
        graph_score = max(float(selected.route_scores.get("route_a_graph", 0.0)), 0.0)
        graph_quote = (
            f"图谱显示菜品{selected.dish.name}与疾病推荐特征存在匹配。"
            if graph_score > 0
            else f"图谱未直接命中{selected.dish.name}的疾病特征，当前为营养约束下可行备选。"
        )
        evidence: List[EvidenceItem] = [
            EvidenceItem(
                source_type="graph",
                source_name="knowledge_graph",
                quote=graph_quote,
                relation_path="Disease<-SUITABLE_FOR-Feature<-HAS_FEATURE-Ingredient<-USES_INGREDIENT-Dish",
                confidence=round(min(graph_score, 1.0), 4),
            )
        ]

        if bundle and bundle.evidence_hits:
            top = bundle.evidence_hits[0]
            evidence.append(
                EvidenceItem(
                    source_type="pdf",
                    source_name=top.metadata.get("source_name", "expert_consensus"),
                    quote=top.text[:220],
                    relation_path="EvidenceChunk-SUPPORTS-Disease",
                    confidence=max(float(top.score), 0.0),
                )
            )
        elif bundle and bundle.raw_evidence_chunks:
            raw = bundle.raw_evidence_chunks[0]
            evidence.append(
                EvidenceItem(
                    source_type="pdf",
                    source_name=raw.source_name or "expert_consensus",
                    quote=raw.text[:220],
                    relation_path="EvidenceChunk-SUPPORTS-Disease",
                    confidence=0.45,
                )
            )
        elif selected.route_scores.get("route_d_memory", 0.0) > 0:
            evidence.append(
                EvidenceItem(
                    source_type="memory",
                    source_name="patient_preference_memory",
                    quote=f"该菜品与患者既往偏好记忆存在正向匹配：{selected.dish.name}",
                    confidence=min(float(selected.route_scores.get("route_d_memory", 0.0)), 1.0),
                )
            )
        return evidence

    @staticmethod
    def _summarize_evidence(evidence: Sequence[EvidenceItem], llm_evidence_ref: str) -> str:
        if llm_evidence_ref:
            ref = llm_evidence_ref.strip()
            if ref:
                return f"证据摘要：{ref[:90]}"
        if not evidence:
            return ""
        top = evidence[0]
        quote = (top.quote or "").strip()
        if len(quote) > 86:
            quote = quote[:86] + "…"
        return f"证据摘要：{quote}"

    @staticmethod
    def _key_nutrients(nutrients: Dict[str, float]) -> Dict[str, float]:
        wanted = ("钠", "碳水化物", "膳食纤维", "脂肪", "胆固醇", "蛋白质")
        payload: Dict[str, float] = {}
        for key in wanted:
            if key in nutrients:
                payload[key] = round(float(nutrients[key]), 2)
        return payload

    @staticmethod
    def _all_nutrients(nutrients: Dict[str, float]) -> Dict[str, float]:
        payload: Dict[str, float] = {}
        for key in sorted(nutrients.keys()):
            payload[key] = round(float(nutrients.get(key, 0.0)), 3)
        return payload
