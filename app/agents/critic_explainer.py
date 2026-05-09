from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import logging
import time
from typing import Callable, Dict, List

import requests
from pydantic import BaseModel, Field

from app.adapters.openai_compat import OpenAICompatibleAdapter
from app.agents.constraint import ConstraintAgent, ConstraintPack
from app.data.models import DishRecord
from app.schemas import MealRecommendation, PlanResponse

logger = logging.getLogger(__name__)


class MealReasoning(BaseModel):
    dish_name: str
    refined_reason: str


class ReasoningResponse(BaseModel):
    meal_reasoning: List[MealReasoning] = Field(default_factory=list)


@dataclass
class CriticExplainerAgent:
    adapter: OpenAICompatibleAdapter
    constraint_agent: ConstraintAgent
    use_llm_refinement: bool = True
    max_refine_workers: int = 4

    def run(self, plan: PlanResponse, constraints: ConstraintPack, dish_lookup: Dict[str, DishRecord]) -> PlanResponse:
        warnings = self.apply_constraint_warnings(plan, constraints, dish_lookup)
        plan.warnings = list(dict.fromkeys(list(plan.warnings) + warnings))
        if self.use_llm_refinement:
            total = len(plan.meals)
            success, failures = self.refine_reasons_concurrently(plan)
            if failures > 0:
                plan.warnings.append(
                    f"补充解释部分失败（成功{success}/{total}），已保留对应规则版推荐理由。"
                )
        return plan

    def apply_constraint_warnings(
        self, plan: PlanResponse, constraints: ConstraintPack, dish_lookup: Dict[str, DishRecord]
    ) -> List[str]:
        warnings: List[str] = []
        for meal in plan.meals:
            dish = dish_lookup.get(meal.dish_name)
            if not dish:
                continue
            valid, reasons = self.constraint_agent.validate_dish(dish, constraints)
            if not valid:
                warnings.append(f"第{meal.day}天{meal.meal_slot}-{meal.dish_name} 触发约束: {';'.join(reasons)}")
        return warnings

    def refine_reasons_concurrently(
        self,
        plan: PlanResponse,
        on_partial_update: Callable[[PlanResponse, int, int], None] | None = None,
    ) -> tuple[int, int]:
        if not self.adapter.settings.llm_chat_model:
            logger.info("critic.refine.skip reason=no_chat_model")
            return 0, len(plan.meals)

        total = len(plan.meals)
        if total == 0:
            return 0, 0

        start_ts = time.perf_counter()
        workers = max(1, min(self.max_refine_workers, total))
        success = 0
        failures = 0
        done = 0

        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="reason-refine") as executor:
            future_map = {
                executor.submit(self._refine_single_meal, meal): idx
                for idx, meal in enumerate(plan.meals)
            }
            for future in as_completed(future_map):
                idx = future_map[future]
                meal = plan.meals[idx]
                done += 1
                try:
                    refined = future.result()
                    if refined:
                        self._insert_refined_reason(meal, refined)
                        success += 1
                    else:
                        failures += 1
                except requests.exceptions.Timeout:
                    failures += 1
                    logger.warning(
                        "critic.refine.meal.timeout day=%s meal_slot=%s dish=%s",
                        meal.day,
                        meal.meal_slot,
                        meal.dish_name,
                    )
                except Exception:
                    failures += 1
                    logger.exception(
                        "critic.refine.meal.failed day=%s meal_slot=%s dish=%s",
                        meal.day,
                        meal.meal_slot,
                        meal.dish_name,
                    )

                if on_partial_update is not None:
                    try:
                        on_partial_update(plan, done, total)
                    except Exception:
                        logger.exception("critic.refine.partial_update.failed")

        logger.info(
            "critic.refine.batch.done total=%s success=%s failures=%s elapsed_ms=%.1f",
            total,
            success,
            failures,
            (time.perf_counter() - start_ts) * 1000,
        )
        return success, failures

    def _refine_single_meal(self, meal: MealRecommendation) -> str:
        ingredient_text = "、".join(meal.ingredients[:6]) if meal.ingredients else meal.dish_name
        anchor_reason = "；".join(meal.reasons[:2]) if meal.reasons else ""

        prompt = (
            "请为该配餐生成1句补充解释，中文，不超过45字，避免绝对化措辞。"
            f"\n餐次: {meal.meal_slot}"
            f"\n菜品: {meal.dish_name}"
            f"\n食材: {ingredient_text}"
            f"\n已有理由: {anchor_reason}"
            "\n只输出一句话，不要序号。"
        )
        content = self.adapter.chat_completion(
            messages=[
                {"role": "system", "content": "你是慢病营养管理助手。"},
                {"role": "user", "content": prompt},
            ],
            temperature=0.1,
            timeout_s=min(15, int(self.adapter.settings.llm_chat_timeout)),
            max_retries=0,
        )
        return self._clean_reason(content)

    @staticmethod
    def _insert_refined_reason(meal: MealRecommendation, refined: str) -> None:
        if not refined:
            return
        anchor_idx = 1 if meal.reasons else 0
        note = f"补充解释：{refined}"
        if note not in meal.reasons:
            meal.reasons.insert(anchor_idx, note)

    @staticmethod
    def _clean_reason(content: str) -> str:
        text = (content or "").strip()
        if not text:
            return ""
        text = text.replace("\n", " ").strip()
        for prefix in ("-", "*", "1.", "2.", "3.", "4.", "5."):
            if text.startswith(prefix):
                text = text[len(prefix):].strip()
        return text[:80]
