from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import logging
import time
from typing import Dict, Iterator, List

from pydantic import BaseModel, Field

from app.adapters.openai_compat import to_jsonable
from app.agents.constraint import ConstraintAgent
from app.agents.day_planner import DayPlannerAgent
from app.agents.intake import IntakeAgent
from app.agents.react_retriever import ReActRetrievalPlanner
from app.agents.retriever_agent import RetrieverAgent
from app.constants import MEAL_SLOTS
from app.kg.repository import KGRepository
from app.memory.store import PreferenceMemoryStore
from app.schemas import (
    FeedbackRequest,
    MemorySnapshot,
    PatientProfile,
    PlanGenerateRequest,
    PlanResponse,
    PlanUpdateRequest,
)
from app.services.plan_store import PlanStore

logger = logging.getLogger(__name__)


class PlannerReflection(BaseModel):
    reasoning_summary: str = ""
    warnings: List[str] = Field(default_factory=list)
    query_focus: List[str] = Field(default_factory=list)


@dataclass
class DietReActPlanner:
    intake_tool: IntakeAgent
    constraint_tool: ConstraintAgent
    retrieval_tool: RetrieverAgent
    meal_planning_tool: DayPlannerAgent
    memory_store: PreferenceMemoryStore
    plan_store: PlanStore
    kg_repo: KGRepository
    react_query_planner: ReActRetrievalPlanner | None = None

    @staticmethod
    def _merge_unique(items: List[str]) -> List[str]:
        return list(dict.fromkeys(items))

    @staticmethod
    def _unknown_disease_vector_note(patient: PatientProfile) -> str | None:
        unknown = list(getattr(patient, "unrecognized_diseases", []))
        if not unknown:
            return None
        return (
            f"部分病名未标准化（{', '.join(unknown)}），已启用PDF语义证据召回辅助决策，"
            "并与可识别病名联合生成方案。"
        )

    def _save_plan(
        self,
        *,
        plan: PlanResponse,
        patient: PatientProfile,
        days: int,
        created_at_iso: str | None,
    ) -> None:
        payload = {
            "plan": to_jsonable(plan),
            "patient": to_jsonable(patient),
            "days": days,
            "created_at": created_at_iso or plan.created_at.isoformat(),
        }
        self.plan_store.save_plan(plan.plan_id, payload)

    def _new_working_plan(
        self,
        *,
        patient: PatientProfile,
        plan_id: str | None,
        now: datetime,
        created_time: datetime,
        initial_warnings: List[str],
    ) -> PlanResponse:
        return PlanResponse(
            plan_id=plan_id or f"plan-{patient.patient_id}-{now.strftime('%Y%m%d%H%M%S')}",
            patient_id=patient.patient_id,
            created_at=created_time,
            updated_at=now,
            diseases=list(patient.diseases),
            meals=[],
            warnings=self._merge_unique(initial_warnings),
        )

    @staticmethod
    def _constraint_warnings(constraints) -> List[str]:
        warnings: List[str] = []
        if constraints.priority_summary:
            warnings.append(f"本次优先级：{constraints.priority_summary}")
        if constraints.conflict_notes:
            warnings.extend(constraints.conflict_notes[:2])
        return warnings

    def _retrieve_day_bundles(
        self,
        *,
        patient: PatientProfile,
        day: int,
        constraints,
        history_meals: List,
        log_prefix: str,
    ) -> Dict[str, object]:
        history_dishes = [meal.dish_name for meal in history_meals]
        react_bundles = (
            self.react_query_planner.run_day(
                patient=patient,
                day=day,
                constraints=constraints,
                history_meals=history_meals,
            )
            if self.react_query_planner and self.react_query_planner.enabled
            else {}
        )

        bundles_by_meal = {}
        for meal_slot in MEAL_SLOTS:
            bundle = react_bundles.get(meal_slot)
            if bundle is None:
                bundle = self.retrieval_tool.run(
                    patient,
                    meal_slot,
                    constraints,
                    day=day,
                    history_dishes=history_dishes,
                )
            bundles_by_meal[meal_slot] = bundle

        for meal_slot, bundle in bundles_by_meal.items():
            logger.info(
                "%s.stage retrieve day=%s meal_slot=%s candidate_dishes=%s evidence_hits=%s graph_intent=%s",
                log_prefix,
                day,
                meal_slot,
                len(bundle.dishes),
                len(bundle.evidence_hits),
                bundle.graph_intent,
            )
        return bundles_by_meal

    @staticmethod
    def _drain_iterator(iterator: Iterator[dict]) -> PlanResponse:
        while True:
            try:
                next(iterator)
            except StopIteration as stop:
                result = stop.value
                if not isinstance(result, PlanResponse):
                    raise RuntimeError("Plan generation did not return a PlanResponse")
                return result

    def _plan_events(
        self,
        *,
        patient: PatientProfile,
        days: int,
        plan_id: str | None = None,
        created_at: datetime | None = None,
        initial_warnings: List[str] | None = None,
        log_prefix: str,
    ) -> Iterator[dict]:
        start_ts = time.perf_counter()
        constraints = self.constraint_tool.run(patient)
        logger.info(
            "%s.stage constraints hard_limits=%s avoid_keywords=%s diseases=%s priority=%s conflicts=%s",
            log_prefix,
            constraints.hard_limits,
            constraints.avoid_keywords,
            constraints.diseases,
            constraints.priority_summary,
            constraints.conflict_notes,
        )
        constraint_warnings = self._constraint_warnings(constraints)

        now = datetime.now(timezone.utc)
        created_time = created_at or now
        working_plan = self._new_working_plan(
            patient=patient,
            plan_id=plan_id,
            now=now,
            created_time=created_time,
            initial_warnings=list(initial_warnings or []) + constraint_warnings,
        )
        self._save_plan(
            plan=working_plan,
            patient=patient,
            days=days,
            created_at_iso=created_time.isoformat(),
        )

        yield {
            "event": "plan_started",
            "data": {
                "plan_id": working_plan.plan_id,
                "patient_id": patient.patient_id,
                "total_days": days,
                "plan": to_jsonable(working_plan),
            },
        }
        for warning in working_plan.warnings:
            yield {
                "event": "warning",
                "data": {
                    "plan_id": working_plan.plan_id,
                    "message": warning,
                },
            }

        used_counter: Dict[str, int] = {}
        history_meals: List = []
        for day in range(1, days + 1):
            day_start = time.perf_counter()
            bundles_by_meal = self._retrieve_day_bundles(
                patient=patient,
                day=day,
                constraints=constraints,
                history_meals=history_meals,
                log_prefix=log_prefix,
            )

            day_result = self.meal_planning_tool.run_day(
                patient=patient,
                day=day,
                constraints=constraints,
                bundles_by_meal=bundles_by_meal,
                used_counter=used_counter,
                history_meals=history_meals,
            )
            history_meals.extend(day_result.meals)

            day_plan = PlanResponse(
                plan_id=working_plan.plan_id,
                patient_id=working_plan.patient_id,
                created_at=working_plan.created_at,
                updated_at=datetime.now(timezone.utc),
                diseases=working_plan.diseases,
                meals=day_result.meals,
                warnings=[],
            )
            day_constraint_warnings = self._apply_constraint_warnings(day_plan, constraints)
            orchestration_warnings = self._review_day_with_react(
                patient=patient,
                day=day,
                constraints=constraints,
                bundles_by_meal=bundles_by_meal,
                day_result=day_result,
            )

            day_warnings = self._merge_unique(
                list(day_result.warnings) + day_constraint_warnings + orchestration_warnings
            )
            if day_warnings:
                for warning in day_warnings:
                    yield {
                        "event": "warning",
                        "data": {
                            "plan_id": working_plan.plan_id,
                            "day": day,
                            "message": warning,
                        },
                    }
            working_plan.warnings = self._merge_unique(list(working_plan.warnings) + day_warnings)
            working_plan.meals.extend(day_result.meals)
            working_plan.updated_at = datetime.now(timezone.utc)

            self._save_plan(
                plan=working_plan,
                patient=patient,
                days=days,
                created_at_iso=created_time.isoformat(),
            )

            logger.info(
                "%s.stage day_completed day=%s meals=%s warnings=%s elapsed_ms=%.1f",
                log_prefix,
                day,
                len(day_result.meals),
                len(day_warnings),
                (time.perf_counter() - day_start) * 1000,
            )

            yield {
                "event": "day_completed",
                "data": {
                    "plan_id": working_plan.plan_id,
                    "day": day,
                    "total_days": days,
                    "meals": [to_jsonable(meal) for meal in day_result.meals],
                    "plan": to_jsonable(working_plan),
                },
            }
            yield {
                "event": "progress",
                "data": {
                    "plan_id": working_plan.plan_id,
                    "done_days": day,
                    "total_days": days,
                },
            }

        if not patient.diseases:
            note = "未识别到标准慢病名称，已按通用食养策略生成；建议填写如“高血压/糖尿病”等病名。"
            working_plan.warnings = self._merge_unique(list(working_plan.warnings) + [note])
            yield {
                "event": "warning",
                "data": {
                    "plan_id": working_plan.plan_id,
                    "message": note,
                },
            }

        working_plan.updated_at = datetime.now(timezone.utc)
        self._save_plan(
            plan=working_plan,
            patient=patient,
            days=days,
            created_at_iso=created_time.isoformat(),
        )
        yield {
            "event": "plan_completed",
            "data": {
                "plan": to_jsonable(working_plan),
            },
        }

        logger.info(
            "%s.done plan_id=%s patient_id=%s days=%s meals=%s warnings=%s total_ms=%.1f",
            log_prefix,
            working_plan.plan_id,
            patient.patient_id,
            days,
            len(working_plan.meals),
            len(working_plan.warnings),
            (time.perf_counter() - start_ts) * 1000,
        )
        return working_plan

    def generate_events(self, request: PlanGenerateRequest) -> Iterator[dict]:
        logger.info(
            "plan.generate.start patient_id=%s days=%s diseases=%s",
            request.patient.patient_id,
            request.days,
            request.patient.diseases,
        )
        intake_result = self.intake_tool.run_with_meta(request.patient)
        patient = intake_result.patient
        logger.info("plan.generate.stage intake patient_id=%s diseases=%s", patient.patient_id, patient.diseases)
        intake_warnings = list(intake_result.warnings)
        unknown_note = self._unknown_disease_vector_note(patient)
        if unknown_note:
            intake_warnings.append(unknown_note)
        return self._plan_events(
            patient=patient,
            days=request.days,
            initial_warnings=intake_warnings,
            log_prefix="plan.generate",
        )

    def _review_day_with_react(
        self,
        *,
        patient: PatientProfile,
        day: int,
        constraints,
        bundles_by_meal,
        day_result,
    ) -> List[str]:
        warnings = self._orchestration_guardrails(
            day=day,
            constraints=constraints,
            day_result=day_result,
        )
        adapter = getattr(self.meal_planning_tool, "adapter", None)
        settings = getattr(adapter, "settings", None)
        if not (
            adapter
            and getattr(settings, "use_react_planner", False)
            and getattr(settings, "llm_chat_model", "")
        ):
            return warnings

        meal_payload = [
            {
                "meal_slot": meal.meal_slot,
                "dish_name": meal.dish_name,
                "ingredients": meal.ingredients[:6],
                "nutrients": meal.nutrients,
                "scoring": meal.scoring,
                "evidence_count": len(meal.evidence),
            }
            for meal in day_result.meals
        ]
        retrieval_payload = {
            slot: {
                "candidate_dishes": len(bundle.dishes),
                "evidence_hits": len(bundle.evidence_hits),
                "graph_intent": to_jsonable(bundle.graph_intent),
            }
            for slot, bundle in bundles_by_meal.items()
        }
        prompt = (
            "你是慢病膳食系统的编排ReAct agent。"
            "约束工具已经给出安全边界，查询工具已经返回候选和证据，配餐工具已经选出三餐。"
            "请复核三者是否一致：不得放宽约束，不直接换菜，只输出需要提示给用户或日志记录的问题。"
            f"\n患者={json.dumps(to_jsonable(patient), ensure_ascii=False)}"
            f"\n第{day}天约束={json.dumps(asdict(constraints), ensure_ascii=False)}"
            f"\n查询摘要={json.dumps(retrieval_payload, ensure_ascii=False)}"
            f"\n三餐结果={json.dumps(meal_payload, ensure_ascii=False)}"
            "\nreasoning_summary用一句话说明复核结论，不要输出长篇推理。"
            "若无明显风险，warnings输出空列表。query_focus可给下一轮查询关注点。"
        )
        try:
            review = adapter.chat_json(
                schema_model=PlannerReflection,
                user_prompt=prompt,
                system_prompt=(
                    "你只输出JSON。你是唯一的膳食ReAct编排agent，负责协调约束工具、查询工具和配餐工具结果，"
                    "以安全、证据充分、餐次完整和多样性为复核标准。"
                ),
                timeout_s=max(1, int(getattr(settings, "llm_day_planner_timeout", 60))),
                max_retries=0,
                validation_retries=1,
            )
        except Exception as exc:
            logger.warning("react.orchestrator.review_fallback day=%s detail=%s", day, exc)
            return warnings

        logger.info(
            "react.planner.review day=%s warnings=%s query_focus=%s reasoning=%s",
            day,
            len(review.warnings),
            review.query_focus[:3],
            (review.reasoning_summary or "")[:120],
        )
        return self._merge_unique(warnings + review.warnings[:3])

    def _orchestration_guardrails(self, *, day: int, constraints, day_result) -> List[str]:
        warnings: List[str] = []
        if len(day_result.meals) < len(MEAL_SLOTS):
            warnings.append(f"第{day}天编排复核：三餐不完整，建议补充候选后重试。")

        seen: set[str] = set()
        for meal in day_result.meals:
            if meal.dish_name in seen:
                warnings.append(f"第{day}天编排复核：同日出现重复菜品{meal.dish_name}。")
            seen.add(meal.dish_name)

            dish = self.kg_repo.catalog.dishes.get(meal.dish_name)
            if not dish:
                continue
            valid, reasons = self.constraint_tool.validate_dish(dish, constraints)
            if not valid:
                warnings.append(f"第{day}天编排复核：{meal.meal_slot}-{meal.dish_name}触发约束: {';'.join(reasons)}")
        return self._merge_unique(warnings)

    def _apply_constraint_warnings(self, plan: PlanResponse, constraints) -> List[str]:
        warnings: List[str] = []
        for meal in plan.meals:
            dish = self.kg_repo.catalog.dishes.get(meal.dish_name)
            if not dish:
                continue
            valid, reasons = self.constraint_tool.validate_dish(dish, constraints)
            if not valid:
                warnings.append(f"第{meal.day}天{meal.meal_slot}-{meal.dish_name} 触发约束: {';'.join(reasons)}")
        return warnings

    def generate(self, request: PlanGenerateRequest) -> PlanResponse:
        iterator = self.generate_events(request)
        return self._drain_iterator(iterator)

    def update(self, request: PlanUpdateRequest) -> PlanResponse:
        logger.info("plan.update.start plan_id=%s", request.plan_id)
        raw = self.plan_store.get_plan(request.plan_id)
        if not raw:
            raise KeyError(f"plan_id not found: {request.plan_id}")

        old_plan = PlanResponse.model_validate(raw["plan"])
        patient = PatientProfile.model_validate(raw["patient"])
        patient.vital_signs.update(request.vital_signs_update)
        if request.disease_update:
            patient.diseases = request.disease_update
        intake_result = self.intake_tool.run_with_meta(patient)
        patient = intake_result.patient
        intake_warnings = list(intake_result.warnings)
        unknown_note = self._unknown_disease_vector_note(patient)
        if unknown_note:
            intake_warnings.append(unknown_note)

        iterator = self._plan_events(
            patient=patient,
            days=int(raw.get("days", 7)),
            plan_id=request.plan_id,
            created_at=old_plan.created_at,
            initial_warnings=intake_warnings,
            log_prefix="plan.update",
        )
        return self._drain_iterator(iterator)

    def feedback(self, request: FeedbackRequest) -> None:
        logger.info(
            "memory.feedback patient_id=%s plan_id=%s type=%s dish=%s ingredient=%s",
            request.patient_id,
            request.plan_id,
            request.feedback_type,
            request.dish_name,
            request.ingredient_name,
        )
        self.memory_store.append_feedback(
            patient_id=request.patient_id,
            feedback_type=request.feedback_type,
            dish_name=request.dish_name,
            ingredient_name=request.ingredient_name,
            notes=request.notes,
        )

    def get_plan(self, plan_id: str) -> PlanResponse:
        raw = self.plan_store.get_plan(plan_id)
        if not raw:
            raise KeyError(f"plan_id not found: {plan_id}")
        return PlanResponse.model_validate(raw["plan"])

    def get_memory(self, patient_id: str) -> MemorySnapshot:
        memory = self.memory_store.get_patient_memory(patient_id)
        return MemorySnapshot(
            patient_id=patient_id,
            liked_dishes=memory.get("liked_dishes", []),
            disliked_dishes=memory.get("disliked_dishes", []),
            liked_ingredients=memory.get("liked_ingredients", []),
            disliked_ingredients=memory.get("disliked_ingredients", []),
            dish_feedback=memory.get("dish_feedback", {}),
            ingredient_feedback=memory.get("ingredient_feedback", {}),
            notes=memory.get("notes", []),
        )


Orchestrator = DietReActPlanner
