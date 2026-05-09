from __future__ import annotations

from dataclasses import dataclass
import json
import logging
from typing import Dict, List, Literal, Sequence

from pydantic import BaseModel, Field

from app.adapters.openai_compat import OpenAICompatibleAdapter
from app.agents.constraint import ConstraintPack
from app.agents.retriever_agent import RetrieverAgent
from app.constants import MEAL_SLOTS
from app.retrieval.retriever import RetrievalBundle
from app.schemas import GraphIntent, MealRecommendation, PatientProfile

logger = logging.getLogger(__name__)


class ReActToolCall(BaseModel):
    meal_slot: Literal["早餐", "午餐", "晚餐"]
    tool: Literal["graph_search", "vector_search", "evidence_search"]
    query: str = ""
    disease_focus: List[str] = Field(default_factory=list)
    feature_include: List[str] = Field(default_factory=list)
    feature_exclude: List[str] = Field(default_factory=list)
    ingredient_include: List[str] = Field(default_factory=list)
    ingredient_exclude: List[str] = Field(default_factory=list)
    top_k: int = Field(default=36, ge=1, le=100)
    purpose: str = ""


class ReActRetrievalPlan(BaseModel):
    reasoning_summary: str = ""
    calls: List[ReActToolCall] = Field(default_factory=list)


@dataclass
class ReActRetrievalPlanner:
    adapter: OpenAICompatibleAdapter
    retriever_agent: RetrieverAgent

    @property
    def enabled(self) -> bool:
        return bool(self.adapter.settings.use_react_planner and self.adapter.settings.llm_chat_model)

    def run_day(
        self,
        *,
        patient: PatientProfile,
        day: int,
        constraints: ConstraintPack,
        history_meals: Sequence[MealRecommendation],
    ) -> Dict[str, RetrievalBundle]:
        if not self.enabled:
            return {}

        history_dishes = [meal.dish_name for meal in history_meals]
        plan = self._plan_tools(
            patient=patient,
            day=day,
            constraints=constraints,
            history_meals=history_meals,
        )
        if not plan.calls:
            return {}

        calls_by_slot: Dict[str, List[ReActToolCall]] = {slot: [] for slot in MEAL_SLOTS}
        max_calls = max(1, int(self.adapter.settings.react_max_tool_calls_per_day))
        for call in plan.calls[:max_calls]:
            calls_by_slot.setdefault(call.meal_slot, []).append(call)

        bundles: Dict[str, RetrievalBundle] = {}
        for meal_slot in MEAL_SLOTS:
            calls = calls_by_slot.get(meal_slot) or [self._fallback_call(patient, meal_slot, day, constraints)]
            graph_intents: List[GraphIntent] = []
            vector_queries: List[str] = []
            evidence_queries: List[str] = []
            for call in calls:
                if call.tool == "graph_search":
                    graph_intents.append(
                        GraphIntent(
                            meal_slot=meal_slot,  # type: ignore[arg-type]
                            day=day,
                            disease_focus=call.disease_focus or list(patient.diseases[:3]),
                            feature_include=call.feature_include,
                            feature_exclude=call.feature_exclude,
                            ingredient_include=call.ingredient_include,
                            ingredient_exclude=list(dict.fromkeys(call.ingredient_exclude + constraints.forbidden_items)),
                            top_k=max(1, min(100, call.top_k)),
                        )
                    )
                elif call.tool == "vector_search":
                    query = call.query.strip() or self._fallback_query(patient, meal_slot, day, constraints)
                    vector_queries.append(query)
                elif call.tool == "evidence_search":
                    query = call.query.strip() or " ".join(patient.diseases + constraints.forbidden_items)
                    evidence_queries.append(query)

            if not graph_intents:
                fallback = self._fallback_call(patient, meal_slot, day, constraints)
                graph_intents.append(
                    GraphIntent(
                        meal_slot=meal_slot,  # type: ignore[arg-type]
                        day=day,
                        disease_focus=fallback.disease_focus,
                        feature_include=fallback.feature_include,
                        feature_exclude=fallback.feature_exclude,
                        ingredient_include=fallback.ingredient_include,
                        ingredient_exclude=fallback.ingredient_exclude,
                        top_k=fallback.top_k,
                    )
                )
            if not vector_queries:
                vector_queries.append(self._fallback_query(patient, meal_slot, day, constraints))

            bundles[meal_slot] = self.retriever_agent.run_with_plan(
                patient,
                meal_slot,
                constraints,
                graph_intents=graph_intents,
                vector_queries=vector_queries[:2],
                evidence_queries=evidence_queries[:1],
                day=day,
                history_dishes=history_dishes,
            )
        logger.info(
            "react.retrieve.day_done patient_id=%s day=%s calls=%s reasoning=%s",
            patient.patient_id,
            day,
            len(plan.calls),
            (plan.reasoning_summary or "")[:120],
        )
        return bundles

    def _plan_tools(
        self,
        *,
        patient: PatientProfile,
        day: int,
        constraints: ConstraintPack,
        history_meals: Sequence[MealRecommendation],
    ) -> ReActRetrievalPlan:
        history_summary: Dict[int, List[str]] = {}
        for meal in history_meals:
            history_summary.setdefault(meal.day, []).append(f"{meal.meal_slot}:{meal.dish_name}")
        prompt = (
            "你要为慢病膳食推荐系统规划检索工具调用，先想清楚患者安全、营养目标和多样性再查。\n"
            f"患者: diseases={patient.diseases}; unrecognized={getattr(patient, 'unrecognized_diseases', [])}; "
            f"symptoms={patient.symptoms[:4]}; allergies={patient.allergies}; sex={patient.sex}; age={patient.age}; "
            f"vitals={json.dumps({k: v for k, v in patient.vital_signs.items() if not str(k).startswith('_')}, ensure_ascii=False)}\n"
            f"需规避项={constraints.forbidden_items}; 过敏={constraints.allergies}; 疾病优先级={constraints.priority_summary}; "
            f"营养目标={json.dumps(constraints.nutrition_targets, ensure_ascii=False)}\n"
            f"第{day}天，历史菜单={json.dumps(history_summary, ensure_ascii=False)}。\n"
            "可用工具: graph_search(按疾病/特征/排除食材查图谱), vector_search(用自然语言语义召回菜品), "
            "evidence_search(查食养证据摘要)。\n"
            "请为早餐/午餐/晚餐各规划少量工具调用，总调用数不超过9。"
            "每餐至少1次graph_search和1次vector_search。"
            "query要短，围绕疾病、禁忌、营养目标和餐次，不要塞入长病例。"
            "必须把forbidden_items和过敏食材放进ingredient_exclude或query排除描述里。"
            "营养目标要优先检索有碳水化合物/蛋白质/脂肪数据、低盐低脂低糖且适合疾病的菜。"
            "多样性目标: 避免历史同名菜重复，避免同一天三餐同食材。"
        )
        try:
            return self.adapter.chat_json(
                schema_model=ReActRetrievalPlan,
                user_prompt=prompt,
                system_prompt=(
                    "你是ReAct检索规划器，只输出JSON。"
                    "优先围绕疾病适配、过敏与禁忌安全、营养目标和7日多样性规划工具调用。"
                    "reasoning_summary用一句话说明检索意图，不要输出长篇推理。"
                    "不要直接生成菜谱，只规划工具调用。"
                ),
                timeout_s=max(1, int(self.adapter.settings.llm_graph_intent_timeout)),
                max_retries=0,
                validation_retries=1,
            )
        except Exception as exc:
            logger.warning("react.retrieve.plan_fallback day=%s detail=%s", day, exc)
            calls: List[ReActToolCall] = []
            for slot in MEAL_SLOTS:
                calls.append(self._fallback_call(patient, slot, day, constraints))
                calls.append(
                    ReActToolCall(
                        meal_slot=slot,  # type: ignore[arg-type]
                        tool="vector_search",
                        query=self._fallback_query(patient, slot, day, constraints),
                        top_k=max(36, int(self.adapter.settings.react_tool_top_k)),
                        purpose="fallback_vector",
                    )
                )
            return ReActRetrievalPlan(reasoning_summary="fallback", calls=calls)

    @staticmethod
    def _fallback_query(
        patient: PatientProfile,
        meal_slot: str,
        day: int,
        constraints: ConstraintPack,
    ) -> str:
        target_text = " ".join(f"{k}{v}" for k, v in constraints.nutrition_targets.items())
        forbidden_text = " ".join(f"避免{item}" for item in constraints.forbidden_items[:8])
        return (
            f"第{day}天 {meal_slot} {' '.join(patient.diseases)} "
            f"{target_text} {forbidden_text} 低盐 低脂 控糖 高纤维 膳食推荐"
        ).strip()

    def _fallback_call(
        self,
        patient: PatientProfile,
        meal_slot: str,
        day: int,
        constraints: ConstraintPack,
    ) -> ReActToolCall:
        return ReActToolCall(
            meal_slot=meal_slot,  # type: ignore[arg-type]
            tool="graph_search",
            disease_focus=list(patient.diseases[:3]),
            feature_include=self._feature_hints(patient, constraints),
            ingredient_exclude=list(dict.fromkeys(patient.allergies + constraints.forbidden_items)),
            top_k=max(36, int(self.adapter.settings.react_tool_top_k)),
            purpose="fallback_graph",
        )

    @staticmethod
    def _feature_hints(patient: PatientProfile, constraints: ConstraintPack) -> List[str]:
        hints: List[str] = []
        disease_text = " ".join(patient.diseases)
        if "高血压" in disease_text:
            hints.extend(["低盐", "高钾"])
        if "糖尿病" in disease_text:
            hints.extend(["低糖", "低GI", "高纤维"])
        if "高脂" in disease_text or "脂肪肝" in disease_text or "肥胖" in disease_text:
            hints.extend(["低脂", "低热量", "高纤维"])
        if "高尿酸" in disease_text or "痛风" in disease_text:
            hints.extend(["低嘌呤", "低脂"])
        if constraints.nutrition_targets:
            hints.extend(["营养均衡", "有营养数据"])
        return list(dict.fromkeys(hints))[:8]


ReActRetrieverAgent = ReActRetrievalPlanner
ReActQueryAgent = ReActRetrievalPlanner
