from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence

from app.agents.constraint import ConstraintAgent, ConstraintPack
from app.retrieval.retriever import MultiRouteRetriever, RetrievalBundle, RetrievedDish
from app.schemas import GraphIntent, PatientProfile


@dataclass
class RetrieverAgent:
    retriever: MultiRouteRetriever
    constraint_agent: ConstraintAgent
    min_top_k: int = 36
    fallback_expand_top_k: int = 180

    def run(
        self,
        patient: PatientProfile,
        meal_slot: str,
        constraints: ConstraintPack,
        *,
        day: int = 1,
        history_dishes: List[str] | None = None,
    ) -> RetrievalBundle:
        desired_top_k = max(self.min_top_k, int(self.retriever.settings.top_k_retrieval))
        bundle = self.retriever.retrieve(
            patient,
            meal_slot,
            top_k=desired_top_k,
            day=day,
            history_dishes=history_dishes or [],
        )
        filtered_dishes: List[RetrievedDish] = []

        for item in bundle.dishes:
            valid, reasons = self.constraint_agent.validate_dish(item.dish, constraints)
            if valid:
                filtered_dishes.append(item)

        if filtered_dishes:
            bundle.dishes = filtered_dishes
            return bundle

        # Hard constraints are never bypassed.
        # If top-k is too narrow and yields no valid dish, expand recall once.
        expanded = self.retriever.retrieve(
            patient,
            meal_slot,
            top_k=max(self.fallback_expand_top_k, desired_top_k * 4),
            day=day,
            history_dishes=history_dishes or [],
        )
        expanded_valid: List[RetrievedDish] = []
        for item in expanded.dishes:
            valid, _ = self.constraint_agent.validate_dish(item.dish, constraints)
            if valid:
                expanded_valid.append(item)

        if expanded_valid:
            bundle.dishes = expanded_valid
            bundle.evidence_hits = expanded.evidence_hits
            bundle.raw_evidence_chunks = expanded.raw_evidence_chunks
            bundle.graph_intent = expanded.graph_intent
            return bundle

        bundle.dishes = []
        return bundle

    def run_with_plan(
        self,
        patient: PatientProfile,
        meal_slot: str,
        constraints: ConstraintPack,
        *,
        graph_intents: Sequence[GraphIntent] | None = None,
        vector_queries: Sequence[str] | None = None,
        evidence_queries: Sequence[str] | None = None,
        day: int = 1,
        history_dishes: List[str] | None = None,
    ) -> RetrievalBundle:
        desired_top_k = max(
            self.min_top_k,
            int(self.retriever.settings.react_tool_top_k or self.retriever.settings.top_k_retrieval),
        )
        bundle = self.retriever.retrieve_with_plan(
            patient,
            meal_slot,
            graph_intents=graph_intents,
            vector_queries=vector_queries,
            evidence_queries=evidence_queries,
            top_k=desired_top_k,
            day=day,
            history_dishes=history_dishes or [],
        )
        filtered_dishes = self._filter_valid(bundle.dishes, constraints)
        if filtered_dishes:
            bundle.dishes = filtered_dishes
            return bundle

        expanded = self.retriever.retrieve_with_plan(
            patient,
            meal_slot,
            graph_intents=graph_intents,
            vector_queries=vector_queries,
            evidence_queries=evidence_queries,
            top_k=max(self.fallback_expand_top_k, desired_top_k * 4),
            day=day,
            history_dishes=history_dishes or [],
        )
        expanded_valid = self._filter_valid(expanded.dishes, constraints)
        if expanded_valid:
            bundle.dishes = expanded_valid
            bundle.evidence_hits = expanded.evidence_hits
            bundle.raw_evidence_chunks = expanded.raw_evidence_chunks
            bundle.graph_intent = expanded.graph_intent
            return bundle

        bundle.dishes = []
        return bundle

    def _filter_valid(self, dishes: Sequence[RetrievedDish], constraints: ConstraintPack) -> List[RetrievedDish]:
        filtered: List[RetrievedDish] = []
        for item in dishes:
            valid, _ = self.constraint_agent.validate_dish(item.dish, constraints)
            if valid:
                filtered.append(item)
        return filtered
