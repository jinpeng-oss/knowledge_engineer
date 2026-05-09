from __future__ import annotations

from dataclasses import dataclass, field
import logging
import time
from typing import Dict, List, Sequence

from app.config import Settings
from app.constants import DEFAULT_SOFT_WEIGHTS
from app.data.models import DishRecord, EvidenceChunk
from app.kg.repository import KGRepository
from app.memory.store import PreferenceMemoryStore
from app.retrieval.rerank import reciprocal_rank_fusion
from app.retrieval.vector_index import SearchHit, VectorDocument, VectorIndex
from app.schemas import GraphIntent, PatientProfile

logger = logging.getLogger(__name__)


@dataclass
class RetrievedDish:
    dish: DishRecord
    score: float
    route_scores: Dict[str, float] = field(default_factory=dict)


@dataclass
class RetrievalBundle:
    dishes: List[RetrievedDish]
    evidence_hits: List[SearchHit]
    raw_evidence_chunks: List[EvidenceChunk]
    graph_intent: Dict[str, object] = field(default_factory=dict)


class MultiRouteRetriever:
    def __init__(
        self,
        settings: Settings,
        kg_repo: KGRepository,
        memory_store: PreferenceMemoryStore,
        dish_index: VectorIndex,
        evidence_index: VectorIndex,
    ) -> None:
        self.settings = settings
        self.kg_repo = kg_repo
        self.memory_store = memory_store
        self.dish_index = dish_index
        self.evidence_index = evidence_index
        self._evidence_chunk_map = {chunk.chunk_id: chunk for chunk in kg_repo.evidence_chunks}

    @classmethod
    def build(
        cls,
        settings: Settings,
        kg_repo: KGRepository,
        memory_store: PreferenceMemoryStore,
        dish_index: VectorIndex,
        evidence_index: VectorIndex,
    ) -> "MultiRouteRetriever":
        dish_docs: List[VectorDocument] = []
        for dish in kg_repo.all_dishes():
            text = " ".join(
                [
                    dish.name,
                    dish.description,
                    "、".join(dish.ingredients),
                    dish.cooking_method,
                    dish.region,
                ]
            )
            dish_docs.append(
                VectorDocument(
                    doc_id=dish.name,
                    text=text,
                    metadata={"type": "dish", "name": dish.name},
                )
            )
        if settings.vector_cache_enabled:
            dish_index.build_with_cache(
                docs=dish_docs,
                cache_dir=settings.vector_cache_dir,
                namespace="dish-index",
                force_rebuild=settings.vector_cache_force_rebuild,
            )
        else:
            dish_index.add_documents(dish_docs)

        evidence_docs: List[VectorDocument] = []
        for chunk in kg_repo.evidence_chunks:
            evidence_docs.append(
                VectorDocument(
                    doc_id=chunk.chunk_id,
                    text=chunk.text,
                    metadata={"type": "evidence", "source_name": chunk.source_name},
                )
            )
        if settings.vector_cache_enabled:
            evidence_index.build_with_cache(
                docs=evidence_docs,
                cache_dir=settings.vector_cache_dir,
                namespace="evidence-index",
                force_rebuild=settings.vector_cache_force_rebuild,
            )
        else:
            evidence_index.add_documents(evidence_docs)

        return cls(settings, kg_repo, memory_store, dish_index, evidence_index)

    def retrieve(
        self,
        patient: PatientProfile,
        meal_slot: str,
        top_k: int | None = None,
        day: int = 1,
        history_dishes: Sequence[str] | None = None,
    ) -> RetrievalBundle:
        start_ts = time.perf_counter()
        top_k = top_k or self.settings.top_k_retrieval
        query = self._build_query(patient, meal_slot, day=day, history_dishes=history_dishes or [])
        disliked_dishes = self._disliked_dish_names(patient)
        graph_intent = self._build_graph_intent(
            patient=patient,
            meal_slot=meal_slot,
            top_k=top_k,
            day=day,
            history_dishes=history_dishes or [],
        )

        t0 = time.perf_counter()
        route_a = self._route_graph(patient, graph_intent, top_k)
        graph_ms = (time.perf_counter() - t0) * 1000

        all_disease_terms = self._patient_disease_terms(patient)

        t0 = time.perf_counter()
        route_b_all = self._route_vector_dish_scores(
            query,
            max_docs=min(len(self.dish_index.documents), max(top_k * 12, top_k)),
            disease_terms=all_disease_terms,
            meal_slot=meal_slot,
        )
        route_b = sorted(route_b_all.items(), key=lambda x: x[1], reverse=True)[:top_k]
        vector_ms = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        route_d_all = self._route_memory_scores(patient, meal_slot)
        route_d = sorted(route_d_all.items(), key=lambda x: x[1], reverse=True)[:top_k]
        memory_ms = (time.perf_counter() - t0) * 1000

        route_rankings = {
            "route_a_graph": [dish for dish, _ in route_a],
            "route_b_vector": [dish for dish, _ in route_b],
            "route_d_memory": [dish for dish, _ in self._positive_rankings(route_d)],
        }
        fused = reciprocal_rank_fusion(route_rankings, k=self.settings.rrf_k)

        route_score_map = self._route_score_map(
            graph_scores={dish: score for dish, score in route_a},
            vector_scores=route_b_all,
            memory_scores=route_d_all,
        )
        results, filtered_disliked, _ = self._retrieved_dishes_from_fusion(
            patient=patient,
            meal_slot=meal_slot,
            fused=fused,
            route_score_map=route_score_map,
            disliked_dishes=disliked_dishes,
            enforce_meal_slot=False,
        )

        t0 = time.perf_counter()
        evidence_hits = self._route_evidence(
            query,
            patient.diseases,
            top_k=top_k,
            extra_disease_terms=getattr(patient, "unrecognized_diseases", []),
        )
        raw_evidence = self.kg_repo.get_evidence_for_diseases(patient.diseases, limit=top_k)
        if not raw_evidence and evidence_hits:
            fallback_chunks: List[EvidenceChunk] = []
            seen_chunk_ids: set[str] = set()
            for hit in evidence_hits:
                chunk = self._evidence_chunk_map.get(hit.doc_id)
                if chunk is None or chunk.chunk_id in seen_chunk_ids:
                    continue
                seen_chunk_ids.add(chunk.chunk_id)
                fallback_chunks.append(chunk)
                if len(fallback_chunks) >= top_k:
                    break
            if fallback_chunks:
                raw_evidence = fallback_chunks
        evidence_ms = (time.perf_counter() - t0) * 1000

        logger.info(
            (
                "retrieval.done patient_id=%s meal_slot=%s top_k=%s "
                "route_a=%s route_b_all=%s route_d_all=%s fused=%s filtered_disliked=%s "
                "evidence_hits=%s raw_evidence=%s "
                "timing_ms(graph=%.1f,vector=%.1f,memory=%.1f,evidence=%.1f,total=%.1f)"
            ),
            patient.patient_id,
            meal_slot,
            top_k,
            len(route_a),
            len(route_b_all),
            len(route_d_all),
            len(fused),
            filtered_disliked,
            len(evidence_hits),
            len(raw_evidence),
            graph_ms,
            vector_ms,
            memory_ms,
            evidence_ms,
            (time.perf_counter() - start_ts) * 1000,
        )

        return RetrievalBundle(
            dishes=results[:top_k],
            evidence_hits=evidence_hits,
            raw_evidence_chunks=raw_evidence,
            graph_intent=graph_intent.model_dump(mode="json"),
        )

    def retrieve_with_plan(
        self,
        patient: PatientProfile,
        meal_slot: str,
        *,
        graph_intents: Sequence[GraphIntent] | None = None,
        vector_queries: Sequence[str] | None = None,
        evidence_queries: Sequence[str] | None = None,
        top_k: int | None = None,
        day: int = 1,
        history_dishes: Sequence[str] | None = None,
    ) -> RetrievalBundle:
        graph_intents = list(graph_intents or [])
        vector_queries = [q.strip() for q in (vector_queries or []) if q and q.strip()]
        evidence_queries = [q.strip() for q in (evidence_queries or []) if q and q.strip()]
        if not graph_intents and not vector_queries and not evidence_queries:
            return self.retrieve(patient, meal_slot, top_k=top_k, day=day, history_dishes=history_dishes)

        start_ts = time.perf_counter()
        top_k = top_k or self.settings.top_k_retrieval
        base_query = self._build_query(patient, meal_slot, day=day, history_dishes=history_dishes or [])
        disliked_dishes = self._disliked_dish_names(patient)
        all_disease_terms = self._patient_disease_terms(patient)

        t0 = time.perf_counter()
        graph_score_map: Dict[str, float] = {}
        for raw_intent in graph_intents:
            intent = GraphIntent.model_validate(raw_intent.model_dump(mode="json"))
            intent.meal_slot = meal_slot  # type: ignore[assignment]
            intent.day = max(1, day)
            intent.top_k = max(1, min(100, top_k))
            for dish_name, score in self._route_graph(patient, intent, top_k):
                graph_score_map[dish_name] = max(float(score), graph_score_map.get(dish_name, 0.0))
        if not graph_score_map:
            fallback = self._fallback_graph_intent(patient, meal_slot, top_k, day=day)
            for dish_name, score in self._route_graph(patient, fallback, top_k):
                graph_score_map[dish_name] = max(float(score), graph_score_map.get(dish_name, 0.0))
        route_a = sorted(graph_score_map.items(), key=lambda x: x[1], reverse=True)[:top_k]
        graph_ms = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        route_b_all: Dict[str, float] = {}
        for query in vector_queries or [base_query]:
            scores = self._route_vector_dish_scores(
                query,
                max_docs=min(len(self.dish_index.documents), max(top_k * 12, top_k)),
                disease_terms=all_disease_terms,
                meal_slot=meal_slot,
            )
            for dish_name, score in scores.items():
                route_b_all[dish_name] = max(float(score), route_b_all.get(dish_name, 0.0))
        route_b = sorted(route_b_all.items(), key=lambda x: x[1], reverse=True)[:top_k]
        vector_ms = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        route_d_all = self._route_memory_scores(patient, meal_slot)
        route_d = sorted(route_d_all.items(), key=lambda x: x[1], reverse=True)[:top_k]
        memory_ms = (time.perf_counter() - t0) * 1000

        route_rankings = {
            "route_a_graph": [dish for dish, _ in route_a],
            "route_b_vector": [dish for dish, _ in route_b],
            "route_d_memory": [dish for dish, _ in self._positive_rankings(route_d)],
        }
        fused = reciprocal_rank_fusion(route_rankings, k=self.settings.rrf_k)
        route_score_map = self._route_score_map(
            graph_scores=graph_score_map,
            vector_scores=route_b_all,
            memory_scores=route_d_all,
        )
        results, filtered_disliked, filtered_slot = self._retrieved_dishes_from_fusion(
            patient=patient,
            meal_slot=meal_slot,
            fused=fused,
            route_score_map=route_score_map,
            disliked_dishes=disliked_dishes,
            enforce_meal_slot=True,
        )

        t0 = time.perf_counter()
        evidence_hits = self._merge_evidence_queries(
            evidence_queries or vector_queries or [base_query],
            patient,
            top_k=top_k,
        )
        raw_evidence = self.kg_repo.get_evidence_for_diseases(patient.diseases, limit=top_k)
        evidence_ms = (time.perf_counter() - t0) * 1000

        logger.info(
            (
                "retrieval.react.done patient_id=%s meal_slot=%s top_k=%s "
                "graph_intents=%s vector_queries=%s evidence_queries=%s "
                "route_a=%s route_b_all=%s route_d_all=%s fused=%s filtered_disliked=%s filtered_slot=%s "
                "evidence_hits=%s raw_evidence=%s "
                "timing_ms(graph=%.1f,vector=%.1f,memory=%.1f,evidence=%.1f,total=%.1f)"
            ),
            patient.patient_id,
            meal_slot,
            top_k,
            len(graph_intents),
            len(vector_queries),
            len(evidence_queries),
            len(route_a),
            len(route_b_all),
            len(route_d_all),
            len(fused),
            filtered_disliked,
            filtered_slot,
            len(evidence_hits),
            len(raw_evidence),
            graph_ms,
            vector_ms,
            memory_ms,
            evidence_ms,
            (time.perf_counter() - start_ts) * 1000,
        )

        return RetrievalBundle(
            dishes=results[:top_k],
            evidence_hits=evidence_hits,
            raw_evidence_chunks=raw_evidence,
            graph_intent={
                "react": True,
                "graph_intents": [intent.model_dump(mode="json") for intent in graph_intents],
                "vector_queries": vector_queries,
                "evidence_queries": evidence_queries,
            },
        )

    def _disliked_dish_names(self, patient: PatientProfile) -> set[str]:
        memory = self.memory_store.get_patient_memory(patient.patient_id)
        return set(memory.get("disliked_dishes", [])) | set(patient.preferences.disliked_dishes)

    @staticmethod
    def _patient_disease_terms(patient: PatientProfile) -> List[str]:
        return MultiRouteRetriever._clean_tokens(
            list(patient.diseases) + list(getattr(patient, "unrecognized_diseases", []))
        )

    @staticmethod
    def _positive_rankings(rankings: Sequence[tuple[str, float]]) -> List[tuple[str, float]]:
        return [(dish, score) for dish, score in rankings if score > 0]

    @staticmethod
    def _route_score_map(
        *,
        graph_scores: Dict[str, float],
        vector_scores: Dict[str, float],
        memory_scores: Dict[str, float],
    ) -> Dict[str, Dict[str, float]]:
        return {
            "route_a_graph": graph_scores,
            "route_b_vector": vector_scores,
            "route_d_memory": memory_scores,
        }

    def _retrieved_dishes_from_fusion(
        self,
        *,
        patient: PatientProfile,
        meal_slot: str,
        fused: Dict[str, float],
        route_score_map: Dict[str, Dict[str, float]],
        disliked_dishes: set[str],
        enforce_meal_slot: bool,
    ) -> tuple[List[RetrievedDish], int, int]:
        results: List[RetrievedDish] = []
        filtered_disliked = 0
        filtered_slot = 0

        for dish_name, rrf_score in sorted(fused.items(), key=lambda x: x[1], reverse=True):
            if dish_name in disliked_dishes:
                filtered_disliked += 1
                continue
            dish = self.kg_repo.get_dish(dish_name)
            if not dish:
                continue
            if enforce_meal_slot and dish.meal_slots and meal_slot not in dish.meal_slots:
                filtered_slot += 1
                continue

            graph_score = route_score_map["route_a_graph"].get(dish_name)
            if graph_score is None:
                graph_score = self.kg_repo.dish_graph_score(dish, patient.diseases)
                route_score_map["route_a_graph"][dish_name] = graph_score
            route_scores = {
                "route_a_graph": graph_score,
                "route_b_vector": route_score_map["route_b_vector"].get(dish_name, 0.0),
                "route_d_memory": route_score_map["route_d_memory"].get(dish_name, 0.0),
            }
            weighted = self._weighted_score(rrf_score, route_scores)
            results.append(RetrievedDish(dish=dish, score=weighted, route_scores=route_scores))

        return results, filtered_disliked, filtered_slot

    def _build_query(
        self,
        patient: PatientProfile,
        meal_slot: str,
        *,
        day: int,
        history_dishes: Sequence[str],
    ) -> str:
        all_diseases = list(patient.diseases) + list(getattr(patient, "unrecognized_diseases", []))
        disease_text = "、".join(all_diseases) if all_diseases else "慢病管理"
        symptom_text = "、".join(patient.symptoms) if patient.symptoms else ""
        preferred = "、".join(patient.preferences.preferred_ingredients + patient.preferences.preferred_dishes)
        history_text = "、".join(list(history_dishes)[-8:])
        return (
            f"第{day}天 {meal_slot} 膳食推荐 疾病:{disease_text} 症状:{symptom_text} "
            f"偏好:{preferred} 已选:{history_text}"
        )

    def _build_graph_intent(
        self,
        patient: PatientProfile,
        meal_slot: str,
        top_k: int,
        day: int,
        history_dishes: Sequence[str],
    ) -> GraphIntent:
        fallback = self._fallback_graph_intent(patient, meal_slot, top_k, day=day)
        adapter = self.dish_index.adapter
        if not adapter.settings.llm_chat_model:
            return fallback

        history_hint = "、".join(patient.preferences.disliked_dishes[:6]) or "无"
        selected_hint = "、".join(list(history_dishes)[-9:]) or "无"
        user_prompt = (
            f"患者慢病={patient.diseases}; 症状={patient.symptoms}; 过敏={patient.allergies}; "
            f"喜欢食材={patient.preferences.preferred_ingredients}; 不喜欢食材={patient.preferences.disliked_ingredients}; "
            f"不喜欢菜品={history_hint}; 已选历史菜品={selected_hint}。"
            f"请为第{day}天{meal_slot}生成图谱检索意图。"
        )
        try:
            intent = adapter.chat_json(
                schema_model=GraphIntent,
                user_prompt=user_prompt,
                system_prompt=(
                    "你是图检索规划器。只能输出图检索意图JSON，不允许生成Cypher。"
                    "字段应尽量保守，避免返回空候选。"
                ),
                timeout_s=max(1, int(adapter.settings.llm_graph_intent_timeout)),
                max_retries=0,
                validation_retries=1,
            )
            intent = GraphIntent.model_validate(intent.model_dump(mode="json"))
            # Keep backend control over critical fields.
            intent.meal_slot = meal_slot
            intent.day = max(1, day)
            intent.top_k = max(1, min(100, top_k))
            return intent
        except Exception as exc:
            logger.warning(
                "graph.intent.fallback meal_slot=%s reason=llm_failed detail=%s",
                meal_slot,
                exc,
            )
            return fallback

    def _fallback_graph_intent(self, patient: PatientProfile, meal_slot: str, top_k: int, *, day: int) -> GraphIntent:
        return GraphIntent(
            meal_slot=meal_slot,  # type: ignore[arg-type]
            day=max(1, day),
            disease_focus=list(patient.diseases[:3]),
            feature_include=[],
            feature_exclude=[],
            ingredient_include=list(patient.preferences.preferred_ingredients[:4]),
            ingredient_exclude=list((patient.preferences.disliked_ingredients + patient.allergies)[:6]),
            top_k=max(1, min(100, top_k)),
        )

    def _route_graph(self, patient: PatientProfile, intent: GraphIntent, top_k: int) -> List[tuple[str, float]]:
        diseases_focus = [d for d in intent.disease_focus if d in patient.diseases] or list(patient.diseases)
        strict_results = self._intent_filtered_graph_scores(
            meal_slot=intent.meal_slot,
            diseases=diseases_focus,
            feature_include=self._clean_tokens(intent.feature_include),
            feature_exclude=self._clean_tokens(intent.feature_exclude),
            ingredient_include=self._clean_tokens(intent.ingredient_include),
            ingredient_exclude=self._clean_tokens(intent.ingredient_exclude) + self._clean_tokens(patient.allergies),
            top_k=top_k,
            strict_include=True,
        )
        if len(strict_results) >= top_k:
            return strict_results[:top_k]

        relaxed_results = self._intent_filtered_graph_scores(
            meal_slot=intent.meal_slot,
            diseases=diseases_focus,
            feature_include=self._clean_tokens(intent.feature_include),
            feature_exclude=self._clean_tokens(intent.feature_exclude),
            ingredient_include=self._clean_tokens(intent.ingredient_include),
            ingredient_exclude=self._clean_tokens(intent.ingredient_exclude) + self._clean_tokens(patient.allergies),
            top_k=top_k,
            strict_include=False,
        )

        merged: Dict[str, float] = {name: score for name, score in strict_results}
        for name, score in relaxed_results:
            merged[name] = max(score, merged.get(name, 0.0))

        if not merged:
            return self.kg_repo.graph_ranked_dishes(
                meal_slot=intent.meal_slot,
                diseases=diseases_focus,
                top_k=top_k,
            )
        return sorted(merged.items(), key=lambda item: item[1], reverse=True)[:top_k]

    def _intent_filtered_graph_scores(
        self,
        *,
        meal_slot: str,
        diseases: List[str],
        feature_include: List[str],
        feature_exclude: List[str],
        ingredient_include: List[str],
        ingredient_exclude: List[str],
        top_k: int,
        strict_include: bool,
    ) -> List[tuple[str, float]]:
        rows: List[tuple[str, float]] = []
        for dish in self.kg_repo.get_dishes_by_meal_slot(meal_slot):
            if self.kg_repo.is_contraindicated(dish, diseases):
                continue
            if self._contains_any_token(dish.ingredients, ingredient_exclude):
                continue

            dish_features = self.kg_repo.get_dish_feature_set(dish)
            if feature_exclude and any(self._token_match(feature, token) for feature in dish_features for token in feature_exclude):
                continue

            include_ing_hit = (not ingredient_include) or self._contains_any_token(dish.ingredients, ingredient_include)
            include_feature_hit = (not feature_include) or any(
                self._token_match(feature, token) for feature in dish_features for token in feature_include
            )
            if strict_include and not (include_ing_hit and include_feature_hit):
                continue

            graph_score = self.kg_repo.dish_graph_score(dish, diseases)
            boost = 0.0
            if include_ing_hit and ingredient_include:
                boost += 0.06
            if include_feature_hit and feature_include:
                boost += 0.06
            rows.append((dish.name, round(graph_score + boost, 6)))

        rows.sort(key=lambda item: item[1], reverse=True)
        return rows[:top_k]

    def _route_vector_dish_scores(
        self,
        query: str,
        max_docs: int | None = None,
        *,
        disease_terms: Sequence[str] | None = None,
        meal_slot: str | None = None,
    ) -> Dict[str, float]:
        if len(self.dish_index.documents) == 0:
            return {}
        top_n = max_docs if max_docs is not None else len(self.dish_index.documents)
        merged: Dict[str, float] = {}

        def merge_hits(hits: List[SearchHit], *, weight: float = 1.0) -> None:
            for hit in hits:
                score = float(hit.score) * weight
                prev = merged.get(hit.doc_id)
                if prev is None or score > prev:
                    merged[hit.doc_id] = score

        # Main semantic query.
        merge_hits(self.dish_index.search(query, top_k=top_n), weight=1.0)

        # Disease-wise semantic fallback/expansion:
        # even if disease is not canonical, give vector route a chance to pull related dishes.
        for disease in self._clean_tokens(disease_terms or [])[:12]:
            expanded_query = f"{disease} {meal_slot or ''} 适宜 菜品 食材 做法".strip()
            merge_hits(self.dish_index.search(expanded_query, top_k=max(16, min(top_n, 240))), weight=0.93)

        raw_scores = merged
        return self._normalize_scores(raw_scores)

    def _route_memory_scores(self, patient: PatientProfile, meal_slot: str) -> Dict[str, float]:
        memory = self.memory_store.get_patient_memory(patient.patient_id)
        liked = set(memory.get("liked_dishes", [])) | set(patient.preferences.preferred_dishes)
        disliked = set(memory.get("disliked_dishes", [])) | set(patient.preferences.disliked_dishes)
        liked_ingredients = set(memory.get("liked_ingredients", [])) | set(patient.preferences.preferred_ingredients)
        disliked_ingredients = set(memory.get("disliked_ingredients", [])) | set(patient.preferences.disliked_ingredients)
        dish_feedback = memory.get("dish_feedback", {})
        ingredient_feedback = memory.get("ingredient_feedback", {})

        candidate_dishes = self.kg_repo.get_dishes_by_meal_slot(meal_slot)
        scored: Dict[str, float] = {}
        for dish in candidate_dishes:
            score = 0.0
            explicit_feedback = dish_feedback.get(dish.name)
            if explicit_feedback == "like":
                score += 1.2
            elif explicit_feedback == "dislike":
                score -= 1.2
            elif explicit_feedback == "replace":
                score -= 0.8
            if dish.name in liked:
                score += 1.0
            if dish.name in disliked:
                score -= 1.0

            like_hits = 0
            dislike_hits = 0
            for ingredient in dish.ingredients:
                if any(self._token_match(ingredient, target) for target in liked_ingredients):
                    like_hits += 1
                if any(self._token_match(ingredient, target) for target in disliked_ingredients):
                    dislike_hits += 1

                has_like_feedback = any(
                    feedback == "like" and self._token_match(ingredient, key)
                    for key, feedback in ingredient_feedback.items()
                )
                has_negative_feedback = any(
                    feedback in {"dislike", "replace"} and self._token_match(ingredient, key)
                    for key, feedback in ingredient_feedback.items()
                )
                if has_like_feedback:
                    like_hits += 1
                if has_negative_feedback:
                    dislike_hits += 1

            # Ingredient-level memory: positive and negative preferences refine dish ranking.
            score += 0.35 * like_hits
            score -= 0.45 * dislike_hits
            scored[dish.name] = round(score, 6)

        return scored

    def _route_evidence(
        self,
        query: str,
        diseases: List[str],
        top_k: int,
        extra_disease_terms: Sequence[str] | None = None,
    ) -> List[SearchHit]:
        known_diseases = self._clean_tokens(diseases)
        known_disease_set = set(known_diseases)
        extra_terms = self._clean_tokens(extra_disease_terms or [])
        all_disease_terms = list(dict.fromkeys(known_diseases + extra_terms))

        merged: Dict[str, SearchHit] = {}

        def merge_hits(hits: List[SearchHit], *, weight: float = 1.0) -> None:
            for hit in hits:
                score = float(hit.score) * weight
                existing = merged.get(hit.doc_id)
                if existing is None or score > existing.score:
                    merged[hit.doc_id] = SearchHit(
                        doc_id=hit.doc_id,
                        score=score,
                        text=hit.text,
                        metadata=hit.metadata,
                    )

        # Base query.
        merge_hits(self.evidence_index.search(query, top_k=max(top_k * 2, top_k)))
        # Disease-wise semantic expansion:
        # known diseases reinforce targeted recall; unknown diseases still get a semantic chance.
        for term in all_disease_terms[:12]:
            weight = 1.0 if term in known_disease_set else 0.92
            merge_hits(
                self.evidence_index.search(f"{term} 营养治疗 食养 膳食建议", top_k=max(8, top_k)),
                weight=weight,
            )

        all_hits = sorted(merged.values(), key=lambda item: item.score, reverse=True)
        if not all_hits:
            return []

        disease_hits: List[SearchHit] = []
        if known_disease_set:
            for hit in all_hits:
                chunk = self._evidence_chunk_map.get(hit.doc_id)
                if chunk is None:
                    continue
                if known_disease_set & set(chunk.diseases):
                    disease_hits.append(hit)

        known_text_hits: List[SearchHit] = []
        if known_diseases:
            for hit in all_hits:
                text = (hit.text or "").lower()
                if any(term.lower() in text for term in known_diseases):
                    known_text_hits.append(hit)

        unknown_disease_hits: List[SearchHit] = []
        if extra_terms:
            for hit in all_hits:
                text = (hit.text or "").lower()
                if any(term.lower() in text for term in extra_terms):
                    unknown_disease_hits.append(hit)

        ordered: List[SearchHit] = []
        seen: set[str] = set()
        for group in (disease_hits, known_text_hits, unknown_disease_hits, all_hits):
            for hit in group:
                if hit.doc_id in seen:
                    continue
                seen.add(hit.doc_id)
                ordered.append(hit)
                if len(ordered) >= top_k:
                    return ordered

        return ordered[:top_k]

    def _merge_evidence_queries(
        self,
        queries: Sequence[str],
        patient: PatientProfile,
        *,
        top_k: int,
    ) -> List[SearchHit]:
        merged: Dict[str, SearchHit] = {}
        for query in queries:
            for hit in self._route_evidence(
                query,
                patient.diseases,
                top_k=top_k,
                extra_disease_terms=getattr(patient, "unrecognized_diseases", []),
            ):
                existing = merged.get(hit.doc_id)
                if existing is None or float(hit.score) > float(existing.score):
                    merged[hit.doc_id] = hit
        return sorted(merged.values(), key=lambda item: item.score, reverse=True)[:top_k]

    @staticmethod
    def _weighted_score(rrf_score: float, route_scores: Dict[str, float]) -> float:
        semantic = route_scores.get("route_b_vector", 0.0)
        graph = route_scores.get("route_a_graph", 0.0)
        memory = route_scores.get("route_d_memory", 0.0)
        final = (
            rrf_score
            + DEFAULT_SOFT_WEIGHTS["semantic_score"] * semantic
            + DEFAULT_SOFT_WEIGHTS["graph_score"] * graph
            + DEFAULT_SOFT_WEIGHTS["preference_match"] * memory
        )
        return round(final, 6)

    @staticmethod
    def _token_match(source: str, target: str) -> bool:
        s = (source or "").strip()
        t = (target or "").strip()
        if not s or not t:
            return False
        return s in t or t in s

    def _contains_any_token(self, source_items: Sequence[str], tokens: Sequence[str]) -> bool:
        if not tokens:
            return False
        for source in source_items:
            for token in tokens:
                if self._token_match(source, token):
                    return True
        return False

    @staticmethod
    def _clean_tokens(tokens: Sequence[str]) -> List[str]:
        cleaned: List[str] = []
        for token in tokens:
            value = (token or "").strip()
            if value:
                cleaned.append(value)
        return cleaned

    @staticmethod
    def _normalize_scores(raw_scores: Dict[str, float]) -> Dict[str, float]:
        if not raw_scores:
            return {}
        values = list(raw_scores.values())
        max_v = max(values)
        min_v = min(values)
        if max_v - min_v <= 1e-12:
            # If all vectors are almost identical, keep a tiny non-zero signal for ranking visibility.
            return {key: 0.01 for key in raw_scores}
        return {key: (value - min_v) / (max_v - min_v) for key, value in raw_scores.items()}
