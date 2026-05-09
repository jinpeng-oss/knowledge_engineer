from __future__ import annotations

from collections import Counter
import json
import logging
import time
import threading
from uuid import uuid4
from typing import Annotated

import requests
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from app.config import get_settings
from app.schemas import (
    FeedbackRequest,
    GenericMessage,
    GraphOverview,
    MemorySnapshot,
    PlanGenerateRequest,
    PlanResponse,
    PlanUpdateRequest,
)
from app.services.bootstrap import AppContainer, build_container

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)
settings = get_settings()
allow_all_origins = settings.cors_allow_origins == ["*"]

ONTOLOGY_NODE_KEYS = [
    "Disease",
    "Dish",
    "Ingredient",
    "Feature",
    "Nutrient",
    "TCMAdvice",
    "EvidenceChunk",
    "DishCategory",
    "IngredientCategory",
    "CookingMethod",
    "MealSlot",
    "Season",
    "Region",
    "ConditionTag",
]

ONTOLOGY_REL_KEYS = [
    "HAS_FEATURE",
    "SUITABLE_FOR",
    "USES_INGREDIENT",
    "NOT_RECOMMENDED_FOR",
    "NOT_RECOMMENDED_FOR_CONDITION",
    "DISH_HAS_NUTRIENT",
    "SUPPORTS",
    "SERVED_AT",
    "COOKED_AS",
    "BELONGS_TO_CATEGORY",
    "FROM_REGION",
    "IN_SEASON",
]

app = FastAPI(
    title="慢病食养KG+RAG膳食管理智能体",
    version="0.1.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_allow_origins,
    allow_credentials=not allow_all_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def request_logging_middleware(request: Request, call_next):
    request_id = uuid4().hex[:8]
    start_ts = time.perf_counter()
    logger.info(
        "http.start rid=%s method=%s path=%s client=%s",
        request_id,
        request.method,
        request.url.path,
        request.client.host if request.client else "unknown",
    )
    try:
        response = await call_next(request)
    except Exception:
        logger.exception(
            "http.error rid=%s method=%s path=%s elapsed_ms=%.1f",
            request_id,
            request.method,
            request.url.path,
            (time.perf_counter() - start_ts) * 1000,
        )
        raise
    logger.info(
        "http.done rid=%s method=%s path=%s status=%s elapsed_ms=%.1f",
        request_id,
        request.method,
        request.url.path,
        response.status_code,
        (time.perf_counter() - start_ts) * 1000,
    )
    return response

_CONTAINER: AppContainer | None = None
_CONTAINER_LOCK = threading.Lock()


def get_container() -> AppContainer:
    global _CONTAINER
    if _CONTAINER is not None:
        return _CONTAINER
    with _CONTAINER_LOCK:
        if _CONTAINER is None:
            logger.info("container.init.start")
            _CONTAINER = build_container(settings)
            logger.info("container.init.done")
    return _CONTAINER


@app.on_event("startup")
def warmup_container_on_startup() -> None:
    try:
        logger.info("container.warmup.start")
        _ = get_container()
        logger.info("container.warmup.done")
    except Exception:
        # Keep server alive; requests can still retry lazy init path.
        logger.exception("container.warmup.failed; fallback to lazy init on first request.")


@app.get("/health", response_model=GenericMessage)
def health() -> GenericMessage:
    return GenericMessage(message="ok")


def _sse_pack(event: str, payload: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _catalog_coverage(catalog) -> tuple[int, int, int, int, Counter[str]]:
    dishes_total = 0
    dishes_with_description = 0
    dishes_with_nutrients = 0
    dishes_with_condition_tags = 0
    condition_tag_counts: Counter[str] = Counter()

    if catalog is not None and hasattr(catalog, "dishes"):
        dishes = list(getattr(catalog, "dishes", {}).values())
        dishes_total = len(dishes)
        for dish in dishes:
            if str(getattr(dish, "description", "") or "").strip():
                dishes_with_description += 1
            if getattr(dish, "nutrients", {}):
                dishes_with_nutrients += 1
            conditions = list(getattr(dish, "contraindication_conditions", []) or [])
            if conditions:
                dishes_with_condition_tags += 1
                condition_tag_counts.update(conditions)

    return (
        dishes_total,
        dishes_with_description,
        dishes_with_nutrients,
        dishes_with_condition_tags,
        condition_tag_counts,
    )


def _evidence_disease_stats(graph) -> tuple[set[str], Counter[str]]:
    diseases_with_evidence: set[str] = set()
    evidence_disease_counts: Counter[str] = Counter()

    if graph is not None and hasattr(graph, "edges"):
        for edge in getattr(graph, "edges", []):
            if getattr(edge, "rel_type", "") != "SUPPORTS" or getattr(edge, "target_label", "") != "Disease":
                continue
            disease = str(getattr(edge, "target_id", "")).strip()
            if disease:
                diseases_with_evidence.add(disease)
                evidence_disease_counts[disease] += 1

    return diseases_with_evidence, evidence_disease_counts


def _graph_overview_payload(container: AppContainer) -> dict:
    summary = container.kg_repo.graph_summary()
    graph = getattr(container.kg_repo, "graph", None)
    catalog = getattr(container.kg_repo, "catalog", None)

    node_counts = dict(summary.get("node_counts", {}))
    rel_counts = dict(summary.get("relationship_counts", {}))

    ontology_node_counts = {key: int(node_counts.get(key, 0)) for key in ONTOLOGY_NODE_KEYS}
    ontology_relationship_counts = {key: int(rel_counts.get(key, 0)) for key in ONTOLOGY_REL_KEYS}

    (
        dishes_total,
        dishes_with_description,
        dishes_with_nutrients,
        dishes_with_condition_tags,
        condition_tag_counts,
    ) = _catalog_coverage(catalog)
    diseases_with_evidence, evidence_disease_counts = _evidence_disease_stats(graph)

    coverage = {
        "dishes_total": dishes_total,
        "dishes_with_description": dishes_with_description,
        "dishes_with_nutrients": dishes_with_nutrients,
        "dishes_with_condition_tags": dishes_with_condition_tags,
        "disease_nodes": int(node_counts.get("Disease", 0)),
        "evidence_chunks": int(node_counts.get("EvidenceChunk", 0)),
        "diseases_with_evidence": len(diseases_with_evidence),
        "dish_description_coverage": round((dishes_with_description / dishes_total), 4) if dishes_total else 0.0,
        "dish_nutrient_coverage": round((dishes_with_nutrients / dishes_total), 4) if dishes_total else 0.0,
    }

    return {
        "summary": summary,
        "ontology_node_counts": ontology_node_counts,
        "ontology_relationship_counts": ontology_relationship_counts,
        "coverage": coverage,
        "condition_tag_counts": dict(condition_tag_counts),
        "evidence_disease_counts": dict(evidence_disease_counts),
    }


@app.post("/v1/plan/generate", response_model=PlanResponse)
def generate_plan(
    request: PlanGenerateRequest,
    container: Annotated[AppContainer, Depends(get_container)],
) -> PlanResponse:
    try:
        return container.orchestrator.generate(request)
    except requests.exceptions.Timeout as exc:
        logger.exception("Generate plan timed out while calling model gateway.")
        raise HTTPException(status_code=504, detail="Model gateway timeout") from exc
    except Exception as exc:
        logger.exception("Failed to generate plan")
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/v1/plan/generate/stream")
def generate_plan_stream(
    request: PlanGenerateRequest,
    container: Annotated[AppContainer, Depends(get_container)],
) -> StreamingResponse:
    def event_iter():
        try:
            for item in container.orchestrator.generate_events(request):
                event_name = str(item.get("event", "message"))
                payload = item.get("data", {})
                if not isinstance(payload, dict):
                    payload = {"value": payload}
                yield _sse_pack(event_name, payload)
        except requests.exceptions.Timeout as exc:
            logger.exception("Generate stream timed out while calling model gateway.")
            yield _sse_pack("warning", {"message": "模型网关超时，当前批次已中断。"})
            yield _sse_pack("error", {"detail": "Model gateway timeout"})
        except Exception as exc:
            logger.exception("Failed to generate plan stream")
            yield _sse_pack("error", {"detail": str(exc)})

    return StreamingResponse(
        event_iter(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/v1/plan/update", response_model=PlanResponse)
def update_plan(
    request: PlanUpdateRequest,
    container: Annotated[AppContainer, Depends(get_container)],
) -> PlanResponse:
    try:
        return container.orchestrator.update(request)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except requests.exceptions.Timeout as exc:
        logger.exception("Update plan timed out while calling model gateway.")
        raise HTTPException(status_code=504, detail="Model gateway timeout") from exc
    except Exception as exc:
        logger.exception("Failed to update plan")
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/v1/memory/feedback", response_model=GenericMessage)
def feedback(
    request: FeedbackRequest,
    container: Annotated[AppContainer, Depends(get_container)],
) -> GenericMessage:
    try:
        container.orchestrator.feedback(request)
        return GenericMessage(message="feedback recorded")
    except Exception as exc:
        logger.exception("Failed to record feedback")
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/v1/memory/{patient_id}", response_model=MemorySnapshot)
def get_memory(
    patient_id: str,
    container: Annotated[AppContainer, Depends(get_container)],
) -> MemorySnapshot:
    try:
        return container.orchestrator.get_memory(patient_id)
    except Exception as exc:
        logger.exception("Failed to get patient memory")
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/v1/plan/{plan_id}", response_model=PlanResponse)
def get_plan(
    plan_id: str,
    container: Annotated[AppContainer, Depends(get_container)],
) -> PlanResponse:
    try:
        return container.orchestrator.get_plan(plan_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Failed to get plan")
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/v1/graph/summary")
def graph_summary(container: Annotated[AppContainer, Depends(get_container)]) -> dict:
    return container.kg_repo.graph_summary()


@app.get("/v1/graph/overview", response_model=GraphOverview)
def graph_overview(container: Annotated[AppContainer, Depends(get_container)]) -> GraphOverview:
    return GraphOverview.model_validate(_graph_overview_payload(container))
