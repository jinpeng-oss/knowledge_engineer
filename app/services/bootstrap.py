from __future__ import annotations

import logging
from dataclasses import dataclass

from app.adapters.openai_compat import OpenAICompatibleAdapter
from app.agents.constraint import ReActConstraintAgent
from app.agents.day_planner import DayPlannerAgent
from app.agents.intake import IntakeAgent
from app.agents.orchestrator import DietReActPlanner
from app.agents.react_retriever import ReActRetrievalPlanner
from app.agents.retriever_agent import RetrieverAgent
from app.config import Settings
from app.constants import DISEASE_CANONICAL
from app.data.loader import DataLoader
from app.kg.builder import GraphBuilder
from app.kg.repository import KGRepository
from app.memory.store import PreferenceMemoryStore
from app.retrieval.retriever import MultiRouteRetriever
from app.retrieval.vector_index import VectorIndex
from app.services.artifact_cache import ArtifactCacheManager
from app.services.plan_store import PlanStore

logger = logging.getLogger(__name__)


@dataclass
class AppContainer:
    settings: Settings
    orchestrator: DietReActPlanner
    kg_repo: object


def build_container(settings: Settings) -> AppContainer:
    logger.info("Loading structured data from %s", settings.structured_data_dir)
    loader = DataLoader(settings.structured_data_dir)
    artifact_cache = ArtifactCacheManager(settings)
    catalog, structured_sig = artifact_cache.load_or_build_catalog(loader)

    evidence_chunks, evidence_sig = artifact_cache.load_or_build_evidence_chunks(
        use_pdf_evidence=settings.use_pdf_evidence,
        unstructured_dir=settings.unstructured_data_dir,
        disease_vocab=DISEASE_CANONICAL,
    )

    builder = GraphBuilder()
    graph = artifact_cache.load_or_build_graph(
        builder=builder,
        catalog=catalog,
        evidence_chunks=evidence_chunks,
        structured_signature=structured_sig,
        evidence_signature=evidence_sig,
    )
    kg_repo: object = KGRepository(catalog=catalog, graph=graph, evidence_chunks=evidence_chunks)

    backend = settings.graph_backend.strip().lower()
    if backend == "neo4j":
        try:
            from app.kg.neo4j_repository import Neo4jKGRepository
            from app.kg.neo4j_store import Neo4jGraphStore

            store = Neo4jGraphStore(
                uri=settings.neo4j_uri,
                user=settings.neo4j_user,
                password=settings.neo4j_password,
                database=settings.neo4j_database,
            )
            if settings.neo4j_import_on_start:
                store.import_graph(
                    graph,
                    clear_first=settings.neo4j_clear_on_import,
                )
                logger.info("Imported graph into Neo4j database: %s", settings.neo4j_database)

            kg_repo = Neo4jKGRepository(
                catalog=catalog,
                graph=graph,
                evidence_chunks=evidence_chunks,
                driver=store.driver,
                database=settings.neo4j_database,
            )
            logger.info("Using Neo4j graph backend: %s", settings.neo4j_uri)
            # Verify connection early and gracefully fallback if unavailable.
            _ = kg_repo.graph_summary()
        except Exception:
            logger.exception("Failed to initialize Neo4j backend; falling back to in-memory graph.")
            kg_repo = KGRepository(catalog=catalog, graph=graph, evidence_chunks=evidence_chunks)

    adapter = OpenAICompatibleAdapter(settings)
    dish_index = VectorIndex(adapter)
    evidence_index = VectorIndex(adapter)

    memory_store = PreferenceMemoryStore(settings.memory_file)
    plan_store = PlanStore(settings.plan_store_file)

    retriever = MultiRouteRetriever.build(
        settings=settings,
        kg_repo=kg_repo,
        memory_store=memory_store,
        dish_index=dish_index,
        evidence_index=evidence_index,
    )

    constraint_tool = ReActConstraintAgent(adapter=adapter)
    retrieval_tool = RetrieverAgent(retriever=retriever, constraint_agent=constraint_tool)
    meal_planning_tool = DayPlannerAgent(
        adapter=adapter,
        constraint_agent=constraint_tool,
        kg_repo=kg_repo,
    )
    orchestrator = DietReActPlanner(
        intake_tool=IntakeAgent(),
        constraint_tool=constraint_tool,
        retrieval_tool=retrieval_tool,
        meal_planning_tool=meal_planning_tool,
        memory_store=memory_store,
        plan_store=plan_store,
        kg_repo=kg_repo,
        react_query_planner=ReActRetrievalPlanner(
            adapter=adapter,
            retriever_agent=retrieval_tool,
        ),
    )

    try:
        logger.info("Knowledge graph summary: %s", kg_repo.graph_summary())
    except Exception:
        logger.exception("Failed to fetch graph summary from active backend.")
    return AppContainer(settings=settings, orchestrator=orchestrator, kg_repo=kg_repo)
