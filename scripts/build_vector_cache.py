from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.adapters.openai_compat import OpenAICompatibleAdapter
from app.config import get_settings
from app.constants import DISEASE_CANONICAL
from app.data.loader import DataLoader
from app.data.pdf_extractor import extract_evidence_chunks
from app.kg.builder import GraphBuilder
from app.kg.repository import KGRepository
from app.memory.store import PreferenceMemoryStore
from app.retrieval.retriever import MultiRouteRetriever
from app.retrieval.vector_index import VectorIndex


def main() -> None:
    parser = argparse.ArgumentParser(description="Prebuild vector cache for dish/evidence retrieval")
    parser.add_argument("--force", action="store_true", help="force rebuild cache even if cache files exist")
    args = parser.parse_args()

    settings = get_settings()
    if args.force:
        settings = replace(settings, vector_cache_force_rebuild=True)

    loader = DataLoader(settings.structured_data_dir)
    catalog = loader.load()

    evidence_chunks = []
    if settings.use_pdf_evidence:
        evidence_chunks = extract_evidence_chunks(settings.unstructured_data_dir, DISEASE_CANONICAL)

    graph = GraphBuilder().build(catalog, evidence_chunks).graph
    repo = KGRepository(catalog=catalog, graph=graph, evidence_chunks=evidence_chunks)

    adapter = OpenAICompatibleAdapter(settings)
    dish_index = VectorIndex(adapter)
    evidence_index = VectorIndex(adapter)
    memory_store = PreferenceMemoryStore(settings.memory_file)

    _ = MultiRouteRetriever.build(
        settings=settings,
        kg_repo=repo,
        memory_store=memory_store,
        dish_index=dish_index,
        evidence_index=evidence_index,
    )

    print("Vector cache ready.")
    print(f"cache_dir={settings.vector_cache_dir}")
    print(f"dish_docs={len(dish_index.documents)} evidence_docs={len(evidence_index.documents)}")


if __name__ == "__main__":
    main()
