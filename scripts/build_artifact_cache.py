from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import get_settings
from app.constants import DISEASE_CANONICAL
from app.data.loader import DataLoader
from app.kg.builder import GraphBuilder
from app.services.artifact_cache import ArtifactCacheManager


def main() -> None:
    parser = argparse.ArgumentParser(description="Prebuild structured/pdf/graph artifact cache")
    parser.add_argument("--force", action="store_true", help="force rebuild all artifact caches")
    args = parser.parse_args()

    settings = get_settings()
    if args.force:
        settings = replace(settings, artifact_cache_force_rebuild=True)

    manager = ArtifactCacheManager(settings)
    loader = DataLoader(settings.structured_data_dir)
    catalog, structured_sig = manager.load_or_build_catalog(loader)
    evidence_chunks, evidence_sig = manager.load_or_build_evidence_chunks(
        use_pdf_evidence=settings.use_pdf_evidence,
        unstructured_dir=settings.unstructured_data_dir,
        disease_vocab=DISEASE_CANONICAL,
    )
    graph = manager.load_or_build_graph(
        builder=GraphBuilder(),
        catalog=catalog,
        evidence_chunks=evidence_chunks,
        structured_signature=structured_sig,
        evidence_signature=evidence_sig,
    )

    print("Artifact cache ready.")
    print(f"cache_dir={settings.artifact_cache_dir}")
    print(
        f"ingredients={len(catalog.ingredients)} dishes={len(catalog.dishes)} "
        f"evidence={len(evidence_chunks)} edges={len(graph.edges)}"
    )


if __name__ == "__main__":
    main()
