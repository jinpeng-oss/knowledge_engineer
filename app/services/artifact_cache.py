from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import asdict
from pathlib import Path
from typing import Iterable, List, Sequence

from app.config import Settings
from app.constants import DISEASE_CANONICAL
from app.data.loader import DataCatalog, DataLoader
from app.data.models import DishRecord, EvidenceChunk, FeatureDiseaseRecord, IngredientRecord, TCMAdviceRecord
from app.kg.builder import GraphBuilder
from app.kg.graph import GraphEdge, GraphNode, KnowledgeGraph

logger = logging.getLogger(__name__)

CACHE_VERSION = "v3"


class ArtifactCacheManager:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.enabled = settings.artifact_cache_enabled
        self.force_rebuild = settings.artifact_cache_force_rebuild
        self.cache_dir = settings.artifact_cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def load_or_build_catalog(self, loader: DataLoader) -> tuple[DataCatalog, str]:
        signature = _fingerprint_files(loader.structured_data_dir.glob("*.xlsx"))
        namespace = "structured"

        if self.enabled and not self.force_rebuild:
            cached = self._load_payload(namespace, signature)
            if cached is not None:
                logger.info("Loaded structured data cache (%s)", signature)
                return _catalog_from_json(cached), signature

        catalog = loader.load()
        if self.enabled:
            self._save_payload(namespace, signature, _catalog_to_json(catalog))
            logger.info("Saved structured data cache (%s)", signature)
        return catalog, signature

    def load_or_build_evidence_chunks(
        self,
        use_pdf_evidence: bool,
        unstructured_dir: Path,
        disease_vocab: Iterable[str] = DISEASE_CANONICAL,
    ) -> tuple[List[EvidenceChunk], str]:
        if not use_pdf_evidence:
            return [], "pdf-disabled"

        disease_tokens = sorted(set(disease_vocab))
        base_signature = _fingerprint_files(unstructured_dir.glob("*.pdf"))
        signature = _hash_text(f"{base_signature}|{','.join(disease_tokens)}")
        namespace = "pdf-evidence"

        if self.enabled and not self.force_rebuild:
            cached = self._load_payload(namespace, signature)
            if cached is not None:
                logger.info("Loaded PDF evidence cache (%s)", signature)
                return _evidence_from_json(cached), signature

        from app.data.pdf_extractor import extract_evidence_chunks

        chunks = extract_evidence_chunks(unstructured_dir, disease_tokens)
        if self.enabled:
            self._save_payload(namespace, signature, _evidence_to_json(chunks))
            logger.info("Saved PDF evidence cache (%s)", signature)
        return chunks, signature

    def load_or_build_graph(
        self,
        builder: GraphBuilder,
        catalog: DataCatalog,
        evidence_chunks: Sequence[EvidenceChunk],
        structured_signature: str,
        evidence_signature: str,
    ) -> KnowledgeGraph:
        graph_schema_version = str(getattr(builder, "schema_version", "v1"))
        signature = _hash_text(
            (
                f"{CACHE_VERSION}|graph_schema={graph_schema_version}|"
                f"{structured_signature}|{evidence_signature}|"
                f"{len(catalog.ingredients)}|{len(catalog.dishes)}"
            )
        )
        namespace = "kg-graph"

        if self.enabled and not self.force_rebuild:
            cached = self._load_payload(namespace, signature)
            if cached is not None:
                logger.info("Loaded graph cache (%s)", signature)
                return _graph_from_json(cached)

        graph = builder.build(catalog, evidence_chunks).graph
        if self.enabled:
            self._save_payload(namespace, signature, _graph_to_json(graph))
            logger.info("Saved graph cache (%s)", signature)
        return graph

    def _load_payload(self, namespace: str, signature: str) -> dict | None:
        meta_path = self.cache_dir / f"{namespace}.meta.json"
        if not meta_path.exists():
            return None
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta.get("version") != CACHE_VERSION:
                return None
            if meta.get("signature") != signature:
                return None
            data_file = str(meta.get("data_file", "")).strip()
            if not data_file:
                return None
            data_path = self.cache_dir / data_file
            if not data_path.exists():
                return None
            return json.loads(data_path.read_text(encoding="utf-8"))
        except Exception:
            logger.exception("Failed to load cache metadata: %s", meta_path)
            return None

    def _save_payload(self, namespace: str, signature: str, payload: dict) -> None:
        data_name = f"{namespace}-{signature}.json"
        data_path = self.cache_dir / data_name
        meta_path = self.cache_dir / f"{namespace}.meta.json"

        data_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        meta = {"version": CACHE_VERSION, "signature": signature, "data_file": data_name}
        meta_path.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
        self._cleanup_namespace(namespace, keep_file=data_name)

    def _cleanup_namespace(self, namespace: str, keep_file: str) -> None:
        for path in self.cache_dir.glob(f"{namespace}-*.json"):
            if path.name == keep_file:
                continue
            try:
                path.unlink()
            except FileNotFoundError:
                continue
            except Exception:
                logger.warning("Failed to remove stale cache file: %s", path)


def _fingerprint_files(paths: Iterable[Path]) -> str:
    rows = []
    for path in sorted(set(paths)):
        if not path.is_file():
            continue
        stat = path.stat()
        rows.append([str(path), int(stat.st_size), int(stat.st_mtime_ns)])
    payload = json.dumps(rows, ensure_ascii=False, separators=(",", ":"))
    return _hash_text(payload)


def _hash_text(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]


def _catalog_to_json(catalog: DataCatalog) -> dict:
    return {
        "ingredients": {name: asdict(record) for name, record in catalog.ingredients.items()},
        "dishes": {name: asdict(record) for name, record in catalog.dishes.items()},
        "feature_disease_records": [asdict(record) for record in catalog.feature_disease_records],
        "tcm_advice_records": [asdict(record) for record in catalog.tcm_advice_records],
    }


def _catalog_from_json(payload: dict) -> DataCatalog:
    ingredients = {
        name: IngredientRecord(**record)
        for name, record in dict(payload.get("ingredients", {})).items()
    }
    dishes = {
        name: DishRecord(**record)
        for name, record in dict(payload.get("dishes", {})).items()
    }
    feature_records = [FeatureDiseaseRecord(**record) for record in list(payload.get("feature_disease_records", []))]
    advice_records = [TCMAdviceRecord(**record) for record in list(payload.get("tcm_advice_records", []))]
    return DataCatalog(
        ingredients=ingredients,
        dishes=dishes,
        feature_disease_records=feature_records,
        tcm_advice_records=advice_records,
    )


def _evidence_to_json(chunks: Sequence[EvidenceChunk]) -> dict:
    return {"chunks": [asdict(chunk) for chunk in chunks]}


def _evidence_from_json(payload: dict) -> List[EvidenceChunk]:
    return [EvidenceChunk(**item) for item in list(payload.get("chunks", []))]


def _graph_to_json(graph: KnowledgeGraph) -> dict:
    nodes = [
        {"label": node.label, "node_id": node.node_id, "properties": node.properties}
        for label_nodes in graph.nodes.values()
        for node in label_nodes.values()
    ]
    edges = [
        {
            "source_label": edge.source_label,
            "source_id": edge.source_id,
            "rel_type": edge.rel_type,
            "target_label": edge.target_label,
            "target_id": edge.target_id,
            "properties": edge.properties,
        }
        for edge in graph.edges
    ]
    return {"nodes": nodes, "edges": edges}


def _graph_from_json(payload: dict) -> KnowledgeGraph:
    graph = KnowledgeGraph()
    for raw in list(payload.get("nodes", [])):
        node = GraphNode(
            label=str(raw.get("label", "")),
            node_id=str(raw.get("node_id", "")),
            properties=dict(raw.get("properties", {})),
        )
        graph.add_node(node.label, node.node_id, **node.properties)
    for raw in list(payload.get("edges", [])):
        edge = GraphEdge(
            source_label=str(raw.get("source_label", "")),
            source_id=str(raw.get("source_id", "")),
            rel_type=str(raw.get("rel_type", "")),
            target_label=str(raw.get("target_label", "")),
            target_id=str(raw.get("target_id", "")),
            properties=dict(raw.get("properties", {})),
        )
        graph.add_edge(
            edge.source_label,
            edge.source_id,
            edge.rel_type,
            edge.target_label,
            edge.target_id,
            **edge.properties,
        )
    return graph
