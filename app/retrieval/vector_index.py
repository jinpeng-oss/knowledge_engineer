from __future__ import annotations

import hashlib
import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np

from app.adapters.openai_compat import OpenAICompatibleAdapter

logger = logging.getLogger(__name__)


@dataclass
class VectorDocument:
    doc_id: str
    text: str
    metadata: Dict[str, str]


@dataclass
class SearchHit:
    doc_id: str
    score: float
    text: str
    metadata: Dict[str, str]


class VectorIndex:
    def __init__(self, adapter: OpenAICompatibleAdapter) -> None:
        self.adapter = adapter
        self.documents: List[VectorDocument] = []
        self.matrix: np.ndarray | None = None

    def add_documents(self, docs: List[VectorDocument]) -> None:
        if not docs:
            return
        arr = self._embed_docs(docs)
        self._set_index(docs, arr)

    def build_with_cache(
        self,
        docs: List[VectorDocument],
        cache_dir: Path,
        namespace: str,
        force_rebuild: bool = False,
    ) -> None:
        if not docs:
            self.documents = []
            self.matrix = None
            return

        cache_dir.mkdir(parents=True, exist_ok=True)
        fingerprint = _fingerprint_docs(docs)
        safe_ns = _sanitize_namespace(namespace)
        dim = self._target_dim()
        model_tag = _sanitize_namespace(self.adapter.settings.llm_embed_model or "fallback")
        dim_tag = f"d{dim}" if dim is not None else "dvar"
        cache_key = f"{safe_ns}-{model_tag}-{dim_tag}-{fingerprint}"
        meta_path = cache_dir / f"{cache_key}.json"
        matrix_path = cache_dir / f"{cache_key}.npy"

        if not force_rebuild and meta_path.exists() and matrix_path.exists():
            if self._load_cache(meta_path, matrix_path):
                logger.info("Vector cache loaded: %s", cache_key)
                return
            logger.warning("Vector cache corrupted, rebuilding: %s", cache_key)

        arr = self._embed_docs(docs)
        self._set_index(docs, arr)
        self._save_cache(meta_path, matrix_path)
        _cleanup_old_cache(cache_dir, safe_ns, keep_key=cache_key)
        logger.info("Vector cache built: %s", cache_key)

    def search(self, query: str, top_k: int = 10) -> List[SearchHit]:
        if self.matrix is None or len(self.documents) == 0:
            return []
        start_ts = time.perf_counter()

        expected_dim = int(self.matrix.shape[1])
        query_emb = np.array(self.adapter.embed([query], expected_dim=expected_dim), dtype=np.float32)
        if query_emb.ndim != 2 or query_emb.shape[0] != 1:
            logger.warning("Invalid query embedding shape: %s", query_emb.shape)
            return []
        if query_emb.shape[1] != expected_dim:
            logger.warning(
                "Query embedding dimension mismatch: expected=%s got=%s, resizing for compatibility",
                expected_dim,
                int(query_emb.shape[1]),
            )
            if query_emb.shape[1] > expected_dim:
                query_emb = query_emb[:, :expected_dim]
            else:
                pad = np.zeros((1, expected_dim - query_emb.shape[1]), dtype=np.float32)
                query_emb = np.concatenate([query_emb, pad], axis=1)
        query_emb = _normalize(query_emb)[0]

        scores = self.matrix @ query_emb
        top_indices = np.argsort(scores)[::-1][:top_k]

        hits: List[SearchHit] = []
        for idx in top_indices:
            doc = self.documents[int(idx)]
            hits.append(
                SearchHit(
                    doc_id=doc.doc_id,
                    score=float(scores[int(idx)]),
                    text=doc.text,
                    metadata=doc.metadata,
                )
            )
        elapsed_ms = (time.perf_counter() - start_ts) * 1000
        if elapsed_ms >= 120:
            logger.info(
                "vector.search elapsed_ms=%.1f docs=%s top_k=%s dim=%s",
                elapsed_ms,
                len(self.documents),
                top_k,
                expected_dim,
            )
        return hits

    def _embed_docs(self, docs: List[VectorDocument]) -> np.ndarray:
        embeddings = self.adapter.embed([d.text for d in docs], expected_dim=self._target_dim())
        arr = np.array(embeddings, dtype=np.float32)
        return _normalize(arr)

    def _set_index(self, docs: List[VectorDocument], matrix: np.ndarray) -> None:
        self.documents = list(docs)
        self.matrix = matrix

    def _save_cache(self, meta_path: Path, matrix_path: Path) -> None:
        if self.matrix is None:
            return
        payload = {
            "documents": [
                {"doc_id": doc.doc_id, "text": doc.text, "metadata": doc.metadata}
                for doc in self.documents
            ]
        }
        meta_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        np.save(matrix_path, self.matrix)

    def _load_cache(self, meta_path: Path, matrix_path: Path) -> bool:
        try:
            payload = json.loads(meta_path.read_text(encoding="utf-8"))
            docs_raw = payload.get("documents", [])
            docs: List[VectorDocument] = [
                VectorDocument(
                    doc_id=str(item.get("doc_id", "")),
                    text=str(item.get("text", "")),
                    metadata=dict(item.get("metadata", {})),
                )
                for item in docs_raw
            ]
            matrix = np.load(matrix_path).astype(np.float32)
            if len(docs) == 0 or matrix.ndim != 2 or matrix.shape[0] != len(docs):
                return False
            dim = self._target_dim()
            if dim is not None and int(matrix.shape[1]) != dim:
                logger.info(
                    "Vector cache dimension mismatch, expect %s got %s, cache will be rebuilt.",
                    dim,
                    int(matrix.shape[1]),
                )
                return False
            self._set_index(docs, _normalize(matrix))
            return True
        except Exception:
            logger.exception("Failed to load vector cache")
            return False

    def _target_dim(self) -> int | None:
        dim = int(self.adapter.settings.llm_embed_dim)
        return dim if dim > 0 else None



def _normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1, norms)
    return matrix / norms


def _fingerprint_docs(docs: List[VectorDocument]) -> str:
    hasher = hashlib.sha1()
    for doc in docs:
        hasher.update(doc.doc_id.encode("utf-8"))
        hasher.update(b"\0")
        hasher.update(doc.text.encode("utf-8"))
        hasher.update(b"\0")
    return hasher.hexdigest()[:16]


def _sanitize_namespace(namespace: str) -> str:
    return "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in namespace).strip("_") or "index"


def _cleanup_old_cache(cache_dir: Path, namespace: str, keep_key: str) -> None:
    for path in cache_dir.glob(f"{namespace}-*"):
        if path.stem == keep_key:
            continue
        try:
            path.unlink()
        except FileNotFoundError:
            continue
        except Exception:
            logger.warning("Failed to remove old cache file: %s", path)
