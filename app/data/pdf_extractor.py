from __future__ import annotations

import hashlib
import logging
import re
import subprocess
from pathlib import Path
from typing import Dict, Iterable, List

from app.constants import DISEASE_ALIASES, DISEASE_CANONICAL, EVIDENCE_DISEASE_HINTS, EVIDENCE_GENERAL_KEYWORDS
from app.data.models import EvidenceChunk

logger = logging.getLogger(__name__)


def extract_evidence_chunks(unstructured_dir: Path, disease_vocab: Iterable[str]) -> List[EvidenceChunk]:
    disease_list = _canonicalize_disease_vocab(disease_vocab)
    disease_term_map = _build_disease_term_map(disease_list)
    chunks: List[EvidenceChunk] = []

    for pdf_path in sorted(unstructured_dir.glob("*.pdf")):
        text = _extract_text(pdf_path)
        if not text.strip():
            continue

        seen_ids: set[str] = set()
        for segment in _segment_text(text):
            matched = _match_diseases(segment, disease_term_map)
            if not matched:
                matched = _infer_diseases_by_keywords(segment, disease_list)
            if not matched:
                continue

            digest = hashlib.sha1(f"{pdf_path.name}:{segment}".encode("utf-8")).hexdigest()[:16]
            chunk_id = f"pdf-{digest}"
            if chunk_id in seen_ids:
                continue
            seen_ids.add(chunk_id)
            chunks.append(
                EvidenceChunk(
                    chunk_id=chunk_id,
                    source_name=pdf_path.name,
                    source_type="pdf",
                    text=segment,
                    diseases=sorted(set(matched)),
                )
            )

    return chunks


def _extract_text(pdf_path: Path) -> str:
    text = _extract_with_pypdf(pdf_path)
    if text.strip():
        return text
    return _extract_with_pdftotext(pdf_path)


def _extract_with_pypdf(pdf_path: Path) -> str:
    try:
        from pypdf import PdfReader

        reader = PdfReader(str(pdf_path))
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n".join(pages)
    except Exception:
        logger.exception("Failed to extract PDF by pypdf: %s", pdf_path)
        return ""


def _extract_with_pdftotext(pdf_path: Path) -> str:
    try:
        result = subprocess.run(
            ["pdftotext", str(pdf_path), "-"],
            check=True,
            capture_output=True,
            text=True,
        )
        return result.stdout
    except Exception:
        logger.exception("Failed to extract PDF by pdftotext: %s", pdf_path)
        return ""


def _segment_text(text: str, max_chars: int = 360) -> List[str]:
    cleaned = re.sub(r"\s+", " ", text)
    paragraphs = re.split(r"[。！？]\s*", cleaned)

    chunks: List[str] = []
    current = ""
    for sentence in paragraphs:
        sentence = sentence.strip()
        if not sentence:
            continue
        if len(current) + len(sentence) + 1 <= max_chars:
            current = f"{current}。{sentence}" if current else sentence
        else:
            if current:
                chunks.append(current)
            current = sentence

    if current:
        chunks.append(current)

    return chunks


def _canonicalize_disease_vocab(disease_vocab: Iterable[str]) -> List[str]:
    canonical: List[str] = []
    for token in disease_vocab:
        value = str(token or "").strip()
        if not value:
            continue
        if value in DISEASE_CANONICAL:
            canonical.append(value)
            continue
        if value in DISEASE_ALIASES:
            canonical.append(value)
            continue
        for disease, aliases in DISEASE_ALIASES.items():
            if value == disease or value in aliases:
                canonical.append(disease)
                break
    if not canonical:
        canonical = list(DISEASE_CANONICAL)
    return sorted(set(canonical))


def _build_disease_term_map(disease_list: List[str]) -> Dict[str, str]:
    term_map: Dict[str, str] = {}
    for disease in disease_list:
        for term in [disease] + DISEASE_ALIASES.get(disease, []):
            normalized = str(term or "").strip()
            if not normalized:
                continue
            term_map[normalized] = disease
    return term_map


def _contains_term(text: str, term: str) -> bool:
    if not term:
        return False
    if term.isascii():
        return term.lower() in text.lower()
    return term in text


def _match_diseases(segment: str, term_map: Dict[str, str]) -> List[str]:
    matched: List[str] = []
    for term, disease in term_map.items():
        if _contains_term(segment, term):
            matched.append(disease)
    return sorted(set(matched))


def _infer_diseases_by_keywords(segment: str, disease_list: List[str]) -> List[str]:
    if not any(_contains_term(segment, token) for token in EVIDENCE_GENERAL_KEYWORDS):
        return []

    inferred: List[str] = []
    for disease in disease_list:
        hints = EVIDENCE_DISEASE_HINTS.get(disease, [])
        if any(_contains_term(segment, hint) for hint in hints):
            inferred.append(disease)
    return sorted(set(inferred))
