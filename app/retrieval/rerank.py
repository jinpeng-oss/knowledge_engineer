from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple


@dataclass
class RankedItem:
    item_id: str
    score: float
    reasons: Dict[str, float]


def reciprocal_rank_fusion(route_rankings: Dict[str, Sequence[str]], k: int = 60) -> Dict[str, float]:
    scores: Dict[str, float] = {}
    for _, ranking in route_rankings.items():
        for rank, item_id in enumerate(ranking, start=1):
            scores[item_id] = scores.get(item_id, 0.0) + 1.0 / (k + rank)
    return scores


def sort_ranked(scores: Dict[str, float], detail: Dict[str, Dict[str, float]]) -> List[RankedItem]:
    ordered: List[Tuple[str, float]] = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return [RankedItem(item_id=item_id, score=score, reasons=detail.get(item_id, {})) for item_id, score in ordered]
