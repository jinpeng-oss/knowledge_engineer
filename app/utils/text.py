from __future__ import annotations

import math
import re
from typing import Iterable, List


def normalize_name(value: str) -> str:
    text = (value or "").strip()
    text = text.replace("（", "(").replace("）", ")")
    text = re.sub(r"\s+", "", text)
    return text


def base_name(value: str) -> str:
    norm = normalize_name(value)
    return re.split(r"[(]", norm)[0].strip()


def split_items(value: str | None) -> List[str]:
    if value is None:
        return []
    text = str(value).strip()
    if not text:
        return []
    # Split only at top-level separators and keep commas inside parentheses.
    parts: List[str] = []
    buff: List[str] = []
    depth = 0
    separators = {"、", ",", "，", ";", "；", "|", "/"}
    for ch in text:
        if ch in {"(", "（"}:
            depth += 1
        elif ch in {")", "）"} and depth > 0:
            depth -= 1
        if ch in separators and depth == 0:
            token = "".join(buff).strip()
            if token:
                parts.append(token)
            buff = []
            continue
        buff.append(ch)
    token = "".join(buff).strip()
    if token:
        parts.append(token)
    return parts


def safe_float(value: object, default: float = 0.0) -> float:
    try:
        number = float(value)
        if math.isnan(number):
            return default
        return number
    except (TypeError, ValueError):
        return default


def deduplicate_keep_order(items: Iterable[str]) -> List[str]:
    seen = set()
    result: List[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            result.append(item)
    return result
