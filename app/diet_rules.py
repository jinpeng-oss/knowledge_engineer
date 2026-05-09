from __future__ import annotations

from typing import Iterable, Sequence


FORBIDDEN_GENERIC_KEYWORDS = {
    "高盐": ["咸", "腊", "泡菜", "酱", "咸菜"],
    "深加工": ["腊", "火腿", "香肠", "培根", "午餐肉"],
    "加工肉": ["腊", "火腿", "香肠", "培根", "午餐肉"],
    "烧烤": ["烤"],
    "油炸": ["炸", "煎炸"],
    "蛋类": ["鸡蛋", "鸭蛋", "鹅蛋", "蛋黄", "蛋清", "皮蛋", "咸蛋"],
    "坚果": ["坚果", "花生", "核桃", "腰果", "杏仁", "开心果", "榛子"],
    "大豆": ["大豆", "黄豆", "豆腐", "豆浆", "豆干", "豆皮", "腐竹", "千张"],
    "内脏": ["肝", "肺", "肾", "肠", "肚"],
    "海鲜": ["海鲜", "虾", "蟹", "贝"],
    "高糖": ["糖", "蜜", "甜", "奶茶", "可乐"],
    "高糖水果": ["芒果", "荔枝", "龙眼", "榴莲", "葡萄", "山楂"],
    "高果糖": ["高果糖浆", "果糖", "可乐", "奶茶"],
    "含糖饮料": ["含糖饮料", "可乐", "奶茶", "果汁"],
    "高GI": ["白米", "米饭", "粥", "面条", "馒头"],
    "酒": ["酒", "啤"],
    "刺身": ["刺身", "生食"],
    "生食": ["刺身", "生食"],
    "生冷": ["冷", "冰", "凉拌", "刺身", "生食"],
    "冷饮": ["冷", "冰"],
    "动物油脂": ["猪油", "动物油"],
    "高嘌呤": ["内脏", "海鲜", "沙丁鱼", "凤尾鱼"],
    "荞麦": ["荞麦"],
}


DISEASE_DERIVED_FORBIDDEN_ITEMS = {
    "高血压": ["高盐食品", "高盐加工品"],
    "糖尿病": ["高糖食物", "高GI食物", "含糖饮料"],
    "高脂血症": ["动物油脂", "深加工肉类"],
    "肥胖症": ["含糖饮料", "油炸"],
    "脂肪肝": ["酒精", "高果糖浆(可乐/奶茶)", "烧烤/油炸", "深加工肉类"],
    "高尿酸血症": ["动物内脏", "海鲜", "啤酒", "高嘌呤食物"],
    "慢性肾病": ["高盐食品"],
    "高三甘油酯血症": ["酒精", "高果糖浆(可乐/奶茶)", "烧烤/油炸", "深加工肉类"],
    "脾胃虚寒": ["冷饮", "生冷", "刺身/生食"],
    "荞麦过敏": ["荞麦制品", "荞麦"],
}


TEXT_NEUTRAL_REPLACEMENTS = {
    "糖尿病": "慢病",
    "血糖": "餐后指标",
    "控糖": "稳定供能",
    "低糖": "清淡",
    "糖化": "代谢指标",
    "甜": "清爽",
    "酸甜": "清爽",
    "生冷": "刺激性",
    "生食": "刺激性",
    "冷饮": "刺激性饮品",
    "怕冷": "胃部不适",
    "畏寒": "胃部不适",
    "高GI": "升餐后指标较快",
    "GI": "",
}


def unique_clean(items: Iterable[str]) -> list[str]:
    values: list[str] = []
    seen: set[str] = set()
    for item in items:
        value = str(item or "").strip()
        if not value or value in seen:
            continue
        seen.add(value)
        values.append(value)
    return values


def forbidden_items_from_profile(patient: object, diseases: Sequence[str]) -> list[str]:
    preferences = getattr(patient, "preferences", None)
    symptoms = list(getattr(patient, "symptoms", []) or [])
    allergies = list(getattr(patient, "allergies", []) or [])
    disliked = list(getattr(preferences, "disliked_ingredients", []) or [])

    items: list[str] = []
    items.extend(str(item or "").strip() for item in allergies)
    items.extend(str(item or "").strip() for item in disliked)
    for disease in diseases:
        items.extend(DISEASE_DERIVED_FORBIDDEN_ITEMS.get(str(disease or "").strip(), []))

    profile_text = " ".join(str(item or "") for item in symptoms)
    symptom_hints = {
        "肥肉": ["不摄入肥肉", "肥肉"],
        "动物内脏": ["动物内脏"],
        "苦瓜": ["苦瓜"],
        "洋葱": ["不爱吃洋葱", "不喜欢洋葱"],
        "腊肉": ["腊肉"],
        "泡菜": ["泡菜"],
        "烧烤/油炸": ["烧烤", "油炸"],
        "奶茶": ["奶茶"],
        "可乐": ["可乐"],
    }
    for item, hints in symptom_hints.items():
        if any(hint in profile_text for hint in hints):
            items.append(item)
    if "妊娠" in profile_text or "孕" in profile_text:
        items.append("高糖水果")
        items.append("酒精")

    return unique_clean(items)


def forbidden_exact_triggers(token: str) -> set[str]:
    value = str(token or "").strip()
    if not value:
        return set()

    triggers = {value}
    split_text = value.replace("（", "/").replace("）", "/").replace("(", "/").replace(")", "/")
    for sep in ("、", "，", ",", "；", ";", "或", "和", "/"):
        split_text = split_text.replace(sep, "/")
    triggers.update(part.strip() for part in split_text.split("/") if len(part.strip()) >= 2)

    short = value
    for repl in ("食物", "食品", "制品", "类", "史", "(", ")", "（", "）"):
        short = short.replace(repl, "")
    if len(short) >= 2 or short in {"酒"}:
        triggers.add(short)
    return {trigger for trigger in triggers if trigger}


def expand_forbidden_keywords(forbidden_items: Sequence[str]) -> list[str]:
    expanded: list[str] = []
    for raw in forbidden_items:
        token = str(raw or "").strip()
        if not token:
            continue
        expanded.extend(forbidden_exact_triggers(token))
        for generic, values in FORBIDDEN_GENERIC_KEYWORDS.items():
            if generic in token:
                expanded.extend(values)
    return unique_clean(expanded)


def forbidden_match_reason(text: str, forbidden: str) -> str:
    token = str(forbidden or "").strip()
    if not token:
        return ""

    haystack = str(text or "")
    for candidate in forbidden_exact_triggers(token):
        if candidate and candidate in haystack:
            return candidate

    for generic, hits in FORBIDDEN_GENERIC_KEYWORDS.items():
        if generic in token:
            for hit in hits:
                if hit and hit in haystack:
                    return hit
    return ""


def violates_any_forbidden(text: str, forbidden_items: Sequence[str]) -> tuple[bool, str, str]:
    for forbidden in forbidden_items:
        hit = forbidden_match_reason(text, forbidden)
        if hit:
            return True, str(forbidden), hit
    return False, "", ""


def forbidden_text_replacements(forbidden_items: Sequence[str]) -> dict[str, str]:
    replacements: dict[str, str] = {}
    for item in forbidden_items or []:
        for trigger in expand_forbidden_keywords([item]):
            replacements.setdefault(trigger, "")

    joined = " ".join(str(item or "") for item in forbidden_items or [])
    if any(token in joined for token in ("高糖", "高果糖", "含糖", "高GI")):
        for trigger in ("糖尿病", "血糖", "控糖", "低糖", "糖化", "酸甜", "甜", "GI", "高GI"):
            replacements.setdefault(trigger, "")
    if any(token in joined for token in ("冷饮", "生冷", "生食", "刺身")):
        for trigger in ("怕冷", "畏寒", "冷饮", "生冷", "生食", "冰", "冷"):
            replacements.setdefault(trigger, "")

    for trigger, replacement in TEXT_NEUTRAL_REPLACEMENTS.items():
        if trigger in replacements:
            replacements[trigger] = replacement
    return replacements
