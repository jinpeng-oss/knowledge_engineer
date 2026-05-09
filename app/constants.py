from __future__ import annotations

DISEASE_CANONICAL = [
    "高血压",
    "糖尿病",
    "高脂血症",
    "肥胖症",
    "脂肪肝",
    "高尿酸血症",
    "慢性肾病",
    "慢性阻塞性肺病",
    "骨质疏松",
    "骨关节炎",
]

DISEASE_ALIASES = {
    "高血压": ["高血压病", "血压高", "血压偏高", "hypertension"],
    "糖尿病": ["2型糖尿病", "ii型糖尿病", "二型糖尿病", "血糖高", "diabetes"],
    "高脂血症": ["高血脂", "血脂高", "血脂异常", "高脂", "hyperlipidemia"],
    "肥胖症": ["肥胖", "超重", "体重超标", "obesity"],
    "脂肪肝": ["脂肪性肝病", "非酒精性脂肪肝", "肝脂肪变性", "fattyliver"],
    "高尿酸血症": ["高尿酸", "尿酸高", "痛风", "hyperuricemia"],
    "慢性肾病": ["ckd", "肾功能不全", "慢性肾功能不全"],
    "慢性阻塞性肺病": ["copd", "慢阻肺"],
    "骨质疏松": ["骨量减少", "骨质减少", "osteoporosis"],
    "骨关节炎": ["退行性关节炎", "oa", "osteoarthritis"],
}


def _build_disease_alias_map() -> dict[str, str]:
    mapping: dict[str, str] = {}
    for canonical in DISEASE_CANONICAL:
        tokens = [canonical] + DISEASE_ALIASES.get(canonical, [])
        for token in tokens:
            norm = str(token or "").strip()
            if not norm:
                continue
            mapping[norm] = canonical
            mapping[norm.lower()] = canonical
    return mapping


DISEASE_ALIAS_TO_CANONICAL = _build_disease_alias_map()

# Non-canonical contraindication tags (kept for knowledge coverage, not hard-rule disease logic).
CONDITION_TAG_ALIASES = {
    "冠心病": ["冠状动脉粥样硬化性心脏病", "冠心病患者"],
    "心脑血管疾病": ["心血管疾病", "脑血管疾病", "心脑血管病", "心脑血管病患者"],
    "孕妇": ["妊娠", "孕期", "怀孕", "妊娠期"],
    "脾胃虚寒": ["脾胃虚寒", "胃部畏寒", "畏寒腹泻"],
    "贫血": ["缺铁性贫血", "轻度贫血", "贫血", "血红蛋白偏低"],
    "高三甘油酯血症": ["高三甘油酯血症", "高甘油三酯血症", "甘油三酯显著超标", "甘油三酯偏高"],
    "荞麦过敏": ["新发现荞麦过敏", "荞麦过敏", "严重荞麦"],
}

CLINICAL_CONDITION_ALIASES = {
    "脾胃虚寒": ["脾胃虚寒", "胃部畏寒", "畏寒", "生冷食物后极易诱发腹泻"],
    "贫血": ["缺铁性贫血", "轻度贫血", "贫血", "血红蛋白偏低"],
    "高三甘油酯血症": ["高三甘油酯血症", "高甘油三酯血症", "甘油三酯显著超标", "甘油三酯偏高", "血脂分析显示甘油三酯"],
    "荞麦过敏": ["新发现荞麦过敏", "荞麦过敏", "严重荞麦"],
}

# Used by PDF evidence extraction when canonical disease names are not explicitly present.
EVIDENCE_DISEASE_HINTS = {
    "高血压": ["高血压", "血压", "限盐", "低钠", "钠摄入", "dash"],
    "糖尿病": ["糖尿病", "血糖", "控糖", "升糖", "碳水", "糖化", "胰岛素"],
    "高脂血症": ["高脂血症", "高血脂", "血脂", "胆固醇", "甘油三酯", "低脂"],
    "肥胖症": ["肥胖", "超重", "体重", "减重", "能量摄入", "热量"],
    "脂肪肝": ["脂肪肝", "肝脂肪", "转氨酶", "肝功能"],
    "高尿酸血症": ["高尿酸", "尿酸", "痛风", "嘌呤"],
    "慢性肾病": ["慢性肾病", "肾病", "肾功能", "蛋白限制", "肌酐", "egfr"],
    "慢性阻塞性肺病": ["慢阻肺", "copd", "肺功能", "呼吸困难", "气道"],
    "骨质疏松": ["骨质疏松", "骨量", "钙", "维生素d", "骨密度"],
    "骨关节炎": ["骨关节炎", "关节炎", "关节疼痛", "软骨"],
}

EVIDENCE_GENERAL_KEYWORDS = [
    "营养",
    "膳食",
    "食养",
    "饮食",
    "摄入",
    "推荐",
    "限制",
    "治疗",
    "康复",
    "慢病",
]

MEAL_SLOTS = ["早餐", "午餐", "晚餐"]

NUTRIENT_LIMIT_KEY = {
    "max_sodium": "钠",
    "max_carbs": "碳水化物",
    "max_fat": "脂肪",
    "max_cholesterol": "胆固醇",
    "max_protein": "蛋白质",
}

DISEASE_HARD_RULES = {
    "高血压": {"max_sodium": 30.0, "avoid_keywords": ["内脏", "猪肺", "猪肝", "鸭肝"]},
    "糖尿病": {"avoid_keywords": ["内脏", "猪肺", "猪肝", "鸭肝"]},
    "高脂血症": {"max_fat": 10.0, "max_cholesterol": 80.0, "avoid_keywords": ["内脏", "猪肺", "猪肝", "鸭肝"]},
    "肥胖症": {"max_fat": 10.0, "avoid_keywords": ["内脏", "猪肺", "猪肝", "鸭肝"]},
    "脂肪肝": {"max_fat": 10.0, "avoid_keywords": ["内脏", "猪肺", "猪肝", "鸭肝"]},
    "高尿酸血症": {"avoid_keywords": ["内脏", "猪肺", "猪肝", "鸭肝", "动物油"]},
    "慢性肾病": {"max_protein": 12.0, "avoid_keywords": ["内脏", "猪肺", "猪肝", "鸭肝"]},
    "高三甘油酯血症": {"max_fat": 10.0, "max_cholesterol": 80.0, "avoid_keywords": ["内脏", "猪肺", "猪肝", "鸭肝", "动物油"]},
    "脾胃虚寒": {"avoid_keywords": ["冷饮", "冰", "刺身", "生食", "生冷"]},
    "荞麦过敏": {"avoid_keywords": ["荞麦"]},
}

DEFAULT_SOFT_WEIGHTS = {
    "preference_match": 1.6,
    "dish_diversity": 0.8,
    "evidence_confidence": 1.0,
    "semantic_score": 1.2,
    "graph_score": 1.3,
}
