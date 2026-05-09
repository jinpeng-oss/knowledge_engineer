from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List

import pandas as pd

from app.constants import CONDITION_TAG_ALIASES, DISEASE_ALIAS_TO_CANONICAL, DISEASE_CANONICAL
from app.data.models import DishRecord, FeatureDiseaseRecord, IngredientRecord, TCMAdviceRecord
from app.utils.text import base_name, deduplicate_keep_order, normalize_name, safe_float, split_items


NUTRIENT_COLUMNS = [
    "能量",
    "水分",
    "蛋白质",
    "脂肪",
    "膳食纤维",
    "碳水化物",
    "视黄醇当量",
    "硫胺素(VB1)",
    "核黄素(VB2)",
    "尼克酸(烟酸,VPP)",
    "维生素E",
    "钠",
    "钙",
    "铁",
    "抗坏血酸(VC)",
    "胆固醇",
]

CORE_MACRO_KEYS = ("碳水化物", "蛋白质", "脂肪")


@dataclass
class DataCatalog:
    ingredients: Dict[str, IngredientRecord] = field(default_factory=dict)
    dishes: Dict[str, DishRecord] = field(default_factory=dict)
    feature_disease_records: List[FeatureDiseaseRecord] = field(default_factory=list)
    tcm_advice_records: List[TCMAdviceRecord] = field(default_factory=list)


class DataLoader:
    def __init__(self, structured_data_dir: Path) -> None:
        self.structured_data_dir = structured_data_dir

    def load(self) -> DataCatalog:
        catalog = DataCatalog()
        catalog.ingredients = self._load_ingredients()
        catalog.feature_disease_records = self._load_feature_disease()
        catalog.tcm_advice_records = self._load_tcm_advice()
        catalog.dishes = self._load_dishes(catalog.ingredients)
        return catalog

    def _load_ingredients(self) -> Dict[str, IngredientRecord]:
        path = self.structured_data_dir / "食材营养成分.xlsx"
        df = pd.read_excel(path, sheet_name="新食物成份表")
        nutrient_columns = [col for col in NUTRIENT_COLUMNS if col in df.columns]
        records: Dict[str, IngredientRecord] = {}

        for _, row in df.iterrows():
            raw_name = str(row.get("食物名", "")).strip()
            if not raw_name:
                continue
            canonical_name = normalize_name(raw_name)
            alias_names = self._extract_aliases(raw_name)
            nutrient_values = self._extract_nutrients(row, nutrient_columns)
            features = split_items(str(row.get("特征", "")).replace(" ", ""))

            record = IngredientRecord(
                name=canonical_name,
                base_name=base_name(canonical_name),
                category=str(row.get("食材类别", "") or "").strip(),
                region=str(row.get("地区", "") or "").strip(),
                season=str(row.get("时令", "") or "").strip(),
                features=deduplicate_keep_order(features),
                description=str(row.get("描述", "") or "").strip(),
                nutrients=nutrient_values,
                aliases=deduplicate_keep_order(alias_names),
            )
            records[canonical_name] = record

        return records

    def _load_feature_disease(self) -> List[FeatureDiseaseRecord]:
        path = self.structured_data_dir / "食材特征与慢性病推荐.xlsx"
        df = pd.read_excel(path)
        records: List[FeatureDiseaseRecord] = []

        for _, row in df.iterrows():
            feature = str(row.get("食材特征", "") or "").strip()
            if not feature:
                continue
            disease_tokens = [self._canonical_disease(d) for d in split_items(row.get("适合慢性病"))]
            disease_tokens = [d for d in disease_tokens if d]
            record = FeatureDiseaseRecord(
                feature=feature,
                description=str(row.get("描述", "") or "").strip(),
                diseases=deduplicate_keep_order(disease_tokens),
            )
            records.append(record)

        return records

    def _load_tcm_advice(self) -> List[TCMAdviceRecord]:
        path = self.structured_data_dir / "慢性病中医食养建议.xlsx"
        df = pd.read_excel(path)
        records: List[TCMAdviceRecord] = []

        for _, row in df.iterrows():
            disease = self._canonical_disease(row.get("慢性病名称"))
            if not disease:
                continue
            feature_tokens = [t for t in split_items(row.get("推荐食品特征")) if t]
            materia_tokens = [t for t in split_items(row.get("食药物质")) if t]
            records.append(
                TCMAdviceRecord(
                    disease=disease,
                    recommended_features=deduplicate_keep_order(feature_tokens),
                    symptom_text=str(row.get("临床表现", "") or "").strip(),
                    advice_text=str(row.get("食养建议", "") or "").strip(),
                    materia=deduplicate_keep_order(materia_tokens),
                )
            )

        return records

    def _load_dishes(self, ingredients: Dict[str, IngredientRecord]) -> Dict[str, DishRecord]:
        dish_path_1 = self.structured_data_dir / "菜品数据_1.xlsx"
        dish_path_2 = self.structured_data_dir / "菜品数据_2.xlsx"
        nutrient_path = self.structured_data_dir / "菜品数据_3.xlsx"

        df1 = pd.read_excel(dish_path_1)
        df2 = pd.read_excel(dish_path_2)
        nutrient_df = pd.read_excel(nutrient_path)
        nutrient_columns = [col for col in NUTRIENT_COLUMNS if col in nutrient_df.columns]

        nutrient_map: Dict[str, Dict[str, float]] = {}
        for _, row in nutrient_df.iterrows():
            dish_name = normalize_name(str(row.get("菜品", "") or ""))
            if not dish_name:
                continue
            nutrient_map[dish_name] = self._extract_nutrients(row, nutrient_columns)

        ingredient_lookup = self._build_ingredient_lookup(ingredients)

        records: Dict[str, DishRecord] = {}
        for source_df in (df1, df2):
            for _, row in source_df.iterrows():
                dish_name = normalize_name(str(row.get("菜谱", "") or ""))
                if not dish_name:
                    continue

                ingredient_list = [self._resolve_ingredient(i, ingredient_lookup) for i in split_items(row.get("食材组成"))]
                ingredient_list = [i for i in ingredient_list if i]

                ratio_tokens = self._parse_ratio(row.get("食材比例"), len(ingredient_list))
                meal_slots = deduplicate_keep_order(split_items(row.get("餐别")))
                contraindications, contraindication_conditions = self._parse_contra(row.get("不推荐人群"))
                nutrients, nutrient_source, nutrient_confidence = self._dish_nutrients(
                    table_nutrients=nutrient_map.get(dish_name, {}),
                    ingredient_list=ingredient_list,
                    ratio_tokens=ratio_tokens,
                    ingredients=ingredients,
                )

                existing = records.get(dish_name)
                if existing:
                    existing.contraindications = deduplicate_keep_order(existing.contraindications + contraindications)
                    existing.contraindication_conditions = deduplicate_keep_order(
                        existing.contraindication_conditions + contraindication_conditions
                    )
                    if existing.description == "" and row.get("描述"):
                        existing.description = str(row.get("描述") or "").strip()
                    if nutrients and (
                        not self._has_core_macros(existing.nutrients)
                        or nutrient_confidence > float(existing.nutrient_confidence or 0.0)
                    ):
                        existing.nutrients = nutrients
                        existing.nutrient_source = nutrient_source
                        existing.nutrient_confidence = nutrient_confidence
                    continue

                records[dish_name] = DishRecord(
                    name=dish_name,
                    description=str(row.get("描述", "") or "").strip(),
                    ingredients=ingredient_list,
                    ingredient_ratio=ratio_tokens,
                    dish_category=str(row.get("菜品类别", "") or "").strip(),
                    cooking_method=str(row.get("烹饪方式", "") or "").strip(),
                    meal_slots=meal_slots,
                    region=str(row.get("地区", "") or "").strip(),
                    contraindications=contraindications,
                    contraindication_conditions=contraindication_conditions,
                    nutrients=nutrients,
                    nutrient_source=nutrient_source,
                    nutrient_confidence=nutrient_confidence,
                )

        return records

    def _build_ingredient_lookup(self, ingredients: Dict[str, IngredientRecord]) -> Dict[str, str]:
        lookup: Dict[str, str] = {}
        for canonical_name, record in ingredients.items():
            lookup[canonical_name] = canonical_name
            lookup[record.base_name] = canonical_name
            for alias in record.aliases:
                lookup[normalize_name(alias)] = canonical_name
                lookup[base_name(alias)] = canonical_name
        return lookup

    @staticmethod
    def _resolve_ingredient(value: str, lookup: Dict[str, str]) -> str:
        norm = normalize_name(value)
        if norm in lookup:
            return lookup[norm]
        bname = base_name(norm)
        if bname in lookup:
            return lookup[bname]
        return norm

    @staticmethod
    def _extract_aliases(raw_name: str) -> List[str]:
        raw_name = str(raw_name)
        aliases = [raw_name]
        match = re.search(r"[(（](.+?)[)）]", raw_name)
        if match:
            inner = match.group(1)
            aliases.extend(split_items(inner))
        aliases.append(base_name(raw_name))
        return deduplicate_keep_order([normalize_name(a) for a in aliases if a])

    @staticmethod
    def _parse_ratio(value: object, ingredient_count: int) -> List[float]:
        tokens = [t.strip() for t in str(value or "").split(":") if t.strip()]
        ratios = [safe_float(t, default=0.0) for t in tokens]
        if not ratios:
            return []
        if ingredient_count > 0 and len(ratios) != ingredient_count:
            # Keep as-is; upstream data has mismatch cases.
            pass
        total = sum(ratios)
        if total <= 0:
            return ratios
        return [round(x / total, 4) for x in ratios]

    def _canonical_disease(self, value: object) -> str:
        token = str(value or "").strip()
        if not token:
            return ""
        token_lower = token.lower()
        if token_lower in {"nan", "none", "null", "n/a", "-", "未知"}:
            return ""
        if token.isdigit():
            return ""
        if token in DISEASE_CANONICAL:
            return token

        direct = DISEASE_ALIAS_TO_CANONICAL.get(token) or DISEASE_ALIAS_TO_CANONICAL.get(token_lower)
        if direct:
            return direct

        for alias, canonical in DISEASE_ALIAS_TO_CANONICAL.items():
            if token in alias or alias in token:
                return canonical

        return ""

    def _parse_contra(self, value: object) -> tuple[List[str], List[str]]:
        tokens = split_items(value)
        diseases: List[str] = []
        conditions: List[str] = []
        for token in tokens:
            canonical = self._canonical_disease(token)
            if canonical:
                diseases.append(canonical)
                continue
            normalized_condition = self._canonical_condition(token)
            if normalized_condition:
                conditions.append(normalized_condition)
        return deduplicate_keep_order(diseases), deduplicate_keep_order(conditions)

    @staticmethod
    def _canonical_condition(value: object) -> str:
        token = str(value or "").strip()
        if not token:
            return ""
        token_lower = token.lower()
        if token_lower in {"nan", "none", "null", "n/a", "-", "未知"}:
            return ""

        for canonical, aliases in CONDITION_TAG_ALIASES.items():
            all_tokens = [canonical] + aliases
            if any(token in alias or alias in token for alias in all_tokens):
                return canonical

        # Preserve meaningful non-canonical tags for richer graph coverage.
        if 1 <= len(token) <= 20:
            return token
        return ""

    @staticmethod
    def _extract_nutrients(row: pd.Series, nutrient_columns: List[str]) -> Dict[str, float]:
        nutrients: Dict[str, float] = {}
        for col in nutrient_columns:
            raw = row.get(col)
            if pd.isna(raw):
                continue
            nutrients[col] = safe_float(raw)
        DataLoader._fill_energy_from_macros(nutrients)
        return nutrients

    @classmethod
    def _dish_nutrients(
        cls,
        *,
        table_nutrients: Dict[str, float],
        ingredient_list: List[str],
        ratio_tokens: List[float],
        ingredients: Dict[str, IngredientRecord],
    ) -> tuple[Dict[str, float], str, float]:
        nutrients = dict(table_nutrients or {})
        cls._fill_energy_from_macros(nutrients)
        if cls._has_core_macros(nutrients):
            return nutrients, "dish_table", 1.0

        aggregated = cls._aggregate_ingredient_nutrients(
            ingredient_list=ingredient_list,
            ratio_tokens=ratio_tokens,
            ingredients=ingredients,
        )
        if cls._has_core_macros(aggregated):
            source = "ingredient_ratio_aggregate" if cls._has_valid_ratios(ratio_tokens, len(ingredient_list)) else "ingredient_equal_aggregate"
            confidence = 0.78 if source == "ingredient_ratio_aggregate" else 0.58
            if nutrients:
                merged = dict(aggregated)
                merged.update({key: value for key, value in nutrients.items() if value > 0})
                cls._fill_energy_from_macros(merged)
                return merged, f"{source}+partial_dish_table", min(0.92, confidence + 0.08)
            return aggregated, source, confidence

        return nutrients, "dish_table_partial" if nutrients else "unknown", 0.3 if nutrients else 0.0

    @classmethod
    def _aggregate_ingredient_nutrients(
        cls,
        *,
        ingredient_list: List[str],
        ratio_tokens: List[float],
        ingredients: Dict[str, IngredientRecord],
    ) -> Dict[str, float]:
        matched = [ingredients[name] for name in ingredient_list if name in ingredients and ingredients[name].nutrients]
        if not matched:
            return {}

        if cls._has_valid_ratios(ratio_tokens, len(ingredient_list)):
            weights_by_name = {
                name: ratio
                for name, ratio in zip(ingredient_list, ratio_tokens)
                if name in ingredients and ingredients[name].nutrients
            }
            total_weight = sum(weights_by_name.values())
            if total_weight <= 0:
                weights = [1.0 / len(matched)] * len(matched)
            else:
                weights = [weights_by_name.get(record.name, 0.0) / total_weight for record in matched]
        else:
            weights = [1.0 / len(matched)] * len(matched)

        nutrients: Dict[str, float] = {}
        for record, weight in zip(matched, weights):
            for key, value in record.nutrients.items():
                if value <= 0:
                    continue
                nutrients[key] = nutrients.get(key, 0.0) + float(value) * float(weight)

        for key, value in list(nutrients.items()):
            nutrients[key] = round(float(value), 4)
        cls._fill_energy_from_macros(nutrients)
        return nutrients

    @staticmethod
    def _has_valid_ratios(ratio_tokens: List[float], ingredient_count: int) -> bool:
        return ingredient_count > 0 and len(ratio_tokens) == ingredient_count and sum(ratio_tokens) > 0

    @staticmethod
    def _has_core_macros(nutrients: Dict[str, float]) -> bool:
        return all(float((nutrients or {}).get(key, 0.0) or 0.0) > 0.0 for key in CORE_MACRO_KEYS)

    @staticmethod
    def _fill_energy_from_macros(nutrients: Dict[str, float]) -> None:
        if not nutrients:
            return
        current_energy = float(nutrients.get("能量", 0.0) or 0.0)
        if current_energy > 0:
            return
        carbs = float(nutrients.get("碳水化物", 0.0) or 0.0)
        protein = float(nutrients.get("蛋白质", 0.0) or 0.0)
        fat = float(nutrients.get("脂肪", 0.0) or 0.0)
        energy = 4.0 * carbs + 4.0 * protein + 9.0 * fat
        if energy > 0:
            nutrients["能量"] = round(energy, 4)
