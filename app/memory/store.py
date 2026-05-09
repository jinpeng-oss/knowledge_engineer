from __future__ import annotations

import json
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict


@dataclass
class PreferenceMemoryStore:
    file_path: Path

    def __post_init__(self) -> None:
        self._lock = threading.Lock()
        self.file_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.file_path.exists():
            self._save({"patients": {}})

    def get_patient_memory(self, patient_id: str) -> Dict[str, Any]:
        data = self._load()
        patients = data.setdefault("patients", {})
        patient = patients.get(patient_id)
        if patient is None:
            patient = {
                "liked_dishes": [],
                "disliked_dishes": [],
                "liked_ingredients": [],
                "disliked_ingredients": [],
                "dish_feedback": {},
                "ingredient_feedback": {},
                "notes": [],
            }
            patients[patient_id] = patient
            self._sanitize_patient_memory(patient)
            self._save(data)
        else:
            if self._sanitize_patient_memory(patient):
                self._save(data)
        return patient

    def append_feedback(
        self,
        patient_id: str,
        feedback_type: str,
        dish_name: str | None = None,
        ingredient_name: str | None = None,
        notes: str | None = None,
    ) -> None:
        with self._lock:
            data = self._load()
            patient = data.setdefault("patients", {}).setdefault(
                patient_id,
                {
                    "liked_dishes": [],
                    "disliked_dishes": [],
                    "liked_ingredients": [],
                    "disliked_ingredients": [],
                    "dish_feedback": {},
                    "ingredient_feedback": {},
                    "notes": [],
                },
            )

            if feedback_type == "like":
                if dish_name:
                    self._remove_value(patient["disliked_dishes"], dish_name)
                    self._append_unique(patient["liked_dishes"], dish_name)
                    patient["dish_feedback"][dish_name] = "like"
                if ingredient_name:
                    self._remove_value(patient["disliked_ingredients"], ingredient_name)
                    self._append_unique(patient["liked_ingredients"], ingredient_name)
                    patient["ingredient_feedback"][ingredient_name] = "like"
            elif feedback_type in {"dislike", "replace"}:
                if dish_name:
                    self._remove_value(patient["liked_dishes"], dish_name)
                    self._append_unique(patient["disliked_dishes"], dish_name)
                    patient["dish_feedback"][dish_name] = feedback_type
                if ingredient_name:
                    self._remove_value(patient["liked_ingredients"], ingredient_name)
                    self._append_unique(patient["disliked_ingredients"], ingredient_name)
                    patient["ingredient_feedback"][ingredient_name] = feedback_type

            if notes:
                patient["notes"].append(notes)

            self._sanitize_patient_memory(patient)
            self._save(data)

    @staticmethod
    def _append_unique(target: list[str], value: str) -> None:
        if value not in target:
            target.append(value)

    @staticmethod
    def _remove_value(target: list[str], value: str) -> None:
        while value in target:
            target.remove(value)

    @staticmethod
    def _sanitize_patient_memory(patient: Dict[str, Any]) -> bool:
        changed = False

        for key in (
            "liked_dishes",
            "disliked_dishes",
            "liked_ingredients",
            "disliked_ingredients",
            "dish_feedback",
            "ingredient_feedback",
            "notes",
        ):
            if key in {"dish_feedback", "ingredient_feedback"}:
                if key not in patient or not isinstance(patient[key], dict):
                    patient[key] = {}
                    changed = True
            else:
                if key not in patient or not isinstance(patient[key], list):
                    patient[key] = []
                    changed = True

        def _dedupe(seq: list[str]) -> list[str]:
            return list(dict.fromkeys([item for item in seq if isinstance(item, str) and item]))

        liked_dishes = _dedupe(patient["liked_dishes"])
        disliked_dishes = _dedupe(patient["disliked_dishes"])
        liked_ingredients = _dedupe(patient["liked_ingredients"])
        disliked_ingredients = _dedupe(patient["disliked_ingredients"])
        notes = [item for item in patient["notes"] if isinstance(item, str) and item]
        dish_feedback_raw = patient["dish_feedback"] if isinstance(patient["dish_feedback"], dict) else {}
        ingredient_feedback_raw = (
            patient["ingredient_feedback"] if isinstance(patient["ingredient_feedback"], dict) else {}
        )
        dish_feedback: Dict[str, str] = {}
        for key, value in dish_feedback_raw.items():
            if isinstance(key, str) and key and value in {"like", "dislike", "replace"}:
                dish_feedback[key] = value
        ingredient_feedback: Dict[str, str] = {}
        for key, value in ingredient_feedback_raw.items():
            if isinstance(key, str) and key and value in {"like", "dislike", "replace"}:
                ingredient_feedback[key] = value

        dish_conflicts = set(liked_dishes) & set(disliked_dishes)
        ingredient_conflicts = set(liked_ingredients) & set(disliked_ingredients)
        if dish_conflicts:
            # Safety-first: conflicting items stay in disliked list.
            liked_dishes = [item for item in liked_dishes if item not in dish_conflicts]
            changed = True
            for item in dish_conflicts:
                dish_feedback[item] = "dislike"
        if ingredient_conflicts:
            # Safety-first: conflicting items stay in disliked list.
            liked_ingredients = [item for item in liked_ingredients if item not in ingredient_conflicts]
            changed = True
            for item in ingredient_conflicts:
                ingredient_feedback[item] = "dislike"

        # Keep feedback maps aligned with current preference sets.
        for item in liked_dishes:
            dish_feedback[item] = "like"
        for item in disliked_dishes:
            if item not in dish_feedback:
                dish_feedback[item] = "dislike"

        for item in liked_ingredients:
            ingredient_feedback[item] = "like"
        for item in disliked_ingredients:
            if item not in ingredient_feedback:
                ingredient_feedback[item] = "dislike"

        if patient["liked_dishes"] != liked_dishes:
            patient["liked_dishes"] = liked_dishes
            changed = True
        if patient["disliked_dishes"] != disliked_dishes:
            patient["disliked_dishes"] = disliked_dishes
            changed = True
        if patient["liked_ingredients"] != liked_ingredients:
            patient["liked_ingredients"] = liked_ingredients
            changed = True
        if patient["disliked_ingredients"] != disliked_ingredients:
            patient["disliked_ingredients"] = disliked_ingredients
            changed = True
        if patient["notes"] != notes:
            patient["notes"] = notes
            changed = True
        if patient["dish_feedback"] != dish_feedback:
            patient["dish_feedback"] = dish_feedback
            changed = True
        if patient["ingredient_feedback"] != ingredient_feedback:
            patient["ingredient_feedback"] = ingredient_feedback
            changed = True

        return changed

    def _load(self) -> Dict[str, Any]:
        with self.file_path.open("r", encoding="utf-8") as f:
            return json.load(f)

    def _save(self, data: Dict[str, Any]) -> None:
        with self.file_path.open("w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
