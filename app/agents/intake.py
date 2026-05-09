from __future__ import annotations

from dataclasses import dataclass
from app.constants import CLINICAL_CONDITION_ALIASES, DISEASE_ALIAS_TO_CANONICAL, DISEASE_CANONICAL
from app.schemas import PatientProfile


@dataclass
class IntakeResult:
    patient: PatientProfile
    warnings: list[str]
    normalized_from_input: list[str]
    inferred_from_vitals: list[str]
    dropped_inputs: list[str]


@dataclass
class IntakeAgent:
    def run(self, patient: PatientProfile) -> PatientProfile:
        return self.run_with_meta(patient).patient

    def run_with_meta(self, patient: PatientProfile) -> IntakeResult:
        raw_tokens = [(item or "").strip() for item in patient.diseases if (item or "").strip()]
        canonical_diseases = [self._canonical_disease(d) for d in raw_tokens]
        normalized_from_input = [d for d in canonical_diseases if d]
        dropped_inputs = [
            raw for raw, canonical in zip(raw_tokens, canonical_diseases)
            if not canonical
        ]
        condition_terms = self._infer_conditions_from_profile(patient, raw_tokens)
        dropped_inputs = [
            raw for raw in dropped_inputs
            if not self._canonical_condition(raw)
        ]

        inferred_from_vitals: list[str] = []
        if not normalized_from_input:
            inferred_from_vitals = self._infer_diseases_from_profile(patient)

        final_diseases = list(normalized_from_input if normalized_from_input else inferred_from_vitals)
        final_diseases.extend(condition_terms)
        patient.diseases = sorted(set(final_diseases), key=final_diseases.index)
        patient.unrecognized_diseases = sorted(set(dropped_inputs), key=dropped_inputs.index)

        warnings: list[str] = []
        if dropped_inputs and normalized_from_input:
            warnings.append(
                f"部分疾病输入未识别（{', '.join(dropped_inputs)}），已按可识别病名处理：{', '.join(patient.diseases)}。"
            )
        elif dropped_inputs and inferred_from_vitals:
            warnings.append(
                f"疾病输入未识别（{', '.join(dropped_inputs)}），已根据体征推断：{', '.join(patient.diseases)}。"
            )
        elif raw_tokens and (not patient.diseases):
            warnings.append("疾病输入未识别，且未能从体征推断慢病，请补充标准病名或关键体征。")
        elif (not raw_tokens) and inferred_from_vitals:
            warnings.append(f"未填写标准病名，已根据体征推断：{', '.join(patient.diseases)}。")

        return IntakeResult(
            patient=patient,
            warnings=warnings,
            normalized_from_input=normalized_from_input,
            inferred_from_vitals=inferred_from_vitals,
            dropped_inputs=dropped_inputs,
        )

    def _canonical_disease(self, value: str) -> str:
        token = (value or "").strip()
        if not token:
            return ""
        token_lower = token.lower()
        if token_lower in {"nan", "none", "null", "n/a", "-", "未知"}:
            return ""
        # Pure digits are not valid disease names in this project.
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
        for disease in DISEASE_CANONICAL:
            if token in disease or disease in token:
                return disease
        return ""

    def _canonical_condition(self, value: str) -> str:
        token = (value or "").strip()
        if not token:
            return ""
        for canonical, aliases in CLINICAL_CONDITION_ALIASES.items():
            all_tokens = [canonical] + aliases
            if any(item and (item in token or token in item) for item in all_tokens):
                return canonical
        return ""

    @staticmethod
    def _as_float(value: object) -> float | None:
        if value is None:
            return None
        try:
            return float(str(value).strip())
        except Exception:
            return None

    def _infer_diseases_from_profile(self, patient: PatientProfile) -> list[str]:
        inferred: list[str] = []
        vitals = patient.vital_signs or {}

        systolic = self._as_float(vitals.get("systolic_bp"))
        diastolic = self._as_float(vitals.get("diastolic_bp"))
        fasting_glucose = self._as_float(vitals.get("fasting_glucose"))
        postprandial_glucose = self._as_float(vitals.get("postprandial_glucose"))
        uric_acid = self._as_float(vitals.get("uric_acid"))
        bmi = self._as_float(vitals.get("bmi"))

        if (systolic is not None and systolic >= 140) or (diastolic is not None and diastolic >= 90):
            inferred.append("高血压")
        if (fasting_glucose is not None and fasting_glucose >= 7.0) or (
            postprandial_glucose is not None and postprandial_glucose >= 11.1
        ):
            inferred.append("糖尿病")
        if uric_acid is not None and uric_acid >= 420:
            inferred.append("高尿酸血症")
        if bmi is not None and bmi >= 28:
            inferred.append("肥胖症")

        symptom_text = " ".join(patient.symptoms).lower()
        if any(word in symptom_text for word in ["痛风", "关节痛", "趾关节痛"]):
            inferred.append("高尿酸血症")
        if any(word in symptom_text for word in ["口渴", "多饮", "多尿", "乏力"]):
            inferred.append("糖尿病")

        return sorted(set(inferred), key=inferred.index)

    def _infer_conditions_from_profile(self, patient: PatientProfile, raw_tokens: list[str]) -> list[str]:
        text_parts: list[str] = []
        text_parts.extend(raw_tokens)
        text_parts.extend(patient.symptoms or [])
        text_parts.extend(patient.unrecognized_diseases or [])
        for allergy in patient.allergies or []:
            allergy_text = str(allergy or "").strip()
            if not allergy_text:
                continue
            text_parts.append(allergy_text)
            text_parts.append(f"{allergy_text}过敏")

        text = " ".join(text_parts)
        conditions: list[str] = []
        for canonical, aliases in CLINICAL_CONDITION_ALIASES.items():
            tokens = [canonical] + aliases
            if any(token and token in text for token in tokens):
                conditions.append(canonical)
        return sorted(set(conditions), key=conditions.index)
