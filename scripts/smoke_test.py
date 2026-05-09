from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import get_settings
from app.schemas import PatientProfile, PlanGenerateRequest
from app.services.bootstrap import build_container


def main() -> None:
    settings = get_settings()
    container = build_container(settings)

    request = PlanGenerateRequest(
        patient=PatientProfile(
            patient_id="demo-001",
            age=56,
            sex="女",
            diseases=["高血压", "糖尿病"],
            symptoms=["头晕", "口干"],
            allergies=["花生"],
            vital_signs={"systolic_bp": 148, "fasting_glucose": 7.2},
            preferences={
                "preferred_ingredients": ["青椒", "豆腐"],
                "disliked_dishes": ["拌肺片"],
                "preferred_cooking_methods": ["炒", "炖"],
            },
        ),
        days=7,
    )

    plan = container.orchestrator.generate(request)
    print(json.dumps(plan.model_dump(mode="json"), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
