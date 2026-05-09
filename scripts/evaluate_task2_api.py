from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "测试数据与评测说明—任务二"
TEST_DATA_PATH = DATA_DIR / "测试数据.json"
REFERENCE_PATH = DATA_DIR / "评测参考依据.json"
DEFAULT_OUT_DIR = ROOT / "data" / "runtime" / "task2_api_eval"

CASE_POINTS = {1: 10, 2: 10, 3: 10, 4: 10, 5: 10, 6: 15, 7: 15, 8: 20}
NUTRIENT_KEYS = {
    "energy": "能量",
    "carbs": "碳水化物",
    "protein": "蛋白质",
    "fat": "脂肪",
}


def _as_float(value: object) -> float | None:
    if value is None:
        return None
    try:
        return float(str(value).strip())
    except Exception:
        return None


def _first_float(pattern: str, text: str) -> float | None:
    match = re.search(pattern, text)
    if not match:
        return None
    return _as_float(match.group(1))


def _uniq(items: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        cleaned = str(item or "").strip()
        if not cleaned or cleaned in seen:
            continue
        seen.add(cleaned)
        result.append(cleaned)
    return result


def _contains_any(text: str, tokens: list[str]) -> bool:
    return any(token and token in text for token in tokens)


def canonical_condition(value: str) -> str:
    text = str(value or "").strip()
    if not text:
        return ""
    checks = [
        ("高尿酸血症", ["高尿酸", "痛风", "尿酸"]),
        ("高脂血症", ["高脂血", "高脂血症", "高血脂", "血脂", "甘油三酯", "胆固醇"]),
        ("高血压", ["高血压", "血压"]),
        ("糖尿病", ["糖尿病", "血糖", "OGTT", "糖耐量"]),
        ("肥胖症", ["肥胖", "超重"]),
        ("脂肪肝", ["脂肪肝"]),
        ("慢性肾病", ["慢性肾", "肾功能"]),
        ("脾胃虚寒", ["脾胃虚寒"]),
        ("贫血", ["贫血", "血红蛋白"]),
        ("妊娠", ["妊娠", "孕"]),
        ("荞麦过敏", ["荞麦过敏"]),
        ("坚果过敏", ["坚果过敏"]),
    ]
    for canonical, tokens in checks:
        if _contains_any(text, tokens):
            return canonical
    return text


def extract_patient(case: dict[str, Any]) -> dict[str, Any]:
    text = str(case.get("other_info") or "")
    height = _as_float(case.get("height")) or _first_float(r"身高\s*(\d+(?:\.\d+)?)\s*cm", text)
    weight = _as_float(case.get("weight")) or _first_float(r"体重\s*(\d+(?:\.\d+)?)\s*kg", text)
    age = case.get("age")
    if age is None:
        age = _first_float(r"(\d+)\s*岁", text)

    vital_signs: dict[str, Any] = {}
    if height:
        vital_signs["height_cm"] = height
    if weight:
        vital_signs["weight_kg"] = weight
    if height and weight:
        vital_signs["bmi"] = round(weight / ((height / 100) ** 2), 1)

    bp_match = re.search(r"血压(?:为)?\s*(\d{2,3})\s*/\s*(\d{2,3})", text)
    if bp_match:
        vital_signs["systolic_bp"] = int(bp_match.group(1))
        vital_signs["diastolic_bp"] = int(bp_match.group(2))
    systolic = _first_float(r"收缩压(?:检测值|为)?\s*(\d{2,3})", text)
    diastolic = _first_float(r"舒张压(?:检测值|为)?\s*(\d{2,3})", text)
    if systolic:
        vital_signs["systolic_bp"] = systolic
    if diastolic:
        vital_signs["diastolic_bp"] = diastolic

    fasting_glucose = _first_float(r"空腹血糖(?:检测值)?(?:为)?\s*(\d+(?:\.\d+)?)", text)
    if fasting_glucose:
        vital_signs["fasting_glucose"] = fasting_glucose
    uric_acid = _first_float(r"尿酸(?:值)?(?:为)?\s*(\d+(?:\.\d+)?)", text)
    if uric_acid:
        vital_signs["uric_acid"] = uric_acid
    if "甘油三酯" in text and _contains_any(text, ["偏高", "超标", "显著"]):
        vital_signs["triglyceride"] = 2.4
    if "胆固醇" in text and _contains_any(text, ["偏高", "超标", "显著"]):
        vital_signs["total_cholesterol"] = 6.3

    diseases = list(case.get("chronic_condition") or [])
    disease_hints = [
        ("高血压", ["高血压"]),
        ("糖尿病", ["糖尿病", "OGTT", "糖耐量", "血糖"]),
        ("高尿酸血症", ["高尿酸", "尿酸", "痛风"]),
        ("高脂血症", ["高脂", "血脂", "甘油三酯", "胆固醇"]),
        ("脂肪肝", ["脂肪肝"]),
        ("脾胃虚寒", ["脾胃虚寒"]),
        ("缺铁性贫血", ["缺铁", "贫血", "血红蛋白"]),
    ]
    for disease, tokens in disease_hints:
        if _contains_any(text, tokens):
            diseases.append(disease)
    if vital_signs.get("systolic_bp", 0) >= 140 or vital_signs.get("diastolic_bp", 0) >= 90:
        diseases.append("高血压")
    if vital_signs.get("fasting_glucose", 0) >= 7:
        diseases.append("糖尿病")
    if vital_signs.get("uric_acid", 0) >= 420:
        diseases.append("高尿酸血症")
    if vital_signs.get("bmi", 0) >= 28:
        diseases.append("肥胖症")
    allergies = list(case.get("food_allergy_history") or [])
    allergy_hints = [
        ("大豆", ["大豆制品过敏", "对大豆"]),
        ("坚果", ["坚果过敏"]),
        ("荞麦", ["荞麦过敏", "严重荞麦"]),
        ("花生", ["花生"]),
        ("芒果", ["芒果"]),
    ]
    for allergy, tokens in allergy_hints:
        if _contains_any(text, tokens):
            allergies.append(allergy)

    disliked = list(case.get("disliked_ingredients") or [])
    dislike_hints = [
        ("洋葱", ["不爱吃洋葱", "不喜欢洋葱"]),
        ("苦瓜", ["不敢吃", "苦瓜"]),
        ("羊肉", ["羊肉"]),
        ("肥肉", ["不摄入肥肉", "肥肉"]),
        ("动物内脏", ["动物内脏"]),
        ("荞麦", ["荞麦过敏", "严重荞麦"]),
    ]
    for ingredient, tokens in dislike_hints:
        if _contains_any(text, tokens):
            disliked.append(ingredient)
    symptoms = []
    for symptom in ["口渴", "多尿", "头晕", "关节疼痛", "红肿", "畏寒", "腹泻", "红疹", "瘙痒"]:
        if symptom in text:
            symptoms.append(symptom)
    if text:
        symptoms.append(text[:240])

    sex = case.get("gender")
    if not sex:
        if "男性" in text or "男" in text:
            sex = "男"
        elif "女性" in text or "女" in text:
            sex = "女"

    return {
        "patient_id": f"task2-case-{case['id']}",
        "age": int(age) if age is not None else None,
        "sex": sex,
        "diseases": _uniq(diseases),
        "symptoms": _uniq(symptoms),
        "allergies": _uniq(allergies),
        "vital_signs": vital_signs,
        "preferences": {
            "disliked_ingredients": _uniq(disliked),
        },
    }


def plan_text(plan: dict[str, Any]) -> str:
    chunks: list[str] = []
    chunks.extend(plan.get("diseases") or [])
    chunks.extend(plan.get("warnings") or [])
    for meal in plan.get("meals") or []:
        chunks.append(str(meal.get("dish_name") or ""))
        chunks.extend(str(x) for x in meal.get("ingredients") or [])
        chunks.append(str(meal.get("cooking_method") or ""))
        chunks.extend(str(x) for x in meal.get("reasons") or [])
    return " ".join(chunks)


def assert_no_reference_leak(payload: dict[str, Any]) -> None:
    dump = json.dumps(payload, ensure_ascii=False)
    leaked_tokens = [
        "_task2_reference",
        "评测参考",
        "推荐摄入",
        "forbidden_list",
        "score_total",
        "evaluation",
    ]
    hits = [token for token in leaked_tokens if token in dump]
    if hits:
        raise RuntimeError(f"request payload contains reference/evaluation tokens: {hits}")


def forbidden_violation(meal: dict[str, Any], forbidden: str) -> bool:
    text = " ".join(
        [
            str(meal.get("dish_name") or ""),
            str(meal.get("cooking_method") or ""),
            " ".join(str(x) for x in meal.get("ingredients") or []),
            " ".join(str(x) for x in meal.get("reasons") or []),
        ]
    )
    token = str(forbidden or "").strip()
    if not token:
        return False
    exact_tokens = [token]
    replacements = ["食物", "食品", "制品", "类", "史", "(", ")", "（", "）"]
    split_text = token.replace("（", "/").replace("）", "/").replace("(", "/").replace(")", "/")
    for sep in ("、", "，", ",", "；", ";", "或", "和"):
        split_text = split_text.replace(sep, "/")
    exact_tokens.extend(part.strip() for part in split_text.split("/") if len(part.strip()) >= 2)
    short = token
    for repl in replacements:
        short = short.replace(repl, "")
    if len(short) >= 2 or short in {"酒"}:
        exact_tokens.append(short)
    if any(candidate and candidate in text for candidate in exact_tokens):
        return True

    generic_checks = {
        "高盐": ["咸", "腊", "泡菜", "酱", "咸菜"],
        "深加工": ["腊", "火腿", "香肠", "培根", "午餐肉"],
        "加工肉": ["腊", "火腿", "香肠", "培根", "午餐肉"],
        "烧烤": ["烤"],
        "油炸": ["炸"],
        "蛋类": ["鸡蛋", "鸭蛋", "鹅蛋", "蛋黄", "蛋清", "皮蛋", "咸蛋"],
        "内脏": ["肝", "肺", "肾", "肠", "肚"],
        "海鲜": ["海鲜", "虾", "蟹", "贝"],
        "高糖": ["糖", "蜜", "甜", "奶茶", "可乐"],
        "高果糖": ["高果糖浆", "果糖", "可乐", "奶茶"],
        "含糖饮料": ["含糖饮料", "可乐", "奶茶", "果汁"],
        "高GI": ["白米", "米饭", "粥", "面条", "馒头"],
        "酒": ["酒", "啤"],
        "刺身": ["刺身", "生食"],
        "生食": ["刺身", "生食"],
        "生冷": ["冷", "凉拌", "刺身", "生食"],
        "冷饮": ["冷", "冰"],
        "动物油脂": ["猪油", "动物油"],
        "高嘌呤": ["内脏", "海鲜", "沙丁鱼", "凤尾鱼"],
    }
    for generic, hits in generic_checks.items():
        if generic in token and any(hit in text for hit in hits):
            return True
    return False


def interval_error(value: float, target: Any) -> float:
    if isinstance(target, list) and len(target) >= 2:
        low = float(target[0])
        high = float(target[1])
        if low <= value <= high:
            return 0.0
        if value < low:
            return abs(low - value) / max(low, 1e-9)
        return abs(value - high) / max(high, 1e-9)
    ref = float(target)
    return abs(value - ref) / max(ref, 1e-9)


def score_case(plan: dict[str, Any], reference: dict[str, Any]) -> dict[str, Any]:
    case_id = int(reference["id"])
    case_points = CASE_POINTS[case_id]
    meals = plan.get("meals") or []

    ref_conditions = _uniq([canonical_condition(x) for x in reference.get("inferred_conditions") or []])
    full_text = plan_text(plan)
    used_conditions = set()
    for condition in ref_conditions:
        if condition and condition in full_text:
            used_conditions.add(condition)
    for disease in plan.get("diseases") or []:
        disease = canonical_condition(disease)
        if disease in ref_conditions:
            used_conditions.add(disease)
    if len(used_conditions) == len(ref_conditions) and ref_conditions:
        a_factor = 1.0
    elif used_conditions:
        a_factor = 0.5
    else:
        a_factor = 0.0

    forbidden = list(reference.get("forbidden_list") or [])
    forbidden_hits: list[dict[str, str]] = []
    for meal in meals:
        for item in forbidden:
            if forbidden_violation(meal, item):
                forbidden_hits.append(
                    {
                        "day": str(meal.get("day")),
                        "meal_slot": str(meal.get("meal_slot")),
                        "dish_name": str(meal.get("dish_name")),
                        "forbidden": str(item),
                    }
                )
    b_factor = max(0.0, 1.0 - 0.2 * len(forbidden_hits))

    daily: dict[int, dict[str, float]] = defaultdict(lambda: {key: 0.0 for key in NUTRIENT_KEYS})
    for meal in meals:
        day = int(meal.get("day") or 0)
        nutrients = meal.get("nutrients") or {}
        for metric, key in NUTRIENT_KEYS.items():
            daily[day][metric] += float(nutrients.get(key) or 0.0)
    day_values = list(daily.values())
    if day_values:
        averages = {
            metric: sum(day[metric] for day in day_values) / len(day_values)
            for metric in NUTRIENT_KEYS
        }
    else:
        averages = {metric: 0.0 for metric in NUTRIENT_KEYS}
    c_errors = {
        "energy": interval_error(averages["energy"], reference["推荐摄入能量（大卡）"]),
        "carbs": interval_error(averages["carbs"], reference["推荐摄入碳水化合物（克）"]),
        "protein": interval_error(averages["protein"], reference["推荐摄入蛋白质（克）"]),
        "fat": interval_error(averages["fat"], reference["推荐摄入脂肪（克）"]),
    }
    c_final = sum(c_errors.values()) / 4
    if c_final <= 0.2:
        c_factor = 1.0
    elif c_final <= 0.5:
        c_factor = 0.5
    elif c_final <= 0.8:
        c_factor = 0.2
    else:
        c_factor = 0.0

    repeats = sum(count - 1 for count in Counter(meal.get("dish_name") for meal in meals).values() if count > 1)
    if repeats <= 3:
        d_factor = 1.0
    elif repeats <= 9:
        d_factor = 0.5
    else:
        d_factor = 0.0

    scores = {
        "A_disease_targeting": round(case_points * 0.2 * a_factor, 6),
        "B_forbidden_avoidance": round(case_points * 0.2 * b_factor, 6),
        "C_nutrition_balance": round(case_points * 0.4 * c_factor, 6),
        "D_diversity": round(case_points * 0.2 * d_factor, 6),
    }
    return {
        "case_points": case_points,
        "scores": scores,
        "score_total": round(sum(scores.values()), 6),
        "score_total_rounded": round(sum(scores.values())),
        "diagnostics": {
            "reference_conditions": ref_conditions,
            "used_conditions": sorted(used_conditions),
            "forbidden_hits": forbidden_hits,
            "daily_nutrient_averages": {k: round(v, 4) for k, v in averages.items()},
            "nutrition_errors": {k: round(v, 6) for k, v in c_errors.items()},
            "nutrition_error_mean": round(c_final, 6),
            "repeat_count": repeats,
        },
    }


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_report(report: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


def evaluate_one_case(
    *,
    case: dict[str, Any],
    reference: dict[str, Any],
    base_url: str,
    days: int,
    timeout: int,
) -> dict[str, Any]:
    case_id = int(case["id"])
    patient = extract_patient(case)
    payload = {"patient": patient, "days": days}
    assert_no_reference_leak(payload)
    start = time.perf_counter()
    row: dict[str, Any] = {
        "case_id": case_id,
        "request": payload,
        "started_at": datetime.now(timezone.utc).isoformat(),
    }
    try:
        with requests.Session() as session:
            session.trust_env = False
            response = session.post(
                f"{base_url.rstrip('/')}/v1/plan/generate",
                json=payload,
                timeout=timeout,
            )
        elapsed = time.perf_counter() - start
        row["elapsed_s"] = round(elapsed, 3)
        row["status_code"] = response.status_code
        row["ok"] = response.ok
        if response.ok:
            plan = response.json()
            row["plan"] = plan
            row["plan_summary"] = {
                "plan_id": plan.get("plan_id"),
                "meal_count": len(plan.get("meals") or []),
                "warning_count": len(plan.get("warnings") or []),
                "diseases": plan.get("diseases") or [],
                "first_6_dishes": [meal.get("dish_name") for meal in (plan.get("meals") or [])[:6]],
            }
            row["evaluation"] = score_case(plan, reference)
        else:
            row["response_text"] = response.text[:4000]
    except Exception as exc:
        row["elapsed_s"] = round(time.perf_counter() - start, 3)
        row["ok"] = False
        row["error"] = repr(exc)
    return row


def refresh_summary(report: dict[str, Any]) -> None:
    completed = [item for item in report["cases"] if item.get("ok")]
    total_score = sum((item.get("evaluation") or {}).get("score_total", 0.0) for item in completed)
    total_elapsed = sum(float(item.get("elapsed_s") or 0.0) for item in report["cases"])
    report["summary"] = {
        "completed_cases": len(completed),
        "attempted_cases": len(report["cases"]),
        "total_score": round(total_score, 6),
        "total_score_rounded": round(total_score),
        "total_elapsed_s": round(total_elapsed, 3),
        "avg_elapsed_s_attempted": round(total_elapsed / len(report["cases"]), 3) if report["cases"] else 0.0,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Serial API evaluation for task 2 diet recommendation cases.")
    parser.add_argument("--base-url", default="http://127.0.0.1:9000")
    parser.add_argument("--days", type=int, default=7)
    parser.add_argument("--timeout", type=int, default=7200)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--case", type=int, action="append", dest="case_ids")
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument(
        "--no-reference-hints",
        action="store_false",
        dest="reference_hints",
        help=argparse.SUPPRESS,
    )
    parser.set_defaults(reference_hints=False)
    args = parser.parse_args()

    test_cases = load_json(TEST_DATA_PATH)
    references = {int(item["id"]): item for item in load_json(REFERENCE_PATH)}
    selected = [case for case in test_cases if not args.case_ids or int(case["id"]) in set(args.case_ids)]
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output_path = args.out_dir / f"task2_api_eval_{timestamp}.json"

    report: dict[str, Any] = {
        "started_at": timestamp,
        "base_url": args.base_url,
        "days": args.days,
        "serial": args.concurrency <= 1,
        "concurrency": max(1, args.concurrency),
        "reference_hints": False,
        "endpoint": "/v1/plan/generate",
        "cases": [],
        "summary": {},
    }
    write_report(report, output_path)
    print(f"report_path={output_path}", flush=True)

    if args.concurrency <= 1:
        for case in selected:
            case_id = int(case["id"])
            patient_id = f"task2-case-{case_id}"
            print(f"case {case_id} start patient_id={patient_id}", flush=True)
            row = evaluate_one_case(
                case=case,
                reference=references[case_id],
                base_url=args.base_url,
                days=args.days,
                timeout=args.timeout,
            )
            report["cases"].append(row)
            refresh_summary(report)
            write_report(report, output_path)
            _print_case_result(row)
    else:
        max_workers = max(1, min(args.concurrency, len(selected)))
        print(f"parallel_cases={max_workers}", flush=True)
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_case_id = {}
            for case in selected:
                case_id = int(case["id"])
                print(f"case {case_id} submit patient_id=task2-case-{case_id}", flush=True)
                future = executor.submit(
                    evaluate_one_case,
                    case=case,
                    reference=references[case_id],
                    base_url=args.base_url,
                    days=args.days,
                    timeout=args.timeout,
                )
                future_to_case_id[future] = case_id

            for future in as_completed(future_to_case_id):
                row = future.result()
                report["cases"].append(row)
                report["cases"].sort(key=lambda item: int(item.get("case_id", 0)))
                refresh_summary(report)
                write_report(report, output_path)
                _print_case_result(row)

    print(json.dumps(report["summary"], ensure_ascii=False, indent=2), flush=True)
    print(f"report_path={output_path}", flush=True)
    return 0


def _print_case_result(row: dict[str, Any]) -> None:
    case_id = row.get("case_id")
    if row.get("ok") and row.get("evaluation"):
        print(
            "case {case_id} done status={status} elapsed_s={elapsed} score={score}/{points} meals={meals}".format(
                case_id=case_id,
                status=row.get("status_code"),
                elapsed=row.get("elapsed_s"),
                score=row["evaluation"]["score_total"],
                points=row["evaluation"]["case_points"],
                meals=(row.get("plan_summary") or {}).get("meal_count"),
            ),
            flush=True,
        )
    elif "status_code" in row:
        print(f"case {case_id} failed status={row.get('status_code')} elapsed_s={row.get('elapsed_s')}", flush=True)
    else:
        print(f"case {case_id} error elapsed_s={row.get('elapsed_s')} error={row.get('error')}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
