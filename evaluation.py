"""
utils/evaluation.py
===================
NLP metrics, ML performance metrics, empathy scoring, F1, ROUGE.
All eval data saved to data/eval_log.jsonl.
"""

import json
import re
from datetime import datetime
from pathlib import Path
from collections import defaultdict, Counter
from typing import Optional

EVAL_LOG = Path("data/eval_log.jsonl")

EMPATHY_KEYWORDS = [
    "understand", "hear you", "sounds like", "that must be", "i'm sorry",
    "that's tough", "totally normal", "you're not alone", "valid",
    "makes sense", "i can imagine", "difficult", "hard", "tough",
    "support", "here for you", "take care", "be gentle with yourself",
    "i hear you", "that sounds",
]


def score_empathy(response: str) -> dict:
    resp_lower = response.lower()
    found = [kw for kw in EMPATHY_KEYWORDS if kw in resp_lower]
    score = min(100, len(found) * 15)
    return {
        "empathy_score": score,
        "keywords_found": found,
        "grade": "High" if score >= 60 else "Medium" if score >= 30 else "Low",
    }


def score_quality(response: str) -> dict:
    words = response.split()
    has_why = "why this helps" in response.lower() or "💡" in response
    has_action = any(w in response.lower() for w in ["try", "consider", "eat", "drink", "rest", "practice"])
    has_citation = any(s in response.lower() for s in ["source", "according to", "based on", "research"])
    has_disclaimer = "not medical advice" in response.lower() or "healthcare provider" in response.lower()
    return {
        "word_count": len(words),
        "has_explainability": has_why,
        "has_actionable_advice": has_action,
        "has_citation": has_citation,
        "has_disclaimer": has_disclaimer,
        "too_short": len(words) < 30,
        "too_long": len(words) > 500,
    }


def rouge_1(hypothesis: str, reference: str) -> float:
    hyp = set(hypothesis.lower().split())
    ref = set(reference.lower().split())
    overlap = len(hyp & ref)
    if not hyp or not ref:
        return 0.0
    p = overlap / len(hyp)
    r = overlap / len(ref)
    return round(2 * p * r / (p + r), 3) if (p + r) > 0 else 0.0


def evaluate_symptom_extraction(predicted: dict, ground_truth: dict) -> dict:
    pred_symptoms = set(predicted.get("symptoms", {}).keys())
    true_symptoms = set(ground_truth.get("symptoms", []))
    pred_flags    = set(k for k, v in predicted.get("risk_flags", {}).items() if v)
    true_flags    = set(ground_truth.get("risk_flags", []))

    def prf(pred_set, true_set):
        tp = len(pred_set & true_set)
        fp = len(pred_set - true_set)
        fn = len(true_set - pred_set)
        p  = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r  = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
        return {"precision": round(p, 3), "recall": round(r, 3), "f1": round(f1, 3)}

    return {
        "symptom_extraction": prf(pred_symptoms, true_symptoms),
        "risk_flag_detection": prf(pred_flags, true_flags),
    }


def log_eval(user_id: str, user_message: str, bot_response: str, phase: str,
             symptom_data: dict, rag_confidence: float = 0.0, guardrail_triggered: bool = False):
    record = {
        "timestamp":              str(datetime.now()),
        "user_id":                user_id,
        "phase":                  phase,
        "user_message_length":    len(user_message.split()),
        "empathy":                score_empathy(bot_response),
        "quality":                score_quality(bot_response),
        "rag_confidence":         round(rag_confidence, 3),
        "guardrail_triggered":    guardrail_triggered,
        "symptoms_detected":      list(symptom_data.get("symptoms", {}).keys()),
        "risk_flags_detected":    list(symptom_data.get("risk_flags", {}).keys()),
    }
    EVAL_LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(EVAL_LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return record


def get_eval_summary(user_id: Optional[str] = None) -> dict:
    if not EVAL_LOG.exists():
        return {"message": "No evaluation data yet."}
    events = []
    with open(EVAL_LOG, encoding="utf-8") as f:
        for line in f:
            try:
                events.append(json.loads(line.strip()))
            except Exception:
                continue
    if user_id:
        events = [e for e in events if e.get("user_id") == user_id]
    if not events:
        return {"message": "No data for this user yet."}

    total = len(events)
    return {
        "total_turns":              total,
        "avg_empathy_score":        round(sum(e["empathy"]["empathy_score"] for e in events) / total, 1),
        "pct_with_explainability":  round(sum(1 for e in events if e["quality"]["has_explainability"]) / total * 100, 1),
        "pct_with_disclaimer":      round(sum(1 for e in events if e["quality"]["has_disclaimer"]) / total * 100, 1),
        "pct_with_citation":        round(sum(1 for e in events if e["quality"]["has_citation"]) / total * 100, 1),
        "avg_rag_confidence":       round(sum(e.get("rag_confidence", 0) for e in events) / total, 3),
        "guardrail_trigger_rate":   round(sum(1 for e in events if e.get("guardrail_triggered")) / total * 100, 1),
        "phase_distribution":       dict(Counter(e["phase"] for e in events)),
        "top_symptoms":             dict(Counter(s for e in events for s in e["symptoms_detected"]).most_common(5)),
    }


# ── Built-in test suite ───────────────────────────────────────────────────────

EVAL_TEST_CASES = [
    {"message": "I have really bad cramps and I feel so tired today",
     "ground_truth": {"symptoms": ["pain", "energy"], "risk_flags": []}},
    {"message": "I'm feeling anxious and a bit sad, mood swings are bad this week",
     "ground_truth": {"symptoms": ["mood"], "risk_flags": []}},
    {"message": "I'm soaking through a pad every hour and the pain is excruciating",
     "ground_truth": {"symptoms": ["pain", "flow"], "risk_flags": ["very_heavy_bleeding", "severe_pain"]}},
    {"message": "Feeling a bit low energy today, had trouble sleeping last night",
     "ground_truth": {"symptoms": ["energy", "sleep"], "risk_flags": []}},
    {"message": "I missed my period this month and have unusual green discharge",
     "ground_truth": {"symptoms": [], "risk_flags": ["skipped_period", "unusual_discharge"]}},
]


def run_test_suite(extract_fn) -> dict:
    results = []
    for case in EVAL_TEST_CASES:
        predicted = extract_fn(case["message"])
        metrics   = evaluate_symptom_extraction(predicted, case["ground_truth"])
        results.append({"message": case["message"][:60] + "...", **metrics})
    avg_s_f1 = sum(r["symptom_extraction"]["f1"] for r in results) / len(results)
    avg_f_f1 = sum(r["risk_flag_detection"]["f1"] for r in results) / len(results)
    return {
        "test_cases": len(results),
        "avg_symptom_f1": round(avg_s_f1, 3),
        "avg_risk_flag_f1": round(avg_f_f1, 3),
        "details": results,
    }
