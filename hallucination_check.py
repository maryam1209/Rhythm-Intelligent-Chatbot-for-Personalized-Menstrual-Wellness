"""
guardrails/hallucination_check.py
==================================
Layer 3 Guardrail — runs AFTER the LLM call and output cleaning.

Computes semantic similarity between the LLM response and the
retrieved RAG passages. If similarity is below threshold, logs
a low-confidence event but does NOT modify the response.
"""

import json
import re
import numpy as np
from datetime import datetime
from pathlib import Path
from typing import Optional
from functools import lru_cache
from sentence_transformers import SentenceTransformer

AUDIT_LOG = Path("data/audit_log.jsonl")
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

HIGH_CONFIDENCE_THRESHOLD   = 0.60
MEDIUM_CONFIDENCE_THRESHOLD = 0.35

# REMOVE OR COMMENT OUT THIS ADDENDUM
# LOW_CONFIDENCE_ADDENDUM = (
#     "\n\n🔍 *Rhythm's confidence in this response is limited — "
#     "the available medical sources don't closely match your question. "
#     "Please verify this information with a healthcare provider.*"
# )


@lru_cache(maxsize=1)
def _load_model():
    return SentenceTransformer(EMBED_MODEL)


def _embed(text: str) -> np.ndarray:
    model = _load_model()
    return model.encode([text], normalize_embeddings=True, convert_to_numpy=True)[0]


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b))


def check_hallucination(
    response: str,
    retrieved_passages: list,
    user_message: str,
) -> dict:
    """
    Compare the LLM response to the retrieved passages.

    Returns dict with:
      - score: float (0–1)
      - level: 'high' | 'medium' | 'low' | 'no_context'
      - add_warning: bool
      - warning_text: str | None
    """
    if not retrieved_passages:
        return {
            "score": 0.0,
            "level": "no_context",
            "add_warning": False,  # Changed to False
            "warning_text": None,   # Changed to None
        }

    # Build a single context string from top 3 passages
    context = " ".join(
        f"{r.get('question','')} {r.get('answer','')}"
        for r in retrieved_passages[:3]
    )

    try:
        resp_vec    = _embed(response[:1000])   # cap to avoid memory issues
        context_vec = _embed(context[:1000])
        sim = _cosine_sim(resp_vec, context_vec)
    except Exception:
        sim = 0.0

    if sim >= HIGH_CONFIDENCE_THRESHOLD:
        level = "high"
        add_warning = False
    elif sim >= MEDIUM_CONFIDENCE_THRESHOLD:
        level = "medium"
        add_warning = False
    else:
        level = "low"
        add_warning = False  # Changed to False

    return {
        "score": round(sim, 3),
        "level": level,
        "add_warning": add_warning,  # Now always False
        "warning_text": None,         # Now always None
    }


def apply_hallucination_check(
    response: str,
    retrieved_passages: list,
    user_message: str,
) -> tuple:
    """
    Apply the hallucination check and return (response, check_result).
    The response is NOT modified - warnings are handled separately.
    """
    result = check_hallucination(response, retrieved_passages, user_message)

    # Log low confidence events but DON'T modify response
    if result["level"] == "low" or result["level"] == "no_context":
        log_audit_event(
            user_id="",  # You'll need to pass user_id from somewhere
            event_type="low_confidence_response",
            details={
                "score": result["score"],
                "level": result["level"]
            }
        )

    # Return original response unchanged
    return response, result


# ── Audit logging ─────────────────────────────────────────────────────────────

def log_audit_event(
    user_id: str,
    event_type: str,
    details: dict,
):
    """
    Append an event to the audit log.
    Captures: guardrail triggers, hallucination flags, crisis detections.
    """
    AUDIT_LOG.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "timestamp": str(datetime.now()),
        "user_id": user_id,
        "event_type": event_type,
        **details,
    }
    with open(AUDIT_LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def get_audit_summary() -> dict:
    """Return aggregate stats from the audit log."""
    if not AUDIT_LOG.exists():
        return {"total_events": 0}

    from collections import Counter
    events = []
    with open(AUDIT_LOG, encoding="utf-8") as f:
        for line in f:
            try:
                events.append(json.loads(line.strip()))
            except Exception:
                continue

    type_counts = Counter(e["event_type"] for e in events)
    return {
        "total_events": len(events),
        "by_type": dict(type_counts),
        "recent": events[-5:] if events else [],
    }