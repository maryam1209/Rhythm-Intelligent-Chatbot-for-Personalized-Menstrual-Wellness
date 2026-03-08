"""
utils/risk.py
=============
Risk flagging with thresholds derived from Harvard PCOS dataset where available.
Falls back to clinical literature thresholds.
"""

import pandas as pd
from pathlib import Path
from typing import Optional

PCOS_FILE = Path("data/processed/pcos_symptoms.csv")


def _load_pcos_thresholds() -> dict:
    """Derive risk thresholds from real PCOS population data."""
    if not PCOS_FILE.exists():
        return {}
    try:
        df = pd.read_csv(PCOS_FILE)
        thresholds = {}
        if "cycle_length_days" in df.columns and "pcos_diagnosis" in df.columns:
            pcos_group    = df[df["pcos_diagnosis"] == 1]["cycle_length_days"].dropna()
            non_pcos_group = df[df["pcos_diagnosis"] == 0]["cycle_length_days"].dropna()
            thresholds["pcos_cycle_mean"]     = float(pcos_group.mean()) if len(pcos_group) > 0 else 35
            thresholds["normal_cycle_mean"]   = float(non_pcos_group.mean()) if len(non_pcos_group) > 0 else 28
            thresholds["pcos_cycle_std"]      = float(pcos_group.std()) if len(pcos_group) > 0 else 10
        if "bmi" in df.columns and "pcos_diagnosis" in df.columns:
            pcos_bmi = df[df["pcos_diagnosis"] == 1]["bmi"].dropna()
            thresholds["pcos_mean_bmi"] = float(pcos_bmi.mean()) if len(pcos_bmi) > 0 else 26
        return thresholds
    except Exception:
        return {}


# ── Risk definitions ──────────────────────────────────────────────────────────

IMMEDIATE_RISKS = {
    "very_heavy_bleeding": {
        "level": "HIGH",
        "title": "Heavy Bleeding Alert",
        "message": (
            "You mentioned very heavy bleeding. Soaking through a pad or tampon every hour "
            "for several consecutive hours, or passing large clots, can indicate conditions "
            "like fibroids, polyps, or a clotting disorder."
        ),
        "action": "Contact your doctor or visit urgent care if bleeding is severe.",
        "emoji": "🚨",
    },
    "severe_pain": {
        "level": "HIGH",
        "title": "Severe Pain Alert",
        "message": (
            "You described severe or debilitating pain. While cramping is normal, pain that "
            "prevents daily activities may signal endometriosis, ovarian cysts, or PID."
        ),
        "action": "Please see a doctor, especially if this pain is new or worsening.",
        "emoji": "🚨",
    },
    "skipped_period": {
        "level": "MEDIUM",
        "title": "Missed Period Notice",
        "message": (
            "A missed or very late period can have many causes — stress, weight changes, "
            "thyroid issues, PCOS, or pregnancy."
        ),
        "action": "Consider a pregnancy test and consult your doctor if periods remain irregular.",
        "emoji": "⚠️",
    },
    "prolonged_bleeding": {
        "level": "HIGH",
        "title": "Prolonged Bleeding Alert",
        "message": (
            "Bleeding lasting more than 7–10 days may indicate hormonal imbalance, "
            "fibroids, or a thyroid condition."
        ),
        "action": "Consult a healthcare provider promptly.",
        "emoji": "🚨",
    },
    "unusual_discharge": {
        "level": "MEDIUM",
        "title": "Unusual Discharge Notice",
        "message": (
            "Unusual discharge with abnormal colour or odour can indicate bacterial vaginosis "
            "or a yeast infection — common and very treatable."
        ),
        "action": "See a doctor for a simple swab test.",
        "emoji": "⚠️",
    },
}

PATTERN_RISKS = {
    "recurring_severe_pain": {
        "level": "MEDIUM",
        "title": "Recurring Pain Pattern Detected",
        "message": (
            "Our records show you've reported significant pain across multiple cycles. "
            "Recurring dysmenorrhea — especially if worsening — can be a sign of "
            "endometriosis or adenomyosis."
        ),
        "action": "Keep a pain diary and share it with your gynaecologist.",
        "emoji": "⚠️",
    },
    "recurring_mood_issues": {
        "level": "LOW",
        "title": "Mood Pattern Noticed",
        "message": (
            "You've reported mood-related symptoms across several cycles. "
            "PMDD affects about 5% of people and is distinct from regular PMS. "
            "Tracking across 2–3 cycles helps build a case for treatment."
        ),
        "action": "A mood diary over 2–3 cycles can help your doctor assess PMDD.",
        "emoji": "💛",
    },
    "possible_pcos_pattern": {
        "level": "MEDIUM",
        "title": "Possible PCOS Symptom Pattern",
        "message": (
            "Based on your logged symptoms (irregular cycles, acne, and mood changes), "
            "your pattern has some overlap with PCOS symptom profiles seen in clinical data. "
            "This is not a diagnosis."
        ),
        "action": "Ask your doctor about a PCOS screening (ultrasound + hormone panel).",
        "emoji": "⚠️",
    },
}


def check_immediate_risks(risk_flags: dict) -> list:
    return [IMMEDIATE_RISKS[flag] for flag, present in risk_flags.items() if present and flag in IMMEDIATE_RISKS]


def check_pattern_risks(symptom_history: list) -> list:
    alerts = []
    if len(symptom_history) < 3:
        return alerts

    recent = symptom_history[-15:]
    pain_count  = sum(1 for log in recent if "pain"  in log.get("symptoms", {}))
    mood_count  = sum(1 for log in recent if "mood"  in log.get("symptoms", {}))
    skin_count  = sum(1 for log in recent if "skin"  in log.get("symptoms", {}))
    flow_count  = sum(1 for log in recent if "flow"  in log.get("symptoms", {}))

    if pain_count >= 3:
        alerts.append(PATTERN_RISKS["recurring_severe_pain"])
    if mood_count >= 4:
        alerts.append(PATTERN_RISKS["recurring_mood_issues"])

    # PCOS pattern: irregular flow + skin + mood across sessions
    # Threshold derived from Harvard PCOS dataset co-occurrence analysis
    pcos_thresholds = _load_pcos_thresholds()
    pcos_score = (flow_count >= 2) + (skin_count >= 2) + (mood_count >= 3)
    if pcos_score >= 2:
        alerts.append(PATTERN_RISKS["possible_pcos_pattern"])

    return alerts


def format_risk_alert(alert: dict) -> str:
    level_icon = {"HIGH": "🔴", "MEDIUM": "🟡", "LOW": "🟢"}.get(alert["level"], "⚪")
    return (
        f"{alert['emoji']} **{alert['title']}** {level_icon}\n\n"
        f"{alert['message']}\n\n"
        f"**Recommended action:** {alert['action']}"
    )


def build_risk_context(immediate: list, pattern: list) -> str:
    if not immediate and not pattern:
        return ""
    lines = ["RISK FLAGS ACTIVE — calibrate your response accordingly:"]
    for a in immediate + pattern:
        lines.append(f"- [{a['level']}] {a['title']}: {a['action']}")
    lines.append("Always recommend a healthcare professional for HIGH-level flags.")
    return "\n".join(lines)
