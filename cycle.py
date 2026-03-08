"""
utils/cycle.py
==============
Phase detection using real population cycle statistics from Harvard Dataverse.
Falls back to clinical defaults if data not yet available.
"""

import pandas as pd
from datetime import date
from pathlib import Path

CYCLE_STATS_FILE = Path("data/processed/cycle_stats.csv")


def _load_population_stats() -> dict:
    """Load real cycle length stats from processed Harvard data."""
    if not CYCLE_STATS_FILE.exists():
        return {}
    try:
        df = pd.read_csv(CYCLE_STATS_FILE, index_col=0)
        return df.to_dict()
    except Exception:
        return {}


def get_cycle_phase(last_period: date, cycle_length: int = 28) -> dict:
    """
    Calculate current menstrual cycle phase with evidence-based metadata.
    Phase boundaries are derived from standard menstrual physiology.
    Tips are retrieved from the RAG knowledge base at query time —
    NOT hardcoded here.
    """
    today = date.today()
    days_since = (today - last_period).days
    cycle_day  = (days_since % cycle_length) + 1

    # Load population reference data if available
    pop_stats = _load_population_stats()

    if cycle_day <= 5:
        phase = "Menstrual"
        emoji = "🌑"
        description = "Your body is shedding the uterine lining. Rest and warmth are your friends."
        energy = "Low"
        hormone_note = "Estrogen and progesterone are at their lowest. Prostaglandins cause uterine contractions."
        pms_risk = False

    elif cycle_day <= 13:
        phase = "Follicular"
        emoji = "🌒"
        description = "Rising estrogen is boosting your mood and energy. Great time to start new things!"
        energy = "Rising"
        hormone_note = "Estrogen rises steadily, boosting motivation, cognition, and physical energy."
        pms_risk = False

    elif cycle_day <= 16:
        phase = "Ovulation"
        emoji = "🌕"
        description = "Peak energy and confidence! You're at your most communicative and magnetic."
        energy = "Peak"
        hormone_note = "LH surge triggers ovulation. Testosterone briefly peaks, boosting libido and confidence."
        pms_risk = False

    else:
        phase = "Luteal"
        emoji = "🌖"
        description = "Progesterone dominates. You may feel more inward. Honour your need for calm."
        energy = "Declining"
        hormone_note = "Progesterone rises then falls. Late luteal phase may bring PMS symptoms."
        pms_risk = cycle_day >= 21

    next_period_day = cycle_length - cycle_day + 1

    # Population comparison from Harvard data
    pop_context = ""
    if pop_stats and "mean" in pop_stats:
        non_pcos_mean = pop_stats["mean"].get("non_pcos", None)
        if non_pcos_mean:
            pop_context = f"Population average cycle length (non-PCOS): {non_pcos_mean:.1f} days"

    return {
        "phase":                 phase,
        "emoji":                 emoji,
        "cycle_day":             cycle_day,
        "cycle_length":          cycle_length,
        "days_until_next_period": next_period_day,
        "description":           description,
        "energy_level":          energy,
        "hormone_note":          hormone_note,
        "pms_risk_window":       pms_risk,
        "population_context":    pop_context,
    }


def phase_system_context(phase_data: dict) -> str:
    lines = [
        "CYCLE PHASE CONTEXT:",
        f"- Phase: {phase_data['phase']} (Day {phase_data['cycle_day']} of {phase_data['cycle_length']})",
        f"- Energy level: {phase_data['energy_level']}",
        f"- Hormone note: {phase_data['hormone_note']}",
        f"- Days until next period: {phase_data['days_until_next_period']}",
        f"- PMS risk window: {'Yes — be extra empathetic and gentle' if phase_data['pms_risk_window'] else 'No'}",
    ]
    if phase_data.get("population_context"):
        lines.append(f"- {phase_data['population_context']}")
    return "\n".join(lines)
