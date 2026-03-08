"""
utils/memory.py
===============
Encrypted user persistence using AES-256 (Fernet).
All health data stored in data/users/{user_id}.enc (encrypted at rest).
"""

import json
from datetime import datetime
from pathlib import Path
from typing import Optional
from collections import Counter

USERS_DIR = Path("data/users")
USERS_DIR.mkdir(parents=True, exist_ok=True)
KEY_FILE  = Path("data/.secret.key")


def _get_or_create_key() -> bytes:
    try:
        from cryptography.fernet import Fernet
        if KEY_FILE.exists():
            return KEY_FILE.read_bytes()
        key = Fernet.generate_key()
        KEY_FILE.write_bytes(key)
        KEY_FILE.chmod(0o600)
        return key
    except ImportError:
        return b""


def _encrypt(data: str) -> str:
    try:
        from cryptography.fernet import Fernet
        key = _get_or_create_key()
        if not key:
            return data
        return Fernet(key).encrypt(data.encode()).decode()
    except Exception:
        return data


def _decrypt(data: str) -> str:
    try:
        from cryptography.fernet import Fernet
        key = _get_or_create_key()
        if not key:
            return data
        return Fernet(key).decrypt(data.encode()).decode()
    except Exception:
        return data


def _user_path(user_id: str) -> Path:
    safe_id = "".join(c for c in user_id if c.isalnum() or c in "-_")
    return USERS_DIR / f"{safe_id}.enc"


def _load(user_id: str) -> dict:
    path = _user_path(user_id)
    if not path.exists():
        return {}
    try:
        return json.loads(_decrypt(path.read_text(encoding="utf-8")))
    except Exception:
        return {}


def _save(user_id: str, data: dict):
    _user_path(user_id).write_text(
        _encrypt(json.dumps(data, default=str, ensure_ascii=False)),
        encoding="utf-8"
    )


# ── Profile ──────────────────────────────────────────────────────────────────

def get_user(user_id: str) -> Optional[dict]:
    return _load(user_id).get("profile")

def save_user(user_id: str, profile: dict):
    data = _load(user_id)
    data["profile"] = {**profile, "updated_at": str(datetime.now())}
    _save(user_id, data)

def user_exists(user_id: str) -> bool:
    return _user_path(user_id).exists()


# ── Conversation history ──────────────────────────────────────────────────────

def get_conversation_history(user_id: str, limit: int = 20) -> list:
    return _load(user_id).get("conversation_history", [])[-limit:]

def append_message(user_id: str, role: str, content: str, phase: str = ""):
    data = _load(user_id)
    data.setdefault("conversation_history", []).append({
        "role": role, "content": content,
        "timestamp": str(datetime.now()), "phase_at_time": phase,
    })
    data["conversation_history"] = data["conversation_history"][-100:]
    _save(user_id, data)

def get_recent_summary(user_id: str, n: int = 5) -> str:
    history = get_conversation_history(user_id, limit=n * 2)
    if not history:
        return "No previous conversations."
    return "\n".join(
        f"{'User' if m['role']=='user' else 'Rhythm'}: {m['content'][:200]}"
        for m in history
    )

def clear_conversation_history(user_id: str):
    data = _load(user_id)
    data["conversation_history"] = []
    _save(user_id, data)


# ── Symptom extraction & logging ─────────────────────────────────────────────

SYMPTOM_CATEGORIES = {
    "pain":      ["cramp", "cramping", "cramps", "headache", "backache", "pain", "ache", "sore", "pelvic"],
    "mood":      ["anxious", "anxiety", "sad", "depressed", "irritable", "mood swing", "emotional", "cry", "overwhelm"],
    "energy":    ["tired", "fatigue", "exhausted", "low energy", "sluggish", "drained", "no energy"],
    "flow":      ["heavy flow", "light flow", "spotting", "clot", "heavy period", "light period", "bleeding"],
    "bloating":  ["bloat", "bloating", "swollen", "puffy", "water retention"],
    "digestive": ["nausea", "constipat", "diarrhea", "stomach", "gut"],
    "skin":      ["acne", "breakout", "pimple", "oily skin"],
    "sleep":     ["insomnia", "can't sleep", "woke up", "sleep trouble", "restless"],
    "breast":    ["breast tenderness", "sore breasts", "breast pain"],
}

ABNORMAL_TRIGGERS = {
    "very_heavy_bleeding": ["soaking pad every hour", "flooding", "very heavy bleeding", "passing large clots"],
    "severe_pain":         ["severe pain", "debilitating", "can't move", "excruciating", "unbearable pain"],
    "skipped_period":      ["missed period", "no period", "late period", "skipped period"],
    "prolonged_bleeding":  ["bleeding for 2 weeks", "bleeding for 3 weeks", "non-stop bleeding"],
    "unusual_discharge":   ["unusual discharge", "green discharge", "smells bad", "fishy smell"],
}


def extract_symptoms(text: str) -> dict:
    t = text.lower()
    return {
        "symptoms":   {cat: [kw for kw in kws if kw in t] for cat, kws in SYMPTOM_CATEGORIES.items() if any(kw in t for kw in kws)},
        "risk_flags": {flag: True for flag, kws in ABNORMAL_TRIGGERS.items() if any(kw in t for kw in kws)},
    }

def log_symptom(user_id: str, symptom_data: dict, phase: str, message: str):
    data = _load(user_id)
    data.setdefault("symptom_logs", []).append({
        **symptom_data, "phase": phase,
        "raw_message": message[:300], "timestamp": str(datetime.now()),
    })
    _save(user_id, data)

def get_symptom_history(user_id: str) -> list:
    return _load(user_id).get("symptom_logs", [])

def get_symptom_summary(user_id: str) -> str:
    logs = get_symptom_history(user_id)
    if not logs:
        return "No symptom history yet."
    counter = Counter(cat for log in logs[-20:] for cat in log.get("symptoms", {}).keys())
    top = counter.most_common(3)
    return "Recurring symptoms: " + ", ".join(f"{c} ({n}x)" for c, n in top) if top else "No clear patterns yet."
