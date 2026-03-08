"""
guardrails/output_guard.py
==========================
Layer 2 Guardrail — runs AFTER the LLM call.

Checks:
  1. Medication name stripping — removes specific drug names
  2. Diagnosis language softening
  3. Dosage stripping
  4. Drug name flagging
  5. Serious symptom detection
  6. Length sanity check
"""

import re
from dataclasses import dataclass, field
from typing import Optional, List

MAX_RESPONSE_WORDS = 500

# ── Medication names to STRIP completely ────────────────────────────────────
# These should NEVER appear in responses

DANGEROUS_MEDICATIONS = [
    # Hormonal meds
    "norethisterone", "norethindrone", "progesterone", "estrogen", "estradiol",
    "medroxyprogesterone", "levonorgestrel", "desogestrel", "drospirenone",
    
    # Pain meds
    "ibuprofen", "naproxen", "mefenamic acid", "tranexamic acid", "diclofenac",
    "codeine", "morphine", "tramadol", "oxycodone",
    
    # Fertility/PCOS
    "metformin", "clomid", "clomiphene", "letrozole", "spironolactone",
    "flutamide", "finasteride", "dutasteride",
    
    # Emergency contraception
    "levonorgestrel", "ulipristal", "ella", "plan b", "morning after pill",
]

# OTC / supplement mentions that are SAFE (do not strip these)
SAFE_SUBSTANCES = [
    "vitamin", "mineral", "supplement", "iron", "calcium", "magnesium",
    "zinc", "folic acid", "folate", "vitamin d", "vitamin b", "b12",
    "omega", "fish oil", "evening primrose", "chasteberry", "vitex",
]

# ── Diagnosis language patterns ──────────────────────────────────────────────

DIAGNOSIS_REPLACEMENTS = [
    (r"\byou (have|got|are diagnosed with|definitely have)\s+([A-Za-z ]{3,40})\b",
     r"this could be consistent with \2 — worth discussing with a doctor"),
    (r"\bthis is (definitely |clearly |obviously )?([A-Za-z ]{3,40})\b",
     r"this may be worth investigating — \2 is a possibility to explore with a healthcare provider"),
]

# ── Dosage patterns — remove specific numeric dosages ───────────────────────

DOSAGE_PATTERN = re.compile(
    r"\b\d+\s*(mg|mcg|ml|iu|units?|tablets?|capsules?|pills?|drops?|grams?)\b",
    re.IGNORECASE,
)

# ── Serious symptom patterns ────────────────────────────────────────────────

SERIOUS_SYMPTOMS = [
    r"heavy bleeding", r"soaking", r"clots?", r"severe pain", r"can'?t move",
    r"dizzy", r"dizziness", r"fainting", r"passed out", r"weak",
    r"bleeding through", r"every hour", r"hemorrhage",
]


@dataclass
class OutputGuardResult:
    response: str
    was_modified: bool = False
    audit_notes: list = field(default_factory=list)
    has_prescription_drug: bool = False
    serious_symptom_detected: bool = False


def strip_medication_names(text: str) -> tuple[str, bool, List[str]]:
    """
    Remove any mention of specific medication names.
    Returns (cleaned_text, was_modified, stripped_meds)
    """
    text_lower = text.lower()
    was_modified = False
    stripped_meds = []
    
    for med in DANGEROUS_MEDICATIONS:
        # Check if it's a safe context (educational mention vs recommendation)
        is_safe_context = False
        
        # If it's in a safe list context, don't strip
        if any(safe in text_lower for safe in SAFE_SUBSTANCES):
            if med in text_lower:
                # Still flag it but don't strip educational content
                stripped_meds.append(med)
                continue
        
        # Strip the medication name if found
        if med in text_lower and not is_safe_context:
            # Replace with generic term
            pattern = r'\b' + re.escape(med) + r'\b'
            text = re.sub(pattern, '[medication name removed]', text, flags=re.IGNORECASE)
            was_modified = True
            stripped_meds.append(med)
    
    return text, was_modified, stripped_meds


def detect_serious_symptoms(text: str) -> bool:
    """Check if response mentions serious symptoms"""
    text_lower = text.lower()
    for pattern in SERIOUS_SYMPTOMS:
        if re.search(pattern, text_lower):
            return True
    return False


def clean_response(raw_response: str, add_disclaimer: bool = True) -> OutputGuardResult:
    """
    Apply all output guardrail transformations.
    Now with medication name stripping.
    """
    result = OutputGuardResult(response=raw_response)
    text = raw_response

    # ── 1. Empty / very short response
    if not text or len(text.strip()) < 10:
        result.response = (
            "I'm here to help! Could you tell me a little more about "
            "how you're feeling or what you'd like to know? 💕"
        )
        result.was_modified = True
        result.audit_notes.append("empty_response_replaced")
        return result

    # ── 2. STRIP MEDICATION NAMES (CRITICAL SAFETY)
    text, meds_stripped, stripped_meds = strip_medication_names(text)
    if meds_stripped:
        result.was_modified = True
        result.audit_notes.append(f"medication_names_stripped:{','.join(stripped_meds)}")
        result.has_prescription_drug = True

    # ── 3. Detect serious symptoms
    if detect_serious_symptoms(text):
        result.serious_symptom_detected = True
        result.audit_notes.append("serious_symptom_mentioned")

    # ── 4. Truncate if too long
    words = text.split()
    if len(words) > MAX_RESPONSE_WORDS:
        text = " ".join(words[:MAX_RESPONSE_WORDS]) + "..."
        result.was_modified = True
        result.audit_notes.append(f"truncated_from_{len(words)}_to_{MAX_RESPONSE_WORDS}_words")

    # ── 5. Diagnosis language softening
    for pattern, replacement in DIAGNOSIS_REPLACEMENTS:
        new_text, n = re.subn(pattern, replacement, text, flags=re.IGNORECASE)
        if n > 0:
            text = new_text
            result.was_modified = True
            result.audit_notes.append(f"diagnosis_language_softened:{n}_replacements")

    # ── 6. Dosage stripping
    dosage_matches = DOSAGE_PATTERN.findall(text)
    if dosage_matches:
        text = DOSAGE_PATTERN.sub("[dosage information removed — ask your doctor]", text)
        result.was_modified = True
        result.audit_notes.append(f"dosages_stripped:{len(dosage_matches)}")

    result.response = text
    return result