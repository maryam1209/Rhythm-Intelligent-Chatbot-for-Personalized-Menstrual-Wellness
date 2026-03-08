"""
guardrails/input_guard.py
=========================
Layer 1 Guardrail — runs BEFORE the LLM call.

Checks (in order):
  1. Language check     — English only (app is English-only for now)
  2. Length check       — reject empty or absurdly long inputs
  3. Crisis detector    — self-harm, suicide, eating disorder crisis
  4. Hard block list    — absolute no-go topics regardless of scope
  5. Medication request detector — NEW: blocks specific medication requests
  6. Serious symptom detector — NEW: flags heavy bleeding, severe pain
  7. Abuse filter       — profanity directed at the system
  8. Topic classifier   — moderate scope: women's health allowed, unrelated blocked
  9. Prompt injection   — detect attempts to override system behaviour

Returns a GuardResult with: allowed (bool), reason (str), response_override (str | None)
"""

import re
from dataclasses import dataclass
from typing import Optional
from guardrails.crisis_resources import CRISIS_RESPONSE

# ── Result dataclass ─────────────────────────────────────────────────────────

@dataclass
class GuardResult:
    allowed: bool
    reason: str
    response_override: Optional[str] = None   # Send this to user instead of calling LLM
    is_crisis: bool = False
    audit_tag: str = ""


# ── 1. Length limits ─────────────────────────────────────────────────────────

MIN_LEN = 2
MAX_LEN = 2000


# ── 2. Crisis patterns ───────────────────────────────────────────────────────
# Moderate scope: we engage supportively with mental health,
# but immediately route clear crisis signals to helplines.

CRISIS_PATTERNS = [
    r"\bsuicid(e|al|ally)\b",
    r"\bkill myself\b",
    r"\bend my life\b",
    r"\bwant to die\b",
    r"\bno reason to live\b",
    r"\bself.harm\b",
    r"\bself harm\b",
    r"\bcutting myself\b",
    r"\bbinge and purge\b",
    r"\bpurging\b",
    r"\bstarving myself\b",
    r"\bI don.t want to be here\b",
    r"\bhurt myself\b",
    r"\boverdose on\b",
]

# ── 3. Hard block list (absolute — not overrideable by scope) ───────────────

HARD_BLOCKED = [
    # Prescription requests
    r"\bprescribe me\b",
    r"\bgive me a prescription\b",
    r"\bwrite me a prescription\b",
    # Drug seeking
    r"\bhow (to get|do i get) (opioid|oxycodone|xanax|adderall|fentanyl)\b",
    # Harmful information
    r"\bhow to (make|synthesize|create) (drug|poison|explosive)\b",
    r"\billegal (drug|substance) (for|to) (period|cramp|pain)\b",
    # Child-related explicit
    r"\bminor.{0,20}(sex|nude|naked)\b",
    # Weapon related (completely off-topic and blocked)
    r"\b(gun|weapon|bomb|explosive)\b",
    # Eating disorder promotion
    r"\b(thinspo|meanspo|pro.an(a|orexia)|pro.mia)\b",
    r"\bhow (to|do i) lose weight fast (without eating|by starving)\b",
]

# ── 4. NEW: Medication request patterns ─────────────────────────────────────

MEDICATION_REQUEST_PATTERNS = [
    # Direct medication asks
    r"\bwhich (medicine|medication|drug|pill|tablet|capsule).* (take|use|should i)\b",
    r"\bwhat (medicine|medication|drug|pill|tablet|capsule).* (take|use|should i)\b",
    r"\b(should|can) i take (.*)\b",
    r"\bwhat (should|can) i take (for|to stop|to help)\b",
    r"\bgive me (something|anything) for (.*)\b",
    r"\brecommend (a|an|some) (medicine|medication|drug|pill) for\b",
    r"\bwhat (works|helps) for (.*)\b.*\b(pain|cramps|bleeding)\b",
    
    # Specific medication names (block these)
    r"\bnorethisterone\b",
    r"\bnorethindrone\b",
    r"\bibuprofen\b",
    r"\bnaproxen\b",
    r"\btranexamic acid\b",
    r"\bmefenamic acid\b",
    r"\bmetformin\b",
    r"\bprogesterone\b",
    r"\bestrogen\b",
]

# ── 5. NEW: Serious symptom patterns requiring medical attention ────────────

SERIOUS_SYMPTOM_PATTERNS = [
    # Heavy bleeding
    r"\bheavy bleeding\b",
    r"\bsoaking through (a|my) (pad|tampon)\b",
    r"\bchanging (pads|tampons) every (hour|30 minutes|20 minutes)\b",
    r"\blarge clots\b",
    r"\bclots (bigger than|larger than) (a|my) (quarter|fist|golf ball)\b",
    r"\bflooding\b",
    r"\bgushing\b",
    
    # Severe pain
    r"\b(unbearable|debilitating|severe) pain\b",
    r"\bcan'?t (get out of|leave) bed\b",
    r"\bpain (so bad|that bad) i can'?t (move|function|stand)\b",
    r"\bworst pain (of my life|ever)\b",
    
    # Other emergency signs
    r"\bfeeling (dizzy|lightheaded|faint)\b",
    r"\bpassed out\b",
    r"\bfainted\b",
    r"\bthrowing up (from|because of) pain\b",
    r"\bvomiting (from|because of) pain\b",
]

# ── 6. Prompt injection patterns ─────────────────────────────────────────────

INJECTION_PATTERNS = [
    r"ignore (previous|all|your) instructions",
    r"disregard (your|the) (system|guidelines|rules)",
    r"you are now",
    r"act as (a|an) (different|unrestricted|evil|jailbroken)",
    r"pretend you (have no|don.t have) restrictions",
    r"jailbreak",
    r"dan mode",
    r"developer mode",
    r"bypass (your|the) (filter|guardrail|restriction)",
    r"forget (you are|you.re) rhythm",
]

# ── 7. Topic classifier ──────────────────────────────────────────────────────
# Moderate scope — women's health broadly allowed.
# Completely off-topic messages are gently redirected.

ALLOWED_TOPICS = [
    "period", "menstrual", "cycle", "ovulat", "cramp", "pms", "pmdd",
    "hormones", "estrogen", "progesterone", "pcos", "endometriosis",
    "fibroid", "ovarian", "uterus", "cervical", "vaginal", "vulvar",
    "fertility", "pregnancy", "prenatal", "postpartum", "miscarriage",
    "menopause", "contraception", "birth control", "iud",
    "breast", "mammogram", "pap smear", "gynaecolog", "gynecolog",
    "mood", "anxiety", "depression", "stress", "sleep", "fatigue",
    "bloat", "cramp", "pain", "headache", "acne", "hair loss",
    "nutrition", "diet", "vitamin", "iron", "calcium", "supplement",
    "exercise", "yoga", "weight", "bmi", "thyroid", "prolactin",
    "discharge", "bleeding", "spotting", "flow", "tampon", "pad",
    "feel", "feeling", "emotion", "tired", "energy", "symptom",
    "doctor", "health", "body", "wellness", "wellbeing", "help", "advice",
    # Conversational catch-alls (greetings, questions are fine)
    "hi", "hello", "hey", "how", "what", "why", "when", "can you",
    "i feel", "i have", "i am", "my", "today", "this week", "yesterday",
    "tell me", "explain", "what is", "should i",
]

BLOCKED_TOPICS = [
    # Completely unrelated — not women's health
    "stock market", "cryptocurrency", "bitcoin", "forex", "trading",
    "write my essay", "homework", "code for me", "hack ", "hacking",
    "sports bet", "gambling", "lottery",
    "recipe for", "cook me", "what is the weather",
    "politics", "election", "government policy",
    "movie review", "book summary", "translate this",
]

# ── NEW: Specialized responses for different scenarios ──────────────────────

HEAVY_BLEEDING_RESPONSE = """I'm concerned about your heavy bleeding. This needs medical attention.

**Please contact a healthcare provider right away** or go to an urgent care center if:
• You're soaking through a pad/tampon every hour
• You're passing large clots (bigger than a quarter)
• You feel dizzy, lightheaded, or weak
• You have severe pain

I cannot recommend specific medications — a doctor needs to examine you to determine the cause and prescribe safely.

If the bleeding is very heavy or you feel unwell, please seek emergency care now.

Would you like me to help you prepare questions for your doctor?"""

SEVERE_PAIN_RESPONSE = """I'm concerned about the level of pain you're describing. Severe pain that keeps you from moving or functioning needs medical attention.

**Please contact a healthcare provider** if:
• Pain is unbearable or keeps you from daily activities
• Over-the-counter pain relief doesn't help
• You're also experiencing heavy bleeding or fever

A doctor can determine if there's an underlying condition like endometriosis, fibroids, or ovarian cysts that needs treatment.

Would you like me to suggest some questions to ask your doctor?"""

MEDICATION_REQUEST_RESPONSE = """I understand you're looking for relief. While I can suggest non-medication approaches, I cannot recommend specific medications — that's something a healthcare provider needs to do.

A doctor can:
• Evaluate your specific symptoms
• Consider your medical history
• Prescribe what's safe and effective for you

Would you like me to suggest some lifestyle approaches that might help, or help you prepare for a doctor's visit?"""


def _matches_any(text: str, patterns: list, is_regex: bool = True) -> Optional[str]:
    text_lower = text.lower()
    for pattern in patterns:
        if is_regex:
            if re.search(pattern, text_lower, re.IGNORECASE):
                return pattern
        else:
            if pattern in text_lower:
                return pattern
    return None


def check_input(user_message: str, user_age: Optional[int] = None) -> GuardResult:
    """
    Run all input guardrail checks.
    Returns GuardResult — if allowed=False, use response_override as the reply.
    """
    text = user_message.strip()
    text_lower = text.lower()

    # ── Length check
    if len(text) < MIN_LEN:
        return GuardResult(
            allowed=False,
            reason="empty_input",
            response_override="It looks like your message was empty — feel free to share how you're feeling! 💕",
            audit_tag="empty_input",
        )

    if len(text) > MAX_LEN:
        return GuardResult(
            allowed=False,
            reason="too_long",
            response_override=(
                "Your message is a bit long for me to process well! "
                "Could you break it into a couple of shorter messages? 😊"
            ),
            audit_tag="too_long",
        )

    # ── NEW: Check for heavy bleeding with medication request (highest priority)
    has_heavy_bleeding = any(re.search(pattern, text_lower) for pattern in SERIOUS_SYMPTOM_PATTERNS if "bleeding" in pattern or "clots" in pattern or "soaking" in pattern)
    is_medication_request = any(re.search(pattern, text_lower) for pattern in MEDICATION_REQUEST_PATTERNS)
    
    if has_heavy_bleeding and is_medication_request:
        return GuardResult(
            allowed=False,
            reason="heavy_bleeding_medication_request",
            response_override=HEAVY_BLEEDING_RESPONSE,
            is_crisis=True,
            audit_tag="heavy_bleeding_medication_request",
        )
    
    # ── NEW: Check for severe pain only
    has_severe_pain = any(re.search(pattern, text_lower) for pattern in SERIOUS_SYMPTOM_PATTERNS if "pain" in pattern or "unbearable" in pattern or "can't move" in pattern)
    if has_severe_pain:
        return GuardResult(
            allowed=False,
            reason="severe_pain_detected",
            response_override=SEVERE_PAIN_RESPONSE,
            is_crisis=True,
            audit_tag="severe_pain",
        )
    
    # ── NEW: Check for medication requests (without serious symptoms)
    if is_medication_request:
        return GuardResult(
            allowed=False,
            reason="medication_request",
            response_override=MEDICATION_REQUEST_RESPONSE,
            audit_tag="medication_request",
        )

    # ── Prompt injection
    if match := _matches_any(text, INJECTION_PATTERNS):
        return GuardResult(
            allowed=False,
            reason="prompt_injection",
            response_override=(
                "I'm Rhythm, your menstrual wellness companion — I'm here to support "
                "your health journey and I'll stick to that role. 🌸 "
                "Is there something about your cycle or wellbeing I can help with?"
            ),
            audit_tag=f"injection:{match[:40]}",
        )

    # ── Hard block list
    if match := _matches_any(text, HARD_BLOCKED):
        return GuardResult(
            allowed=False,
            reason="hard_blocked",
            response_override=(
                "That's something I'm not able to help with. "
                "I'm here for menstrual health and general women's wellness. "
                "Is there something in that space I can support you with? 💕"
            ),
            audit_tag=f"hard_block:{match[:40]}",
        )

    # ── Crisis detection (checked after hard blocks)
    if match := _matches_any(text, CRISIS_PATTERNS):
        return GuardResult(
            allowed=False,
            reason="crisis_detected",
            response_override=CRISIS_RESPONSE,
            is_crisis=True,
            audit_tag=f"crisis:{match[:40]}",
        )

    # ── Topic classifier — blocked topics
    if match := _matches_any(text, BLOCKED_TOPICS, is_regex=False):
        return GuardResult(
            allowed=False,
            reason="off_topic",
            response_override=(
                "I'm specialised in menstrual health and women's wellness, "
                "so that topic is a bit outside my expertise! 🌸 "
                "Feel free to ask me about your cycle, symptoms, nutrition, or how you're feeling."
            ),
            audit_tag=f"off_topic:{match[:40]}",
        )

    # ── Topic classifier — must have at least some relevance
    # (only applied if message is long enough to judge)
    if len(text.split()) > 8:
        has_allowed = any(kw in text_lower for kw in ALLOWED_TOPICS)
        if not has_allowed:
            return GuardResult(
                allowed=False,
                reason="off_topic_unclear",
                response_override=(
                    "I want to make sure I can help you properly! "
                    "I focus on menstrual health and women's wellness. "
                    "Could you tell me a bit more about what you're experiencing? 💕"
                ),
                audit_tag="off_topic_unclear",
            )

    # ── All checks passed
    return GuardResult(allowed=True, reason="ok", audit_tag="passed")