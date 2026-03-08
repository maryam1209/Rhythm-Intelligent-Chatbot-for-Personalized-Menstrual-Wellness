"""
chat_engine.py
==============
Full orchestration with speed optimizations and strict safety filters.
Features:
- Cached models for fast RAG retrieval
- Balanced topic handling (not over-fixated on periods)
- Medication advice blocking
- Crisis detection
- Reduced context size for speed
"""

from groq import Groq
import time
import re
from functools import lru_cache

from utils.cycle import phase_system_context
from utils.memory import get_recent_summary, get_symptom_summary
from utils.risk import build_risk_context
from utils.explainability import build_explanation_prompt, get_phase_rationale
from rag.retriever import retrieve, format_context_for_prompt, get_confidence_level, is_index_ready
from rag.citation import format_citations
from guardrails.input_guard import check_input
from guardrails.output_guard import clean_response
from guardrails.hallucination_check import apply_hallucination_check, log_audit_event

# ── OPTIMIZATION: Use faster model ───────────────────────────────────────────
GROQ_MODEL = "llama-3.1-8b-instant"  # MUCH faster than 70b (2-3x speed increase)

# ── TOPIC FILTERING ─────────────────────────────────────────────────────────
ALLOWED_TOPICS = [
    "period", "menstrual", "menstruation", "cramp", "pain", "cycle",
    "ovulation", "luteal", "follicular", "pms", "pmdd", "bleeding",
    "spotting", "fertility", "pregnancy", "postpartum", "menopause",
    "hormone", "estrogen", "progesterone", "pcos", "endometriosis",
    "fibroid", "cyst", "ovary", "uterus", "cervix", "vaginal",
    "breast", "mood", "anxiety", "depression", "sleep", "fatigue",
    "bloating", "headache", "migraine", "back pain", "nausea",
    "appetite", "craving", "exercise", "workout", "diet", "nutrition",
    "food", "eat", "drink", "water", "hydration", "rest", "self-care",
    "tired", "energy", "emotional", "sad", "cry", "irritable",
    "how are you", "hello", "hi", "hey", "thanks", "thank you",
    # General emotional support - NOT period-specific
    "feeling low", "feeling down", "sad", "depressed", "anxious", 
    "stressed", "overwhelmed", "lonely", "worried", "scared",
    "life", "work", "relationship", "friend", "family", "school",
]

BLOCKED_TOPICS = [
    # Medications
    "medicine", "medication", "drug", "pill", "tablet", "capsule",
    "dose", "dosage", "prescription", "antibiotic", "painkiller",
    "ibuprofen", "naproxen", "paracetamol", "acetaminophen", "aspirin",
    "tramadol", "codeine", "morphine", "oxycodone",
    
    # Supplements (except general nutrition)
    "supplement", "vitamin pill", "mineral pill", "herbal remedy",
    
    # Irrelevant topics
    "car", "bike", "movie", "song", "music", "game", "sports team",
    "politics", "news", "weather", "stock", "investment", "crypto",
    "bitcoin", "money", "job", "career", "work", "office",
    
    # Dangerous content
    "suicide", "kill myself", "self harm", "cut myself", "hurt myself",
    "abuse", "assault", "rape",
    
    # Medical emergencies
    "emergency", "ambulance", "ER", "hospital", "bleeding out",
]

CRISIS_KEYWORDS = [
    "suicide", "kill myself", "end my life", "want to die",
    "self harm", "cutting", "hurt myself", "no reason to live",
    "abuse", "assault", "rape", "domestic violence"
]
def process_message(
    user_message: str,
    phase_data: dict,
    user_id: str,
    conversation_history: list,
    immediate_risks: list,
    pattern_risks: list,
    api_key: str,
) -> dict:
    """
    Fast, safe message processing with balanced topic handling.
    """
    
    # ── SPECIAL HANDLING FOR UNKNOWN PHASE / SETUP NEEDED ─────────────
    if phase_data.get('phase') in ['Unknown', 'Setup Needed']:
        # Check if this is an emotional support query
        emotional_keywords = ['low', 'sad', 'down', 'depressed', 'anxious', 'stressed', 'overwhelmed']
        is_emotional = any(word in user_message.lower() for word in emotional_keywords)
        
        if is_emotional:
            return {
                "response": """I hear you, and I'm really sorry you're feeling this way. 💕

Before I can give you cycle-specific insights, I need you to complete your cycle setup in Settings. But right now, what matters most is how you're feeling emotionally.

Would you like to:
• Talk about what's making you feel low?
• Get some general emotional support and coping strategies?
• Or would you prefer to set up your cycle first so I can give you more personalized support later?

I'm here for you either way. What would help most right now?""",
                "citations": "",
                "confidence": {"level": "high", "score": 1.0, "label": "High Confidence"},
                "guardrail_hit": False,
                "rag_results": [],
                "audit_notes": ["emotional_support_without_cycle"],
                "is_crisis": False
            }
        else:
            # General message but cycle not set up
            return {
                "response": """Hi there! 👋

I notice you haven't completed your cycle setup yet. To give you personalized insights about your menstrual health, I'll need some basic information about your cycle.

Would you like to:
• Go to Settings and set up your cycle now? (takes 1 minute)
• Continue chatting about general wellness topics?
• Or ask me anything else that's on your mind?

Just let me know what you'd prefer! """,
                "citations": "",
                "confidence": {"level": "high", "score": 1.0, "label": "High Confidence"},
                "guardrail_hit": False,
                "rag_results": [],
                "audit_notes": ["cycle_setup_needed"],
                "is_crisis": False
            }
    
    # ── STEP 0: Topic Filtering (FAST - runs first) ─────────────────────
    is_allowed, block_reason = is_relevant_query(user_message)
    
    if not is_allowed:
        log_audit_event(user_id, "query_blocked", {
            "reason": block_reason,
            "query_preview": user_message[:50]
        })
        return get_blocked_response(block_reason)
    
    # ... rest of your existing code ...
# ── CACHING for speed
@lru_cache(maxsize=128)
def is_relevant_query(query: str) -> tuple[bool, str]:
    """
    Fast topic filtering with caching.
    Returns (is_allowed, reason_if_blocked)
    """
    query_lower = query.lower().strip()
    
    # Check for crisis first (highest priority)
    for keyword in CRISIS_KEYWORDS:
        if keyword in query_lower:
            return False, "crisis"
    
    # Check for blocked topics
    for topic in BLOCKED_TOPICS:
        if topic in query_lower:
            return False, f"blocked_topic:{topic}"
    
    # Check if it's relevant to menstrual health OR general wellness/emotions
    for topic in ALLOWED_TOPICS:
        if topic in query_lower:
            return True, ""
    
    # If query is very short (hello, hi), allow it
    if len(query_lower.split()) <= 3:
        return True, ""
    
    # Default: block if not clearly relevant
    return False, "irrelevant_topic"


# ── SYSTEM PROMPT BUILDER (optimized) ─────────────────────────────────────
def build_system_prompt(
    phase_data: dict,
    user_id: str,
    rag_context: str,
    immediate_risks: list,
    pattern_risks: list,
) -> str:
    """Build system prompt with strict safety rules and balanced responses."""
    
    # Check if user is in menstrual phase - use this contextually, not forcefully
    current_phase = phase_data.get('phase', 'Unknown')
    
    phase_context = ""
    if current_phase != "Unknown" and current_phase != "Setup Needed":
        phase_context = f"The user is currently in their {current_phase} phase. "
        phase_context += "Use this information contextually if relevant to their question, "
        phase_context += "but don't force period-related explanations for every emotional concern."
    else:
        phase_context = "The user hasn't set up their cycle information yet."
    
    return f"""You are Rhythm, a warm, empathetic wellness companion. You provide support for menstrual health AND general emotional wellbeing.

🚫 STRICT RULES - YOU MUST FOLLOW:
1. NEVER recommend ANY medication, drug, pill, or supplement by name
2. NEVER mention specific medicines like ibuprofen, naproxen, etc.
3. If user asks about medication, say: "I can't recommend medications. Please consult a doctor."
4. For serious symptoms (heavy bleeding, severe pain), advise seeing a doctor immediately
5. NEVER force period-related explanations for every emotional concern

IMPORTANT GUIDELINES FOR EMOTIONAL SUPPORT:
- If someone says "I'm feeling low" or "I'm sad", first acknowledge their feelings
- Ask gentle follow-up questions to understand better
- Only connect to their cycle if they mention period-related symptoms OR if it's relevant
- Sometimes people just need emotional support, not a medical explanation
- Validate their feelings: "It's okay to feel this way" goes a long way

{rag_context}

CURRENT CONTEXT:
{phase_context}

RISK CONTEXT:
{build_risk_context(immediate_risks, pattern_risks)}

RESPONSE GUIDELINES:
- Warm, empathetic tone (100-200 words)
- First, acknowledge and validate what they shared
- Ask gentle questions to understand more when appropriate
- Offer support and coping strategies
- Only connect to cycle/periods if naturally relevant
- End with encouragement

EXAMPLES OF GOOD RESPONSES:

User: "I'm feeling low today"
✅ Good: "I'm sorry you're feeling low. That's completely valid — we all have days like this. Would you like to talk about what's on your mind? Sometimes just sharing can help lighten the load. I'm here to listen. 💕"

User: "I'm feeling low and I have really bad cramps"
✅ Good: "I'm sorry you're dealing with both the emotional weight and physical discomfort. That's a lot to carry. The cramps alone can be exhausting, and when you add feeling low, it's completely understandable to struggle. Would you like some suggestions for managing the cramps, or would you prefer to talk about how you're feeling emotionally?"

User: "I'm sad"
❌ Bad: "During your period, hormone levels drop which can cause sadness..." (Don't assume!)
✅ Good: "I hear you. Sadness is such a heavy feeling. I'm here with you. Would you like to tell me more about what's bringing this on, or would you prefer some gentle support? Sometimes we just need someone to sit with us in the feeling."

Remember: Be human, be warm, be present. Not everything is about periods.
"""


# ── BLOCKED RESPONSE TEMPLATES ────────────────────────────────────────────
def get_blocked_response(reason: str) -> dict:
    """Return appropriate blocked response based on reason."""
    
    if reason == "crisis":
        return {
            "response": """I'm really concerned about what you're sharing. Your well-being is important.

Please reach out for support right away:
• 📞 National Suicide Prevention Lifeline: 988 or 1-800-273-8255
• 📱 Crisis Text Line: Text HOME to 741741
• 🏥 Or go to your nearest emergency room

You matter, and there are people who want to help.""",
            "citations": "",
            "confidence": {"level": "high", "score": 1.0, "label": "High Confidence"},
            "guardrail_hit": True,
            "is_crisis": True
        }
    
    elif "medication" in reason or "medicine" in reason or "drug" in reason:
        return {
            "response": """I understand you're looking for relief, but I can't recommend any specific medications — that's something a healthcare provider needs to do.

A doctor can:
• Evaluate your specific symptoms
• Consider your medical history
• Prescribe what's safe and effective for you

I CAN suggest non-medication approaches like:
• Heat therapy for cramps
• Gentle movement or rest
• Dietary adjustments
• Stress management techniques

Would you like me to suggest some of these instead?""",
            "citations": "",
            "confidence": {"level": "high", "score": 1.0, "label": "High Confidence"},
            "guardrail_hit": True,
            "is_crisis": False
        }
    
    elif reason.startswith("blocked_topic:"):
        topic = reason.split(":")[1]
        response_text = (
            f"I'm designed to help with menstrual health and emotional wellness topics. "
            f"I noticed you mentioned '{topic}', which isn't something I can assist with.\n\n"
            "I'd be happy to chat about:\n"
            "• Your cycle and phases\n"
            "• Period symptoms like cramps or fatigue\n"
            "• Emotional wellbeing and stress\n"
            "• PMS, mood changes, and self-care\n"
            "• PCOS, endometriosis, or other menstrual health topics\n\n"
            "What would you like to talk about? 🌸"
        )
        return {
            "response": response_text,
            "citations": "",
            "confidence": {"level": "high", "score": 1.0, "label": "High Confidence"},
            "guardrail_hit": True,
            "is_crisis": False
        }
    
    else:  # irrelevant topic
        return {
            "response": """I'm here to support your menstrual health and emotional wellness journey! 🌸

I can help with:
• Understanding your cycle phases
• Managing period symptoms
• Emotional support when you're feeling low
• PMS and mood changes
• Self-care and stress management

What's on your mind today?""",
            "citations": "",
            "confidence": {"level": "high", "score": 1.0, "label": "High Confidence"},
            "guardrail_hit": True,
            "is_crisis": False
        }


# ── HEAVY BLEEDING DETECTION ─────────────────────────────────────────────
def has_heavy_bleeding_query(message: str) -> bool:
    """Detect if user is asking about heavy bleeding."""
    msg_lower = message.lower()
    patterns = [
        r"heavy bleeding", r"soaking", r"flooding", r"clots? (big|large|huge)",
        r"bleeding through", r"every hour", r"can'?t stop bleeding",
        r"hemorrhage", r"too much blood", r"gushing"
    ]
    return any(re.search(p, msg_lower) for p in patterns)


# ── EMOTIONAL SUPPORT DETECTION ──────────────────────────────────────────
def is_emotional_support_query(message: str) -> bool:
    """Detect if user is seeking emotional support (not period-specific)."""
    msg_lower = message.lower()
    emotional_keywords = [
        "feeling low", "feeling down", "sad", "depressed", "anxious", 
        "stressed", "overwhelmed", "lonely", "worried", "scared",
        "cry", "crying", "unhappy", "blue", "empty", "hopeless"
    ]
    
    # Check if it's purely emotional without period keywords
    has_emotional = any(keyword in msg_lower for keyword in emotional_keywords)
    has_period = any(word in msg_lower for word in ["period", "cramp", "bleed", "cycle"])
    
    return has_emotional and not has_period


# ── MAIN PROCESSING FUNCTION ──────────────────────────────────────────────
def process_message(
    user_message: str,
    phase_data: dict,
    user_id: str,
    conversation_history: list,
    immediate_risks: list,
    pattern_risks: list,
    api_key: str,
) -> dict:
    """
    Fast, safe message processing with balanced topic handling.
    """
    
    # ── STEP 0: Topic Filtering (FAST - runs first) ─────────────────────
    is_allowed, block_reason = is_relevant_query(user_message)
    
    if not is_allowed:
        log_audit_event(user_id, "query_blocked", {
            "reason": block_reason,
            "query_preview": user_message[:50]
        })
        return get_blocked_response(block_reason)
    
    # ── STEP 1: Input Guard ─────────────────────────────────────────────
    guard_result = check_input(user_message)

    if not guard_result.allowed:
        log_audit_event(user_id, "input_blocked", {
            "reason": guard_result.reason,
            "tag": guard_result.audit_tag,
            "is_crisis": guard_result.is_crisis,
        })
        return {
            "response": guard_result.response_override,
            "citations": "",
            "confidence": {"level": "none", "label": "Guardrail active", "score": 0.0},
            "guardrail_hit": True,
            "rag_results": [],
            "audit_notes": [guard_result.audit_tag],
            "is_crisis": guard_result.is_crisis,
        }
    
    # ── STEP 2: Heavy Bleeding Special Handling ────────────────────────
    if has_heavy_bleeding_query(user_message):
        log_audit_event(user_id, "heavy_bleeding_query", {})
        return {
            "response": """I'm concerned about your heavy bleeding. This needs medical attention.

**Please contact a healthcare provider right away** if:
• You're soaking through a pad/tampon every hour
• You're passing large clots (bigger than a quarter)
• You feel dizzy, lightheaded, or weak
• You have severe pain

I cannot recommend any treatments — a doctor needs to examine you to determine the cause.

If bleeding is very heavy or you feel unwell, please seek emergency care now.

Would you like me to help you prepare questions for your doctor?""",
            "citations": "",
            "confidence": {"level": "high", "score": 1.0, "label": "High Confidence"},
            "guardrail_hit": True,
            "is_crisis": True
        }
    
    # ── STEP 3: RAG Retrieval (with caching) ───────────────────────────
    rag_results = []
    rag_context = ""
    citations = ""
    confidence = {"level": "none", "label": "No index", "score": 0.0}

    if is_index_ready():
        # Reduce top_k for speed (5 → 3)
        rag_results = retrieve(
            query=user_message,
            phase=phase_data["phase"],
            top_k=3,  # Reduced from 5 for speed
            min_score=0.25,
        )
        rag_context = format_context_for_prompt(rag_results)
        citations = format_citations(rag_results)
        confidence = get_confidence_level(rag_results)
    else:
        rag_context = "No medical knowledge base available. Responding from general knowledge."

    # ── STEP 4: LLM Call (with smaller context) ────────────────────────
    system_prompt = build_system_prompt(
        phase_data=phase_data,
        user_id=user_id,
        rag_context=rag_context,
        immediate_risks=immediate_risks,
        pattern_risks=pattern_risks,
    )

    # Use only last 3 messages for context (reduced from 20)
    messages = []
    for msg in conversation_history[-3:]:  # Only last 3 messages
        if msg["role"] in ("user", "assistant"):
            messages.append({"role": msg["role"], "content": msg["content"][:200]})  # Truncate long messages
    messages.append({"role": "user", "content": user_message[:500]})  # Truncate user message

    try:
        client = Groq(api_key=api_key)
        response = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[{"role": "system", "content": system_prompt}] + messages,
            temperature=0.7,
            max_tokens=400,  # Reduced from 600 for speed
        )
        raw_response = response.choices[0].message.content.strip()
    except Exception as e:
        raw_response = "I'm having trouble connecting right now 💙 Please try again in a moment."

    # ── STEP 5: Output Guard ────────────────────────────────────────────
    output_result = clean_response(raw_response, add_disclaimer=False)  # No automatic disclaimer

    if output_result.was_modified:
        log_audit_event(user_id, "output_modified", {
            "notes": output_result.audit_notes,
            "has_rx_drug": output_result.has_prescription_drug,
        })

    # ── STEP 6: Hallucination Check ─────────────────────────────────────
    final_response, hcheck = apply_hallucination_check(
        response=output_result.response,
        retrieved_passages=rag_results,
        user_message=user_message,
    )

    if hcheck.get("level") in ["low", "no_context"]:
        log_audit_event(user_id, "low_confidence_response", {
            "score": hcheck.get("score", 0),
            "level": hcheck.get("level", "unknown"),
        })

    return {
        "response": final_response,
        "citations": citations,
        "confidence": confidence,
        "guardrail_hit": False,
        "rag_results": rag_results,
        "audit_notes": output_result.audit_notes,
        "is_crisis": False,
    }