"""
Rhythm Backend - FastAPI Integration
=====================================
Directly integrates with your existing:
  - chat_engine.py
  - utils/memory.py
  - utils/cycle.py
  - utils/risk.py
  - guardrails/*
  - rag/*
"""

from fastapi import FastAPI, HTTPException, Depends, Header, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from datetime import datetime, timedelta, date
import jwt
import hashlib
import os
import logging

# ── Import your existing modules (no changes needed!) ──────────────────────
from config import settings
from chat_engine import process_message
from utils.memory import (
    get_user, save_user, user_exists,
    get_conversation_history, append_message, clear_conversation_history,
    get_symptom_history, log_symptom, extract_symptoms
)
from utils.cycle import get_cycle_phase
from utils.risk import check_immediate_risks, check_pattern_risks
from utils.evaluation import log_eval, get_eval_summary, run_test_suite
from guardrails.hallucination_check import get_audit_summary
from rag.retriever import is_index_ready

# ═══════════════════════════════════════════════════════════════════════════════
# SETUP
# ═══════════════════════════════════════════════════════════════════════════════
app = FastAPI(
    title="Rhythm API",
    description="Menstrual Wellness Companion Backend",
    version="1.0.0"
)

# Configure logging
logging.basicConfig(level=getattr(logging, settings.LOG_LEVEL))
logger = logging.getLogger(__name__)

# CORS Configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://localhost:5173",
        "https://yourdomain.com",
        # Add your frontend URLs here
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ═══════════════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════════
SECRET_KEY = os.getenv("SECRET_KEY", "change-this-to-a-random-string-in-production")
ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = 30 * 24 * 60  # 30 days

# ═══════════════════════════════════════════════════════════════════════════════
# PYDANTIC MODELS
# ═══════════════════════════════════════════════════════════════════════════════
class SignInRequest(BaseModel):
    username: str
    password: str

class SignUpRequest(BaseModel):
    username: str
    password: str

class UserProfileUpdate(BaseModel):
    name: str = None
    age: int = None
    last_period: str = None
    cycle_length: int = None
    period_length: int = None
    onboarded: bool = None

class ChatMessage(BaseModel):
    message: str

class UserResponse(BaseModel):
    id: str
    username: str
    name: str = None
    age: int = None
    last_period: str = None
    cycle_length: int = 28
    period_length: int = 5
    phase: str = "Unknown"
    onboarded: bool = False

# ═══════════════════════════════════════════════════════════════════════════════
# UTILITY FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════════════

def hash_password(password: str) -> str:
    """Hash password with SHA256"""
    return hashlib.sha256(password.encode()).hexdigest()

def create_access_token(user_id: str) -> str:
    """Create JWT access token"""
    payload = {
        "sub": user_id,
        "exp": datetime.utcnow() + timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    }
    token = jwt.encode(payload, SECRET_KEY, algorithm=ALGORITHM)
    return token

def verify_token(token: str) -> str:
    """Verify and decode JWT token, return user_id"""
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        user_id = payload.get("sub")
        if user_id is None:
            raise HTTPException(status_code=401, detail="Invalid token")
        return user_id
    except jwt.ExpiredSignatureError:
        raise HTTPException(status_code=401, detail="Token expired")
    except jwt.InvalidTokenError:
        raise HTTPException(status_code=401, detail="Invalid token")

def get_current_user(authorization: str = Header(None)) -> str:
    """Dependency to get current user from Bearer token"""
    if not authorization:
        raise HTTPException(status_code=401, detail="Missing authorization header")
    
    try:
        scheme, token = authorization.split()
        if scheme.lower() != "bearer":
            raise HTTPException(status_code=401, detail="Invalid authorization scheme")
        user_id = verify_token(token)
        return user_id
    except ValueError:
        raise HTTPException(status_code=401, detail="Invalid authorization header format")

def get_user_phase(user: dict) -> str:
    """Get current cycle phase for user"""
    try:
        if not user.get("last_period"):
            return "Unknown"
        phase_data = get_cycle_phase(
            date.fromisoformat(user["last_period"]),
            user.get("cycle_length", 28)
        )
        return phase_data.get("phase", "Unknown")
    except Exception as e:
        logger.warning(f"Error calculating phase: {e}")
        return "Unknown"

# ═══════════════════════════════════════════════════════════════════════════════
# HEALTH CHECK
# ═══════════════════════════════════════════════════════════════════════════════

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "timestamp": datetime.utcnow().isoformat(),
        "rag_ready": is_index_ready(),
        "groq_configured": settings.is_groq_configured()
    }

# ═══════════════════════════════════════════════════════════════════════════════
# AUTH ENDPOINTS
# ═══════════════════════════════════════════════════════════════════════════════

@app.post("/auth/signin")
async def signin(request: SignInRequest):
    """
    Sign in with username and password
    Returns JWT token and user data
    """
    username = request.username.strip()
    password = request.password.strip()
    
    if not username or not password:
        raise HTTPException(status_code=400, detail="Username and password required")
    
    # Check if user exists
    if not user_exists(username):
        raise HTTPException(status_code=401, detail="Invalid credentials")
    
    # Get user data
    user_data = get_user(username)
    if not user_data:
        raise HTTPException(status_code=401, detail="Invalid credentials")
    
    # Verify password
    pwd_hash = user_data.get("password_hash", "")
    if pwd_hash != hash_password(password):
        raise HTTPException(status_code=401, detail="Invalid credentials")
    
    # Create token
    token = create_access_token(username)
    phase = get_user_phase(user_data)
    
    logger.info(f"User {username} signed in")
    
    return {
        "access_token": token,
        "token_type": "bearer",
        "user": {
            "id": username,
            "username": username,
            "name": user_data.get("name"),
            "age": user_data.get("age"),
            "last_period": user_data.get("last_period"),
            "cycle_length": user_data.get("cycle_length", 28),
            "period_length": user_data.get("period_length", 5),
            "phase": phase,
            "onboarded": user_data.get("onboarded", False)
        }
    }

@app.post("/auth/signup")
async def signup(request: SignUpRequest):
    """
    Create new account
    Returns JWT token and user data
    """
    username = request.username.strip()
    password = request.password.strip()
    
    if not username or not password:
        raise HTTPException(status_code=400, detail="Username and password required")
    
    if len(username) < 3:
        raise HTTPException(status_code=400, detail="Username must be at least 3 characters")
    
    if len(password) < 6:
        raise HTTPException(status_code=400, detail="Password must be at least 6 characters")
    
    # Check if user already exists
    if user_exists(username):
        raise HTTPException(status_code=400, detail="Username already taken")
    
    # Create new user
    user_data = {
        "username": username,
        "password_hash": hash_password(password),
        "created_at": str(datetime.utcnow()),
        "onboarded": False
    }
    save_user(username, user_data)
    
    # Create token
    token = create_access_token(username)
    
    logger.info(f"New user created: {username}")
    
    return {
        "access_token": token,
        "token_type": "bearer",
        "user": {
            "id": username,
            "username": username,
            "name": None,
            "age": None,
            "last_period": None,
            "cycle_length": 28,
            "period_length": 5,
            "phase": "Unknown",
            "onboarded": False
        }
    }

@app.get("/auth/me")
async def get_current_user_info(user_id: str = Depends(get_current_user)):
    """
    Get current authenticated user info
    """
    user_data = get_user(user_id)
    if not user_data:
        raise HTTPException(status_code=404, detail="User not found")
    
    phase = get_user_phase(user_data)
    
    return {
        "id": user_id,
        "username": user_id,
        "name": user_data.get("name"),
        "age": user_data.get("age"),
        "last_period": user_data.get("last_period"),
        "cycle_length": user_data.get("cycle_length", 28),
        "period_length": user_data.get("period_length", 5),
        "phase": phase,
        "onboarded": user_data.get("onboarded", False)
    }

# ═══════════════════════════════════════════════════════════════════════════════
# USER PROFILE ENDPOINTS
# ═══════════════════════════════════════════════════════════════════════════════

@app.get("/user/profile")
async def get_user_profile(user_id: str = Depends(get_current_user)):
    """Get user profile"""
    user_data = get_user(user_id)
    if not user_data:
        raise HTTPException(status_code=404, detail="User not found")
    
    return {
        "id": user_id,
        "username": user_id,
        "name": user_data.get("name"),
        "age": user_data.get("age"),
        "last_period": user_data.get("last_period"),
        "cycle_length": user_data.get("cycle_length", 28),
        "period_length": user_data.get("period_length", 5),
        "onboarded": user_data.get("onboarded", False)
    }

@app.put("/user/profile")
async def update_user_profile(
    profile: UserProfileUpdate,
    user_id: str = Depends(get_current_user)
):
    """Update user profile"""
    user_data = get_user(user_id)
    if not user_data:
        raise HTTPException(status_code=404, detail="User not found")
    
    # Update only provided fields
    update_data = profile.dict(exclude_none=True)
    updated = {**user_data, **update_data}
    save_user(user_id, updated)
    
    logger.info(f"User {user_id} profile updated")
    
    return {
        "success": True,
        "message": "Profile updated"
    }

@app.get("/user/stats")
async def get_user_stats(user_id: str = Depends(get_current_user)):
    """Get cycle statistics"""
    user_data = get_user(user_id)
    if not user_data:
        raise HTTPException(status_code=404, detail="User not found")
    
    # Calculate cycle info
    try:
        if not user_data.get("last_period"):
            return {
                "cycle_day": 0,
                "days_until_period": 0,
                "energy_level": "—",
                "phase": "Unknown"
            }
        
        phase_data = get_cycle_phase(
            date.fromisoformat(user_data["last_period"]),
            user_data.get("cycle_length", 28)
        )
        
        return {
            "cycle_day": phase_data.get("cycle_day", 0),
            "days_until_period": phase_data.get("days_until_next_period", 0),
            "energy_level": phase_data.get("energy_level", "—"),
            "phase": phase_data.get("phase", "Unknown")
        }
    except Exception as e:
        logger.error(f"Error calculating stats: {e}")
        return {
            "cycle_day": 0,
            "days_until_period": 0,
            "energy_level": "—",
            "phase": "Unknown"
        }

# ═══════════════════════════════════════════════════════════════════════════════
# CHAT ENDPOINTS
# ═══════════════════════════════════════════════════════════════════════════════

@app.get("/messages")
async def get_messages(user_id: str = Depends(get_current_user)):
    """Get conversation history"""
    history = get_conversation_history(user_id, limit=100)
    return [
        {
            "role": msg["role"],
            "content": msg["content"]
        }
        for msg in history
    ]

@app.post("/chat")
async def chat(
    message_data: ChatMessage,
    user_id: str = Depends(get_current_user)
):
    """
    Process chat message through your existing pipeline:
    Input Guard → RAG → LLM → Output Guard → Hallucination Check
    """
    user_message = message_data.message.strip()
    
    if not user_message:
        raise HTTPException(status_code=400, detail="Message cannot be empty")
    
    # Get user data
    user_data = get_user(user_id)
    if not user_data:
        raise HTTPException(status_code=404, detail="User not found")
    
    try:
        # Get cycle phase
        phase_data = get_cycle_phase(
            date.fromisoformat(user_data.get("last_period", str(date.today()))),
            user_data.get("cycle_length", 28)
        )
    except Exception as e:
        logger.warning(f"Error getting phase: {e}")
        phase_data = {
            "phase": "Unknown",
            "cycle_day": 0,
            "days_until_next_period": 0,
            "energy_level": "—"
        }
    
    # Extract symptoms from message
    symptom_data = extract_symptoms(user_message)
    
    # Check for risks
    immediate_risks = check_immediate_risks(symptom_data.get("risk_flags", {}))
    pattern_risks = check_pattern_risks(get_symptom_history(user_id))
    
    # Log symptom data
    if symptom_data.get("symptoms") or symptom_data.get("risk_flags"):
        log_symptom(user_id, symptom_data, phase_data.get("phase", "Unknown"), user_message)
    
    # Get conversation history
    conversation_history = get_conversation_history(user_id, limit=20)
    
    # Process message through your chat engine
    try:
        result = process_message(
            user_message=user_message,
            phase_data=phase_data,
            user_id=user_id,
            conversation_history=conversation_history,
            immediate_risks=immediate_risks,
            pattern_risks=pattern_risks,
            api_key=settings.GROQ_API_KEY
        )
    except Exception as e:
        logger.error(f"Error processing message: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Error processing message: {str(e)[:100]}"
        )
    
    # Store messages in history
    append_message(user_id, "user", user_message, phase_data.get("phase", "Unknown"))
    append_message(user_id, "assistant", result["response"], phase_data.get("phase", "Unknown"))
    
    # Log evaluation
    try:
        log_eval(
            user_id=user_id,
            user_message=user_message,
            bot_response=result["response"],
            phase=phase_data.get("phase", "Unknown"),
            symptom_data=symptom_data,
            rag_confidence=result.get("confidence", {}).get("score", 0.0),
            guardrail_triggered=result.get("guardrail_hit", False)
        )
    except Exception as e:
        logger.warning(f"Error logging evaluation: {e}")
    
    logger.info(f"Message processed for user {user_id}")
    
    return {
        "response": result["response"],
        "confidence": result.get("confidence", {"level": "none", "label": "", "score": 0.0}),
        "citations": result.get("citations", ""),
        "guardrail_hit": result.get("guardrail_hit", False),
        "is_crisis": result.get("is_crisis", False)
    }

# ═══════════════════════════════════════════════════════════════════════════════
# EVALUATION & AUDIT ENDPOINTS
# ═══════════════════════════════════════════════════════════════════════════════

@app.get("/evaluation")
async def get_evaluation(user_id: str = Depends(get_current_user)):
    """Get evaluation metrics"""
    try:
        eval_data = get_eval_summary(user_id)
        if "message" in eval_data:
            return {"message": eval_data["message"]}
        return eval_data
    except Exception as e:
        logger.error(f"Error getting evaluation: {e}")
        return {"message": "No evaluation data available yet"}

@app.get("/audit")
async def get_audit_log(user_id: str = Depends(get_current_user)):
    """Get audit log"""
    try:
        audit_data = get_audit_summary()
        return audit_data.get("recent", [])
    except Exception as e:
        logger.error(f"Error getting audit: {e}")
        return []

# ═══════════════════════════════════════════════════════════════════════════════
# RUN SERVER
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import uvicorn
    
    # Check configuration
    is_valid, missing = settings.validate()
    if not is_valid:
        print(f"\n⚠️  Missing configuration: {', '.join(missing)}")
        print("Add these to your .env file before running.")
    
    print("\n" + "="*60)
    print("🌸 Rhythm Backend")
    print("="*60)
    print(f"API Docs:     http://localhost:8000/docs")
    print(f"Swagger UI:   http://localhost:8000/redoc")
    print(f"Health Check: http://localhost:8000/health")
    print(f"RAG Ready:    {is_index_ready()}")
    print("="*60 + "\n")
    
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        reload=True
    )
