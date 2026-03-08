"""
config.py - Configuration management for RHYTHM
Loads settings from .env file and provides them to the application
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from .env file
env_path = Path(".") / ".env"
load_dotenv(dotenv_path=env_path)

class Settings:
    """Application settings loaded from environment variables"""
    
    # API Keys
    GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
    
    # Application Settings
    APP_NAME = os.getenv("APP_NAME", "RHYTHM")
    DEBUG = os.getenv("DEBUG", "False").lower() == "true"
    PORT = int(os.getenv("PORT", 8501))
    LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
    
    # Model Configurations
    GROQ_MODEL = os.getenv("GROQ_MODEL", "llama3-70b-8192")
    EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    TEMPERATURE = float(os.getenv("TEMPERATURE", 0.72))
    MAX_TOKENS = int(os.getenv("MAX_TOKENS", 600))
    
    # Data Directories
    DATA_DIR = Path(os.getenv("DATA_DIR", "./data"))
    RAW_DATA_DIR = Path(os.getenv("RAW_DATA_DIR", "./data/raw"))
    PROCESSED_DATA_DIR = Path(os.getenv("PROCESSED_DATA_DIR", "./data/processed"))
    EMBEDDINGS_DIR = Path(os.getenv("EMBEDDINGS_DIR", "./data/embeddings"))
    FAISS_INDEX_PATH = Path(os.getenv("FAISS_INDEX_PATH", "./data/faiss_index"))
    AUDIT_LOG_DIR = Path(os.getenv("AUDIT_LOG_DIR", "./data/audit"))
    USER_DATA_DIR = Path(os.getenv("USER_DATA_DIR", "./data/users"))
    CONVERSATIONS_DIR = Path(os.getenv("CONVERSATIONS_DIR", "./data/conversations"))
    SYMPTOMS_DIR = Path(os.getenv("SYMPTOMS_DIR", "./data/symptoms"))
    CACHE_DIR = Path(os.getenv("CACHE_DIR", "./cache"))
    LOGS_DIR = Path(os.getenv("LOGS_DIR", "./logs"))
    
    # RAG Settings
    RAG_TOP_K = int(os.getenv("RAG_TOP_K", 5))
    RAG_MIN_SCORE = float(os.getenv("RAG_MIN_SCORE", 0.25))
    RAG_CONFIDENCE_HIGH = float(os.getenv("RAG_CONFIDENCE_HIGH", 0.7))
    RAG_CONFIDENCE_MEDIUM = float(os.getenv("RAG_CONFIDENCE_MEDIUM", 0.4))
    
    # Rate Limiting
    MAX_REQUESTS_PER_MINUTE = int(os.getenv("MAX_REQUESTS_PER_MINUTE", 60))
    MAX_CONVERSATION_HISTORY = int(os.getenv("MAX_CONVERSATION_HISTORY", 50))
    
    # Guardrails
    ENABLE_INPUT_GUARD = os.getenv("ENABLE_INPUT_GUARD", "true").lower() == "true"
    ENABLE_OUTPUT_GUARD = os.getenv("ENABLE_OUTPUT_GUARD", "true").lower() == "true"
    ENABLE_HALLUCINATION_CHECK = os.getenv("ENABLE_HALLUCINATION_CHECK", "true").lower() == "true"
    ENABLE_PROFANITY_FILTER = os.getenv("ENABLE_PROFANITY_FILTER", "true").lower() == "true"
    ENABLE_CRISIS_DETECTION = os.getenv("ENABLE_CRISIS_DETECTION", "true").lower() == "true"
    
    # Medical Disclaimer
    DISCLAIMER_TEXT = os.getenv("DISCLAIMER_TEXT", 
        "This information is for educational purposes only and is not a substitute for professional medical advice. Always consult a healthcare provider for medical concerns.")
    
    # Crisis Resources
    CRISIS_HOTLINE_US = os.getenv("CRISIS_HOTLINE_US", "988 Suicide & Crisis Lifeline: Call or text 988")
    CRISIS_HOTLINE_UK = os.getenv("CRISIS_HOTLINE_UK", "111 (NHS) or call 999 in emergencies")
    CRISIS_TEXT_LINE = os.getenv("CRISIS_TEXT_LINE", "Text HOME to 741741 from anywhere in the US, anytime")
    
    # Feature Flags
    ENABLE_CYCLE_TRACKING = os.getenv("ENABLE_CYCLE_TRACKING", "true").lower() == "true"
    ENABLE_SYMPTOM_ANALYSIS = os.getenv("ENABLE_SYMPTOM_ANALYSIS", "true").lower() == "true"
    ENABLE_PATTERN_DETECTION = os.getenv("ENABLE_PATTERN_DETECTION", "true").lower() == "true"
    ENABLE_CITATIONS = os.getenv("ENABLE_CITATIONS", "true").lower() == "true"
    
    def __init__(self):
        """Create necessary directories on initialization"""
        self._create_directories()
    
    def _create_directories(self):
        """Create all required directories if they don't exist"""
        directories = [
            self.DATA_DIR,
            self.RAW_DATA_DIR,
            self.PROCESSED_DATA_DIR,
            self.EMBEDDINGS_DIR,
            self.AUDIT_LOG_DIR,
            self.USER_DATA_DIR,
            self.CONVERSATIONS_DIR,
            self.SYMPTOMS_DIR,
            self.CACHE_DIR,
            self.LOGS_DIR,
        ]
        
        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)
    
    def is_groq_configured(self) -> bool:
        """Check if Groq API key is configured"""
        return bool(self.GROQ_API_KEY) and self.GROQ_API_KEY != "your_groq_api_key_here"
    
    def validate(self) -> tuple[bool, list[str]]:
        """
        Validate required configuration
        Returns: (is_valid, list_of_missing_keys)
        """
        missing = []
        
        if not self.is_groq_configured():
            missing.append("GROQ_API_KEY")
        
        return len(missing) == 0, missing


# Create a global settings instance
settings = Settings()

# For backwards compatibility, also expose individual variables
GROQ_API_KEY = settings.GROQ_API_KEY
GROQ_MODEL = settings.GROQ_MODEL
EMBEDDING_MODEL = settings.EMBEDDING_MODEL
TEMPERATURE = settings.TEMPERATURE
MAX_TOKENS = settings.MAX_TOKENS