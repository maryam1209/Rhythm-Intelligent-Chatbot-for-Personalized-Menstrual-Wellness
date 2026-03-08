🌸 Rhythm
Intelligent Menstrual Wellness Companion

Rhythm is an AI-powered conversational assistant designed to provide evidence-based information about menstrual health. It combines a modern React frontend with a FastAPI backend, using retrieval-augmented generation (RAG) to deliver accurate, personalized responses grounded in medical literature.

✨ Features
Cycle Tracking – Predicts current phase based on last period date and provides phase-specific guidance

Symptom Logging – Records and analyzes symptom patterns over time

Evidence-Based Responses – Grounded in a curated knowledge base of ~130,000 medical Q&A pairs

Multi-Layer Safety – Three guardrails ensure safe, appropriate conversations

Real-Time Chat – Low-latency responses with natural conversational tone

Privacy First – All user data encrypted at rest, no PII stored in vector index

🚀 Quick Start
Prerequisites
Python 3.11 or higher

Node.js 18 or higher

Groq API key (free at console.groq.com)

Installation
1. Clone the repository

bash
git clone https://github.com/yourusername/rhythm.git
cd rhythm
2. Set up the backend

bash
# Create and activate virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
pip install fastapi uvicorn groq python-dotenv

# Configure environment
cp .env.example .env
# Add your Groq API key to .env
3. Set up the frontend

bash
cd frontend
npm install
4. Build the knowledge base (one-time setup, ~15-30 minutes)

bash
cd ..
python pipeline/run_pipeline.py
5. Start the application

Terminal 1 – Backend:

bash
uvicorn main:app --reload --port 8000
Terminal 2 – Frontend:

bash
cd frontend
npm start
Visit http://localhost:3000 to start using Rhythm.

🛡️ Safety Architecture
Rhythm employs three layers of guardrails to ensure safe, responsible conversations:

Layer 1 – Input Validation

Crisis detection and immediate resource provision

Topic filtering to maintain focus on menstrual health

Medication query redirection to healthcare providers

Layer 2 – Output Sanitization

Automatic removal of medication names and dosages

Softening of definitive diagnostic language

Flagging of serious symptoms requiring medical attention

Layer 3 – Hallucination Prevention

Semantic similarity check against source material

Confidence scoring for all responses

Complete audit logging for accountability

📊 Data Sources
Rhythm's knowledge base is built from multiple reputable medical datasets:

Dataset	Source	Records
ChatDoctor-HealthCareMagic-100k	Hugging Face	110,929
MedQuad (NIH)	Hugging Face	16,212
Medical Meadow Health Advice	Hugging Face	2,193
MENST Menstrual Health	Hugging Face	1,840
PCOS Dataset	Harvard Dataverse	Clinical data
Total		~131,000
All data is cleaned, deduplicated, and indexed for efficient retrieval.

⚡ Performance
Response Time: 2–5 seconds average

Model: llama-3.1-8b-instant (optimized for low latency)

Retrieval: Top 3 most relevant passages from 138,809 indexed chunks

Context: Last 3 conversation turns for continuity

📚 API Reference
Endpoint	Method	Description
/api/auth/signup	POST	Create a new user account
/api/auth/login	POST	Authenticate and retrieve user data
/api/user/{id}/cycle-setup	POST	Save cycle information
/api/chat	POST	Send a message to the chatbot
/api/user/{id}/insights	GET	Retrieve cycle and symptom insights
/health	GET	API health check
🔒 Security & Privacy
All user data encrypted at rest using AES-256

No personally identifiable information stored in vector database

Full audit trail of all guardrail activations

Passwords hashed using SHA-256

CORS protection restricting API access to frontend origin

⚠️ Medical Disclaimer
Rhythm is an AI companion for informational purposes only. It does not provide medical advice, diagnosis, or treatment. Always consult a qualified healthcare provider for medical concerns.

If you are experiencing a medical emergency, call your local emergency services immediately.

