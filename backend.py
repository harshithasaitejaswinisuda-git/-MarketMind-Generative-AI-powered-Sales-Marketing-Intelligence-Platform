
import os
import requests
from pathlib import Path
from dotenv import load_dotenv

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# Load API keys from the project root
BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env.local")
load_dotenv(BASE_DIR / ".env", override=False)

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

app = FastAPI(
    title="MarketMind API",
    description="Backend API for MarketMind Sales and Marketing Intelligence",
    version="1.0.0"
)

# ================= CORS CONFIGURATION =================

ALLOWED_ORIGINS = [
    "http://localhost:3002",
    "http://127.0.0.1:3002",
    "http://localhost:3000",
    "http://127.0.0.1:3000",
    "http://localhost:5173",
    "http://127.0.0.1:5173",
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ================= REQUEST MODELS =================

class Prompt(BaseModel):
    text: str = ""
    topic: str = ""
    name: str = ""
    audience: str = ""
    goals: str = ""
    product: str = ""
    persona: str = ""
    lead_data: str = ""
    message: str = ""
    history: list = []


# ================= GROQ AI SERVICE =================

def call_groq(prompt: str) -> str:

    if not GROQ_API_KEY:
        raise HTTPException(
            status_code=500,
            detail="Groq API key is missing. Check GROQ_API_KEY in .env.local."
        )

    url = "https://api.groq.com/openai/v1/chat/completions"

    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json"
    }

    body = {
        "model": "openai/gpt-oss-120b",
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are MarketMind, an expert sales, marketing "
                    "and business intelligence consultant. "
                    "Give practical, clear and actionable answers."
                )
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        "temperature": 0.7,
        "max_tokens": 2000
    }

    try:
        response = requests.post(
            url,
            headers=headers,
            json=body,
            timeout=60
        )

        if response.status_code != 200:
            raise HTTPException(
                status_code=502,
                detail=f"Groq API error ({response.status_code}): {response.text[:1000]}"
            )

        data = response.json()

        return data["choices"][0]["message"]["content"]

    except requests.exceptions.Timeout:
        raise HTTPException(
            status_code=504,
            detail="The AI service took too long to respond. Please try again."
        )

    except requests.exceptions.RequestException as error:
        raise HTTPException(
            status_code=502,
            detail=f"Could not connect to Groq: {str(error)}"
        )

    except (KeyError, IndexError):
        raise HTTPException(
            status_code=502,
            detail="The AI service returned an unexpected response."
        )


# ================= HEALTH CHECK =================

@app.get("/")
def home():
    return {"message": "MarketMind backend is running."}


@app.get("/api/health")
def health():
    return {
        "status": "running",
        "groqConfigured": bool(GROQ_API_KEY),
        "provider": "Groq"
    }


# ================= QUICK INSIGHT =================

@app.post("/api/quick-insight")
def quick_insight(p: Prompt):

    topic = p.topic or p.text

    if not topic.strip():
        raise HTTPException(400, "Please provide a topic.")

    prompt = f"""
    Provide a concise business and marketing insight about:

    {topic}

    Give:
    1. Three practical recommendations.
    2. Why they matter.
    3. One measurable action the business can take.
    """

    result = call_groq(prompt)

    return {
        "insight": result,
        "result": result
    }


# ================= CAMPAIGN GENERATION =================

@app.post("/api/campaign")
def generate_campaign(p: Prompt):

    campaign_name = p.name or p.text
    audience = p.audience or "General customers"
    goals = p.goals or "Increase sales and engagement"

    if not campaign_name.strip():
        raise HTTPException(400, "Please provide a campaign name.")

    prompt = f"""
    Create a professional marketing campaign.

    Campaign: {campaign_name}
    Target audience: {audience}
    Goals: {goals}

    Include:
    1. Campaign title.
    2. Campaign objective.
    3. Target audience.
    4. Main marketing message.
    5. Campaign content.
    6. Recommended marketing channels.
    7. Timeline.
    8. Success metrics.
    """

    result = call_groq(prompt)

    return {
        "result": result,
        "campaign": result
    }


# ================= SALES PITCH =================

@app.post("/api/sales-pitch")
def sales_pitch(p: Prompt):

    product = p.product or p.text
    persona = p.persona or "Potential customer"

    if not product.strip():
        raise HTTPException(400, "Please provide a product or service.")

    prompt = f"""
    Create a persuasive and professional sales pitch.

    Product or service: {product}
    Target buyer: {persona}

    Include:
    1. Attention-grabbing opening.
    2. Customer pain points.
    3. Product benefits.
    4. Unique value proposition.
    5. Persuasive pitch.
    6. Strong call to action.
    """

    result = call_groq(prompt)

    return {
        "result": result,
        "pitch": result
    }


# ================= MARKET ANALYSIS =================

@app.post("/api/market-analysis")
def market_analysis(p: Prompt):

    topic = p.topic or p.text

    if not topic.strip():
        raise HTTPException(400, "Please provide a market topic.")

    prompt = f"""
    Prepare a detailed market analysis for:

    {topic}

    Structure your response using:

    1. Market overview.
    2. Current industry trends.
    3. Customer behaviour.
    4. Target market opportunities.
    5. Competitor landscape.
    6. Potential challenges and risks.
    7. Marketing strategies.
    8. Business recommendations.

    Clearly distinguish general analysis from verified market statistics.
    Do not invent statistics or claim to have performed live web research.
    """

    result = call_groq(prompt)

    return {
        "analysis": result,
        "result": result,
        "summary": result,
        "sources": []
    }


# ================= LEAD SCORING =================

@app.post("/api/lead-score")
def lead_score(p: Prompt):

    lead_data = p.lead_data or p.text

    if not lead_data.strip():
        raise HTTPException(400, "Please provide lead information.")

    prompt = f"""
    Analyse and score the following sales leads:

    {lead_data}

    Score each lead from 0 to 100.

    Return a JSON array. Each object must contain:
    - name
    - company
    - status (Hot, Warm, or Cold)
    - score
    - reasoning

    Return only valid JSON without Markdown code fences.
    """

    result = call_groq(prompt)

    import json

    try:
        parsed_result = json.loads(result)
    except json.JSONDecodeError:
        raise HTTPException(
            status_code=502,
            detail="The AI returned an invalid lead scoring response. Please try again."
        )

    return {
        "score": parsed_result,
        "leads": parsed_result,
        "result": parsed_result
    }


# ================= BUSINESS INSIGHTS =================

@app.post("/api/business-insights")
def business_insights(p: Prompt):

    topic = p.topic or p.text

    if not topic.strip():
        raise HTTPException(400, "Please provide business information.")

    prompt = f"""
    Analyse the following business situation:

    {topic}

    Provide:
    1. Important business observations.
    2. Sales improvement opportunities.
    3. Customer retention strategies.
    4. Revenue growth recommendations.
    5. Possible risks.
    6. Action plan with measurable goals.
    """

    result = call_groq(prompt)

    return {
        "insights": result,
        "result": result
    }


# ================= AI CHATBOT =================

@app.post("/api/chat")
def chat(p: Prompt):

    message = p.message or p.text

    if not message.strip():
        raise HTTPException(400, "Please enter a message.")

    prompt = f"""
    You are MarketMind AI, a helpful sales and marketing assistant.

    Previous conversation:
    {p.history}

    User question:
    {message}

    Answer clearly and provide practical business recommendations.
    """

    result = call_groq(prompt)

    return {
        "response": result,
        "reply": result,
        "result": result
    }


