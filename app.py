from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from src.predict import predict_one, RISK_THRESHOLD
from src.text import classify_ticket
from src.memory import Memory
from src.agent import run_agent

app = FastAPI(title="Swiggy Care Copilot")
SESSIONS: dict[str, Memory] = {}

class OrderInput(BaseModel):
    order_id: str
    customer_id: str
    order_date: str
    order_hour: int = Field(ge=0, le=23)
    city: str
    city_tier: str
    cuisine_category: str
    membership_level: str
    payment_mode: str
    weather: str
    items_count: int = Field(ge=1)
    order_value_inr: float = Field(gt=0)
    delivery_distance_km: float = Field(gt=0)
    promised_eta_min: int = Field(gt=0)
    actual_delivery_min: int = Field(gt=0)
    restaurant_rating: float = Field(ge=1.0, le=5.0)
    customer_age: float = Field(ge=18)
    customer_tenure_days: int = Field(ge=0)
    orders_last_90d: int = Field(ge=0)
    avg_order_value_inr: float = Field(gt=0)
    is_high_value_order: bool = False

class TicketInput(BaseModel):
    ticket_text: str = Field(min_length=1)

class AskInput(BaseModel):
    message: str = Field(min_length=1)
    session_id: str = Field(min_length=1)

@app.get("/health")
def health():
    return {"status": "ok", "model_version": "v2"}

@app.post("/predict-risk")
def api_predict_risk(payload: OrderInput):
    prob = predict_one(payload.model_dump())
    return {
        "order_id": payload.order_id,
        "refund_probability": round(prob, 4),
        "risk_threshold": RISK_THRESHOLD,
        "high_risk": bool(prob >= RISK_THRESHOLD),
    }

@app.post("/triage")
def api_triage(payload: TicketInput):
    if not payload.ticket_text.strip():
        raise HTTPException(status_code=422, detail="Ticket text cannot be empty.")
    category, confidence = classify_ticket(payload.ticket_text)
    return {"category": category, "confidence": round(confidence, 4)}

@app.post("/ask")
def api_ask(payload: AskInput):
    if payload.session_id not in SESSIONS:
        SESSIONS[payload.session_id] = Memory()
    result = run_agent(payload.message, SESSIONS[payload.session_id])
    return result
