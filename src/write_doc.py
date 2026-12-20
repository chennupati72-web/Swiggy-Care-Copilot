import os

SYSTEM_PROMPT = """You are the Swiggy Care Copilot, an AI support assistant for customer care operations.

Available Tools:
1. `get_order_details(order_id)` - Fetch order metadata, timestamps, payment mode, and delivery delay.
2. `check_delay_compensation(order_id)` - Calculate automatic late-delivery wallet credit under Policy P01.
3. `predict_refund_risk(order_id)` - Score an order's refund dispute risk using the v2 ML model.
4. `search_policy(query)` - Retrieve relevant sections from the Care Policy Handbook.

Rules:
- Never invent order details, compensation amounts, or policy rules.
- Always check the order ID format (`ORD` + 6 digits) before looking up an order.
- Cite policy IDs in square brackets (e.g., `[P01]`, `[P02]`) whenever referencing policy terms.
- Flag high-risk orders for human review per Policy P12 rather than auto-rejecting.
"""

README_TEXT = """# Swiggy Care Copilot

An end-to-end AI customer care operations system combining tabular refund-risk prediction, customer segmentation, NLP support-ticket triage, grounded policy RAG, a stateful tool-calling agent, and a FastAPI service.

## Repository Structure

```text
swiggy-care-copilot/
├── README.md
├── requirements.txt
├── app.py
├── data/
│   ├── raw/                  # Synthetic orders, tickets, and policies
│   └── processed/            # Cleaned datasets, segments, and policy vector store
├── src/                      # Modular ML, NLP, RAG, and Agent pipelines
├── models/                   # Serialized .pkl / .pt artifacts and model_registry.md
├── prompts/
│   └── system_prompt.md
└── docs/                     # Audit, EDA, Modelling, Text, RAG, Agent, and API reports
```

## Quickstart & Reproduction

```bash
pip install -r requirements.txt
python src/generate_data.py
python -m src.eda
python -m src.train
python -m src.train_text
python -m src.eval_rag
python -m src.agent
python -m src.test_api
python -m uvicorn app:app --reload
```

## Project Components & Reports

- **Part A — Data Audit & Exploratory Analysis:** `src/data.py`, `src/features.py`, `src/eda.py`  
  - Reports: [`docs/data_audit.md`](docs/data_audit.md), [`docs/eda_findings.md`](docs/eda_findings.md)
- **Part B — Customer Segmentation & Refund Risk Modelling:** `src/segments.py`, `src/train.py`, `src/predict.py`  
  - Reports: [`docs/modelling_report.md`](docs/modelling_report.md), [`models/model_registry.md`](models/model_registry.md)
- **Part C — Support Ticket Classification (TF-IDF & PyTorch MLP):** `src/text.py`, `src/train_text.py`  
  - Report: [`docs/text_report.md`](docs/text_report.md)
- **Part D — Grounded Policy Retrieval-Augmented Generation (RAG):** `src/rag.py`, `src/llm.py`, `src/eval_rag.py`  
  - Report: [`docs/rag_report.md`](docs/rag_report.md)
- **Part E — Tool-Calling Agent & Token-Budgeted Memory:** `src/memory.py`, `src/tools.py`, `src/agent.py`  
  - Report: [`docs/agent_report.md`](docs/agent_report.md)
- **Part F — FastAPI Service & Latency Benchmarks:** `app.py`, `src/test_api.py`  
  - Report: [`docs/api_log.md`](docs/api_log.md)
"""

def main():
    os.makedirs("prompts", exist_ok=True)
    with open("prompts/system_prompt.md", "w", encoding="utf-8") as f:
        f.write(SYSTEM_PROMPT.strip() + "\n")
    with open("README.md", "w", encoding="utf-8") as f:
        f.write(README_TEXT.strip() + "\n")
    print("Generated prompts/system_prompt.md and README.md successfully.")

if __name__ == "__main__":
    main()
