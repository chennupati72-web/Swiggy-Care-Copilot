# Swiggy Care Copilot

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
