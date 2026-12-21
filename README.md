# Swiggy Care Copilot

An intelligent, policy-grounded customer support agent built to handle order lookups, late-delivery compensation checks, refund risk scoring, and Swiggy policy inquiries using a **Perceive → Reason → Act → Observe** control loop with hybrid conversational memory.

---

## Project Structure

```text
Swiggy Care Copilot/
├── data/                     # Datasets, order records, and policy knowledge chunks
├── models/                   # Trained refund risk prediction model artifacts
├── src/
│   ├── agent.py              # Core Perceive-Reason-Act-Observe agent loop
│   ├── tools.py              # Order lookup, compensation, risk prediction & policy search tools
│   ├── memory.py             # Token-budgeted hybrid memory (recent turns + semantic retrieval)
│   ├── llm.py                # Prompt builder and response synthesis
│   └── agent_single_message_eval.py  # Fresh-session single-message evaluation harness
├── docs/
│   ├── agent_report.md               # Multi-turn & single-message evaluation report
│   ├── single_message_eval_report.md # Fresh-session scenario benchmark table
│   └── single_message_eval_report.csv
├── system-prompt.md          # Agent system instructions, tool routing & guardrails
└── README.md                 # Project overview, setup, and usage guide
```

---

## Core Capabilities & Tools

| Tool Name | Purpose | Key Inputs / Outputs |
| :--- | :--- | :--- |
| `get_order_details` | Fetches order metadata, city, payment mode, promised ETA, and actual delivery time. | Input: `order_id` (`ORDXXXXXX`) → Output: `delay_min`, `order_value_inr`, status details |
| `check_delay_compensation` | Evaluates whether an order breaches the 30-minute delay threshold under Policy `[P01]`. | Input: `order_id` → Output: `delay_min`, `compensation_inr` |
| `predict_refund_risk` | Scores refund probability and flags high-risk requests for human review per `[P12]`. | Input: `order_id` → Output: `refund_probability`, `is_high_risk` |
| `search_policy` | Retrieves relevant policy chunks via similarity search with a minimum confidence cutoff (`MIN_SCORE`). | Input: `user_message` → Output: `top_hit`, `top_score` |

---

## Setup & Execution

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run Multi-Turn & Functional Agent Report
Generates `docs/agent_report.md` covering a 12-turn scripted conversation and 8 single-turn guardrail tests:
```bash
python -m src.agent
```

### 3. Run Fresh-Session Single-Message Evaluation
Runs each test prompt in an isolated `Memory()` session and exports `docs/single_message_eval_report.md` and `.csv`:
```bash
python -m src.agent_single_message_eval
```
