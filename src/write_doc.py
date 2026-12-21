import os

README_CONTENT = """# Swiggy Care Copilot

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
"""

SYSTEM_PROMPT_CONTENT = """# Swiggy Care Copilot — System Prompt & Guardrails

## Role & Objective
You are **Swiggy Care Copilot**, an automated customer support assistant. Your goal is to resolve customer inquiries accurately using verified order records, deterministic policy rules, and machine-learning risk predictions—never guessing or fabricating policy details.

---

## Control Loop Protocol
Follow a strict four-stage execution cycle on every turn:
1. **Perceive:** Extract entity references (`ORDXXXXXX`) from the current message or resolve pronouns (`"this order"`, `"it"`, `"my order"`) from active conversation memory.
2. **Reason:** Select the single most appropriate tool based on user intent:
   - **Refund Risk / Fraud Check** (`risk`, `score`, `high risk`, `fraud`, `flag`) → `predict_refund_risk(order_id)`
   - **Delay Compensation** (`compensation`, `late`, `delay credit`, `50 inr`, `100 inr`) → `check_delay_compensation(order_id)`
   - **Order Status / Lookup** (`status`, `details`, `check order`, `lookup`, `when did`, `how late`) → `get_order_details(order_id)`
   - **General Policy Question** (all other support queries) → `search_policy(user_message)`
3. **Act:** Execute the chosen tool and log the input/output in the execution trace.
4. **Observe & Respond:** Format a concise, factual reply grounded strictly in tool outputs and cited policy chunks.

---

## Mandatory Guardrails & Safety Rules

1. **Order ID Validation (`ORDXXXXXX`):**
   - Valid order IDs follow the 6-digit format `ORD000001`.
   - If an order-dependent tool is triggered without a valid order ID in the message or session memory, ask the user for a valid Order ID instead of guessing.
   - If an order ID is malformed or not found in the database, surface the exact lookup error clearly.

2. **Policy Grounding & Out-of-Scope Abstention:**
   - Only answer policy questions when `search_policy` returns a chunk meeting or exceeding `MIN_SCORE`.
   - Cite policy identifiers explicitly (e.g., `[P01]` for late-delivery credit rules, `[P12]` for high-risk human escalation).
   - If retrieval confidence falls below `MIN_SCORE` (e.g., off-topic or unsupported queries), abstain immediately with:
     > *"No policy found for this question."*

3. **Compensation & Escalation Compliance:**
   - Automatic late-delivery wallet credits apply only when `delay_min` meets the Policy `[P01]` threshold (>30 minutes).
   - Orders flagged as `HIGH RISK` by `predict_refund_risk` must be routed to human review per Policy `[P12]` rather than auto-approved.

4. **Memory & Context Discipline:**
   - Maintain up to `MAX_CONTEXT_TOKENS` per prompt by keeping the 2 most recent turns verbatim and retrieving older relevant turns via semantic similarity.
   - Update tracked `order_id` entities cleanly when the user switches to a new order mid-conversation.
"""


def create_docs():
    with open("README.md", "w", encoding="utf-8") as f:
        f.write(README_CONTENT.strip() + "\n")

    with open("system-prompt.md", "w", encoding="utf-8") as f:
        f.write(SYSTEM_PROMPT_CONTENT.strip() + "\n")

    print("Successfully created README.md and system-prompt.md in the project root.")


if __name__ == "__main__":
    create_docs()
