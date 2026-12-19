import os
import re
from src.memory import Memory
from src.tools import (
    get_order_details,
    check_delay_compensation,
    predict_refund_risk,
    search_policy,
)
from src.llm import MIN_SCORE, build_prompt, mock_llm

def _extract_order_id(text: str, memory: Memory) -> str | None:
    m = re.search(r"\bORD\d{6}\b", text.upper())
    if m:
        return m.group(0)
    bad = re.search(r"\bORD\d+\b", text.upper())
    if bad:
        return bad.group(0)
    if any(w in text.lower() for w in ("this order", "that order", "my order", "it", "delay", "compensation", "risk", "refund")):
        return memory.entities.get("order_id")
    return None

def run_agent(user_message: str, memory: Memory) -> dict:
    # 1. PERCEIVE
    history_ctx = memory.get_context(user_message)
    memory.add_turn("user", user_message)
    order_id = _extract_order_id(user_message, memory)
    msg_low = user_message.lower()

    trace = []
    tool_used = "none"
    tool_output = {}
    hits = []

    # 2. REASON & 3. ACT
    if any(k in msg_low for k in ("risk", "score", "high risk", "fraud", "flag")):
        tool_used = "predict_refund_risk"
        if not order_id:
            tool_output = {"error": "No order ID provided or found in conversation history."}
        else:
            tool_output = predict_refund_risk(order_id)
        trace.append({"step": "Act", "tool": tool_used, "input": order_id, "output": tool_output})

    elif any(k in msg_low for k in ("compensation", "late", "delay credit", "50 inr", "100 inr")):
        tool_used = "check_delay_compensation"
        if not order_id:
            tool_output = {"error": "No order ID provided or found in conversation history."}
        else:
            tool_output = check_delay_compensation(order_id)
        trace.append({"step": "Act", "tool": tool_used, "input": order_id, "output": tool_output})

    elif order_id and any(k in msg_low for k in ("status", "details", "check order", "lookup", "look up", "when did", "how late", "ord")):
        tool_used = "get_order_details"
        tool_output = get_order_details(order_id)
        trace.append({"step": "Act", "tool": tool_used, "input": order_id, "output": tool_output})

    else:
        tool_used = "search_policy"
        hits = search_policy(user_message)
        tool_output = {
            "top_hit": hits[0]["chunk_id"] if hits else None,
            "top_score": round(hits[0]["score"], 4) if hits else 0.0,
        }
        trace.append({"step": "Act", "tool": tool_used, "input": user_message, "output": tool_output})

    # 4. OBSERVE & RESPOND
    if tool_used == "search_policy":
        if not hits or hits[0]["score"] < MIN_SCORE:
            reply = "No policy found for this question."
        else:
            prompt = build_prompt(user_message, hits, history=history_ctx)
            reply = mock_llm(prompt)
    elif "error" in tool_output:
        reply = f"I could not complete that lookup: {tool_output['error']}"
    elif tool_used == "get_order_details":
        reply = (
            f"Order {tool_output['order_id']} ({tool_output['city']}, {tool_output['payment_mode']}) "
            f"had a promised ETA of {tool_output['promised_eta_min']} min and arrived in "
            f"{tool_output['actual_delivery_min']} min (delay: {tool_output['delay_min']} min, value: {tool_output['order_value_inr']} INR)."
        )
    elif tool_used == "check_delay_compensation":
        inr = tool_output["compensation_inr"]
        if inr > 0:
            reply = f"Order {tool_output['order_id']} was delayed by {tool_output['delay_min']} min, qualifying for a {inr} INR automatic wallet credit within 24 hours [P01]."
        else:
            reply = f"Order {tool_output['order_id']} had a delay of {tool_output['delay_min']} min (under the 30-minute threshold), so no late-delivery credit applies [P01]."
    elif tool_used == "predict_refund_risk":
        flag_txt = "HIGH RISK (route to human review per [P12])" if tool_output["is_high_risk"] else "LOW RISK"
        reply = f"Order {tool_output['order_id']} has a predicted refund probability of {tool_output['refund_probability']:.4f} -> {flag_txt}."

    memory.add_turn("assistant", reply)
    return {
        "reply": reply,
        "tool_used": tool_used,
        "tool_output": tool_output,
        "active_entities": dict(memory.entities),
        "trace": trace,
    }

def generate_agent_report():
    os.makedirs("docs", exist_ok=True)
    mem = Memory()
    scripted_turns = [
        "Hi, can you check order details for ORD000001?",
        "Does it qualify for late delivery compensation?",
        "What is the refund risk score for this order?",
        "How long do UPI refunds take once approved?",
        "What is the maximum order limit for Cash on Delivery?",
        "Now look up order ORD000010 please.",
        "Check delay compensation for it.",
        "Also check the refund risk for ORD000010.",
        "Within how many hours must a missing item be reported?",
        "What if a customer wants to cancel after the restaurant accepts?",
        "How many orders in 90 days are needed for Gold membership?",
        "Do you offer drone delivery to hill stations?",
    ]

    turn_rows = []
    for i, msg in enumerate(scripted_turns, 1):
        res = run_agent(msg, mem)
        turn_rows.append(
            f"| {i} | {msg} | `{res['tool_used']}` | `{res['active_entities'].get('order_id', '-')}` | {res['reply']} |"
        )

    single_scenarios = [
        ("Valid Order Lookup", "Check details for ORD000025"),
        ("Malformed Order ID Guardrail", "Check details for ORD12"),
        ("Non-Existent Order ID Guardrail", "Check details for ORD999999"),
        ("Delay Compensation Check", "Check compensation for ORD000005"),
        ("Refund Risk Prediction", "Predict refund risk for ORD000005"),
        ("Policy Query (Food Quality)", "Within what time must spoiled food be reported?"),
        ("Policy Query (Failed Payment)", "Money deducted but order failed, how long for reversal?"),
        ("Out-of-Scope Abstention", "What is the price of gold in Mumbai today?"),
    ]

    scenario_rows = []
    for label, msg in single_scenarios:
        res = run_agent(msg, Memory())
        scenario_rows.append(f"| {label} | {msg} | `{res['tool_used']}` | {res['reply']} |")

    report_md = f"""# Care Copilot Agent & Memory Evaluation Report

## 1. Architecture & Memory Design
- **Control Loop:** `Perceive -> Reason -> Act -> Observe`
- **Token Budget (`MAX_CONTEXT_TOKENS`):** `{mem.max_tokens}` tokens per prompt context window
- **Hybrid Memory Recall:** Retains the 2 most recent turns verbatim for immediate pronoun resolution (`"this order"`, `"it"`) and fills remaining token budget via cosine-similarity retrieval over earlier turns, alongside explicit entity tracking (`order_id`).

## 2. 12-Turn Scripted Multi-Turn Session

| Turn | User Message | Tool Selected | Tracked `order_id` | Agent Response |
| :--- | :--- | :--- | :--- | :--- |
""" + "\n".join(turn_rows) + """

## 3. 8 Single-Message Functional & Guardrail Scenarios

| Scenario | User Message | Tool Selected | Agent Response |
| :--- | :--- | :--- | :--- |
""" + "\n".join(scenario_rows) + "\n"

    with open("docs/agent_report.md", "w", encoding="utf-8") as f:
        f.write(report_md)
    print("Generated docs/agent_report.md successfully.")

if __name__ == "__main__":
    generate_agent_report()
