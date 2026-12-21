import csv
import os
from src.memory import Memory
# Update 'src.agent' below if your run_agent function is in a different filename inside src/
from src.agent import run_agent

# List of single messages to evaluate (each runs in a completely fresh Memory() session)
MESSAGES = [
    "ORD000266 was delivered late,what do I get?",
    "Order ORD000047 arrived late",
    "ORD000009 reached after along wait",
    "ORD000001 was a bit late",
    "ORD000002 was fine,just checking the status",
    "ORD999999 nevere reached me",
    "where is ORD00026",
    "How long does a card refund take?"

]


def run_fresh_session(user_message: str) -> dict:
    """
    Runs a single user message with a brand-new Memory() instance
    and extracts tool called, delay_min, and compensation_inr.
    """
    fresh_memory = Memory()
    res = run_agent(user_message, fresh_memory)

    tool_called = res.get("tool_used", "none")
    tool_output = res.get("tool_output", {})

    # Extract delay_min and compensation_inr directly from your tool_output dictionary
    delay_min = tool_output.get("delay_min", "N/A") if isinstance(tool_output, dict) else "N/A"
    compensation_inr = tool_output.get("compensation_inr", "N/A") if isinstance(tool_output, dict) else "N/A"

    return {
        "tool_called": tool_called,
        "delay_min": delay_min,
        "compensation_inr": compensation_inr,
        "reply": res.get("reply", ""),
    }


def generate_report():
    os.makedirs("docs", exist_ok=True)
    report_rows = []

    for idx, msg in enumerate(MESSAGES, start=1):
        scenario_id = f"SC_{idx:02d}"
        result = run_fresh_session(msg)

        report_rows.append({
            "Scenario ID": scenario_id,
            "User Message": msg,
            "Tools Called": result["tool_called"],
            "Delay (Mins)": result["delay_min"],
            "Compensation (INR)": result["compensation_inr"],
            "Agent Reply": result["reply"],
        })

    # 1. Save CSV report
    csv_path = "docs/single_message_eval_report.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=report_rows[0].keys())
        writer.writeheader()
        writer.writerows(report_rows)

    # 2. Save Markdown report
    md_lines = [
        "# Single-Message Fresh-Session Scenario Evaluation Report\n",
        "| Scenario ID | User Message | Tools Called | Delay (Mins) | Compensation (INR) | Agent Reply |",
        "| :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    for r in report_rows:
        md_lines.append(
            f"| {r['Scenario ID']} | {r['User Message']} | `{r['Tools Called']}` | {r['Delay (Mins)']} | {r['Compensation (INR)']} | {r['Agent Reply']} |"
        )

    md_path = "docs/single_message_eval_report.md"
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")

    # 3. Print Markdown table to terminal
    print("\n".join(md_lines))
    print(f"\nSaved reports to:\n - {csv_path}\n - {md_path}")


if __name__ == "__main__":
    generate_report()
