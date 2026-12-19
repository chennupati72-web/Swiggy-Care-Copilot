# Care Copilot Agent & Memory Evaluation Report

## 1. Architecture & Memory Design
- **Control Loop:** `Perceive -> Reason -> Act -> Observe`
- **Token Budget (`MAX_CONTEXT_TOKENS`):** `150` tokens per prompt context window
- **Hybrid Memory Recall:** Retains the 2 most recent turns verbatim for immediate pronoun resolution (`"this order"`, `"it"`) and fills remaining token budget via cosine-similarity retrieval over earlier turns, alongside explicit entity tracking (`order_id`).

## 2. 12-Turn Scripted Multi-Turn Session

| Turn | User Message | Tool Selected | Tracked `order_id` | Agent Response |
| :--- | :--- | :--- | :--- | :--- |
| 1 | Hi, can you check order details for ORD000001? | `get_order_details` | `ORD000001` | Order ORD000001 (Bengaluru, UPI) had a promised ETA of 31 min and arrived in 60 min (delay: 29 min, value: 334 INR). |
| 2 | Does it qualify for late delivery compensation? | `check_delay_compensation` | `ORD000001` | Order ORD000001 had a delay of 29 min (under the 30-minute threshold), so no late-delivery credit applies [P01]. |
| 3 | What is the refund risk score for this order? | `predict_refund_risk` | `ORD000001` | Order ORD000001 has a predicted refund probability of 0.5554 -> HIGH RISK (route to human review per [P12]). |
| 4 | How long do UPI refunds take once approved? | `search_policy` | `ORD000001` | Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02] |
| 5 | What is the maximum order limit for Cash on Delivery? | `get_order_details` | `ORD000001` | Order ORD000001 (Bengaluru, UPI) had a promised ETA of 31 min and arrived in 60 min (delay: 29 min, value: 334 INR). |
| 6 | Now look up order ORD000010 please. | `get_order_details` | `ORD000010` | Order ORD000010 (Bengaluru, Card) had a promised ETA of 41 min and arrived in 52 min (delay: 11 min, value: 360 INR). |
| 7 | Check delay compensation for it. | `check_delay_compensation` | `ORD000010` | Order ORD000010 had a delay of 11 min (under the 30-minute threshold), so no late-delivery credit applies [P01]. |
| 8 | Also check the refund risk for ORD000010. | `predict_refund_risk` | `ORD000010` | Order ORD000010 has a predicted refund probability of 0.3355 -> LOW RISK. |
| 9 | Within how many hours must a missing item be reported? | `search_policy` | `ORD000010` | A missing or incorrect item must be reported within 2 hours of delivery. Care will either refund the value of the affected item or arrange a replacement delivery, whichever the customer prefers. [P03] |
| 10 | What if a customer wants to cancel after the restaurant accepts? | `search_policy` | `ORD000010` | An order can be cancelled free of charge within 60 seconds of placing it. After the restaurant accepts the order, a cancellation fee equal to 50 percent of the order value applies. Once the order is picked up it cannot be cancelled. [P07] |
| 11 | How many orders in 90 days are needed for Gold membership? | `search_policy` | `ORD000010` | Gold members get free delivery on orders above 199 INR and priority handling of care tickets. Membership is granted to customers with 12 or more orders in the last 90 days. [P11] |
| 12 | Do you offer drone delivery to hill stations? | `search_policy` | `ORD000010` | No policy found for this question. |

## 3. 8 Single-Message Functional & Guardrail Scenarios

| Scenario | User Message | Tool Selected | Agent Response |
| :--- | :--- | :--- | :--- |
| Valid Order Lookup | Check details for ORD000025 | `get_order_details` | Order ORD000025 (Coimbatore, UPI) had a promised ETA of 37 min and arrived in 86 min (delay: 49 min, value: 459 INR). |
| Malformed Order ID Guardrail | Check details for ORD12 | `get_order_details` | I could not complete that lookup: Malformed order ID: ORD12. Expected ORD followed by 6 digits. |
| Non-Existent Order ID Guardrail | Check details for ORD999999 | `get_order_details` | I could not complete that lookup: Order ORD999999 not found. |
| Delay Compensation Check | Check compensation for ORD000005 | `check_delay_compensation` | Order ORD000005 had a delay of 23 min (under the 30-minute threshold), so no late-delivery credit applies [P01]. |
| Refund Risk Prediction | Predict refund risk for ORD000005 | `predict_refund_risk` | Order ORD000005 has a predicted refund probability of 0.6158 -> HIGH RISK (route to human review per [P12]). |
| Policy Query (Food Quality) | Within what time must spoiled food be reported? | `search_policy` | Complaints about cold, stale, spilled or unhygienic food must be raised within 1 hour of delivery. Verified complaints receive a refund of up to 100 percent of the affected item value and the restaurant is flagged for review. [P04] |
| Policy Query (Failed Payment) | Money deducted but order failed, how long for reversal? | `search_policy` | If money is deducted but the order is not confirmed, the amount is reversed automatically within 48 hours. If the reversal has not appeared after 48 hours, the customer should contact care with the transaction reference. [P05] |
| Out-of-Scope Abstention | What is the price of gold in Mumbai today? | `search_policy` | Gold members get free delivery on orders above 199 INR and priority handling of care tickets. Membership is granted to customers with 12 or more orders in the last 90 days. [P11] |
