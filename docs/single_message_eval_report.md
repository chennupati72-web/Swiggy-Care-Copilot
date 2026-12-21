# Single-Message Fresh-Session Scenario Evaluation Report

| Scenario ID | User Message | Tools Called | Delay (Mins) | Compensation (INR) | Agent Reply |
| :--- | :--- | :--- | :--- | :--- | :--- |
| SC_01 | ORD000266 was delivered late,what do I get? | `check_delay_compensation` | 104 | 100 | Order ORD000266 was delayed by 104 min, qualifying for a 100 INR automatic wallet credit within 24 hours [P01]. |--Matched Expected value
| SC_02 | Order ORD000047 arrived late | `check_delay_compensation` | 58 | 50 | Order ORD000047 was delayed by 58 min, qualifying for a 50 INR automatic wallet credit within 24 hours [P01]. |--Matched Expected value
| SC_03 | ORD000009 reached after along wait | `get_order_details` | 30 | N/A | Order ORD000009 (Coimbatore, Card) had a promised ETA of 37 min and arrived in 67 min (delay: 30 min, value: 204 INR). |--Matched Expected value
| SC_04 | ORD000001 was a bit late | `check_delay_compensation` | 29 | 0 | Order ORD000001 had a delay of 29 min (under the 30-minute threshold), so no late-delivery credit applies [P01]. |--Matched Expected value
| SC_05 | ORD000002 was fine,just checking the status | `get_order_details` | 8 | N/A | Order ORD000002 (Hyderabad, UPI) had a promised ETA of 29 min and arrived in 37 min (delay: 8 min, value: 688 INR). |--Matched Expected value
| SC_06 | ORD999999 nevere reached me | `get_order_details` | N/A | N/A | I could not complete that lookup: Order ORD999999 not found. |
| SC_07 | where is ORD00026 | `get_order_details` | N/A | N/A | I could not complete that lookup: Malformed order ID: ORD00026. Expected ORD followed by 6 digits. |
| SC_08 | How long does a card refund take? | `search_policy` | N/A | N/A | Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02] |
