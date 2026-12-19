# Care Policy RAG Evaluation Report

## 1. Chunking Strategy Comparison

| Strategy | Num Chunks | Hit@1 (12 Qs) | Hit@3 (12 Qs) |
| :--- | :--- | :--- | :--- |
| Section Chunker (`P01`..`P12`) | 12 | 100.00% (12/12) | 100.00% (12/12) |
| Fixed-Size Chunker (200 chars) | 15 | 66.67% (8/12) | 83.33% (10/12) |

**Analysis:** Section-based chunking preserves complete policy boundaries (`P01`–`P12`) and achieves superior Hit@1 accuracy compared to arbitrary 200-character splitting, which fragments rules and separates policy numbers from their conditions.

## 2. In-Scope Grounded Retrieval Evaluation (`MIN_SCORE = 0.35`)

| Expected | Top-1 ID | Top-1 Score | Top-3 IDs | Hit@1 | Grounded Answer |
| :--- | :--- | :--- | :--- | :--- | :--- |
| P01 | P01 | 0.5793 | P01, P05, P02 | True | When an order arrives 30 minutes or more after the promised ETA, the customer receives a 50 INR wallet credit. When it arrives 60 minutes or more after the promised ETA, the credit is 100 INR. Credits are added automatically within 24 hours and do not need a request. [P01] |
| P02 | P02 | 0.6028 | P02, P05, P12 | True | Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02] |
| P03 | P03 | 0.6850 | P03, P04, P01 | True | A missing or incorrect item must be reported within 2 hours of delivery. Care will either refund the value of the affected item or arrange a replacement delivery, whichever the customer prefers. [P03] |
| P04 | P04 | 0.5887 | P04, P03, P12 | True | Complaints about cold, stale, spilled or unhygienic food must be raised within 1 hour of delivery. Verified complaints receive a refund of up to 100 percent of the affected item value and the restaurant is flagged for review. [P04] |
| P05 | P05 | 0.6877 | P05, P02, P07 | True | If money is deducted but the order is not confirmed, the amount is reversed automatically within 48 hours. If the reversal has not appeared after 48 hours, the customer should contact care with the transaction reference. [P05] |
| P06 | P06 | 0.6861 | P06, P08, P04 | True | Cash on Delivery is available only for orders up to 2000 INR. Orders above 2000 INR must be paid online. Customers with repeated refused deliveries may lose the cash option. [P06] |
| P07 | P07 | 0.7311 | P07, P05, P08 | True | An order can be cancelled free of charge within 60 seconds of placing it. After the restaurant accepts the order, a cancellation fee equal to 50 percent of the order value applies. Once the order is picked up it cannot be cancelled. [P07] |
| P08 | P08 | 0.6843 | P08, P06, P01 | True | Only one promo code can be applied to an order. Expired or minimum-value-not-met codes are rejected at checkout. Discounts are not combinable with wallet cashback offers. [P08] |
| P09 | P09 | 0.5552 | P09, P10, P07 | True | The registered mobile member can be changed from the account settings after verifying a one-time password sent to the existing number. Accounts locked after repeated failed sign-in attempts are unlocked after identity verification. [P09] |
| P10 | P10 | 0.5797 | P10, P04, P03 | True | For crashes, freezing or blank screens, customers should update the app to the latest version and clear its cache. If the problem continues, care logs a technical ticket and shares the ticket number. [P10] |
| P11 | P11 | 0.6720 | P11, P12, P08 | True | Gold members get free delivery on orders above 199 INR and priority handling of care tickets. Membership is granted to customers with 12 or more orders in the last 90 days. [P11] |
| P12 | P12 | 0.6499 | P12, P03, P11 | True | A ticket that stays unresolved for 48 hours is escalated to a senior care executive, who must respond within 24 hours. Orders flagged as high refund risk are reviewed by a human before any automatic rejection. [P12] |

## 3. Out-of-Scope Abstention Evaluation

| Query | Top-1 ID | Top-1 Score | Grounded Answer |
| :--- | :--- | :--- | :--- |
| Do you deliver groceries or medicines in tier-3 towns? | P04 | 0.3438 | No policy found for this question. |
| How can a restaurant partner register on the merchant portal? | P07 | 0.2802 | No policy found for this question. |
| What is the delivery partner's per-kilometer payout rate during rain? | P06 | 0.3725 | Cash on Delivery is available only for orders up to 2000 INR. Orders above 2000 INR must be paid online. Customers with repeated refused deliveries may lose the cash option. [P06] |

## 4. Similarity Threshold Calibration
- **Minimum In-Scope Top-1 Cosine Score:** `0.5552`
- **Maximum Out-of-Scope Top-1 Cosine Score:** `0.3725`
- **Chosen Abstention Threshold (`MIN_SCORE`):** `0.35`
