Manual TF-IDF ('promis'): 0.562682 | Sklearn unnormalized TF-IDF: 3.813411

=== MODEL 1: TF-IDF + LOGISTIC REGRESSION ===
Test Accuracy: 0.9444 | Macro F1: 0.9443

Classification Report:
                        precision    recall  f1-score   support

       app_or_account       0.90      0.93      0.92        30
         food_quality       1.00      0.90      0.95        30
        late_delivery       0.94      0.97      0.95        30
      payment_failure       0.94      1.00      0.97        30
        refund_status       0.96      0.90      0.93        30
wrong_or_missing_item       0.94      0.97      0.95        30

             accuracy                           0.94       180
            macro avg       0.95      0.94      0.94       180
         weighted avg       0.95      0.94      0.94       180

Confusion Matrix:
 |                       |   app_or_account |   food_quality |   late_delivery |   payment_failure |   refund_status |   wrong_or_missing_item |
|:----------------------|-----------------:|---------------:|----------------:|------------------:|----------------:|------------------------:|
| app_or_account        |               28 |              0 |               1 |                 1 |               0 |                       0 |
| food_quality          |                1 |             27 |               0 |                 0 |               1 |                       1 |
| late_delivery         |                1 |              0 |              29 |                 0 |               0 |                       0 |
| payment_failure       |                0 |              0 |               0 |                30 |               0 |                       0 |
| refund_status         |                1 |              0 |               0 |                 1 |              27 |                       1 |
| wrong_or_missing_item |                0 |              0 |               1 |                 0 |               0 |                      29 |

=== MODEL 2: EMBEDDINGS + PYTORCH MLP (10 EPOCHS) ===
| Epoch | Train Loss | Test Loss | Test Accuracy |
| :--- | :--- | :--- | :--- |
| 1 | 1.7130 | 1.5833 | 0.8056 |
| 2 | 1.4260 | 1.2081 | 0.9278 |
| 3 | 1.0195 | 0.7847 | 0.9389 |
| 4 | 0.6454 | 0.4791 | 0.9444 |
| 5 | 0.4106 | 0.3153 | 0.9500 |
| 6 | 0.2949 | 0.2337 | 0.9556 |
| 7 | 0.2336 | 0.1856 | 0.9556 |
| 8 | 0.1905 | 0.1555 | 0.9556 |
| 9 | 0.1666 | 0.1352 | 0.9611 |
| 10 | 0.1453 | 0.1207 | 0.9667 |

MLP Final Test Accuracy: 0.9667 | Macro F1: 0.9667
MLP Confusion Matrix:
 |                       |   app_or_account |   food_quality |   late_delivery |   payment_failure |   refund_status |   wrong_or_missing_item |
|:----------------------|-----------------:|---------------:|----------------:|------------------:|----------------:|------------------------:|
| app_or_account        |               29 |              0 |               0 |                 1 |               0 |                       0 |
| food_quality          |                0 |             29 |               0 |                 0 |               1 |                       0 |
| late_delivery         |                1 |              0 |              28 |                 0 |               1 |                       0 |
| payment_failure       |                0 |              0 |               0 |                30 |               0 |                       0 |
| refund_status         |                1 |              0 |               0 |                 0 |              28 |                       1 |
| wrong_or_missing_item |                0 |              0 |               0 |                 0 |               0 |                      30 |

=== SAMPLE MISCLASSIFIED TICKETS (10 total TF-IDF errors) ===
- [T0596] True: refund_status | TF-IDF: wrong_or_missing_item | MLP: wrong_or_missing_item
  Text: "Cancelled my order last week and the money has not returned, also they packed the wrong item and forgot the extra side, this is urgent!!!"
- [T0547] True: refund_status | TF-IDF: payment_failure | MLP: refund_status
  Text: "refund shows processed but I have not received it in my bank, also transaction declined error but balance reduced, thanks"
- [T0514] True: refund_status | TF-IDF: app_or_account | MLP: app_or_account
  Text: "cancelled my order last week and the money has not returned, also the app crashes every time I open the cart, thanks order #ORD000755 @support #worstservice"
- [T0177] True: wrong_or_missing_item | TF-IDF: late_delivery | MLP: wrong_or_missing_item
  Text: "MY COLD COFFEE WAS NOT IN THE PACKAGE AT ALL, ALSO THE DELIVERY PARTNER IS TAKING FOREVER AND THE TRACKER IS STUCK order #ORD000288 @support #worstservice"
- [T0646] True: food_quality | TF-IDF: refund_status | MLP: refund_status
  Text: "The food was cold and tasted stale when it arrived, also i was promised a refund but nothing has come back to my account, this is urgent!!!"
- [T0744] True: food_quality | TF-IDF: app_or_account | MLP: food_quality
  Text: "FOUND A HAIR IN MY BUTTER NAAN, THIS IS UNHYGIENIC, ALSO THE APP CRASHES EVERY TIME I OPEN THE CART"
