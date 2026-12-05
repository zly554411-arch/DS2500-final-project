### K-Nearest Neighbors (KNN)

# Setup (same as Logistic Regression)
Independent Variables (features): 'payment_plan_days', 'payment_method_id', 'plan_list_price', 'actual_amount_paid'

Dependent Variable: 'is_cancel'

Dataset: full dataset (all transactions)

Dataset Split: GroupShuffleSplit by user (msno), random_state=42 → 64% training, 16% validation, 20% testing
                Number of transactions            Cancellation rate
Training        670394                            0.024842
Validation      168351                            0.024627
Testing         209830                            0.024234

(The split is identical to the logistic regression split.)

Preprocessing: StandardScaler for numeric features, one-hot encoding for payment_method_id (drop='first')

Threshold: 0.5

# Model Specifications
Model 1: Unweighted KNN, trained on the full training set.

Model 2: Balanced KNN. KNN has no class_weight option, so we balanced the training set by keeping all cancellations and randomly sampling the same number of non-cancellations (33,308 transactions, 50% cancellations).

Choosing k: we tried k = 5, 15, 31, 51, 101, 201, 501, 1001, 2001, 5001 and chose the value with the highest Average Precision on the validation set.
- Model 1: k = 501
- Model 2: k = 5001 (the largest value tried; validation scores were noisy for this model)

Note: the four features only have 187 different combinations in the training set, so many transactions are identical. Transactions with the same features always get the same prediction.

# Results
Validation vs. Testing Performance:
                       Model 1: Validation  Model 1: Testing  Model 2: Validation  Model 2: Testing  Baseline
Label-based evaluation
Accuracy                          0.9754            0.9758               0.5483            0.5485    0.9754
Balanced Accuracy                 0.5000            0.5000               0.6190            0.6216    0.5000
Precision                         0.0000            0.0000               0.0370            0.0367    0.0000
Recall                            0.0000            0.0000               0.6934            0.6983    0.0000
F1                                0.0000            0.0000               0.0703            0.0697    0.0000
MSE (Labels)                      0.0246            0.0242               0.4517            0.4515    0.0246
Probability-based evaluation
ROC-AUC                           0.7218            0.7230               0.6701            0.6715    0.5000
Average Precision                 0.0525            0.0528               0.0449            0.0443    0.0246
MSE (Probability)                 0.0237            0.0233               0.2694            0.2697    0.0240
Log Loss                          0.1068            0.1054               0.7320            0.7326    0.1155

Confusion matrices (testing):
Model 1: predicts "not cancelled" for every transaction (0 of 5,085 cancellations found).
Model 2: finds 3,551 of 5,085 cancellations, but also flags 93,194 transactions that were not cancelled.

Both models perform almost the same on the validation and testing sets, so they generalize consistently.

Model 1 behaves like the unweighted logistic regression: because cancellations are rare, no transaction reaches a 0.5 probability, so it never predicts a cancellation. Its ROC-AUC (0.723) and Average Precision (0.053) show that it still ranks risky transactions higher than safe ones, about as well as the logistic regression (0.715 and 0.052).

Model 2 finds about 70% of cancellations, similar to the balanced logistic regression (0.69), but with lower precision (0.037 vs. 0.045) and a lower ROC-AUC (0.672 vs. 0.716). Balancing by undersampling throws away about 95% of the training data. Most of the longer plans are removed, so the model gives them a high cancellation score even though they are almost never cancelled (see the comparison plots).

# Comparison with Logistic Regression (testing set)
                       LR Model 1   KNN Model 1   LR Model 2   KNN Model 2
ROC-AUC                    0.7154        0.7230       0.7164        0.6715
Average Precision          0.0515        0.0528       0.0513        0.0443
Recall                     0.0000        0.0000       0.6879        0.6983
Precision                  0.0000        0.0000       0.0450        0.0367
F1                         0.0000        0.0000       0.0845        0.0697

Takeaway: the unweighted KNN ranks transactions slightly better than logistic regression, while the balanced logistic regression is better than the balanced KNN. Overall, both methods reach similar performance, which suggests the limit comes from having only a few features rather than from the choice of model.

# Visualizations
Model 1 vs. Model 2 (training set): knn_comparison_payment_plan_days.png, knn_comparison_plan_list_price.png, knn_comparison_actual_amount_paid.png
1. Model 1's predictions follow the observed cancellation rates closely: around 3% for 30-day plans and close to 0 for longer plans.
2. Model 2's scores are much higher overall (because it was trained on balanced data) and stay high even for long, expensive plans that are almost never cancelled.

Train vs. Test: knn_model1_unweighted_*.png, knn_model2_balanced_*.png
1. Training and testing lines almost overlap for both models.
2. For payment_plan_days, the predicted cancellation risk peaks at 30-day plans and drops to 0 for longer plans, matching the data.
