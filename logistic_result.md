## Logistic Regression
# Variables Selection
Independent Variables(features): 'payment_plan_days', 'payment_method_id', 'plan_list_price', 'actual_amount_paid'

Dependent Variable: 'is_cancel'
distribution:
Label    Number of transactions          Probability
0        1022690                         97.531412
1        25885                           2.468588
The dependent variable, is_cancel, is binary, with a highly imbalanced distribution toward Class 0 (97.53%). To evaluate model performance, this study considers both predicted class labels (0 and 1) and estimated cancellation probabilities.


Dataset Split: 64% training, 16% validation, 20% testing
                Number of transactions            Cancellation rate
Training        670394                            0.024842107775427585
Validation      168351                            0.02462711834203539
Testing         209830                            0.024233903636276987

# Model Specifications
# Model 1: Unweighted Logistic Regression
$$
\ln\left(\frac{p_i}{1-p_i}\right)
= \beta_0
+ \beta_1 Duration_i
+ \beta_2 ListPrice_i
+ \beta_3 PaidAmount_i
+ \sum_{j=1}^{K-1}\gamma_j PaymentMethod_{ij}
$$


To address class imbalance and improve minority-class detection, Model 2 applies balanced class weights. This approach allows us to investigate the impact of class weighting while maintaining a consistent feature set across both models.

# Model 2: Balanced Weighted Logistic Regression
$$
\ln\left(\frac{p_i^{(w)}}{1-p_i^{(w)}}\right)
= \beta_0^{(w)}
+ \beta_1^{(w)} Duration_i
+ \beta_2^{(w)} ListPrice_i
+ \beta_3^{(w)} PaidAmount_i
+ \sum_{j=1}^{K-1}\gamma_j^{(w)} PaymentMethod_{ij}
$$

# Results
Training vs. Testing Performance:
                   Model 1: Training  Model 1: Testing  Model 2: Training  Model 2: Testing
Label-based evaluation
Accuracy                      0.9754            0.9757             0.6408            0.6390
Balanced Accuracy             0.5000            0.5000             0.6597            0.6628
Precision                     0.0000            0.0000             0.0455            0.0450
Recall                        0.0000            0.0000             0.6797            0.6879
F1                            0.0000            0.0000             0.0852            0.0845
MSE (Labels)                  0.0246            0.0243             0.3592            0.3610
Probability-based evaluation
ROC-AUC                       0.7117            0.7154             0.7124            0.7164
Average Precision             0.0507            0.0515             0.0505            0.0513
MSE (Probability)             0.0237            0.0233             0.2253            0.2262
Log Loss                      0.1071            0.1057             0.6127            0.6149

Both Logistic Regression models demonstrate consistent performance across the training and testing datasets, suggesting stable generalization to unseen observations.

Model 1 achieved an accuracy of 0.9754, but failed to identify cancellation events at the default classification threshold. Its ROC-AUC of 0.7117 and Average Precision of 0.0507 indicate that the model captured useful information about cancellation risk.

Applying balanced class weights in Model 2 which improved minority class detection, increasing recall from 0.6797, F1-score to 0.0852, and balanced accuracy to 0.6597. However, the overall accuracy and both MSE scores decreases compared with Model 1. Furthermore, the nearly unchanged ROC-AUC and Average Precision suggest that class weighting primarily altered classification behavior rather than substantially improving discriminatory ability.

These findings highlight the importance of addressing class imbalance and selecting an appropriate classification threshold when predicting subscription cancellation.

# Visualizations
# Model 1 vs. Model 2 (three plots)
1. Similar prediction patterns
2. Model 2 generates substantially higher estimation scores within the higher-risk payment range, although the two models with similar patterns.
--> class weighting increases the model's sensitivity to cancellation events, but it does not substantially change its overall patterns

# Train vs. Test
1. Prediction lines are generally very close to each other.
2. The relationships between each variable and predicted cancellation risk are relatively stable.
3. Predicted probabilities are low in actual_amount and plan_list_price, which is consistent with the highly imbalanced dependent variable.

(Treating two range scatter point in plot 1 and 3 as particular group (maybe?), since they might reflect a relatively small sample size or a different composition of customers and payment methods.)
