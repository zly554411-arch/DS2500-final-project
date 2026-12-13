import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import GroupShuffleSplit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, precision_score,
    recall_score, f1_score, mean_squared_error, average_precision_score,
    roc_auc_score, log_loss, precision_recall_curve
)

#-------------------------------------
# Load Dataset and Variables Selection 
#-------------------------------------
# sample: only 1000 observations
df = pd.read_csv("kkbox_transactions_sample.csv")

# original dataset
# df = pd.read_csv("kkbox_transactions.csv")

# Independent Variables
features = [
    'payment_plan_days',
    'payment_method_id',
    'plan_list_price',
    'actual_amount_paid'
]

numeric_cols = [
    'payment_plan_days',
    'plan_list_price',
    'actual_amount_paid'
]

categorical_cols = ['payment_method_id']

# Dependent Variable
target = 'is_cancel'

# Check missing values
print(df[features + [target, 'msno']].isnull().sum())

data = df[features + [target, 'msno']].dropna().copy()

print("Modeling dataset shape:", data.shape)

print("\nDistribution:")
print(data[target].value_counts())

print("\nDistribution (%):")
print(data[target].value_counts(normalize=True) * 100)


#------------------------------------
# 64% train, 16% validation, 20% test
#------------------------------------
splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.2,
    random_state=42
)

# 80% development, 20% test
for dev_idx, test_idx in splitter.split(data, groups=data['msno']):
    development = data.iloc[dev_idx]
    test = data.iloc[test_idx]

# 64% training, 16% validation
for train_idx, val_idx in splitter.split(development, groups=development['msno']):
    train = development.iloc[train_idx]
    val = development.iloc[val_idx]

# Each dataset size and cancellation rates
for name, dataset in [
    ('Training', train),
    ('Validation', val),
    ('Testing', test)
]:
    print(f"\n{name} dataset:")
    print("Number of transactions:", len(dataset))
    print("Cancellation rate:", dataset[target].mean())


# ------------------------------------
# Training, validation and testing data
# ------------------------------------
X_train = train[features]
y_train = train[target]
X_val = val[features]
y_val = val[target]
X_test = test[features]
y_test = test[target]

# ------------------------------------
# Encoding and standardization
# ------------------------------------
# def create_preprocessor():
#    return ColumnTransformer([
#        ('num', StandardScaler(), numeric_cols),
#        ('cat', OneHotEncoder(drop='first', handle_unknown='ignore'), categorical_cols)
#    ])

preprocessor = ColumnTransformer([
    ('num', StandardScaler(), numeric_cols),
    ('cat', OneHotEncoder(
        drop='first',
        handle_unknown='ignore'
    ), categorical_cols)
])

X_train = preprocessor.fit_transform(X_train)
X_val = preprocessor.transform(X_val)
X_test = preprocessor.transform(X_test)

# ------------------------------------
# Logistic regression
# ------------------------------------
# Model 1: Unweighted Logistic Regression
model_1 = LogisticRegression(
    max_iter=1000,
    random_state=42
)

model_1.fit(X_train, y_train)


# Model 2: Balanced Logistic Regression
model_2 = LogisticRegression(
    class_weight='balanced',
    max_iter=1000,
    random_state=42
)

model_2.fit(X_train, y_train)

# Model 1
y_pred_1 = model_1.predict(X_val)
y_prob_1 = model_1.predict_proba(X_val)[:, 1]

# Model 2
y_pred_2 = model_2.predict(X_val)
y_prob_2 = model_2.predict_proba(X_val)[:, 1]

def evaluate(y_true, y_pred, y_prob):
    results = {
        'Accuracy': accuracy_score(y_true, y_pred),
        'Balanced Accuracy': balanced_accuracy_score(y_true, y_pred),
        'Precision': precision_score(y_true, y_pred, zero_division=0),
        'Recall': recall_score(y_true, y_pred, zero_division=0),
        'F1': f1_score(y_true, y_pred, zero_division=0),
        'ROC-AUC': roc_auc_score(y_true, y_prob),
        'Average Precision': average_precision_score(y_true, y_prob),
        'MSE (Probability)': mean_squared_error(y_true, y_prob),
        'Log Loss': log_loss(y_true, y_prob)
    }

    return results

results_1 = evaluate(y_val, y_pred_1, y_prob_1)
results_2 = evaluate(y_val, y_pred_2, y_prob_2)

results_df = pd.DataFrame(
    [results_1, results_2],
    index=['Model 1: Unweighted', 'Model 2: Balanced']
)

print(results_df.T.round(4))


# Baseline Performance
baseline_pred = np.zeros(len(y_val), dtype=int)
baseline_prob = np.full(len(y_val), y_train.mean())

baseline_results = evaluate(y_val, baseline_pred, baseline_prob)


results_df = pd.DataFrame({
    'Model 1: Unweighted': results_1,
    'Model 2: Balanced': results_2,
    'Baseline': baseline_results
})

print("\nValidation Performance:")
print(results_df.round(4))


# ------------------------------------
# Model Testing
# ------------------------------------

# Model 1
train_prob_1 = model_1.predict_proba(X_train)[:, 1]
test_pred_1 = model_1.predict(X_test)
test_prob_1 = model_1.predict_proba(X_test)[:, 1]

# Model 2
train_prob_2 = model_2.predict_proba(X_train)[:, 1]
test_pred_2 = model_2.predict(X_test)
test_prob_2 = model_2.predict_proba(X_test)[:, 1]

# Evaluate testing performance
test_results_1 = evaluate(y_test, test_pred_1, test_prob_1)
test_results_2 = evaluate(y_test, test_pred_2, test_prob_2)

test_results_df = pd.DataFrame({
    'Model 1: Unweighted': test_results_1,
    'Model 2: Balanced': test_results_2
})

print("\nTesting Performance:")
print(test_results_df.round(4))


comparison_df = pd.DataFrame({
    'Model 1: Validation': results_1,
    'Model 1: Testing': test_results_1,
    'Model 2: Validation': results_2,
    'Model 2: Testing': test_results_2
})

print("\nValidation vs. Testing Performance:")
print(comparison_df.round(4))

comparison_df.to_csv("logistic_model_comparison.csv")






# ------------------------------------
# Visualization: Model 1 vs. Model 2
# ------------------------------------

plot_data = train[features + [target]].copy()

plot_data['prob_1'] = train_prob_1
plot_data['prob_2'] = train_prob_2

for variable in numeric_cols:

    # Group observations by independent variable
    grouped = plot_data.groupby(variable).agg(
        actual_rate=(target, 'mean'),
        model_1_rate=('prob_1', 'mean'),
        model_2_rate=('prob_2', 'mean'),
        count=(target, 'size')
    )

    # Remove groups with insufficient observations
    grouped = grouped[grouped['count'] >= 30]

    plt.figure(figsize=(10, 6))

    plt.scatter(
        grouped.index,
        grouped['actual_rate'],
        color='gray',
        alpha=0.6,
        label='Observed Cancellation Rate'
    )

    plt.plot(
        grouped.index,
        grouped['model_1_rate'],
        color='blue',
        linewidth=2,
        label='Model 1: Unweighted'
    )

    plt.plot(
        grouped.index,
        grouped['model_2_rate'],
        color='orange',
        linewidth=2,
        label='Model 2: Balanced'
    )

    plt.xlabel(variable)
    plt.ylabel('Cancellation Rate / Score')
    plt.title(f'Logistic Regression Comparison: {variable} (Training)')
    plt.ylim(-0.02, 1.02)
    plt.legend()
    plt.grid(alpha=0.2)
    plt.tight_layout()
    plt.savefig(f'logistic_comparison_{variable}.png')
    plt.show()
    
    
# ------------------------------------
# Visualization: Train vs. Test
# ------------------------------------

def plot_train_test(train_prob, test_prob, model_name):

    train_plot = train[features + [target]].copy()
    test_plot = test[features + [target]].copy()

    train_plot['predicted_prob'] = train_prob
    test_plot['predicted_prob'] = test_prob

    for variable in numeric_cols:

        train_group = train_plot.groupby(variable).agg(
            actual_rate=(target, 'mean'),
            predicted_rate=('predicted_prob', 'mean'),
            count=(target, 'size')
        )

        test_group = test_plot.groupby(variable).agg(
            actual_rate=(target, 'mean'),
            predicted_rate=('predicted_prob', 'mean'),
            count=(target, 'size')
        )

        # Remove groups with insufficient observations
        train_group = train_group[train_group['count'] >= 30]
        test_group = test_group[test_group['count'] >= 30]

        plt.figure(figsize=(10, 6))

        # Actual cancellation rates
        plt.scatter(
            train_group.index,
            train_group['actual_rate'],
            color='blue',
            alpha=0.5,
            label='Training: Actual'
        )

        plt.scatter(
            test_group.index,
            test_group['actual_rate'],
            color='orange',
            alpha=0.5,
            label='Testing: Actual'
        )

        # Average predicted scores
        plt.plot(
            train_group.index,
            train_group['predicted_rate'],
            color='blue',
            linewidth=2,
            label='Training: Predicted'
        )

        plt.plot(
            test_group.index,
            test_group['predicted_rate'],
            color='orange',
            linewidth=2,
            linestyle='--',
            label='Testing: Predicted'
        )

        plt.xlabel(variable)
        plt.ylabel('Cancellation Rate / Score')
        plt.title(f'{model_name}: {variable}')
        plt.legend()
        plt.grid(alpha=0.2)
        plt.tight_layout()
        plt.savefig(f"{model_name.replace(':', '-')}_{variable}.png")
        plt.show()


plot_train_test(train_prob_1, test_prob_1, 'Model 1: Unweighted')
plot_train_test(train_prob_2, test_prob_2, 'Model 2: Balanced')



# ------------------------------------
# Precision-Recall Curve
# ------------------------------------

precision_1, recall_1, _ = precision_recall_curve(
    y_val, y_prob_1
)

precision_2, recall_2, _ = precision_recall_curve(
    y_val, y_prob_2
)

# Average Precision
ap_1 = results_1['Average Precision']
ap_2 = results_2['Average Precision']

plt.figure(figsize=(8, 5))

plt.plot(
    recall_1, precision_1,
    color="#3979B9",
    label=f"Original Logistic (AP = {ap_1:.4f})"
)

plt.plot(
    recall_2, precision_2,
    color="#E18B49",
    label=f"Balanced Logistic (AP = {ap_2:.4f})"
)

# Random-ranking baseline
plt.axhline(
    y=y_val.mean(),
    color="gray",
    linestyle="-",
    label=f"Baseline (AP = {y_val.mean():.4f})"
)

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curve (Validation Set)")

plt.xlim(0, 1)
plt.ylim(0, 1)

plt.legend()
plt.grid(alpha=0.2)
plt.tight_layout()

plt.savefig(
    "logistic_precision_recall_curve.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()