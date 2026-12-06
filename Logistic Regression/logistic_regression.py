import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import GroupShuffleSplit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error
from sklearn.metrics import balanced_accuracy_score


from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    mean_squared_error,
    average_precision_score,
    roc_auc_score,
    log_loss
)

#-------------------------------------
# Load Dataset and Variables Selection 
#-------------------------------------
df = pd.read_csv("kkbox_transactions.csv")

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

print("\nTarget distribution:")
print(data[target].value_counts())

print("\nTarget distribution (%):")
print(data[target].value_counts(normalize=True) * 100)


#------------------------------------
# 64% train, 16% validation, 20% test
#------------------------------------
splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.2,
    random_state=42
)

dev_idx, test_idx = next(splitter.split(data, groups=data['msno']))

development = data.iloc[dev_idx]
test = data.iloc[test_idx]

train_idx, val_idx = next(
    splitter.split(
        development,
        groups=development['msno']
    )
)

train = development.iloc[train_idx]
val = development.iloc[val_idx]

# Check dataset sizes and cancellation rates
for name, dataset in [
    ('Training', train),
    ('Validation', val),
    ('Testing', test)
]:
    print(f"\n{name} dataset:")
    print("Number of transactions:", len(dataset))
    print("Cancellation rate:", dataset[target].mean())


#------------------------------------
# Encoding and standardization
#------------------------------------
# Numerical variables for each model
numeric_1 = ['payment_plan_days']

numeric_2 = [
    'payment_plan_days',
    'plan_list_price',
    'actual_amount_paid'
]

# Categorical variable
categorical_cols = ['payment_method_id']


def create_preprocessor(numeric_cols):
    return ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numeric_cols),
            ('cat', OneHotEncoder(
                drop='first',
                handle_unknown='ignore'
            ), categorical_cols)
        ]
    )

# ------------------------------------
# Logistic Regression
# ------------------------------------
def run_logistic(class_weight=None):

    # Training and validation datasets
    X_train = train[features]
    y_train = train[target]

    X_val = val[features]
    y_val = val[target]

    # Model pipeline
    model = Pipeline([
        ('preprocessor', create_preprocessor(numeric_cols)),
        ('classifier', LogisticRegression(
            class_weight=class_weight,
            max_iter=1000,
            random_state=42
        ))
    ])

    # Train the model
    model.fit(X_train, y_train)

    # Make predictions
    y_pred = model.predict(X_val)
    y_prob = model.predict_proba(X_val)[:, 1]

    # Calculate Log Loss
    model_loss = log_loss(y_val, y_prob)

    # Evaluate model performance
    results = {

        # Label-based evaluation
        'Accuracy': accuracy_score(y_val, y_pred),
        'Balanced Accuracy': balanced_accuracy_score(y_val, y_pred),
        'Precision': precision_score(y_val, y_pred, zero_division=0),
        'Recall': recall_score(y_val, y_pred, zero_division=0),
        'F1': f1_score(y_val, y_pred, zero_division=0),
        'MSE (Labels)': mean_squared_error(y_val, y_pred),

        # Probability-based evaluation
        'ROC-AUC': roc_auc_score(y_val, y_prob),
        'Average Precision': average_precision_score(y_val, y_prob),
        'MSE (Probability)': mean_squared_error(y_val, y_prob),
        'Log Loss': model_loss
        }

    return model, results


# ------------------------------------
# Train Two Models
# ------------------------------------
# Model 1: Unweighted Model
model_1, results_1 = run_logistic()

# Model 2: Balance weighted Model (Balanced)
model_2,results_2 = run_logistic(class_weight='balanced')


# ------------------------------------
# Model Comparison
# ------------------------------------

results_df = pd.DataFrame(
    [results_1, results_2],
    index=[
        'Model 1: Unweighted',
        'Model 2: Balanced weighted'
    ]
)

print("\nLogistic Regression Comparison:")
print(results_df.T.round(4).to_string())



# ------------------------------------
# Baseline Performance
# ------------------------------------

y_val = val[target]

# Majority-class label predictions
baseline_pred = np.zeros(len(y_val), dtype=int)

# Baseline probability predictions
baseline_prob = np.full(
    len(y_val),
    train[target].mean()
)

baseline_results = {
    # Label-based evaluation
    'Accuracy': accuracy_score(y_val, baseline_pred),
    'Balanced Accuracy': balanced_accuracy_score(
        y_val, baseline_pred
    ),
    'Precision': precision_score(
        y_val, baseline_pred, zero_division=0
    ),
    'Recall': recall_score(y_val, baseline_pred),
    'F1': f1_score(y_val, baseline_pred),
    'MSE (Labels)': mean_squared_error(y_val, baseline_pred),

    # Probability-based evaluation
    'ROC-AUC': roc_auc_score(y_val, baseline_prob),
    'MSE (Probability)': mean_squared_error(
            y_val, baseline_prob),
    'Average Precision': average_precision_score(
        y_val, baseline_prob
    ),
    'Log Loss': log_loss(y_val, baseline_prob),
}

# Add baseline to the comparison table
results_df.loc['Baseline'] = baseline_results

print("\nLogistic Regression Comparison with Baseline:")
print(results_df.T.round(4).to_string())



# ------------------------------------
# Model Testing
# ------------------------------------

def test_logistic(model, threshold=0.5):

    # Testing dataset
    X_test = test[features]
    y_test = test[target]

    # Predicted probabilities
    y_prob = model.predict_proba(X_test)[:, 1]

    # Predicted labels
    y_pred = (y_prob >= threshold).astype(int)

    # Evaluate testing performance
    results = {
        # Label-based evaluation
        'Accuracy': accuracy_score(y_test, y_pred),
        'Balanced Accuracy': balanced_accuracy_score(y_test, y_pred),
        'Precision': precision_score(y_test, y_pred, zero_division=0),
        'Recall': recall_score(y_test, y_pred, zero_division=0),
        'F1': f1_score(y_test, y_pred, zero_division=0),
        'MSE (Labels)': mean_squared_error(y_test, y_pred),

        # Probability-based evaluation
        'ROC-AUC': roc_auc_score(y_test, y_prob),
        'Average Precision': average_precision_score(y_test, y_prob),
        'MSE (Probability)': mean_squared_error(y_test, y_prob),
        'Log Loss': log_loss(y_test, y_prob)
    }

    return results

test_results_1 = test_logistic(model_1)
test_results_2 = test_logistic(model_2)

test_results_df = pd.DataFrame(
    [test_results_1, test_results_2],
    index=[
        'Model 1: Unweighted',
        'Model 2: Balanced Weighted'
    ]
)

print("\nLogistic Regression Testing Results:")
print(test_results_df.T.round(4).to_string())


comparison_df = pd.DataFrame({
    'Model 1: Training': results_1,
    'Model 1: Testing': test_results_1,
    'Model 2: Training': results_2,
    'Model 2: Testing': test_results_2
})

print("\nTraining vs. Testing Performance:")
print(comparison_df.round(4).to_string())




# ------------------------------------
# Visualization: Model 1 vs. Model 2
# ------------------------------------

plot_data = train[features + [target]].copy()

# Predictions from both models
plot_data['prob_1'] = model_1.predict_proba(
    plot_data[features]
)[:, 1]

plot_data['prob_2'] = model_2.predict_proba(
    plot_data[features]
)[:, 1]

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

    # Actual cancellation rates
    plt.scatter(
        grouped.index,
        grouped['actual_rate'],
        color='gray',
        alpha=0.6,
        label='Observed Cancellation Rate'
    )

    # Model 1
    plt.plot(
        grouped.index,
        grouped['model_1_rate'],
        color='blue',
        linewidth=2,
        label='Model 1: Unweighted'
    )

    # Model 2
    plt.plot(
        grouped.index,
        grouped['model_2_rate'],
        color='orange',
        linewidth=2,
        label='Model 2: Balanced Weighted'
    )

    plt.xlabel(variable)
    plt.ylabel('Cancellation Rate / Score')
    plt.title(f'Logistic Regression Comparison: {variable} (Training)')
    plt.ylim(-0.02, 1.02)
    plt.legend()
    plt.grid(alpha=0.2)
    plt.savefig(f'Logistic Regression Comparison: {variable}')
    plt.tight_layout()
    plt.show()

# ------------------------------------
# Visualization: Train vs. Test
# ------------------------------------

def plot_train_test(model, model_name):

    train_plot = train[features + [target]].copy()
    test_plot = test[features + [target]].copy()

    # Generate predictions using the same fitted model
    train_plot['predicted_prob'] = model.predict_proba(
        train_plot[features])[:, 1]

    test_plot['predicted_prob'] = model.predict_proba(
        test_plot[features])[:, 1]

    for variable in numeric_cols:

        # Group observations by independent variable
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

        # Remove groups with very few observations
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
        plt.savefig(f"{model_name}: {variable}")
        plt.tight_layout()
        plt.show()
        
plot_train_test(model_1, 'Model 1: Unweighted')

plot_train_test(model_2, 'Model 2: Balanced Weighted')
