import os
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_curve,
    roc_auc_score
)

file_path = (
    r"C:\Users\Malavika\Documents\Real-Time Supply Chain Tracker"
    r"\data\DataCoSupplyChainDataset_Last_58000.csv"
)

df = pd.read_csv(
    file_path,
    encoding="latin1",
    low_memory=False
)

print("Dataset Shape:", df.shape)

date_col = "order date (DateOrders)"

if date_col in df.columns:

    df["order_datetime"] = pd.to_datetime(
        df[date_col],
        errors="coerce"
    )

    df["order_hour"] = df["order_datetime"].dt.hour

    df["order_dow"] = df["order_datetime"].dt.dayofweek

    df["order_month"] = df["order_datetime"].dt.month

    df["order_day"] = df["order_datetime"].dt.day

    df["order_is_weekend"] = (
        df["order_dow"].isin([5, 6]).astype(int)
    )

if "Days for shipment (scheduled)" in df.columns:

    df["scheduled_shipping_hours"] = (
        df["Days for shipment (scheduled)"] * 24
    )

target = "Late_delivery_risk"

remove_columns = [
    "Delivery Status",
    "Order Status",
    "Risk Level",
    "On Time",
    "Actual Delay Days",
    "Days for shipping (real)",
    "order date (DateOrders)",
    "shipping date (DateOrders)",
    "order_datetime"
]

existing_remove = [
    col for col in remove_columns
    if col in df.columns
]

X = df.drop(
    columns=[target] + existing_remove
).copy()

y = df[target].copy()


print("\nTarget Column:", target)

print(
    "Target Distribution:\n",
    y.value_counts()
)

print(
    "\nRemoved Leakage Columns:\n",
    existing_remove
)

before_duplicates = len(X)

duplicate_mask = X.duplicated()

X = X.loc[~duplicate_mask].copy()

y = y.loc[X.index].copy()

duplicates_removed = (
    before_duplicates - len(X)
)

print(
    "\nDuplicate Rows Removed:",
    duplicates_removed
)

X = X.reset_index(drop=True)
y = y.reset_index(drop=True)

categorical_columns = (
    X.select_dtypes(
        include=["object", "string", "category"]
    )
    .columns
    .tolist()
)

numerical_columns = (
    X.select_dtypes(
        include=[np.number]
    )
    .columns
    .tolist()
)

print(
    "\nCategorical Columns:",
    len(categorical_columns)
)

print(
    "Numerical Columns  :",
    len(numerical_columns)
)

frequency_maps = {}

for column in categorical_columns:

    # Clean categorical values
    X[column] = (
        X[column]
        .fillna("Unknown")
        .astype(str)
    )

    freq_map = (
        X[column]
        .value_counts(normalize=True)
        .to_dict()
    )

    frequency_maps[column] = freq_map

    X[column + "_freq"] = (
        X[column]
        .map(freq_map)
        .fillna(0)
    )

if len(categorical_columns) > 0:

    encoder = OrdinalEncoder(
        handle_unknown="use_encoded_value",
        unknown_value=-1
    )

    X[categorical_columns] = (
        encoder.fit_transform(
            X[categorical_columns]
        )
    )

else:

    encoder = None

X = X.replace(
    [np.inf, -np.inf],
    np.nan
)

X = X.fillna(0)

constant_columns = [
    col
    for col in X.columns
    if X[col].nunique() <= 1
]

if constant_columns:

    X = X.drop(
        columns=constant_columns
    )


print(
    "\nConstant Features Removed:",
    constant_columns
)

print(
    "Final Number of Features:",
    X.shape[1]
)

feature_columns = X.columns.tolist()

print(
    "\nFinal Feature Count:",
    len(feature_columns)
)
============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print(
    "\nTraining Data:",
    X_train.shape
)

print(
    "Testing Data :",
    X_test.shape
)

print("\n========================================")
print("TRAINING RANDOM FOREST")
print("========================================")

rf_model = RandomForestClassifier(
    n_estimators=500,
    max_depth=None,
    min_samples_split=2,
    min_samples_leaf=1,
    max_features="sqrt",
    bootstrap=True,
    random_state=42,
    n_jobs=-1
)

rf_model.fit(
    X_train,
    y_train
)

print("Training Completed!")

y_pred = rf_model.predict(
    X_test
)

y_prob = rf_model.predict_proba(
    X_test
)[:, 1]

accuracy = accuracy_score(
    y_test,
    y_pred
)

auc_score = roc_auc_score(
    y_test,
    y_prob
)

print("\n========================================")
print("RANDOM FOREST RESULTS")
print("========================================")

print(
    f"Accuracy : {accuracy * 100:.2f}%"
)

print(
    f"ROC-AUC  : {auc_score:.4f}"
)


print(
    "\nClassification Report:"
)

print(
    classification_report(
        y_test,
        y_pred
    )
)

print(
    "Confusion Matrix:"
)

print(
    confusion_matrix(
        y_test,
        y_pred
    )
)

fpr, tpr, thresholds = roc_curve(
    y_test,
    y_prob
)


plt.figure(
    figsize=(8, 6)
)

plt.plot(
    fpr,
    tpr,
    linewidth=2,
    label=(
        f"Random Forest "
        f"(AUC = {auc_score:.4f})"
    )
)

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Random Classifier"
)

plt.xlabel(
    "False Positive Rate"
)

plt.ylabel(
    "True Positive Rate"
)

plt.title(
    "ROC Curve - Random Forest"
)

plt.legend()

plt.grid(True)

plt.tight_layout()

plt.show()

print("\n========================================")
print("THRESHOLD ANALYSIS")
print("========================================")

threshold_values = np.arange(
    0.30,
    0.71,
    0.01
)

best_threshold = 0.50
best_threshold_accuracy = 0.0

for threshold in threshold_values:

    threshold_prediction = (
        y_prob >= threshold
    ).astype(int)

    threshold_accuracy = accuracy_score(
        y_test,
        threshold_prediction
    )

    if (
        threshold_accuracy
        > best_threshold_accuracy
    ):

        best_threshold_accuracy = (
            threshold_accuracy
        )

        best_threshold = threshold

print(
    "Best Threshold:",
    round(best_threshold, 2)
)

print(
    "Best Threshold Accuracy:",
    round(
        best_threshold_accuracy * 100,
        2
    ),
    "%"
)

y_best_pred = (
    y_prob >= best_threshold
).astype(int)

print(
    "\nClassification Report - Best Threshold:"
)

print(
    classification_report(
        y_test,
        y_best_pred
    )
)

print(
    "\nConfusion Matrix - Best Threshold:"
)

print(
    confusion_matrix(
        y_test,
        y_best_pred
    )
)

importance = pd.DataFrame({

    "Feature": X.columns,

    "Importance":
        rf_model.feature_importances_

}).sort_values(
    by="Importance",
    ascending=False
)


print(
    "\n========================================"
)

print(
    "TOP 20 IMPORTANT FEATURES"
)

print(
    "========================================"
)

print(
    importance
    .head(20)
    .to_string(index=False)
)

top_features = (
    importance
    .head(15)
)


plt.figure(
    figsize=(10, 7)
)


plt.barh(
    top_features["Feature"][::-1],
    top_features["Importance"][::-1]
)


plt.xlabel(
    "Importance"
)

plt.ylabel(
    "Feature"
)

plt.title(
    "Top 15 Feature Importance - Random Forest"
)

plt.tight_layout()
plt.show()

print("\n========================================")
print("SAVING RANDOM FOREST MODEL")
print("========================================")

model_folder = os.path.dirname(
    os.path.abspath(__file__)
)

model_package = {

    "model": rf_model,

    "encoder": encoder,

    "frequency_maps": frequency_maps,

    "categorical_columns": categorical_columns,

    "constant_columns": constant_columns,

    "feature_columns": feature_columns,

    "target": target,

    "remove_columns": remove_columns,

    "date_column": date_col,

    "best_threshold": best_threshold,

    "accuracy": accuracy,

    "best_threshold_accuracy":
        best_threshold_accuracy,

    "roc_auc": auc_score
}

model_path = os.path.join(
    model_folder,
    "random_forest_model.pkl"
)

joblib.dump(
    model_package,
    model_path
)

print("\n========================================")
print("MODEL SAVED SUCCESSFULLY")
print("========================================")


print(
    "Model File:",
    model_path
)

print(
    "Accuracy  :",
    round(
        accuracy * 100,
        2
    ),
    "%"
)

print(
    "Threshold Accuracy:",
    round(
        best_threshold_accuracy * 100,
        2
    ),
    "%"
)

print(
    "ROC-AUC   :",
    round(
        auc_score,
        4
    )
)

print(
    "Threshold :",
    round(
        best_threshold,
        2
    )
)

print(
    "Features  :",
    len(feature_columns)
)

print(
    "========================================"
)