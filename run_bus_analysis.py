from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    ConfusionMatrixDisplay,
)


# ============================================================
# CONFIGURATION
# ============================================================

RANDOM_STATE = 42

DATA_FILE = Path("data/sydney_bus_otr_ml_dataset.csv")
OUTPUT_DIR = Path("outputs")
FIGURE_DIR = Path("figures")

OUTPUT_DIR.mkdir(exist_ok=True)
FIGURE_DIR.mkdir(exist_ok=True)

TRAIN_END_DATE = pd.Timestamp("2025-01-01")

TARGET = "target_meets_95"

NUMERICAL_FEATURES = [
    "lag_1_month",
    "lag_2_month",
    "rolling_3_month_avg",
    "month_number",
    "year",
]

CATEGORICAL_FEATURES = [
    "contract",
    "operator",
]

FEATURES = NUMERICAL_FEATURES + CATEGORICAL_FEATURES


# ============================================================
# HELPER FUNCTION
# ============================================================

def save_figure(filename):
    path = FIGURE_DIR / filename
    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved figure: {path}")


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 70)
print("SYDNEY METROPOLITAN BUS ON-TIME PERFORMANCE ANALYSIS")
print("=" * 70)

df = pd.read_csv(DATA_FILE)

df["date"] = pd.to_datetime(df["date"])

df = df.sort_values(["contract", "date"]).reset_index(drop=True)

print("\nDataset loaded successfully.")
print("Rows:", len(df))
print("Columns:", len(df.columns))
print("Date range:", df["date"].min(), "to", df["date"].max())
print("Contracts:", df["contract"].nunique())
print("Operators:", df["operator"].nunique())

print("\nTarget distribution:")
print(df[TARGET].value_counts())

print("\nMissing values:")
print(df[FEATURES + [TARGET]].isna().sum())


# ============================================================
# FIGURE 1 — TARGET CLASS DISTRIBUTION
# ============================================================

target_counts = (
    df[TARGET]
    .value_counts()
    .sort_index()
)

labels = ["Below 95%", "Meets ≥95%"]

plt.figure(figsize=(7, 5))
bars = plt.bar(labels, target_counts.values)

plt.title("Distribution of Monthly On-Time Performance Classes")
plt.ylabel("Number of Contract-Month Observations")

for bar, value in zip(bars, target_counts.values):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        value,
        str(value),
        ha="center",
        va="bottom",
    )

save_figure("01_target_class_distribution.png")


# ============================================================
# FIGURE 2 — MONTHLY PERFORMANCE TREND
# ============================================================

monthly_performance = (
    df.groupby("date")["on_time_running_pct"]
    .mean()
    .sort_index()
)

plt.figure(figsize=(12, 6))
plt.plot(
    monthly_performance.index,
    monthly_performance.values,
    linewidth=1.8,
)

plt.axhline(
    95,
    linestyle="--",
    linewidth=1.5,
    label="95% performance target",
)

plt.axvline(
    TRAIN_END_DATE,
    linestyle=":",
    linewidth=1.5,
    label="Train/Test boundary",
)

plt.title("Sydney Metropolitan Bus On-Time Performance Over Time")
plt.xlabel("Month")
plt.ylabel("Mean On-Time Running (%)")
plt.legend()
plt.grid(alpha=0.25)

save_figure("02_monthly_performance_trend.png")


# ============================================================
# FIGURE 3 — OPERATOR PERFORMANCE
# ============================================================

operator_performance = (
    df.groupby("operator")["on_time_running_pct"]
    .mean()
    .sort_values()
)

plt.figure(figsize=(11, 7))
plt.barh(
    operator_performance.index,
    operator_performance.values,
)

plt.axvline(
    95,
    linestyle="--",
    linewidth=1.5,
)

plt.title("Average On-Time Running Performance by Operator")
plt.xlabel("Mean On-Time Running (%)")
plt.ylabel("Operator")

save_figure("03_operator_performance.png")


# ============================================================
# FIGURE 4 — SEASONAL / MONTH-OF-YEAR PATTERN
# ============================================================

seasonality = (
    df.groupby("month_number")["on_time_running_pct"]
    .mean()
    .reindex(range(1, 13))
)

month_labels = [
    "Jan", "Feb", "Mar", "Apr", "May", "Jun",
    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"
]

plt.figure(figsize=(10, 5))
plt.plot(
    range(1, 13),
    seasonality.values,
    marker="o",
    linewidth=2,
)

plt.axhline(
    95,
    linestyle="--",
    linewidth=1.5,
)

plt.xticks(range(1, 13), month_labels)

plt.title("Seasonal Pattern in Sydney Bus On-Time Performance")
plt.xlabel("Month")
plt.ylabel("Mean On-Time Running (%)")
plt.grid(alpha=0.25)

save_figure("04_month_of_year_pattern.png")


# ============================================================
# FIGURE 5 — HISTORICAL PERFORMANCE VS CURRENT PERFORMANCE
# ============================================================

plt.figure(figsize=(7, 6))

plt.scatter(
    df["lag_1_month"],
    df["on_time_running_pct"],
    alpha=0.35,
)

plt.axhline(95, linestyle="--", linewidth=1)
plt.axvline(95, linestyle="--", linewidth=1)

plt.title("Previous-Month vs Current On-Time Performance")
plt.xlabel("Previous Month On-Time Running (%)")
plt.ylabel("Current Month On-Time Running (%)")

save_figure("05_lag1_vs_current_performance.png")


# ============================================================
# FIGURE 6 — NUMERICAL CORRELATION MATRIX
# ============================================================

correlation_features = [
    "on_time_running_pct",
    "lag_1_month",
    "lag_2_month",
    "rolling_3_month_avg",
    "month_number",
    "year",
    TARGET,
]

correlation_matrix = (
    df[correlation_features]
    .corr(numeric_only=True)
)

fig, ax = plt.subplots(figsize=(9, 7))

image = ax.imshow(
    correlation_matrix,
    aspect="auto",
)

fig.colorbar(image, ax=ax)

ax.set_xticks(range(len(correlation_matrix.columns)))
ax.set_xticklabels(
    correlation_matrix.columns,
    rotation=45,
    ha="right",
)

ax.set_yticks(range(len(correlation_matrix.index)))
ax.set_yticklabels(correlation_matrix.index)

for i in range(len(correlation_matrix.index)):
    for j in range(len(correlation_matrix.columns)):
        value = correlation_matrix.iloc[i, j]

        ax.text(
            j,
            i,
            f"{value:.2f}",
            ha="center",
            va="center",
            fontsize=8,
        )

ax.set_title("Correlation Matrix of Numerical Variables")

save_figure("06_correlation_matrix.png")


# ============================================================
# PREPARE DATA FOR MACHINE LEARNING
# ============================================================

model_df = df.dropna(
    subset=FEATURES + [TARGET]
).copy()

train_mask = model_df["date"] < TRAIN_END_DATE
test_mask = model_df["date"] >= TRAIN_END_DATE

train_df = model_df.loc[train_mask].copy()
test_df = model_df.loc[test_mask].copy()

X_train = train_df[FEATURES]
y_train = train_df[TARGET].astype(int)

X_test = test_df[FEATURES]
y_test = test_df[TARGET].astype(int)

print("\n" + "=" * 70)
print("CHRONOLOGICAL TRAIN / TEST SPLIT")
print("=" * 70)

print("Training rows:", len(X_train))
print("Testing rows:", len(X_test))

print("\nTraining period:")
print(train_df["date"].min(), "to", train_df["date"].max())

print("\nTesting period:")
print(test_df["date"].min(), "to", test_df["date"].max())

print("\nTraining target distribution:")
print(y_train.value_counts())

print("\nTesting target distribution:")
print(y_test.value_counts())


# ============================================================
# PREPROCESSING
# ============================================================

preprocessor = ColumnTransformer(
    transformers=[
        (
            "num",
            StandardScaler(),
            NUMERICAL_FEATURES,
        ),
        (
            "cat",
            OneHotEncoder(
                handle_unknown="ignore"
            ),
            CATEGORICAL_FEATURES,
        ),
    ]
)


# ============================================================
# MODELS
# ============================================================

models = {
    "Logistic Regression": Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                LogisticRegression(
                    max_iter=2000,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    ),

    "Decision Tree": Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                DecisionTreeClassifier(
                    max_depth=5,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    ),

    "Random Forest": Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=300,
                    max_depth=8,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    ),
}


# ============================================================
# TRAIN AND EVALUATE MODELS
# ============================================================

results = []
predictions = {}
probabilities = {}

for model_name, model in models.items():

    print("\n" + "=" * 70)
    print(model_name.upper())
    print("=" * 70)

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    predictions[model_name] = y_pred
    probabilities[model_name] = y_prob

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(
        y_test,
        y_pred,
        zero_division=0,
    )
    recall = recall_score(
        y_test,
        y_pred,
        zero_division=0,
    )
    f1 = f1_score(
        y_test,
        y_pred,
        zero_division=0,
    )
    roc_auc = roc_auc_score(
        y_test,
        y_prob,
    )

    results.append(
        {
            "Model": model_name,
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall,
            "F1": f1,
            "ROC_AUC": roc_auc,
        }
    )

    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-score:  {f1:.4f}")
    print(f"ROC-AUC:   {roc_auc:.4f}")

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            y_pred,
            target_names=[
                "Below 95%",
                "Meets 95%",
            ],
            zero_division=0,
        )
    )


results_df = (
    pd.DataFrame(results)
    .sort_values(
        "Accuracy",
        ascending=False,
    )
    .reset_index(drop=True)
)

results_df.to_csv(
    OUTPUT_DIR / "model_performance_metrics.csv",
    index=False,
)

print("\n" + "=" * 70)
print("FINAL MODEL COMPARISON")
print("=" * 70)

print(results_df.to_string(index=False))


# ============================================================
# FIGURE 7 — MULTI-METRIC MODEL COMPARISON
# ============================================================

metrics_to_plot = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1",
    "ROC_AUC",
]

plot_results = results_df.set_index("Model")[metrics_to_plot]

ax = plot_results.plot(
    kind="bar",
    figsize=(12, 7),
)

ax.set_ylim(0, 1)
ax.set_ylabel("Score")
ax.set_title("Machine-Learning Model Performance Comparison")
ax.set_xticklabels(
    ax.get_xticklabels(),
    rotation=0,
)

ax.legend(
    title="Metric",
    bbox_to_anchor=(1.02, 1),
    loc="upper left",
)

ax.grid(
    axis="y",
    alpha=0.25,
)

save_figure("07_model_performance_comparison.png")


# ============================================================
# FIGURES 8–10 — CONFUSION MATRICES
# ============================================================

for number, model_name in enumerate(
    models.keys(),
    start=8,
):

    matrix = confusion_matrix(
        y_test,
        predictions[model_name],
        labels=[0, 1],
    )

    fig, ax = plt.subplots(
        figsize=(6, 5)
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=[
            "Below 95%",
            "Meets ≥95%",
        ],
    )

    display.plot(
        ax=ax,
        values_format="d",
        colorbar=False,
    )

    ax.set_title(
        f"{model_name} — Confusion Matrix"
    )

    filename_model = (
        model_name.lower()
        .replace(" ", "_")
    )

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR
        / f"{number:02d}_{filename_model}_confusion_matrix.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()


# ============================================================
# FIGURE 11 — ROC CURVES
# ============================================================

plt.figure(figsize=(8, 7))

for model_name in models.keys():

    fpr, tpr, _ = roc_curve(
        y_test,
        probabilities[model_name],
    )

    auc = roc_auc_score(
        y_test,
        probabilities[model_name],
    )

    plt.plot(
        fpr,
        tpr,
        linewidth=2,
        label=f"{model_name} (AUC={auc:.3f})",
    )


plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Random classifier",
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curves — Chronological Test Set")
plt.legend()
plt.grid(alpha=0.25)

save_figure("11_roc_curves.png")


# ============================================================
# FIGURE 12 — RANDOM FOREST FEATURE IMPORTANCE
# ============================================================

rf_pipeline = models["Random Forest"]

rf_preprocessor = rf_pipeline.named_steps["preprocessor"]
rf_classifier = rf_pipeline.named_steps["classifier"]

transformed_names = (
    rf_preprocessor
    .get_feature_names_out()
)

raw_importances = (
    rf_classifier
    .feature_importances_
)

importance_df = pd.DataFrame(
    {
        "transformed_feature": transformed_names,
        "importance": raw_importances,
    }
)

aggregated = {
    feature: 0.0
    for feature in FEATURES
}

for _, row in importance_df.iterrows():

    transformed = row[
        "transformed_feature"
    ]

    importance = row["importance"]

    if transformed.startswith("num__"):

        raw_feature = transformed.replace(
            "num__",
            "",
            1,
        )

        if raw_feature in aggregated:
            aggregated[raw_feature] += importance

    elif transformed.startswith("cat__"):

        encoded_name = transformed.replace(
            "cat__",
            "",
            1,
        )

        for feature in CATEGORICAL_FEATURES:

            if encoded_name.startswith(
                feature + "_"
            ):
                aggregated[feature] += importance
                break


aggregated_importance = (
    pd.DataFrame(
        {
            "Feature": aggregated.keys(),
            "Importance": aggregated.values(),
        }
    )
    .sort_values(
        "Importance",
        ascending=True,
    )
)

aggregated_importance.to_csv(
    OUTPUT_DIR
    / "random_forest_feature_importance.csv",
    index=False,
)

plt.figure(figsize=(9, 6))

plt.barh(
    aggregated_importance["Feature"],
    aggregated_importance["Importance"],
)

plt.xlabel("Aggregated Feature Importance")
plt.ylabel("Original Feature")
plt.title(
    "Random Forest — Aggregated Feature Importance"
)

save_figure("12_random_forest_feature_importance.png")


# ============================================================
# FIGURE 13 — DECISION TREE STRUCTURE
# ============================================================

dt_pipeline = models["Decision Tree"]

dt_preprocessor = dt_pipeline.named_steps["preprocessor"]
dt_classifier = dt_pipeline.named_steps["classifier"]

dt_feature_names = (
    dt_preprocessor
    .get_feature_names_out()
)

plt.figure(figsize=(24, 12))

plot_tree(
    dt_classifier,
    feature_names=dt_feature_names,
    class_names=[
        "Below 95%",
        "Meets ≥95%",
    ],
    filled=True,
    rounded=True,
    fontsize=7,
    max_depth=3,
)

plt.title(
    "Decision Tree Structure — First Three Levels"
)

save_figure("13_decision_tree_structure.png")


# ============================================================
# TEST PREDICTIONS DATAFRAME
# ============================================================

evaluation = test_df[
    [
        "contract",
        "operator",
        "date",
        "on_time_running_pct",
        TARGET,
    ]
].copy()

evaluation["Logistic_prediction"] = (
    predictions["Logistic Regression"]
)

evaluation["DecisionTree_prediction"] = (
    predictions["Decision Tree"]
)

evaluation["RandomForest_prediction"] = (
    predictions["Random Forest"]
)

evaluation.to_csv(
    OUTPUT_DIR
    / "test_set_predictions.csv",
    index=False,
)


# ============================================================
# FIGURE 14 — ACTUAL VS PREDICTED MONTHLY TARGET ATTAINMENT
# ============================================================

monthly_eval = (
    evaluation
    .groupby("date")
    .agg(
        Actual=(TARGET, "mean"),
        Logistic=("Logistic_prediction", "mean"),
        DecisionTree=("DecisionTree_prediction", "mean"),
        RandomForest=("RandomForest_prediction", "mean"),
    )
)

plt.figure(figsize=(12, 6))

plt.plot(
    monthly_eval.index,
    monthly_eval["Actual"],
    marker="o",
    linewidth=2,
    label="Actual",
)

plt.plot(
    monthly_eval.index,
    monthly_eval["Logistic"],
    marker="o",
    label="Logistic Regression",
)

plt.plot(
    monthly_eval.index,
    monthly_eval["DecisionTree"],
    marker="o",
    label="Decision Tree",
)

plt.plot(
    monthly_eval.index,
    monthly_eval["RandomForest"],
    marker="o",
    label="Random Forest",
)

plt.ylim(0, 1.05)

plt.xlabel("Test Month")
plt.ylabel(
    "Proportion of Contracts Meeting 95% Target"
)

plt.title(
    "Actual vs Predicted Monthly Target Attainment"
)

plt.legend()
plt.grid(alpha=0.25)

save_figure("14_actual_vs_predicted_monthly_target.png")


# ============================================================
# FIGURE 15 — DECISION TREE ERROR RATE BY CONTRACT
# ============================================================

evaluation["DT_correct"] = (
    evaluation[TARGET]
    == evaluation["DecisionTree_prediction"]
)

contract_errors = (
    evaluation
    .groupby("contract")["DT_correct"]
    .agg(["count", "sum"])
)

contract_errors["errors"] = (
    contract_errors["count"]
    - contract_errors["sum"]
)

contract_errors["error_rate"] = (
    contract_errors["errors"]
    / contract_errors["count"]
)

contract_errors = (
    contract_errors
    .sort_values(
        "error_rate",
        ascending=True,
    )
)

contract_errors.to_csv(
    OUTPUT_DIR
    / "decision_tree_contract_error_rates.csv"
)

plt.figure(figsize=(10, 6))

plt.barh(
    contract_errors.index,
    contract_errors["error_rate"],
)

plt.xlabel("Error Rate")
plt.ylabel("Bus Contract")

plt.title(
    "Decision Tree Classification Error Rate by Contract"
)

save_figure("15_decision_tree_error_rate_by_contract.png")


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("ANALYSIS COMPLETED SUCCESSFULLY")
print("=" * 70)

print("\nGenerated figures:")

for file in sorted(FIGURE_DIR.glob("*.png")):
    print(" -", file)

print("\nGenerated output files:")

for file in sorted(OUTPUT_DIR.glob("*.csv")):
    print(" -", file)

best_model = results_df.iloc[0]

print("\nBest model by test accuracy:")
print(best_model["Model"])

print(
    "Accuracy:",
    f"{best_model['Accuracy']:.2%}",
)

print("\nDone.")