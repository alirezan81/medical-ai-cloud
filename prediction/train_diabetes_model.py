"""Reproducibly train and evaluate the final 20,000-row diabetes model."""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split


BASE_DIR = Path(__file__).resolve().parent.parent
PREDICTION_DIR = Path(__file__).resolve().parent
SOURCE_PATH = BASE_DIR / "diabetes_binary_health_indicators_BRFSS2015.csv"
SAMPLE_PATH = PREDICTION_DIR / "diabetes_sample_20000.csv"
MODEL_PATH = PREDICTION_DIR / "diabetes_model.joblib"
TARGET_COLUMN = "Diabetes_binary"
SAMPLE_CLASS_COUNTS = {0: 12000, 1: 8000}
TRAIN_CLASS_COUNTS = {0: 9600, 1: 6400}
TEST_CLASS_COUNTS = {0: 2400, 1: 1600}
DIABETES_FEATURE_NAMES = [
    "HighBP",
    "HighChol",
    "CholCheck",
    "BMI",
    "Smoker",
    "Stroke",
    "HeartDiseaseorAttack",
    "PhysActivity",
    "Fruits",
    "Veggies",
    "HvyAlcoholConsump",
    "AnyHealthcare",
    "NoDocbcCost",
    "GenHlth",
    "MentHlth",
    "PhysHlth",
    "DiffWalk",
    "Sex",
    "Age",
    "Education",
    "Income",
]


def make_model():
    return RandomForestClassifier(
        n_estimators=30,
        max_depth=12,
        min_samples_leaf=10,
        max_features="sqrt",
        class_weight="balanced",
        random_state=42,
    )


def tree_array_memory(model):
    return sum(
        array.nbytes
        for estimator in model.estimators_
        for array in estimator.tree_.__getstate__().values()
        if hasattr(array, "nbytes")
    )


def main():
    data = pd.read_csv(SOURCE_PATH)
    if TARGET_COLUMN not in data.columns:
        raise ValueError(f"Dataset must contain a '{TARGET_COLUMN}' column.")
    if data[TARGET_COLUMN].isna().any():
        raise ValueError("Target column contains missing values.")

    original_columns = list(data.columns)
    feature_columns = [column for column in original_columns if column != TARGET_COLUMN]
    if feature_columns != DIABETES_FEATURE_NAMES:
        raise ValueError(
            "Source feature names/order do not match prediction/views.py's "
            "DIABETES_FEATURE_NAMES."
        )

    all_feature_groups = data.groupby(feature_columns, dropna=False, sort=False)
    conflicting_labels = all_feature_groups[TARGET_COLUMN].nunique(dropna=False)
    conflicting_keys = conflicting_labels[conflicting_labels > 1].index
    feature_index = data.set_index(feature_columns).index
    eligible_rows = data.loc[~feature_index.isin(conflicting_keys)]
    clean_unique = eligible_rows.drop_duplicates(subset=feature_columns, keep="first")
    eligible_counts = clean_unique[TARGET_COLUMN].value_counts().to_dict()
    if (
        eligible_counts.get(0, 0) < SAMPLE_CLASS_COUNTS[0]
        or eligible_counts.get(1, 0) < SAMPLE_CLASS_COUNTS[1]
    ):
        raise ValueError(f"Not enough eligible unique feature vectors: {eligible_counts}")

    # Preserve the established class-specific sample and fixed random seeds.
    sample_20000 = pd.concat(
        [
            clean_unique[clean_unique[TARGET_COLUMN] == 0].sample(
                n=SAMPLE_CLASS_COUNTS[0], random_state=42
            ),
            clean_unique[clean_unique[TARGET_COLUMN] == 1].sample(
                n=SAMPLE_CLASS_COUNTS[1], random_state=42
            ),
        ],
        ignore_index=True,
    ).sample(frac=1, random_state=42).reset_index(drop=True)

    if len(sample_20000) != 20000:
        raise RuntimeError(f"Expected 20,000 rows, got {len(sample_20000)}.")
    if sample_20000.duplicated(subset=feature_columns).any():
        raise RuntimeError("The sample contains duplicate feature vectors.")
    if list(sample_20000.columns) != original_columns:
        raise RuntimeError("The sample columns/order differ from the source CSV.")
    sample_class_counts = sample_20000[TARGET_COLUMN].value_counts().to_dict()
    if sample_class_counts != SAMPLE_CLASS_COUNTS:
        raise RuntimeError(f"Unexpected sample class distribution: {sample_class_counts}")
    sample_20000.to_csv(SAMPLE_PATH, index=False)

    X = sample_20000[feature_columns]
    y = sample_20000[TARGET_COLUMN]
    groups = sample_20000.groupby(feature_columns, dropna=False, sort=False).ngroup()
    train_indices, test_indices = train_test_split(
        sample_20000.index.to_numpy(),
        test_size=4000,
        random_state=42,
        stratify=y,
    )
    x_train, x_test = X.iloc[train_indices], X.iloc[test_indices]
    y_train, y_test = y.iloc[train_indices], y.iloc[test_indices]
    train_groups = set(groups.iloc[train_indices])
    test_groups = set(groups.iloc[test_indices])
    overlapping_groups = train_groups.intersection(test_groups)
    if overlapping_groups:
        raise RuntimeError(f"Train/test feature groups overlap: {len(overlapping_groups)}")
    if y_test.value_counts().to_dict() != TEST_CLASS_COUNTS:
        raise RuntimeError(f"Unexpected test distribution: {y_test.value_counts().to_dict()}")
    if y_train.value_counts().to_dict() != TRAIN_CLASS_COUNTS:
        raise RuntimeError(f"Unexpected training distribution: {y_train.value_counts().to_dict()}")

    model = make_model()
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)
    joblib.dump(model, MODEL_PATH, compress=3)

    reloaded_model = joblib.load(MODEL_PATH)
    if not isinstance(reloaded_model, RandomForestClassifier):
        raise RuntimeError("Reloaded model is not a RandomForestClassifier.")
    if list(getattr(reloaded_model, "feature_names_in_", [])) != DIABETES_FEATURE_NAMES:
        raise RuntimeError("Model feature names/order do not match prediction/views.py.")
    if reloaded_model.n_features_in_ != len(DIABETES_FEATURE_NAMES):
        raise RuntimeError(f"Model expects {reloaded_model.n_features_in_} features.")
    reloaded_predictions = reloaded_model.predict(x_test)
    predictions_match = bool((predictions == reloaded_predictions).all())
    if not predictions_match:
        raise RuntimeError("Reloaded model predictions do not match the trained model.")

    matrix = confusion_matrix(y_test, predictions, labels=[0, 1])
    source_class_counts = data[TARGET_COLUMN].value_counts().sort_index().to_dict()
    print("=== Final 20,000-row Diabetes Model Report ===")
    print(f"Source dataset: {SOURCE_PATH}")
    print(f"Original dataset dimensions: {data.shape[0]} rows x {data.shape[1]} columns")
    print(f"Original target distribution: {source_class_counts}")
    print(f"Conflicting feature groups excluded: {len(conflicting_keys):,}")
    print(f"Eligible unique rows by class: {eligible_counts}")
    print(f"Final sample dimensions: {sample_20000.shape[0]} rows x {sample_20000.shape[1]} columns")
    print(f"Final sample class distribution: {sample_class_counts}")
    print("Final sample class percentages: class 0=60.00%, class 1=40.00%")
    print(f"Training samples: {len(x_train)}; class counts: {y_train.value_counts().sort_index().to_dict()}")
    print(f"Testing samples: {len(x_test)}; class counts: {y_test.value_counts().sort_index().to_dict()}")
    print(f"Train/test feature-group overlap: {len(overlapping_groups)}")
    print("RandomForestClassifier configuration:")
    print("  n_estimators=30, max_depth=12, min_samples_leaf=10")
    print("  max_features='sqrt', class_weight='balanced', random_state=42")
    print(f"Accuracy:  {accuracy_score(y_test, predictions):.4f}")
    print(f"Precision: {precision_score(y_test, predictions, zero_division=0):.4f}")
    print(f"Recall:    {recall_score(y_test, predictions, zero_division=0):.4f}")
    print(f"F1-score:  {f1_score(y_test, predictions, zero_division=0):.4f}")
    print("Confusion matrix (labels [0, 1]):")
    print(matrix)
    print("Classification report:")
    print(
        classification_report(
            y_test,
            predictions,
            labels=[0, 1],
            target_names=["Class 0 (no diabetes)", "Class 1 (diabetes)"],
            digits=4,
            zero_division=0,
        )
    )
    print(f"Reloaded model type: {type(reloaded_model).__name__}")
    print(f"Model feature names/order match prediction/views.py: {list(reloaded_model.feature_names_in_) == DIABETES_FEATURE_NAMES}")
    print(f"Reloaded model predictions match: {predictions_match}")
    print(f"Model file size: {MODEL_PATH.stat().st_size:,} bytes")
    memory_bytes = tree_array_memory(reloaded_model)
    print(f"Tree-array memory: {memory_bytes:,} bytes ({memory_bytes / (1024 ** 2):.2f} MiB)")
    print(f"Saved sample to: {SAMPLE_PATH}")
    print(f"Saved model to: {MODEL_PATH}")


if __name__ == "__main__":
    main()
