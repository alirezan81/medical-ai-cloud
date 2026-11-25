"""Compare three diabetes classifiers on one fixed 20,000-row sample and split."""

from hashlib import sha256
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier


PREDICTION_DIR = Path(__file__).resolve().parent
SAMPLE_PATH = PREDICTION_DIR / "diabetes_sample_20000.csv"
RANDOM_FOREST_PATH = PREDICTION_DIR / "diabetes_model.joblib"
HIST_GRADIENT_BOOSTING_PATH = (
    PREDICTION_DIR / "diabetes_hist_gradient_boosting_model.joblib"
)
XGBOOST_PATH = PREDICTION_DIR / "diabetes_xgboost_model.joblib"
TARGET_COLUMN = "Diabetes_binary"
FEATURE_NAMES = [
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
EXPECTED_SAMPLE_COUNTS = {0: 12000, 1: 8000}
EXPECTED_TRAIN_COUNTS = {0: 9600, 1: 6400}
EXPECTED_TEST_COUNTS = {0: 2400, 1: 1600}
EXPECTED_RANDOM_FOREST_METRICS = {
    "accuracy": "0.7490",
    "precision": "0.6502",
    "recall": "0.8063",
    "f1": "0.7199",
}
EXPECTED_RANDOM_FOREST_MATRIX = [[1706, 694], [310, 1290]]


def file_sha256(path):
    digest = sha256()
    with path.open("rb") as model_file:
        for block in iter(lambda: model_file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def get_metrics(model, x_train, y_train, x_test, y_test):
    train_predictions = model.predict(x_train)
    test_predictions = model.predict(x_test)
    return {
        "training_accuracy": accuracy_score(y_train, train_predictions),
        "testing_accuracy": accuracy_score(y_test, test_predictions),
        "precision": precision_score(y_test, test_predictions, pos_label=1, zero_division=0),
        "recall": recall_score(y_test, test_predictions, pos_label=1, zero_division=0),
        "f1": f1_score(y_test, test_predictions, pos_label=1, zero_division=0),
        "confusion_matrix": confusion_matrix(y_test, test_predictions, labels=[0, 1]),
        "classification_report": classification_report(
            y_test,
            test_predictions,
            labels=[0, 1],
            target_names=["Class 0", "Class 1"],
            digits=4,
            zero_division=0,
        ),
        "test_predictions": test_predictions,
    }


def print_metrics(name, metrics, training_time):
    print(f"\n=== {name} ===")
    print(f"Training accuracy: {metrics['training_accuracy']:.4f}")
    print(f"Testing accuracy:  {metrics['testing_accuracy']:.4f}")
    print(f"Testing precision: {metrics['precision']:.4f}")
    print(f"Testing recall:    {metrics['recall']:.4f}")
    print(f"Testing F1-score:  {metrics['f1']:.4f}")
    print("Testing confusion matrix (labels [0, 1]):")
    print(metrics["confusion_matrix"])
    print("Testing classification report:")
    print(metrics["classification_report"])
    print(f"Training time: {training_time}")


def verify_feature_order(model, model_name):
    model_feature_names = list(getattr(model, "feature_names_in_", []))
    if model_feature_names != FEATURE_NAMES:
        raise RuntimeError(f"{model_name} feature names/order do not match the expected 21 features.")
    if getattr(model, "n_features_in_", None) != len(FEATURE_NAMES):
        raise RuntimeError(f"{model_name} does not report exactly 21 input features.")


def main():
    sample = pd.read_csv(SAMPLE_PATH)
    if sample.shape != (20000, 22):
        raise ValueError(f"Expected the canonical sample to be 20,000 x 22, got {sample.shape}.")
    if TARGET_COLUMN not in sample.columns:
        raise ValueError(f"Canonical sample is missing target '{TARGET_COLUMN}'.")
    feature_columns = [column for column in sample.columns if column != TARGET_COLUMN]
    if feature_columns != FEATURE_NAMES:
        raise ValueError("Canonical sample feature names/order differ from the expected Diabetes order.")
    if sample.duplicated(subset=FEATURE_NAMES).any():
        raise ValueError("Canonical sample contains duplicate feature vectors.")

    y = sample[TARGET_COLUMN]
    sample_counts = y.value_counts().sort_index().to_dict()
    if sample_counts != EXPECTED_SAMPLE_COUNTS:
        raise ValueError(f"Unexpected canonical sample class counts: {sample_counts}")

    train_indices, test_indices = train_test_split(
        sample.index.to_numpy(),
        test_size=4000,
        random_state=42,
        stratify=y,
    )
    x_train = sample.iloc[train_indices][FEATURE_NAMES]
    x_test = sample.iloc[test_indices][FEATURE_NAMES]
    y_train = y.iloc[train_indices]
    y_test = y.iloc[test_indices]
    train_counts = y_train.value_counts().sort_index().to_dict()
    test_counts = y_test.value_counts().sort_index().to_dict()
    if len(x_train) != 16000 or len(x_test) != 4000:
        raise RuntimeError(f"Unexpected split sizes: {len(x_train)} training, {len(x_test)} testing.")
    if train_counts != EXPECTED_TRAIN_COUNTS:
        raise RuntimeError(f"Unexpected training class counts: {train_counts}")
    if test_counts != EXPECTED_TEST_COUNTS:
        raise RuntimeError(f"Unexpected testing class counts: {test_counts}")

    # Evaluate the already-trained Random Forest first. A discrepancy stops
    # the script before either new algorithm is trained.
    random_forest_hash_before = file_sha256(RANDOM_FOREST_PATH)
    random_forest = joblib.load(RANDOM_FOREST_PATH)
    if not isinstance(random_forest, RandomForestClassifier):
        raise RuntimeError("The existing Diabetes baseline is not a RandomForestClassifier.")
    verify_feature_order(random_forest, "Existing Random Forest")
    random_forest_metrics = get_metrics(random_forest, x_train, y_train, x_test, y_test)
    actual_random_forest_metrics = {
        key: f"{random_forest_metrics[key]:.4f}"
        for key in ("testing_accuracy", "precision", "recall", "f1")
    }
    expected_random_forest_metrics = {
        "testing_accuracy": EXPECTED_RANDOM_FOREST_METRICS["accuracy"],
        "precision": EXPECTED_RANDOM_FOREST_METRICS["precision"],
        "recall": EXPECTED_RANDOM_FOREST_METRICS["recall"],
        "f1": EXPECTED_RANDOM_FOREST_METRICS["f1"],
    }
    actual_matrix = random_forest_metrics["confusion_matrix"].tolist()
    if (
        actual_random_forest_metrics != expected_random_forest_metrics
        or actual_matrix != EXPECTED_RANDOM_FOREST_MATRIX
    ):
        print("Existing Random Forest baseline discrepancy; stopping before new model training.")
        print(f"Expected metrics: {expected_random_forest_metrics}")
        print(f"Actual metrics:   {actual_random_forest_metrics}")
        print(f"Expected confusion matrix: {EXPECTED_RANDOM_FOREST_MATRIX}")
        print(f"Actual confusion matrix:   {actual_matrix}")
        raise SystemExit(1)

    print("=== Shared evaluation data ===")
    print(f"Canonical sample: {SAMPLE_PATH}")
    print(f"Records: {len(sample)}; features: {len(FEATURE_NAMES)}")
    print(f"Sample class counts: {sample_counts}")
    print(f"Training records: {len(x_train)}; class counts: {train_counts}")
    print(f"Testing records: {len(x_test)}; class counts: {test_counts}")
    print("All models use the same train/test indices and feature order.")

    print_metrics(
        "Existing Random Forest baseline (not retrained)",
        random_forest_metrics,
        "Not measured (existing model; not retrained)",
    )

    hist_model = HistGradientBoostingClassifier(
        learning_rate=0.1,
        max_iter=100,
        max_leaf_nodes=31,
        class_weight="balanced",
        early_stopping=False,
        random_state=42,
    )
    hist_start = perf_counter()
    hist_model.fit(x_train, y_train)
    hist_training_time = perf_counter() - hist_start
    hist_metrics = get_metrics(hist_model, x_train, y_train, x_test, y_test)
    joblib.dump(hist_model, HIST_GRADIENT_BOOSTING_PATH)
    hist_reloaded = joblib.load(HIST_GRADIENT_BOOSTING_PATH)
    verify_feature_order(hist_reloaded, "HistGradientBoostingClassifier")
    if not np.array_equal(hist_metrics["test_predictions"], hist_reloaded.predict(x_test)):
        raise RuntimeError("HistGradientBoosting predictions changed after save/reload.")
    print_metrics("HistGradientBoostingClassifier", hist_metrics, f"{hist_training_time:.3f} seconds")
    print(f"Reloaded model: {type(hist_reloaded).__name__}; feature order verified; predictions identical.")
    print(f"Fitted training records: {len(x_train)}; saved to: {HIST_GRADIENT_BOOSTING_PATH}")

    scale_pos_weight = int((y_train == 0).sum()) / int((y_train == 1).sum())
    xgb_model = XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        tree_method="hist",
        device="cpu",
        n_estimators=100,
        max_depth=4,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        scale_pos_weight=scale_pos_weight,
    )
    xgb_start = perf_counter()
    xgb_model.fit(x_train, y_train)
    xgb_training_time = perf_counter() - xgb_start
    xgb_metrics = get_metrics(xgb_model, x_train, y_train, x_test, y_test)
    joblib.dump(xgb_model, XGBOOST_PATH)
    xgb_reloaded = joblib.load(XGBOOST_PATH)
    verify_feature_order(xgb_reloaded, "XGBClassifier")
    if not np.array_equal(xgb_metrics["test_predictions"], xgb_reloaded.predict(x_test)):
        raise RuntimeError("XGBoost predictions changed after save/reload.")
    print(f"\nXGBoost scale_pos_weight (training labels only): {scale_pos_weight:.4f}")
    print_metrics("XGBClassifier (CPU histogram method)", xgb_metrics, f"{xgb_training_time:.3f} seconds")
    print(f"Reloaded model: {type(xgb_reloaded).__name__}; feature order verified; predictions identical.")
    print(f"Fitted training records: {len(x_train)}; saved to: {XGBOOST_PATH}")

    random_forest_hash_after = file_sha256(RANDOM_FOREST_PATH)
    if random_forest_hash_before != random_forest_hash_after:
        raise RuntimeError("The existing Random Forest model file changed during comparison.")
    print(f"Existing Random Forest SHA-256 unchanged: {random_forest_hash_after}")


if __name__ == "__main__":
    main()
