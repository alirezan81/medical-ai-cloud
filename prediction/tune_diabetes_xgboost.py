"""Tune the Diabetes XGBoost model using training-only cross-validation."""

from hashlib import sha256
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold,
    cross_validate,
    train_test_split,
)
from xgboost import XGBClassifier


PREDICTION_DIR = Path(__file__).resolve().parent
SAMPLE_PATH = PREDICTION_DIR / "diabetes_sample_20000.csv"
MODEL_PATH = PREDICTION_DIR / "diabetes_xgboost_model.joblib"
RANDOM_FOREST_PATH = PREDICTION_DIR / "diabetes_model.joblib"
HIST_GRADIENT_BOOSTING_PATH = (
    PREDICTION_DIR / "diabetes_hist_gradient_boosting_model.joblib"
)
TARGET_COLUMN = "Diabetes_binary"
FEATURE_NAMES = [
    "HighBP", "HighChol", "CholCheck", "BMI", "Smoker", "Stroke",
    "HeartDiseaseorAttack", "PhysActivity", "Fruits", "Veggies",
    "HvyAlcoholConsump", "AnyHealthcare", "NoDocbcCost", "GenHlth",
    "MentHlth", "PhysHlth", "DiffWalk", "Sex", "Age", "Education", "Income",
]
BASELINE_TEST = {
    "accuracy": 0.7518,
    "precision": 0.6518,
    "recall": 0.8144,
    "f1": 0.7241,
    "confusion_matrix": [[1704, 696], [297, 1303]],
}
PARAMETER_DISTRIBUTIONS = {
    "n_estimators": [100, 150, 200, 300, 400],
    "max_depth": [2, 3, 4, 5, 6],
    "learning_rate": [0.02, 0.03, 0.05, 0.08, 0.1, 0.15],
    "min_child_weight": [1, 2, 3, 5, 7],
    "subsample": [0.7, 0.8, 0.9, 1.0],
    "colsample_bytree": [0.7, 0.8, 0.9, 1.0],
    "gamma": [0, 0.05, 0.1, 0.2, 0.3],
    "reg_lambda": [0.5, 1, 2, 5, 10],
    "reg_alpha": [0, 0.001, 0.01, 0.1, 0.5],
    "scale_pos_weight": [1.0, 1.25, 1.5, 1.75],
}
SCORING = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
}


def file_sha256(path):
    digest = sha256()
    with path.open("rb") as artifact:
        for block in iter(lambda: artifact.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def make_xgb_model(**parameters):
    return XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        tree_method="hist",
        device="cpu",
        random_state=42,
        n_jobs=1,
        **parameters,
    )


def cv_means(cv_results, index):
    return {
        metric: float(cv_results[f"mean_test_{metric}"][index])
        for metric in SCORING
    }


def print_cv_metrics(label, metrics):
    print(
        f"{label}: accuracy={metrics['accuracy']:.4f}, "
        f"precision={metrics['precision']:.4f}, recall={metrics['recall']:.4f}, "
        f"F1={metrics['f1']:.4f}"
    )


def main():
    initial_model_hash = file_sha256(MODEL_PATH)
    forest_hash = file_sha256(RANDOM_FOREST_PATH)
    hist_hash = file_sha256(HIST_GRADIENT_BOOSTING_PATH)

    sample = pd.read_csv(SAMPLE_PATH)
    if sample.shape != (20000, 22):
        raise ValueError(f"Expected canonical sample dimensions (20000, 22), got {sample.shape}.")
    if list(column for column in sample.columns if column != TARGET_COLUMN) != FEATURE_NAMES:
        raise ValueError("Canonical sample feature order does not match the Django feature list.")
    if sample[FEATURE_NAMES].isna().any().any() or sample[TARGET_COLUMN].isna().any():
        raise ValueError("Canonical sample contains missing feature or target values.")
    if sample.duplicated(subset=FEATURE_NAMES).any():
        raise ValueError("Canonical sample contains duplicate feature vectors.")
    if sample[TARGET_COLUMN].value_counts().sort_index().to_dict() != {0: 12000, 1: 8000}:
        raise ValueError("Canonical sample does not have the expected 12,000/8,000 class distribution.")

    X = sample[FEATURE_NAMES]
    y = sample[TARGET_COLUMN].astype(int)
    train_indices, test_indices = train_test_split(
        sample.index.to_numpy(), test_size=4000, random_state=42, stratify=y
    )
    x_train, x_test = X.iloc[train_indices], X.iloc[test_indices]
    y_train, y_test = y.iloc[train_indices], y.iloc[test_indices]
    if len(x_train) != 16000 or len(x_test) != 4000:
        raise RuntimeError("The shared stratified split is not 16,000/4,000.")

    baseline = joblib.load(MODEL_PATH)
    if not isinstance(baseline, XGBClassifier):
        raise TypeError("The existing XGBoost model is not an XGBClassifier.")
    if list(baseline.feature_names_in_) != FEATURE_NAMES:
        raise RuntimeError("Existing XGBoost feature names/order differ from the expected 21 features.")
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    baseline_cv = cross_validate(
        estimator=make_xgb_model(
            n_estimators=100,
            max_depth=4,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=1.5,
        ),
        X=x_train,
        y=y_train,
        scoring=SCORING,
        cv=cv,
        n_jobs=1,
        error_score="raise",
    )
    print("Running baseline 3-fold CV on the 16,000 training records...", flush=True)
    baseline_cv_metrics = {
        metric: float(np.mean(baseline_cv[f"test_{metric}"])) for metric in SCORING
    }

    search = RandomizedSearchCV(
        estimator=make_xgb_model(),
        param_distributions=PARAMETER_DISTRIBUTIONS,
        n_iter=30,
        scoring=SCORING,
        cv=cv,
        refit=False,
        n_jobs=1,
        random_state=42,
        error_score="raise",
        return_train_score=False,
        verbose=1,
    )
    print("Running 30-configuration randomized search (3 folds each)...", flush=True)
    search.fit(x_train, y_train)

    cv_results = search.cv_results_
    candidate_metrics = [cv_means(cv_results, i) for i in range(len(cv_results["params"]))]
    constraint_indices = [
        i for i, result in enumerate(candidate_metrics)
        if result["recall"] >= baseline_cv_metrics["recall"] - 0.01
        and result["f1"] >= baseline_cv_metrics["f1"] - 0.003
    ]
    best_index = max(
        constraint_indices or range(len(candidate_metrics)),
        key=lambda i: (candidate_metrics[i]["accuracy"], candidate_metrics[i]["f1"]),
    )
    best_metrics = candidate_metrics[best_index]
    best_parameters = search.cv_results_["params"][best_index]
    accepted = (
        bool(constraint_indices)
        and best_metrics["accuracy"] >= baseline_cv_metrics["accuracy"] + 0.002
    )

    print("\n=== Training-only 3-fold CV ===")
    print_cv_metrics("Original XGBoost baseline", baseline_cv_metrics)
    print_cv_metrics("Best candidate satisfying recall/F1 constraints" if constraint_indices else "Best candidate (constraints not met)", best_metrics)
    print(f"Selected candidate parameters: {best_parameters}")
    print(
        "CV constraints: recall >= baseline - 0.0100; "
        "F1 >= baseline - 0.0030; acceptance requires accuracy >= baseline + 0.0020."
    )
    print(f"Acceptance decision: {'ACCEPT' if accepted else 'REJECT; active model unchanged'}")

    if accepted:
        final_model = make_xgb_model(**best_parameters)
        training_start = perf_counter()
        final_model.fit(x_train, y_train)
        training_seconds = perf_counter() - training_start
        train_predictions = final_model.predict(x_train)
        test_predictions = final_model.predict(x_test)
        final_metrics = {
            "training_accuracy": accuracy_score(y_train, train_predictions),
            "accuracy": accuracy_score(y_test, test_predictions),
            "precision": precision_score(y_test, test_predictions, zero_division=0),
            "recall": recall_score(y_test, test_predictions, zero_division=0),
            "f1": f1_score(y_test, test_predictions, zero_division=0),
        }
        matrix = confusion_matrix(y_test, test_predictions, labels=[0, 1])
        report = classification_report(
            y_test,
            test_predictions,
            labels=[0, 1],
            target_names=["No diabetes (0)", "Diabetes (1)"],
            digits=4,
            zero_division=0,
        )
        training_verification_input = x_train.iloc[:100]
        predictions_before_save = final_model.predict(training_verification_input)
        joblib.dump(final_model, MODEL_PATH, compress=3)
        reloaded = joblib.load(MODEL_PATH)
        if not isinstance(reloaded, XGBClassifier):
            raise RuntimeError("Saved model did not reload as XGBClassifier.")
        if list(reloaded.feature_names_in_) != FEATURE_NAMES or reloaded.n_features_in_ != 21:
            raise RuntimeError("Saved model feature names/order do not match the Django input features.")
        if not np.array_equal(
            predictions_before_save, reloaded.predict(training_verification_input)
        ):
            raise RuntimeError("Saved/reloaded model predictions differ from the trained model.")

        print("\n=== Accepted model: final holdout evaluation ===")
        print(f"Training accuracy: {final_metrics['training_accuracy']:.4f}")
        print(f"Test accuracy:     {final_metrics['accuracy']:.4f}")
        print(f"Precision:         {final_metrics['precision']:.4f}")
        print(f"Recall:            {final_metrics['recall']:.4f}")
        print(f"F1-score:          {final_metrics['f1']:.4f}")
        print("Confusion matrix (labels [0, 1]):")
        print(matrix)
        print("Classification report:")
        print(report)
        print(f"Training time: {training_seconds:.2f} seconds")
        print(
            "Original baseline test metrics: "
            f"accuracy={BASELINE_TEST['accuracy']:.4f}, "
            f"precision={BASELINE_TEST['precision']:.4f}, "
            f"recall={BASELINE_TEST['recall']:.4f}, F1={BASELINE_TEST['f1']:.4f}"
        )
        print(f"Original baseline confusion matrix: {BASELINE_TEST['confusion_matrix']}")
        print(f"Reloaded model: {type(reloaded).__name__}; 21-feature order verified; predictions identical.")
        print(f"Updated model SHA-256: {file_sha256(MODEL_PATH)}")
        print(f"Updated model size: {MODEL_PATH.stat().st_size:,} bytes")
    else:
        if file_sha256(MODEL_PATH) != initial_model_hash:
            raise RuntimeError("Active XGBoost model changed despite rejection.")
        print(f"Active model SHA-256 unchanged: {initial_model_hash}")

    if file_sha256(RANDOM_FOREST_PATH) != forest_hash:
        raise RuntimeError("Random Forest model changed during XGBoost tuning.")
    if file_sha256(HIST_GRADIENT_BOOSTING_PATH) != hist_hash:
        raise RuntimeError("HistGradientBoosting model changed during XGBoost tuning.")
    print("Random Forest and HistGradientBoosting model hashes unchanged.")


if __name__ == "__main__":
    main()
