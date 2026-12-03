"""Model training, leak-free validation, and baseline model comparison for ActSense AI."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.model_selection import (
    GroupShuffleSplit,
    StratifiedGroupKFold,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from machine_learning.collect_data import SequenceDatasetManager
from machine_learning.evaluate_model import compute_classification_metrics
from machine_learning.feature_extraction import FEATURE_NAMES, extract_features_batch
from utils.config import (
    ACTIVITY_MODEL_PATH,
    DATASET_SCHEMA_VERSION,
    EVALUATION_REPORT_PATH,
    ML_DATA_DIR,
    MODEL_METADATA_PATH,
    SEQUENCE_LENGTH,
)
from utils.helpers import save_json, utc_now_iso


def _build_random_forest_pipeline(random_state: int = 42) -> Pipeline:
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=250,
                    max_depth=16,
                    min_samples_leaf=2,
                    class_weight="balanced",
                    random_state=random_state,
                    n_jobs=-1,
                ),
            ),
        ]
    )


def _build_candidate_models(random_state: int = 42) -> Dict[str, Pipeline]:
    return {
        "RandomForest": _build_random_forest_pipeline(random_state=random_state),
        "ExtraTrees": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    ExtraTreesClassifier(
                        n_estimators=250,
                        class_weight="balanced",
                        random_state=random_state,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "MLP_TemporalBaseline": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    MLPClassifier(
                        hidden_layer_sizes=(128, 64),
                        max_iter=400,
                        early_stopping=True,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
    }


def _split_train_test(
    X: np.ndarray,
    y: np.ndarray,
    subjects: np.ndarray,
    test_size: float = 0.25,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, str]:
    """Split dataset without leakage; prefers subject-independent split when >=2 subjects exist."""
    unique_subjects = np.unique(subjects)
    if len(unique_subjects) >= 3:
        splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
        train_idx, test_idx = next(splitter.split(X, y, groups=subjects))
        # Ensure test split covers at least 2 classes when possible
        if len(np.unique(y[train_idx])) >= 2 and len(np.unique(y[test_idx])) >= 2:
            return (
                X[train_idx],
                X[test_idx],
                y[train_idx],
                y[test_idx],
                subjects[train_idx],
                "subject_independent_group_split",
            )

    # Stratified split fallback when data comes from 1-2 subjects
    _, counts = np.unique(y, return_counts=True)
    min_count = int(np.min(counts))
    if min_count >= 2 and len(y) >= 8:
        n_classes = len(counts)
        desired_test = max(n_classes, int(round(len(y) * test_size)))
        if len(y) - desired_test >= n_classes:
            X_train, X_test, y_train, y_test, sub_train, _ = train_test_split(
                X,
                y,
                subjects,
                test_size=desired_test,
                stratify=y,
                random_state=random_state,
            )
            return (
                X_train,
                X_test,
                y_train,
                y_test,
                sub_train,
                "stratified_random_split (insufficient subjects for group split)",
            )

    # Very small dataset fallback: evaluate via cross-validation or self-check warning
    return (
        X,
        X,
        y,
        y,
        subjects,
        "in_sample_minimal_data_warning (too few samples for held-out split)",
    )


def train_activity_model(
    data_dir: Path = ML_DATA_DIR,
    model_path: Path = ACTIVITY_MODEL_PATH,
    metadata_path: Path = MODEL_METADATA_PATH,
    report_path: Path = EVALUATION_REPORT_PATH,
    compare_baselines: bool = True,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Train Random Forest HAR classifier from saved sequences, evaluate honestly, and persist artifacts."""
    manager = SequenceDatasetManager(data_dir=data_dir)
    stats = manager.get_dataset_stats()
    if not stats["can_train"]:
        raise ValueError(
            "Insufficient training data. Collect at least 2 sequences for at least 2 activity classes first. "
            f"Current counts: {stats['class_counts']}"
        )

    X_seq, y, subjects, _ = manager.load_dataset()
    X_features = extract_features_batch(X_seq, strict_validation=False)
    labels_present = sorted({str(lbl) for lbl in y})

    X_train, X_test, y_train, y_test, sub_train, split_strategy = _split_train_test(
        X_features,
        y,
        subjects,
        test_size=0.25,
        random_state=random_state,
    )

    # Primary Random Forest model
    rf_pipeline = _build_random_forest_pipeline(random_state=random_state)
    rf_pipeline.fit(X_train, y_train)
    y_pred = rf_pipeline.predict(X_test)
    metrics = compute_classification_metrics(y_test, y_pred, labels=labels_present)

    # Cross-validation & model comparison on training split (never touching held-out test set)
    cv_comparison: Dict[str, Dict[str, float]] = {}
    if compare_baselines and len(X_train) >= 6:
        _, train_counts = np.unique(y_train, return_counts=True)
        min_train_count = int(np.min(train_counts))
        unique_train_subjects = len(np.unique(sub_train))
        n_splits = min(5, min_train_count)

        if n_splits >= 2:
            if unique_train_subjects >= n_splits:
                cv = StratifiedGroupKFold(n_splits=n_splits)
                groups_arg: Optional[np.ndarray] = sub_train
            else:
                cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
                groups_arg = None

            for name, candidate in _build_candidate_models(random_state=random_state).items():
                try:
                    scores = cross_val_score(
                        candidate,
                        X_train,
                        y_train,
                        groups=groups_arg,
                        cv=cv,
                        scoring="f1_macro",
                    )
                    cv_comparison[name] = {
                        "cv_f1_macro_mean": float(np.mean(scores)),
                        "cv_f1_macro_std": float(np.std(scores)),
                        "cv_folds": int(n_splits),
                    }
                except Exception:
                    continue

    # Fit final artifact on full dataset only after held-out evaluation metrics are recorded
    # (Wait: keep held-out metrics honest; final deployed model trained on all collected samples)
    final_pipeline = _build_random_forest_pipeline(random_state=random_state)
    final_pipeline.fit(X_features, y)

    # Feature importances from final Random Forest
    rf_estimator = final_pipeline.named_steps["classifier"]
    importances = rf_estimator.feature_importances_
    top_indices = np.argsort(importances)[::-1][:15]
    top_features = [
        {"feature": FEATURE_NAMES[int(i)], "importance": float(importances[int(i)])}
        for i in top_indices
    ]

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_pipeline, model_path)

    trained_at = utc_now_iso()
    metadata: Dict[str, Any] = {
        "model_type": "RandomForestClassifier",
        "classes": labels_present,
        "sequence_length": SEQUENCE_LENGTH,
        "num_raw_features_per_frame": 132,
        "num_extracted_features": len(FEATURE_NAMES),
        "feature_names": FEATURE_NAMES,
        "dataset_schema_version": DATASET_SCHEMA_VERSION,
        "total_training_samples": int(len(X_features)),
        "class_distribution": stats["class_counts"],
        "unique_subjects": stats["unique_subjects"],
        "validation_strategy": split_strategy,
        "is_prototype_dataset": stats["is_prototype_only"],
        "trained_at": trained_at,
        "top_features": top_features,
    }
    save_json(metadata_path, metadata)

    evaluation_report: Dict[str, Any] = {
        "evaluated_at": trained_at,
        "model_type": "RandomForestClassifier",
        "validation_strategy": split_strategy,
        "is_prototype_dataset": stats["is_prototype_only"],
        "metrics": metrics,
        "cv_baseline_comparison": cv_comparison,
        "total_dataset_samples": int(len(X_features)),
        "train_split_samples": int(len(X_train)),
        "test_split_samples": int(len(X_test)),
    }
    save_json(report_path, evaluation_report)

    return {
        "model_path": str(model_path),
        "metadata": metadata,
        "evaluation": evaluation_report,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate the ActSense AI HAR classifier.")
    parser.add_argument("--no-compare", action="store_true", help="Skip baseline cross-validation comparison.")
    args = parser.parse_args()

    result = train_activity_model(compare_baselines=not args.no_compare)
    eval_metrics = result["evaluation"]["metrics"]
    print(f"[ActSense] Model saved to: {result['model_path']}")
    print(f"[ActSense] Validation strategy: {result['evaluation']['validation_strategy']}")
    print(
        f"[ActSense] Accuracy: {eval_metrics['accuracy']:.3f} | "
        f"Macro F1: {eval_metrics['macro_f1']:.3f} | "
        f"Test samples: {eval_metrics['test_samples']}"
    )


if __name__ == "__main__":
    main()
