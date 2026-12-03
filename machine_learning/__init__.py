"""Machine learning modules for feature extraction, dataset collection, training, and prediction."""

from machine_learning.collect_data import SequenceDatasetManager
from machine_learning.evaluate_model import compute_classification_metrics
from machine_learning.feature_extraction import (
    FEATURE_NAMES,
    extract_features,
    extract_features_batch,
    normalize_sequence_shape,
    validate_sequence,
)
from machine_learning.predict import ActivityPredictor, PredictionResult, PredictionSmoother, SequenceBuffer
from machine_learning.train_model import train_activity_model

__all__ = [
    "FEATURE_NAMES",
    "ActivityPredictor",
    "PredictionResult",
    "PredictionSmoother",
    "SequenceBuffer",
    "SequenceDatasetManager",
    "compute_classification_metrics",
    "extract_features",
    "extract_features_batch",
    "normalize_sequence_shape",
    "train_activity_model",
    "validate_sequence",
]
