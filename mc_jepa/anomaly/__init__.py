"""Anomaly detection and event modeling for MC-JEPA.

This package is purely additive: it does not modify any existing MC-JEPA code.
All anomaly scores are computed post-hoc from trained checkpoints via read-only
inference, so the training path is completely untouched.

Modules:
    taxonomy       — anomaly classification system (8 types)
    data_quality   — data anomaly detection (must stay separate from JEPA scores)
    execution      — execution anomaly detection (own fills vs expected)
    statistical    — statistical baselines (rolling MAD, Mahalanobis, etc.)
    scores         — multi-dimensional anomaly vector computation
    calibration    — session / liquidity-group calibration
    events         — event clustering and self-supervised labeling
"""

from mc_jepa.anomaly.taxonomy import AnomalyType, ANOMALY_TAXONOMY
from mc_jepa.anomaly.scores import AnomalyVector, compute_anomaly_vector
from mc_jepa.anomaly.data_quality import DataQualityReport, assess_data_quality
from mc_jepa.anomaly.calibration import Calibrator

__all__ = [
    "AnomalyType",
    "ANOMALY_TAXONOMY",
    "AnomalyVector",
    "compute_anomaly_vector",
    "DataQualityReport",
    "assess_data_quality",
    "Calibrator",
]
