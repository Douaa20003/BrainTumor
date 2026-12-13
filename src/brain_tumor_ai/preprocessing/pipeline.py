"""Small, reusable preprocessing pipeline for four-modal MRI inputs."""

from __future__ import annotations

import numpy as np

from .normalization import zscore_nonzero


def preprocess_modalities(modalities: np.ndarray) -> np.ndarray:
    """Normalize an array shaped (modalities, spatial dimensions)."""
    data = np.asarray(modalities)
    if data.ndim < 3 or data.shape[0] != 4:
        raise ValueError("Expected four modalities with shape (4, ...)")
    return np.stack([zscore_nonzero(channel) for channel in data], axis=0)
