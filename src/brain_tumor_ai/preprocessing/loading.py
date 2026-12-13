"""NIfTI loading with optional dependency errors made explicit."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


def load_nifti(path: str | Path) -> tuple[np.ndarray, Any]:
    try:
        import nibabel as nib
    except ImportError as exc:
        raise RuntimeError("Install the 'local' dependencies to load NIfTI files.") from exc
    image = nib.load(str(path))
    return np.asarray(image.get_fdata(dtype=np.float32)), image
