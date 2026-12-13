"""Checks for image consistency before expensive processing."""

from __future__ import annotations

from typing import Sequence


def validate_shapes(shapes: Sequence[tuple[int, ...]]) -> None:
    if not shapes or len({tuple(shape) for shape in shapes}) != 1:
        raise ValueError(f"Modalities are not spatially aligned: {list(shapes)}")


def validate_affines(affines: Sequence[object], tolerance: float = 1e-4) -> None:
    import numpy as np

    if not affines:
        raise ValueError("No affine matrices provided")
    first = np.asarray(affines[0])
    if any(not np.allclose(first, np.asarray(affine), atol=tolerance) for affine in affines[1:]):
        raise ValueError("Modalities have incompatible affine matrices")
