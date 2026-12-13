"""Dependency-light slice plotting helpers."""

from __future__ import annotations

from typing import Any


def plot_slice(image: Any, mask: Any | None = None, axis: int = 0, index: int | None = None) -> Any:
    import matplotlib.pyplot as plt
    import numpy as np

    volume = np.asarray(image)
    if volume.ndim != 3:
        raise ValueError("plot_slice expects a 3D volume")
    index = volume.shape[axis] // 2 if index is None else index
    if not 0 <= index < volume.shape[axis]:
        raise IndexError("Slice index out of bounds")
    slice_image = np.take(volume, index, axis=axis)
    figure, axes = plt.subplots()
    axes.imshow(np.rot90(slice_image), cmap="gray")
    if mask is not None:
        slice_mask = np.take(np.asarray(mask), index, axis=axis)
        axes.imshow(np.ma.masked_where(slice_mask == 0, np.rot90(slice_mask)), alpha=0.35)
    axes.axis("off")
    return figure
