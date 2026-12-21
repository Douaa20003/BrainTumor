"""Runtime checks shared by local scripts and Colab notebooks."""

from __future__ import annotations

import os
import shutil
from pathlib import Path


def describe_runtime(path: str | Path = ".") -> dict[str, str | bool]:
    """Return lightweight resource information without starting expensive work."""
    root = Path(path).resolve()
    usage = shutil.disk_usage(root)
    return {
        "python": os.sys.version.split()[0],
        "platform": os.name,
        "root": str(root),
        "disk_free_gb": round(usage.free / 1024**3, 2),
        "cuda_visible": bool(os.environ.get("CUDA_VISIBLE_DEVICES")),
    }
