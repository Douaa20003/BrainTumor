"""Authorized, cloud-only dataset access helpers.

This module intentionally does not download anything on import. Authentication must be
provided by the runtime (for example a Colab secret or an interactive Synapse login).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any


class RemoteAccessUnavailable(RuntimeError):
    """Raised when an authorized remote provider cannot be used."""


def require_cloud_runtime() -> None:
    if os.environ.get("BRAIN_TUMOR_ALLOW_REMOTE") != "1":
        raise RemoteAccessUnavailable(
            "Remote access is disabled. Set BRAIN_TUMOR_ALLOW_REMOTE=1 in the cloud runtime."
        )


def synapse_client() -> Any:
    """Create an authenticated Synapse client without accepting credentials as source code."""
    require_cloud_runtime()
    try:
        import synapseclient
    except ImportError as exc:
        raise RemoteAccessUnavailable("Install synapseclient in Colab before using Synapse.") from exc
    client = synapseclient.Synapse()
    token = os.environ.get("SYNAPSE_AUTH_TOKEN")
    if token:
        client.login(authToken=token)
    else:
        client.login()
    return client


def download_authorized_file(client: Any, file_id: str, destination: str | Path) -> Path:
    """Download one explicitly selected file to cloud temporary storage."""
    require_cloud_runtime()
    target = Path(destination)
    target.parent.mkdir(parents=True, exist_ok=True)
    entity = client.get(file_id, downloadLocation=str(target.parent))
    downloaded = Path(getattr(entity, "path", entity))
    if not downloaded.exists():
        raise RemoteAccessUnavailable(f"Synapse did not produce the expected file for {file_id}")
    return downloaded
