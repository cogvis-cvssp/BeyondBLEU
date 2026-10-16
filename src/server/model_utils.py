from __future__ import annotations

from typing import Optional

import requests


def detect_served_model(url: str) -> Optional[str]:
    """Return the model id currently served by an OpenAI-compatible vLLM server."""
    try:
        payload = requests.get(f"{url}/v1/models", timeout=10).json()
        data = payload.get("data") or []
        return data[0]["id"] if data else None
    except Exception:  # noqa: BLE001
        return None
