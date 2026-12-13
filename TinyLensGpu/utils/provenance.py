"""Stable identities for numerical arrays and structured fit records."""

import hashlib
import json

import numpy as np


def array_fingerprint(value):
    """Identify an array by its dtype, shape and contents."""
    array = np.asarray(value)
    digest = hashlib.sha256(f"{array.dtype.str}:{array.shape}:".encode())
    digest.update(memoryview(np.ascontiguousarray(array)).cast("B"))
    return digest.hexdigest()


def _json_value(value):
    if isinstance(value, dict):
        return {key: _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    if hasattr(value, "dtype") and hasattr(value, "shape"):
        return {"array_sha256": array_fingerprint(value)}
    return value


def artifact_fingerprint(value):
    """Identify a stage product or structured settings record."""
    encoded = json.dumps(_json_value(value), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode()).hexdigest()
