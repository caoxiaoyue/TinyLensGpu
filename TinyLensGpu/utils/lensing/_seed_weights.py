"""Native image-plane weights for source-grid construction, before mixing."""

import numpy as np


def _values(data, mask, name):
    if data is None:
        raise ValueError(f"Placement requires {name}")
    array = np.asarray(data)
    if array.shape != mask.shape or array.dtype.kind not in "iuf":
        raise ValueError(f"{name} must be real and match the native image shape")
    values = array[~mask].astype(float)
    if not np.isfinite(values).all():
        raise ValueError(f"{name} must be finite on eligible pixels")
    return values


def native_seed_weights(config, mask, reference, noise, *, custom=None, reference_name="adapt_image"):
    """Return one weight per eligible pixel in raster order, without normalization."""
    if config.weighting == "uniform":
        return np.ones(np.count_nonzero(~mask))
    if config.weighting == "custom":
        weights = _values(custom, mask, "source_seed_weights")
        if np.any(weights < 0):
            raise ValueError("source_seed_weights must be nonnegative")
        return weights
    signal = _values(reference, mask, reference_name)
    with np.errstate(over="ignore"):
        if config.weighting == "snr":
            sigma = _values(noise, mask, "noise_map")
            if np.any(sigma <= 0):
                raise ValueError("noise_map must be positive")
            signal = signal / sigma - config.snr_threshold
        weights = np.maximum(signal, 0) ** config.power
    if not np.isfinite(weights).all():
        raise ValueError("Placement weights must be finite")
    return weights
