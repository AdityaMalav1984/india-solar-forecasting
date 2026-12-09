"""Centralized NGI target and normalization formulas."""
import numpy as np
import pandas as pd

NGI_EPSILON = 1e-6
NGI_MIN = 0.0
NGI_MAX = 1.05


def normalize_generation_mw_to_ngi(solar_mw, capacity_proxy):
    """Origin-aligned MW → NGI. NaN propagates; inf/neg-cap rejected."""
    solar_arr = np.asarray(solar_mw, dtype=float)
    cap_arr = np.asarray(capacity_proxy, dtype=float)

    if solar_arr.shape != cap_arr.shape:
        raise ValueError("Solar MW and capacity proxy shapes must match")
    if np.isinf(solar_arr).any():
        raise ValueError("Solar MW contains infinite values")
    if np.isinf(cap_arr).any():
        raise ValueError("Capacity proxy contains infinite values")

    invalid_capacity = np.isfinite(cap_arr) & (cap_arr <= 0)
    if invalid_capacity.any():
        raise ValueError("Finite capacity proxy values must be positive")

    out = np.clip(solar_arr / (cap_arr + NGI_EPSILON), NGI_MIN, NGI_MAX)

    if hasattr(solar_mw, "index"):
        return pd.Series(out, index=solar_mw.index)
    return out


def make_origin_aligned_ngi_target(solar_mw, capacity_proxy, h):
    """NGI_{t,h} = SolarMW_{t+h} / CapacityProxy_t (forecast origin)."""
    if not isinstance(h, (int, np.integer)) or h <= 0:
        raise ValueError("Horizon must be a positive integer")
    if not hasattr(solar_mw, "shift"):
        raise TypeError("solar_mw must be a pandas Series")
    return normalize_generation_mw_to_ngi(solar_mw.shift(-h), capacity_proxy)