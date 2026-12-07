"""Strict metrics with quantile validation."""
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

SEASON_MAP = {
    0: "Winter (Dec-Feb)",
    1: "Summer (Mar-May)",
    2: "Monsoon (Jun-Sep)",
    3: "Post-Monsoon (Oct-Nov)",
}


def _rre_on_mask(y_true, y_pred, mask, index=None):
    if mask.sum() < 2:
        return np.nan
    tr = np.diff(y_true); pr = np.diff(y_pred)
    valid = mask[1:] & mask[:-1]
    if index is not None:
        time_diffs = np.diff(index)
        valid = valid & (time_diffs == pd.Timedelta(hours=1))
    if valid.sum() == 0:
        return np.nan
    return float(np.mean(np.abs(tr[valid] - pr[valid])))


def _validate(y_true, y_pred, norm_factor=None, mask=None):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if len(y_true) == 0:
        raise ValueError("Empty evaluation arrays")
    if len(y_true) != len(y_pred):
        raise ValueError(f"Length mismatch: {len(y_true)} vs {len(y_pred)}")
    if mask is None:
        mask = np.ones(len(y_true), dtype=bool)
    y_tm = y_true[mask]; y_pm = y_pred[mask]
    if len(y_tm) == 0:
        raise ValueError("Empty masked arrays")
    if not (np.all(np.isfinite(y_tm)) and np.all(np.isfinite(y_pm))):
        raise ValueError("Non-finite values in evaluation arrays")
    if norm_factor is not None and (not np.isfinite(norm_factor) or norm_factor <= 0):
        raise ValueError(f"Invalid norm_factor: {norm_factor}")
    return y_true, y_pred, mask, norm_factor


def compute_metrics(y_true, y_pred, y_persist=None, norm_factor=None, mask=None, index=None):
    y_true, y_pred, mask, norm_factor = _validate(y_true, y_pred, norm_factor, mask)
    y_tm = y_true[mask]; y_pm = y_pred[mask]

    rmse = float(root_mean_squared_error(y_tm, y_pm))
    mae = float(mean_absolute_error(y_tm, y_pm))
    r2 = float(r2_score(y_tm, y_pm)) if len(y_tm) > 1 else np.nan

    if norm_factor is None:
        norm_factor = float(np.mean(np.abs(y_tm)) + 1e-6)
        if norm_factor <= 0: norm_factor = 1.0
    nrmse = float(rmse / norm_factor * 100.0)

    rre = _rre_on_mask(y_true, y_pred, mask, index)

    skill = np.nan
    if y_persist is not None:
        y_persist = np.asarray(y_persist, dtype=float)
        rp = float(root_mean_squared_error(y_tm, y_persist[mask]))
        if rp > 0:
            skill = float(1.0 - rmse / rp)

    return {
        "RMSE": round(rmse, 4), "MAE": round(mae, 4),
        "nRMSE_%": round(nrmse, 2), "R2": round(r2, 4),
        "RRE": round(rre, 4) if not np.isnan(rre) else np.nan,
        "Skill_Score": round(skill, 4) if not np.isnan(skill) else np.nan,
        "N": int(mask.sum()),
    }


def evaluate_by_regime(y_true, y_pred, seasons, y_persist=None, norm_factor=None, index=None):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    seasons = np.asarray(seasons)

    rows = []
    overall = compute_metrics(y_true, y_pred, y_persist, norm_factor, index=index)
    overall["Regime"] = "Overall"
    rows.append(overall)

    for code, name in SEASON_MAP.items():
        mask = (seasons == code)
        if mask.sum() < 24:
            continue
        res = compute_metrics(y_true, y_pred, y_persist, norm_factor, mask=mask, index=index)
        res["Regime"] = name
        rows.append(res)

    return pd.DataFrame(rows)[
        ["Regime", "N", "RMSE", "MAE", "nRMSE_%", "RRE", "Skill_Score", "R2"]
    ]


def compute_quantile_metrics(y_true, p10, p50, p90):
    """Strict validation for probabilistic metrics."""
    arrays = [np.asarray(x, dtype=float) for x in (y_true, p10, p50, p90)]
    lengths = {len(a) for a in arrays}
    if len(lengths) != 1:
        raise ValueError(f"Quantile length mismatch: {lengths}")
    if len(arrays[0]) == 0:
        raise ValueError("Empty quantile arrays")
    for name, a in zip(["y_true", "p10", "p50", "p90"], arrays):
        if not np.all(np.isfinite(a)):
            raise ValueError(f"Non-finite values in {name}")

    y, p10_, p50_, p90_ = arrays

    def pinball(y, p, q):
        d = y - p
        return float(np.mean(np.maximum(q * d, (q - 1.0) * d)))

    return {
        "Pinball_Loss": round(float(np.mean([
            pinball(y, p10_, .1), pinball(y, p50_, .5), pinball(y, p90_, .9)
        ])), 4),
        "PICP_80_%": round(float(np.mean((y >= p10_) & (y <= p90_)) * 100), 2),
        "MPIW": round(float(np.mean(p90_ - p10_)), 4),
        "Quantile_Crossing_%": round(
            float(np.mean((p10_ > p90_) | (p10_ > p50_) | (p50_ > p90_)) * 100), 2),
        "N_Valid": len(y),
    }