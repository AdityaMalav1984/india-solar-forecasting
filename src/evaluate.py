"""Metrics with strict input validation and timestamp-aware RRE."""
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
        valid &= (time_diffs == pd.Timedelta(hours=1))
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
    mae  = float(mean_absolute_error(y_tm, y_pm))
    r2   = float(r2_score(y_tm, y_pm))

    if norm_factor is None:
        norm_factor = float(np.mean(np.abs(y_tm)) + 1e-6)
        if norm_factor <= 0: norm_factor = 1.0
    nrmse = float(rmse / norm_factor * 100.0)

    rre = _rre_on_mask(y_true, y_pred, mask, index)

    skill = np.nan
    if y_persist is not None:
        y_persist = np.asarray(y_persist, dtype=float)
        y_pm_persist = y_persist[mask]
        rp = float(root_mean_squared_error(y_tm, y_pm_persist))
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
    """Probabilistic metrics for TFT."""
    y_true = np.asarray(y_true, dtype=float)
    p10, p50, p90 = (np.asarray(x, dtype=float) for x in (p10, p50, p90))
    if not np.all(np.isfinite(y_true)):
        raise ValueError("Non-finite y_true in quantile metrics")

    def pinball(y, p, q):
        d = y - p
        return float(np.mean(np.maximum(q * d, (q - 1.0) * d)))

    picp = float(np.mean((y_true >= p10) & (y_true <= p90)) * 100)
    mpiw = float(np.mean(p90 - p10))
    pinball_avg = float(np.mean([pinball(y_true, p10, .1),
                                 pinball(y_true, p50, .5),
                                 pinball(y_true, p90, .9)]))
    crossing = float(np.mean((p10 > p90) | (p10 > p50) | (p50 > p90)) * 100)
    return {
        "Pinball_Loss": round(pinball_avg, 4),
        "PICP_80_%": round(picp, 2),
        "MPIW": round(mpiw, 4),
        "Quantile_Crossing_%": round(crossing, 2),
        "N_Valid": len(y_true),
    }