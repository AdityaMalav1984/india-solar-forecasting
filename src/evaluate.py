import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

SEASON_MAP = {
    0: "Winter (Dec-Feb)",
    1: "Summer (Mar-May)",
    2: "Monsoon Onset (Jun)", # Changed for Issue 4
    3: "Post-Monsoon (Oct-Nov)",
}

def _rre_on_mask(y_true, y_pred, mask, index=None):
    """Calculates Ramp-Rate Error only on genuinely consecutive hours."""
    if mask.sum() < 2:
        return np.nan
    
    tr = np.diff(y_true)
    pr = np.diff(y_pred)
    
    valid_ramps = mask[1:] & mask[:-1]
    
    # Ensure the timestamps are exactly 1 hour apart
    if index is not None:
        time_diffs = np.diff(index)
        consecutive = time_diffs == pd.Timedelta(hours=1)
        valid_ramps = valid_ramps & consecutive
        
    if valid_ramps.sum() == 0:
        return np.nan
    return float(np.mean(np.abs(tr[valid_ramps] - pr[valid_ramps])))

def compute_metrics(y_true, y_pred, y_persist=None, norm_factor=None, mask=None, index=None):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    if mask is None:
        mask = np.ones(len(y_true), dtype=bool)

    y_t_masked = y_true[mask]
    y_p_masked = y_pred[mask]

    rmse = float(root_mean_squared_error(y_t_masked, y_p_masked))
    mae  = float(mean_absolute_error(y_t_masked, y_p_masked))
    r2   = float(r2_score(y_t_masked, y_p_masked))

    denom = norm_factor if norm_factor is not None else (np.mean(y_t_masked[y_t_masked > 0]) + 1e-6)
    nrmse = float(rmse / denom * 100.0)

    rre = _rre_on_mask(y_true, y_pred, mask, index)

    skill = np.nan
    if y_persist is not None:
        y_persist = np.asarray(y_persist, dtype=float)
        y_pe_masked = y_persist[mask]
        rp = float(root_mean_squared_error(y_t_masked, y_pe_masked))
        skill = float(1.0 - rmse / (rp + 1e-9))

    return {
        "RMSE": round(rmse, 4), "MAE": round(mae, 4),
        "nRMSE_%": round(nrmse, 2), "R2": round(r2, 4),
        "RRE": round(rre, 4) if not np.isnan(rre) else np.nan,
        "Skill_Score": round(skill, 4) if not np.isnan(skill) else np.nan,
    }

def evaluate_by_regime(y_true, y_pred, seasons, y_persist=None, norm_factor=None, index=None):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    seasons = np.asarray(seasons)

    rows = []
    overall = compute_metrics(y_true, y_pred, y_persist, norm_factor, index=index)
    overall["Regime"] = "Overall"
    overall["N_Hours"] = len(y_true)
    rows.append(overall)

    for code, name in SEASON_MAP.items():
        mask = (seasons == code)
        if mask.sum() < 24: 
            continue
        res = compute_metrics(y_true, y_pred, y_persist, norm_factor, mask=mask, index=index)
        res["Regime"] = name
        res["N_Hours"] = int(mask.sum())
        rows.append(res)

    return pd.DataFrame(rows)[
        ["Regime", "N_Hours", "RMSE", "MAE", "nRMSE_%", "RRE", "Skill_Score", "R2"]
    ]