"""Group plume cells into hotspots; estimate confidence and emission rate."""
import numpy as np
from scipy.ndimage import binary_dilation, label as connected

from . import config as C

MIN_CELLS = 3
MIN_MEAN_PPB = 5  # weaker than this cannot be told apart from background


def find_objects(score, threshold, anom, u, v, albedo, epistemic, aleatoric, lat=None):
    """Connected groups of cells above the threshold, with their measurements."""
    on = np.nan_to_num(score, nan=0) > threshold
    # Join groups separated by one missing cell, then keep only observed cells.
    groups, n = connected(binary_dilation(on, np.ones((3, 3))))
    groups = np.where(on, groups, 0)
    out = []
    for g in range(1, n + 1):
        cells = np.argwhere(groups == g)
        if len(cells) < MIN_CELLS:
            continue
        r, c = cells.T
        a = anom[r, c]
        if a.mean() < MIN_MEAN_PPB:
            continue
        w = np.maximum(a, 0) + 1e-3
        peak = int(np.argmax(a))
        area = C.CELL_KM ** 2 * (1 if lat is None else np.cos(np.radians(lat[r])).mean())
        wind_u, wind_v = float(np.nanmean(u[r, c])), float(np.nanmean(v[r, c]))
        speed = max(np.hypot(wind_u, wind_v), 0.8)
        ime = max(a.sum(), 1) * C.KG_M2_PER_PPB * area * 1e6  # kg of extra methane
        length = np.sqrt(len(cells) * area) * 1000            # m
        alb = albedo[r, c]
        ok = np.isfinite(alb)
        spread = ok.sum() >= 5 and alb[ok].std() > 1e-4 and a[ok].std() > 1e-4
        out.append({
            "cells": cells, "iy": float((r * w).sum() / w.sum()), "ix": float((c * w).sum() / w.sum()),
            "peak_iy": int(r[peak]), "peak_ix": int(c[peak]),
            "n_cells": len(cells), "area_km2": float(len(cells) * area),
            "p_mean": float(score[r, c].mean()), "p_max": float(score[r, c].max()),
            "epistemic": float(epistemic[r, c].mean()), "aleatoric": float(aleatoric[r, c].mean()),
            "mean_ppb": float(a.mean()), "peak_ppb": float(a.max()),
            "wind_speed": float(np.hypot(wind_u, wind_v)), "wind_u": wind_u, "wind_v": wind_v,
            "albedo_corr": float(np.corrcoef(a[ok], alb[ok])[0, 1]) if spread else 0.0,
            "raw_rate": float(speed * ime / length * 3.6),    # t/h, mass-balance formula
        })
    return out


def confidence_inputs(o):
    logit = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))
    return np.array([1, logit(o["p_mean"]), logit(o["p_max"]), 5 * o["epistemic"], np.log(o["n_cells"])])


def add_confidence_and_rate(objects, cal):
    """Turn raw scores into calibrated ones, using the fit from simulated scenes."""
    for o in objects:
        z = float(confidence_inputs(o) @ np.array(cal["confidence_coef"]))
        o["confidence"] = float(1 / (1 + np.exp(-z)))
        mid = cal["rate_intercept"] + cal["rate_slope"] * np.log(o["raw_rate"])
        o["rate"] = float(np.exp(mid))
        o["rate_low"], o["rate_high"] = (float(np.exp(mid + e)) for e in cal["rate_error_90"])
    return objects
