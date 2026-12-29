"""Turn a gridded XCH4 scene into the inputs the model sees."""
import numpy as np
from scipy.ndimage import gaussian_filter, uniform_filter

BG_SIGMA = 8  # cells (about 90 km): anything smoother than this is background
N_CHANNELS = 5
MIN_ALBEDO = 0.05
MAX_CONTRAST = 0.35


def masked_smooth(x, mask, sigma, weight=None):
    """Gaussian smoothing that ignores missing cells."""
    w = mask.astype("float32") if weight is None else weight * mask
    num = gaussian_filter(np.where(mask, x, 0) * w, sigma)
    den = gaussian_filter(w, sigma)
    return num / np.maximum(den, 1e-6), den


def anomaly(xch4, altitude):
    """Methane above the local background, in ppb.

    High ground has a shorter column with relatively more stratosphere (low
    methane), so the altitude effect is fitted and removed first. The background
    is then computed twice; the second pass down-weights cells that stand out,
    so a plume does not raise its own background.
    """
    mask = np.isfinite(xch4) & np.isfinite(altitude)
    if mask.sum() < 50:
        return np.full_like(xch4, np.nan), mask
    y = xch4.astype("float64")
    smooth_y, _ = masked_smooth(y, mask, BG_SIGMA)
    smooth_a, _ = masked_smooth(altitude, mask, BG_SIGMA)
    da, dy = (altitude - smooth_a)[mask], (y - smooth_y)[mask]
    slope = np.clip((da * dy).sum() / max((da * da).sum(), 1.0), -0.03, 0.0)
    y = y - slope * np.where(mask, altitude, 0)
    bg, _ = masked_smooth(y, mask, BG_SIGMA)
    res = y - bg
    scale = 1.4826 * np.nanmedian(np.abs(res[mask])) + 1e-3
    weight = 1 / (1 + (np.maximum(np.where(mask, res, 0), 0) / (1.5 * scale)) ** 2)
    bg, _ = masked_smooth(y, mask, BG_SIGMA, weight)
    res = np.where(mask, y - bg, np.nan)
    return (res - np.nanmedian(res)).astype("float32"), mask


def surface_contrast(albedo):
    """Relative spread of surface brightness in the 5 x 5 cells around each cell."""
    ok = np.isfinite(albedo)
    n = np.maximum(uniform_filter(ok.astype("float64"), 5), 1e-6)
    x = np.nan_to_num(albedo).astype("float64")
    mean = uniform_filter(x, 5) / n
    var = uniform_filter(x * x, 5) / n - mean ** 2
    return np.sqrt(np.maximum(var, 0)) / np.maximum(mean, 1e-3)


def drop_bad_surface(scene):
    """Remove cells where the methane retrieval itself cannot be trusted.

    Over dark water and wet salt flats, and along sharp dark/bright edges, the
    retrieval gives false methane highs and lows in the same place every day,
    which looks exactly like a persistent leak.
    """
    alb = scene["albedo"]
    bad = (alb < MIN_ALBEDO) | (surface_contrast(alb) > MAX_CONTRAST)
    return {**scene, "xch4": np.where(bad, np.nan, scene["xch4"])}


def features(scene):
    """Model input, shape (channels, rows, columns)."""
    scene = drop_bad_surface(scene)
    anom, mask = anomaly(scene["xch4"], scene["altitude"])
    alb = scene["albedo"]
    amask = mask & np.isfinite(alb)
    alb_dev = np.where(amask, alb - masked_smooth(np.nan_to_num(alb), amask, BG_SIGMA)[0], 0)
    u, v = fill_wind(scene)
    x = np.stack([
        np.where(mask, np.nan_to_num(anom), 0) / 20,
        mask.astype("float32"),
        alb_dev / 0.05,
        u / 5,
        v / 5,
    ]).astype("float32")
    return np.clip(x, -6, 6), anom, mask


def fill_wind(scene):
    mask = np.isfinite(scene["u"]) & np.isfinite(scene["v"])
    if not mask.any():
        return np.zeros(mask.shape, "float32"), np.zeros(mask.shape, "float32")
    out = []
    for k in ("u", "v"):
        s, den = masked_smooth(np.nan_to_num(scene[k]), mask, 2)
        out.append(np.where(den > 1e-3, s, np.nanmean(scene[k])).astype("float32"))
    return out
