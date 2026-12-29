"""Simulated methane scenes with known plumes, for training and testing.

Nobody has labelled every leak in real TROPOMI data, so the model learns from
simulations. Cloud gaps, surface brightness, terrain and wind are taken from
real scenes; only the methane field is synthetic: background + noise + decoys
+ Gaussian plumes of known strength.
"""
import numpy as np
from scipy.ndimage import gaussian_filter

from . import config as C
from .preprocess import drop_bad_surface, features, fill_wind

LABEL_PPB = 8.0       # a cell is "plume" if the true enhancement exceeds this
MIN_VISIBLE_CELLS = 3


def plume_ppb(q_t_h, u, v, iy, ix, shape, rng):
    """Column enhancement (ppb) of a steady point source in wind (u, v) m/s."""
    speed = max(np.hypot(u, v), 0.8)
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
    dx, dy = (xx - ix) * C.CELL_KM, (yy - iy) * C.CELL_KM
    along = (dx * u + dy * v) / np.hypot(u, v).clip(1e-3)
    across = (-dx * v + dy * u) / np.hypot(u, v).clip(1e-3)
    along_pos = np.maximum(along, 0)
    across = across + rng.normal(0, 4) * np.sin(along_pos / rng.uniform(25, 60))  # meander
    sigma = 5.0 + rng.uniform(0.10, 0.25) * along_pos  # km
    length = speed * 3.6 * rng.uniform(3, 8)  # km travelled in a few hours
    onset = 0.5 * (1 + np.tanh((along + 3) / 5))  # pixel blur at the source
    fade = 0.5 * (1 - np.tanh((along - length) / (0.25 * length)))
    q = q_t_h * 1000 / 3600  # kg/s
    column = q / (speed * np.sqrt(2 * np.pi) * sigma * 1000) * np.exp(-0.5 * (across / sigma) ** 2)
    return column * onset * fade / C.KG_M2_PER_PPB


def field(shape, sigma, std, rng):
    f = gaussian_filter(rng.standard_normal(shape), sigma)
    return f / f.std() * std


def simulate(real, rng, n_plumes=None):
    """One simulated scene on the geometry of a real one.

    Returns (scene, label map with 0 = none / i = plume i, list of plumes).
    """
    mask = np.isfinite(real["xch4"])
    shape = mask.shape
    alt = np.nan_to_num(real["altitude"])
    alb = np.nan_to_num(real["albedo"])
    x = 1940 + field(shape, 25, rng.uniform(5, 15), rng) - rng.uniform(0, 0.02) * alt
    # Noise matched to the destriped real scenes: std 8-13 ppb, correlation of
    # about 0.6 between neighbouring cells, and patches that are much noisier.
    rough = np.exp(field(shape, 12, rng.uniform(0.3, 0.7), rng))
    noise = field(shape, 0.01, 4, rng) + field(shape, 1.0, 4, rng) + field(shape, 3, rng.uniform(4, 9), rng)
    x += noise * rough * rng.uniform(0.8, 1.2)
    x += rng.normal(40, 40) * (alb - gaussian_filter(alb, 8))  # surface brightness error
    # Decoys: round, diffuse enhancements that are not point-source plumes.
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
    for _ in range(rng.integers(3, 12)):
        cy, cx, s = rng.integers(shape[0]), rng.integers(shape[1]), rng.uniform(4, 10)
        x += rng.uniform(5, 25) * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * s * s))

    u, v = fill_wind(real)
    n_plumes = rng.integers(8, 30) if n_plumes is None else n_plumes
    where = np.argwhere(mask)
    total, best, label = np.zeros(shape), np.zeros(shape), np.zeros(shape, "int16")
    plumes = []
    for _ in range(n_plumes):
        iy, ix = where[rng.integers(len(where))]
        q = float(np.exp(rng.uniform(np.log(8), np.log(250))))
        # The reported wind is never exactly right, so the plume follows a perturbed one.
        k, turn = np.exp(rng.normal(0, 0.25)), rng.normal(0, np.radians(20))
        uu = k * (u[iy, ix] * np.cos(turn) - v[iy, ix] * np.sin(turn))
        vv = k * (u[iy, ix] * np.sin(turn) + v[iy, ix] * np.cos(turn))
        e = plume_ppb(q, uu, vv, iy, ix, shape, rng)
        own = (e > LABEL_PPB) & mask & (e > best)
        total += e
        best = np.maximum(best, e)
        if own.sum() < MIN_VISIBLE_CELLS:
            continue
        plumes.append({"id": len(plumes) + 1, "q": q, "iy": int(iy), "ix": int(ix)})
        label[own] = plumes[-1]["id"]
    scene = {**real, "xch4": np.where(mask, x + total, np.nan).astype("float32")}
    return scene, label, plumes


def make_example(args):
    path, seed = args
    rng = np.random.default_rng(seed)
    real = drop_bad_surface(dict(np.load(path)))
    if rng.random() < 0.5:  # mirror east-west, wind included
        real = {k: v[:, ::-1] for k, v in real.items()}
        real["u"] = -real["u"]
    if rng.random() < 0.5:
        real = {k: v[::-1] for k, v in real.items()}
        real["v"] = -real["v"]
    scene, label, plumes = simulate(real, rng)
    x, anom, mask = features(scene)
    return {"x": x, "label": label, "mask": mask, "anom": anom, "plumes": plumes,
            "u": scene["u"], "v": scene["v"], "albedo": scene["albedo"], "day": path.stem}
