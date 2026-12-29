"""Train the ensemble, calibrate it, and measure it on held-out scenes.

    python -m methane.train                   (about 13 minutes on a laptop CPU)
    python -m methane.train --calibrate-only  (keep the networks, about 1 minute)

Scenes from days 1-6 are used for training, 7-8 for calibration, 9-10 for the
final test. Results go to models/calibration.json and models/metrics.json.
"""
import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import minimize, minimize_scalar

from . import config as C
from .detect import add_confidence_and_rate, confidence_inputs, find_objects
from .model import Ensemble, UNet
from .preprocess import masked_smooth
from .simulate import make_example

MEMBERS, STEPS, BATCH, CROP = 5, 800, 16, 96
N_TRAIN, N_CAL, N_TEST = 240, 60, 60


def fit_member(args):
    seed, data_path = args
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    rng = np.random.default_rng(1000 + seed)
    d = np.load(data_path)
    X, Y, M = d["x"], d["y"], d["m"]
    plume_cells = [np.argwhere(y) for y in Y]
    net = UNet()
    opt = torch.optim.AdamW(net.parameters(), 3e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 6e-3, total_steps=STEPS)
    losses = []
    for _ in range(STEPS):
        xs, ys, ms = [], [], []
        for _ in range(BATCH):
            i = rng.integers(len(X))
            spots = plume_cells[i] if rng.random() < 0.5 and len(plume_cells[i]) else np.argwhere(M[i])
            cy, cx = spots[rng.integers(len(spots))] - rng.integers(10, CROP - 10, 2)
            cy, cx = np.clip(cy, 0, C.NY - CROP), np.clip(cx, 0, C.NX - CROP)
            s = np.s_[cy:cy + CROP, cx:cx + CROP]
            xs.append(X[i][(slice(None), *s)]); ys.append(Y[i][s]); ms.append(M[i][s])
        x, y, m = (torch.from_numpy(np.stack(a)).float() for a in (xs, ys, ms))
        loss = (F.binary_cross_entropy_with_logits(net(x), y, reduction="none") * m).sum() / m.sum()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        losses.append(loss.item())
    return seed, net.state_dict(), float(np.mean(losses[-50:]))


def average_precision(score, y):
    y = y[np.argsort(-score)]
    tp = np.cumsum(y)
    return float((tp / np.arange(1, len(y) + 1))[y > 0].mean())


def is_plume(o, label):
    return (label[tuple(o["cells"].T)] > 0).mean() >= 0.3


def score_objects(per_scene, examples):
    """Object-level precision, recall and F1."""
    tp = n = found = total = 0
    for objs, e in zip(per_scene, examples):
        n += len(objs)
        tp += sum(is_plume(o, e["label"]) for o in objs)
        hit = {int(i) for o in objs for i in np.unique(e["label"][tuple(o["cells"].T)]) if i}
        found += len(hit)
        total += len(e["plumes"])
    p, r = tp / max(n, 1), found / max(total, 1)
    return {"precision": p, "recall": r, "f1": 2 * p * r / max(p + r, 1e-9), "detections": n, "plumes": total}


def objects_for(e, score, threshold):
    return find_objects(score, threshold, e["anom"], e["u"], e["v"], e["albedo"], e["epi"], e["ale"])


def main_plume_rate(o, e):
    ids = e["label"][tuple(o["cells"].T)]
    ids = ids[ids > 0]
    return e["plumes"][np.bincount(ids).argmax() - 1]["q"] if len(ids) else None


def reliability(p, y, bins):
    out = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        k = (p >= lo) & (p < hi)
        if k.sum() >= 10:
            out.append({"predicted": float(p[k].mean()), "observed": float(y[k].mean()), "n": int(k.sum())})
    return out


def ece(rel):
    n = sum(b["n"] for b in rel)
    return float(sum(b["n"] * abs(b["predicted"] - b["observed"]) for b in rel) / n)


def train_all(pool, tr, t0):
    tmp = C.DATA / "train_tmp.npz"
    np.savez(tmp, x=np.stack([e["x"] for e in tr]), y=np.stack([e["label"] > 0 for e in tr]),
             m=np.stack([e["mask"] for e in tr]))
    nets = []
    for seed, sd, loss in pool.map(fit_member, [(s, tmp) for s in range(MEMBERS)]):
        net = UNet()
        net.load_state_dict(sd)
        nets.append(net)
        print(f"network {seed + 1}/{MEMBERS} trained, loss {loss:.4f}, {time.time() - t0:.0f}s", flush=True)
    os.unlink(tmp)
    return nets


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--calibrate-only", action="store_true")
    reuse = parser.parse_args().calibrate_only
    t0 = time.time()
    days = sorted(C.GRIDS.glob("*.npz"))
    split = {"train": (days[:6], 0 if reuse else N_TRAIN, 0), "cal": (days[6:8], N_CAL, 10_000), "test": (days[8:], N_TEST, 20_000)}
    C.MODELS.mkdir(exist_ok=True)
    with ProcessPoolExecutor(5) as pool:
        data = {k: list(pool.map(make_example, [(ds[i % len(ds)], base + i) for i in range(n)], chunksize=8))
                for k, (ds, n, base) in split.items()}
        print(f"simulated scenes ready, {time.time() - t0:.0f}s", flush=True)
        nets = Ensemble.load().nets if reuse else train_all(pool, data["train"], t0)
    ens = Ensemble(nets)

    # --- calibration scenes: temperature, thresholds, confidence, emission rate
    cal = data["cal"]
    logit = [ens.logits(e["x"])[:, e["mask"]] for e in cal]
    L, Y = np.concatenate(logit, 1), np.concatenate([e["label"][e["mask"]] > 0 for e in cal])

    def nll(t):
        p = (1 / (1 + np.exp(-L / t))).mean(0).clip(1e-6, 1 - 1e-6)
        return -np.where(Y, np.log(p), np.log(1 - p)).mean()

    ens.temperature = float(minimize_scalar(nll, bounds=(0.3, 3), method="bounded").x)
    for e in cal + data["test"]:
        e["prob"], e["ale"], e["epi"] = ens.predict(e["x"], e["mask"])
        # Baseline: the usual rule, smoothed anomaly divided by scene noise.
        sm = masked_smooth(np.nan_to_num(e["anom"]), e["mask"], 0.7)[0]
        e["z"] = np.where(e["mask"], sm / (1.4826 * np.median(np.abs(sm[e["mask"]]))), np.nan)

    def best_threshold(key, options):
        f1 = [score_objects([objects_for(e, e[key], t) for e in cal], cal)["f1"] for t in options]
        return float(options[int(np.argmax(f1))])

    thr = best_threshold("prob", np.arange(0.1, 0.75, 0.05))
    thr_z = best_threshold("z", np.arange(1.5, 7, 0.5))

    # The app also shows weaker candidates, so confidence is fitted on them too.
    show = round(min(thr, 0.25), 3)
    objs = [(o, e) for e in cal for o in objects_for(e, e["prob"], show)]
    A = np.stack([confidence_inputs(o) for o, _ in objs])
    y = np.array([is_plume(o, e["label"]) for o, e in objs], float)

    def loss(w):
        z = A @ w
        return (np.logaddexp(0, z) - y * z).mean() + 0.002 * (w[1:] ** 2).sum()

    coef = minimize(loss, np.zeros(A.shape[1])).x
    pairs = [(np.log(o["raw_rate"]), np.log(main_plume_rate(o, e))) for o, e in objs if is_plume(o, e["label"])]
    a, b = np.array(pairs).T
    slope, intercept = np.polyfit(a, b, 1)
    err = np.quantile(b - slope * a - intercept, [0.05, 0.95])
    calib = {"temperature": ens.temperature, "threshold": show, "best_f1_threshold": thr,
             "baseline_threshold": thr_z, "confidence_coef": coef.tolist(),
             "rate_slope": float(slope), "rate_intercept": float(intercept), "rate_error_90": err.tolist()}

    # --- test scenes: measured once, with everything above frozen
    test = data["test"]
    yt = np.concatenate([e["label"][e["mask"]] > 0 for e in test])
    pt = np.concatenate([e["prob"][e["mask"]] for e in test])
    zt = np.concatenate([e["z"][e["mask"]] for e in test])
    tobj = [(o, e) for e in test for o in add_confidence_and_rate(objects_for(e, e["prob"], show), calib)]
    conf = np.array([o["confidence"] for o, _ in tobj])
    true = np.array([is_plume(o, e["label"]) for o, e in tobj], float)
    rates = [(o, main_plume_rate(o, e)) for o, e in tobj if is_plume(o, e["label"])]
    size = []
    for lo, hi in ((8, 25), (25, 50), (50, 100), (100, 250)):
        hit = n = 0
        for e in test:
            found = {int(i) for o in objects_for(e, e["prob"], thr) for i in np.unique(e["label"][tuple(o["cells"].T)])}
            for pl in e["plumes"]:
                if lo <= pl["q"] < hi:
                    n += 1; hit += pl["id"] in found
        size.append({"range": f"{lo}-{hi}", "recall": hit / max(n, 1), "n": n})
    rel = reliability(conf, true, np.linspace(0, 1.0001, 8))
    metrics = {
        "data": "simulated plumes on real cloud, terrain, albedo and wind from held-out days",
        "scenes": {"train": N_TRAIN, "cal": N_CAL, "test": N_TEST},
        "cell_average_precision": {"model": average_precision(pt, yt), "baseline": average_precision(zt, yt),
                                   "chance": float(yt.mean())},
        "objects": {"model": score_objects([objects_for(e, e["prob"], thr) for e in test], test),
                    "baseline": score_objects([objects_for(e, e["z"], thr_z) for e in test], test)},
        "recall_by_rate_t_h": size,
        "confidence_reliability": rel, "confidence_ece": ece(rel),
        "rate_interval_coverage": float(np.mean([o["rate_low"] <= q <= o["rate_high"] for o, q in rates])),
        "rate_median_error_factor": float(np.exp(np.median([abs(np.log(o["rate"] / q)) for o, q in rates]))),
        "seconds": round(time.time() - t0),
    }
    ens.save()
    (C.MODELS / "calibration.json").write_text(json.dumps(calib, indent=2))
    (C.MODELS / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(calib)); print(json.dumps(metrics, indent=1))


if __name__ == "__main__":
    main()
