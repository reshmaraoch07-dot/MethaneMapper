"""Compare our hotspots with methane plumes published by other scientists.

    python -m methane.validate        (run after methane.pipeline)

Reference: Schuit et al. 2023, all plumes detected with TROPOMI in 2021
(doi.org/10.5281/zenodo.8087134, CC BY 4.0). A match is a published plume
within 40 km, the distance the app already uses for "same hotspot".

Plumes are common in this region, so some matches happen by luck. Two kinds of
random points measure that: anywhere the satellite could see, and 100-300 km
from each real hotspot (same part of the country, wrong place).
"""
import json

import numpy as np
import pandas as pd
from sqlalchemy import select

from . import config as C
from .db import Hotspot, Session
from .places import describe, distance_km
from .track import LINK_KM

REFERENCE = C.DATA / "reference" / "schuit2023_tropomi_plumes_2021.csv"
MIN_CONFIDENCE = 0.5
RUNS = 2000
CLUSTER_PLUMES = 5


def load_reference():
    r = pd.read_csv(REFERENCE)
    pad = 0.5  # keep plumes just outside the map so edge hotspots are treated fairly
    return r[r.lat.between(C.LAT_MIN - pad, C.LAT_MAX + pad) & r.lon.between(C.LON_MIN - pad, C.LON_MAX + pad)]


def plumes_near(lat, lon, ref):
    """Number of published plumes within the match distance of each point."""
    lat, lon = np.atleast_1d(lat), np.atleast_1d(lon)
    return (distance_km(lat[:, None], lon[:, None], ref.lat.values, ref.lon.values) <= LINK_KM).sum(1)


def published_clusters(ref):
    """Places with several published plumes: repeatedly take the densest spot."""
    left, out = ref, []
    while len(left):
        n = plumes_near(left.lat.values, left.lon.values, left)
        i = int(n.argmax())
        if n[i] < CLUSTER_PLUMES:
            break
        near = distance_km(left.lat.values[i], left.lon.values[i], left.lat.values, left.lon.values) <= LINK_KM
        g = left[near]
        out.append({"lat": float(g.lat.median()), "lon": float(g.lon.median()), "plumes": len(g),
                    "type": g.estimated_source_type.mode()[0]})
        left = left[~near]
    return out


def main():
    rng = np.random.default_rng(0)
    ref = load_reference()
    with Session() as db:
        spots = [{"id": h.id, "lat": h.lat, "lon": h.lon, "place": h.place, "days": h.days_detected,
                  "flag": any(d.surface_flag for d in h.detections)}
                 for h in db.scalars(select(Hotspot).where(Hotspot.max_confidence >= MIN_CONFIDENCE))]
    lat, lon = (np.array([s[k] for s in spots]) for k in ("lat", "lon"))
    n = plumes_near(lat, lon, ref)

    seen = sum(np.isfinite(np.load(p)["anomaly"]).astype(int) for p in sorted((C.DATA / "layers").glob("*.npz")))
    iy, ix = np.nonzero(seen)
    w = seen[iy, ix] / seen[iy, ix].sum()
    cell_n = plumes_near(C.LATS[iy], C.LONS[ix], ref)
    anywhere = cell_n[rng.choice(len(iy), (RUNS, len(spots)), p=w)] >= 1
    nearby = np.zeros((RUNS, len(spots)), bool)
    for j in range(len(spots)):
        d = distance_km(lat[j], lon[j], C.LATS[iy], C.LONS[ix])
        ring = (d >= 100) & (d <= 300)
        nearby[:, j] = rng.choice(cell_n[ring] >= 1, RUNS, p=w[ring] / w[ring].sum())

    days, flag = np.array([s["days"] for s in spots]), np.array([s["flag"] for s in spots])
    groups = {"all": days > 0, "repeat": days >= 2, "single": days == 1, "no_warning": ~flag, "warning": flag}
    match = {}
    for name, k in groups.items():
        got = (n[k] >= 1).mean()
        match[name] = {"hotspots": int(k.sum()), "matched": int((n[k] >= 1).sum()), "rate": float(got)}
        for null, m in (("anywhere", anywhere), ("nearby", nearby)):
            r = m[:, k].mean(1)
            match[name][null] = {"rate": float(r.mean()), "p": float((1 + (r >= got).sum()) / (1 + RUNS))}

    clusters = published_clusters(ref)
    for c in clusters:
        c["place"] = describe(c["lat"], c["lon"])
        near = distance_km(c["lat"], c["lon"], C.LATS[:, None], C.LONS[None, :]) <= 25
        c["days_visible"] = int(sum((np.isfinite(np.load(p)["anomaly"])[near].mean() >= 0.3)
                                    for p in sorted((C.DATA / "layers").glob("*.npz")))) if near.any() else 0
        c["found"] = bool((distance_km(c["lat"], c["lon"], lat, lon) <= LINK_KM).any())
    visible = [c for c in clusters if c["days_visible"] > 0]

    per_hotspot = {}
    for s, k in zip(spots, n):
        near = ref[distance_km(s["lat"], s["lon"], ref.lat.values, ref.lon.values) <= LINK_KM]
        per_hotspot[s["id"]] = {"plumes": int(k), "type": near.estimated_source_type.mode()[0] if k else None}
    out = {"source": "Schuit et al. 2023, TROPOMI plumes of 2021", "url": "https://doi.org/10.5281/zenodo.8087134",
           "radius_km": LINK_KM, "min_confidence": MIN_CONFIDENCE, "published_plumes": len(ref), "match": match,
           "clusters": {"total": len(clusters), "visible": len(visible), "found": sum(c["found"] for c in visible),
                        "list": clusters}, "hotspots": per_hotspot}
    (C.DATA / "validation.json").write_text(json.dumps(out, indent=1))
    for k, v in match.items():
        print(f"{k:11} {v['matched']}/{v['hotspots']} = {v['rate']:.0%}  random anywhere {v['anywhere']['rate']:.0%} "
              f"(p={v['anywhere']['p']:.4f})  random nearby {v['nearby']['rate']:.0%} (p={v['nearby']['p']:.4f})")
    print("published clusters:", len(clusters), "visible:", len(visible), "found:", sum(c["found"] for c in visible))
    for c in clusters:
        print(f"  {c['plumes']:3} {c['type']:15} {c['place']:38} visible {c['days_visible']:2} days  {'FOUND' if c['found'] else 'missed' if c['days_visible'] else 'not visible'}")
    for s, k in zip(spots, n):
        print(f"  #{s['id']} {s['place']}: {k} {per_hotspot[s['id']]['type'] or ''} {'(warning)' if s['flag'] else ''}")


if __name__ == "__main__":
    main()
