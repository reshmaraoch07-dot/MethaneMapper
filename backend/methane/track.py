"""Follow hotspots across days, and say how sure we are that they persist."""
import numpy as np
from scipy.stats import beta

from . import config as C
from .places import distance_km

LINK_KM = 40        # detections this close on different days are the same hotspot
CLEAR_RADIUS_KM = 25
CLEAR_FRACTION = 0.3


def build_tracks(detections):
    """Greedy linking, strongest detections first, one per day per hotspot.

    `detections`: dicts with day, lat, lon, confidence. Returns lists of them.
    """
    tracks = []
    for d in sorted(detections, key=lambda d: -d["confidence"]):
        best, best_km = None, LINK_KM
        for t in tracks:
            if any(o["day"] == d["day"] for o in t):
                continue
            # t[0] is the strongest detection; it anchors the hotspot so that a
            # chain of neighbours cannot drift across the map.
            km = distance_km(d["lat"], d["lon"], t[0]["lat"], t[0]["lon"])
            if km < best_km:
                best, best_km = t, km
        if best is None:
            tracks.append([d])
        else:
            best.append(d)
    return tracks


def observed_fraction(mask, lat, lon):
    near = distance_km(lat, lon, C.LATS[:, None], C.LONS[None, :]) <= CLEAR_RADIUS_KM
    return float(mask[near].mean()) if near.any() else 0.0


def history(track, scenes):
    """Per day: detected, clear (looked, saw nothing) or no_data (cloud/no pass)."""
    by_day = {d["day"]: d for d in track}
    lat, lon = track[0]["lat"], track[0]["lon"]
    out = []
    for day, mask in scenes.items():
        frac = observed_fraction(mask, lat, lon)
        if day in by_day:
            status = "detected"
        else:
            status = "clear" if frac >= CLEAR_FRACTION else "no_data"
        out.append({"day": day, "status": status, "observed_fraction": round(frac, 3)})
    return out


def persistence(track, hist):
    """How often the hotspot is active when visible, with a 90% interval.

    Beta-Binomial model with a flat prior. A detection counts by its confidence,
    so a doubtful one adds partly to 'active' and partly to 'not active'. Cloudy
    days are left out: they widen the interval instead of counting as 'no leak'.
    """
    active = sum(d["confidence"] for d in track)
    inactive = len(track) - active + sum(h["status"] == "clear" for h in hist)
    a, b = 1 + active, 1 + inactive
    lo, hi = beta.ppf([0.05, 0.95], a, b)
    return float(a / (a + b)), float(lo), float(hi)


def pattern(n_detected):
    return "persistent" if n_detected >= 3 else "repeat" if n_detected == 2 else "single"
