"""Run the trained model on every real scene and fill the database.

    python -m methane.pipeline      (then: python -m methane.validate)
"""
import json

import numpy as np

from . import config as C
from .db import Base, Detection, Hotspot, Scene, Session, engine
from .detect import add_confidence_and_rate, find_objects
from .model import Ensemble
from .places import describe
from .preprocess import features, fill_wind
from .track import build_tracks, history, pattern, persistence

LAYERS = C.DATA / "layers"
DETECTION_FIELDS = ("day lat lon confidence epistemic aleatoric mean_ppb peak_ppb rate rate_low rate_high area_km2 "
                    "n_cells wind_speed wind_u wind_v albedo_corr surface_flag cells").split()


def main():
    cal = json.loads((C.MODELS / "calibration.json").read_text())
    model = Ensemble.load()
    LAYERS.mkdir(exist_ok=True)
    scenes, masks, detections = [], {}, []
    for path in sorted(C.GRIDS.glob("*.npz")):
        s = dict(np.load(path))
        x, anom, mask = features(s)
        prob, ale, epi = model.predict(x, mask)
        u, v = fill_wind(s)
        objs = add_confidence_and_rate(
            find_objects(prob, cal["threshold"], anom, u, v, s["albedo"], epi, ale, C.LATS), cal)
        for o in objs:
            # Real methane should not follow surface brightness; flag it if it does.
            o["surface_flag"] = int(abs(o["albedo_corr"]) > 0.6)
            o["day"] = path.stem
            o["lat"] = float(C.LAT_MIN + (o["iy"] + 0.5) * C.RES)
            o["lon"] = float(C.LON_MIN + (o["ix"] + 0.5) * C.RES)
            o["cells"] = o["cells"].tolist()
        detections += objs
        masks[path.stem] = mask
        np.savez_compressed(LAYERS / path.name, xch4=s["xch4"], anomaly=anom, probability=prob,
                            uncertainty=ale + epi, aleatoric=ale, epistemic=epi)
        scenes.append(Scene(day=path.stem, coverage=float(mask.mean()), mean_xch4=float(np.nanmean(s["xch4"])),
                            noise_ppb=float(1.4826 * np.nanmedian(np.abs(anom))), soundings=int(s["count"].sum())))
        print(path.stem, len(objs), "candidates,", sum(o["confidence"] >= 0.7 for o in objs), "high confidence")

    tracks = sorted(build_tracks(detections), key=lambda t: (-len(t), -t[0]["confidence"]))
    Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)
    with Session.begin() as db:
        db.add_all(scenes)
        db.flush()
        for t in tracks:
            hist = history(t, masks)
            mean, lo, hi = persistence(t, hist)
            n = {k: sum(h["status"] == k for h in hist) for k in ("detected", "clear", "no_data")}
            db.add(Hotspot(lat=t[0]["lat"], lon=t[0]["lon"], place=describe(t[0]["lat"], t[0]["lon"]),
                           pattern=pattern(len(t)), days_detected=n["detected"], days_clear=n["clear"],
                           days_no_data=n["no_data"], max_confidence=t[0]["confidence"], persistence=mean,
                           persistence_low=lo, persistence_high=hi, history=hist,
                           detections=[Detection(**{k: d[k] for k in DETECTION_FIELDS}) for d in t]))
    # Hotspot numbers have changed, so an older comparison no longer applies.
    (C.DATA / "validation.json").unlink(missing_ok=True)
    print(f"{len(detections)} detections in {len(tracks)} hotspots")


if __name__ == "__main__":
    main()
