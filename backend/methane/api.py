"""Web API.  Start with:  uvicorn methane.api:app --port 8000"""
import csv
import io
import json
from functools import lru_cache

import numpy as np
from fastapi import FastAPI, HTTPException, Query, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image
from sqlalchemy import select

from . import config as C
from .db import Detection, Hotspot, Scene, Session, to_dict

app = FastAPI(title="Methane hotspot API")

# name: (low, high, unit, colour stops)
BLUES = ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
ORANGES = ["#fde3d3", "#f9b48e", "#f47230", "#b84a12", "#6f2a07"]
LAYERS = {
    "anomaly": (-40, 40, "ppb", ["#1b64be", "#84b9f3", "#efefef", "#f29a9a", "#c4262a"]),
    "xch4": (1880, 2000, "ppb", BLUES),
    "probability": (0, 1, "", BLUES),
    "uncertainty": (0, 1, "bits", ORANGES),
}


@lru_cache(maxsize=16)
def load_layers(day):
    path = C.DATA / "layers" / f"{day}.npz"
    known = {p.stem for p in path.parent.glob("*.npz")}
    if day not in known:
        raise HTTPException(404, "No scene for that day")
    return dict(np.load(path))


def mercator_rows():
    """Rows of the lat/lon grid to use for each row of a Web Mercator image."""
    merc = lambda lat: np.log(np.tan(np.pi / 4 + np.radians(lat) / 2))
    n = C.NY * 2
    y = np.linspace(merc(C.LAT_MAX), merc(C.LAT_MIN), n + 1)
    lat = np.degrees(2 * np.arctan(np.exp((y[:-1] + y[1:]) / 2)) - np.pi / 2)
    return ((lat - C.LAT_MIN) / C.RES).astype(int).clip(0, C.NY - 1)


@lru_cache(maxsize=64)
def render(day, layer):
    lo, hi, _, stops = LAYERS[layer]
    z = load_layers(day)[layer][mercator_rows()].repeat(2, axis=1)
    t = np.clip((np.nan_to_num(z, nan=lo) - lo) / (hi - lo), 0, 1)
    rgb = np.array([[int(s[i:i + 2], 16) for i in (1, 3, 5)] for s in stops])
    at = np.linspace(0, 1, len(stops))
    img = np.stack([np.interp(t, at, rgb[:, c]) for c in range(3)] + [np.where(np.isfinite(z), 255, 0)], -1)
    buf = io.BytesIO()
    Image.fromarray(img.astype("uint8"), "RGBA").save(buf, "PNG")
    return buf.getvalue()


@app.get("/api/config")
def config():
    return {"bounds": [[C.LAT_MIN, C.LON_MIN], [C.LAT_MAX, C.LON_MAX]], "resolution": C.RES,
            "layers": {k: {"min": lo, "max": hi, "unit": u, "stops": s} for k, (lo, hi, u, s) in LAYERS.items()}}


@app.get("/api/scenes")
def scenes():
    with Session() as db:
        return [to_dict(s) for s in db.scalars(select(Scene).order_by(Scene.day))]


@app.get("/api/layers/{day}/{layer}.png")
def layer_png(day: str, layer: str):
    if layer not in LAYERS:
        raise HTTPException(404, "Unknown layer")
    return Response(render(day, layer), media_type="image/png")


@app.get("/api/point")
def point(day: str, lat: float = Query(ge=C.LAT_MIN, lt=C.LAT_MAX), lon: float = Query(ge=C.LON_MIN, lt=C.LON_MAX)):
    iy = min(int((lat - C.LAT_MIN) / C.RES), C.NY - 1)
    ix = min(int((lon - C.LON_MIN) / C.RES), C.NX - 1)
    vals = {k: float(v[iy, ix]) for k, v in load_layers(day).items()}
    return {k: (round(v, 3) if np.isfinite(v) else None) for k, v in vals.items()}


@app.get("/api/hotspots")
def hotspots():
    with Session() as db:
        out = []
        for h in db.scalars(select(Hotspot).order_by(Hotspot.id)):
            out.append({**to_dict(h), "detections": [to_dict(d) for d in h.detections]})
        return out


@app.get("/api/metrics")
def metrics():
    return json.loads((C.MODELS / "metrics.json").read_text())


@app.get("/api/validation")
def validation():
    """Comparison with published plumes, or null if methane.validate has not been run."""
    path = C.DATA / "validation.json"
    return json.loads(path.read_text()) if path.exists() else None


@app.get("/api/detections.csv")
def detections_csv(min_confidence: float = Query(0, ge=0, le=1)):
    with Session() as db:
        rows = db.execute(select(Detection, Hotspot.place).join(Hotspot).where(Detection.confidence >= min_confidence)
                          .order_by(Detection.day, Detection.confidence.desc())).all()
        buf = io.StringIO()
        names = [c.name for c in Detection.__table__.columns if c.name != "cells"]
        w = csv.writer(buf)
        w.writerow(names + ["place"])
        for d, place in rows:
            w.writerow([getattr(d, n) for n in names] + [place])
    return Response(buf.getvalue(), media_type="text/csv",
                    headers={"Content-Disposition": "attachment; filename=methane_detections.csv"})


# After `npm run build`, the API also serves the website itself.
dist = C.ROOT / "frontend" / "dist"
if dist.exists():
    app.mount("/", StaticFiles(directory=dist, html=True))
