"""Download Sentinel-5P methane files, crop them to the region, and grid them.

    python -m methane.ingest --start 2026-03-01 --days 10 --max-files 15

Source: public AWS archive of the ESA/Copernicus L2 CH4 product (no account).
Each raw file is deleted once its cropped pixels are saved.
"""
import argparse
import re
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta

import h5py
import numpy as np
import requests

from . import config as C
from .preprocess import BG_SIGMA, masked_smooth

BUCKET = "https://meeo-s5p.s3.amazonaws.com"
NS = {"s": "http://s3.amazonaws.com/doc/2006-03-01/"}
CENTER_LON = (C.LON_MIN + C.LON_MAX) / 2

FIELDS = {
    "xch4": "PRODUCT/methane_mixing_ratio_bias_corrected",
    "precision": "PRODUCT/methane_mixing_ratio_precision",
    "qa": "PRODUCT/qa_value",
    "lat": "PRODUCT/latitude",
    "lon": "PRODUCT/longitude",
    "albedo": "PRODUCT/SUPPORT_DATA/DETAILED_RESULTS/surface_albedo_SWIR",
    "aerosol": "PRODUCT/SUPPORT_DATA/DETAILED_RESULTS/aerosol_optical_thickness_SWIR",
    "u": "PRODUCT/SUPPORT_DATA/INPUT_DATA/eastward_wind",
    "v": "PRODUCT/SUPPORT_DATA/INPUT_DATA/northward_wind",
    "altitude": "PRODUCT/SUPPORT_DATA/INPUT_DATA/surface_altitude",
    "pressure": "PRODUCT/SUPPORT_DATA/INPUT_DATA/surface_pressure",
}


def list_day(day: date) -> list[dict]:
    r = requests.get(BUCKET, params={"list-type": 2, "prefix": f"OFFL/L2__CH4___/{day:%Y/%m/%d}/"}, timeout=60)
    r.raise_for_status()
    out = []
    for item in ET.fromstring(r.content).findall("s:Contents", NS):
        key = item.find("s:Key", NS).text
        m = re.search(r"CH4____(\d{8}T\d{6})_(\d{8}T\d{6})_(\d+)", key)
        if not m or not key.endswith(".nc"):
            continue
        t0, t1 = (datetime.strptime(x, "%Y%m%dT%H%M%S") for x in m.groups()[:2])
        mid = t0 + (t1 - t0) / 2
        # The satellite crosses at about 13:30 local solar time, so the time in
        # UTC gives the longitude it is flying over.
        lon = (13.5 - (mid.hour + mid.minute / 60)) * 15
        out.append({"key": key, "size": int(item.find("s:Size", NS).text), "day": day,
                    "orbit": m.group(3), "offset": abs(lon - CENTER_LON)})
    return sorted(out, key=lambda f: f["offset"])


def choose(days: list[date], max_files: int) -> list[dict]:
    """Best pass for every day first, then the most useful second passes."""
    listed = [list_day(d) for d in days]
    first = [f[0] for f in listed if f]
    second = sorted((f[1] for f in listed if len(f) > 1), key=lambda f: f["offset"])
    return sorted((first + second)[:max_files], key=lambda f: f["key"])


def read_var(h5, path):
    ds = h5[path]
    raw = ds[0]
    x = raw.astype("float32")
    if "_FillValue" in ds.attrs:
        x[raw == ds.attrs["_FillValue"][0]] = np.nan
    return x * float(np.ravel(ds.attrs.get("scale_factor", 1))[0]) + float(np.ravel(ds.attrs.get("add_offset", 0))[0])


def crop(nc_path) -> dict:
    with h5py.File(nc_path, "r") as h5:
        d = {k: read_var(h5, p) for k, p in FIELDS.items()}
    d["row"] = np.broadcast_to(np.arange(d["lat"].shape[1]), d["lat"].shape)
    keep = ((d["lat"] >= C.LAT_MIN) & (d["lat"] < C.LAT_MAX) & (d["lon"] >= C.LON_MIN)
            & (d["lon"] < C.LON_MAX) & np.isfinite(d["xch4"]))
    return {k: v[keep] for k, v in d.items()}


def download(f: dict):
    path = C.RAW / f["key"].rsplit("/", 1)[1]
    with requests.get(f"{BUCKET}/{f['key']}", stream=True, timeout=120) as r:
        r.raise_for_status()
        with open(path, "wb") as fh:
            for chunk in r.iter_content(1 << 20):
                fh.write(chunk)
    if path.stat().st_size != f["size"]:
        path.unlink()
        raise IOError(f"incomplete download: {path.name}")
    return path


def cell_index(d):
    iy = ((d["lat"] - C.LAT_MIN) / C.RES).astype(int).clip(0, C.NY - 1)
    ix = ((d["lon"] - C.LON_MIN) / C.RES).astype(int).clip(0, C.NX - 1)
    return iy * C.NX + ix


def destripe(d: dict) -> dict:
    """Remove the constant offset of each detector row (TROPOMI striping).

    The offset is the median anomaly over all soundings of a row in this pass.
    A plume touches only a few soundings of a row, so the median ignores it.
    """
    flat, n = cell_index(d), C.NY * C.NX
    cnt = np.maximum(np.bincount(flat, minlength=n), 1)
    grid = {k: np.where(np.bincount(flat, minlength=n) > 0,
                        np.bincount(flat, d[k], minlength=n) / cnt, np.nan).reshape(C.NY, C.NX)
            for k in ("xch4", "altitude")}
    mask = np.isfinite(grid["xch4"])
    bg, _ = masked_smooth(grid["xch4"], mask, BG_SIGMA)
    res = d["xch4"] - bg.ravel()[flat]
    fixed = d["xch4"].copy()
    for row in np.unique(d["row"]):
        i = d["row"] == row
        if i.sum() >= 30:
            fixed[i] -= np.median(res[i])
    return {**d, "xch4": fixed}


def grid_day(swaths: list[dict]) -> dict:
    """Average good-quality soundings of one day onto the regular grid."""
    good = []
    for s in swaths:
        ok = s["qa"] > C.QA_MIN
        if ok.any():
            good.append(destripe({k: v[ok] for k, v in s.items()}))
    d = {k: np.concatenate([s[k] for s in good]) for k in good[0]}
    flat = cell_index(d)
    n = np.bincount(flat, minlength=C.NY * C.NX)
    out = {"count": n.reshape(C.NY, C.NX).astype("int16")}
    for k in ("xch4", "precision", "albedo", "aerosol", "u", "v", "altitude", "pressure"):
        x = d[k]
        good = np.isfinite(x)
        total = np.bincount(flat[good], x[good], minlength=n.size)
        cnt = np.bincount(flat[good], minlength=n.size)
        with np.errstate(invalid="ignore", divide="ignore"):
            out[k] = (total / cnt).reshape(C.NY, C.NX).astype("float32")
    return out


def fetch(f: dict) -> str:
    out = C.SWATHS / f"{f['day']}_{f['orbit']}.npz"
    if out.exists():
        return f"{out.name}: already here"
    path = download(f)
    try:
        d = crop(path)
        np.savez_compressed(out, **d)
    finally:
        path.unlink()
    return f"{out.name}: {d['lat'].size} soundings over the region"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--start", type=date.fromisoformat, default=date(2026, 3, 1))
    p.add_argument("--days", type=int, default=10)
    p.add_argument("--max-files", type=int, default=15)
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    for folder in (C.RAW, C.SWATHS, C.GRIDS):
        folder.mkdir(parents=True, exist_ok=True)

    days = [a.start + timedelta(i) for i in range(a.days)]
    files = choose(days, a.max_files)
    print(f"{len(files)} files, {sum(f['size'] for f in files) / 1e6:.0f} MB")
    for f in files:
        print(f["key"].rsplit("/", 1)[1], f"{f['size'] / 1e6:.0f} MB")
    if a.dry_run:
        return
    with ThreadPoolExecutor(4) as pool:
        for msg in pool.map(fetch, files):
            print(msg, flush=True)
    for day in days:
        parts = [dict(np.load(p)) for p in sorted(C.SWATHS.glob(f"{day}_*.npz"))]
        if parts:
            g = grid_day(parts)
            np.savez_compressed(C.GRIDS / f"{day}.npz", **g)
            print(day, f"cells with data: {(g['count'] > 0).mean():.1%}  mean XCH4 {np.nanmean(g['xch4']):.0f} ppb")


if __name__ == "__main__":
    main()
