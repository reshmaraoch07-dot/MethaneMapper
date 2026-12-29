import numpy as np
import pandas as pd
import pytest

from methane import config as C
from methane.detect import find_objects
from methane.ingest import destripe
from methane.places import describe
from methane.preprocess import anomaly, drop_bad_surface
from methane.simulate import plume_ppb
from methane.track import build_tracks, history, persistence
from methane.validate import plumes_near, published_clusters

SHAPE = (80, 80)


def test_plume_carries_the_right_mass_downwind():
    # Flux through a line across the plume (22 km downwind, before it fades out) must equal the source rate.
    rng = np.random.default_rng(0)
    e = plume_ppb(100, 4, 0, 40, 10, SHAPE, rng)
    line = e[:, 12].sum() * C.KG_M2_PER_PPB * C.CELL_KM * 1000 * 4  # kg/s
    assert line * 3.6 == pytest.approx(100, rel=0.15)
    assert e[:, 5].sum() < 0.05 * e[:, 12].sum()  # nothing upwind


def test_anomaly_finds_a_bump_and_ignores_a_gradient():
    yy, xx = np.mgrid[0:80, 0:80]
    x = (1900 + 0.2 * xx).astype("float32")
    x[40:43, 40:43] += 50
    x[:, 60:64] = np.nan
    a, mask = anomaly(x, np.zeros(SHAPE))
    assert a[41, 41] > 35
    assert abs(a[20, 30]) < 3
    assert np.isnan(a[0, 61]) and not mask[0, 61]


def test_destripe_removes_row_offset_and_keeps_a_plume():
    rng = np.random.default_rng(1)
    along, row = np.mgrid[0:200, 0:60]
    d = {"lat": 15 + along * 0.05, "lon": 75 + row * 0.07, "row": row, "altitude": np.zeros(row.shape),
         "xch4": 1900 + rng.normal(0, 3, row.shape)}
    d["xch4"][:, 30] += 15
    d["xch4"][100:106, 10:14] += 40
    out = destripe({k: v.ravel() for k, v in d.items()})["xch4"].reshape(row.shape)
    assert abs(np.median(out[:, 30]) - np.median(out[:, 45])) < 3
    assert out[100:106, 10:14].mean() - np.median(out) > 30


def test_find_objects_groups_cells_and_drops_specks():
    score = np.zeros(SHAPE)
    score[10:13, 10:13] = 0.9
    score[50, 50] = 0.9
    flat = np.zeros(SHAPE)
    objs = find_objects(score, 0.5, np.where(score > 0, 30.0, 0), flat + 3, flat, flat, flat, flat)
    assert len(objs) == 1
    assert objs[0]["n_cells"] == 9 and objs[0]["iy"] == pytest.approx(11)


def det(day, lat, lon, conf=0.9):
    return {"day": day, "lat": lat, "lon": lon, "confidence": conf}


def test_tracks_link_nearby_days_only():
    t = build_tracks([det("d1", 20, 75), det("d2", 20.1, 75.1, 0.8), det("d2", 25, 80), det("d1", 20.2, 75.0, 0.7)])
    assert sorted(len(x) for x in t) == [1, 1, 2]


def test_cloudy_days_widen_the_interval_but_clear_days_lower_it():
    seen, cloud = np.ones((C.NY, C.NX), bool), np.zeros((C.NY, C.NX), bool)
    track = [det("d1", 20, 75), det("d2", 20, 75)]
    cloudy = history(track, {"d1": seen, "d2": seen, "d3": cloud, "d4": cloud})
    clear = history(track, {"d1": seen, "d2": seen, "d3": seen, "d4": seen})
    assert [h["status"] for h in cloudy] == ["detected", "detected", "no_data", "no_data"]
    pc, pl = persistence(track, cloudy), persistence(track, clear)
    assert pc[0] > pl[0]
    assert pc[2] - pc[1] > 0.4


def test_place_names():
    assert describe(28.61, 77.21) == "Near Delhi"
    assert describe(29.2, 77.21).endswith("N of Delhi")


def test_dark_wet_ground_and_its_edges_are_dropped():
    alb = np.full(SHAPE, 0.25)
    alb[30:34, 30:34] = 0.04
    out = drop_bad_surface({"xch4": np.full(SHAPE, 1900.0), "albedo": alb})["xch4"]
    assert np.isnan(out[31, 31]) and np.isnan(out[31, 35])
    assert np.isfinite(out[31, 45])


def test_published_plume_matching():
    ref = pd.DataFrame({"lat": [20.0] * 6 + [25.0], "lon": [75.0] * 6 + [80.0], "estimated_source_type": ["Coal"] * 7})
    assert plumes_near([20.3, 20.5, 25.0], [75.0, 75.0, 80.0], ref).tolist() == [6, 0, 1]  # 33 km, 56 km, 0 km
    found = published_clusters(ref)
    assert len(found) == 1 and found[0]["plumes"] == 6
