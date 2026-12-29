"""Needs the pipeline to have been run once."""
import pytest
from fastapi.testclient import TestClient

from methane import config as C
from methane.api import app

pytestmark = pytest.mark.skipif(not (C.DATA / "methane.db").exists(), reason="run methane.pipeline first")
api = TestClient(app)


def test_scenes_and_hotspots_agree():
    days = {s["day"] for s in api.get("/api/scenes").json()}
    spots = api.get("/api/hotspots").json()
    assert days and spots
    for h in spots:
        assert len(h["detections"]) == h["days_detected"]
        assert h["days_detected"] + h["days_clear"] + h["days_no_data"] == len(days)
        assert h["persistence_low"] <= h["persistence"] <= h["persistence_high"]
        for d in h["detections"]:
            assert d["day"] in days and 0 <= d["confidence"] <= 1 and d["rate_low"] < d["rate"] < d["rate_high"]


def test_layers_and_point():
    day = api.get("/api/scenes").json()[0]["day"]
    r = api.get(f"/api/layers/{day}/anomaly.png")
    assert r.status_code == 200 and r.content[:4] == b"\x89PNG"
    assert set(api.get("/api/point", params={"day": day, "lat": 23, "lon": 72}).json()) >= {"anomaly", "probability"}


@pytest.mark.parametrize("url", ["/api/layers/1999-01-01/anomaly.png", "/api/layers/2026-03-01/nope.png",
                                 "/api/layers/..%2Fgrids/anomaly.png"])
def test_bad_layers_are_404(url):
    assert api.get(url).status_code == 404


def test_csv():
    lines = api.get("/api/detections.csv", params={"min_confidence": 0.5}).text.splitlines()
    assert lines[0].startswith("id,hotspot_id,day")


def test_validation_matches_current_hotspots():
    v = api.get("/api/validation").json()
    if v is None:
        pytest.skip("run methane.validate first")
    ids = {str(h["id"]) for h in api.get("/api/hotspots").json() if h["max_confidence"] >= v["min_confidence"]}
    assert set(v["hotspots"]) == ids
    assert v["match"]["all"]["matched"] == sum(h["plumes"] > 0 for h in v["hotspots"].values())
