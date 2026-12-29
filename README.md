# Methane Watch India (IOMP-198)

AI-based satellite methane hotspot detection with spatiotemporal uncertainty.
It uses 10 days of real Sentinel-5P data (1-10 March 2026) over India and its neighbours.

## Run it

Double-click `start.bat`, or:

    .venv\Scripts\python -m uvicorn methane.api:app --app-dir backend --port 8000

Then open http://localhost:8000.

**On a new computer:** install Python 3.11 from python.org, then double-click `setup.bat` once (it downloads the
Python libraries and takes a few minutes). After that, use `start.bat`. The website is already built and the data and
trained model are included, so nothing else is needed. The map background needs internet.

Only to change the website: install Node.js, then run `npm install` and `npm run build` inside `frontend`.

## Rebuild everything

Run these inside `backend`, using `..\.venv\Scripts\python`:

| Command | What it does | Time |
|---|---|---|
| `python -m methane.ingest --start 2026-03-01 --days 10 --max-files 15` | Download (about 1 GB), crop and grid satellite files | 2-3 min |
| `python -m methane.train` | Train and test the AI on simulated plumes | 13 min |
| `python -m methane.train --calibrate-only` | Redo calibration and testing only | 1-2 min |
| `python -m methane.pipeline` | Detect and track hotspots, fill the database | seconds |
| `python -m methane.validate` | Compare hotspots with published plumes | seconds |
| `python -m pytest` | Run the tests | seconds |

Restart the API after running the pipeline. For another region, change the bounds in `backend/methane/config.py`.

## How it works

    Sentinel-5P files -> ingest -> preprocess -> 5 U-Nets -> detect -> track -> SQLite -> FastAPI -> React + Leaflet

| File in `backend/methane` | Job |
|---|---|
| `ingest.py` | Download, keep good-quality readings, remove detector stripes, average to a 0.1 degree grid |
| `preprocess.py` | Remove unreliable ground, subtract the local background |
| `simulate.py` | Make training scenes with known plumes on real cloud, terrain, brightness and wind |
| `model.py`, `train.py` | U-Net ensemble, training, calibration, testing |
| `detect.py` | Group cells into hotspots; confidence and emission rate |
| `track.py` | Link hotspots across days; persistence with a 90% range |
| `validate.py` | Compare with published plumes and with random points |
| `db.py`, `pipeline.py`, `api.py` | Storage, processing, web API |

SQLite is the default. For PostgreSQL, install `psycopg2-binary` and set `DATABASE_URL`
(for example `postgresql://user:password@localhost/methane`) before running the pipeline and API.
PostgreSQL has not been tested.

## Results on held-out simulated scenes

| | AI model | Simple threshold rule |
|---|---|---|
| Precision | 93% | 79% |
| Recall | 82% | 53% |
| F1 | 0.87 | 0.63 |

- Recall is 46% for 8-25 t/h leaks and 99% for 100-250 t/h leaks.
- Confidence is off by 3.9 percentage points on average (expected calibration error).
- 90% emission-rate ranges contained the true rate 90% of the time.

**These are not accuracy figures for real leaks.** No complete list of real leaks exists to test against.
The simulator uses the same plume formula for training and testing, so real performance is probably lower.

## Real-world check against published plumes

Reference: 2021 TROPOMI plume list of Schuit et al. 2023 (https://doi.org/10.5281/zenodo.8087134, CC BY 4.0),
in `data/reference`. A match is a published plume within 40 km. Hotspots with 50% confidence or more are used.

| | Matched | Random points nearby | Random points anywhere |
|---|---|---|---|
| All hotspots | 33 of 53 (62%) | 24% | 19% |
| Seen on 2+ days | 15 of 19 (79%) | 27% | 19% |

- The gap also holds at 20, 30 and 60 km (all hotspots: 42%, 57%, 68%; nearby random points: 11%, 17%, 36%).
- In the other direction, 15 of the 31 visible places with five or more 2021 plumes were found (48%). Missed ones include
  the Assam oil fields, Dhanbad coal area and Kanpur. Ahmedabad counts as missed because our hotspot is 44 km away.
- The three suspicious hotspots around the Rann of Kutch match nothing, which fits them being false.
- The same satellite made both lists, so they can share errors, and they are five years apart. A match supports a
  location; it does not prove a leak in March 2026.

## Limits

- One pixel is about 5.5 x 7 km. Results are areas to investigate, not confirmed leaks or exact sites.
- Spread-out sources (rice fields, wetlands, cattle) are mostly treated as background.
- Cloud and water leave gaps: only 11-22% of the map had usable readings on any day.
- A "visible, nothing found" day can still have a small leak that the model missed.
- The unreliable-surface filter was added after a false hotspot was found near the Rann of Kutch, by looking at
  the real results. The five networks were trained just before it was added; calibration and testing were
  redone after. The test scenes have therefore been used twice.

Contains modified Copernicus Sentinel data 2026. Map data (c) OpenStreetMap contributors.
