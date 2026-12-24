"""USGS ComCat access (FDSN event web service) with a local cache and provenance.

Mainshocks are selected by a fixed, written-down rule rather than by hand (see `select_mainshocks`), so the set of
sequences is reproducible and not chosen after looking at the results."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import time
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List

import numpy as np

API = "https://earthquake.usgs.gov/fdsnws/event/1/query"
FIELDS = ("id", "time", "latitude", "longitude", "depth", "mag", "magType", "place")


def query(cache: Path, **params) -> List[Dict]:
    """CSV query with on-disk cache. Returns rows with time as epoch milliseconds."""
    params = {"format": "csv", "orderby": "time-asc", **params}
    url = API + "?" + urllib.parse.urlencode(params)
    key = hashlib.sha256(url.encode()).hexdigest()[:16]
    path = Path(cache) / f"{key}.csv"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(4):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "aftershock-rate-audit/0.1 (research)"})
                raw = urllib.request.urlopen(req, timeout=120).read()
                break
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(5 * (attempt + 1))
        path.write_bytes(raw)
        prov = Path(cache) / "provenance.jsonl"
        with prov.open("a") as f:
            f.write(json.dumps({"url": url, "file": path.name, "sha256": hashlib.sha256(raw).hexdigest(),
                                "retrieved_utc": datetime.now(timezone.utc).isoformat()}) + "\n")
    rows = []
    for r in csv.DictReader(io.StringIO(path.read_text())):
        if not r.get("mag"):
            continue
        t = datetime.fromisoformat(r["time"].replace("Z", "+00:00"))
        rows.append({"id": r["id"], "time_ms": int(t.timestamp() * 1000), "lat": float(r["latitude"]),
                     "lon": float(r["longitude"]), "depth": float(r["depth"] or 0), "mag": float(r["mag"]),
                     "place": r.get("place", "")})
    return rows


def radius_km(m: float) -> float:
    """Search radius: twice the Wells and Coppersmith (1994) subsurface rupture length, at least 50 km."""
    return max(50.0, 2 * 10 ** (0.59 * m - 2.44))


def haversine_km(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    d = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon2 - lon1) / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(d))


def _iso(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")


def select_mainshocks(cache: Path, start="2000-01-01", end="2023-12-31", min_mag=6.5, max_depth=70.0,
                      before_days=30, after_days=60) -> List[Dict]:
    """All M>=min_mag events with depth <= max_depth, kept only if no event of equal or larger magnitude occurred
    within the search radius in the `before_days` before or the `after_days` after (so the event is the largest of
    its sequence and its aftershocks are not mixed with another mainshock's)."""
    big = query(cache, starttime=start, endtime=end, minmagnitude=min_mag)
    keep = []
    for ev in big:
        if ev["depth"] > max_depth:
            continue
        r = radius_km(ev["mag"])
        rivals = [o for o in big if o["id"] != ev["id"] and o["mag"] >= ev["mag"]
                  and -before_days * 864e5 <= o["time_ms"] - ev["time_ms"] <= after_days * 864e5
                  and haversine_km(ev["lat"], ev["lon"], o["lat"], o["lon"]) <= r]
        if not rivals:
            keep.append(ev)
    return keep


def aftershock_events(cache: Path, main: Dict, days: int = 60, min_mag: float = 4.5):
    """Times (days after the mainshock) and magnitudes of M>=min_mag events within the search radius, sorted by time."""
    rows = query(cache, starttime=_iso(main["time_ms"]), endtime=_iso(main["time_ms"] + int(days * 864e5)),
                 latitude=main["lat"], longitude=main["lon"], maxradiuskm=round(radius_km(main["mag"]), 1),
                 minmagnitude=min_mag)
    ev = [((r["time_ms"] - main["time_ms"]) / 864e5, r["mag"]) for r in rows if r["id"] != main["id"]]
    ev = sorted(e for e in ev if 0 < e[0] <= days)
    return np.array([e[0] for e in ev]), np.array([e[1] for e in ev])


def aftershocks(cache: Path, main: Dict, days: int = 60, min_mag: float = 4.5) -> np.ndarray:
    """Times (days after the mainshock) of M>=min_mag events within the search radius, excluding the mainshock."""
    rows = query(cache, starttime=_iso(main["time_ms"]), endtime=_iso(main["time_ms"] + int(days * 864e5)),
                 latitude=main["lat"], longitude=main["lon"], maxradiuskm=round(radius_km(main["mag"]), 1),
                 minmagnitude=min_mag)
    t = np.array([(r["time_ms"] - main["time_ms"]) / 864e5 for r in rows if r["id"] != main["id"]])
    return np.sort(t[(t > 0) & (t <= days)])
