"""Today's weather from Open-Meteo (free, no API key), mapped to the outfit rules' weather levels.

Your city is looked up once (geocoding) and saved in settings. The day's forecast is cached in the
closet folder, so a second visit the same day, or one without internet, reuses it. With no
forecast at all, the app asks for the weather instead.
"""

from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request
from datetime import date
from pathlib import Path

GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
TIMEOUT = 6
CACHE_HOURS = 3

# "Feels like" daytime temperature (C) -> sweep.outfits.WEATHER level; each bound is the lower edge.
LEVELS = [(27.0, "hot"), (21.0, "warm"), (14.0, "mild"), (7.0, "cool"), (-999.0, "cold")]


def _ssl_context():
    """Verified TLS. python.org's macOS Python has no CA certificates until "Install Certificates"
    is run, so prefer certifi's bundle when it is installed (it is, via requests)."""
    import ssl

    try:
        import certifi

        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


def _get(url: str, params: dict) -> dict:
    with urllib.request.urlopen(f"{url}?{urllib.parse.urlencode(params)}", timeout=TIMEOUT,
                                context=_ssl_context()) as r:
        return json.loads(r.read().decode())


def geocode(city: str, count: int = 5) -> list[dict]:
    """Best matches for a city name: [{'name', 'region', 'country', 'lat', 'lon', 'timezone'}]."""
    res = _get(GEOCODE_URL, {"name": city, "count": count, "language": "en", "format": "json"}).get("results") or []
    return [{"name": r["name"], "region": r.get("admin1", ""), "country": r.get("country", ""),
             "lat": r["latitude"], "lon": r["longitude"], "timezone": r.get("timezone", "auto")} for r in res]


def place_label(p: dict) -> str:
    return ", ".join(x for x in (p["name"], p.get("region"), p.get("country")) if x)


def level(feels_like_c: float) -> str:
    return next(name for lo, name in LEVELS if feels_like_c >= lo)


def summarize(daily: dict) -> dict:
    """Open-Meteo `daily` block (one day) -> what the app needs."""
    hi, lo = daily["apparent_temperature_max"][0], daily["apparent_temperature_min"][0]
    feels = 0.7 * hi + 0.3 * lo  # you're out during the warmer part of the day
    rain = daily.get("precipitation_probability_max", [None])[0]
    return {"date": daily["time"][0], "feels_like": round(feels, 1), "high": daily["temperature_2m_max"][0],
            "low": daily["temperature_2m_min"][0], "rain_chance": rain, "weather": level(feels)}


def forecast(lat: float, lon: float) -> dict:
    d = _get(FORECAST_URL, {
        "latitude": lat, "longitude": lon, "forecast_days": 1, "timezone": "auto",
        "daily": "temperature_2m_max,temperature_2m_min,apparent_temperature_max,apparent_temperature_min,"
                 "precipitation_probability_max",
    })
    return summarize(d["daily"])


def today(place: dict, cache_path: Path, today_: date | None = None) -> dict | None:
    """Today's summary for a saved place: fresh cache, else the network, else any same-day cache,
    else None (offline). Adds 'source': 'live' | 'cache'."""
    today_ = (today_ or date.today()).isoformat()
    cached = json.loads(cache_path.read_text()) if cache_path.exists() else None
    same = cached and cached.get("date") == today_ and cached.get("lat") == place["lat"] and cached.get("lon") == place["lon"]
    if same and time.time() - cached["fetched_at"] < CACHE_HOURS * 3600:
        return {**cached["summary"], "source": "cache"}
    try:
        s = forecast(place["lat"], place["lon"])
    except Exception:
        return {**cached["summary"], "source": "cache"} if same else None
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps({"date": today_, "lat": place["lat"], "lon": place["lon"],
                                      "fetched_at": time.time(), "summary": s}))
    return {**s, "source": "live"}


def describe(s: dict) -> str:
    rain = f", {s['rain_chance']}% chance of rain" if s.get("rain_chance") is not None else ""
    return f"{s['weather']}: feels like {s['feels_like']:.0f}°C (high {s['high']:.0f}°, low {s['low']:.0f}°){rain}"
