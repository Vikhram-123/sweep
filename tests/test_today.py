import json
import time
from datetime import date

import pytest

from sweep import today as todays
from sweep import weather as wx

from .test_outfits import CLOSET

PLACE = {"name": "Durham", "region": "North Carolina", "country": "United States", "lat": 36.0, "lon": -78.9}
DAILY = {"time": ["2026-12-13"], "temperature_2m_max": [15.1], "temperature_2m_min": [0.6],
         "apparent_temperature_max": [12.0], "apparent_temperature_min": [-2.0], "precipitation_probability_max": [70]}


def test_weather_levels_and_summary():
    assert [wx.level(t) for t in (30, 27, 22, 15, 8, 0, -10)] == ["hot", "hot", "warm", "mild", "cool", "cold", "cold"]
    s = wx.summarize(DAILY)
    assert s["feels_like"] == pytest.approx(0.7 * 12 + 0.3 * -2, abs=0.05) and s["weather"] == "cool"
    assert s["rain_chance"] == 70 and "cool" in wx.describe(s) and "70% chance of rain" in wx.describe(s)


def test_geocode_parses_matches(monkeypatch):
    monkeypatch.setattr(wx, "_get", lambda url, params: {"results": [
        {"name": "Durham", "admin1": "North Carolina", "country": "United States", "latitude": 36.0,
         "longitude": -78.9, "timezone": "America/New_York"}]})
    (p,) = wx.geocode("Durham")
    assert wx.place_label(p) == "Durham, North Carolina, United States" and p["lat"] == 36.0
    monkeypatch.setattr(wx, "_get", lambda url, params: {})
    assert wx.geocode("Nowhereville") == []


def test_today_uses_fresh_cache_then_network_then_stale_cache_then_none(tmp_path, monkeypatch):
    cache = tmp_path / "weather_cache.json"
    calls = []
    monkeypatch.setattr(wx, "forecast", lambda lat, lon: calls.append(1) or wx.summarize(DAILY))
    d = date(2026, 12, 13)
    assert wx.today(PLACE, cache, d)["source"] == "live" and len(calls) == 1
    assert wx.today(PLACE, cache, d)["source"] == "cache" and len(calls) == 1      # fresh cache, no request
    c = json.loads(cache.read_text()); c["fetched_at"] = time.time() - 4 * 3600; cache.write_text(json.dumps(c))

    def offline(lat, lon):
        raise OSError("no network")
    monkeypatch.setattr(wx, "forecast", offline)
    assert wx.today(PLACE, cache, d)["source"] == "cache"                          # stale but same day: offline ok
    assert wx.today(PLACE, cache, date(2026, 12, 14)) is None                      # yesterday's weather isn't used
    assert wx.today({**PLACE, "lat": 1.0}, cache, d) is None                       # nor another city's


def test_pick_respects_avoid_and_skips(tmp_path):
    from sweep.wear import core
    by_id = {it["id"]: it for it in CLOSET}
    first = todays.pick(CLOSET, "casual", "mild", set(), [])
    second = todays.pick(CLOSET, "casual", "mild", set(), [first.ids])
    assert core(second.items) != core(first.items)
    third = todays.pick(CLOSET, "casual", "mild", {core(first.items)}, [second.ids])
    assert core(third.items) not in {core(first.items), core(second.items)}
    path = tmp_path / "today.json"
    todays.save_pick(path, first, "casual", "mild", [], "2026-12-13")
    assert todays.load_pick(path, "2026-12-13", "casual", "mild", by_id)["ids"] == first.ids
    assert todays.load_pick(path, "2026-12-14", "casual", "mild", by_id) is None    # new day, new pick
    assert todays.load_pick(path, "2026-12-13", "work", "mild", by_id) is None      # occasion changed
    gone = {k: v for k, v in by_id.items() if k != first.ids[0]}
    assert todays.load_pick(path, "2026-12-13", "casual", "mild", gone) is None     # an item went in the wash


def test_skip_remembers_the_current_pick(tmp_path):
    path = tmp_path / "today.json"
    first = todays.pick(CLOSET, "casual", "mild", set(), [])
    todays.save_pick(path, first, "casual", "mild", [], "2026-12-13")
    todays.skip(path, "2026-12-13", "casual", "mild")
    state = todays.load_state(path, "2026-12-13", "casual", "mild")
    assert state["ids"] == [] and state["skipped"] == [first.ids]
    assert todays.load_pick(path, "2026-12-13", "casual", "mild", {it["id"]: it for it in CLOSET}) is None
