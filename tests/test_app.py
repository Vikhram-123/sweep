"""The Streamlit app, driven headlessly (streamlit.testing) against a temporary closet.

Items have no images and no outfit-model vectors here, so the app uses the color rules and never
loads a vision model.
"""
import copy
from pathlib import Path

import pytest

from sweep.closet import Closet, available

from .test_outfits import CLOSET

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest
APP = Path(__file__).parents[1] / "app.py"


@pytest.fixture
def closet(tmp_path, monkeypatch):
    c = Closet(tmp_path / "closet")
    c.save_items([{**copy.deepcopy(it), "image": f"items/{it['id']}.png"} for it in CLOSET])
    monkeypatch.setenv("SWEEP_CLOSET", str(c.root))
    return c


def run_app():
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def suggested_ids(at) -> set[str]:
    return {i for o in at.session_state["outfits"] for i in o.ids}


# ---- 1. laundry ----------------------------------------------------------------
def test_closet_laundry_api(closet):
    closet.set_in_wash(["jeans", "sneakers"])
    assert {it["id"] for it in closet.load_items() if it.get("in_wash")} == {"jeans", "sneakers"}
    assert {it["id"] for it in available(closet.load_items())} == {it["id"] for it in CLOSET} - {"jeans", "sneakers"}
    closet.set_in_wash(["jeans"], False)
    assert [it["id"] for it in closet.load_items() if it.get("in_wash")] == ["sneakers"]
    assert closet.all_clean() == 1 and available(closet.load_items()) == closet.load_items()


def test_items_in_the_wash_are_left_out_of_suggestions(closet):
    at = run_app()
    assert "jeans" in suggested_ids(at) or "sneakers" in suggested_ids(at)
    closet.set_in_wash(["jeans", "sneakers", "chinos"])
    at = run_app()
    assert not suggested_ids(at) & {"jeans", "sneakers", "chinos"}
    assert any("3 item(s) in the wash" in c.value for c in at.caption)
    at.button(key="all_clean").click().run()
    assert not any(it.get("in_wash") for it in closet.load_items())


def test_select_items_into_the_wash_and_back(closet):
    at = run_app()
    at.toggle(key="select_mode").set_value(True).run()
    at.checkbox(key="sel_tee_red").check().run()
    at.checkbox(key="sel_jeans").check().run()
    at.button(key="to_wash").click().run()
    assert {it["id"] for it in closet.load_items() if it.get("in_wash")} == {"tee_red", "jeans"}
    at.checkbox(key="sel_jeans").check().run()
    at.button(key="to_clean").click().run()
    assert {it["id"] for it in closet.load_items() if it.get("in_wash")} == {"tee_red"}


# ---- 2. wear history -------------------------------------------------------------
def test_i_wore_this_logs_today_and_is_not_suggested_again(closet):
    from datetime import date

    from sweep.wear import core

    at = run_app()
    first = at.session_state["outfits"][0]
    at.button(key="wore_o0").click().run()
    log = closet.load_wear_log()
    assert len(log) == 1 and log[0]["date"] == date.today().isoformat() and set(log[0]["items"]) == set(first.ids)
    worn = core(first.items)
    at = run_app()  # a fresh visit: suggestions skip that outfit's main pieces
    assert all(core(o.items) != worn for o in at.session_state["outfits"])
    assert any("worn in the last 7 days" in c.value for c in at.caption)
    at.number_input(key="set_repeat_days").set_value(0).run()
    assert closet.load_settings()["repeat_days"] == 0
    assert not any("worn in the last" in c.value for c in at.caption)


# ---- 3. outfit of the day -----------------------------------------------------------
def today_ids(at):
    import json
    return json.loads((at_closet_root(at) / "today.json").read_text())["ids"]


def at_closet_root(at):
    import os
    from pathlib import Path
    return Path(os.environ["SWEEP_CLOSET"])


def test_today_without_a_city_asks_for_the_weather_and_stays_put(closet):
    at = run_app()
    assert at.segmented_control(key="today_weather").value == "mild"
    assert any("Set your city" in c.value for c in at.caption)
    first = today_ids(at)
    assert today_ids(run_app()) == first                          # same pick when you reopen
    at.button(key="today_another").click().run()
    assert today_ids(at) != first
    closet.set_in_wash([today_ids(at)[0]])
    assert today_ids(run_app())[0] not in {it["id"] for it in closet.load_items() if it.get("in_wash")}


def test_today_uses_the_forecast_for_the_saved_city(closet, monkeypatch):
    from sweep import weather as wx

    from .test_today import DAILY, PLACE
    closet.update_settings(place=PLACE)
    monkeypatch.setattr(wx, "forecast", lambda lat, lon: wx.summarize(DAILY))
    at = run_app()
    assert any("Durham" in c.value and "cool" in c.value and "☔" in c.value for c in at.caption)
    assert not [s for s in at.segmented_control if s.key == "today_weather"]   # no manual pick needed
    import json
    assert json.loads((closet.root / "today.json").read_text())["weather"] == "cool"


def test_today_offline_falls_back_to_manual_weather(closet, monkeypatch):
    from sweep import weather as wx

    from .test_today import PLACE

    def offline(lat, lon):
        raise OSError("no network")
    closet.update_settings(place=PLACE)
    monkeypatch.setattr(wx, "forecast", offline)
    at = run_app()
    assert any("Can't get the forecast" in c.value for c in at.caption)
    at.segmented_control(key="today_weather").set_value("cold").run()
    import json
    assert json.loads((closet.root / "today.json").read_text())["weather"] == "cold"


def test_set_city_in_settings(closet, monkeypatch):
    from sweep import weather as wx

    from .test_today import PLACE
    monkeypatch.setattr(wx, "geocode", lambda q: [PLACE, {**PLACE, "region": "England", "country": "UK"}])
    at = run_app()
    at.text_input(key="set_city_query").input("Durham").run()
    at.button(key="find_city").click().run()
    at.selectbox(key="set_city_pick").select_index(1).run()
    at.button(key="save_city").click().run()
    assert closet.load_settings()["place"]["country"] == "UK"


# ---- 4. will this go with my closet? --------------------------------------------------
def with_model_vectors(closet, seed=0):
    """Give every test item an outfit-model vector so the learned model and threshold apply."""
    import numpy as np

    from sweep.compat import load_default
    m = load_default()
    if m is None:
        pytest.skip("no bundled model")
    rng = np.random.default_rng(seed)
    unit = lambda: (v := rng.normal(size=m.in_dim).astype(np.float32)) / np.linalg.norm(v)
    closet.add_compat_embeddings(m.encoder, {it["id"]: unit() for it in closet.load_items()})
    return m, unit


def test_will_it_go_shows_a_verdict_and_i_bought_it_adds_the_item(closet):
    import numpy as np

    from sweep.tryon import Candidate
    m, unit = with_model_vectors(closet)
    at = AppTest.from_file(str(APP), default_timeout=60)
    cutout = np.zeros((32, 32, 4), np.uint8)
    cutout[4:28, 4:28] = (20, 30, 90, 255)
    at.session_state["tryon"] = Candidate(
        {"id": "cand01", "category": "bottom", "subtype": "chinos", "pattern": "solid", "formality": 2, "warmth": 3,
         "color": {"name": "navy", "rgb": [20, 30, 90], "lab": [20, 10, -30], "neutral": True, "bold": False}},
        cutout, np.ones(64, np.float32), unit(), True)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    headers = " ".join(mk.value for mk in at.markdown)
    assert any(t in headers for t in ("Great buy", "Okay", "Skip it")) and "good outfits with your closet" in headers
    assert len(closet.load_items()) == len(CLOSET)  # nothing saved yet
    at.button(key="tryon_bought").click().run()
    assert "cand01" in {it["id"] for it in closet.load_items()}
    assert "cand01" in closet.load_compat_embeddings(m.encoder)


# ---- 5. closet gaps --------------------------------------------------------------------
def test_gaps_tool_suggests_one_item_with_examples(closet, tmp_path, monkeypatch):
    from .test_gaps import KINDS, write_catalog
    m, _ = with_model_vectors(closet)
    write_catalog(tmp_path / "catalog", KINDS, dim=m.in_dim)
    monkeypatch.setenv("SWEEP_CATALOG", str(tmp_path / "catalog"))
    at = run_app()
    at.segmented_control(key="more_tool").set_value("gaps").run()
    assert not at.exception, [e.value for e in at.exception]
    text = " ".join(x.value for x in at.markdown) + " ".join(c.value for c in at.caption)
    assert "⭐" in text and "new good outfits" in text and "Shopping links: coming later" in text


def test_gaps_tool_without_a_catalog_explains_how_to_build_it(closet, tmp_path, monkeypatch):
    with_model_vectors(closet)
    monkeypatch.setenv("SWEEP_CATALOG", str(tmp_path / "nothing_here"))
    at = run_app()
    at.segmented_control(key="more_tool").set_value("gaps").run()
    assert any("compat.build_catalog" in i.value for i in at.info)


# ---- 6. packing -------------------------------------------------------------------------
def test_pack_tool_plans_a_trip(closet):
    with_model_vectors(closet, seed=2)
    at = run_app()
    at.segmented_control(key="more_tool").set_value("pack").run()
    at.number_input(key="pack_days").set_value(3).run()
    at.number_input(key="pack_ev_smart casual").set_value(1).run()
    at.button(key="pack_go").click().run()
    assert not at.exception, [e.value for e in at.exception]
    plan = at.session_state["pack_plan"]
    assert len(plan.assignments) + len(plan.unmet) == 4
    text = " ".join(m.value for m in at.markdown)
    assert "Pack these" in text and "set cover" in text


# ---- 7. rarely worn -----------------------------------------------------------------------
def test_declutter_tool_suggests_but_never_deletes(closet):
    import time
    with_model_vectors(closet, seed=4)
    items = closet.load_items()
    for it in items:
        it["added_at"] = time.time() - 400 * 86400
    closet.save_items(items)
    at = run_app()
    at.segmented_control(key="more_tool").set_value("declutter").run()
    assert not at.exception, [e.value for e in at.exception]
    text = " ".join(m.value for m in at.markdown)
    assert any(s in text for s in ("💝 Donate", "🏷️ Resell", "📌 Keep"))
    assert len(closet.load_items()) == len(CLOSET)   # nothing removed
    assert not [b for b in at.button if "delete" in (b.key or "").lower() and "declutter" in (b.key or "")]


# ---- 8. ask friends -------------------------------------------------------------------------
def test_ask_friends_makes_a_picture_and_marks_voting_todo(closet):
    at = run_app()
    at.segmented_control(key="more_tool").set_value("share").run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.selectbox(key="share_a").value != at.selectbox(key="share_b").value
    assert any("TODO" in c.value and "Voting links" in c.value for c in at.caption)
    assert len(at.get("download_button")) == 1
