import time
from datetime import date, timedelta

from sweep.declutter import review

from .test_outfits import CLOSET

TODAY = date(2026, 12, 13)


def wore(days_ago, *ids):
    return {"date": (TODAY - timedelta(days=days_ago)).isoformat(), "items": list(ids)}


def test_review_suggestions():
    added = time.mktime((TODAY - timedelta(days=200)).timetuple())
    items = [{**it, "added_at": added} for it in CLOSET]
    counts = {it["id"]: 10 for it in CLOSET}
    counts.update({"shorts_floral": 0, "puffer": 1, "dress_shirt": 1, "chinos": 12, "trousers": 1})
    log = [wore(3, "tee_white", "jeans", "sneakers"), wore(5, "trousers", "dress_shirt", "oxfords"),
           wore(120, "sweater_navy", "chinos", "sneakers")]
    got = {r.item["id"]: r for r in review(items, log, counts, days=90, today=TODAY)}
    assert got["shorts_floral"].suggestion == "donate" and got["shorts_floral"].never_worn
    assert "in no good outfits" in got["shorts_floral"].reason and "200 days" in got["shorts_floral"].reason
    assert got["puffer"].suggestion == "resell"                       # outerwear resells
    assert got["chinos"].suggestion == "keep" and "Try wearing it" in got["chinos"].reason
    assert got["chinos"].days_unworn == 120
    assert got["trousers"].suggestion == "keep" and "You do wear it" in got["trousers"].reason
    assert "tee_white" not in got and "jeans" not in got              # worn recently, pairs well
    order = [r.suggestion for r in review(items, log, counts, days=90, today=TODAY)]
    assert order == sorted(order, key=["donate", "resell", "keep"].index)


def test_items_without_dates_are_not_called_unworn():
    items = [dict(CLOSET[0])]  # no added_at, never worn
    assert review(items, [], {CLOSET[0]["id"]: 5}, days=30, today=TODAY) == []
