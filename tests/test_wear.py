from datetime import date, timedelta

from sweep.outfits import generate_outfits
from sweep.wear import avoid_cores, core, last_worn, recent, worn_today

from .test_outfits import BY_ID, CLOSET, outfit

TODAY = date(2026, 12, 13)


def entry(days_ago, *ids):
    return {"date": (TODAY - timedelta(days=days_ago)).isoformat(), "items": sorted(ids)}


def test_core_is_the_main_pieces():
    assert core(outfit("tee_red", "jeans", "sneakers", "blazer")) == {"tee_red", "jeans"}
    assert core(outfit("sundress", "sandals")) == {"sundress"}


def test_recent_window_includes_today_and_n_minus_1_days_back():
    log = [entry(0, "a"), entry(6, "b"), entry(7, "c"), entry(-1, "future")]
    assert [e["items"] for e in recent(log, 7, TODAY)] == [["a"], ["b"]]
    assert recent(log, 0, TODAY) == []
    assert len(recent(log, 8, TODAY)) == 3


def test_avoid_cores_and_last_worn():
    log = [entry(2, "tee_red", "jeans", "sneakers"), entry(20, "sundress", "sandals"), entry(1, "deleted_item")]
    assert avoid_cores(log, BY_ID, 7, TODAY) == {frozenset({"tee_red", "jeans"})}
    assert avoid_cores(log, BY_ID, 30, TODAY) == {frozenset({"tee_red", "jeans"}), frozenset({"sundress"})}
    lw = last_worn(log + [entry(0, "jeans")])
    assert lw["jeans"] == TODAY and lw["sundress"] == TODAY - timedelta(days=20)
    assert worn_today([entry(0, "jeans", "tee_red")], ["tee_red", "jeans"], TODAY)
    assert not worn_today([entry(1, "jeans", "tee_red")], ["tee_red", "jeans"], TODAY)


def test_generate_skips_recently_worn_main_pieces_even_with_other_shoes():
    best = generate_outfits(CLOSET, "casual", "mild", n=1, allow_outerwear=False)[0]
    worn = core(best.items)
    outs = generate_outfits(CLOSET, "casual", "mild", n=10, avoid_cores={worn})
    assert outs and all(core(o.items) != worn for o in outs)
