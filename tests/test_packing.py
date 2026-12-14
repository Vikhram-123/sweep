import itertools

import numpy as np

from sweep.good import OutfitIndex
from sweep.packing import plan_packing, slots_for, suits

from .test_good import closet_model, mid_threshold
from .test_outfits import BY_ID, CLOSET, outfit


def index(seed=3):
    m = closet_model()
    rng = np.random.default_rng(seed)
    emb = {it["id"]: rng.normal(size=8).astype(np.float32) for it in CLOSET}
    t = mid_threshold(np.concatenate([s for _, s in OutfitIndex(CLOSET, emb, m, threshold=0.0).scored()]))
    return OutfitIndex(CLOSET, emb, m, threshold=t)


def test_slots_and_suitability():
    s = slots_for(3, "casual", {"date night": 1, "work": 2})
    assert [x.label for x in s] == ["Day 1", "Day 2", "Day 3", "Date night 1", "Work 1", "Work 2"]
    assert suits(outfit("tee_white", "jeans", "sneakers"), "casual", "mild")
    assert not suits(outfit("tee_white", "jeans", "sneakers"), "formal", "mild")
    assert not suits(outfit("tee_white", "shorts_floral", "sandals"), "casual", "cold")


def test_plan_covers_every_slot_with_distinct_suitable_good_outfits():
    idx = index()
    slots = slots_for(4, "casual", {"smart casual": 1})
    plan = plan_packing(idx, slots, "mild")
    assert not plan.unmet and len(plan.assignments) == len(slots)
    assert {s.label for s, _ in plan.assignments} == {s.label for s in slots}
    assert len({o.ids for _, o in plan.assignments}) == len(slots)                     # all different
    for s, o in plan.assignments:
        assert o.score >= idx.threshold and suits([BY_ID[i] for i in o.ids], s.occasion, "mild")
    assert set(plan.items) == {i for _, o in plan.assignments for i in o.ids}
    assert plan.notes[0].startswith(f"{len(plan.items)} items make {len(slots)}")


def test_greedy_is_within_one_item_of_the_true_minimum():
    idx = index()
    days = 3
    plan = plan_packing(idx, slots_for(days, "casual"), "mild")
    fits = [o for o in idx.good() if suits([BY_ID[i] for i in o.ids], "casual", "mild")]
    ids = [it["id"] for it in CLOSET]
    optimum = next(k for k in range(2, len(ids) + 1)
                   if any(sum(set(o.ids) <= set(sub) for o in fits) >= days for sub in itertools.combinations(ids, k)))
    assert optimum <= len(plan.items) <= optimum + 1


def test_impossible_slots_are_reported_not_faked():
    plan = plan_packing(index(), slots_for(2, "casual", {"formal": 1}), "hot")
    assert [s.label for s in plan.unmet] == ["Formal 1"]
    assert any("No good outfit for Formal 1" in n for n in plan.notes)
