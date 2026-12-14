"""Sweep: phone-first Streamlit app. Run with ./run.sh (serves on your LAN).

Only lightweight modules are imported at the top; the vision pipeline
(torch, transformers, OpenCV) is imported inside the scan thread the first
time you scan, so browsing the closet and outfits stays fast.
"""

from __future__ import annotations

import os
import shutil
import threading
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path

import streamlit as st

from sweep.closet import Closet, available
from sweep.colors import NAMED_COLORS, describe_name
from sweep.compat import load_default as load_compat_model
from sweep.outfits import OCCASIONS, WEATHER, generate_outfits
from sweep.taxonomy import CATEGORIES, PATTERNS, SUBTYPES, subtype_attrs
from sweep import today as todays, weather as wx
from sweep.outfits import Outfit
from sweep.wear import DEFAULT_REPEAT_DAYS, avoid_cores, worn_today

CLOSET = Closet(os.environ.get("SWEEP_CLOSET", Path(__file__).parent / "closet"))
CAT_ICON = {"top": "👕", "bottom": "👖", "outerwear": "🧥", "dress": "👗", "shoes": "👟"}

st.set_page_config(page_title="Sweep", page_icon="🧺", layout="centered", initial_sidebar_state="collapsed")
st.markdown(
    """
<style>
.block-container {padding: 2.2rem .75rem 4rem; max-width: 760px;}
/* Keep grids as grids on a phone instead of stacking columns vertically. */
div[data-testid="stHorizontalBlock"] {flex-wrap: nowrap !important; gap: .45rem !important;}
div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"],
div[data-testid="stHorizontalBlock"] > div[data-testid="column"] {min-width: 0 !important; flex: 1 1 0 !important; width: auto !important;}
.stButton button, .stDownloadButton button {min-height: 2.6rem; width: 100%;}
[data-testid="stImage"] img {border-radius: 12px; background: #fff;}
.item-cap {font-size: .78rem; line-height: 1.15; margin: -.2rem 0 .1rem; color: var(--text-color); opacity: .8;
           white-space: nowrap; overflow: hidden; text-overflow: ellipsis;}
.reason {font-size: .9rem; margin: 0;}
</style>
""",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Background scan job (one at a time, shared by all browser sessions)
# ---------------------------------------------------------------------------
@dataclass
class ScanJob:
    video: str
    progress: float = 0.0
    message: str = "Starting"
    started: float = field(default_factory=time.time)
    done: bool = False
    result: object = None
    error: str | None = None
    acknowledged: bool = False

    def update(self, frac: float, msg: str) -> None:
        self.progress, self.message = max(0.0, min(1.0, frac)), msg


@st.cache_resource
def job_slot() -> dict:
    return {"job": None}


def start_scan(video_path: Path, cfg_kwargs: dict) -> ScanJob:
    job = ScanJob(video=video_path.name)

    def run():
        try:
            from sweep.scan import ScanConfig, run_scan  # heavy import, first scan only

            job.result = run_scan(video_path, CLOSET.root, ScanConfig(**cfg_kwargs), progress=job.update)
        except Exception:
            job.error = traceback.format_exc()
        finally:
            job.done = True

    threading.Thread(target=run, daemon=True, name="sweep-scan").start()
    job_slot()["job"] = job
    return job


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def load_items() -> list[dict]:
    return CLOSET.load_items()


def compat_embeddings(items: list[dict]) -> dict:
    """Outfit-model vectors for the closet, computing any that are missing (items scanned before
    the model existed, or a scan that could not load it) from each item's saved cutout."""
    model = load_compat_model()
    if model is None:
        return {}
    have = CLOSET.load_compat_embeddings(model.encoder)
    missing = [it for it in items if it["id"] not in have and (CLOSET.root / it["image"]).exists()]
    job = job_slot()["job"]
    if missing and not (job and not job.done):  # a running scan has the GPU; try again after it
        with st.spinner(f"Preparing {len(missing)} item(s) for the learned outfit model (one-time)…"):
            try:
                import cv2

                from sweep.models import get_compat_embedder
                from sweep.scan import compat_embed_cutouts

                cutouts = {}
                for it in missing:
                    im = cv2.imread(str(CLOSET.root / it["image"]), cv2.IMREAD_UNCHANGED)
                    if im is not None and im.ndim == 3 and im.shape[2] == 4:
                        cutouts[it["id"]] = cv2.cvtColor(im, cv2.COLOR_BGRA2RGBA)
                CLOSET.add_compat_embeddings(model.encoder, compat_embed_cutouts(
                    cutouts, get_compat_embedder(model.encoder)))
                have = CLOSET.load_compat_embeddings(model.encoder)
            except Exception as e:
                st.warning(f"Couldn't prepare items for the learned model ({type(e).__name__}); "
                           "using what's ready, or the color rules.")
    return have


def model_scoring(items: list[dict]) -> dict:
    """generate_outfits kwargs: the learned model when it can score this closet, else the rules."""
    emb = compat_embeddings(items)
    if load_compat_model() is not None and sum(it["id"] in emb for it in items) >= 2:
        return {"scorer": "model", "embeddings": emb}
    return {"scorer": "rules"}


def item_label(it: dict) -> str:
    return f"{CAT_ICON.get(it['category'], '')} {it['color']['name']} {it['subtype']}"


def thumb(it: dict, caption: bool = True) -> None:
    p = CLOSET.image_path(it, thumb=True)
    if p.exists():
        st.image(str(p), width="stretch")
    else:
        st.markdown("🖼️ missing image")
    if caption:
        wash = "🧺 " if it.get("in_wash") else ""
        st.markdown(f"<p class='item-cap'>{wash}{it['color']['name']} {it['subtype']}</p>", unsafe_allow_html=True)


def grid(items: list[dict], cols: int = 3):
    for i in range(0, len(items), cols):
        row = st.columns(cols)
        for c, it in zip(row, items[i:i + cols]):
            with c:
                yield it


# ---------------------------------------------------------------------------
# Scan tab
# ---------------------------------------------------------------------------
def scan_tab():
    job: ScanJob | None = job_slot()["job"]
    running = job is not None and not job.done

    if not running:
        st.write("Film your closet slowly, left to right, one section at a time. "
                 "New items are **added** to your closet; things it already has are skipped.")
        video = st.file_uploader("Closet video", type=["mov", "mp4", "m4v", "hevc"], key="upload")
        with st.expander("Advanced"):
            threshold = st.slider("Duplicate threshold (higher merges more)", 0.05, 0.6, 0.25, 0.01)
            fps = st.select_slider("Frames per second", [1.0, 2.0, 3.0, 4.0, 5.0], 3.0)
            min_det = st.slider("Ignore items seen in fewer than N frames", 1, 5, 2)
            box_thr = st.slider("Detector confidence", 0.15, 0.6, 0.3, 0.05)
        if video is not None and st.button("Scan video", type="primary", icon="🔍"):
            dest = CLOSET.root / "uploads" / f"{time.strftime('%Y%m%d-%H%M%S')}_{Path(video.name).name}"
            dest.parent.mkdir(parents=True, exist_ok=True)
            with open(dest, "wb") as f:
                shutil.copyfileobj(video, f, length=16 << 20)
            start_scan(dest, dict(threshold=threshold, fps=fps, min_detections=min_det, box_threshold=box_thr))
            st.rerun()

    if job is not None:
        scan_status()


@st.fragment(run_every=1.5)
def scan_status():
    job: ScanJob | None = job_slot()["job"]
    if job is None:
        return
    elapsed = time.time() - job.started
    if not job.done:
        st.progress(job.progress, text=f"{job.message} · {elapsed:.0f}s")
        st.caption(f"Scanning **{job.video}** on your Mac. You can lock your phone; come back any time.")
        return
    if job.error:
        st.error("Scan failed")
        st.code(job.error[-2000:])
    else:
        r = job.result
        st.success(f"Added **{len(r.added)}** new items · {len(set(r.matched))} already in your closet · "
                   f"{r.n_frames} frames, {r.n_detections} detections · {r.seconds:.0f}s")
        if getattr(r, "compat_note", ""):
            st.caption(r.compat_note)
        new = [it for it in load_items() if it["id"] in set(r.added)]
        for it in grid(new, 4):
            thumb(it)
        if r.debug_dir:
            st.caption(f"Debug images on your Mac: `closet/{os.path.relpath(r.debug_dir, CLOSET.root)}`")
    if not job.acknowledged:
        job.acknowledged = True
        st.rerun(scope="app")  # refresh the Closet tab with the new items
    if st.button("Clear", key="clear_job"):
        job_slot()["job"] = None
        st.rerun(scope="app")


# ---------------------------------------------------------------------------
# Closet tab
# ---------------------------------------------------------------------------
@st.dialog("Edit item")
def edit_dialog(it: dict):
    st.image(str(CLOSET.image_path(it, thumb=False)), width="stretch")
    k = it["id"]
    cat = st.selectbox("Category", CATEGORIES, index=CATEGORIES.index(it["category"]), key=f"cat_{k}")
    subs = list(SUBTYPES[cat]) + ([it["subtype"]] if cat == it["category"] and it["subtype"] not in SUBTYPES[cat] else [])
    sub = st.selectbox("Type", subs, index=subs.index(it["subtype"]) if it["subtype"] in subs else 0, key=f"sub_{k}")
    names = list(NAMED_COLORS)
    color = st.selectbox("Color", names, index=names.index(it["color"]["name"]) if it["color"]["name"] in names else 0,
                         key=f"col_{k}")
    pattern = st.selectbox("Pattern", PATTERNS, index=PATTERNS.index(it.get("pattern", "solid")), key=f"pat_{k}")
    # Changing the type resets formality/warmth to that type's defaults.
    f0, w0 = (it["formality"], it["warmth"]) if sub == it["subtype"] else subtype_attrs(cat, sub)
    c1, c2 = st.columns(2)
    formality = c1.slider("Dressy", 1, 5, int(f0), key=f"f_{k}_{sub}")
    warmth = c2.slider("Warm", 1, 5, int(w0), key=f"w_{k}_{sub}")
    b1, b2 = st.columns(2)
    if b1.button("Save", type="primary", key=f"save_{k}"):
        new_color = it["color"] if color == it["color"]["name"] else describe_name(color)
        CLOSET.update_item(k, category=cat, subtype=sub, color=new_color, pattern=pattern,
                           formality=formality, warmth=warmth, user_edited=True)
        st.rerun()
    if b2.button("Delete", key=f"del_{k}"):
        CLOSET.delete_items([k])
        st.rerun()


def closet_tab():
    items = load_items()
    if not items:
        st.info("Your closet is empty. Scan a video in the **Scan** tab.")
        return
    counts = {c: sum(it["category"] == c for it in items) for c in CATEGORIES}
    options = ["all"] + [c for c in CATEGORIES if counts[c]]
    cat = st.segmented_control("Category", options, default="all", label_visibility="collapsed",
                               format_func=lambda c: f"All {len(items)}" if c == "all" else f"{CAT_ICON[c]} {counts[c]}",
                               key="closet_cat") or "all"
    shown = [it for it in items if cat == "all" or it["category"] == cat]
    shown.sort(key=lambda it: (CATEGORIES.index(it["category"]), it["color"]["lab"][0]))

    n_wash = sum(bool(it.get("in_wash")) for it in items)
    if n_wash and st.button(f"🧺 All clean ({n_wash} in the wash)", key="all_clean"):
        CLOSET.all_clean()
        st.toast(f"{n_wash} items back from the wash")
        st.rerun()

    select = st.toggle("Select to wash, merge or delete", key="select_mode")
    selected = [it["id"] for it in shown if select and st.session_state.get(f"sel_{it['id']}")]
    if select:
        st.caption("🧺 items are left out of outfit suggestions until they're clean. "
                   "Merging keeps the photo of the first-selected item.")
        w1, w2 = st.columns(2)
        for col, label, flag, key in ((w1, "🧺 In the wash", True, "to_wash"), (w2, "✨ Clean", False, "to_clean")):
            if col.button(f"{label} ({len(selected)})", disabled=not selected, key=key):
                CLOSET.set_in_wash(selected, flag)
                for i in selected:
                    st.session_state.pop(f"sel_{i}", None)
                st.rerun()
        b1, b2 = st.columns(2)
        if b1.button(f"Merge {len(selected)}", disabled=len(selected) < 2):
            CLOSET.merge_items(selected[0], selected[1:])
            for i in selected:
                st.session_state.pop(f"sel_{i}", None)
            st.toast(f"Merged {len(selected)} items")
            st.rerun()
        if b2.button(f"Delete {len(selected)}", disabled=not selected):
            CLOSET.delete_items(selected)
            st.toast(f"Deleted {len(selected)} items")
            st.rerun()

    for it in grid(shown, 3):
        thumb(it)
        if select:
            st.checkbox("select", key=f"sel_{it['id']}", label_visibility="collapsed")
        elif st.button("Edit", key=f"edit_{it['id']}", type="tertiary"):
            edit_dialog(it)


# ---------------------------------------------------------------------------
# Outfits tab
# ---------------------------------------------------------------------------
def outfits_tab():
    all_items = load_items()
    if not all_items:
        st.info("Scan your closet first.")
        return
    items = available(all_items)
    if len(items) < len(all_items):
        st.caption(f"🧺 {len(all_items) - len(items)} item(s) in the wash are left out.")
    occasion = st.segmented_control("Occasion", list(OCCASIONS), default="casual", key="occasion") or "casual"
    weather = st.segmented_control("Weather", list(WEATHER), default="mild", key="weather") or "mild"
    embeddings = compat_embeddings(items)
    model_ok = load_compat_model() is not None and sum(it["id"] in embeddings for it in items) >= 2
    scorer = st.segmented_control(
        "Style scoring", ["model", "rules"] if model_ok else ["rules"], key="scorer",
        default="model" if model_ok else "rules",
        format_func=lambda s: {"model": "Learned model", "rules": "Color rules"}[s],
        help="Learned model (default): trained on 17k Polyvore outfits to judge which pieces go together "
             "(ZooClaw-FashionSigLIP2 image features, attention over the outfit). Color rules: the hand-written "
             "color/pattern/contrast rules, kept for comparison. Occasion and weather apply to both.",
    ) or "rules"
    by_id = {it["id"]: it for it in items}
    must = st.selectbox("Must include", [None] + [it["id"] for it in items], key="must",
                        format_func=lambda i: "Anything" if i is None else item_label(by_id[i]))
    n = st.slider("How many", 3, 10, 5, key="n_outfits")

    feedback = CLOSET.load_feedback()
    repeat_days = int(CLOSET.load_settings().get("repeat_days", DEFAULT_REPEAT_DAYS))
    avoid = avoid_cores(CLOSET.load_wear_log(), by_id, repeat_days)
    params = (occasion, weather, scorer, must, n, len(items), CLOSET.items_path.stat().st_mtime, repeat_days)
    if st.session_state.get("outfit_params") != params or st.button("Shuffle again", icon="🔄"):
        # Votes from this batch count immediately; later regenerations use them.
        st.session_state.outfit_params = params
        st.session_state.outfits = generate_outfits(items, occasion, weather, n=n, must_include=must,
                                                    feedback=feedback, scorer=scorer, embeddings=embeddings,
                                                    avoid_cores=avoid)
        st.session_state.voted = {}
    outs = st.session_state.get("outfits", [])
    if not outs:
        if avoid:
            st.warning(f"Everything possible has been worn in the last {repeat_days} days. "
                       "Lower *Don't repeat outfits for* in ⚙️ Settings at the bottom of the page.")
        else:
            st.warning("No complete outfits possible yet. You need tops + bottoms, or a dress.")
    elif avoid:
        st.caption(f"Skipping the main pieces of {len(avoid)} outfit(s) worn in the last {repeat_days} days.")

    for idx, o in enumerate(outs):
        outfit_card(o, f"o{idx}", {"occasion": occasion, "weather": weather, "scorer": scorer})


def outfit_card(o, key: str, context: dict, vote: bool = True, wear: bool = True) -> None:
    """One suggested outfit: photos, reasons, 👍/👎 and an "I wore this" button."""
    with st.container(border=True):
        for it in grid(o.items, max(3, len(o.items))):
            thumb(it)
        st.markdown("".join(f"<p class='reason'>• {r}</p>" for r in o.reasons), unsafe_allow_html=True)
        voted = st.session_state.setdefault("voted", {}).get(",".join(o.ids))
        c1, c2, c3, c4 = st.columns([1, 1, 2, 2])
        c4.caption(f"score {o.score:+.2f}" + ("  ·  saved 👍" if voted == 1 else "  ·  saved 👎" if voted == -1 else ""))
        if vote:
            for col, v, icon in ((c1, 1, "👍"), (c2, -1, "👎")):
                if col.button(icon, key=f"{'up' if v > 0 else 'down'}_{key}", disabled=voted is not None):
                    CLOSET.add_feedback(o.ids, v, context)
                    st.session_state.voted[",".join(o.ids)] = v
                    st.rerun()
        if wear:
            if worn_today(CLOSET.load_wear_log(), o.ids):
                c3.caption("✓ worn today")
            elif c3.button("👕 I wore this", key=f"wore_{key}"):
                CLOSET.log_wear(o.ids, context={k: v for k, v in context.items() if k in ("occasion", "weather")})
                st.toast("Logged. It won't be suggested again for a while.")
                st.rerun()


def settings_panel() -> None:
    settings = CLOSET.load_settings()
    with st.expander("⚙️ Settings"):
        days = st.number_input("Don't repeat outfits for (days)", 0, 60, key="set_repeat_days",
                               value=int(settings.get("repeat_days", DEFAULT_REPEAT_DAYS)),
                               help="After you tap “I wore this”, outfits with the same main pieces (top + bottom, "
                                    "or the dress) aren't suggested again for this many days. 0 = no limit.")
        if days != settings.get("repeat_days", DEFAULT_REPEAT_DAYS):
            CLOSET.update_settings(repeat_days=int(days))
            st.rerun()
        occ = st.selectbox("Usual occasion for Today", list(OCCASIONS), key="set_default_occasion",
                           index=list(OCCASIONS).index(settings.get("default_occasion", "casual")))
        if occ != settings.get("default_occasion", "casual"):
            CLOSET.update_settings(default_occasion=occ)
            st.rerun()
        place = settings.get("place")
        st.caption(f"📍 Weather city: **{wx.place_label(place)}**" if place else "📍 No city set: Today asks for the weather.")
        q = st.text_input("City for weather", key="set_city_query", placeholder="e.g. Durham")
        if st.button("Find city", key="find_city", disabled=not q.strip()):
            try:
                st.session_state.city_matches = wx.geocode(q.strip())
                if not st.session_state.city_matches:
                    st.warning("No city found with that name.")
            except Exception as e:
                st.session_state.city_matches = []
                st.warning(f"Couldn't reach the weather service ({type(e).__name__}). Try again when online.")
        matches = st.session_state.get("city_matches") or []
        if matches:
            k = st.selectbox("Which one?", range(len(matches)), format_func=lambda i: wx.place_label(matches[i]),
                             key="set_city_pick")
            if st.button("Save city", key="save_city"):
                CLOSET.update_settings(place=matches[k])
                st.session_state.city_matches = []
                st.rerun()


# ---------------------------------------------------------------------------
# Today tab
# ---------------------------------------------------------------------------
def todays_weather() -> tuple[str, str | None]:
    """(weather level, description or None). Automatic from the saved city; asks when offline."""
    place = CLOSET.load_settings().get("place")
    s = wx.today(place, CLOSET.root / "weather_cache.json") if place else None
    if s:
        rain = "  ☔ maybe bring a jacket or umbrella" if (s.get("rain_chance") or 0) >= 50 else ""
        return s["weather"], f"📍 {place['name']}: {wx.describe(s)}{rain}"
    st.caption("📍 Set your city in ⚙️ Settings (bottom of the page) for automatic weather." if not place
               else "📡 Can't get the forecast right now. Pick today's weather:")
    return st.segmented_control("Weather", list(WEATHER), default="mild", key="today_weather") or "mild", None


def today_tab():
    all_items = load_items()
    items = available(all_items)
    if not items:
        st.info("Scan your closet first." if not all_items else "Everything is in the wash! 🧺")
        return
    level, desc = todays_weather()
    if desc:
        st.caption(desc)
    settings = CLOSET.load_settings()
    occasion = st.segmented_control("Occasion", list(OCCASIONS), key="today_occasion",
                                    default=settings.get("default_occasion", "casual")) or "casual"
    by_id = {it["id"]: it for it in items}
    day = time.strftime("%Y-%m-%d")
    path = CLOSET.root / "today.json"
    saved = todays.load_pick(path, day, occasion, level, by_id)
    if saved:
        o = Outfit(items=[by_id[i] for i in saved["ids"]], score=saved["score"], reasons=saved["reasons"])
    else:
        skipped = todays.load_state(path, day, occasion, level)["skipped"]
        days = int(settings.get("repeat_days", DEFAULT_REPEAT_DAYS))
        avoid = avoid_cores(CLOSET.load_wear_log(), {it["id"]: it for it in all_items}, days)
        kw = dict(feedback=CLOSET.load_feedback(), **model_scoring(items))
        o = todays.pick(items, occasion, level, avoid, skipped, **kw)
        if o is None and skipped:  # skipped every option: start over from the best
            skipped = []
            o = todays.pick(items, occasion, level, avoid, skipped, **kw)
        if o is None:
            st.warning("No outfit possible today: everything was worn recently or is in the wash. "
                       "Lower *Don't repeat outfits for* in ⚙️ Settings, or mark items clean.")
            return
        todays.save_pick(path, o, occasion, level, skipped, day)
    st.markdown("#### Today's outfit")
    outfit_card(o, "today", {"occasion": occasion, "weather": level, "source": "today"})
    if st.button("🔄 Show me another", key="today_another"):
        todays.skip(path, day, occasion, level)
        st.rerun()


# ---------------------------------------------------------------------------
# More tab: tools
# ---------------------------------------------------------------------------
@st.cache_resource(max_entries=2)
def outfit_index(items_key: tuple, emb_key: float):
    """The closet's OutfitIndex (cached per closet version: items.json and compat vectors mtimes)."""
    from sweep.good import OutfitIndex

    model = load_compat_model()
    return OutfitIndex(load_items(), CLOSET.load_compat_embeddings(model.encoder), model)


def closet_index():
    """OutfitIndex for the whole closet, or None (with a message) if the model can't score it."""
    items = load_items()
    model = load_compat_model()
    if model is None:
        st.info("The learned outfit model isn't bundled, so this tool is unavailable.")
        return None
    compat_embeddings(items)  # fills in any missing vectors first
    p = CLOSET.root / "compat_embeddings.npz"
    idx = outfit_index((len(items), CLOSET.items_path.stat().st_mtime), p.stat().st_mtime if p.exists() else 0.0)
    if idx.threshold is None:
        st.warning("No good-outfit threshold for this model: run `python -m compat.calibrate_good` on the Mac.")
        return None
    return idx


VERDICT_STYLE = {"great": ("✅", "Great buy"), "okay": ("🤔", "Okay"), "skip": ("⛔", "Skip it")}


def tryon_tool():
    st.markdown("#### Will this go with my closet?")
    st.caption("A photo of something you're thinking of buying: in a store, or a screenshot of a product page. "
               "Nothing is added to your closet unless you tap **I bought it**.")
    idx = closet_index()
    if idx is None:
        return
    photo = st.file_uploader("Photo of the item", type=["jpg", "jpeg", "png", "webp"], key="tryon_upload")
    if st.toggle("Use the camera instead", key="tryon_cam_on"):
        photo = st.camera_input("Take a photo", key="tryon_cam") or photo
    job = job_slot()["job"]
    busy = bool(job and not job.done)
    if photo is not None and st.button("Check it", type="primary", key="tryon_go", disabled=busy):
        import numpy as np
        from PIL import Image, ImageOps

        from sweep.models import get_compat_embedder, get_detector, get_embedder, get_segmenter
        from sweep.tryon import analyze_photo

        img = np.asarray(ImageOps.exif_transpose(Image.open(photo)).convert("RGB"))
        if max(img.shape[:2]) > 1024:
            s = 1024 / max(img.shape[:2])
            img = np.asarray(Image.fromarray(img).resize((round(img.shape[1] * s), round(img.shape[0] * s))))
        with st.spinner("Finding the item and comparing it with your closet… (first time loads the models)"):
            st.session_state.tryon = analyze_photo(img, get_detector(), get_segmenter(), get_embedder(),
                                                   get_compat_embedder(idx.model.encoder))
    if busy:
        st.caption("A scan is running on the Mac; check items when it's done.")
    cand = st.session_state.get("tryon")
    if cand is None:
        return
    from sweep.tryon import add_to_closet, evaluate

    items = load_items()
    by_id = {it["id"]: it for it in items}
    ids_e, vecs = CLOSET.load_embeddings()
    v = evaluate(idx, cand, dict(zip(ids_e, vecs)), by_id)
    c1, c2 = st.columns([1, 2])
    c1.image(cand.cutout, width="stretch")
    icon, title = VERDICT_STYLE[v.label]
    c2.markdown(f"### {icon} {title}")
    c2.markdown(f"**{cand.item['color']['name']} {cand.item['subtype']}** · {v.n_good} good outfits with your closet")
    c2.caption(v.reason + ("" if cand.detected else " (No garment found, so the whole photo was used.)"))
    if v.similar:
        st.warning("You already own something very similar: " + ", ".join(item_label(by_id[i]) for i, _ in v.similar[:2]))
    by_all = {**by_id, cand.item["id"]: {**cand.item, "image": "", "thumb": ""}}
    for k, g in enumerate(v.best):
        st.caption(f"Outfit {k + 1}")
        with st.container(border=True):
            for it in grid([by_all[i] for i in g.ids], max(3, len(g.ids))):
                if it["id"] == cand.item["id"]:
                    st.image(cand.cutout, width="stretch")
                    st.markdown("<p class='item-cap'>✨ new</p>", unsafe_allow_html=True)
                else:
                    thumb(it)
    b1, b2 = st.columns(2)
    if b1.button("🛍️ I bought it", key="tryon_bought"):
        add_to_closet(CLOSET, cand, idx.model.encoder)
        st.session_state.tryon = None
        st.toast("Added to your closet")
        st.rerun()
    if b2.button("Clear", key="tryon_clear"):
        st.session_state.tryon = None
        st.rerun()


@st.cache_resource(max_entries=8)
def cached_gaps(version: tuple, category: str | None, _idx, _catalog):
    from sweep.gaps import find_gaps

    return find_gaps(_idx, _catalog, top=5, category=category)


def image_or_icon(path, category: str) -> None:
    if path.exists():
        st.image(str(path), width="stretch")
    else:
        st.markdown(f"<p style='font-size:2.2rem;text-align:center'>{CAT_ICON.get(category, '👕')}</p>",
                    unsafe_allow_html=True)


def gaps_tool():
    from sweep.gaps import load_catalog, shopping_link

    st.markdown("#### Closet gaps")
    st.caption("The one thing to add that would unlock the most new good outfits with what you own. "
               "Ideas come from ~700 kinds of item in the Polyvore catalog; kinds you already own are skipped.")
    catalog = load_catalog()
    if catalog is None:
        st.info("Build the item catalog once on the Mac: `python -m compat.build_catalog` (about 10 s).")
        return
    idx = closet_index()
    if idx is None:
        return
    cat = st.segmented_control("Kind", ["any"] + CATEGORIES, default="any", key="gaps_cat",
                               format_func=lambda c: "Any" if c == "any" else f"{CAT_ICON[c]} {c}") or "any"
    p = CLOSET.root / "compat_embeddings.npz"
    version = (len(idx), CLOSET.items_path.stat().st_mtime, p.stat().st_mtime if p.exists() else 0.0)
    with st.spinner("Trying ~700 kinds of item against your closet…"):
        gaps = cached_gaps(version, None if cat == "any" else cat, idx, catalog)
    if not gaps:
        st.info("Nothing in the catalog would add a good outfit. Scan more of your closet first.")
        return
    by_id = {it["id"]: it for it in load_items()}
    for rank, g in enumerate(gaps):
        with st.container(border=True):
            c1, c2 = st.columns([1, 3])
            with c1:
                image_or_icon(catalog.thumb(g.item), g.category)
            title = f"**{g.label}**" if rank else f"### ⭐ {g.label}"
            c2.markdown(title)
            c2.caption(f"+{g.n_new:,.0f} new good outfits · {CAT_ICON[g.category]} {g.category}")
            link = shopping_link(g)  # placeholder: no shopping or affiliate links yet
            c2.caption(f"[Where to buy]({link})" if link else "🔗 Shopping links: coming later")
            if rank == 0:
                for k, ex in enumerate(g.examples):
                    st.caption(f"Example outfit {k + 1}")
                    cols = st.columns(max(3, len(ex.ids)))
                    for col, i in zip(cols, ex.ids):
                        with col:
                            if i in by_id:
                                thumb(by_id[i])
                            else:
                                image_or_icon(catalog.thumb(g.item), g.category)
                                st.markdown(f"<p class='item-cap'>✨ {g.label}</p>", unsafe_allow_html=True)


PACKING_EXPLAINER = """
**How it chooses.** Every day needs its own outfit, and so does each event. An outfit can fill a slot if
it's a *good outfit* (the learned model likes it), is about as dressy as the occasion, and is warm enough
(or light enough) for the weather. The goal is the **fewest items** that give every slot a *different*
outfit.

That's a classic puzzle called **set cover**: choose the fewest pieces so that everything is covered.
Finding the perfect answer means trying an enormous number of combinations, so Sweep does what most
planners do, a **greedy** search:

1. If the things already in the suitcase make another suitable outfit, use it. It's free.
2. Otherwise, add the outfit that needs the fewest new items, preferring ones that would also suit
   other days, then the best-looking one.
3. Repeat until every day is covered.

This is known to come out close to the best possible answer, and step 1 is where the savings come
from: versatile pieces (jeans, white sneakers, a good jacket) get reused across many outfits.
"""


def pack_tool():
    from sweep.packing import plan_packing, slots_for

    st.markdown("#### Packing")
    idx = closet_index()
    if idx is None:
        return
    settings = CLOSET.load_settings()
    c1, c2 = st.columns(2)
    days = c1.number_input("Days", 1, 30, 5, key="pack_days")
    daily = c2.selectbox("Most days are", list(OCCASIONS), key="pack_daily",
                         index=list(OCCASIONS).index(settings.get("default_occasion", "casual")))
    weather = st.segmented_control("Weather", list(WEATHER), default="mild", key="pack_weather") or "mild"
    st.caption("Plus these events (each gets its own outfit):")
    events = {}
    cols = st.columns(3)
    for k, occ in enumerate(o for o in OCCASIONS if o not in (daily, "lounge")):
        n = cols[k % 3].number_input(occ, 0, 10, 0, key=f"pack_ev_{occ}")
        if n:
            events[occ] = int(n)
    use_wash = st.toggle("Include items that are in the wash", key="pack_wash")
    if st.button("Plan my packing", type="primary", key="pack_go"):
        exclude = frozenset() if use_wash else frozenset(it["id"] for it in load_items() if it.get("in_wash"))
        st.session_state.pack_plan = plan_packing(idx, slots_for(int(days), daily, events), weather, exclude)
    with st.expander("How does it choose?"):
        st.markdown(PACKING_EXPLAINER)
    plan = st.session_state.get("pack_plan")
    if plan is None:
        return
    by_id = {it["id"]: it for it in load_items()}
    for n in plan.notes:
        st.markdown(f"• {n}")
    st.markdown(f"**Pack these {len(plan.items)}:**")
    for it in grid([by_id[i] for i in plan.items if i in by_id], 4):
        thumb(it)
    for s, o in plan.assignments:
        with st.container(border=True):
            st.caption(f"{s.label} · {s.occasion}")
            for it in grid([by_id[i] for i in o.ids if i in by_id], max(3, len(o.ids))):
                thumb(it, caption=False)


SUGGESTION_STYLE = {"donate": "💝 Donate", "resell": "🏷️ Resell", "keep": "📌 Keep"}


def declutter_tool():
    from sweep.declutter import review

    st.markdown("#### Rarely worn")
    st.caption("Items you haven't worn lately, and items that make few good outfits. Suggestions only: "
               "nothing is removed unless you delete it yourself in the Closet tab.")
    idx = closet_index()
    if idx is None:
        return
    days = st.number_input("Not worn in (days)", 7, 730, 90, step=7, key="declutter_days")
    log = CLOSET.load_wear_log()
    if not log:
        st.caption("No wear history yet: tap **👕 I wore this** on outfits. Until then, items count from the day "
                   "they were added.")
    reviews = review(load_items(), log, idx.good_counts_per_item(), int(days))
    if not reviews:
        st.success("Everything gets worn and pairs well. Nothing to clear out.")
        return
    counts = {k: sum(r.suggestion == k for r in reviews) for k in SUGGESTION_STYLE}
    st.caption(" · ".join(f"{SUGGESTION_STYLE[k]}: {n}" for k, n in counts.items() if n))
    for r in reviews:
        with st.container(border=True):
            c1, c2 = st.columns([1, 3])
            with c1:
                thumb(r.item, caption=False)
            c2.markdown(f"**{item_label(r.item)}** · {SUGGESTION_STYLE[r.suggestion]}")
            c2.caption(r.reason)


def share_picture(it: dict):
    """An item's cutout as a product shot on white (None if the image is missing)."""
    import numpy as np
    from PIL import Image

    from sweep.embed import product_shot

    p = CLOSET.root / it["image"]
    if not p.exists():
        return None
    im = np.asarray(Image.open(p).convert("RGBA"))
    return product_shot(im)


def share_tool():
    from sweep.share import comparison_image

    st.markdown("#### Ask friends")
    st.caption("Make an “A or B?” picture of two outfits and send it to friends.")
    options = []
    p = CLOSET.root / "today.json"
    by_id = {it["id"]: it for it in load_items()}
    if p.exists():
        import json
        ids = json.loads(p.read_text()).get("ids") or []
        if ids and all(i in by_id for i in ids):
            options.append(("Today's outfit", [by_id[i] for i in ids]))
    for k, o in enumerate(st.session_state.get("outfits") or []):
        options.append((f"Suggestion {k + 1}", o.items))
    if len(options) < 2:
        st.info("Open the **Outfits** tab first to get outfits to compare.")
        return
    label = lambda k: f"{options[k][0]}: " + " + ".join(it["subtype"] for it in options[k][1])
    a = st.selectbox("Option A", range(len(options)), index=0, format_func=label, key="share_a")
    b = st.selectbox("Option B", range(len(options)), index=1, format_func=label, key="share_b")
    if a == b:
        st.warning("Pick two different outfits.")
        return
    title = st.text_input("Question", "Which outfit?", key="share_title", max_chars=30)
    pic = lambda its: [(share_picture(it), f"{it['color']['name']} {it['subtype']}") for it in its]
    png = comparison_image(pic(options[a][1]), pic(options[b][1]), title or "Which outfit?")
    st.image(png, width="stretch")
    st.download_button("⬇️ Save picture", png, file_name="sweep-which-outfit.png", mime="image/png", key="share_dl")
    st.caption("🗳️ Voting links: coming later. TODO: needs Sweep hosted online so friends' phones can reach it; "
               "for now, send the picture and ask them to reply A or B.")


MORE_TOOLS = {"tryon": ("🛍️ Will it go?", tryon_tool), "gaps": ("🧩 Gaps", gaps_tool), "pack": ("🧳 Pack", pack_tool),
              "declutter": ("🧹 Rarely worn", declutter_tool), "share": ("📣 Ask friends", share_tool)}


def more_tab():
    tool = st.segmented_control("Tool", list(MORE_TOOLS), key="more_tool", default="tryon",
                                format_func=lambda k: MORE_TOOLS[k][0], label_visibility="collapsed") or "tryon"
    MORE_TOOLS[tool][1]()


# ---------------------------------------------------------------------------
st.markdown("### 🧺 Sweep")
today, outfits, closet, scan, more = st.tabs(["Today", "Outfits", "Closet", "Scan", "More"])
with today:
    today_tab()
with outfits:
    outfits_tab()
with closet:
    closet_tab()
with scan:
    scan_tab()
with more:
    if load_items():
        more_tab()
    else:
        st.info("Scan your closet first.")
settings_panel()
