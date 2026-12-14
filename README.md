# Sweep

Film your closet, get a tagged digital wardrobe, and get outfit suggestions from your iPhone.

```
video ─► frames ─► detect ─► segment ─► embed ─► dedupe ─► best crop ─► tag ─► closet/
         OpenCV    Grounding  SAM       Fashion-  cluster   sharpness    color, type,
         3 fps,    DINO       (box      CLIP      views of  × area ×     pattern,
         sharpest  (tiny)     prompts)            the same  score        formality,
                                                  garment                warmth
```

The models run on your Mac (Apple Silicon GPU via MPS). You use the app from your phone's browser over Wi-Fi.

## Setup (Mac, once)

```bash
cd Sweep
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

* The first scan downloads ~3 GB of models into `~/.cache/huggingface` (~1.5 GB for scanning, ~1.5 GB for the
  outfit model's image encoder). After that, everything runs offline.
* If you installed Python from python.org and see `CERTIFICATE_VERIFY_FAILED` anywhere, run
  `/Applications/Python\ 3.*/Install\ Certificates.command` once.
* For **More → Gaps**, build the item catalog once (needs the Polyvore data in `data/polyvore`, ~10 s):
  `.venv/bin/python -m compat.build_catalog`. It lives in `data/catalog/`, outside git.

## Use it from your iPhone

```bash
./run.sh
```

This prints the exact URL (your Mac's local IP, e.g. `http://192.168.1.23:8501`) and a QR code. Point the iPhone camera at the QR code. The phone has to be on the same Wi-Fi as the Mac.

* If macOS asks whether Python may accept incoming connections, click **Allow**.
* **Campus / office Wi-Fi** (e.g. eduroam, DukeBlue) usually blocks devices from reaching each other. Turn on
  **Personal Hotspot** on the iPhone, join it from the Mac, and run `./run.sh` again. It will print the
  hotspot address.
* `run.sh` raises the upload limit to 1 GB and keeps the Mac awake (`caffeinate`) while the server runs.
* Tip: Safari → Share → **Add to Home Screen** makes it open like an app.

### Features

**Good outfits.** Several features count *good outfits*: a top + bottom + shoes or a dress + shoes (optionally
with outerwear) that the learned outfit model scores at or above a threshold. The threshold is calibrated on
validation data, not picked by hand: it's the score that best separates real Polyvore outfits from fake ones
(82% of real outfits pass, 21% of fakes; `sweep/good_outfit.json`, `python -m compat.calibrate_good`).
`sweep/good.py` scores every outfit in a closet at once (~0.5 s for 150 items, cached).

| Tab | What it does |
|---|---|
| **Today** | One outfit for today, picked on open. Uses today's weather automatically (Open-Meteo, no API key; set your city once in ⚙️ Settings), skips laundry and recently worn outfits, and stays the same until you tap *Show me another*. Offline, it uses the morning's forecast or asks you for the weather. |
| **Outfits** | Pick an occasion and weather (and optionally an item that must be included). *Style scoring* switches between the learned model and the original color rules. 👍/👎 nudge future picks; **👕 I wore this** logs the outfit with today's date. |
| **Closet** | *Edit* fixes tags or deletes an item. *Select to wash, merge or delete*: mark items **🧺 In the wash** (left out of every suggestion) or **✨ Clean**, merge duplicates, or delete. **All clean** brings everything back. |
| **Scan** | Upload a closet video. It runs on the Mac in the background; new items are added, items already in the closet are skipped. |
| **More → 🛍️ Will it go?** | Photo of something you might buy (in a store, or a product-page screenshot): finds and cuts out the item, counts the good outfits it makes with your closet, shows the best 3, and says **great / okay / skip** compared with your typical item of that kind. Warns about look-alikes you own. Only **I bought it** adds it to the closet. |
| **More → 🧩 Gaps** | The one kind of item (e.g. "white sneakers") that would unlock the most new good outfits, with runner-ups and example outfits. Ideas come from ~700 kinds of item in the Polyvore catalog; kinds you own are skipped. Shopping links: placeholder only. |
| **More → 🧳 Pack** | Trip length, weather, usual occasion and events (e.g. 5 days, cold, 1 dinner): the fewest items that give every day its own good outfit of the right dressiness and warmth, with a day-by-day list. It's a set-cover problem, solved greedily; the app explains how in plain English. |
| **More → 🧹 Rarely worn** | Items not worn in N days and items that make few or no good outfits, each with **donate / resell / keep** and the reason. Never deletes anything. |
| **More → 📣 Ask friends** | An "A or B?" picture of two outfits to send to friends (Save picture → share sheet). Voting links are a TODO until Sweep is hosted online. |

⚙️ **Settings** (bottom of every page): city for the weather, usual occasion for Today, and how many days before a
worn outfit can be suggested again (default 7). Everything is stored in the closet folder (`items.json`,
`wear_log.json`, `settings.json`, `today.json`, ...).

### Filming tips

Pan slowly, left to right, about one hanger-width per second, and keep garments as unobstructed as you can. Several short videos (one per section) work better than one long one. Each one is appended to the closet.

## Command line

```bash
.venv/bin/python -m sweep.scan IMG_1234.MOV --out closet/
```

| flag | default | what it does |
|---|---|---|
| `--threshold` | 0.25 | dedupe distance; **raise** if one garment shows up as several items, **lower** if different garments get merged |
| `--min-detections` | 2 | drop "items" seen in fewer frames (one-off false detections) |
| `--box-threshold` | 0.3 | detector confidence; lower finds more, with more junk |
| `--fps` / `--keep` | 3 / 0.7 | sampling rate, and the minimum fraction of frames kept after blur filtering |
| `--device` | auto | force `mps`, `cuda` or `cpu` |
| `--no-debug` | | skip writing debug images |

### Seeing where things go wrong

Every scan writes `closet/debug/<scan_id>/`:

* `frames/`: kept frames; each file name includes the timestamp and sharpness score
* `detections/`: each frame with boxes, labels, scores and masks drawn on it
* `masks/`: every individual cutout
* `clusters/`: one contact sheet per cluster (= candidate item); the green border marks the crop chosen as the item photo. File names ending in `_dropped-few` / `_dropped-sliver` were filtered out.
* `summary.json`: counts and the config used

Typical fixes: a garment split across several `clusters/` sheets → raise `--threshold`. Two garments on one sheet → lower it. Missing garment with no box in `detections/` → lower `--box-threshold`.

## Colab (GPU backup)

Open `sweep_colab.ipynb` in Google Colab and follow the cells. You'll need the code as a zip:

```bash
zip -r sweep_code.zip sweep requirements.txt
zip -r closet.zip closet          # optional: so the Colab scan appends to your closet
```

The notebook gives you `closet.zip` back. Run `unzip -o closet.zip` in the Sweep folder to replace `closet/`.

## Try it without filming

```bash
.venv/bin/python scripts/make_demo_video.py     # downloads 12 product photos, renders an iPhone-style pan
.venv/bin/python -m sweep.scan scripts/demo_data/IMG_DEMO.MOV --out scripts/demo_data/closet
SWEEP_CLOSET=scripts/demo_data/closet ./run.sh
```

`scripts/demo_data/truth.json` has the dataset's real labels to compare against.

## How it works

* **Frames** (`sweep/frames.py`): samples by timestamp; OpenCV applies iPhone rotation metadata, with PyAV as a fallback decoder for HEVC. Blur is judged against neighboring frames (a plain sweater is less "sharp" than a busy shelf even when in focus), so only frames blurrier than their neighbors are dropped.
* **Detect** (`sweep/detect.py`): Grounding DINO with a clothing prompt; drops tiny or near-full-frame boxes, duplicate boxes, and boxes that cover only part of another garment.
* **Dedupe** (`sweep/dedupe.py`): agglomerative clustering on `cosine(FashionCLIP) + color + category penalty`, with a hard penalty for two detections in the same frame (they must be different garments). Detector labels are noisy (a coat is "dress" in one frame, "jacket" in the next), so related categories get only a small penalty. A final pass merges look-alike clusters that never share a frame, and drops clusters made only of thin strips at the frame edge.
* **Tag** (`sweep/tagging.py`, `sweep/colors.py`): the category is a vote between the detector and FashionCLIP. Color comes from k-means in LAB over masked pixels, mapped to 30 named colors with neutral/bold flags. Type and pattern come from FashionCLIP zero-shot; formality and warmth from a lookup table (`sweep/taxonomy.py`).
* **Outfit model** (`sweep/compat.py`, pure numpy; weights in `sweep/compat_model.npz`): the default outfit scorer. Each item is embedded with ZooClaw-FashionSigLIP2 from its best cutout, padded to a square product shot like the Polyvore images it was trained on (stored in `closet/compat_embeddings.npz`; the Outfits tab fills in items scanned before this existed). An MLP maps embeddings into a compatibility space, and each item's distance to the rest of the outfit is weighted by category-aware attention. Trained on Polyvore Outfits (disjoint) with a listwise fill-in-the-blank loss: test AUC 0.935, FITB 71.7% over 3 seeds; picked on validation (see `results/app.md`). It replaces the color, pattern and contrast rules; occasion, weather and feedback rules still apply. Export: `python -m compat.export <run> --out sweep/compat_model.npz`.
* **Outfits** (`sweep/outfits.py`, pure numpy): the **Style scoring** toggle switches between the learned model and the original color rules, for comparison. Color rules: color harmony (neutrals go with anything, one bold color is a statement, clashing bold hues are penalized), one pattern max, light/dark contrast, formality vs. occasion, warmth vs. weather (outerwear adds warmth), plus feedback. Picks are diversified so the top N don't all share the same items.

### Memory note (Apple Silicon)

By default, PyTorch lets the GPU allocate *more* than physical RAM on Apple Silicon, so a memory spike swaps the whole Mac to a crawl. `sweep/device.py` caps MPS at the system's recommended working set, and the detector runs one frame at a time on MPS. On a 16 GB M1 Pro, a 14 s video scans in about 75 s with no swapping.

## Tests

```bash
.venv/bin/python -m pytest
```

The tests use synthetic videos (including an HEVC `.MOV` with iPhone rotation metadata), synthetic garments, and a fake detector/segmenter/embedder, so they need no model downloads.

## Known limitations

* Shiny black shoes can come out "gray" (specular highlights dominate the pixels). Fix it in the Edit dialog.
* Garments that are only partly visible in every frame get tagged from that partial view (e.g. cropped jeans → "shorts").
* Only the item photo's dominant color and pattern are tagged; multicolor items also get a `secondary` color.
