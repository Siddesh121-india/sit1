# SignVision — Indian Sign Language (ISL) Detector

A web app that reads **Indian Sign Language alphabet signs (A–Z) and numbers (1–9)**
from a **live camera** or an **uploaded photo**, shows the letter with a confidence
score, builds it into a sentence, and can speak the sentence aloud.

Built for classrooms where deaf & mute students sign and hearing students/teachers
can't yet follow — point the camera at a sign, get the letter instantly.

> **Accuracy (measured, not claimed): 99.95%** on 8,473 held-out test images the
> model never trained on — 99.98% when those test signs are mirrored (shown with
> the other hand), and 99.93% on strongly augmented copies of that test set.
> Full report below; the app's *Model report* section shows the same numbers live
> from `model.json`.

---

## Run it

Camera access requires a **secure context** — `http://localhost` counts, `file://` does not.

```bash
cd isl-sign-vision
python3 -m http.server 8000
# open http://localhost:8000
```

Requires internet on first load (the MediaPipe Tasks WASM runtime is loaded from
the jsDelivr CDN; the hand-landmark model itself, `hand_landmarker.task`, is
served locally with the app). Everything else — hand tracking and the neural
network — runs **100% in the browser**; no video or images ever leave the device.

| Mode | How |
|---|---|
| 🎥 **Live camera** | *Start camera*, sign a letter, hold steady ~1 s. Confident, agreeing frames lock the letter into the sentence builder automatically. Lower your hand, then sign again to repeat a letter. |
| 🖼️ **Upload image** | Click *Choose image*, or drag & drop / paste (Ctrl+V) a photo. Shows predicted letter + top-3 matches + the tracked hand landmarks. Press *Add current letter* to include it in the sentence. |
| 🔊 **Speak** | *Speak it* reads the built sentence aloud (en-IN voice). Space / ⌫ / Clear edit it. |

### Tips for accurate reads
Light the hand (no back-light) · palm facing camera, fingers spread · whole hand
in frame, **filling about half the frame height** (both hands for two-hand signs) ·
plain background · hold steady ~1 s · if confidence stays low, adjust
angle/distance and re-sign (low-confidence frames never enter the sentence).
Either hand works — the model is trained with mirrored copies.

**Showing a printed/screen alphabet chart instead of a real hand?** The tracker
cannot resolve dozens of tiny chart hands at once (a whole-chart photo detects
~0 hands). In *Upload* mode, **tap one symbol** to zoom-detect just that hand —
and expect best results when that single symbol fills the frame, ideally a
clear photo of a real hand rather than a photo of a screen (glare/moiré).

---

## How it works

```
video / photo
  └─ MediaPipe Hands ──► 21 landmarks per hand (x,y,z), up to 2 hands
       └─ Normalise: subtract wrist, divide by wrist→middle-finger distance
          (127-vector: 2×63 landmark coords + 2nd-hand flag)
            └─ MLP neural network 127 → 256 → 128 → 35 (ReLU + softmax)
                 └─ letter + confidence → temporal voting (live) → sentence → TTS
```

Why landmarks instead of raw pixels? 21 joint positions capture the *shape* of the
sign while discarding background, clothing, skin tone, lighting, camera distance
and hand size. That invariance is what makes high accuracy reachable and robust
with a modest model — and the whole classifier fits in a 1.5 MB JSON file that
runs as plain matrix math in JavaScript (`model.json`, see `app.js: predict()`).

JavaScript feature extraction mirrors the Python training extraction **exactly**
(same hand sorting, centring, scaling) — verified by `train/parity_check.js`:
browser forward pass reproduces scikit-learn probabilities to <1e-6.

---

## Results (this shipped model)

Trained by `train/train.py`; raw numbers in `metrics.json`. Split: stratified
random 80/20 (seed 42); the test fold was never trained on **or** augmented.

| Metric | Value |
|---|---|
| **Held-out test accuracy** | **99.95%** (4 errors / 8,473) |
| Mirrored-test accuracy (signs shown with the other hand) | **99.98%** |
| Train accuracy | 100.00% |
| Augmented-test accuracy (±25° rotation, scale, jitter) | 99.93% |
| Augmented-test accuracy (±35° rotation, stronger jitter) | 99.30% |
| Weakest signs (recall) | Q 99.5% · A/B/C 99.6% (all others 100%) |
| Images | 42,745 total · 42,364 usable (hand detected) · 33,891 train / 8,473 test |
| Two-hand sign images | 19,244 (45%) |

### Honest limits
- A random split over a photo dataset contains near-duplicate photos, so 99.95%
  is optimistic versus *brand-new signers in a new room*. The augmented-test
  numbers (99.93% / 99.30%) probe robustness to pose changes, but your mileage
  depends on lighting/backgrounds/signing style — see the tips above.
- ISL has regional/school variation and one- vs two-handed variants. This model
  covers the standard open dataset's alphabet & numbers. For *your* students
  specifically, fine-tune with photos of their own signing (next section) — a
  few hundred images per sign typically adapts the model to a signer.
- Continuous word/sentence-level ISL uses movement, face and context; that's a
  larger research problem. This app spells words letter-by-letter, which is how
  the alphabet is taught and used for names/terms.

---

## Dataset (open source, large)

[Hemg/Indian_sign_language_dataset](https://huggingface.co/datasets/Hemg/Indian_sign_language_dataset)
on Hugging Face — **42,745 labelled ISL images, 35 classes (1–9, A–Z), ~1,200 per
class**, 128×128 px. No account/key needed.

Alternatives worth knowing: Kaggle's *Indian Sign Language* set (same source),
the Wikipedia/ISLRTC dictionary videos on data.gov.in (word-level signs, video),
and Roboflow Universe ISL alphabet sets. To aim beyond the alphabet (common
words), you'd extract landmark *sequences* from those videos and train a
sequence model (LSTM/Transformer) — the landmark features here carry over.

---

## Reproduce / retrain / fine-tune

```bash
cd isl-sign-vision
python3 -m venv .venv && . .venv/bin/activate
pip install -r train/requirements.txt

bash train/download_dataset.sh     # dataset parquet (279 MB) + MediaPipe model
python train/extract.py            # landmarks for all images → data/landmarks.npz
python train/train.py              # MLP + augmentation → model.json, metrics.json
node train/parity_check.js         # proves browser math == trained model
python3 -m http.server 8000        # serve the app
```

Training details: scikit-learn `MLPClassifier(256,128)`, Adam, 70 epochs on
203,346 rows (33,891 train images ×4 with landmark-space augmentation —
±18° in-plane rotation, 0.85–1.15 scale, σ=0.01 jitter — plus mirrored
copies so signs work with either hand / in mirrored selfie photos). Full extraction took
~10 min on 2 CPU cores; training <1 min. Options: `train.py --epochs 120 --augment 5`.

**Fine-tune on your own students:** collect front-facing photos per sign into
folders `mydata/A/*.jpg`, `mydata/B/*.jpg`, … then convert to the parquet format
`extract.py` expects:

```python
import os, io, pandas as pd
from PIL import Image
rows = []
for label, name in enumerate("123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"):
    d = f"mydata/{name}"
    for f in os.listdir(d):
        b = io.BytesIO(); Image.open(f"{d}/{f}").convert("RGB").save(b, format="JPEG")
        rows.append({"image": {"bytes": b.getvalue()}, "label": label})
pd.DataFrame(rows).to_parquet("data/isl-train.parquet")
```

Then run `extract.py && train.py` as above. Mix in a slice of the original
dataset if you want to keep general coverage while specialising.

---

## Project layout

```
isl-sign-vision/
├── index.html        # UI: live camera, upload, sentence builder, model report
├── styles.css
├── app.js            # MediaPipe + feature extraction + MLP inference + TTS
├── model.json        # exported MLP weights + metadata (the shipped model, 1.5 MB)
├── metrics.json      # full classification report from the training run
├── hand_landmarker.task  # MediaPipe model used by BOTH browser and training (7.5 MB)
└── train/
    ├── download_dataset.sh
    ├── extract.py    # parquet images → landmarks.npz (feature spec lives here)
    ├── train.py      # split → augment → MLP → export model.json
    ├── parity_check.js
    └── requirements.txt
```

## Tech
MediaPipe Tasks HandLandmarker — the *same* `.task` model in the browser and in
training (the legacy `@mediapipe/hands` JS model gives different landmarks and
measured noticeably worse here: 3/5 vs 5/5 on test photos) · scikit-learn MLP ·
vanilla JS inference (no TF.js needed) · Web Speech API for TTS · no backend.
