"""
Stage 1 — extract MediaPipe hand landmarks from every dataset image.

Input : data/isl-train.parquet   (columns: image, label)   [run download_dataset.sh]
Output: data/landmarks.npz       (X float32 [N,127], y int, labels list, stats)

Feature spec (MUST match ../app.js exactly):
  * up to 2 hands, sorted by wrist x (image coords, left→right)
  * per hand: 21 landmarks x 3 (x,y,z) = 63 values
    centred on the wrist (landmark 0) and scaled by dist(wrist, middle_mcp=9)
  * hand 2 slots are zero-filled when absent; feature[126] = 1 iff 2 hands seen
  * images where no hand is found get all-zero features (dropped at train time)
"""
import io, os, sys, time
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PARQUET = os.path.join(ROOT, "data", "isl-train.parquet")
# Runtime copy shipped with the web app (same file the browser uses) if present.
MODEL = os.path.join(ROOT, "hand_landmarker.task")
if not os.path.exists(MODEL):
    MODEL = os.path.join(HERE, "hand_landmarker.task")
OUT = os.path.join(ROOT, "data", "landmarks.npz")

LABELS = ["1","2","3","4","5","6","7","8","9","A","B","C","D","E","F","G","H",
          "I","J","K","L","M","N","O","P","Q","R","S","T","U","V","W","X","Y","Z"]
FEAT_DIM = 127


def feats_from_hands(hands):
    """hands: list of hands, each a sequence of 21 (x,y,z). Returns 127-vector."""
    out = np.zeros(FEAT_DIM, dtype=np.float32)
    hands = sorted(hands, key=lambda h: h[0][0])[:2]          # by wrist x
    for i, h in enumerate(hands):
        pts = np.asarray(h, dtype=np.float64)                  # 21 x 3
        pts = pts - pts[0]                                     # centre on wrist
        scale = np.linalg.norm(pts[9])                         # wrist->middle MCP
        if scale > 1e-9:
            pts = pts / scale
        out[i*63:(i+1)*63] = pts.reshape(-1).astype(np.float32)
        if i == 1:
            out[126] = 1.0
    return out


def _worker(chunk):
    """chunk = (start, end) row indices. Returns (rows_feat, rows_y, n_detected, n_two)."""
    import mediapipe as mp
    from mediapipe.tasks.python import vision
    from mediapipe.tasks.python.core.base_options import BaseOptions
    import pyarrow.parquet as pq

    opts = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL),
        running_mode=vision.RunningMode.IMAGE, num_hands=2,
        min_hand_detection_confidence=0.3, min_hand_presence_confidence=0.3)
    lmkr = vision.HandLandmarker.create_from_options(opts)

    pf = pq.ParquetFile(PARQUET)
    table = pf.read(columns=["image", "label"])
    images, labels = table.column("image").to_pylist(), table.column("label").to_pylist()
    start, end = chunk
    X = np.zeros((end - start, FEAT_DIM), dtype=np.float32)
    y = np.asarray(labels[start:end], dtype=np.int64)
    n_det = n_two = 0
    t0 = time.time()
    for k in range(start, end):
        im = images[k]
        data = im["bytes"] if isinstance(im, dict) else im
        arr = np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))
        res = lmkr.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=arr))
        hands = [[(p.x, p.y, p.z) for p in hand] for hand in (res.hand_landmarks or [])]
        hands = [h for h in hands if len(h) == 21]
        if hands:
            n_det += 1
            n_two += len(hands) >= 2
            X[k - start] = feats_from_hands(hands)
        if (k - start + 1) % 2000 == 0:
            print(f"  rows {start}..{k+1}: {time.time()-t0:.0f}s detect={n_det}", flush=True)
    try:
        lmkr.close()
    except Exception:
        pass
    return X, y, n_det, n_two


if __name__ == "__main__":
    import multiprocessing as mp_pool
    import pyarrow.parquet as pq
    n = pq.ParquetFile(PARQUET).metadata.num_rows
    print(f"{n} images | extracting landmarks (2 workers)…", flush=True)
    chunks = [(0, n // 2), (n // 2, n)]
    with mp_pool.Pool(2) as pool:
        parts = pool.map(_worker, chunks)
    X = np.concatenate([p[0] for p in parts]); y = np.concatenate([p[1] for p in parts])
    n_det = sum(p[2] for p in parts); n_two = sum(p[3] for p in parts)
    np.savez_compressed(OUT, X=X, y=y, labels=np.array(LABELS),
                        stats=np.array([n, n_det, n_two]))
    print(f"Saved {OUT}: X{X.shape}  detected={n_det}/{n} ({n_det/n:.1%})  two-hands={n_two} ({n_two/n:.1%})")
