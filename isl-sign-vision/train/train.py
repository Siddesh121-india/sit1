"""
Stage 2 — train the landmark classifier and export it for the browser.

Input : data/landmarks.npz        (from extract.py)
Output: ../model.json             (MLP weights + metadata, consumed by ../app.js)
        ../metrics.json           (full accuracy report)

Method
------
* Stratified 80/20 split — the 20% test set is NEVER trained on (nor augmented).
* Augmentation (train fold only, feature-space): random in-plane rotation
  (±18°), per-hand scale (0.85–1.15), gaussian jitter (σ=0.01). Each original
  sample also enters once unaugmented.
* Classifier: sklearn MLP (256→128, ReLU, Adam). Exported weights run plain
  matrix-multiply in JavaScript — no TF.js / server needed at inference.

Usage:  python extract.py && python train.py [--epochs 80] [--augment 3]
"""
import argparse, json, os, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def augment(X, rng, copies):
    """Return X plus `copies` augmented copies (rotation/scale/jitter)."""
    out = [X]
    n = len(X)
    for _ in range(copies):
        A = X.copy()
        theta = rng.uniform(-0.31, 0.31, size=n)               # ≈ ±18°
        cos, sin = np.cos(theta), np.sin(theta)
        for base in (0, 63):
            pts = A[:, base:base+63].reshape(n, 21, 3)
            x, y = pts[:, :, 0].copy(), pts[:, :, 1].copy()
            pts[:, :, 0] = x * cos[:, None] - y * sin[:, None]
            pts[:, :, 1] = x * sin[:, None] + y * cos[:, None]
            s = rng.uniform(0.85, 1.15, size=(n, 1, 1))
            A[:, base:base+63] = (pts * s).reshape(n, 63)
        A += rng.normal(0, 0.01, size=A.shape).astype(np.float32)
        A[:, 126] = X[:, 126]                                  # flags untouched
        out.append(A)
    return np.concatenate(out)


def mirror(X):
    """Mirror-image copy: negate x of every landmark. Hand order reverses
    (sorting by wrist-x flips), so the two hand slots swap when both hands
    are present; single-hand samples stay in slot 1. This teaches the model
    both-handedness — the same sign shown with the other hand (or a mirrored
    selfie photo) must still read correctly."""
    A = X.copy()
    n = len(X)
    h1 = A[:, 0:63].reshape(n, 21, 3).copy()
    h2 = A[:, 63:126].reshape(n, 21, 3).copy()
    h1[:, :, 0] *= -1
    h2[:, :, 0] *= -1
    two = X[:, 126] > 0.5
    out1, out2 = h1, h2
    out1[two], out2[two] = h2[two], h1[two]                    # swap only if 2 hands
    A[:, 0:63] = out1.reshape(n, 63)
    A[:, 63:126] = out2.reshape(n, 63)
    return A


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=70)
    ap.add_argument("--augment", type=int, default=3, help="augmented copies per sample")
    ap.add_argument("--no-mirror", action="store_true", help="disable mirror augmentation")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    from sklearn.neural_network import MLPClassifier
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score, classification_report

    d = np.load(os.path.join(ROOT, "data", "landmarks.npz"), allow_pickle=True)
    X, y, labels = d["X"], d["y"], [str(s) for s in d["labels"]]
    stats = d["stats"] if "stats" in d else None

    keep = np.abs(X).sum(axis=1) > 0                            # drop no-hand images
    dropped = int((~keep).sum())
    X, y = X[keep], y[keep]
    print(f"usable samples: {len(X)} (dropped {dropped} with no detected hand)")

    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=0.20, random_state=args.seed, stratify=y)
    print(f"train={len(Xtr)}  test={len(Xte)}")

    rng = np.random.default_rng(args.seed)
    t0 = time.time()
    Xtr_aug = augment(Xtr, rng, args.augment)
    ytr_aug = np.tile(ytr, args.augment + 1)
    if not args.no_mirror:
        # mirrored copies of [originals + first augmented block] (other-hand signs)
        head = Xtr_aug[:2 * len(Xtr)]
        Xtr_aug = np.concatenate([Xtr_aug, mirror(head)])
        ytr_aug = np.concatenate([ytr_aug, np.tile(ytr, 2)])
    print(f"augmentation ({'mirror+' if not args.no_mirror else ''}x{args.augment+1}): "
          f"{len(Xtr_aug)} train rows ({time.time()-t0:.0f}s)")

    clf = MLPClassifier(hidden_layer_sizes=(256, 128), activation="relu",
                        solver="adam", alpha=1e-4, batch_size=256,
                        learning_rate_init=1e-3, max_iter=args.epochs,
                        random_state=args.seed, verbose=False)
    clf.fit(Xtr_aug, ytr_aug)
    print(f"trained in {time.time()-t0:.0f}s  loss={clf.loss_:.4f}")

    pred = clf.predict(Xte)
    acc = accuracy_score(yte, pred)
    train_acc = accuracy_score(ytr, clf.predict(Xtr))
    mirror_acc = accuracy_score(yte, clf.predict(mirror(Xte)))
    print(f"\nTEST ACCURACY: {acc:.4%}   (train acc {train_acc:.4%})")
    print(f"MIRRORED-TEST ACCURACY (other-hand signs): {mirror_acc:.4%}")
    print(classification_report(yte, pred, target_names=labels, digits=4, zero_division=0))

    # parity check: JS must reproduce sklearn probabilities from model.json
    probs = clf.predict_proba(Xte[:200])
    with open(os.path.join(ROOT, "data", "test_check.json"), "w") as f:
        json.dump({"X": np.round(Xte[:200], 6).tolist(), "y": yte[:200].tolist(),
                   "probs": np.round(probs, 6).tolist()}, f)

    # ---- export weights for the browser -------------------------------------
    layers = []
    acts = ["relu"] * (len(clf.coefs_) - 1) + ["softmax"]
    for W, b, act in zip(clf.coefs_, clf.intercepts_, acts):
        layers.append({
            "weights": np.round(W, 5).tolist(),                # [in][out]
            "bias": np.round(b, 5).tolist(),
            "activation": act,
        })
    meta = {
        "testAccuracy": round(float(acc), 4),
        "mirroredTestAccuracy": round(float(mirror_acc), 4),
        "trainAccuracy": round(float(train_acc), 4),
        "nImages": int(stats[0]) if stats is not None else int(len(X)),
        "nUsable": int(len(X)), "nTrain": int(len(Xtr)), "nTest": int(len(Xte)),
        "nDroppedNoHand": dropped,
        "nTwoHand": int(stats[2]) if stats is not None else 0,
        "classes": len(labels), "featureDim": int(X.shape[1]),
        "architecture": "MLP 127->256->128->35 (ReLU, softmax)",
        "augmentation": f"rotation±18°, scale, jitter σ=0.01, mirror/other-hand (x{args.augment+1}+mirror train rows)",
        "split": "stratified random 80/20, seed 42; test never trained/augmented",
        "dataset": "Hemg/Indian_sign_language_dataset (Hugging Face, open)",
        "features": "MediaPipe 21 landmarks x<=2 hands, wrist-centred, wrist->middle-MCP scaled, +2nd-hand flag",
    }
    # per-class recall (honest worst-case view)
    rep = classification_report(yte, pred, target_names=labels, output_dict=True, zero_division=0)
    meta["worstClasses"] = sorted(
        [(lab, round(float(rep[lab]["recall"]), 4)) for lab in labels], key=lambda t: t[1])[:6]
    meta["perClassRecall"] = {lab: round(float(rep[lab]["recall"]), 4) for lab in labels}

    model = {"labels": labels, "layers": layers, "meta": meta}
    with open(os.path.join(ROOT, "model.json"), "w") as f:
        json.dump(model, f)
    with open(os.path.join(ROOT, "metrics.json"), "w") as f:
        json.dump({"meta": meta,
                   "report": {k: v for k, v in rep.items() if k in labels or k == "accuracy"}},
                  f, indent=1)
    size = os.path.getsize(os.path.join(ROOT, "model.json")) / 1024
    print(f"\nExported model.json ({size:.0f} KB) + metrics.json")


if __name__ == "__main__":
    main()
