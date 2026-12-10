"""Genuine experimental artefacts for the ABL-II report.
1) Confusion matrix of the SHIPPED model.json on the held-out test split
   (same seed-42 stratified split as train.py; data/landmarks.npz).
2) Training/validation accuracy+loss curves from a replication run:
   identical data blocks, augmentation, hyperparameters and seed as
   train/train.py, fitted epoch-by-epoch with warm_start so per-epoch
   history exists (sklearn's single fit() does not expose it)."""
import json, os, sys, time
import numpy as np
sys.path.insert(0, "isl-sign-vision/train")
from train import augment, mirror  # reuse project's own augmentation code

ROOT = "isl-sign-vision"
d = np.load(os.path.join(ROOT, "data/landmarks.npz"))
X, y = d["X"], d["y"]; labels = [str(s) for s in d["labels"]]
keep = np.abs(X).sum(1) > 0; X, y = X[keep], y[keep]
from sklearn.model_selection import train_test_split
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)
print("train/test:", len(Xtr), len(Xte), flush=True)

# ---- 1) confusion matrix from shipped model.json ---------------------------
m = json.load(open(os.path.join(ROOT, "model.json")))
def fwd(x):
    a = x
    for L in m["layers"]:
        a = a @ np.array(L["weights"]) + np.array(L["bias"])
        if L["activation"] == "relu":
            a = np.maximum(a, 0)
        else:
            e = np.exp(a - a.max(1, keepdims=True)); a = e / e.sum(1, keepdims=True)
    return a
pred = fwd(Xte).argmax(1)
from sklearn.metrics import confusion_matrix, accuracy_score
cm = confusion_matrix(yte, pred, labels=list(range(35)))
print("shipped-model test acc:", accuracy_score(yte, pred), "errors:", int(np.sum(pred != yte)), flush=True)
errs = [(labels[y], labels[p]) for y, p in zip(yte, pred) if y != p]
print("errors (true->pred):", errs)
json.dump({"labels": labels, "cm": cm.tolist(), "errors": errs,
           "test_acc": float(accuracy_score(yte, pred))},
          open("/tmp/kilo2/cm.json", "w"))

# ---- 2) epoch-wise replication training curves -----------------------------
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import log_loss
rng = np.random.default_rng(42)
Xa = augment(Xtr, rng, 3); ya = np.tile(ytr, 4)
head = Xa[:2 * len(Xtr)]
Xa = np.concatenate([Xa, mirror(head)]); ya = np.concatenate([ya, np.tile(ytr, 2)])
print("replication train rows:", len(Xa), flush=True)
clf = MLPClassifier(hidden_layer_sizes=(256, 128), activation="relu", solver="adam",
                    alpha=1e-4, batch_size=256, learning_rate_init=1e-3,
                    max_iter=1, warm_start=True, random_state=42)
hist = {"epoch": [], "train_acc": [], "val_acc": [], "train_loss": [], "val_loss": []}
t0 = time.time()
for ep in range(1, 71):
    clf.fit(Xa, ya)
    hist["epoch"].append(ep)
    hist["train_acc"].append(float(accuracy_score(ytr, clf.predict(Xtr))))
    pv = clf.predict_proba(Xte)
    hist["val_acc"].append(float(accuracy_score(yte, pv.argmax(1))))
    hist["train_loss"].append(float(log_loss(ytr, clf.predict_proba(Xtr), labels=list(range(35)))))
    hist["val_loss"].append(float(log_loss(yte, pv, labels=list(range(35)))))
    if ep % 10 == 0:
        print(f"epoch {ep}: train={hist['train_acc'][-1]:.4f} val={hist['val_acc'][-1]:.4f} "
              f"({time.time()-t0:.0f}s)", flush=True)
json.dump(hist, open("/tmp/kilo2/curves.json", "w"))
print("final replication val acc:", hist["val_acc"][-1])
