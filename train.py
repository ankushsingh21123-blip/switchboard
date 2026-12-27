"""Train a CLINC150 intent router and export a compact int8 model for browser/Node inference."""
import json, os, sys
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, accuracy_score, roc_auc_score

# Paths are relative to the repository root, where this script lives.
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data", "clinc150_full.json")
OUT = HERE
MAXF = int(os.environ.get("MAXF", "12000"))

d = json.load(open(DATA))
def split(name):
    xs = [t for t, _ in d[name]]; ys = [l for _, l in d[name]]; return xs, ys

Xtr, ytr = split("train")
Xva, yva = split("val"); Xov, yov = split("oos_val")
Xte, yte = split("test"); Xot, yot = split("oos_test")

vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2,
                      max_features=MAXF, lowercase=True, strip_accents="unicode",
                      token_pattern=r"(?u)\b\w+\b")
Xtr_m = vec.fit_transform(Xtr)
print("features", Xtr_m.shape)

clf = LogisticRegression(max_iter=3000, C=4.0, n_jobs=-1)
clf.fit(Xtr_m, ytr)
classes = list(clf.classes_)
print("classes", len(classes))

def probs(texts):
    P = clf.predict_proba(vec.transform(texts))
    return P

# ---- temperature scaling fitted on the dev set (in-scope + oos) ----
def logits(texts):
    return clf.decision_function(vec.transform(texts))
Lva = logits(Xva); Lov = logits(Xov)
Lva_y = np.array([classes.index(y) for y in yva])

def nll(T):
    Z = Lva / T
    Z = Z - Z.max(1, keepdims=True)
    P = np.exp(Z); P /= P.sum(1, keepdims=True)
    return -np.log(np.clip(P[np.arange(len(Lva_y)), Lva_y], 1e-12, 1)).mean()

grid = np.arange(0.10, 6.01, 0.01)
nlls = [nll(t) for t in grid]
T = float(grid[int(np.argmin(nlls))])
print("temperature", T, "dev nll", min(nlls))

def cal_probs(texts, L=None):
    L = logits(texts) if L is None else L
    Z = L / T
    Z = Z - Z.max(1, keepdims=True)
    P = np.exp(Z); P /= P.sum(1, keepdims=True)
    return P

def ece(conf, corr, n=15):
    bins = np.linspace(0, 1, n + 1); e = 0.0
    for i in range(n):
        m = (conf >= bins[i]) & (conf < bins[i + 1])
        if m.sum() > 0: e += m.mean() * abs(corr[m].mean() - conf[m].mean())
    return float(e)

# raw (uncalibrated) calibration for comparison
Pra = clf.predict_proba(vec.transform(Xva)); Povr = clf.predict_proba(vec.transform(Xov))
raw_conf = np.concatenate([Pra.max(1), Povr.max(1)])
raw_corr = np.concatenate([(Pra.argmax(1) == Lva_y).astype(float), np.zeros(len(Xov))])
raw_ece = ece(raw_conf, raw_corr)

# ---- dev: choose abstention threshold on calibrated probabilities ----
Pva = cal_probs(Xva, Lva); Pov = cal_probs(Xov, Lov)
pv_max = Pva.max(1); pv_pred = Pva.argmax(1)
va_correct = np.array([classes[p] == y for p, y in zip(pv_pred, yva)])
best = None
for tau in np.arange(0.30, 0.99, 0.01):
    sel = pv_max >= tau
    if sel.sum() == 0: continue
    prec = va_correct[sel].mean(); cov = sel.mean()
    if prec >= 0.95 and (best is None or cov > best[1]):
        best = (float(tau), float(cov), float(prec))
tau, dev_cov, dev_prec = best
print(f"threshold {tau:.2f} dev coverage {dev_cov:.3f} dev precision {dev_prec:.3f}")

# ---- test evaluation (calibrated) ----
Pte = cal_probs(Xte); Pot = cal_probs(Xot)
pt_max = Pte.max(1); pt_pred = Pte.argmax(1)
po_max_t = Pot.max(1)
pred_labels = [classes[p] for p in pt_pred]
acc = accuracy_score(yte, pred_labels)
mf1 = f1_score(yte, pred_labels, average="macro")
top3 = np.array([y in [classes[j] for j in np.argsort(-row)[:3]] for y, row in zip(yte, Pte)]).mean()
corr = np.array([p == y for p, y in zip(pred_labels, yte)])
sel = pt_max >= tau
auto_prec = float(corr[sel].mean()); auto_cov = float(sel.mean())
escalated_oos = float((po_max_t < tau).mean())
test_ece = ece(pt_max, corr.astype(float))
# OOS AUROC: score = max probability that the message is in scope
y_score = np.concatenate([pt_max, po_max_t])
y_true = np.concatenate([np.ones(len(pt_max)), np.zeros(len(po_max_t))])
auroc = float(roc_auc_score(y_true, y_score))

# top confusions
from collections import Counter
conf_pairs = Counter((y, p) for y, p in zip(yte, pred_labels) if y != p)
top_conf = [{"true": a, "predicted": b, "count": c} for (a, b), c in conf_pairs.most_common(8)]

metrics = {
    "dataset": "CLINC150 (Larson et al., 2019), CC BY 3.0",
    "train_size": len(Xtr), "test_size": len(Xte), "oos_test_size": len(Xot),
    "features": int(Xtr_m.shape[1]), "classes": len(classes),
    "test_accuracy": round(float(acc), 4),
    "test_macro_f1": round(float(mf1), 4),
    "test_top3_accuracy": round(float(top3), 4),
    "temperature": round(T, 2),
    "dev_ece_before_temperature": round(raw_ece, 4),
    "dev_ece_after_temperature": round(ece(np.concatenate([pv_max, Pov.max(1)]), np.concatenate([va_correct.astype(float), np.zeros(len(Xov))])), 4),
    "threshold": round(tau, 2),
    "dev_coverage_at_threshold": round(dev_cov, 4),
    "dev_precision_at_threshold": round(dev_prec, 4),
    "test_auto_route_coverage": round(auto_cov, 4),
    "test_auto_route_precision": round(auto_prec, 4),
    "test_escalation_rate_on_oos": round(escalated_oos, 4),
    "test_ece": round(test_ece, 4),
    "oos_auroc": round(auroc, 4),
    "top_confusions": top_conf,
}
print(json.dumps(metrics, indent=2))

# ---- sample slice for the in-browser demo: 200 test rows (160 in-scope, 40 oos) ----
rng = np.random.default_rng(7)
idx_in = rng.choice(len(Xte), size=160, replace=False)
idx_oos = rng.choice(len(Xot), size=40, replace=False)
samples = [{"text": Xte[i], "label": yte[i]} for i in idx_in] + [{"text": Xot[i], "label": "oos"} for i in idx_oos]
rng.shuffle(samples)
json.dump(samples, open(os.path.join(OUT, "samples.json"), "w"), indent=0)

# 400 held-out rows with the Python model's own predictions: the JavaScript tests replay
# these to prove the port matches the model it was exported from.
rng2 = np.random.default_rng(11)
pool = list(zip(Xte, yte)) + list(zip(Xot, ["oos"] * len(Xot)))
picks = rng2.choice(len(pool), 400, replace=False)
golden = []
for i in picks:
    text, label = pool[i]
    L = clf.decision_function(vec.transform([text]))[0] / T
    P = np.exp(L - L.max()); P /= P.sum()
    p = int(P.argmax())
    golden.append({"text": text, "label": label, "pred": classes[p],
                   "confidence": round(float(P[p]), 4),
                   "decision": "auto_route" if P[p] >= tau else "escalate"})
json.dump(golden, open(os.path.join(OUT, "golden.json"), "w"), indent=0)

# ---- export ----
# model.json holds the vocabulary, the per-class weight scale, the biases and the metrics.
# model.bin is the binary the demos and the API actually load:
#   "SWB1" | uint32 featureCount | uint32 classCount | float32 idf[] | int8 weights[]
# This is the only place model.bin is written, so retraining regenerates exactly what is served.
vocab = vec.vocabulary_
inv = [None] * len(vocab)
for term, idx in vocab.items():
    inv[idx] = term
idf = vec.idf_.astype(np.float32)
W = clf.coef_.astype(np.float32)  # (n_classes, n_features)
b = clf.intercept_.astype(np.float32)
scale = np.abs(W).max(axis=1) / 127.0
scale[scale == 0] = 1e-8
Wq = np.clip(np.round(W / scale[:, None]), -127, 127).astype(np.int8)

meta = {
    "labels": classes,
    "vocab": inv,
    "scale": [round(float(s), 8) for s in scale],
    "bias": [round(float(x), 6) for x in b],
    "ngram_range": [1, 2],
    "sublinear_tf": True,
    "min_df": 2,
    "token_pattern": r"(?u)\b\w+\b",
    "lowercase": True,
    "strip_accents": "unicode",
    "l2_normalize": True,
    "metrics": metrics,
}
with open(os.path.join(OUT, "model.json"), "w") as fh:
    json.dump(meta, fh, separators=(",", ":"))

with open(os.path.join(OUT, "model.bin"), "wb") as fh:
    fh.write(b"SWB1")
    fh.write(len(idf).to_bytes(4, "little"))
    fh.write(len(classes).to_bytes(4, "little"))
    fh.write(idf.tobytes())
    fh.write(Wq.tobytes())

print("model.json bytes", os.path.getsize(os.path.join(OUT, "model.json")))
print("model.bin bytes", os.path.getsize(os.path.join(OUT, "model.bin")))
