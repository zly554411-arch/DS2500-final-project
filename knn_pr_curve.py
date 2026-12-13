"""Figure 4: precision-recall curves of the original and balanced KNN models (validation set).
Usage: python knn_pr_curve.py kkbox_transactions.csv [out.png]"""
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import average_precision_score, precision_recall_curve
from knn_full import FEATURES, TARGET, load_and_split, make_model, predict_proba_fast, undersample

train, val, test = load_and_split(sys.argv[1])
out = sys.argv[2] if len(sys.argv) > 2 else "knn_full_results/knn_pr_curve_validation.png"
models = [("Original KNN (k = 501)", make_model(min(501, len(train))).fit(train[FEATURES], train[TARGET]), "#3a78b8"),
          ("Balanced KNN (k = 5001)", make_model(min(5001, len(undersample(train)))).fit(undersample(train)[FEATURES],
                                                          undersample(train)[TARGET]), "#e08a4a")]
fig, ax = plt.subplots(figsize=(9, 5.4))
for name, model, color in models:
    prob = predict_proba_fast(model, val)
    # drop the (recall=0, precision=1) end point that sklearn adds
    p, r, _ = precision_recall_curve(val[TARGET], prob)
    ap = average_precision_score(val[TARGET], prob)
    ax.plot(r[:-1], p[:-1], color=color, linewidth=1.8, label=f"{name.split(' (')[0]} (AP = {ap:.4f})")
    print(name, round(ap, 4))
base = val[TARGET].mean()
ax.axhline(base, color="gray", linewidth=1.8, label=f"Baseline (AP = {base:.4f})")
ax.set(xlim=(0, 1), ylim=(0, 0.15), xlabel="Recall", ylabel="Precision")
ax.grid(alpha=0.3)
ax.legend(loc="upper right")
fig.tight_layout()
fig.savefig(out, dpi=200)
print("saved", out)
