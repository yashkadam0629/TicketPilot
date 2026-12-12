"""Exploratory analysis, model training and evaluation.

Run from the project root:  python scripts/train.py
Writes models/ (trained artifacts), reports/metrics.json and reports/figures/*.png.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker  # noqa: F401
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ticketpilot.data import load_train_val_test  # noqa: E402
from ticketpilot.models import (EnsembleIntentModel, NeuralIntentModel,  # noqa: E402
                                TfidfIntentModel)
from ticketpilot.taxonomy import CRITICAL, QUEUES, INTENT_QUEUE, humanize  # noqa: E402

FIG = ROOT / "reports" / "figures"
MODELS = ROOT / "models"
FIG.mkdir(parents=True, exist_ok=True)
MODELS.mkdir(exist_ok=True)

# Palette (validated reference instance): text inks + categorical slots in fixed order
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
BLUE_RAMP = "Blues"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "figure.dpi": 120, "savefig.bbox": "tight", "savefig.facecolor": "white",
})


def save(fig, name):
    fig.savefig(FIG / name)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# 1. EDA
# --------------------------------------------------------------------------- #

def eda(train: pd.DataFrame, test: pd.DataFrame) -> dict:
    full = pd.concat([train.assign(split="train"), test.assign(split="test")])
    words = full["clean"].str.split().str.len()

    # tickets per queue
    q = train["queue"].value_counts().sort_values()
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.barh([QUEUES[k] for k in q.index], q.values, color=SERIES[0], height=0.6)
    for y, v in enumerate(q.values):
        ax.text(v + 15, y, f"{v:,}", va="center", color=INK2, fontsize=9)
    ax.set_xlabel("Training tickets")
    ax.set_title("Tickets per support queue (77 intents grouped into 8 queues)", loc="left")
    ax.grid(axis="y", visible=False)
    save(fig, "eda_queue_volume.png")

    # message length
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.hist(words.clip(upper=50), bins=range(0, 52, 2), color=SERIES[0], rwidth=0.85)
    ax.axvline(words.median(), color=INK, lw=1.2, ls="--")
    ax.text(words.median() + 1, ax.get_ylim()[1] * 0.9, f"median {int(words.median())} words",
            color=INK)
    ax.set_xlabel("Words per ticket (capped at 50)")
    ax.set_ylabel("Tickets")
    ax.set_title("Most tickets are one short sentence", loc="left")
    save(fig, "eda_length.png")

    per_intent = train["intent"].value_counts()
    return {
        "train_rows": int(len(train)), "test_rows": int(len(test)),
        "intents": int(train["intent"].nunique()), "queues": len(QUEUES),
        "words_median": float(words.median()), "words_p95": float(words.quantile(0.95)),
        "intent_count_min": int(per_intent.min()), "intent_count_max": int(per_intent.max()),
        "priority_share_train": train["priority"].value_counts(normalize=True).round(3).to_dict(),
    }


# --------------------------------------------------------------------------- #
# 2. Evaluation helpers
# --------------------------------------------------------------------------- #

def evaluate(name, proba, classes, df) -> dict:
    pred = np.array(classes)[proba.argmax(1)]
    y = df["intent"].values
    q_pred = np.array([INTENT_QUEUE[p] for p in pred])
    crit_true = np.isin(y, list(CRITICAL))
    crit_pred = np.isin(pred, list(CRITICAL))
    return {
        "model": name,
        "intent_accuracy": round(accuracy_score(y, pred), 4),
        "intent_macro_f1": round(f1_score(y, pred, average="macro"), 4),
        "queue_accuracy": round(accuracy_score(df["queue"].values, q_pred), 4),
        "critical_recall": round(recall_score(crit_true, crit_pred), 4),
    }


def coverage_curve(proba, classes, df, thresholds):
    conf = proba.max(1)
    correct = np.array(classes)[proba.argmax(1)] == df["intent"].values
    rows = []
    for t in thresholds:
        m = conf >= t
        rows.append({"threshold": float(t), "coverage": float(m.mean()),
                     "accuracy": float(correct[m].mean()) if m.any() else 1.0})
    return rows


# --------------------------------------------------------------------------- #
# 3. Main
# --------------------------------------------------------------------------- #

def main():
    t0 = time.time()
    train, val, test = load_train_val_test()
    report = {"eda": eda(train, test)}

    # baseline: always predict the most common intent
    majority = train["intent"].value_counts().idxmax()
    report["baseline_majority_accuracy"] = round(float((test["intent"] == majority).mean()), 4)

    # --- TF-IDF + logistic regression, C tuned on validation
    tuning, tuned = [], {}
    for C in [1, 5, 10, 30]:
        m = TfidfIntentModel().fit(train["text"], train["intent"], C=C)
        tuned[C] = m
        acc = accuracy_score(val["intent"], np.array(m.classes_)[m.predict_proba(val["text"]).argmax(1)])
        tuning.append({"C": C, "val_accuracy": round(acc, 4)})
        print(f"tfidf C={C}: val acc {acc:.4f}")
    best_C = max(tuning, key=lambda r: r["val_accuracy"])["C"]
    report["tfidf_tuning"] = tuning
    full_train = pd.concat([train, val])
    tfidf = TfidfIntentModel().fit(full_train["text"], full_train["intent"], C=best_C)
    tfidf.save(MODELS / "tfidf_logreg.joblib")

    # --- PyTorch neural model, early stopping on validation
    neural = NeuralIntentModel().fit(train["text"].tolist(), train["intent"].tolist(),
                                     val["text"].tolist(), val["intent"].tolist())
    neural.save(MODELS / "pytorch_fasttext")
    report["neural_history"] = neural.history
    print(f"neural: best val acc {max(h['val_acc'] for h in neural.history):.4f} "
          f"after {len(neural.history)} epochs")

    ens = EnsembleIntentModel([tfidf, neural])
    classes = ens.classes_

    results, probas = [], {}
    for name, model in [("TF-IDF + LogReg", tfidf), ("PyTorch fastText", neural), ("Ensemble", ens)]:
        p = model.predict_proba(test["text"])
        probas[name] = p
        results.append(evaluate(name, p, classes, test))
    report["test_results"] = results
    for r in results:
        print(r)

    # --- confidence threshold: how many tickets can be auto-handled safely?
    best_name = max(results, key=lambda r: r["intent_accuracy"])["model"]
    p_best = probas[best_name]
    thresholds = np.round(np.arange(0.0, 0.96, 0.05), 2)
    curve = coverage_curve(p_best, classes, test, thresholds)
    # threshold choice is made on VALIDATION data so the test numbers stay honest
    # (models trained on train only, so validation tickets are genuinely unseen)
    val_models = {"TF-IDF + LogReg": tuned[best_C], "PyTorch fastText": neural,
                  "Ensemble": EnsembleIntentModel([tuned[best_C], neural])}
    val_curve = coverage_curve(val_models[best_name].predict_proba(val["text"]),
                               classes, val, thresholds)
    target = 0.97
    ok = [r for r in val_curve if r["accuracy"] >= target]
    chosen = min(ok, key=lambda r: r["threshold"])["threshold"] if ok else 0.9
    at = next(r for r in curve if r["threshold"] == chosen)
    report["auto_resolve"] = {"model": best_name, "target_accuracy": target,
                              "threshold_from_validation": chosen,
                              "test_coverage": round(at["coverage"], 4),
                              "test_accuracy_on_auto": round(at["accuracy"], 4),
                              "curve_test": curve}
    print("auto-resolve:", report["auto_resolve"]["threshold_from_validation"],
          at["coverage"], at["accuracy"])

    figures(results, curve, chosen, neural.history, p_best, classes, test, report)
    report["train_seconds"] = round(time.time() - t0, 1)
    report["best_model"] = best_name
    (ROOT / "reports" / "metrics.json").write_text(json.dumps(report, indent=2))
    print(f"done in {report['train_seconds']}s")


def figures(results, curve, chosen, history, proba, classes, test, report):
    # model comparison: a dot plot, since the useful range is narrow (bars must start at 0)
    metrics = [("intent_accuracy", "Intent accuracy"), ("intent_macro_f1", "Macro F1"),
               ("queue_accuracy", "Queue accuracy")]
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    y = np.arange(len(metrics))[::-1]
    off = [0.22, 0, -0.22]
    for i, r in enumerate(results):
        vals = [r[k] for k, _ in metrics]
        ax.scatter(vals, y + off[i], s=60, color=SERIES[i], label=r["model"], zorder=3,
                   edgecolor="white", linewidth=1.5)
        for v, yy in zip(vals, y + off[i]):
            ax.text(v + 0.002, yy, f"{v:.3f}", va="center", fontsize=8, color=INK2)
    ax.set_yticks(y, [m for _, m in metrics])
    ax.set_xlim(0.87, 0.99)
    ax.set_xlabel("Score on held-out test set")
    ax.grid(axis="y", visible=False)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, fontsize=9)
    ax.set_title("Model comparison (3,080 unseen tickets)", loc="left")
    save(fig, "model_comparison.png")

    # coverage vs accuracy (two separate panels: one axis each)
    th = [r["threshold"] for r in curve]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.3))
    axes[0].plot(th, [r["coverage"] * 100 for r in curve], color=SERIES[0], lw=2)
    axes[0].set_title("Share of tickets auto-handled", loc="left")
    axes[0].set_ylabel("% of tickets")
    axes[1].plot(th, [r["accuracy"] * 100 for r in curve], color=SERIES[0], lw=2)
    axes[1].set_title("Accuracy on auto-handled tickets", loc="left")
    axes[1].set_ylabel("% correct")
    for ax in axes:
        ax.axvline(chosen, color=INK, ls="--", lw=1)
        ax.set_xlabel("Confidence threshold")
    axes[0].text(chosen + 0.02, 52, f"chosen {chosen:.2f}", color=INK, fontsize=9)
    save(fig, "confidence_threshold.png")

    # training curve (val accuracy only; loss would need a second axis)
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.plot([h["epoch"] for h in history], [h["val_acc"] * 100 for h in history],
            color=SERIES[0], lw=2, marker="o", ms=4)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation accuracy (%)")
    ax.set_title("PyTorch model: early stopping on validation accuracy", loc="left")
    save(fig, "neural_training.png")

    # queue-level confusion matrix
    pred = np.array(classes)[proba.argmax(1)]
    keys = list(QUEUES)
    cm = confusion_matrix(test["queue"], [INTENT_QUEUE[p] for p in pred], labels=keys)
    cmn = cm / cm.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(6.6, 5.6))
    ax.imshow(cmn, cmap=BLUE_RAMP, vmin=0, vmax=1)
    labels = [QUEUES[k] for k in keys]
    ax.set_xticks(range(len(keys)), labels, rotation=40, ha="right")
    ax.set_yticks(range(len(keys)), labels)
    ax.grid(False)
    for i in range(len(keys)):
        for j in range(len(keys)):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8,
                        color="white" if cmn[i, j] > 0.6 else INK)
    ax.set_xlabel("Predicted queue")
    ax.set_ylabel("True queue")
    ax.set_title("Where tickets get routed (test set, counts)", loc="left")
    save(fig, "queue_confusion.png")

    # most confused intent pairs
    pairs = pd.Series(list(zip(test["intent"], pred)))
    wrong = pairs[test["intent"].values != pred].value_counts().head(8)
    report["top_confusions"] = [{"true": a, "predicted": b, "count": int(c)}
                                for (a, b), c in wrong.items()]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    lab = [f"{humanize(a)}  →  {humanize(b)}" for a, b in wrong.index][::-1]
    ax.barh(lab, wrong.values[::-1], color=SERIES[1], height=0.6)
    ax.set_xlabel("Test tickets")
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax.grid(axis="y", visible=False)
    ax.set_title("Most frequent mix-ups (true → predicted)", loc="left")
    save(fig, "top_confusions.png")


def quick():
    """Trains only the production TF-IDF model (about 30 seconds). Reports are left untouched."""
    train, val, _ = load_train_val_test()
    full = pd.concat([train, val])
    TfidfIntentModel().fit(full["text"], full["intent"], C=10).save(MODELS / "tfidf_logreg.joblib")
    print("saved", MODELS / "tfidf_logreg.joblib")


if __name__ == "__main__":
    quick() if "--quick" in sys.argv else main()
