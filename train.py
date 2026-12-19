"""Train, tune, evaluate and save the emotion classifiers.

Run:  python train.py
Outputs: models/best_model.joblib, models/results.json, outputs/*.png, outputs/test_errors.csv
"""
import json
import re
import time
from datetime import datetime

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from config import (BEST_MODEL_FILE, CLASSES, CUSTOM_TEST_FILE, FIG_DIR, MODEL_DIR,
                    RANDOM_SEED, RESULTS_FILE)
from data_prep import load_all
from lexicon import LexiconClassifier
from preprocessing import preprocess_text, whitespace_tokenize

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

np.random.seed(RANDOM_SEED)

GRIDS = {
    "Naive Bayes": ("alpha", [0.1, 0.3, 0.5, 1.0, 2.0]),
    "Logistic Regression": ("C", [0.3, 1, 3, 10]),
    "Linear SVM": ("C", [0.03, 0.1, 0.3, 1]),
}


def make_vectorizer(kind):
    common = dict(preprocessor=preprocess_text, tokenizer=whitespace_tokenize, token_pattern=None,
                  lowercase=False, ngram_range=(1, 2), min_df=2)
    return CountVectorizer(**common) if kind == "BoW" else TfidfVectorizer(sublinear_tf=True, **common)


def make_classifier(name, value):
    if name == "Naive Bayes":
        # uniform class prior: the Naive Bayes counterpart of "balanced" class weights
        return MultinomialNB(alpha=value, fit_prior=False)
    if name == "Logistic Regression":
        return LogisticRegression(C=value, class_weight="balanced", max_iter=2000, random_state=RANDOM_SEED)
    return LinearSVC(C=value, class_weight="balanced", random_state=RANDOM_SEED, max_iter=5000)


def metrics(y_true, y_pred):
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=CLASSES, average="macro", zero_division=0)
    pc, rc, fc, sc = precision_recall_fscore_support(y_true, y_pred, labels=CLASSES, zero_division=0)
    return {
        "accuracy": round(100 * accuracy_score(y_true, y_pred), 2),
        "precision": round(100 * p, 2), "recall": round(100 * r, 2), "f1": round(100 * f, 2),
        "per_class": {c: {"precision": round(100 * pc[i], 2), "recall": round(100 * rc[i], 2),
                          "f1": round(100 * fc[i], 2), "support": int(sc[i])} for i, c in enumerate(CLASSES)},
    }


def mask_profanity(word):
    bad = {"fuck", "fucking", "fucked", "shit", "shitty", "bitch", "asshole", "bastard", "dick", "piss", "cunt"}
    return "".join(w if w.lower() not in bad else w[0] + "*" * (len(w) - 1) for w in re.split(r"(\W+)", word))


def class_weights(clf):
    """(n_classes, n_features) matrix of per-class evidence for linear / NB models."""
    if hasattr(clf, "coef_"):
        return clf.coef_
    return clf.feature_log_prob_


def top_words(pipe, k=12):
    vec, clf = pipe.named_steps["vec"], pipe.named_steps["clf"]
    names = vec.get_feature_names_out()
    w = class_weights(clf)
    out = {}
    for i, cls in enumerate(clf.classes_):
        others = np.delete(w, i, axis=0).mean(axis=0)
        idx = np.argsort(w[i] - others)[::-1][:k]
        out[cls] = [mask_profanity(names[j]) for j in idx]
    return out


def main():
    FIG_DIR.mkdir(exist_ok=True)
    MODEL_DIR.mkdir(exist_ok=True)
    t0 = time.time()
    data = load_all()
    train, dev, test = data["train"], data["dev"], data["test"]
    custom = pd.read_csv(CUSTOM_TEST_FILE)
    print(f"train {len(train)}, validation {len(dev)}, test {len(test)}, own sentences {len(custom)}")

    results = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "classes": CLASSES,
        "dataset": {
            "original_comments": 54263,
            "kept": {"train": len(train), "validation": len(dev), "test": len(test)},
            "class_counts": {n: d["label"].value_counts().reindex(CLASSES).fillna(0).astype(int).to_dict()
                             for n, d in (("train", train), ("validation", dev), ("test", test))},
            "own_sentences": len(custom),
        },
        "models": [],
    }

    # ---- lexicon baseline -------------------------------------------------
    lex = LexiconClassifier()
    lex_test = metrics(test["label"], lex.predict(test["text"]))
    lex_custom_pred = lex.predict(custom["text"])
    lex_custom = metrics(custom["label"], lex_custom_pred)
    results["models"].append({
        "name": "Lexicon baseline", "features": "Word lexicon", "param": None, "val_f1": None,
        **lex_test, "custom_accuracy": lex_custom["accuracy"], "custom_f1": lex_custom["f1"],
    })
    results["lexicon_source"] = lex.source
    print(f"Lexicon baseline ({lex.source}): test macro-F1 {lex_test['f1']}")

    # ---- machine learning models -----------------------------------------
    fitted = []
    for kind in ("BoW", "TF-IDF"):
        vec = make_vectorizer(kind)
        Xtr = vec.fit_transform(train["text"])
        Xdev, Xte = vec.transform(dev["text"]), vec.transform(test["text"])
        print(f"{kind}: {Xtr.shape[1]} features")
        for name, (pname, values) in GRIDS.items():
            best_val, best_v = -1, None
            for v in values:
                f1 = metrics(dev["label"], make_classifier(name, v).fit(Xtr, train["label"]).predict(Xdev))["f1"]
                if f1 > best_val:
                    best_val, best_v = f1, v
            clf = make_classifier(name, best_v).fit(Xtr, train["label"])
            pipe = Pipeline([("vec", vec), ("clf", clf)])
            pred = clf.predict(Xte)
            m = metrics(test["label"], pred)
            mc = metrics(custom["label"], pipe.predict(custom["text"]))
            entry = {"name": name, "features": kind, "param": f"{pname}={best_v}", "val_f1": best_val,
                     **m, "custom_accuracy": mc["accuracy"], "custom_f1": mc["f1"]}
            results["models"].append(entry)
            fitted.append((best_val, entry, pipe, pred))
            print(f"  {name:20s} {kind:7s} {pname}={best_v:<5} val F1 {best_val:5.2f} | test acc {m['accuracy']:5.2f}  macro-F1 {m['f1']:5.2f}")

    # ---- choose best by VALIDATION macro-F1, report on test --------------
    best_val, best_entry, best_pipe, best_pred = max(fitted, key=lambda t: t[0])
    best_entry["best"] = True
    cm = confusion_matrix(test["label"], best_pred, labels=CLASSES)
    results["best"] = {"name": best_entry["name"], "features": best_entry["features"], "param": best_entry["param"],
                       "confusion_matrix": cm.tolist(), "top_words": top_words(best_pipe)}
    print(f"\nBest model (validation macro-F1): {best_entry['name']} + {best_entry['features']}")

    custom_pred = best_pipe.predict(custom["text"])
    results["custom_set"] = {
        "accuracy": best_entry["custom_accuracy"], "f1": best_entry["custom_f1"],
        "baseline_accuracy": lex_custom["accuracy"], "baseline_f1": lex_custom["f1"],
        "rows": [{"text": t, "label": l, "prediction": p, "lexicon": q}
                 for t, l, p, q in zip(custom["text"], custom["label"], custom_pred, lex_custom_pred)],
    }

    errors = test.assign(prediction=best_pred)
    errors[errors["label"] != errors["prediction"]].to_csv(FIG_DIR / "test_errors.csv", index=False)

    # ---- figures for the report ------------------------------------------
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(4), [c.title() for c in CLASSES]); ax.set_yticks(range(4), [c.title() for c in CLASSES])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title(f"Confusion matrix: {best_entry['name']} ({best_entry['features']})", fontsize=10)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.tight_layout(); fig.savefig(FIG_DIR / "confusion_matrix.png", dpi=200); plt.close(fig)

    labels = [f"{m['name']}\n{m['features']}" for m in results["models"]]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.bar(labels, [m["f1"] for m in results["models"]], color="#4a6a8a")
    ax.set_ylabel("Macro-F1 on test set (%)"); ax.set_title("Model comparison", fontsize=11)
    plt.setp(ax.get_xticklabels(), fontsize=7)
    fig.tight_layout(); fig.savefig(FIG_DIR / "model_comparison.png", dpi=200); plt.close(fig)

    joblib.dump(best_pipe, BEST_MODEL_FILE)
    results["train_seconds"] = round(time.time() - t0, 1)
    RESULTS_FILE.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Own 50-sentence set: accuracy {best_entry['custom_accuracy']}%, macro-F1 {best_entry['custom_f1']}% "
          f"(lexicon: {lex_custom['accuracy']}% / {lex_custom['f1']}%)")
    print(f"Saved model and results in {MODEL_DIR}  ({results['train_seconds']} s)")


if __name__ == "__main__":
    main()
