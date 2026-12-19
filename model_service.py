"""Loads the trained model and turns a sentence into a prediction with an explanation."""
import json

import joblib
import numpy as np

from config import BEST_MODEL_FILE, RESULTS_FILE
from config import CLASSES
from fusion import face_to_classes, fuse
from preprocessing import preprocess_tokens, preprocess_text


def _softmax(z):
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


class Predictor:
    def __init__(self):
        self.pipe = joblib.load(BEST_MODEL_FILE)
        self.vec = self.pipe.named_steps["vec"]
        self.clf = self.pipe.named_steps["clf"]
        self.classes = list(self.clf.classes_)
        self.names = self.vec.get_feature_names_out()
        self.weights = self.clf.coef_ if hasattr(self.clf, "coef_") else self.clf.feature_log_prob_
        info = json.loads(RESULTS_FILE.read_text(encoding="utf-8"))["best"] if RESULTS_FILE.exists() else {}
        self.label = f"{info.get('name', type(self.clf).__name__)} ({info.get('features', '')})".replace(" ()", "")

    def probabilities(self, text):
        if hasattr(self.clf, "predict_proba"):
            return self.pipe.predict_proba([text])[0]
        # LinearSVC has no probabilities: turn its margins into relative confidences.
        return _softmax(self.pipe.decision_function([text])[0] * 2.0)

    def explain(self, text, class_index):
        """Score each preprocessed token by how strongly it pushes towards the predicted class."""
        tokens = preprocess_tokens(text)
        X = self.vec.transform([text])
        w = self.weights[class_index] - np.delete(self.weights, class_index, axis=0).mean(axis=0)
        score = {}
        for j, value in zip(X.indices, X.data):
            contribution = float(value * w[j])
            parts = self.names[j].split(" ")
            for p in parts:
                score[p] = score.get(p, 0.0) + contribution / len(parts)
        return [{"token": t, "score": round(score.get(t, 0.0), 4)} for t in tokens]

    def predict(self, text):
        probs = self.probabilities(text)
        k = int(np.argmax(probs))
        return {
            "label": self.classes[k],
            "confidence": round(float(probs[k]), 4),
            "probabilities": {c: round(float(p), 4) for c, p in zip(self.classes, probs)},
            "tokens": self.explain(text, k),
            "cleaned": preprocess_text(text),
            "model": self.label,
        }

    def decide(self, text, face=None, face_weight=0.5):
        """Final decision from the text, the face, or both (late fusion, see fusion.py)."""
        text_res = self.predict(text) if text else None
        face_res = None
        if face:
            fp = face_to_classes(face)
            top = max(fp, key=fp.get)
            face_res = {"label": top, "confidence": round(fp[top], 4),
                        "probabilities": {c: round(fp[c], 4) for c in CLASSES},
                        "raw": {k: round(float(v), 4) for k, v in face.items()}}
        final, w_face = fuse(text_res["probabilities"] if text_res else None,
                             face_res["probabilities"] if face_res else None, face_weight)
        label = max(final, key=final.get)
        mode = "text + face" if text_res and face_res else ("text" if text_res else "face")
        return {
            "label": label,
            "confidence": round(final[label], 4),
            "probabilities": {c: round(final[c], 4) for c in CLASSES},
            "mode": mode,
            "face_weight_used": round(w_face, 3),
            "agree": (text_res["label"] == face_res["label"]) if text_res and face_res else None,
            "text": text_res,
            "face": face_res,
            "tokens": text_res["tokens"] if text_res else [],
            "model": self.label,
        }
