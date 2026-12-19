"""Flask backend: serves the web page and a small JSON API.

  GET  /api/health    -> model status
  POST /api/predict   -> {"text": "...", "face": {...}, "face_weight": 0.5}  text and face are both optional
                         (at least one is required); returns the final emotion plus each part
  GET  /api/results   -> evaluation results saved by train.py
"""
import os

from flask import Flask, jsonify, request

from config import BEST_MODEL_FILE, RESULTS_FILE
from model_service import Predictor

MAX_CHARS = 1000

app = Flask(__name__, static_folder="static", static_url_path="")
_predictor = None


def get_predictor():
    global _predictor
    if _predictor is None:
        if not BEST_MODEL_FILE.exists():
            raise FileNotFoundError("No trained model found. Run `python train.py` first.")
        _predictor = Predictor()
    return _predictor


@app.get("/")
def index():
    return app.send_static_file("index.html")


@app.get("/api/health")
def health():
    ready = BEST_MODEL_FILE.exists()
    return jsonify({"status": "ok" if ready else "model_missing", "model": get_predictor().label if ready else None})


@app.post("/api/predict")
def predict():
    payload = request.get_json(silent=True) or {}
    text = str(payload.get("text", "")).strip()
    face = payload.get("face")  # optional: {"neutral": .., "happy": .., ...} from the webcam
    if face is not None and not isinstance(face, dict):
        return jsonify({"error": "The face data must be an object of expression probabilities."}), 400
    if not text and not face:
        return jsonify({"error": "Type a sentence or turn on the camera first."}), 400
    if len(text) > MAX_CHARS:
        return jsonify({"error": f"Please keep the text under {MAX_CHARS} characters."}), 400
    try:
        weight = float(payload.get("face_weight", 0.5))
    except (TypeError, ValueError):
        weight = 0.5
    try:
        return jsonify(get_predictor().decide(text, face, weight))
    except FileNotFoundError as exc:
        return jsonify({"error": str(exc)}), 503
    except (ValueError, TypeError):
        return jsonify({"error": "The face data could not be read."}), 400


@app.get("/api/results")
def results():
    if not RESULTS_FILE.exists():
        return jsonify({"error": "No results yet. Run `python train.py`."}), 404
    return app.response_class(RESULTS_FILE.read_text(encoding="utf-8"), mimetype="application/json")


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    print(f"Open http://127.0.0.1:{port} in your browser")
    app.run(host="127.0.0.1", port=port, debug=False)
