"""One-command launcher: prepares data, trains if needed, then starts the web app.

    python run.py            # start (trains first when no model exists)
    python run.py --retrain  # force retraining
"""
import sys

from config import BEST_MODEL_FILE


def main():
    stale = False
    if BEST_MODEL_FILE.exists():
        try:  # a model saved with another scikit-learn version may not load
            from model_service import Predictor
            Predictor()
        except Exception:
            stale = True
    if "--retrain" in sys.argv or stale or not BEST_MODEL_FILE.exists():
        print("Training the model (first run only, about one minute) ...")
        import train
        train.main()
    import app
    import os
    port = int(os.environ.get("PORT", 8000))
    print(f"\nEmotion detector is running at http://127.0.0.1:{port}  (press Ctrl+C to stop)\n")
    app.app.run(host="127.0.0.1", port=port, debug=False)


if __name__ == "__main__":
    main()
