"""Flask web app for the NLP Email Spam Detector.

Run from this folder with: python app.py
The trained model is expected at models/best_model.joblib and predict.py
must expose predict_texts(model, texts).
"""
from pathlib import Path
import os

import joblib
from flask import Flask, jsonify, request, send_from_directory

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = Path(os.environ.get("SPAM_MODEL_PATH", BASE_DIR / "models" / "best_model.joblib"))

app = Flask(__name__, static_folder=None)
_model = None
_model_error = None


def load_model():
    """Load the saved model only when prediction is requested."""
    global _model, _model_error
    if _model is not None:
        return _model
    if _model_error:
        raise RuntimeError(_model_error)

    predictor_file = BASE_DIR / "predict.py"
    if not predictor_file.exists():
        _model_error = "predict.py was not found. Place this web app in the main project folder."
        raise RuntimeError(_model_error)
    if not MODEL_PATH.exists():
        _model_error = f"Trained model not found: {MODEL_PATH}. Add models/best_model.joblib to the project."
        raise RuntimeError(_model_error)

    try:
        _model = joblib.load(MODEL_PATH)
    except Exception as exc:
        _model_error = f"Could not load the trained model: {exc}"
        raise RuntimeError(_model_error) from exc
    return _model


@app.get("/")
def home():
    return send_from_directory(BASE_DIR, "index.html")


@app.get("/health")
def health():
    ready = MODEL_PATH.exists() and (BASE_DIR / "predict.py").exists()
    return jsonify({"status": "ready" if ready else "setup_required", "model_file_found": MODEL_PATH.exists()})


@app.post("/predict")
def predict():
    payload = request.get_json(silent=True) or {}
    text = str(payload.get("text", "")).strip()
    if not text:
        return jsonify({"error": "Please paste an email message before checking it."}), 400

    try:
        model = load_model()
        # Import after checking files, so the interface can still start without model files.
        from predict import predict_texts
        prediction = int(predict_texts(model, [text])[0])
        return jsonify({
            "label": "spam" if prediction == 1 else "ham",
            "model": model.get("name", "Trained NLP model") if isinstance(model, dict) else "Trained NLP model",
        })
    except Exception as exc:
        app.logger.exception("Prediction failed")
        return jsonify({"error": str(exc)}), 503


if __name__ == "__main__":
    # debug=False is safer for a demo; use 127.0.0.1 for local access.
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", 5000)), debug=False)
