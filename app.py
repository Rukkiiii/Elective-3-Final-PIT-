# app.py
from flask import Flask, request, jsonify
from flask_cors import CORS
import pickle
import numpy as np

app = Flask(__name__)
CORS(app)

model = None
vectorizer = None
label_mapping = None

def load_model():
    global model, vectorizer, label_mapping
    with open("model.pkl", "rb") as f:
        model = pickle.load(f)
    with open("vectorizer.pkl", "rb") as f:
        vectorizer = pickle.load(f)
    with open("labelmapping.pkl", "rb") as f:
        label_mapping = pickle.load(f)
    print("Model loaded successfully!")

load_model()

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "healthy", "model_loaded": model is not None})

@app.route("/predict", methods=["POST"])
def predict():
    if model is None or vectorizer is None:
        return jsonify({"error": "Model not loaded"}), 500

    data = request.get_json()
    if not data or "text" not in data:
        return jsonify({"error": "Missing 'text' field"}), 400

    text = data["text"]
    X = vectorizer.transform([text])
    probs = None

    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X)[0]
        classes = model.classes_
    else:
        # fall back: decision_function -> fake probs
        scores = model.decision_function(X)
        scores = np.array(scores).reshape(-1)
        exp = np.exp(scores - scores.max())
        probs = exp / exp.sum()
        classes = model.classes_

    pred_idx = np.argmax(probs)
    pred_class = classes[pred_idx]
    confidence = float(probs[pred_idx])

    prob_dict = {
        str(c): float(p) for c, p in zip(classes, probs)
    }

    return jsonify({
        "predicted_class": pred_class,
        "confidence": confidence,
        "probabilities": prob_dict,
    })

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
