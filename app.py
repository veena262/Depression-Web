from flask import Flask, render_template, request, jsonify
import joblib
from transformers import BertTokenizer, BertModel
import torch
import os

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Load BERT
tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
bert_model = BertModel.from_pretrained("bert-base-uncased")
bert_model.eval()

# Load trained models
svm_model = joblib.load(os.path.join(BASE_DIR, "svm_depression_model.pkl"))
log_model = joblib.load(os.path.join(BASE_DIR, "logistic_depression_model.pkl"))

def get_embedding(text):
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=64
    )
    with torch.no_grad():
        outputs = bert_model(**inputs)
    return outputs.last_hidden_state[:, 0, :].numpy()

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    text = data.get("text", "").strip()

    if len(text) < 5:
        return jsonify({
            "message": "",
            "color": "",
            "level": "",
            "confidence": 0
        })

    emb = get_embedding(text)
    proba = log_model.predict_proba(emb)[0][1]  # depression probability

    # 🔥 Refined emotional mapping
    if proba < 0.25:
        message = "😊 Your words feel emotionally balanced."
        color = "#1e3b2f"
        level = "Balanced"

    elif proba < 0.45:
        message = "🟡 Your words suggest emotional stress or discomfort."
        color = "#3b3a1e"
        level = "Stressed"

    elif proba < 0.65:
        message = "🟠 Your words feel emotionally heavy. You might want to pause and check in with yourself."
        color = "#3b2f1e"
        level = "Emotionally Heavy"

    else:
        message = "🔴 Your words show persistent emotional distress. It may help to talk to someone you trust."
        color = "#3b1e1e"
        level = "Depressive Signals"

    return jsonify({
        "message": message,
        "color": color,
        "level": level,
        "confidence": round(proba * 100, 2)
    })

if __name__ == "__main__":
    app.run(debug=True)
