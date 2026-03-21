import torch
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification
import pickle
import os

MODEL_DIR = "models"

# Load tokenizer and model once
try:
    tokenizer = DistilBertTokenizer.from_pretrained(MODEL_DIR)
    model = DistilBertForSequenceClassification.from_pretrained(MODEL_DIR)

    with open(os.path.join(MODEL_DIR, "label_encoder.pkl"), "rb") as f:
        label_encoder = pickle.load(f)
except Exception as e:
    print(f"Warning: Could not load dosha classification model from {MODEL_DIR}. Error: {e}")
    tokenizer = None
    model = None
    label_encoder = None

def predict_dosha(text: str) -> str:
    if model is None or tokenizer is None or label_encoder is None:
        raise RuntimeError("Dosha classification model is not loaded.")
    """Predict the dominant Dosha from user input text."""
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)
    with torch.no_grad():
        outputs = model(**inputs)
    pred_idx = torch.argmax(outputs.logits, dim=1).item()
    return label_encoder.inverse_transform([pred_idx])[0]
