import os
import pickle
import torch
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification

MODEL_DIR = "models"
MODEL_NAME = "distilbert-base-uncased"

def _load_or_mock_model():
    # If the user's custom trained model directory doesn't exist, use a simple mock/fallback for now
    # to allow the app to run without the physical model files.
    if os.path.exists(os.path.join(MODEL_DIR, "label_encoder.pkl")) and (os.path.exists(os.path.join(MODEL_DIR, "model.safetensors")) or os.path.exists(os.path.join(MODEL_DIR, "pytorch_model.bin"))):
        tokenizer = DistilBertTokenizer.from_pretrained(MODEL_DIR)
        model = DistilBertForSequenceClassification.from_pretrained(MODEL_DIR)
        with open(os.path.join(MODEL_DIR, "label_encoder.pkl"), "rb") as f:
            label_encoder = pickle.load(f)
        return tokenizer, model, label_encoder
    else:
        print("Warning: Custom dosha model not found in 'models/'. Using mock classification.")
        return None, None, None

tokenizer, model, label_encoder = _load_or_mock_model()

def predict_dosha(text: str) -> str:
    """Predict the dominant Dosha from user input text."""
    if model is None or tokenizer is None or label_encoder is None:
        # Mock logic based on keywords
        text_lower = text.lower()
        if any(w in text_lower for w in ["dry", "anxiety", "cold", "thin", "irregular"]):
            return "Vata"
        elif any(w in text_lower for w in ["angry", "hot", "sweat", "acid", "sharp"]):
            return "Pitta"
        elif any(w in text_lower for w in ["heavy", "slow", "lethargic", "weight gain", "sleepy"]):
            return "Kapha"
        return "Vata-Pitta" # Fallback mixed dosha

    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)
    with torch.no_grad():
        outputs = model(**inputs)
    pred_idx = torch.argmax(outputs.logits, dim=1).item()
    return label_encoder.inverse_transform([pred_idx])[0]
