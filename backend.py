import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import yaml
import os

# Load config
with open("config.yaml", "r") as f:
    config = yaml.safe_load(f)

MODEL_NAME = config["model"]["name"]
LOCAL_MODEL_DIR = config["model"]["local_dir"]
MAX_LENGTH = config["model"]["max_length"]

# Step 1: Download model from Hugging Face if not available locally
def download_model():
    if not os.path.exists(LOCAL_MODEL_DIR):
        print("📥 Downloading model from Hugging Face...")
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)

        os.makedirs(LOCAL_MODEL_DIR, exist_ok=True)
        tokenizer.save_pretrained(LOCAL_MODEL_DIR)
        model.save_pretrained(LOCAL_MODEL_DIR)
        print("✅ Model downloaded and saved locally.")
    else:
        print("✅ Model already exists locally, skipping download.")

# Step 2: Load tokenizer and model
print("⚙️ Setting up model...")
download_model()
tokenizer = AutoTokenizer.from_pretrained(LOCAL_MODEL_DIR)
model = AutoModelForSeq2SeqLM.from_pretrained(LOCAL_MODEL_DIR)

# Step 3: Rewrite email function
def rewrite_email(email_text: str, tone: str) -> str:
    prompt = f"Rewrite the following email in a {tone} tone:\n\n{email_text}"
    inputs = tokenizer(prompt, return_tensors="pt", padding=True, truncation=True)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_length=MAX_LENGTH,
            num_beams=5,
            early_stopping=True
        )

    return tokenizer.decode(outputs[0], skip_special_tokens=True)
