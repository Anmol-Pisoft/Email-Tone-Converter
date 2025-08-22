import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import boto3
import os

# AWS S3 details
BUCKET_NAME = "email-tone-models"
MODEL_PREFIX = "models/flan-t5-large"
LOCAL_MODEL_DIR = "./flan-t5-large"

# Step 1: Download model from S3 if not available locally
def download_model_from_s3():
    if not os.path.exists(LOCAL_MODEL_DIR):
        print("Downloading model from S3...")
        os.makedirs(LOCAL_MODEL_DIR, exist_ok=True)

        s3 = boto3.client("s3")
        paginator = s3.get_paginator("list_objects_v2")

        for page in paginator.paginate(Bucket=BUCKET_NAME, Prefix=MODEL_PREFIX):
            for obj in page.get("Contents", []):
                key = obj["Key"]
                local_path = os.path.join(
                    LOCAL_MODEL_DIR, os.path.relpath(key, MODEL_PREFIX)
                )
                os.makedirs(os.path.dirname(local_path), exist_ok=True)
                s3.download_file(BUCKET_NAME, key, local_path)
                print(f"Downloaded {key} → {local_path}")
    else:
        print("✅ Model already exists locally, skipping S3 download.")

# Step 2: Load tokenizer and model
print("Setting up model...")
download_model_from_s3()
tokenizer = AutoTokenizer.from_pretrained(LOCAL_MODEL_DIR)
model = AutoModelForSeq2SeqLM.from_pretrained(LOCAL_MODEL_DIR)

# Step 3: Rewrite email function
def rewrite_email(email_text: str, tone: str) -> str:
    prompt = f"Rewrite the following email in a {tone} tone:\n\n{email_text}"
    inputs = tokenizer(prompt, return_tensors="pt", padding=True, truncation=True)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_length=200,
            num_beams=5,
            early_stopping=True
        )

    return tokenizer.decode(outputs[0], skip_special_tokens=True)
