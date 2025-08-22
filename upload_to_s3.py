# upload_model_to_s3.py
from huggingface_hub import snapshot_download
import boto3
import os

# Step 1: Download model locally
print("Downloading model from Hugging Face...")
model_path = snapshot_download("google/flan-t5-large")

# Step 2: Upload to S3
print("Uploading to S3...")
s3 = boto3.client("s3")
bucket_name = "email-tone-models"
prefix = "models/flan-t5-large/"

for root, _, files in os.walk(model_path):
    for file in files:
        local_path = os.path.join(root, file)
        s3_path = os.path.join(prefix, os.path.relpath(local_path, model_path))
        s3.upload_file(local_path, bucket_name, s3_path)
        print(f"Uploaded {s3_path}")

print("✅ Upload complete!")