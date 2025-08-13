from transformers import pipeline
import yaml
import logging
import os
import torch

# Load config
with open("config.yaml", "r") as f:
    config = yaml.safe_load(f)

# Ensure log directory exists
os.makedirs(os.path.dirname(config["logging"]["file"]), exist_ok=True)

# Logging setup
logging.basicConfig(
    filename=config["logging"]["file"],
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

# Device selection (GPU if available, else CPU)
device = 0 if torch.cuda.is_available() else -1

# Load model once
try:
    generator = pipeline(
        "text2text-generation",
        model=config["model"]["name"],
        device=device
    )
except Exception as e:
    logging.error(f"Error loading model: {e}")
    raise


def build_prompt(email_text: str, tone: str) -> str:
    """
    Create a richer prompt with explicit instructions for tone.
    """
    return (
        f"Rewrite the following email in a {tone} tone.\n"
        f"- Adjust vocabulary, phrasing, and sentence structure.\n"
        f"- Make the tone clearly reflect '{tone}'.\n"
        f"- Avoid repeating words unless necessary.\n"
        f"- Keep meaning the same.\n"
        f"Email: \"{email_text}\""
    )


def rewrite_email(email_text: str, tone: str) -> str:
    """Rewrite email in the specified tone with improved variation."""
    if not email_text.strip():
        logging.warning("Empty email provided")
        return "No email text entered"

    prompt = build_prompt(email_text, tone)

    try:
        # For short inputs, use more creative sampling to produce variety
        if len(email_text) < 50:
            result = generator(
                prompt,
                max_length=80,
                do_sample=True,
                top_p=0.9,
                temperature=0.85,
                repetition_penalty=1.8,
                no_repeat_ngram_size=3,
                early_stopping=True
            )[0]['generated_text']
        else:
            # For longer emails, use beam search for consistency
            result = generator(
                prompt,
                max_length=min(config["model"]["max_length"], 200),
                num_beams=5,
                repetition_penalty=2.0,
                no_repeat_ngram_size=3,
                temperature=0.7,
                early_stopping=True
            )[0]['generated_text']

    except Exception as e:
        logging.error(f"Error generating text: {e}")
        return "Error occurred during generation"

    logging.info(f"Tone: {tone} | Input: {email_text} | Output: {result}")
    return result
