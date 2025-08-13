import streamlit as st
from backend import rewrite_email
from mlflow_utils import log_email_conversion
import yaml
import os

# Load config
with open("config.yaml", "r") as f:
    config = yaml.safe_load(f)

st.title("📧 Email Tone Converter")
st.write("Rewrite your email in different tones using Hugging Face FLAN-T5 model.")

# Input email
email_text = st.text_area("Enter your email:")

# Tone selection
tone = st.selectbox("Select Tone", config["tones"])

if st.button("Convert"):
    if email_text.strip():
        rewritten_email = rewrite_email(email_text, tone)
        st.subheader(f"Rewritten Email ({tone.title()}):")
        st.write(rewritten_email)

        # Log in MLflow
        log_email_conversion(email_text, rewritten_email, tone)

    else:
        st.warning("Please enter some email text.")
