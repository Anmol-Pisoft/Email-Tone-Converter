import streamlit as st
import yaml
from backend import rewrite_email

# Load config
with open("config.yaml", "r") as f:
    config = yaml.safe_load(f)

APP_TITLE = config["app"]["title"]
APP_HEADER = config["app"]["header"]
APP_DESCRIPTION = config["app"]["description"]
TONES = config["tones"]

# Streamlit UI
st.set_page_config(page_title=APP_TITLE, layout="centered")
st.title(APP_HEADER)
st.write(APP_DESCRIPTION)

email_text = st.text_area("✉️ Enter your email text:", height=200)
tone = st.selectbox("🎭 Choose a tone:", TONES)

if st.button("✨ Rewrite Email"):
    if email_text.strip():
        with st.spinner("Rewriting in progress..."):
            rewritten_email = rewrite_email(email_text, tone)
        st.subheader("📧 Rewritten Email:")
        st.write(rewritten_email)
    else:
        st.warning("⚠️ Please enter some email text first.")
