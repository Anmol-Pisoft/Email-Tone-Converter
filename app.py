import streamlit as st
from backend import rewrite_email

# Streamlit page setup
st.set_page_config(page_title="Email Tone Converter", layout="centered")

st.title("📧 Email Tone Converter")

# User input
email_text = st.text_area("✍️ Enter your email text here:", height=200)

tone = st.selectbox(
    "🎭 Choose a tone:",
    ["formal", "casual", "persuasive"]
)

# Convert button
if st.button("🔄 Convert"):
    if email_text.strip():
        with st.spinner("Converting... Please wait ⏳"):
            try:
                converted_email = rewrite_email(email_text, tone)
                st.success("✅ Email converted successfully!")
                st.text_area("📨 Converted Email:", converted_email, height=200)
            except Exception as e:
                st.error(f"Error: {str(e)}")
    else:
        st.warning("⚠️ Please enter an email text first.")
