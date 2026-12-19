"""Optional Streamlit demo (the interface named in the proposal).  Run: streamlit run streamlit_app.py"""
import streamlit as st

from config import BEST_MODEL_FILE
from model_service import Predictor

st.set_page_config(page_title="Emotion detection", page_icon=None)
st.title("Emotion detection in text")
st.caption("CORE-111 mini project, University of Nepal")

if not BEST_MODEL_FILE.exists():
    st.error("No trained model found. Run `python train.py` first.")
    st.stop()


@st.cache_resource
def load():
    return Predictor()


predictor = load()
text = st.text_area("Type a sentence", "I finally passed my exam!", height=100)
if st.button("Read emotion") and text.strip():
    out = predictor.predict(text.strip())
    st.subheader(f"Predicted emotion: {out['label']}")
    st.bar_chart(out["probabilities"])
    st.caption(f"Model: {out['model']}. Text after preprocessing: {out['cleaned'] or '(empty)'}")
