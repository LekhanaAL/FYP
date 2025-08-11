import streamlit as st
import requests
from PIL import Image
import numpy as np
import io
import base64
import os

st.set_page_config(page_title="DeepWaterNet Streamlit Dashboard", layout="centered")
st.title("DeepWaterNet Segmentation Demo (Streamlit)")

API_URL = os.environ.get("API_URL", "http://localhost:8000")

uploaded_file = st.file_uploader("Upload a satellite image", type=["png", "jpg", "jpeg", "tif", "tiff"])

if uploaded_file is not None:
    st.image(uploaded_file, caption="Input Image", use_column_width=True)
    if st.button("Predict"):
        with st.spinner("Predicting..."):
            files = {"image": uploaded_file.getvalue()}
            response = requests.post(f"{API_URL}/predict", files={"image": uploaded_file})
            if response.status_code == 200:
                result = response.json()
                mask_b64 = result["mask"]
                mask_bytes = base64.b64decode(mask_b64)
                mask_img = Image.open(io.BytesIO(mask_bytes))
                st.image(mask_img, caption="Predicted Mask", use_column_width=True)
                st.subheader("Metrics")
                st.json(result["metrics"])
            else:
                st.error(f"Prediction failed: {response.text}")