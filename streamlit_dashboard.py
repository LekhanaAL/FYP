"""
Streamlit dashboard for DeepWaterNet. Talks to the API (app.py or backend_fastapi.py).

  API_URL=http://localhost:8000 streamlit run streamlit_dashboard.py
"""

import base64
import io
import os

import requests
import streamlit as st
from PIL import Image

st.set_page_config(page_title="DeepWaterNet", layout="wide")
st.title("DeepWaterNet: surface-water mapping")
st.caption("Upload a 6-band Sentinel-2 L2A GeoTIFF (B2, B3, B4, B8, B11, B12 at 10 m).")

API_URL = os.environ.get("API_URL", "http://localhost:8000")


def b64img(s):
    return Image.open(io.BytesIO(base64.b64decode(s)))


scene = st.file_uploader("Sentinel-2 scene", type=["tif", "tiff"])
truth = st.file_uploader("Ground-truth mask (optional, for IoU)", type=["tif", "tiff"])

if scene is not None and st.button("Predict", type="primary"):
    files = {"image": (scene.name, scene.getvalue(), "image/tiff")}
    if truth is not None:
        files["truth"] = (truth.name, truth.getvalue(), "image/tiff")
    with st.spinner("Running DeepWaterNet..."):
        try:
            r = requests.post(f"{API_URL}/predict", files=files, timeout=300)
        except requests.RequestException as e:
            st.error(f"Could not reach the API at {API_URL}: {e}")
            st.stop()
    if r.status_code != 200:
        body = r.json() if r.headers.get("content-type", "").startswith("application/json") else {}
        st.error(body.get("detail") or body.get("error") or r.text)
        st.stop()

    res = r.json()
    m = res["metrics"]
    c = st.columns(4)
    c[0].metric("Water cover", f"{m['water_percentage']:.2f}%")
    c[1].metric("Water area", f"{m['water_area_km2']:.2f} km²")
    c[2].metric("Mean confidence", f"{m['mean_confidence']:.3f}")
    if "water_iou" in m:
        c[3].metric("Water IoU vs truth", f"{m['water_iou']:.3f}",
                    delta=f"{m['water_iou'] - m['mndwi_water_iou']:+.3f} vs MNDWI")
    else:
        c[3].metric("Agreement with MNDWI", f"{m['agreement_with_mndwi'] * 100:.1f}%")

    cols = st.columns(3)
    cols[0].image(b64img(res["rgb"]), caption="True colour (B4, B3, B2)", use_container_width=True)
    cols[1].image(b64img(res["mask"]), caption="DeepWaterNet water mask", use_container_width=True)
    cols[2].image(b64img(res["overlay"]), caption="Overlay", use_container_width=True)
    with st.expander("MNDWI baseline mask and raw metrics"):
        st.image(b64img(res["mndwi_mask"]), caption="MNDWI > 0", width=360)
        st.json(m)
