import io
from typing import List, Dict, Any

import cv2
import numpy as np
import streamlit as st

from image_analyzer import analyze_image_array, draw_annotations


st.set_page_config(page_title="People & Clothing Color Analyzer", layout="wide")

st.title("People & Clothing Color Analyzer")
st.write("Upload an image. The app will count people and estimate the clothing color for each person. For grayscale clothes, it reports 'light' or 'dark'.")

uploaded = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png", "bmp", "webp"]) 

if uploaded is not None:
    file_bytes = np.frombuffer(uploaded.read(), dtype=np.uint8)
    image_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    if image_bgr is None:
        st.error("Could not read the uploaded image.")
    else:
        with st.spinner("Analyzing..."):
            results: List[Dict[str, Any]] = analyze_image_array(image_bgr)
            annotated = draw_annotations(image_bgr, results)

        st.subheader(f"People detected: {len(results)}")
        if results:
            # Display table
            table_rows = [{"Person": r["id"], "Clothing": str(r["clothing"]).lower()} for r in results]
            st.dataframe(table_rows, hide_index=True, use_container_width=True)
        else:
            st.info("No people detected.")

        # Show images side by side
        c1, c2 = st.columns(2)
        with c1:
            st.caption("Original")
            st.image(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB), channels="RGB")
        with c2:
            st.caption("Annotated")
            st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), channels="RGB")

        # Download annotated image
        success, buf = cv2.imencode(".png", annotated)
        if success:
            st.download_button(
                label="Download annotated image",
                data=buf.tobytes(),
                file_name="annotated.png",
                mime="image/png",
            )
        else:
            st.warning("Could not prepare annotated image for download.")
