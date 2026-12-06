import streamlit as st
from ultralytics import YOLO
from PIL import Image
import os

st.set_page_config(page_title="Deteksi Objek YOLOv11", layout="centered")
st.title("Deteksi Objek YOLOv11")

model_files = [f for f in os.listdir("models") if f.endswith(".pt")] if os.path.exists("models") else []

if not model_files:
    st.error("File model (.pt) tidak ditemukan di dalam folder models/.")
    st.stop()

selected_model = st.selectbox("Pilih Model:", model_files)
conf = st.slider("Confidence Threshold", 0.1, 1.0, 0.25, 0.05)

@st.cache_resource
def load_model(path):
    return YOLO(path)

model = load_model(os.path.join("models", selected_model))

uploaded_file = st.file_uploader("Upload Gambar", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="Gambar Asli", use_container_width=True)

    if st.button("Deteksi Objek"):
        with st.spinner("Sedang memproses..."):
            results = model.predict(image, conf=conf)
            res_plotted = results[0].plot()[:, :, ::-1]
            st.image(res_plotted, caption="Hasil Deteksi", use_container_width=True)