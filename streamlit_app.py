import streamlit as st
from ultralytics import YOLO
from PIL import Image
import os
import urllib.request

st.set_page_config(page_title="Deteksi Objek YOLOv11", layout="centered")
st.title("Deteksi Objek YOLOv11")

# Unduh otomatis model yolov11m.pt (>25 MB) dari GitHub Releases jika belum ada
MODEL_M_URL = "https://github.com/azkanawaliapasya-ui/yolo11-streamlit-github/releases/download/v1.0/yolov11m.pt"
MODEL_M_PATH = "yolov11m.pt"

if not os.path.exists(MODEL_M_PATH):
    with st.spinner("Sedang menyiapkan model yolov11m.pt, mohon tunggu sebentar..."):
        try:
            urllib.request.urlretrieve(MODEL_M_URL, MODEL_M_PATH)
        except Exception as e:
            st.warning(f"Gagal mengunduh yolov11m.pt: {e}")

# Ambil semua file model .pt yang tersedia (yolov11n.pt, yolov11s.pt, yolov11m.pt)
model_files = sorted([f for f in os.listdir(".") if f.endswith(".pt")])

if not model_files:
    st.error("File model (.pt) tidak ditemukan.")
    st.stop()

selected_model = st.selectbox("Pilih Model:", model_files)
conf = st.slider("Confidence Threshold", 0.1, 1.0, 0.25, 0.05)

@st.cache_resource
def load_model(path):
    return YOLO(path)

model = load_model(selected_model)

uploaded_file = st.file_uploader("Upload Gambar", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="Gambar Asli", use_container_width=True)

    if st.button("Deteksi Objek"):
        with st.spinner("Sedang memproses..."):
            results = model.predict(image, conf=conf)
            res_plotted = results[0].plot()[:, :, ::-1]
            st.image(res_plotted, caption="Hasil Deteksi", use_container_width=True)
