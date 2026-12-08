import io
import os
import urllib.request
import pandas as pd
from PIL import Image
import streamlit as st
from ultralytics import YOLO

# 1. Konfigurasi Halaman
st.set_page_config(
    page_title="Dashboard Deteksi Objek YOLOv11",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS untuk mempercantik tampilan kartu metrik & header
st.markdown(
    """
    <style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1E3A8A;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1rem;
        color: #6B7280;
        margin-bottom: 1.5rem;
    }
    div[data-testid="metric-container"] {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        padding: 12px 16px;
        border-radius: 10px;
        box-shadow: 0 1px 2px rgba(0,0,0,0.05);
    }
    </style>
""",
    unsafe_allow_html=True,
)

# 2. Unduh otomatis model yolov11m.pt jika belum ada
# GANTI tulisan di dalam tanda kutip di bawah ini dengan link dari GitHub Releases kamu
MODEL_M_URL = "https://github.com/azkanawaliapasya-ui/yolo11-streamlit/releases/download/V1.0/yolov11m.pt"
MODEL_M_PATH = "yolov11m.pt"

if not os.path.exists(MODEL_M_PATH) and MODEL_M_URL.startswith("http"):
    with st.spinner("Sedang menyiapkan model yolov11m.pt, mohon tunggu..."):
        try:
            urllib.request.urlretrieve(MODEL_M_URL, MODEL_M_PATH)
        except Exception as e:
            st.warning(f"Gagal mengunduh yolov11m.pt: {e}")

# 3. Sidebar untuk Pengaturan Model
with st.sidebar:
    st.header("⚙️ Pengaturan Model")

    model_files = sorted([f for f in os.listdir(".") if f.endswith(".pt")])
    if not model_files:
        st.error("File model (.pt) tidak ditemukan.")
        st.stop()

    selected_model = st.selectbox(
        "Pilih Model YOLOv11:",
        model_files,
        help="Pilih bobot model yang akan digunakan untuk inferensi.",
    )

    conf = st.slider(
        "Confidence Threshold:",
        min_value=0.10,
        max_value=1.00,
        value=0.25,
        step=0.05,
        help="Batas minimum tingkat keyakinan deteksi objek.",
    )

    st.divider()
    st.caption(
        "💡 **Tips:** Naikkan nilai *Confidence Threshold* jika terlalu banyak deteksi yang kurang akurat."
    )


@st.cache_resource
def load_model(path):
    return YOLO(path)


model = load_model(selected_model)

# 4. Header Utama Dashboard
st.markdown(
    '<div class="main-header">🔍 Dashboard Deteksi Objek YOLOv11</div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="sub-header">Unggah gambar untuk mendeteksi objek, melihat rekapitulasi perhitungan, dan mengunduh hasilnya.</div>',
    unsafe_allow_html=True,
)

# 5. Area Upload Gambar
uploaded_file = st.file_uploader(
    "Pilih atau seret gambar ke sini (JPG, JPEG, PNG)",
    type=["jpg", "jpeg", "png"],
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")

    # Tombol eksekusi deteksi
    detect_btn = st.button(
        "🚀 Mulai Deteksi Objek", type="primary", use_container_width=True
    )

    if detect_btn:
        with st.spinner("Sedang menganalisis gambar..."):
            results = model.predict(image, conf=conf)
            result = results[0]

            # Simpan hasil ke session_state agar tidak hilang saat interaksi widget lain
            res_plotted_bgr = result.plot()
            res_plotted_rgb = res_plotted_bgr[:, :, ::-1]
            res_pil = Image.fromarray(res_plotted_rgb).convert("RGB")

            # Ekstrak data deteksi untuk perhitungan
            boxes = result.boxes
            names = result.names
            detected_list = []

            for box in boxes:
                cls_id = int(box.cls[0])
                cls_name = names[cls_id]
                confidence = float(box.conf[0])
                detected_list.append({
                    "Kelas Objek": cls_name,
                    "Confidence (%)": round(confidence * 100, 2),
                })

            st.session_state["res_pil"] = res_pil
            st.session_state["detected_list"] = detected_list
            st.session_state["filename"] = uploaded_file.name

    # Tampilkan perbandingan gambar (Sebelum vs Sesudah)
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("🖼️ Gambar Asli")
        st.image(image, use_container_width=True)

    with col2:
        st.subheader("🎯 Hasil Deteksi")
        if (
            "res_pil" in st.session_state
            and st.session_state.get("filename") == uploaded_file.name
        ):
            res_pil = st.session_state["res_pil"]
            st.image(res_pil, use_container_width=True)

            # Konversi gambar PIL ke Bytes format JPEG (.jpg) untuk tombol Download
            buf = io.BytesIO()
            res_pil.save(buf, format="JPEG", quality=95)
            byte_im = buf.getvalue()

            st.download_button(
                label="📥 Download Gambar Hasil Deteksi (.jpg)",
                data=byte_im,
                file_name=f"hasil_deteksi_{uploaded_file.name.rsplit('.', 1)[0]}.jpg",
                mime="image/jpeg",
                use_container_width=True,
            )
        else:
            st.info(
                "Klik tombol **🚀 Mulai Deteksi Objek** di atas untuk melihat hasil."
            )

    # 6. Bagian Perhitungan & Rincian Data
    if (
        "detected_list" in st.session_state
        and st.session_state.get("filename") == uploaded_file.name
    ):
        st.divider()
        st.subheader("📊 Ringkasan & Perhitungan Objek")

        detected_list = st.session_state["detected_list"]
        total_objek = len(detected_list)

        if total_objek > 0:
            df = pd.DataFrame(detected_list)
            counts_per_class = df["Kelas Objek"].value_counts()

            # Tampilkan Kartu Metrik (Total + Jumlah per Kelas)
            metric_cols = st.columns(len(counts_per_class) + 1)
            with metric_cols[0]:
                st.metric(label="Total Semua Objek", value=f"{total_objek} objek")

            for idx, (kelas, jumlah) in enumerate(counts_per_class.items(), start=1):
                with metric_cols[idx]:
                    st.metric(
                        label=f"Jumlah: {kelas}", value=f"{jumlah} objek"
                    )

            # Tampilkan Tabel Rekap & Detail
            tab1, tab2 = st.tabs(
                ["📋 Rekap per Kelas", "🔎 Detail Setiap Kotak (Bounding Box)"]
            )

            with tab1:
                rekap_df = (
                    df.groupby("Kelas Objek")
                    .agg(
                        Jumlah=("Kelas Objek", "count"),
                        Rata_rata_Confidence=("Confidence (%)", "mean"),
                    )
                    .reset_index()
                )
                rekap_df["Rata_rata_Confidence"] = rekap_df[
                    "Rata_rata_Confidence"
                ].round(2)
                st.dataframe(rekap_df, use_container_width=True, hide_index=True)

            with tab2:
                df.index = df.index + 1
                df.index.name = "No"
                st.dataframe(df, use_container_width=True)
        else:
            st.warning(
                "Tidak ada objek yang terdeteksi pada gambar ini dengan nilai Confidence Threshold saat ini."
            )
