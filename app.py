import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Prediksi Biaya Asuransi Kesehatan",
    page_icon="🏥",
    layout="centered",
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model_asuransi.joblib"
INFO_PATH = BASE_DIR / "model_info.json"


@st.cache_resource
def load_artifacts():
    model = joblib.load(MODEL_PATH)
    info = {}
    if INFO_PATH.exists():
        with open(INFO_PATH, "r", encoding="utf-8") as f:
            info = json.load(f)
    return model, info


model, model_info = load_artifacts()

st.title("🏥 Prediksi Biaya Asuransi Kesehatan")
st.write(
    "Aplikasi ini mengestimasi biaya medis tahunan (dalam USD) berdasarkan profil "
    "pengguna menggunakan *pipeline* Machine Learning yang dilatih pada dataset publik "
    "*Medical Cost Personal Datasets* (Amerika Serikat)."
)

with st.expander("Kalkulator BMI Cepat (opsional)"):
    k1, k2 = st.columns(2)
    tinggi_cm = k1.number_input("Tinggi Badan (cm)", min_value=100.0, max_value=230.0, value=170.0, step=1.0)
    berat_kg = k2.number_input("Berat Badan (kg)", min_value=25.0, max_value=200.0, value=68.0, step=0.5)
    bmi_hitung = berat_kg / ((tinggi_cm / 100) ** 2)
    st.caption(f"Hasil hitung BMI: **{bmi_hitung:.2f}** (masukkan nilai ini ke kolom BMI di bawah).")

sex_labels = {"female": "Perempuan", "male": "Laki-laki"}
smoker_labels = {"no": "Tidak Merokok", "yes": "Perokok"}
region_labels = {
    "northeast": "Northeast (Timur Laut AS)",
    "northwest": "Northwest (Barat Laut AS)",
    "southeast": "Southeast (Tenggara AS)",
    "southwest": "Southwest (Barat Daya AS)",
}

with st.form("form_prediksi"):
    st.subheader("Masukkan Data Profil")
    col1, col2 = st.columns(2)

    with col1:
        age = st.number_input("Usia (tahun)", min_value=18, max_value=100, value=30, step=1)
        bmi = st.number_input(
            "Indeks Massa Tubuh (BMI)",
            min_value=10.0,
            max_value=60.0,
            value=25.0,
            step=0.1,
            help="Rentang data latih dataset: sekitar 15,96–53,13.",
        )
        children = st.number_input("Jumlah Anak / Tanggungan", min_value=0, max_value=10, value=0, step=1)

    with col2:
        sex = st.selectbox("Jenis Kelamin", options=list(sex_labels.keys()), format_func=lambda x: sex_labels[x])
        smoker = st.selectbox("Status Merokok", options=list(smoker_labels.keys()), format_func=lambda x: smoker_labels[x])
        region = st.selectbox("Wilayah Tempat Tinggal", options=list(region_labels.keys()), format_func=lambda x: region_labels[x])

    submitted = st.form_submit_button("Prediksi Biaya Asuransi", type="primary", width="stretch")

if submitted:
    input_df = pd.DataFrame([{
        "age": age,
        "sex": sex,
        "bmi": bmi,
        "children": children,
        "smoker": smoker,
        "region": region,
    }])

    pred_raw = float(model.predict(input_df)[0])
    pred_tahunan = max(0.0, pred_raw)
    pred_bulanan = pred_tahunan / 12

    st.divider()
    st.subheader("Hasil Estimasi")
    m1, m2 = st.columns(2)
    m1.metric("Estimasi Tahunan", f"${pred_tahunan:,.2f}")
    m2.metric("Rata-rata per Bulan", f"${pred_bulanan:,.2f}")

    if smoker == "yes":
        st.warning(
            "Status **perokok** menjadi faktor paling besar yang menaikkan prediksi biaya "
            "medis pada model ini, terutama jika disertai nilai BMI tinggi."
        )
    else:
        st.info(
            "Status **tidak merokok** umumnya menghasilkan estimasi biaya tahunan jauh "
            "lebih rendah dibanding profil serupa yang merokok."
        )

    st.caption(
        "Catatan: angka di atas adalah estimasi statistik dari dataset biaya medis AS "
        "(1.337 sampel bersih) dan bukan penawaran resmi polis asuransi."
    )

if model_info:
    with st.expander("Info Model & Performa Evaluasi"):
        mt = model_info.get("metrics_test", {})
        st.write(f"**Algoritma Terbaik:** {model_info.get('best_model_name', '-')}")
        st.write(f"**Data Latih Bersih:** {model_info.get('dataset_rows_clean', '-')} baris")
        st.write(
            f"**Skor Uji:** RMSE = **${mt.get('rmse_test', 0):,.2f}** | "
            f"MAE = **${mt.get('mae_test', 0):,.2f}** | "
            f"R² = **{mt.get('r2_test', 0):.4f}**"
        )
        st.json(model_info.get("best_params", {}))