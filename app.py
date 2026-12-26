# app.py - MachineGuard AI (jalankan: streamlit run app.py)
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

BASE = Path(__file__).parent
HASIL = BASE / "results"
NUMERIK = ["Air temperature [K]", "Process temperature [K]",
           "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]"]
LABEL = ["Suhu udara (K)", "Suhu proses (K)", "Kecepatan putar (rpm)",
         "Torsi (Nm)", "Keausan alat (menit)"]

st.set_page_config(page_title="MachineGuard", page_icon="⚙️", layout="wide")


@st.cache_resource
def muat_model():
    return joblib.load(BASE / "model" / "machineguard_model.pkl")


@st.cache_data
def muat_data():
    return pd.read_csv(BASE / "dataset" / "ai4i2020.csv")


def gambar(nama, keterangan):
    """Menampilkan grafik hasil notebook jika filenya ada."""
    if (HASIL / nama).exists():
        st.image(str(HASIL / nama), caption=keterangan)
    else:
        st.info(f"File results/{nama} belum ada.")


try:
    model, df = muat_model(), muat_data()
except Exception as e:
    st.error(f"Model atau dataset gagal dimuat: {e}\n\n"
             "Periksa folder model/ dan dataset/, serta versi scikit-learn (1.6.1).")
    st.stop()

st.sidebar.title("MachineGuard")
menu = st.sidebar.radio("Menu", ["Dashboard", "Prediksi Kerusakan", "Analisis Dataset",
                                 "Perbandingan Model", "Tentang Sistem"])

if menu == "Dashboard":
    st.title("MachineGuard")
    st.write("Intelligent Predictive Maintenance System")
    a, b, c = st.columns(3)
    a.metric("Jumlah data", f"{len(df):,}".replace(",", "."))
    b.metric("Data rusak", int(df["Machine failure"].sum()))
    c.metric("Persentase rusak", f"{df['Machine failure'].mean():.2%}")
    st.subheader("Model yang dipakai: Gradient Boosting")
    a, b, c = st.columns(3)
    a.metric("Recall (data testing)", "72,1%")
    b.metric("Precision (data testing)", "84,5%")
    c.metric("PR-AUC (data testing)", "0,810")
    st.warning("Sekitar 28% kerusakan pada data testing tidak terdeteksi. "
               "Jangan jadikan hasil aplikasi ini satu-satunya dasar keputusan.")

elif menu == "Prediksi Kerusakan":
    st.title("Prediksi Kerusakan")
    st.caption("Nilai awal hanya contoh (median dataset). Rentang input mengikuti dataset.")
    with st.form("input"):
        tipe = st.selectbox("Tipe produk (L = rendah, M = sedang, H = tinggi)", ["L", "M", "H"])
        nilai = {"Type": tipe}
        kolom = st.columns(2)
        for i, (nama, label) in enumerate(zip(NUMERIK, LABEL)):
            s = df[nama]
            jenis = int if s.dtype.kind == "i" else float
            nilai[nama] = kolom[i % 2].number_input(
                label, jenis(s.min()), jenis(s.max()), jenis(s.median()))
        tekan = st.form_submit_button("Prediksi", type="primary")

    if tekan:
        data = pd.DataFrame([nilai])
        p = model.predict_proba(data)[0, 1]   # peluang kelas rusak
        if p >= 0.5:
            st.error(f"Berisiko tinggi: model memprediksi mesin rusak ({p:.1%})")
            saran = "Hentikan sementara bila memungkinkan, lalu periksa alat dan beban mesin."
        elif p >= 0.2:
            st.warning(f"Waspada: belum diprediksi rusak, tetapi skornya perlu perhatian ({p:.1%})")
            saran = "Jadwalkan pemeriksaan dan pantau parameternya."
        else:
            st.success(f"Aman: model memprediksi mesin tidak rusak ({p:.1%})")
            saran = "Lanjutkan pemantauan rutin."
        st.progress(float(p), text="Probabilitas kerusakan menurut model")
        st.write("**Saran:**", saran)
        st.write("**Pembanding dengan rata-rata data normal** (bukan penyebab kerusakan):")
        normal = df[df["Machine failure"] == 0][NUMERIK].mean()
        st.dataframe(pd.DataFrame({
            "Parameter": LABEL,
            "Input": [nilai[n] for n in NUMERIK],
            "Rata-rata normal": normal.round(2).values}), hide_index=True)
        st.caption("Batas 20% dan 50% ditetapkan untuk demonstrasi akademik, bukan standar industri.")

elif menu == "Analisis Dataset":
    st.title("Analisis Dataset")
    st.dataframe(df.head(10), hide_index=True)
    gambar("01_distribusi_target.png", "Data rusak jauh lebih sedikit daripada data normal.")
    gambar("02_histogram.png", "Sebaran fitur numerik.")
    gambar("03_boxplot.png", "Data rusak cenderung bertorsi dan berkeausan lebih tinggi.")
    gambar("04_heatmap_korelasi.png", "Korelasi linear antarfitur; bukan bukti sebab-akibat.")
    gambar("05_kerusakan_per_type.png", "Tipe L memiliki persentase kerusakan tertinggi.")

elif menu == "Perbandingan Model":
    st.title("Perbandingan Model")
    for judul, nama in [("Cross-Validation (dasar pemilihan)", "cv_comparison.csv"),
                        ("Data testing", "test_comparison.csv")]:
        if (HASIL / nama).exists():
            st.subheader(judul)
            st.dataframe(pd.read_csv(HASIL / nama).round(4), hide_index=True)
    gambar("06_perbandingan_model.png", "Skor tiap model pada data testing.")
    gambar("07_confusion_matrix.png", "Kiri bawah: kerusakan yang terlewat.")
    gambar("08_roc_pr_curve.png", "PR curve lebih informatif untuk kelas yang jarang.")
    gambar("09_feature_importance.png", "Penurunan PR-AUC saat fitur diacak.")

else:
    st.title("Tentang Sistem")
    st.write("Proyek akhir Machine Learning dengan metodologi CRISP-DM. "
             "Membandingkan Logistic Regression, SVM, Random Forest, dan Gradient Boosting.")
    st.write("**Dataset:** AI4I 2020 Predictive Maintenance, S. Matzka, UCI, CC BY 4.0, "
             "DOI 10.24432/C5HS5C.")
    st.write("**Keterbatasan:** data sintetis, tidak meramalkan waktu kerusakan, "
             "input manual, dan belum diuji pada mesin nyata.")
