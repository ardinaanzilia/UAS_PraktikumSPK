import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
import numpy as np

st.set_page_config(
    page_title="🩺 SPK Prediksi Diabetes (KNN)",
    layout="wide"
)

@st.cache_resource
def load_and_train_model(csv_path):
    """
    Load dataset, preprocessing, train KNN model, return:
    model, scaler, feature_names (list), accuracy
    If file missing or error -> return (None, None, None, None)
    """
    try:
        df = pd.read_csv(csv_path)
    except FileNotFoundError:
        # Kembalikan 4 nilai supaya unpacking tidak error di luar
        return None, None, None, None

    # Pastikan kolom Outcome ada
    if 'Outcome' not in df.columns:
        st.error("Kolom 'Outcome' tidak ditemukan di dataset.")
        return None, None, None, None

    # Gantilah 0 di beberapa kolom menjadi NaN lalu isi dengan median
    cols_to_replace = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
    # Pastikan hanya mengganti kolom yang ada di dataset
    cols_to_replace = [c for c in cols_to_replace if c in df.columns]
    df[cols_to_replace] = df[cols_to_replace].replace(0, np.nan)
    for col in cols_to_replace:
        df[col] = df[col].fillna(df[col].median())

    X = df.drop('Outcome', axis=1)
    y = df['Outcome']

    # Jika fitur kurang dari 1, hentikan
    if X.shape[1] < 1:
        st.error("Dataset tidak memiliki fitur yang cukup.")
        return None, None, None, None

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

    model = KNeighborsClassifier(n_neighbors=11)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    return model, scaler, X.columns.tolist(), accuracy

# UNPACK hasil training (4 nilai)
model, scaler, feature_names, accuracy = load_and_train_model("diabetes.csv")

st.title("🩺 Sistem Pendukung Keputusan: Prediksi Diabetes (KNN)")
st.markdown("Aplikasi ini menggunakan model **K-Nearest Neighbors (KNN)** untuk memprediksi apakah pasien berisiko diabetes berdasarkan data kesehatan mereka.")

with st.expander("💡 Metodologi SPK Klasifikasi"):
    st.subheader("Klasifikasi sebagai Model Prediksi")
    st.markdown("""
    Dalam SPK ini, model KNN berfungsi sebagai **Basis Pengetahuan** yang mendukung keputusan diagnosis.

    1.  **Data:** Data kesehatan pasien (Glukosa, BMI, Usia, dll.).
    2.  **Model:** **KNN** mempelajari pola dari pasien yang sudah diketahui hasilnya (`Outcome` 0/1).
    3.  **Dukungan Keputusan:** Ketika data pasien baru dimasukkan, model membandingkannya dengan **11 tetangga terdekat** di data latih untuk memprediksi hasil (`Outcome`).
    
    Model ini memberikan informasi prediktif (*support*) kepada profesional medis, **bukan** diagnosis akhir. 
    """)
    if accuracy is not None:
        st.success(f"Akurasi Model KNN pada data uji: **{accuracy:.2f}**")
st.markdown("---")

st.header("Masukkan Data Pasien Baru")

if model is not None and scaler is not None and feature_names is not None:

    col1, col2, col3 = st.columns(3)

    with col1:
        pregnancies = st.slider('1. Jumlah Kehamilan (Pregnancies)', 0, 17, 3)
        glucose = st.number_input('2. Glukosa Plasma (Glucose)', 44, 200, 120)
        blood_pressure = st.number_input('3. Tekanan Darah Diastolik (BloodPressure)', 40, 122, 70)

    with col2:
        skin_thickness = st.number_input('4. Ketebalan Lipatan Kulit (SkinThickness)', 0, 99, 25)
        insulin = st.number_input('5. Insulin Serum (Insulin) (μU/ml)', 0, 846, 79)
        bmi = st.number_input('6. Indeks Massa Tubuh (BMI)', 10.0, 70.0, 32.0, step=0.1)

    with col3:
        dpf = st.number_input('7. Fungsi Keturunan Diabetes (DPF)', 0.0, 5.0, 0.37, step=0.01)
        age = st.slider('8. Usia (Age)', 10, 120, 30)

    if st.button('Lakukan Prediksi Risiko Diabetes', type="primary"):
        # Buat DataFrame input sesuai urutan fitur yang dipakai model
        try:
            input_data = pd.DataFrame([[
                pregnancies, glucose, blood_pressure, skin_thickness, 
                insulin, bmi, dpf, age
            ]], columns=feature_names)
        except Exception as e:
            st.error(f"Nama kolom fitur tidak cocok dengan dataset. Detail: {e}")
            st.stop()

        # Pastikan semua kolom numeric
        try:
            input_data = input_data.astype(float)
        except Exception as e:
            st.error(f"Input tidak dapat diubah menjadi numerik: {e}")
            st.stop()

        # Transformasi dengan scaler yang sudah dipelajari
        try:
            input_scaled = scaler.transform(input_data)
        except Exception as e:
            st.error(f"Gagal mentransformasi input dengan scaler: {e}")
            st.stop()

        # Prediksi
        prediction = model.predict(input_scaled)[0]
        # cek apakah model mendukung predict_proba
        if hasattr(model, "predict_proba"):
            prediction_proba = model.predict_proba(input_scaled)[0]
        else:
            prediction_proba = None

        st.markdown("---")
        st.subheader("✅ Hasil Dukungan Keputusan (Model KNN)")

        if prediction == 1:
            st.error(f"**Risiko Tinggi Diabetes (Outcome: 1)**")
            if prediction_proba is not None:
                st.warning(f"Pasien memiliki probabilitas diabetes sebesar **{prediction_proba[1]*100:.2f}%**. Disarankan untuk tes lebih lanjut.")
        else:
            st.success(f"**Risiko Rendah Diabetes (Outcome: 0)**")
            if prediction_proba is not None:
                st.info(f"Pasien memiliki probabilitas diabetes sebesar **{prediction_proba[0]*100:.2f}%**. Risiko saat ini rendah.")

        st.markdown("""
        > **Peringatan:** Hasil ini adalah prediksi berdasarkan model statistik dan bukan merupakan diagnosis medis. Selalu konsultasikan hasil dengan profesional kesehatan.
        """)

else:
    st.warning("Model belum dimuat. Pastikan file `diabetes.csv` ada dan memiliki kolom yang sesuai (contoh: Pregnancies,Glucose,BloodPressure,SkinThickness,Insulin,BMI,DiabetesPedigreeFunction,Age,Outcome).")
