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
    """
    try:
        df = pd.read_csv(csv_path)
    except FileNotFoundError:
        st.error(f"File '{csv_path}' tidak ditemukan. Pastikan file berada di direktori yang sama.")
        return None, None, None

    cols_to_replace = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
    df[cols_to_replace] = df[cols_to_replace].replace(0, np.nan)
    for col in cols_to_replace:
        df[col] = df[col].fillna(df[col].median())

    X = df.drop('Outcome', axis=1)
    y = df['Outcome']

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

    model = KNeighborsClassifier(n_neighbors=11)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    return model, scaler, X.columns.tolist(), accuracy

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

[Image of K-Nearest Neighbors (KNN) classification mechanism]

    """)
    if accuracy is not None:
        st.success(f"Akurasi Model KNN pada data uji: **{accuracy:.2f}**")
st.markdown("---")

st.header("Masukkan Data Pasien Baru")

if model is not None and scaler is not None:

    col1, col2, col3 = st.columns(3)

    with col1:
        pregnancies = st.slider('1. Jumlah Kehamilan (Pregnancies)', 0, 17, 3)
        glucose = st.number_input('2. Glukosa Plasma (Glucose)', 44, 200, 120)
        blood_pressure = st.number_input('3. Tekanan Darah Diastolik (BloodPressure)', 40, 122, 70)

    with col2:
        skin_thickness = st.number_input('4. Ketebalan Lipatan Kulit (SkinThickness)', 7, 99, 25)
        insulin = st.number_input('5. Insulin Serum (Insulin) (μU/ml)', 15, 846, 79)
        bmi = st.number_input('6. Indeks Massa Tubuh (BMI)', 18.2, 67.1, 32.0)

    with col3:
        dpf = st.number_input('7. Fungsi Keturunan Diabetes (DPF)', 0.078, 2.42, 0.37)
        age = st.slider('8. Usia (Age)', 21, 81, 30)

    if st.button('Lakukan Prediksi Risiko Diabetes', type="primary"):
        input_data = pd.DataFrame([[
            pregnancies, glucose, blood_pressure, skin_thickness, 
            insulin, bmi, dpf, age
        ]], columns=feature_names)

        input_scaled = scaler.transform(input_data)

        # Prediksi
        prediction = model.predict(input_scaled)[0]
        prediction_proba = model.predict_proba(input_scaled)[0]
        
        st.markdown("---")
        st.subheader("✅ Hasil Dukungan Keputusan (Model KNN)")

        if prediction == 1:
            st.error(f"**Risiko Tinggi Diabetes (Outcome: 1)**")
            st.warning(f"Pasien memiliki probabilitas diabetes sebesar **{prediction_proba[1]*100:.2f}%**. Disarankan untuk tes lebih lanjut.")
        else:
            st.success(f"**Risiko Rendah Diabetes (Outcome: 0)**")
            st.info(f"Pasien memiliki probabilitas diabetes sebesar **{prediction_proba[0]*100:.2f}%**. Risiko saat ini rendah.")

        st.markdown("""
        > **Peringatan:** Hasil ini adalah prediksi berdasarkan model statistik dan bukan merupakan diagnosis medis. Selalu konsultasikan hasil dengan profesional kesehatan.
        """)

else:
    st.warning("Model belum dimuat. Pastikan file `diabetes.csv` ada.")
    
    