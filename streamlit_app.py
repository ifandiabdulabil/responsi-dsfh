"""
Aplikasi Streamlit - Pelatihan Model K-Nearest Neighbors (KNN)
================================================================
Alur kerja (step-by-step) ada di sidebar:
1. Upload Dataset
2. Eksplorasi Data
3. Preprocessing
4. Konfigurasi & Latih Model KNN
5. Evaluasi Model
6. Simpan / Unduh Model (.pkl)
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import io

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(page_title="Pelatihan Model KNN", layout="wide")

# ------------------------------------------------------------------
# Inisialisasi session_state (supaya data tidak hilang antar step)
# ------------------------------------------------------------------
if "df" not in st.session_state:
    st.session_state.df = None
if "X_train" not in st.session_state:
    st.session_state.X_train = None
if "model" not in st.session_state:
    st.session_state.model = None
if "scaler" not in st.session_state:
    st.session_state.scaler = None
if "label_encoder" not in st.session_state:
    st.session_state.label_encoder = None
if "feature_columns" not in st.session_state:
    st.session_state.feature_columns = None

st.title("🔵 Pelatihan Model K-Nearest Neighbors (KNN)")
st.caption(
    "Alur ini mereplikasi model KNN (n_neighbors=5, metric=minkowski) "
    "menggunakan dataset Anda sendiri."
)

# ------------------------------------------------------------------
# Sidebar - navigasi step
# ------------------------------------------------------------------
step = st.sidebar.radio(
    "📋 Langkah Pelatihan",
    [
        "1. Upload Dataset",
        "2. Eksplorasi Data",
        "3. Preprocessing",
        "4. Konfigurasi & Latih Model",
        "5. Evaluasi Model",
        "6. Simpan Model",
    ],
)

# ====================================================================
# STEP 1 - UPLOAD DATASET
# ====================================================================
if step == "1. Upload Dataset":
    st.header("Langkah 1: Upload Dataset")
    st.write(
        "Upload file CSV yang berisi fitur (kolom input) dan kolom target "
        "(label kelas yang ingin diprediksi)."
    )

    uploaded_file = st.file_uploader("Pilih file CSV", type=["csv"])

    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        st.session_state.df = df
        st.success(f"Dataset berhasil dimuat: {df.shape[0]} baris, {df.shape[1]} kolom")
        st.dataframe(df.head(10))
    elif st.session_state.df is not None:
        st.info("Dataset sebelumnya masih tersimpan di sesi ini.")
        st.dataframe(st.session_state.df.head(10))
    else:
        st.warning("Belum ada dataset yang diupload.")

# ====================================================================
# STEP 2 - EKSPLORASI DATA
# ====================================================================
elif step == "2. Eksplorasi Data":
    st.header("Langkah 2: Eksplorasi Data")

    if st.session_state.df is None:
        st.warning("Silakan upload dataset terlebih dahulu di Langkah 1.")
    else:
        df = st.session_state.df

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Informasi Umum")
            st.write(f"Jumlah baris: **{df.shape[0]}**")
            st.write(f"Jumlah kolom: **{df.shape[1]}**")
            st.write("Tipe data per kolom:")
            st.dataframe(df.dtypes.astype(str).rename("tipe"))

        with col2:
            st.subheader("Statistik Deskriptif")
            st.dataframe(df.describe())

        st.subheader("Cek Missing Values")
        missing = df.isnull().sum()
        st.dataframe(missing[missing > 0].rename("jumlah_missing") if missing.sum() > 0
                     else pd.DataFrame({"info": ["Tidak ada missing value"]}))

        st.subheader("Distribusi Kolom Target (opsional)")
        target_col = st.selectbox(
            "Pilih kolom target untuk melihat distribusinya",
            options=["(lewati)"] + list(df.columns),
        )
        if target_col != "(lewati)":
            fig, ax = plt.subplots()
            df[target_col].value_counts().plot(kind="bar", ax=ax)
            ax.set_title(f"Distribusi kelas: {target_col}")
            st.pyplot(fig)

# ====================================================================
# STEP 3 - PREPROCESSING
# ====================================================================
elif step == "3. Preprocessing":
    st.header("Langkah 3: Preprocessing Data")

    if st.session_state.df is None:
        st.warning("Silakan upload dataset terlebih dahulu di Langkah 1.")
    else:
        df = st.session_state.df.copy()

        default_target_index = list(df.columns).index("y") if "y" in df.columns else 0
        target_col = st.selectbox("Pilih kolom target (label)", options=df.columns, index=default_target_index)
        feature_cols = st.multiselect(
            "Pilih kolom fitur (input)",
            options=[c for c in df.columns if c != target_col],
            default=[c for c in df.columns if c != target_col],
        )

        n_missing = df.isnull().sum().sum()
        st.caption(f"Terdeteksi {n_missing} missing value pada dataset ini.")
        handle_missing = st.radio(
            "Penanganan missing value",
            ["Tidak ada missing value", "Hapus baris dengan missing value", "Isi dengan rata-rata (mean)"],
        )

        do_scale = st.checkbox("Standardisasi fitur (StandardScaler)", value=False)

        test_size = st.slider("Ukuran data uji (test size)", 0.1, 0.5, 0.2, 0.05)
        random_state = st.number_input("Random state", value=42, step=1)

        if st.button("🚀 Proses Data"):
            data = df[feature_cols + [target_col]].copy()

            # Handle missing values
            if handle_missing == "Hapus baris dengan missing value":
                data = data.dropna()
            elif handle_missing == "Isi dengan rata-rata (mean)":
                data[feature_cols] = data[feature_cols].fillna(data[feature_cols].mean(numeric_only=True))

            # Encode kolom target jika bertipe kategori/string
            le = None
            y_raw = data[target_col]
            if y_raw.dtype == object or str(y_raw.dtype).startswith("category"):
                le = LabelEncoder()
                y = le.fit_transform(y_raw)
            else:
                y = y_raw.values

            # Encode fitur kategorikal (one-hot) jika ada
            X = pd.get_dummies(data[feature_cols], drop_first=True)

            # Scaling
            scaler = None
            if do_scale:
                scaler = StandardScaler()
                X_scaled = scaler.fit_transform(X)
            else:
                X_scaled = X.values

            X_train, X_test, y_train, y_test = train_test_split(
                X_scaled, y, test_size=test_size, random_state=int(random_state), stratify=y
            )

            # Simpan semua ke session_state
            st.session_state.X_train = X_train
            st.session_state.X_test = X_test
            st.session_state.y_train = y_train
            st.session_state.y_test = y_test
            st.session_state.scaler = scaler
            st.session_state.label_encoder = le
            st.session_state.feature_columns = X.columns.tolist()

            st.success("Preprocessing selesai!")
            st.write(f"Data latih: {X_train.shape[0]} baris | Data uji: {X_test.shape[0]} baris")
            st.write(f"Jumlah fitur setelah encoding: {X.shape[1]}")

# ====================================================================
# STEP 4 - KONFIGURASI & LATIH MODEL
# ====================================================================
elif step == "4. Konfigurasi & Latih Model":
    st.header("Langkah 4: Konfigurasi & Latih Model KNN")

    if st.session_state.get("X_train") is None:
        st.warning("Silakan selesaikan preprocessing terlebih dahulu di Langkah 3.")
    else:
        st.write("Atur hyperparameter KNN (nilai default sesuai model referensi Anda):")

        col1, col2 = st.columns(2)
        with col1:
            n_neighbors = st.slider("n_neighbors (k)", 1, 30, 5)
            weights = st.selectbox("weights", ["uniform", "distance"], index=0)
        with col2:
            metric = st.selectbox("metric", ["minkowski", "euclidean", "manhattan", "chebyshev"], index=0)
            p = st.selectbox("p (hanya untuk minkowski, 2 = Euclidean)", [1, 2], index=1)

        if st.button("🎯 Latih Model KNN"):
            model = KNeighborsClassifier(
                n_neighbors=n_neighbors,
                weights=weights,
                metric=metric,
                p=p,
            )
            model.fit(st.session_state.X_train, st.session_state.y_train)
            st.session_state.model = model
            st.success("Model KNN berhasil dilatih!")
            st.json(model.get_params())

# ====================================================================
# STEP 5 - EVALUASI MODEL
# ====================================================================
elif step == "5. Evaluasi Model":
    st.header("Langkah 5: Evaluasi Model")

    if st.session_state.get("model") is None:
        st.warning("Silakan latih model terlebih dahulu di Langkah 4.")
    else:
        model = st.session_state.model
        X_test = st.session_state.X_test
        y_test = st.session_state.y_test

        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)

        st.metric("Akurasi Model", f"{acc*100:.2f}%")

        st.subheader("Classification Report")
        report = classification_report(y_test, y_pred, output_dict=True)
        st.dataframe(pd.DataFrame(report).transpose())

        st.subheader("Confusion Matrix")
        cm = confusion_matrix(y_test, y_pred)
        fig, ax = plt.subplots()
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)
        ax.set_xlabel("Prediksi")
        ax.set_ylabel("Aktual")
        st.pyplot(fig)

# ====================================================================
# STEP 6 - SIMPAN MODEL
# ====================================================================
elif step == "6. Simpan Model":
    st.header("Langkah 6: Simpan / Unduh Model")

    if st.session_state.get("model") is None:
        st.warning("Silakan latih model terlebih dahulu di Langkah 4.")
    else:
        bundle = {
            "model": st.session_state.model,
            "scaler": st.session_state.scaler,
            "label_encoder": st.session_state.label_encoder,
            "feature_columns": st.session_state.feature_columns,
        }

        buffer = io.BytesIO()
        joblib.dump(bundle, buffer)
        buffer.seek(0)

        st.download_button(
            label="⬇️ Unduh Model (.pkl)",
            data=buffer,
            file_name="knn_model_trained.pkl",
            mime="application/octet-stream",
        )
        st.info(
            "File .pkl berisi model KNN, scaler, label encoder, dan daftar kolom fitur "
            "sehingga bisa langsung dipakai untuk prediksi data baru."
        )