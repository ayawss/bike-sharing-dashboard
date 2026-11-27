
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import joblib

st.set_page_config(
    page_title="Bike Sharing Dashboard",
    page_icon="🚲",
    layout="wide"
)

# Memuat dataset
df = pd.read_csv("hour.csv")

# Memuat model
bundle = joblib.load("bike_sharing_model.pkl")

model = bundle["model"]
features = bundle["features"]
lo = bundle["lo"]
hi = bundle["hi"]

# Navigasi
st.sidebar.title("Bike Sharing Dashboard")

page = st.sidebar.radio(
    "Menu",
    ["Overview", "Model Evaluation", "Prediction"]
)

# OVERVIEW
if page == "Overview":

    st.title("Bike Sharing Demand Dashboard")

    st.write(
        "Dashboard untuk menganalisis pola penyewaan "
        "sepeda berdasarkan faktor waktu dan cuaca."
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("Jumlah Data", f"{len(df):,}")
    col2.metric("Total Penyewaan", f"{df['cnt'].sum():,}")
    col3.metric("Rata-rata Penyewaan", f"{df['cnt'].mean():.1f}")

    st.subheader("Penyewaan Berdasarkan Jam")

    hourly = df.groupby("hr")["cnt"].mean()

    fig, ax = plt.subplots()
    hourly.plot(kind="bar", ax=ax)

    ax.set_xlabel("Jam")
    ax.set_ylabel("Rata-rata Penyewaan")
    ax.set_title("Rata-rata Penyewaan per Jam")

    st.pyplot(fig)

    st.subheader("Penyewaan Berdasarkan Cuaca")

    weather = df.groupby("weathersit")["cnt"].mean()

    fig, ax = plt.subplots()
    weather.plot(kind="bar", ax=ax)

    ax.set_xlabel("Kategori Cuaca")
    ax.set_ylabel("Rata-rata Penyewaan")

    st.pyplot(fig)

    st.subheader("Data Penyewaan Sepeda")
    st.dataframe(df.head(10), use_container_width=True)


# MODEL EVALUATION
elif page == "Model Evaluation":

    st.title("Model Evaluation")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("RMSE", "91.723")
    col2.metric("MAE", "57.609")
    col3.metric("R²", "0.827")
    col4.metric("WAPE", "23.159%")

    st.caption(
        "Hasil evaluasi Decision Tree Regression "
        "pada pengujian kronologis."
    )

    st.subheader("Feature Importance")

    importance = pd.DataFrame({
        "Fitur": features,
        "Importance": model.feature_importances_
    })

    importance = importance.sort_values(
        "Importance", ascending=False
    )

    fig, ax = plt.subplots()

    ax.barh(
        importance["Fitur"][::-1],
        importance["Importance"][::-1]
    )

    ax.set_xlabel("Feature Importance")

    st.pyplot(fig)


# PREDICTION
elif page == "Prediction":

    st.title("Prediksi Jumlah Penyewaan Sepeda")

    st.write(
        "Masukkan faktor waktu dan cuaca untuk "
        "memperoleh estimasi jumlah penyewaan."
    )

    st.info(
        "Bagian prediksi akan kita sesuaikan dengan "
        "preprocessing yang digunakan saat pelatihan model."
    )
