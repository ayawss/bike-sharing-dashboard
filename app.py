import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from datetime import date

st.set_page_config(page_title="Bike Sharing Dashboard", page_icon="🚲", layout="wide")

TEAL, AMBER, SLATE = "#0F766E", "#F59E0B", "#475569"
HARI = ["Minggu", "Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu"]
BULAN = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]
CUACA = {1: "Cerah", 2: "Berkabut / mendung", 3: "Hujan / salju ringan", 4: "Hujan lebat"}
MUSIM = {1: "Musim 1", 2: "Musim 2", 3: "Musim 3", 4: "Musim 4"}

st.markdown(
    """
    <style>
    .block-container {padding-top: 2rem; max-width: 1200px;}
    div[data-testid="stMetric"] {
        background: #F1F5F4; border-left: 4px solid #0F766E;
        padding: 14px 18px; border-radius: 8px;
    }
    div[data-testid="stMetricValue"] {font-size: 1.9rem;}
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------- LOAD DATA & MODEL ----------
@st.cache_data
def load_data():
    d = pd.read_csv("hour.csv")
    d["dteday"] = pd.to_datetime(d["dteday"])
    d["Tahun"] = d["yr"].map({0: 2011, 1: 2012})
    d["Hari"] = d["weekday"].map(dict(enumerate(HARI)))
    d["Cuaca"] = d["weathersit"].map(CUACA)
    return d


@st.cache_resource
def load_model():
    return joblib.load("bike_sharing_model.pkl")


df = load_data()
bundle = load_model()
pipe = bundle["model"]          # <- ini Pipeline (preprocessing + DecisionTree)
features = bundle["features"]
lo, hi = bundle["lo"], bundle["hi"]

# ---------- SIDEBAR ----------
st.sidebar.title("🚲 Bike Sharing")
page = st.sidebar.radio("Menu", ["Overview", "Model Evaluation", "Prediction"])
st.sidebar.caption("Data: Capital Bikeshare 2011–2012 (hour.csv)")

# =====================================================================
# OVERVIEW
# =====================================================================
if page == "Overview":
    st.title("Pola Penyewaan Sepeda")
    st.write("Gunakan filter di bawah untuk menjelajahi data. Semua grafik bisa di-hover dan di-zoom.")

    c1, c2 = st.columns(2)
    tahun = c1.multiselect("Tahun", [2011, 2012], default=[2011, 2012])
    cuaca_pilih = c2.multiselect("Kondisi cuaca", list(CUACA.values()), default=list(CUACA.values()))
    f = df[df["Tahun"].isin(tahun) & df["Cuaca"].isin(cuaca_pilih)]

    if f.empty:
        st.warning("Tidak ada data untuk filter ini.")
        st.stop()

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Jumlah data (jam)", f"{len(f):,}")
    k2.metric("Total penyewaan", f"{f['cnt'].sum():,}")
    k3.metric("Rata-rata per jam", f"{f['cnt'].mean():.1f}")
    jam_puncak = f.groupby("hr")["cnt"].mean().idxmax()
    k4.metric("Jam tersibuk", f"{jam_puncak:02d}:00")

    tab1, tab2, tab3, tab4 = st.tabs(["Per jam", "Heatmap", "Tren bulanan", "Cuaca"])

    with tab1:
        jenis = st.radio("Bandingkan", ["Hari kerja vs akhir pekan", "Casual vs registered"], horizontal=True)
        if jenis == "Hari kerja vs akhir pekan":
            g = f.assign(Tipe=f["workingday"].map({1: "Hari kerja", 0: "Akhir pekan / libur"})) \
                 .groupby(["hr", "Tipe"])["cnt"].mean().reset_index()
            fig = px.line(g, x="hr", y="cnt", color="Tipe", markers=True,
                          color_discrete_sequence=[TEAL, AMBER])
        else:
            g = f.groupby("hr")[["casual", "registered"]].mean().reset_index() \
                 .melt("hr", var_name="Tipe", value_name="cnt")
            fig = px.line(g, x="hr", y="cnt", color="Tipe", markers=True,
                          color_discrete_sequence=[AMBER, TEAL])
        fig.update_layout(xaxis_title="Jam", yaxis_title="Rata-rata penyewaan", hovermode="x unified")
        st.plotly_chart(fig)
        st.caption("Hari kerja punya dua puncak (jam berangkat & pulang kerja), akhir pekan puncaknya di siang hari.")

    with tab2:
        pv = f.pivot_table(index="Hari", columns="hr", values="cnt", aggfunc="mean").reindex(HARI)
        fig = px.imshow(pv, aspect="auto", color_continuous_scale="Teal",
                        labels=dict(x="Jam", y="Hari", color="Rata-rata"))
        st.plotly_chart(fig)

    with tab3:
        m = f.groupby(["Tahun", "mnth"])["cnt"].sum().reset_index()
        m["Bulan"] = m["mnth"].map(lambda x: BULAN[x - 1])
        m["Tahun"] = m["Tahun"].astype(str)
        fig = px.bar(m, x="Bulan", y="cnt", color="Tahun", barmode="group",
                     category_orders={"Bulan": BULAN},
                     color_discrete_sequence=[SLATE, TEAL])
        fig.update_layout(yaxis_title="Total penyewaan")
        st.plotly_chart(fig)

    with tab4:
        a, b = st.columns(2)
        w = f.groupby("Cuaca")["cnt"].mean().reset_index()
        fig = px.bar(w, x="Cuaca", y="cnt", color_discrete_sequence=[TEAL])
        fig.update_layout(title="Rata-rata penyewaan per cuaca", yaxis_title="Rata-rata")
        a.plotly_chart(fig)
        fig = px.scatter(f.sample(min(3000, len(f)), random_state=1), x="temp", y="cnt",
                         color="Cuaca", opacity=0.5)
        fig.update_layout(title="Suhu (ternormalisasi) vs penyewaan", xaxis_title="temp")
        b.plotly_chart(fig)

    with st.expander("Lihat data mentah"):
        st.dataframe(f.drop(columns=["Tahun", "Hari", "Cuaca"]).head(200))

# =====================================================================
# MODEL EVALUATION
# =====================================================================
elif page == "Model Evaluation":
    st.title("Evaluasi Model")
    st.caption("Decision Tree Regression, diuji secara kronologis (data lama untuk latih, data terbaru untuk uji).")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("RMSE", "91.723")
    m2.metric("MAE", "57.609")
    m3.metric("R²", "0.827")
    m4.metric("WAPE", "23.159%")

    # --- PERBAIKAN UTAMA: ambil model dari dalam Pipeline ---
    tree = pipe.named_steps["model"]
    names = pipe.named_steps["preprocessing"].get_feature_names_out()
    names = [n.replace("kategori__", "").replace("remainder__", "") for n in names]
    imp = pd.DataFrame({"Fitur": names, "Importance": tree.feature_importances_})

    gabung = st.toggle("Gabungkan kategori (season_1..4 → season, dst.)", value=True)
    if gabung:
        imp["Fitur"] = imp["Fitur"].str.replace(r"_\d+$", "", regex=True)
        imp = imp.groupby("Fitur", as_index=False)["Importance"].sum()
    imp = imp.sort_values("Importance").tail(12)

    fig = px.bar(imp, x="Importance", y="Fitur", orientation="h", color_discrete_sequence=[TEAL])
    fig.update_layout(title="Faktor yang paling memengaruhi prediksi", yaxis_title="")
    st.plotly_chart(fig)

# =====================================================================
# PREDICTION
# =====================================================================
else:
    st.title("Prediksi Jumlah Penyewaan")
    st.write("Atur kondisi di bawah, hasil prediksi langsung berubah.")

    # musim diambil dari data (modus per bulan), supaya sama dengan saat training
    musim_bulan = df.groupby("mnth")["season"].agg(lambda s: s.mode()[0]).to_dict()

    col_in, col_out = st.columns([1, 1.2], gap="large")

    with col_in:
        tgl = st.date_input("Tanggal", value=date(2012, 6, 15))
        tahun_data = st.radio("Pola tahun yang dipakai model", [2011, 2012], index=1, horizontal=True,
                              help="Model hanya pernah melihat tahun 2011 dan 2012 (yr = 0/1).")
        jam = st.slider("Jam", 0, 23, 8)
        cuaca = st.selectbox("Cuaca", list(CUACA.keys()), format_func=lambda k: CUACA[k])
        suhu_c = st.slider("Suhu (°C)", 0, 41, 25)
        hum = st.slider("Kelembapan (%)", 0, 100, 60)
        angin = st.slider("Kecepatan angin (km/jam)", 0, 67, 10)
        libur = st.checkbox("Hari libur nasional")

    wd = (tgl.weekday() + 1) % 7          # 0 = Minggu, sama seperti hour.csv
    workingday = int(wd in range(1, 6) and not libur)

    def buat_baris(h):
        return {
            "season": musim_bulan[tgl.month], "weekday": wd, "weathersit": cuaca,
            "holiday": int(libur), "workingday": workingday,
            "yr": int(tahun_data == 2012), "mnth": tgl.month, "hr": h,
            "temp": suhu_c / 41, "hum": hum / 100, "windspeed": angin / 67,
        }

    pred = float(pipe.predict(pd.DataFrame([buat_baris(jam)])[features])[0])
    level = "Rendah" if pred < lo else ("Tinggi" if pred > hi else "Sedang")

    with col_out:
        gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=round(pred),
            number={"suffix": " sepeda"},
            title={"text": f"Prediksi permintaan: <b>{level}</b>"},
            gauge={
                "axis": {"range": [0, 900]},
                "bar": {"color": TEAL},
                "steps": [
                    {"range": [0, lo], "color": "#E2E8F0"},
                    {"range": [lo, hi], "color": "#CCE7E3"},
                    {"range": [hi, 900], "color": "#FDE7B0"},
                ],
            },
        ))
        gauge.update_layout(height=300, margin=dict(t=60, b=10))
        st.plotly_chart(gauge)

        harian = pd.DataFrame([buat_baris(h) for h in range(24)])
        harian["Prediksi"] = pipe.predict(harian[features])
        fig = px.area(harian, x="hr", y="Prediksi", color_discrete_sequence=[TEAL])
        fig.add_vline(x=jam, line_dash="dash", line_color=AMBER)
        fig.update_layout(title="Prediksi sepanjang hari (kondisi sama)", xaxis_title="Jam",
                          yaxis_title="Penyewaan", height=300, margin=dict(t=50))
        st.plotly_chart(fig)

    st.info(
        f"Pada {HARI[wd]}, {tgl:%d %b %Y} pukul {jam:02d}:00 dengan cuaca {CUACA[cuaca].lower()}, "
        f"model memperkirakan sekitar **{pred:.0f} penyewaan** (kategori {level.lower()}). "
        f"Rata-rata historis jam ini: {df[df.hr == jam]['cnt'].mean():.0f}."
    )
