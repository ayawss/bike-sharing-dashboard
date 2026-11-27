import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from datetime import date

st.set_page_config(page_title="Bike Sharing Dashboard", page_icon="🚲",
                   layout="wide", initial_sidebar_state="collapsed")

# Warna & label mengikuti notebook
NAVY, TEAL, AMBER, SLATE, ROSE = "#0B1F33", "#14B8A6", "#F59E0B", "#64748B", "#F43F5E"
BLUE, ORANGE = "#1F5C8B", "#E07B39"
HARI = ["Minggu", "Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu"]
BULAN = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]
CUACA = {1: "Cerah", 2: "Berkabut / berawan", 3: "Hujan / salju ringan", 4: "Hujan / salju lebat"}
MUSIM = {1: "Dingin (1)", 2: "Semi (2)", 3: "Panas (3)", 4: "Gugur (4)"}

# ---------------------------------------------------------------- STYLE
st.markdown(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;700;800&display=swap');
    [data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"],
    [data-testid="collapsedControl"] {{display: none;}}
    header[data-testid="stHeader"] {{background: transparent;}}
    .stApp {{background: #F4F7FA;}}
    .block-container {{padding-top: 1.2rem; max-width: 1180px;}}
    h1,h2,h3,h4, .stMarkdown p, label, .hero, .kpi, .insight {{
        font-family: 'Plus Jakarta Sans', sans-serif;
    }}
    .topbar {{display:flex; align-items:center; justify-content:space-between; background:white;
        border-radius:16px; padding:10px 18px; margin-bottom:14px; box-shadow:0 2px 10px rgba(11,31,51,.06);}}
    .brand {{display:flex; align-items:center; gap:12px; font-family:'Plus Jakarta Sans',sans-serif;}}
    .logo {{width:38px; height:38px; border-radius:11px; background:linear-gradient(135deg,{TEAL},#0E6B66);
        display:flex; align-items:center; justify-content:center;}}
    .brand b {{color:{NAVY}; font-size:1rem; display:block; line-height:1.15;}}
    .brand small {{color:{SLATE}; font-size:.75rem;}}
    .pills span {{display:inline-block; border:1px solid #E1E8EF; background:#F8FAFC; color:{NAVY};
        border-radius:999px; padding:5px 13px; font-size:.78rem; margin-left:8px;
        font-family:'Plus Jakarta Sans',sans-serif;}}
    .pills i {{display:inline-block; width:8px; height:8px; border-radius:50%; background:#22C55E; margin-right:7px;}}
    .hero {{background: linear-gradient(120deg, {NAVY} 0%, #0F3D4C 60%, #0E6B66 100%);
        background-image: radial-gradient(rgba(255,255,255,.07) 1px, transparent 1px),
                          linear-gradient(120deg, {NAVY} 0%, #0F3D4C 60%, #0E6B66 100%);
        background-size: 18px 18px, 100% 100%;
        border-radius: 22px; padding: 30px 36px 26px; color: white; margin-bottom: 16px;}}
    .hero h1 {{color: white; font-size: 2rem; font-weight: 800; margin: 0 0 6px 0; padding: 0;}}
    .hero p {{color: #B6CBD6; font-size: 1rem; margin: 0 0 22px 0; max-width: 720px;}}
    .strip {{display:flex; flex-wrap:wrap; gap:0; border-top:1px solid rgba(255,255,255,.16); padding-top:16px;}}
    .strip div {{flex:1; min-width:150px; padding-right:16px;}}
    .strip div + div {{padding-left:20px; border-left:1px solid rgba(255,255,255,.16);}}
    .strip small {{display:block; color:#9FBCC9; font-size:.74rem; letter-spacing:.04em; text-transform:uppercase;}}
    .strip b {{font-size:1.45rem; font-weight:800;}}
    .kpi {{background: white; border-radius: 16px; padding: 18px 20px;
        box-shadow: 0 2px 10px rgba(11,31,51,.06); border-top: 4px solid var(--c);}}
    .kpi .l {{color: {SLATE}; font-size: .82rem; font-weight: 500;}}
    .kpi .v {{color: {NAVY}; font-size: 1.85rem; font-weight: 800; line-height: 1.25;}}
    .kpi .s {{color: {SLATE}; font-size: .78rem;}}
    .insight {{background: white; border-radius: 16px; padding: 14px 20px 16px; height: 100%;
        box-shadow: 0 2px 10px rgba(11,31,51,.06); color: {NAVY}; border-left: 5px solid {TEAL};}}
    .insight .tag {{font-size:.68rem; font-weight:800; letter-spacing:.08em; color:{SLATE}; margin-bottom:4px;}}
    .insight b {{color: #0E6B66;}}
    .sec {{display:flex; align-items:center; gap:10px; margin: 20px 0 10px;
        font-family:'Plus Jakarta Sans',sans-serif;}}
    .sec span {{width:5px; height:30px; border-radius:4px; background:{AMBER};}}
    .sec b {{color:{NAVY}; font-size:1.08rem; display:block; line-height:1.2;}}
    .sec small {{color:{SLATE}; font-size:.8rem;}}
    .badge {{display:inline-block; padding: 6px 16px; border-radius: 999px; font-weight: 800;
        font-family: 'Plus Jakarta Sans', sans-serif; color: white; margin-bottom: 6px;}}
    .foot {{text-align:center; color:{SLATE}; font-size:.78rem; margin-top:28px;
        font-family:'Plus Jakarta Sans',sans-serif;}}

    /* ---- tab utama ---- */
    [data-baseweb="tab-list"] {{gap: 6px; background: white; padding: 6px; border-radius: 16px;
        box-shadow: 0 2px 10px rgba(11,31,51,.06); flex-wrap: wrap;}}
    button[data-baseweb="tab"] {{height: 42px; border-radius: 12px; padding: 0 22px; background: transparent;}}
    button[data-baseweb="tab"] p {{font-weight: 700; color: {NAVY}; font-family: 'Plus Jakarta Sans', sans-serif;}}
    button[data-baseweb="tab"]:hover {{background: #EEF3F7;}}
    button[data-baseweb="tab"][aria-selected="true"] {{background: linear-gradient(120deg, {NAVY}, #0E6B66);}}
    button[data-baseweb="tab"][aria-selected="true"] p {{color: white;}}
    [data-baseweb="tab-highlight"], [data-baseweb="tab-border"] {{display: none !important;}}
    /* ---- sub-tab (di dalam panel): gaya chip ---- */
    [data-baseweb="tab-panel"] [data-baseweb="tab-list"] {{background: transparent; box-shadow: none; padding: 0;}}
    [data-baseweb="tab-panel"] button[data-baseweb="tab"] {{height: 38px; padding: 0 18px; background: white;
        border: 1px solid #DDE5ED; border-radius: 999px;}}
    [data-baseweb="tab-panel"] button[data-baseweb="tab"][aria-selected="true"] {{
        background: #0E6B66; border-color: #0E6B66;}}
    /* ---- sudut membulat untuk komponen lain ---- */
    div[data-baseweb="select"] > div, div[data-baseweb="input"], div[data-baseweb="base-input"] {{
        border-radius: 12px !important;}}
    div[data-testid="stPlotlyChart"] {{background: white; border-radius: 16px; padding: 10px 12px;
        box-shadow: 0 2px 10px rgba(11,31,51,.06);}}
    div[data-testid="stDataFrame"] {{border-radius: 14px; overflow: hidden;}}
    div[data-testid="stAlert"] {{border-radius: 14px;}}
    div[data-testid="stExpander"] {{border-radius: 14px; background: white; overflow: hidden;}}
    div[data-testid="stVerticalBlockBorderWrapper"] {{background: white; border-radius: 16px;}}
    </style>
    """,
    unsafe_allow_html=True,
)


def kpi(col, label, value, sub="", color=TEAL):
    col.markdown(f'<div class="kpi" style="--c:{color}"><div class="l">{label}</div>'
                 f'<div class="v">{value}</div><div class="s">{sub}</div></div>',
                 unsafe_allow_html=True)


def insight(col, text, tag="INSIGHT"):
    col.markdown(f'<div class="insight"><div class="tag">{tag}</div>{text}</div>', unsafe_allow_html=True)


def section(title, sub=""):
    st.markdown(f'<div class="sec"><span></span><div><b>{title}</b><small>{sub}</small></div></div>',
                unsafe_allow_html=True)


def style(fig, h=380):
    fig.update_layout(
        height=h, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Plus Jakarta Sans, sans-serif", color=NAVY),
        margin=dict(l=10, r=10, t=50, b=10),
        legend=dict(orientation="h", y=1.12, x=0, title=None),
        hoverlabel=dict(bgcolor=NAVY, font_color="white"),
        colorway=[TEAL, AMBER, NAVY, ROSE])
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="#E5EAF0")
    return fig


def ranges(hours):
    out, hs, i = [], sorted(hours), 0
    while i < len(hs):
        j = i
        while j + 1 < len(hs) and hs[j + 1] == hs[j] + 1:
            j += 1
        out.append(f"{hs[i]:02d}" if i == j else f"{hs[i]:02d}-{hs[j]:02d}")
        i = j + 1
    return ", ".join(out) if out else "-"


# ---------------------------------------------------------------- DATA & MODEL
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
pipe, features = bundle["model"], bundle["features"]
lo, hi = bundle["lo"], bundle["hi"]          # kuartil 1 & 3 data latih kronologis (notebook 5.2)


def tier(v):
    v = np.asarray(v, dtype=float)
    return np.where(v <= lo, "Rendah", np.where(v >= hi, "Tinggi", "Sedang"))


def evaluate(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    e = y - p
    return {"RMSE": float(np.sqrt((e ** 2).mean())), "MAE": float(np.abs(e).mean()),
            "R2": float(1 - (e ** 2).sum() / ((y - y.mean()) ** 2).sum()),
            "WAPE": float(np.abs(e).sum() / y.sum() * 100)}


@st.cache_data
def chrono_test():
    """Pembagian kronologis 80:20 seperti di notebook (Fase 3.2)."""
    d = df.sort_values("instant").reset_index(drop=True)
    cut = int(len(d) * 0.80)
    t = d.iloc[cut:].copy()
    t["prediksi"] = pipe.predict(t[features])
    t["abs_err"] = (t["cnt"] - t["prediksi"]).abs()
    t["ts"] = t["dteday"] + pd.to_timedelta(t["hr"], unit="h")
    return t


# ---------------------------------------------------------------- HERO
_tc = chrono_test()
_m = evaluate(_tc["cnt"], _tc["prediksi"])
_acc = (tier(_tc["cnt"]) == tier(_tc["prediksi"])).mean() * 100
st.markdown(
    f"""
    <div class="topbar">
      <div class="brand">
        <div class="logo"><svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="white"
          stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="5.5" cy="17" r="3.5"/>
          <circle cx="18.5" cy="17" r="3.5"/><path d="M5.5 17l4-8h5l4 8M9.5 9L12 17M14.5 9l-1-3h-2"/></svg></div>
        <div><b>Bike Sharing Analytics</b><small>Proyek Akhir Pengantar Data Science</small></div>
      </div>
      <div class="pills"><span><i></i>Model aktif</span><span>Decision Tree</span><span>Data 2011–2012</span></div>
    </div>
    <div class="hero">
      <h1>Dashboard Prakiraan Permintaan Penyewaan Sepeda</h1>
      <p>Pantau pola permintaan, ukur akurasi model, dan simulasikan kondisi operasional per jam.</p>
      <div class="strip">
        <div><small>Total penyewaan</small><b>{df['cnt'].sum():,}</b></div>
        <div><small>Rata-rata per jam</small><b>{df['cnt'].mean():.1f}</b></div>
        <div><small>R² (data uji)</small><b>{_m['R2']:.3f}</b></div>
        <div><small>Akurasi tingkat</small><b>{_acc:.1f}%</b></div>
      </div>
    </div>
    """, unsafe_allow_html=True)

tab_ov, tab_ev, tab_pr = st.tabs(["Overview & EDA", "Evaluasi Model", "Prediksi"])

# ================================================================ OVERVIEW
with tab_ov:
    with st.container(border=True):
        f1, f2 = st.columns(2)
        tahun = f1.multiselect("Tahun", [2011, 2012], default=[2011, 2012])
        cuaca_pilih = f2.multiselect("Kondisi cuaca", list(CUACA.values()), default=list(CUACA.values()))
    f = df[df["Tahun"].isin(tahun) & df["Cuaca"].isin(cuaca_pilih)]
    if f.empty:
        st.warning("Tidak ada data untuk filter ini.")
        st.stop()

    section("Ringkasan", "Berdasarkan filter yang dipilih")
    jam_puncak = int(f.groupby("hr")["cnt"].mean().idxmax())
    hari_puncak = f.groupby("Hari")["cnt"].mean().idxmax()
    k = st.columns(4)
    kpi(k[0], "Jumlah data", f"{len(f):,}", "jam teramati", TEAL)
    kpi(k[1], "Total penyewaan", f"{f['cnt'].sum():,}", "sepeda", AMBER)
    kpi(k[2], "Rata-rata per jam", f"{f['cnt'].mean():.1f}", "sepeda / jam", NAVY)
    kpi(k[3], "Jam tersibuk", f"{jam_puncak:02d}:00", f"hari tersibuk: {hari_puncak}", ROSE)

    # insight dari seluruh data (sama seperti Fase 2 notebook)
    ym = df.groupby("yr")["cnt"].mean()
    wd, off = df[df.workingday == 1], df[df.workingday == 0]
    pw, po = wd.groupby("hr")["cnt"].mean(), off.groupby("hr")["cnt"].mean()
    win = wd["hr"].isin([7, 8, 9, 16, 17, 18, 19])
    share = wd.loc[win, "cnt"].sum() / wd["cnt"].sum() * 100
    st.write("")
    i = st.columns(3)
    insight(i[0], tag="TREN", text=f"Rata-rata per jam naik dari <b>{ym[0]:.0f}</b> (2011) ke <b>{ym[1]:.0f}</b> (2012), "
                  f"yaitu <b>+{(ym[1] / ym[0] - 1) * 100:.0f}%</b>.")
    insight(i[1], tag="POLA HARIAN", text=f"Hari kerja puncaknya jam <b>{int(pw.idxmax()):02d}:00</b> ({pw.max():.0f}) dan "
                  f"<b>08:00</b> ({pw[8]:.0f}); akhir pekan puncaknya jam <b>{int(po.idxmax()):02d}:00</b> ({po.max():.0f}).")
    insight(i[2], tag="JAM SIBUK", text=f"Di hari kerja, jam 07–09 & 16–19 menyumbang <b>{share:.1f}%</b> penyewaan "
                  f"dari hanya <b>{win.mean() * 100:.1f}%</b> jam.")

    section("Eksplorasi data", "Klik tab untuk berpindah sudut pandang")
    t1, t2, t3, t4, t5, t6, t7 = st.tabs(["Pola per jam", "Heatmap", "Tren bulanan", "Musim & cuaca",
                                          "Suhu & kelembapan", "Distribusi & korelasi", "Animasi per jam"])

    with t1:
        jenis = st.radio("Bandingkan", ["Hari kerja vs akhir pekan / libur", "Casual vs registered"], horizontal=True)
        if jenis.startswith("Hari kerja"):
            g = f.assign(Tipe=f["workingday"].map({1: "Hari kerja", 0: "Akhir pekan / libur"})) \
                 .groupby(["hr", "Tipe"])["cnt"].mean().reset_index()
        else:
            g = f.groupby("hr")[["casual", "registered"]].mean().reset_index() \
                 .melt("hr", var_name="Tipe", value_name="cnt")
        fig = px.line(g, x="hr", y="cnt", color="Tipe", markers=True, color_discrete_sequence=[BLUE, ORANGE])
        fig.update_traces(line_width=3)
        fig.update_layout(xaxis_title="Jam (0–23)", yaxis_title="Rata-rata penyewaan per jam", hovermode="x unified")
        st.plotly_chart(style(fig))
        st.caption("Hari kerja punya dua puncak (berangkat & pulang kerja); akhir pekan puncaknya di siang hari.")

    with t2:
        pv = f.pivot_table(index="Hari", columns="hr", values="cnt", aggfunc="mean").reindex(HARI)
        fig = px.imshow(pv, aspect="auto", color_continuous_scale="YlOrBr",
                        labels=dict(x="Jam", y="Hari", color="Rata-rata"))
        st.plotly_chart(style(fig, 360))

    with t3:
        mode = st.radio("Tampilan", ["Rata-rata per jam menurut tahun", "Total penyewaan"], horizontal=True)
        agg = "mean" if mode.startswith("Rata") else "sum"
        m = f.groupby(["Tahun", "mnth"])["cnt"].agg(agg).reset_index()
        m["Bulan"] = m["mnth"].map(lambda x: BULAN[x - 1])
        m["Tahun"] = m["Tahun"].astype(str)
        fig = px.line(m, x="Bulan", y="cnt", color="Tahun", markers=True, category_orders={"Bulan": BULAN},
                      color_discrete_sequence=[SLATE, ORANGE])
        fig.update_traces(line_width=3)
        fig.update_layout(yaxis_title="Rata-rata per jam" if agg == "mean" else "Total penyewaan", hovermode="x unified")
        st.plotly_chart(style(fig))

    with t4:
        a, b = st.columns(2)
        s = f.groupby("season")["cnt"].mean().rename(index=MUSIM).reset_index()
        fig = px.bar(s, x="season", y="cnt", text_auto=".0f", color_discrete_sequence=[BLUE])
        fig.update_layout(title="Rata-rata penyewaan menurut musim", xaxis_title=None, yaxis_title="Rata-rata per jam")
        a.plotly_chart(style(fig))
        w = f.groupby("Cuaca").agg(rata=("cnt", "mean"), n=("cnt", "size")).reset_index()
        fig = px.bar(w, x="Cuaca", y="rata", text="n", hover_data={"n": True}, color_discrete_sequence=[BLUE])
        fig.update_traces(texttemplate="n=%{text:,}", textposition="outside")
        fig.update_layout(title="Rata-rata penyewaan menurut cuaca", xaxis_title=None, yaxis_title="Rata-rata per jam")
        b.plotly_chart(style(fig))
        st.caption("Pemetaan musim mengikuti bulan yang muncul pada tiap kode di data (lihat notebook, Fase 2.1). "
                   "Cuaca 4 hanya 3 baris sehingga kurang representatif.")

    with t5:
        a, b = st.columns(2)
        lab = ["0–0,2", "0,2–0,4", "0,4–0,6", "0,6–0,8", "0,8–1,0"]
        tb = f.assign(bin=pd.cut(f["temp"], [0, .2, .4, .6, .8, 1], include_lowest=True, labels=lab)) \
              .groupby("bin", observed=True)["cnt"].mean().reset_index()
        fig = px.bar(tb, x="bin", y="cnt", text_auto=".0f", color_discrete_sequence=[ORANGE])
        fig.update_layout(title="Menurut suhu (ternormalisasi; ×41 = °C)", xaxis_title="temp", yaxis_title="Rata-rata per jam")
        a.plotly_chart(style(fig))
        hb = f.assign(bin=pd.cut(f["hum"], [-.001, .2, .4, .6, .8, 1], labels=lab)) \
              .groupby("bin", observed=True)["cnt"].mean().reset_index()
        fig = px.bar(hb, x="bin", y="cnt", text_auto=".0f", color_discrete_sequence=[BLUE])
        fig.update_layout(title="Menurut kelembapan (ternormalisasi)", xaxis_title="hum", yaxis_title="Rata-rata per jam")
        b.plotly_chart(style(fig))
        st.caption("Semakin hangat, penyewaan semakin tinggi; semakin lembap, semakin rendah.")

    with t6:
        a, b = st.columns(2)
        fig = px.histogram(f, x="cnt", nbins=50, color_discrete_sequence=[BLUE])
        fig.add_vline(x=f["cnt"].mean(), line_color=ORANGE, line_width=3,
                      annotation_text=f"Rata-rata {f['cnt'].mean():.1f}")
        fig.add_vline(x=f["cnt"].median(), line_color="#2E8B6A", line_dash="dash",
                      annotation_text=f"Median {f['cnt'].median():.0f}", annotation_position="bottom right")
        fig.update_layout(title="Distribusi penyewaan per jam (cnt)", xaxis_title="Penyewaan per jam", yaxis_title="Jumlah jam")
        a.plotly_chart(style(fig))
        cols = ["season", "yr", "mnth", "hr", "holiday", "weekday", "workingday", "weathersit",
                "temp", "atemp", "hum", "windspeed", "cnt"]
        cm = f[cols].corr()
        fig = px.imshow(cm, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1, aspect="auto")
        fig.update_layout(title="Matriks korelasi")
        b.plotly_chart(style(fig, 440))

    with t7:
        st.caption("Tekan tombol putar untuk melihat permintaan berubah jam demi jam sepanjang hari.")
        a_df = f.groupby(["hr", "Hari"])["cnt"].mean().reset_index()
        fig = px.bar(a_df, x="Hari", y="cnt", animation_frame="hr", category_orders={"Hari": HARI},
                     range_y=[0, a_df["cnt"].max() * 1.1], color_discrete_sequence=[TEAL])
        fig.update_layout(yaxis_title="Rata-rata penyewaan", xaxis_title=None)
        st.plotly_chart(style(fig, 420))

    with st.expander("Lihat data mentah"):
        st.dataframe(f.drop(columns=["Tahun", "Hari", "Cuaca"]).head(200))

# ================================================================ EVALUASI
with tab_ev:
    tc = chrono_test()
    live = evaluate(tc["cnt"], tc["prediksi"])
    st.caption(f"Model Decision Tree hasil tuning (max_depth=16, min_samples_split=10), diuji pada 20% periode terakhir "
               f"({tc['dteday'].min():%d %b %Y} – {tc['dteday'].max():%d %b %Y}, {len(tc):,} jam). "
               f"Angka dihitung langsung dari model.")
    section("Kinerja model", "Metrik pada data uji kronologis")
    m = st.columns(4)
    kpi(m[0], "RMSE", f"{live['RMSE']:.3f}", "rata-rata selisih kuadrat", TEAL)
    kpi(m[1], "MAE", f"{live['MAE']:.3f}", "rata-rata selisih absolut", AMBER)
    kpi(m[2], "R²", f"{live['R2']:.3f}", "variasi yang dijelaskan", NAVY)
    kpi(m[3], "WAPE", f"{live['WAPE']:.3f}%", "persentase error terboboti", ROSE)

    st.write("")
    e1, e2, e3, e4 = st.tabs(["Perbandingan model", "Aktual vs prediksi", "Analisis kesalahan", "Tingkat permintaan & fitur"])

    with e1:
        skema = st.radio("Skema pengujian", ["Kronologis (model yang dipakai dashboard)", "Acak 80:20"], horizontal=True)
        names = ["Baseline rata-rata", "Baseline per jam & jenis hari", "Decision Tree default", "Decision Tree tuning"]
        if skema.startswith("Kronologis"):
            vals = {"RMSE": [232.608, 144.917, 97.135, 91.723], "MAE": [174.985, 101.550, 59.744, 57.609],
                    "R²": [-0.113, 0.568, 0.806, 0.827], "WAPE (%)": [70.344, 40.823, 24.017, 23.159]}
        else:
            vals = {"RMSE": [178.035, 109.036, 59.720, 51.204], "MAE": [140.080, 72.024, 34.157, 30.375],
                    "R²": [-0.001, 0.625, 0.887, 0.917], "WAPE (%)": [75.716, 38.931, 18.462, 16.419]}
        met = st.radio("Metrik", list(vals.keys()), horizontal=True)
        fig = px.bar(x=names, y=vals[met], text=[f"{v:.3f}" for v in vals[met]])
        fig.update_traces(marker_color=[SLATE, SLATE, BLUE, ORANGE], textposition="outside")
        fig.update_layout(title=f"{met} pada data uji", xaxis_title=None, yaxis_title=met)
        st.plotly_chart(style(fig))
        st.dataframe(pd.DataFrame(vals, index=names).round(3))
        st.caption("Angka perbandingan dikutip dari hasil eksekusi notebook (Fase 4).")
        with st.expander("Kurva validasi: kedalaman pohon vs RMSE (5-fold CV, pembagian acak)"):
            cv = pd.DataFrame({"max_depth": ["4", "6", "8", "10", "12", "16", "Tanpa batas"],
                               "Validasi (CV)": [119.72, 102.17, 74.19, 59.88, 55.47, 54.69, 54.78],
                               "Data latih": [119.26, 101.16, 71.34, 50.51, 40.14, 40.16, 39.74]})
            fig = px.line(cv.melt("max_depth", var_name="Jenis", value_name="RMSE"), x="max_depth", y="RMSE",
                          color="Jenis", markers=True, color_discrete_sequence=[ORANGE, SLATE])
            st.plotly_chart(style(fig, 330))

    with e2:
        a, b = st.columns([1.1, 1])
        rng = a.date_input("Rentang tanggal (data uji)", value=(date(2012, 9, 10), date(2012, 9, 16)),
                           min_value=tc["dteday"].min().date(), max_value=tc["dteday"].max().date())
        if len(rng) != 2:
            st.info("Pilih tanggal awal dan akhir.")
        else:
            w = tc[(tc["dteday"] >= pd.Timestamp(rng[0])) & (tc["dteday"] <= pd.Timestamp(rng[1]))]
            fig = go.Figure()
            fig.add_scatter(x=w["ts"], y=w["cnt"], name="Aktual", line=dict(color=BLUE, width=2))
            fig.add_scatter(x=w["ts"], y=w["prediksi"], name="Prediksi", line=dict(color=ORANGE, width=2))
            fig.update_layout(title=f"Aktual vs prediksi · MAE rentang ini {w['abs_err'].mean():.1f}",
                              yaxis_title="Penyewaan per jam", hovermode="x unified")
            st.plotly_chart(style(fig, 360))
        s = tc.sample(min(3000, len(tc)), random_state=1)
        fig = px.scatter(s, x="cnt", y="prediksi", opacity=.4, color_discrete_sequence=[BLUE])
        mx = float(max(s["cnt"].max(), s["prediksi"].max()))
        fig.add_shape(type="line", x0=0, y0=0, x1=mx, y1=mx, line=dict(color=ORANGE, width=2))
        fig.update_layout(title="Aktual vs prediksi (garis oranye = prediksi sempurna)",
                          xaxis_title="Aktual", yaxis_title="Prediksi")
        st.plotly_chart(style(fig, 380))

    with e3:
        a, b = st.columns(2)
        res = tc["cnt"] - tc["prediksi"]
        fig = px.histogram(res, nbins=60, color_discrete_sequence=[BLUE])
        fig.add_vline(x=0, line_color=ORANGE, line_width=3)
        fig.update_layout(title="Distribusi residual (aktual − prediksi)", xaxis_title="Residual",
                          yaxis_title="Jumlah jam", showlegend=False)
        a.plotly_chart(style(fig))
        mae_hr = tc.groupby("hr")["abs_err"].mean()
        act_hr = tc.groupby("hr")["cnt"].mean()
        fig = go.Figure()
        fig.add_bar(x=mae_hr.index, y=mae_hr.values, name="MAE model", marker_color=ORANGE)
        fig.add_scatter(x=act_hr.index, y=act_hr.values, name="Rata-rata aktual", line=dict(color=BLUE))
        fig.update_layout(title="Kesalahan (MAE) menurut jam", xaxis_title="Jam")
        b.plotly_chart(style(fig))
        mm = tc.groupby(tc["dteday"].dt.to_period("M"))["abs_err"].mean()
        fig = px.bar(x=[str(p) for p in mm.index], y=mm.values, text_auto=".1f", color_discrete_sequence=[BLUE])
        fig.update_layout(title="MAE per bulan (data uji kronologis)", xaxis_title=None, yaxis_title="MAE")
        st.plotly_chart(style(fig, 320))
        bias = float(res.mean())
        st.info(f"Rata-rata (aktual − prediksi) = **{bias:.2f}**: model cenderung **menaksir terlalu rendah** karena "
                f"periode uji (rata-rata {tc['cnt'].mean():.0f}) lebih ramai daripada periode latih. "
                f"Kesalahan terbesar ada di jam sibuk (17, 18, 19, 08).")

    with e4:
        a, b = st.columns(2)
        act, prd = tier(tc["cnt"]), tier(tc["prediksi"])
        order = ["Rendah", "Sedang", "Tinggi"]
        cm = pd.crosstab(pd.Series(act, name="Aktual"), pd.Series(prd, name="Prediksi")) \
               .reindex(index=order, columns=order, fill_value=0)
        fig = px.imshow(cm, text_auto="d", color_continuous_scale="Blues", aspect="auto")
        fig.update_layout(title="Tingkat permintaan: aktual vs prediksi", coloraxis_showscale=False)
        a.plotly_chart(style(fig, 380))
        tinggi = (act == "Tinggi")
        acc = (act == prd).mean() * 100
        det = ((prd == "Tinggi") & tinggi).sum() / max(tinggi.sum(), 1) * 100
        ben = ((prd == "Tinggi") & tinggi).sum() / max((prd == "Tinggi").sum(), 1) * 100
        with b:
            insight(st, tag="AKURASI", text=f"Akurasi tingkat permintaan: <b>{acc:.1f}%</b>")
            st.write("")
            insight(st, tag="DETEKSI JAM TINGGI", text=f"Jam <b>Tinggi</b> yang berhasil terdeteksi: <b>{det:.1f}%</b>; "
                        f"prediksi Tinggi yang benar: <b>{ben:.1f}%</b>.")
            st.write("")
            insight(st, tag="AMBANG", text=f"Batas tingkat (kuartil data latih): ≤ <b>{lo:.0f}</b> Rendah, ≥ <b>{hi:.0f}</b> Tinggi.")
        tree = pipe.named_steps["model"]
        nm = [n.split("__")[1] for n in pipe.named_steps["preprocessing"].get_feature_names_out()]
        imp = pd.Series(tree.feature_importances_, index=nm)
        cats = ["season", "weekday", "weathersit"]
        imp = imp.groupby(lambda n: next((c for c in cats if n.startswith(c + "_")), n)).sum().sort_values()
        fig = px.bar(x=imp.values, y=imp.index, orientation="h", text=[f"{v * 100:.1f}%" for v in imp.values],
                     color_discrete_sequence=[BLUE])
        fig.update_layout(title="Tingkat kepentingan fitur (model dashboard)", xaxis_title="Feature importance",
                          yaxis_title=None)
        st.plotly_chart(style(fig, 420))

# ================================================================ PREDIKSI
with tab_pr:
    p1, p2 = st.tabs(["Skenario bebas", "Simulasi satu hari (data uji)"])
    musim_bulan = df.groupby("mnth")["season"].agg(lambda s: s.mode()[0]).to_dict()

    with p1:
        col_in, col_out = st.columns([1, 1.25], gap="large")
        with col_in:
            with st.container(border=True):
                st.subheader("Atur kondisi")
                tgl = st.date_input("Tanggal", value=date(2012, 9, 12))
                tahun_data = st.radio("Pola tahun yang dipakai model", [2011, 2012], index=1, horizontal=True,
                                      help="Model dilatih pada data 2011 – Agu 2012, jadi 2012 lebih mewakili kondisi terbaru.")
                jam = st.slider("Jam", 0, 23, 8)
                cuaca = st.selectbox("Cuaca", list(CUACA.keys()), format_func=lambda k: CUACA[k])
                suhu_c = st.slider("Suhu (°C)", 0, 41, 25)
                hum = st.slider("Kelembapan (%)", 0, 100, 60)
                angin = st.slider("Kecepatan angin (km/jam)", 0, 67, 10)
                libur = st.checkbox("Hari libur nasional")

        wd_ = (tgl.weekday() + 1) % 7
        workingday = int(wd_ in range(1, 6) and not libur)

        def baris(h):
            return {"season": musim_bulan[tgl.month], "weekday": wd_, "weathersit": cuaca,
                    "holiday": int(libur), "workingday": workingday,
                    "yr": int(tahun_data == 2012), "mnth": tgl.month, "hr": h,
                    "temp": suhu_c / 41, "hum": hum / 100, "windspeed": angin / 67}

        pred = float(pipe.predict(pd.DataFrame([baris(jam)])[features])[0])
        level = str(tier(pred))
        warna, saran = {
            "Rendah": (SLATE, "Waktu yang pas untuk perawatan dan servis sepeda."),
            "Sedang": (TEAL, "Operasional normal; pantau stasiun yang mulai kosong."),
            "Tinggi": (ROSE, "Siapkan stok sepeda ekstra dan redistribusi ke stasiun ramai."),
        }[level]

        with col_out:
            st.markdown(f'<span class="badge" style="background:{warna}">Permintaan {level}</span>',
                        unsafe_allow_html=True)
            g = go.Figure(go.Indicator(
                mode="gauge+number", value=round(pred), number={"suffix": " sepeda"},
                gauge={"axis": {"range": [0, 900]}, "bar": {"color": warna},
                       "steps": [{"range": [0, lo], "color": "#E2E8F0"},
                                 {"range": [lo, hi], "color": "#CFF5F0"},
                                 {"range": [hi, 900], "color": "#FDE7B0"}]}))
            st.plotly_chart(style(g, 270))
            insight(st, f"{saran}", tag="SARAN OPERASIONAL")
            harian = pd.DataFrame([baris(h) for h in range(24)])
            harian["Prediksi"] = pipe.predict(harian[features])
            fig = px.area(harian, x="hr", y="Prediksi")
            fig.add_vline(x=jam, line_dash="dash", line_color=AMBER)
            fig.update_layout(title="Prediksi sepanjang hari (kondisi sama)", xaxis_title="Jam", yaxis_title="Penyewaan")
            st.plotly_chart(style(fig, 280))

        hist = df[df.hr == jam]["cnt"].mean()
        st.info(f"{HARI[wd_]}, {tgl:%d %b %Y} pukul {jam:02d}:00 · cuaca {CUACA[cuaca].lower()} → perkiraan "
                f"**{pred:.0f} penyewaan** (rata-rata historis jam ini: {hist:.0f}).")

    with p2:
        tc = chrono_test()
        st.caption("Memakai data uji kronologis (7 Agu – 31 Des 2012): model belum pernah melihat hari-hari ini saat dilatih.")
        hari = st.date_input("Pilih hari", value=date(2012, 9, 12),
                             min_value=tc["dteday"].min().date(), max_value=tc["dteday"].max().date(), key="simhari")
        dd = tc[tc["dteday"] == pd.Timestamp(hari)].sort_values("hr")
        if dd.empty:
            st.warning("Tidak ada data untuk tanggal ini.")
        else:
            ta, tp = tier(dd["cnt"]), tier(dd["prediksi"])
            match = (ta == tp).mean() * 100
            c = st.columns(4)
            kpi(c[0], "Hari", HARI[int(dd["weekday"].iloc[0])], f"{hari:%d %b %Y}", NAVY)
            kpi(c[1], "Kesesuaian tingkat", f"{match:.0f}%", "aktual vs prediksi per jam", TEAL)
            kpi(c[2], "MAE hari ini", f"{dd['abs_err'].mean():.1f}", "penyewaan per jam", AMBER)
            kpi(c[3], "Total aktual / prediksi", f"{dd['cnt'].sum():,.0f} / {dd['prediksi'].sum():,.0f}", "sepeda", ROSE)
            fig = go.Figure()
            fig.add_hrect(y0=hi, y1=max(dd["cnt"].max(), dd["prediksi"].max()) * 1.15 + 1,
                          fillcolor="#FDE7B0", opacity=.45, line_width=0, annotation_text="Tinggi")
            fig.add_hrect(y0=0, y1=lo, fillcolor="#E2E8F0", opacity=.6, line_width=0, annotation_text="Rendah")
            fig.add_scatter(x=dd["hr"], y=dd["cnt"], name="Aktual", line=dict(color=BLUE, width=3), mode="lines+markers")
            fig.add_scatter(x=dd["hr"], y=dd["prediksi"], name="Prediksi", line=dict(color=ORANGE, width=3, dash="dot"),
                            mode="lines+markers")
            fig.update_layout(title="Aktual vs prediksi per jam", xaxis_title="Jam", yaxis_title="Penyewaan",
                              hovermode="x unified")
            st.plotly_chart(style(fig, 400))
            st.info(f"Jam diprediksi **Tinggi**: {ranges(dd.loc[tp == 'Tinggi', 'hr'])} · "
                    f"jam aktual **Tinggi**: {ranges(dd.loc[ta == 'Tinggi', 'hr'])}.")

st.markdown('<div class="foot">Sumber data: Bike Sharing Dataset (UCI) · Dibangun dengan Streamlit, scikit-learn, dan Plotly</div>',
            unsafe_allow_html=True)
