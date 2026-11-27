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
    .hero {{
        background: linear-gradient(120deg, {NAVY} 0%, #0F3D4C 60%, #0E6B66 100%);
        border-radius: 22px; padding: 34px 40px; color: white; margin-bottom: 18px;
        position: relative; overflow: hidden;
    }}
    .hero:after {{content: "🚲"; position: absolute; right: 36px; top: 10px; font-size: 120px; opacity: .13;}}
    .hero h1 {{color: white; font-size: 2.3rem; font-weight: 800; margin: 0 0 6px 0; padding: 0;}}
    .hero p {{color: #B6CBD6; font-size: 1.02rem; margin: 0; max-width: 700px;}}
    .chips {{margin-top: 16px;}}
    .chip {{display:inline-block; background: rgba(255,255,255,.12); color:#E6FFFB;
        border-radius: 999px; padding: 5px 14px; font-size: .82rem; margin-right: 8px;}}
    .kpi {{background: white; border-radius: 16px; padding: 18px 20px;
        box-shadow: 0 2px 10px rgba(11,31,51,.06); border-top: 4px solid var(--c);}}
    .kpi .l {{color: {SLATE}; font-size: .82rem; font-weight: 500;}}
    .kpi .v {{color: {NAVY}; font-size: 1.85rem; font-weight: 800; line-height: 1.25;}}
    .kpi .s {{color: {SLATE}; font-size: .78rem;}}
    .insight {{background: white; border-radius: 16px; padding: 16px 20px; height: 100%;
        box-shadow: 0 2px 10px rgba(11,31,51,.06); color: {NAVY};}}
    .insight b {{color: #0E6B66;}}
    .badge {{display:inline-block; padding: 6px 16px; border-radius: 999px; font-weight: 800;
        font-family: 'Plus Jakarta Sans', sans-serif; color: white;}}
    .stTabs [data-baseweb="tab-list"] {{gap: 6px; background: white; padding: 6px; border-radius: 14px;
        box-shadow: 0 2px 10px rgba(11,31,51,.06); flex-wrap: wrap;}}
    .stTabs [data-baseweb="tab"] {{height: 42px; border-radius: 10px; padding: 0 18px; font-weight: 700;}}
    .stTabs [aria-selected="true"] {{background: {NAVY}; color: white !important;}}
    .stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] {{display: none;}}
    div[data-testid="stVerticalBlockBorderWrapper"] {{background: white; border-radius: 16px;}}
    </style>
    """,
    unsafe_allow_html=True,
)


def kpi(col, label, value, sub="", color=TEAL):
    col.markdown(f'<div class="kpi" style="--c:{color}"><div class="l">{label}</div>'
                 f'<div class="v">{value}</div><div class="s">{sub}</div></div>',
                 unsafe_allow_html=True)


def insight(col, text):
    col.markdown(f'<div class="insight">{text}</div>', unsafe_allow_html=True)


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
st.markdown(
    f"""
    <div class="hero">
      <h1>Dashboard Prakiraan Permintaan Penyewaan Sepeda</h1>
      <p>Prediksi jumlah penyewaan per jam berdasarkan faktor waktu dan kondisi cuaca
      dengan Decision Tree Regression, mengikuti alur CRISP-DM.</p>
      <div class="chips">
        <span class="chip">{len(df):,} data per jam</span>
        <span class="chip">2011 – 2012</span>
        <span class="chip">Uji kronologis 7 Agu – 31 Des 2012</span>
      </div>
    </div>
    """, unsafe_allow_html=True)

tab_ov, tab_ev, tab_pr = st.tabs(["📊  Overview & EDA", "🧠  Evaluasi Model", "🎯  Prediksi"])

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
    insight(i[0], f"📈 Rata-rata per jam naik dari <b>{ym[0]:.0f}</b> (2011) ke <b>{ym[1]:.0f}</b> (2012), "
                  f"yaitu <b>+{(ym[1] / ym[0] - 1) * 100:.0f}%</b>.")
    insight(i[1], f"🕗 Hari kerja puncaknya jam <b>{int(pw.idxmax()):02d}:00</b> ({pw.max():.0f}) dan "
                  f"<b>08:00</b> ({pw[8]:.0f}); akhir pekan puncaknya jam <b>{int(po.idxmax()):02d}:00</b> ({po.max():.0f}).")
    insight(i[2], f"⏱️ Di hari kerja, jam 07–09 & 16–19 menyumbang <b>{share:.1f}%</b> penyewaan "
                  f"dari hanya <b>{win.mean() * 100:.1f}%</b> jam.")

    st.write("")
    t1, t2, t3, t4, t5, t6, t7 = st.tabs(["Pola per jam", "Heatmap", "Tren bulanan", "Musim & cuaca",
                                          "Suhu & kelembapan", "Distribusi & korelasi", "▶ Animasi"])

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
        st.caption("Tekan ▶ untuk melihat permintaan berubah jam demi jam sepanjang hari.")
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
            insight(st, f"🎯 Akurasi tingkat permintaan: <b>{acc:.1f}%</b>")
            st.write("")
            insight(st, f"🔔 Jam <b>Tinggi</b> yang berhasil terdeteksi: <b>{det:.1f}%</b>; "
                        f"prediksi Tinggi yang benar: <b>{ben:.1f}%</b>.")
            st.write("")
            insight(st, f"📏 Batas tingkat (kuartil data latih): ≤ <b>{lo:.0f}</b> Rendah, ≥ <b>{hi:.0f}</b> Tinggi.")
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
    p1, p2 = st.tabs(["🎛️ Skenario bebas", "📅 Simulasi satu hari (data uji)"])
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
            insight(st, f"💡 <b>Saran operasional:</b> {saran}")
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
