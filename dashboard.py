"""
Dashboard lokal untuk hasil data mining logistik.
Jalankan dengan:  streamlit run dashboard.py
Lalu buka http://localhost:8501
"""
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

CSV = Path(__file__).parent / "hasil_prediksi_logistik.csv"
PROB = "probabilitas_terlambat_%"
WARNA_RISIKO = {"Risiko Rendah": "#2e9d5b", "Risiko Sedang": "#e0a100", "Risiko Tinggi": "#d64545"}
NAMA_BULAN = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]

st.set_page_config(page_title="Dashboard Prediksi Keterlambatan Logistik", layout="wide")


@st.cache_data
def muat_data(diubah: float) -> pd.DataFrame:
    # `diubah` = waktu file terakhir diubah, supaya CSV baru langsung terbaca setelah script dijalankan ulang
    return pd.read_csv(CSV)


@st.cache_resource
def evaluasi_model(df: pd.DataFrame):
    """Latih ulang dua model seperti di data_mining_logistik.py (baseline tanpa class_weight
    dan balanced) lalu ukur hasilnya pada 20% data uji yang sama."""
    df = df.dropna()
    y = df["is_delayed"]
    numerik = ["shipping_cost", "order_to_ship_days", "month_num", "quarter_num", "is_weekend", "is_holiday"]
    kategorikal = ["region_name", "category_name", "mode_name", "day_name"]
    X = pd.get_dummies(df[numerik + kategorikal], columns=kategorikal, drop_first=True)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    hasil = {}
    for nama, bobot in [("Baseline", None), ("Balanced", "balanced")]:
        model = RandomForestClassifier(n_estimators=100, class_weight=bobot, random_state=42)
        model.fit(X_train, y_train)
        p = model.predict(X_test)
        hasil[nama] = {
            "metrik": {
                "Akurasi": accuracy_score(y_test, p) * 100,
                "Precision (terlambat)": precision_score(y_test, p, zero_division=0) * 100,
                "Recall (terlambat)": recall_score(y_test, p) * 100,
                "F1 (terlambat)": f1_score(y_test, p) * 100,
            },
            "cm": confusion_matrix(y_test, p),
            "fitur": (
                pd.Series(model.feature_importances_, index=X.columns)
                .sort_values(ascending=False)
                .head(10)
                .rename_axis("fitur")
                .reset_index(name="skor")
            ),
        }
    tebak_tepat_waktu = (1 - y_test.mean()) * 100
    return hasil, tebak_tepat_waktu


if not CSV.exists():
    st.error(f"File {CSV.name} tidak ditemukan. Jalankan data_mining_logistik.py terlebih dahulu.")
    st.stop()

data = muat_data(CSV.stat().st_mtime)

# ---------------------------------------------------------------- Filter
st.sidebar.header("Filter")
pilih_region = st.sidebar.multiselect("Region", sorted(data["region_name"].unique()))
pilih_mode = st.sidebar.multiselect("Mode pengiriman", sorted(data["mode_name"].unique()))
pilih_kategori = st.sidebar.multiselect("Kategori produk", sorted(data["category_name"].unique()))
st.sidebar.caption("Kosongkan filter untuk melihat semua pesanan. Evaluasi model tidak ikut terfilter.")

df = data
if pilih_region:
    df = df[df["region_name"].isin(pilih_region)]
if pilih_mode:
    df = df[df["mode_name"].isin(pilih_mode)]
if pilih_kategori:
    df = df[df["category_name"].isin(pilih_kategori)]

if df.empty:
    st.warning("Tidak ada pesanan yang cocok dengan filter ini.")
    st.stop()

st.title("Dashboard KPI & Prediksi Keterlambatan Logistik")
st.subheader("1. Evaluasi 5 Key Performance Indicator (KPI)")

n = len(df)
terlambat = int(df["is_delayed"].sum())
tinggi = int((df["kategori_risiko"] == "Risiko Tinggi").sum())

kpi1_ontime = ((n - terlambat) / n) * 100
kpi2_delivery = df["delivery_days"].mean() if "delivery_days" in df.columns else (df["total_lead_time_days"] - df["order_to_ship_days"]).mean()
kpi3_lead_order = df["order_to_ship_days"].mean()
kpi4_cost = df["shipping_cost"].mean()
kpi5_return = (df["status_name"].str.lower().eq("returned").sum() / n) * 100

col1, col2, col3, col4, col5 = st.columns(5)

col1.metric(
    "1. On-Time Delivery Rate",
    f"{kpi1_ontime:.1f}%",
    delta="Tercapai (≥ 90%)" if kpi1_ontime >= 90 else "Tidak Tercapai (< 90%)",
    delta_color="normal" if kpi1_ontime >= 90 else "inverse",
)
col2.metric(
    "2. Durasi Pengiriman",
    f"{kpi2_delivery:.2f} hari",
    delta="Tercapai (≤ 5 hari)" if kpi2_delivery <= 5 else "Tidak Tercapai (> 5 hari)",
    delta_color="normal" if kpi2_delivery <= 5 else "inverse",
)
col3.metric(
    "3. Lead Time Order→Ship",
    f"{kpi3_lead_order:.2f} hari",
    delta="Tercapai (≤ 3 hari)" if kpi3_lead_order <= 3 else "Tidak Tercapai (> 3 hari)",
    delta_color="normal" if kpi3_lead_order <= 3 else "inverse",
)
col4.metric(
    "4. Rata-rata Biaya Kirim",
    f"{kpi4_cost:.2f}",
    delta="Tercapai (≤ 150)" if kpi4_cost <= 150 else "Tidak Tercapai (> 150)",
    delta_color="normal" if kpi4_cost <= 150 else "inverse",
)
col5.metric(
    "5. Return Rate",
    f"{kpi5_return:.1f}%",
    delta="Tercapai (≤ 5%)" if kpi5_return <= 5 else "Tidak Tercapai (> 5%)",
    delta_color="normal" if kpi5_return <= 5 else "inverse",
)

st.divider()
st.subheader("2. Ringkasan Prediksi Data Mining")

st.write(
    f"Dari **{n:,}** pesanan, **{terlambat / n * 100:.1f}%** terlambat dikirim. "
    f"Model Random Forest memberi label risiko tinggi pada **{tinggi:,}** pesanan."
)

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Total pesanan", f"{n:,}")
k2.metric("Tingkat keterlambatan", f"{terlambat / n * 100:.1f}%", help=f"{terlambat:,} pesanan dengan is_delayed = 1")
k3.metric("Pesanan risiko tinggi", f"{tinggi:,}", help=f"{tinggi / n * 100:.1f}% dari pesanan (probabilitas > 70%)")
k4.metric("Rata-rata probabilitas terlambat", f"{df[PROB].mean():.1f}%")
k5.metric("Rata-rata lead time", f"{df['total_lead_time_days'].mean():.1f} hari")


# ---------------------------------------------------------------- Pola keterlambatan
def per_kelompok(kolom: str) -> pd.DataFrame:
    g = df.groupby(kolom).agg(pesanan=("order_id", "count"), pct_terlambat=("is_delayed", "mean"), prob_rata=(PROB, "mean"))
    g["pct_terlambat"] *= 100
    return g.reset_index().sort_values("pct_terlambat")


def bar_kelompok(kolom: str, judul: str):
    g = per_kelompok(kolom)
    fig = px.bar(
        g, x="pct_terlambat", y=kolom, orientation="h", text=g["pct_terlambat"].map("{:.1f}%".format),
        hover_data={"pesanan": ":,", "prob_rata": ":.1f", "pct_terlambat": ":.1f"},
        labels={"pct_terlambat": "% terlambat", kolom: "", "pesanan": "Pesanan", "prob_rata": "Rata-rata prob. model (%)"},
        title=judul,
    )
    fig.update_traces(textposition="outside", cliponaxis=False)
    fig.update_layout(height=320, margin=dict(l=10, r=40, t=50, b=10))
    return fig


st.header("Di mana keterlambatan terjadi")
st.caption("Persentase pesanan yang benar-benar terlambat di tiap kelompok.")
c1, c2 = st.columns(2)
c1.plotly_chart(bar_kelompok("region_name", "Per region"), width="stretch")
c2.plotly_chart(bar_kelompok("mode_name", "Per mode pengiriman"), width="stretch")
c3, c4 = st.columns(2)
c3.plotly_chart(bar_kelompok("category_name", "Per kategori produk"), width="stretch")

bulan = per_kelompok("month_num").sort_values("month_num")
bulan["bulan"] = bulan["month_num"].map(lambda b: NAMA_BULAN[int(b) - 1])
fig_bulan = px.bar(
    bulan, x="bulan", y="pct_terlambat", text=bulan["pct_terlambat"].map("{:.1f}".format),
    hover_data={"pesanan": ":,", "pct_terlambat": ":.1f"},
    labels={"pct_terlambat": "% terlambat", "bulan": "", "pesanan": "Pesanan"}, title="Per bulan pemesanan",
)
fig_bulan.update_traces(textposition="outside", cliponaxis=False)
fig_bulan.update_layout(height=320, margin=dict(l=10, r=10, t=50, b=10))
c4.plotly_chart(fig_bulan, width="stretch")

# ---------------------------------------------------------------- Kategori risiko
st.header("Kategori risiko dari model")
st.caption(
    "Rendah: probabilitas sampai 30%. Sedang: 30–70%. Tinggi: di atas 70%. Kategori ini berasal dari model yang "
    "dijalankan ke seluruh data, termasuk 80% data latihnya, jadi hasilnya terlihat lebih baik daripada kemampuan "
    "model yang sebenarnya."
)
urutan = ["Risiko Rendah", "Risiko Sedang", "Risiko Tinggi"]
risiko = (
    df.groupby("kategori_risiko")
    .agg(pesanan=("order_id", "count"), pct_terlambat=("is_delayed", "mean"))
    .reindex(urutan, fill_value=0)
    .rename_axis("kategori")
    .reset_index()
)
risiko["pct_terlambat"] *= 100
risiko["pct_pesanan"] = risiko["pesanan"] / n * 100

r1, r2 = st.columns(2)
fig_r1 = px.bar(
    risiko, x="pesanan", y="kategori", orientation="h", color="kategori", color_discrete_map=WARNA_RISIKO,
    text=risiko.apply(lambda r: f"{r.pesanan:,} ({r.pct_pesanan:.1f}%)", axis=1),
    labels={"pesanan": "Pesanan", "kategori": ""}, title="Jumlah pesanan per kategori risiko",
)
fig_r2 = px.bar(
    risiko, x="pct_terlambat", y="kategori", orientation="h", color="kategori", color_discrete_map=WARNA_RISIKO,
    text=risiko["pct_terlambat"].map("{:.1f}%".format), range_x=[0, 100],
    labels={"pct_terlambat": "% benar-benar terlambat", "kategori": ""}, title="Yang benar-benar terlambat, per kategori risiko",
)
for f in (fig_r1, fig_r2):
    f.update_traces(textposition="outside", cliponaxis=False)
    f.update_layout(height=300, showlegend=False, margin=dict(l=10, r=60, t=50, b=10))
r1.plotly_chart(fig_r1, width="stretch")
r2.plotly_chart(fig_r2, width="stretch")

# ---------------------------------------------------------------- Evaluasi model
st.header("Seberapa bagus modelnya")
with st.spinner("Melatih ulang model untuk evaluasi..."):
    hasil, tebak_tepat_waktu = evaluasi_model(data)

base, bal = hasil["Baseline"]["metrik"], hasil["Balanced"]["metrik"]
st.write(
    f"Dua model dibandingkan pada 20% data uji yang sama (semua pesanan, tanpa filter). Model **baseline** "
    f"(tanpa class_weight) akurasinya **{base['Akurasi']:.1f}%**, tetapi hanya mengenali "
    f"**{base['Recall (terlambat)']:.1f}%** pesanan yang terlambat. Model **balanced** menaikkan recall itu menjadi "
    f"**{bal['Recall (terlambat)']:.1f}%**, dengan akurasi turun ke **{bal['Akurasi']:.1f}%**. Sebagai pembanding, "
    f"menebak semua pesanan tepat waktu sudah memberi akurasi **{tebak_tepat_waktu:.1f}%**. Dashboard ini memakai "
    f"prediksi dari model balanced."
)

perbandingan = pd.DataFrame(
    [{"Model": nama, "Metrik": m, "Nilai (%)": v} for nama, h in hasil.items() for m, v in h["metrik"].items()]
)
fig_banding = px.bar(
    perbandingan, x="Metrik", y="Nilai (%)", color="Model", barmode="group",
    text=perbandingan["Nilai (%)"].map("{:.1f}".format),
    color_discrete_map={"Baseline": "#e8853d", "Balanced": "#3b74c4"},
    title="Perbandingan metrik: baseline vs balanced",
)
fig_banding.update_traces(textposition="outside", cliponaxis=False)
fig_banding.update_layout(height=380, yaxis_range=[0, 100], margin=dict(l=10, r=10, t=50, b=10), xaxis_title="")
st.plotly_chart(fig_banding, width="stretch")

st.dataframe(
    pd.DataFrame({nama: h["metrik"] for nama, h in hasil.items()}).round(2).rename_axis("Metrik (%)"),
    width="stretch",
)

label = ["Tepat waktu", "Terlambat"]
cm_kolom = st.columns(2)
for kolom, (nama, warna) in zip(cm_kolom, [("Baseline", "Oranges"), ("Balanced", "Blues")]):
    fig_cm = px.imshow(
        hasil[nama]["cm"], x=[f"Prediksi: {l}" for l in label], y=[f"Aktual: {l}" for l in label],
        text_auto=",", color_continuous_scale=warna, title=f"Confusion matrix: {nama}",
    )
    fig_cm.update_layout(height=340, coloraxis_showscale=False, margin=dict(l=10, r=10, t=50, b=10))
    kolom.plotly_chart(fig_cm, width="stretch")

fitur = hasil["Balanced"]["fitur"]
fitur["label"] = fitur["fitur"].str.replace("_name_", ": ", regex=False).str.replace("_", " ")
fig_f = px.bar(
    fitur.sort_values("skor"), x="skor", y="label", orientation="h", text=fitur.sort_values("skor")["skor"].map("{:.3f}".format),
    labels={"skor": "Skor feature importance", "label": ""}, title="10 faktor paling berpengaruh (model balanced)",
)
fig_f.update_traces(textposition="outside", cliponaxis=False)
fig_f.update_layout(height=380, margin=dict(l=10, r=40, t=50, b=10))
st.plotly_chart(fig_f, width="stretch")

# ---------------------------------------------------------------- Tabel
st.header("15 pesanan dengan probabilitas terlambat tertinggi")
top = (
    df.sort_values([PROB, "order_id"], ascending=[False, True])
    .head(15)[["order_id", "region_name", "category_name", "mode_name", "shipping_cost", "order_to_ship_days", "status_name", PROB]]
    .rename(columns={
        "order_id": "Order", "region_name": "Region", "category_name": "Kategori", "mode_name": "Mode",
        "shipping_cost": "Biaya kirim", "order_to_ship_days": "Hari sampai dikirim", "status_name": "Status aktual",
        PROB: "Prob. terlambat (%)",
    })
)
st.dataframe(top, hide_index=True, width="stretch")

with st.expander("Catatan metode"):
    st.write(
        "Model: dua Random Forest (100 pohon) dari data_mining_logistik.py, yaitu baseline tanpa class_weight dan "
        "balanced dengan class_weight='balanced'. Kolom prediksi dan kategori risiko di CSV berasal dari model "
        "balanced. Fitur yang dipakai hanya "
        "informasi yang diketahui sebelum barang sampai: biaya kirim, hari sampai dikirim, bulan, kuartal, akhir pekan, "
        "hari libur, region, kategori, mode pengiriman, dan hari pemesanan. Evaluasi dihitung ulang dari "
        "hasil_prediksi_logistik.csv dengan pembagian data yang sama (80/20, random_state 42).\n\n"
        "Data tidak seimbang: kebanyakan pesanan tepat waktu. Karena itu akurasi saja menyesatkan; recall dan "
        "precision untuk kelas terlambat lebih menggambarkan kemampuan model."
    )
