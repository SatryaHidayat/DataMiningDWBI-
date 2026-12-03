import mysql.connector
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# ==============================================================================
# 1. TARIK DATA DARI STAR SCHEMA (dw_ecommerce)
# ==============================================================================
conn = mysql.connector.connect(
    host="localhost",
    user="root",
    password="",
    database="dw_ecommerce"
)

# Mengambil data dari fact_shipping_orders beserta dimensinya
# Menggunakan order_date_key untuk melihat pola waktu pemesanan
query = """
SELECT 
    f.order_id,
    f.shipping_cost,
    f.order_to_ship_days,
    f.delivery_days,
    f.total_lead_time_days,
    f.is_delayed,
    f.is_returned,
    f.is_on_time,
    r.region_name,
    c.category_name,
    m.mode_name,
    s.status_name,
    d.day_name,
    d.month_num,
    d.quarter_num,
    d.is_weekend,
    d.is_holiday
FROM fact_shipping_orders f
JOIN dim_region r ON f.region_key = r.region_key
JOIN dim_product_category c ON f.category_key = c.category_key
JOIN dim_shipping_mode m ON f.shipping_mode_key = m.shipping_mode_key
JOIN dim_delivery_status s ON f.status_key = s.status_key
JOIN dim_date d ON f.order_date_key = d.date_key
"""

df = pd.read_sql(query, conn)
conn.close()
print(f"Berhasil menarik {df.shape[0]} baris data dari dw_ecommerce.")

# ==============================================================================
# 2. PREPROCESSING & PEMILIHAN FITUR (X) DAN TARGET (y)
# ==============================================================================
df = df.dropna()

# Target KPI: Memprediksi apakah pengiriman terlambat (is_delayed: 1 = Ya, 0 = Tidak)
y = df['is_delayed']

# Fitur prediktor (X): Hanya menggunakan informasi yang diketahui sebelum barang sampai
# (delivery_days & total_lead_time_days tidak dimasukkan ke X agar tidak data leakage)
fitur_numerik = ['shipping_cost', 'order_to_ship_days', 'month_num', 'quarter_num', 'is_weekend', 'is_holiday']
fitur_kategorikal = ['region_name', 'category_name', 'mode_name', 'day_name']

X = df[fitur_numerik + fitur_kategorikal]

# Ubah fitur teks menjadi angka (One-Hot Encoding)
X_encoded = pd.get_dummies(X, columns=fitur_kategorikal, drop_first=True)

# Bagi data menjadi 80% Train dan 20% Test
X_train, X_test, y_train, y_test = train_test_split(
    X_encoded, y, test_size=0.2, random_state=42, stratify=y
)

# ==============================================================================
# 3. TRAINING MODEL (RANDOM FOREST CLASSIFIER)
# ==============================================================================
model = RandomForestClassifier(
    n_estimators=100,
    class_weight='balanced',
    random_state=42
)
model.fit(X_train, y_train)

# ==============================================================================
# 4. EVALUASI MODEL & VISUALISASI UNTUK BAB 6 LAPORAN
# ==============================================================================
y_pred = model.predict(X_test)
akurasi = accuracy_score(y_test, y_pred)

print(f"\n=== HASIL EVALUASI MODEL ===")
print(f"Akurasi Model: {akurasi * 100:.2f}%")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['Tepat Waktu (0)', 'Terlambat (1)']))

# Simpan Grafik 1: Confusion Matrix
plt.figure(figsize=(6, 4))
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Tepat Waktu', 'Terlambat'],
            yticklabels=['Tepat Waktu', 'Terlambat'])
plt.title('Confusion Matrix Prediksi Keterlambatan (is_delayed)')
plt.ylabel('Aktual')
plt.xlabel('Prediksi')
plt.tight_layout()
plt.savefig('1_confusion_matrix.png', dpi=300)
plt.close()

# Simpan Grafik 2: Feature Importance (Top 10 Faktor Penyebab Keterlambatan)
importances = pd.Series(model.feature_importances_, index=X_encoded.columns).sort_values(ascending=False).head(10)
plt.figure(figsize=(8, 5))
importances.plot(kind='barh', color='#1f77b4')
plt.gca().invert_yaxis()
plt.title('Top 10 Faktor Paling Berpengaruh Terhadap Keterlambatan')
plt.xlabel('Skor Feature Importance')
plt.tight_layout()
plt.savefig('2_feature_importance.png', dpi=300)
plt.close()
print("Gambar '1_confusion_matrix.png' dan '2_feature_importance.png' berhasil disimpan!")

# ==============================================================================
# 5. SIMPAN HASIL PREDIKSI UNTUK DASHBOARD KPI (BAB 7)
# ==============================================================================
df['prediksi_is_delayed'] = model.predict(X_encoded)
df['probabilitas_terlambat_%'] = (model.predict_proba(X_encoded)[:, 1] * 100).round(2)
df['kategori_risiko'] = pd.cut(
    df['probabilitas_terlambat_%'],
    bins=[-1, 30, 70, 100],
    labels=['Risiko Rendah', 'Risiko Sedang', 'Risiko Tinggi']
)

df.to_csv('hasil_prediksi_logistik.csv', index=False)
print("File 'hasil_prediksi_logistik.csv' siap di-import ke Power BI / Tableau / Looker Studio!")