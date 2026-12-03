import mysql.connector
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

conn = mysql.connector.connect(
    host="localhost",
    user="root",
    password="",
    database="dw_ecommerce"
)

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

df = df.dropna()

y = df['is_delayed']

fitur_numerik = ['shipping_cost', 'order_to_ship_days', 'month_num', 'quarter_num', 'is_weekend', 'is_holiday']
fitur_kategorikal = ['region_name', 'category_name', 'mode_name', 'day_name']

X = df[fitur_numerik + fitur_kategorikal]

X_encoded = pd.get_dummies(X, columns=fitur_kategorikal, drop_first=True)

X_train, X_test, y_train, y_test = train_test_split(
    X_encoded, y, test_size=0.2, random_state=42, stratify=y
)

model_baseline = RandomForestClassifier(n_estimators=100, random_state=42)
model_baseline.fit(X_train, y_train)
y_pred_base = model_baseline.predict(X_test)

model_balanced = RandomForestClassifier(
    n_estimators=100,
    class_weight='balanced',
    random_state=42
)
model_balanced.fit(X_train, y_train)
y_pred_bal = model_balanced.predict(X_test)

print("\n=== PERBANDINGAN HASIL EVALUASI MODEL ===")
print(f"1. Baseline Accuracy : {accuracy_score(y_test, y_pred_base) * 100:.2f}%")
print(classification_report(y_test, y_pred_base, target_names=['Tepat Waktu (0)', 'Terlambat (1)']))

print("-" * 60)
print(f"2. Balanced Accuracy : {accuracy_score(y_test, y_pred_bal) * 100:.2f}%")
print(classification_report(y_test, y_pred_bal, target_names=['Tepat Waktu (0)', 'Terlambat (1)']))

plt.figure(figsize=(6, 4))
cm_base = confusion_matrix(y_test, y_pred_base)
sns.heatmap(cm_base, annot=True, fmt='d', cmap='Oranges',
            xticklabels=['Tepat Waktu', 'Terlambat'],
            yticklabels=['Tepat Waktu', 'Terlambat'])
plt.title('Confusion Matrix - Baseline (Tanpa class_weight)')
plt.ylabel('Aktual')
plt.xlabel('Prediksi')
plt.tight_layout()
plt.savefig('1a_confusion_matrix_baseline.png', dpi=300)
plt.close()

plt.figure(figsize=(6, 4))
cm_bal = confusion_matrix(y_test, y_pred_bal)
sns.heatmap(cm_bal, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Tepat Waktu', 'Terlambat'],
            yticklabels=['Tepat Waktu', 'Terlambat'])
plt.title("Confusion Matrix - Tuned (class_weight='balanced')")
plt.ylabel('Aktual')
plt.xlabel('Prediksi')
plt.tight_layout()
plt.savefig('1b_confusion_matrix_balanced.png', dpi=300)
plt.close()

importances = pd.Series(model_balanced.feature_importances_, index=X_encoded.columns).sort_values(ascending=False).head(10)
plt.figure(figsize=(8, 5))
importances.plot(kind='barh', color='#1f77b4')
plt.gca().invert_yaxis()
plt.title('Top 10 Faktor Paling Berpengaruh Terhadap Keterlambatan')
plt.xlabel('Skor Feature Importance')
plt.tight_layout()
plt.savefig('2_feature_importance.png', dpi=300)
plt.close()
print("Semua grafik (1a, 1b, dan 2) berhasil disimpan!")

df['prediksi_is_delayed'] = model_balanced.predict(X_encoded)
df['probabilitas_terlambat_%'] = (model_balanced.predict_proba(X_encoded)[:, 1] * 100).round(2)
df['kategori_risiko'] = pd.cut(
    df['probabilitas_terlambat_%'],
    bins=[-1, 30, 70, 100],
    labels=['Risiko Rendah', 'Risiko Sedang', 'Risiko Tinggi']
)

df.to_csv('hasil_prediksi_logistik.csv', index=False)
print("File 'hasil_prediksi_logistik.csv' berhasil diperbarui!")