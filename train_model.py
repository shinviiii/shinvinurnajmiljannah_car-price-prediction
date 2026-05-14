"""
╔══════════════════════════════════════════════════════════════════════╗
║   TRAIN_MODEL.PY — Jalankan di Google Colab untuk generate .pkl     ║
║   Nama  : Shinvi Nur Najmil Jannah  |  NPM : 237006008             ║
╚══════════════════════════════════════════════════════════════════════╝

CARA PAKAI:
  1. Upload file ini dan Car_sales.csv ke Google Colab
  2. Jalankan semua cell
  3. Download 3 file hasil: car_price_model.pkl, label_encoder.pkl, model_metadata.json
  4. Taruh ketiga file tersebut di folder yang sama dengan app.py
"""

# ─── LANGKAH 1: Import Library ──────────────────────────────────────
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import LabelEncoder
import joblib
import json
import warnings
warnings.filterwarnings('ignore')

print("✅ Library berhasil dimuat.")

# ─── LANGKAH 2: Load Data ───────────────────────────────────────────
# Di Google Colab, upload file dulu lalu jalankan cell ini:
# from google.colab import files
# uploaded = files.upload()
# import io
# filename = list(uploaded.keys())[0]
# df = pd.read_csv(io.BytesIO(uploaded[filename]))

# Untuk testing lokal (jika sudah ada filenya):
df = pd.read_csv('Car_sales_-_Car_sales.csv')  # sesuaikan nama file

print(f"✅ Data dimuat: {df.shape[0]} baris × {df.shape[1]} kolom")

# ─── LANGKAH 3: Melihat Data ────────────────────────────────────────
print("\n=== PREVIEW DATA ===")
print(df.head())
print("\n=== INFO KOLOM ===")
print(df.info())
print("\n=== STATISTIK DESKRIPTIF ===")
print(df.describe())

# ─── LANGKAH 4: Hapus Baris Kosong Total ────────────────────────────
baris_awal = len(df)
df = df.dropna(how='all')
print(f"\n✅ Baris kosong dihapus: {baris_awal - len(df)} baris")

# ─── LANGKAH 5: Isi Missing Value ───────────────────────────────────
num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
cat_cols = df.select_dtypes(include=['object']).columns.tolist()

for col in num_cols:
    if df[col].isnull().sum() > 0:
        df[col].fillna(df[col].median(), inplace=True)

for col in cat_cols:
    if df[col].isnull().sum() > 0:
        df[col].fillna(df[col].mode()[0], inplace=True)

print(f"✅ Missing value tersisa: {df.isnull().sum().sum()}")

# ─── LANGKAH 6: Eksplorasi Data ─────────────────────────────────────
model_col = 'Model'
sales_col = 'Sales_in_thousands'
price_col = 'Price_in_thousands'

# 6a – Top 10 penjualan terbanyak
top10_sales = (df.groupby(model_col)[sales_col]
               .sum()
               .sort_values(ascending=False)
               .head(10))

plt.figure(figsize=(14, 6))
colors = plt.cm.tab10(np.arange(10))
bars = plt.bar(top10_sales.index, top10_sales.values, color=colors, edgecolor='black', lw=0.7)
plt.title('Top 10 Mobil dengan Penjualan Terbanyak', fontsize=14, fontweight='bold')
plt.xlabel('Model Mobil')
plt.ylabel('Penjualan (ribuan unit)')
plt.xticks(rotation=35, ha='right')
for b, v in zip(bars, top10_sales.values):
    plt.text(b.get_x() + b.get_width()/2, b.get_height() + 1,
             f'{v:.1f}K', ha='center', fontsize=8, fontweight='bold')
plt.tight_layout()
plt.savefig('top10_penjualan.png', dpi=150, bbox_inches='tight')
plt.show()
print("\n📊 6a. Top 10 Model dengan Penjualan Terbanyak:")
for i, (m, s) in enumerate(top10_sales.items(), 1):
    print(f"  {i:2d}. {m:<30} {s:.1f}K unit")

# 6b – Harga 10 mobil terlaris
top10_models = top10_sales.index.tolist()
top10_price  = (df[df[model_col].isin(top10_models)]
                .groupby(model_col)[price_col].mean()
                .reindex(top10_models))

plt.figure(figsize=(14, 6))
bars2 = plt.bar(top10_price.index, top10_price.values, color=colors, edgecolor='black', lw=0.7)
plt.title('Harga Rata-Rata 10 Mobil Terlaris', fontsize=14, fontweight='bold')
plt.xlabel('Model Mobil')
plt.ylabel('Harga ($K)')
plt.xticks(rotation=35, ha='right')
for b, v in zip(bars2, top10_price.values):
    plt.text(b.get_x() + b.get_width()/2, b.get_height() + 0.3,
             f'${v:.1f}K', ha='center', fontsize=8, fontweight='bold')
plt.tight_layout()
plt.savefig('top10_harga.png', dpi=150, bbox_inches='tight')
plt.show()

# 6c – Atribut tambahan (engine, horsepower, fuel_efficiency)
top10_df = df[df[model_col].isin(top10_models)].copy()
attrs = {
    'Engine_size'    : 'Engine Size (L)',
    'Horsepower'     : 'Horsepower (HP)',
    'Fuel_efficiency': 'Fuel Efficiency (MPG)',
}
available = {k: v for k, v in attrs.items() if k in df.columns}

fig, axes = plt.subplots(1, len(available), figsize=(5*len(available), 6))
if len(available) == 1: axes = [axes]
for ax, (attr, label) in zip(axes, available.items()):
    data = top10_df.groupby(model_col)[attr].mean().reindex(top10_models)
    ax.barh(data.index, data.values,
            color=plt.cm.Pastel1(np.arange(10)), edgecolor='gray', lw=0.7)
    ax.set_title(label, fontsize=11, fontweight='bold')
    ax.invert_yaxis()
plt.suptitle('Atribut Tambahan 10 Mobil Terlaris', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('top10_atribut.png', dpi=150, bbox_inches='tight')
plt.show()

# ─── LANGKAH 7: Menentukan Variabel ─────────────────────────────────
print("""
╔════════════════════════════════════════════════════════╗
║  VARIABEL YANG DIGUNAKAN                              ║
╠════════════════════════════════════════════════════════╣
║  Independent (X):                                     ║
║    • Engine_size     → Ukuran mesin (liter)           ║
║    • Horsepower      → Tenaga kuda (HP)               ║
║    • Fuel_capacity   → Kapasitas tangki (galon)       ║
║    • Fuel_efficiency → Efisiensi BBM (MPG)            ║
║    • Vehicle_type    → Jenis kendaraan (encoded)      ║
║  Dependent (y):                                       ║
║    • Price_in_thousands → Harga mobil ($K)            ║
╚════════════════════════════════════════════════════════╝
""")

# ─── LANGKAH 8: Membuat Model ───────────────────────────────────────
FEATURES = ['Engine_size', 'Horsepower', 'Fuel_capacity',
            'Fuel_efficiency', 'Vehicle_type']
TARGET   = 'Price_in_thousands'

# Encode Vehicle_type
le = LabelEncoder()
df['Vehicle_type'] = le.fit_transform(df['Vehicle_type'].astype(str))

df_model = df[FEATURES + [TARGET]].dropna()
X = df_model[FEATURES]
y = df_model[TARGET]

# 8b – Split 80/20
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"Training: {len(X_train)} | Testing: {len(X_test)}")

# 8c – Buat model
model = LinearRegression()
model.fit(X_train, y_train)
print("✅ Model dilatih.")

# 8d – Evaluasi
y_pred_test  = model.predict(X_test)
y_pred_train = model.predict(X_train)
rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))
r2   = r2_score(y_test, y_pred_test)
print(f"\n📊 RMSE  : {rmse:.4f} ($K)")
print(f"📊 R²    : {r2:.4f}  ({r2*100:.1f}%)")

# 8e – Scatter plot evaluasi
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
for ax, (yt, yp, title) in zip(axes, [
    (y_train, y_pred_train, f'Training — R²={r2_score(y_train,y_pred_train):.3f}'),
    (y_test,  y_pred_test,  f'Testing  — R²={r2:.3f} | RMSE={rmse:.2f}K')
]):
    ax.scatter(yt, yp, alpha=0.65, edgecolors='navy', linewidth=0.4, s=55,
               color='steelblue' if 'Train' in title else 'darkorange')
    mn, mx = min(yt.min(), yp.min()), max(yt.max(), yp.max())
    ax.plot([mn, mx], [mn, mx], 'r--', lw=2, label='Prediksi Sempurna')
    ax.set_title(title, fontsize=11, fontweight='bold')
    ax.set_xlabel('Harga Aktual ($K)')
    ax.set_ylabel('Harga Prediksi ($K)')
    ax.legend(); ax.grid(True, alpha=0.3)
plt.suptitle('Scatter Plot Evaluasi — Linear Regression', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('scatter_evaluasi.png', dpi=150, bbox_inches='tight')
plt.show()

# ─── LANGKAH 9: Prediksi Contoh ─────────────────────────────────────
df_pred = pd.DataFrame({
    'Engine_size'    : [2.5],
    'Horsepower'     : [155.0],
    'Fuel_capacity'  : [15.5],
    'Fuel_efficiency': [28.0],
    'Vehicle_type'   : [le.transform(['Passenger'])[0]]
})
pred_k = model.predict(df_pred)[0]

# ─── LANGKAH 10: Tampilkan Hasil ─────────────────────────────────────
print(f"""
╔══════════════════════════════════════════════════╗
║       HASIL PREDIKSI HARGA MOBIL                ║
╠══════════════════════════════════════════════════╣
║  Spesifikasi:                                   ║
║    Engine Size    : 2.5 L                       ║
║    Horsepower     : 155 HP                      ║
║    Fuel Capacity  : 15.5 Galon                  ║
║    Fuel Efficiency: 28 MPG                      ║
║    Vehicle Type   : Passenger                   ║
╠══════════════════════════════════════════════════╣
║  Harga Prediksi   : ${pred_k:>8.2f} ribu          ║
║  Dalam USD        : ${pred_k*1000:>12,.0f}          ║
║  Dalam IDR (est.) : Rp{pred_k*17500000:>14,.0f}   ║
╚══════════════════════════════════════════════════╝
""")

# ─── LANGKAH 11: Simpan Model (.pkl) ─────────────────────────────────
joblib.dump(model, 'car_price_model.pkl')
joblib.dump(le,    'label_encoder.pkl')

top_model_name  = top10_sales.idxmax()
top_model_sales = float(top10_sales.max())

metadata = {
    'features'    : FEATURES,
    'target'      : TARGET,
    'r2_score'    : float(r2),
    'rmse'        : float(rmse),
    'n_training'  : int(len(X_train)),
    'n_testing'   : int(len(X_test)),
    'total_data'  : int(len(df_model)),
    'avg_price'   : float(df[TARGET].mean()),
    'top_car'     : top_model_name,
    'top_sales'   : top_model_sales,
    'intercept'   : float(model.intercept_),
    'coefficients': {f: float(c) for f, c in zip(FEATURES, model.coef_)},
    'author'      : 'Shinvi Nur Najmil Jannah',
    'npm'         : '237006008',
}
with open('model_metadata.json', 'w') as f:
    json.dump(metadata, f, indent=2)

print("✅ Model tersimpan: car_price_model.pkl")
print("✅ Encoder tersimpan: label_encoder.pkl")
print("✅ Metadata tersimpan: model_metadata.json")

# Download di Google Colab (uncomment jika dijalankan di Colab):
# from google.colab import files
# files.download('car_price_model.pkl')
# files.download('label_encoder.pkl')
# files.download('model_metadata.json')
