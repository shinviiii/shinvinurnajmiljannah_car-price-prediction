# 🚗 Car Price Prediction System

**Final Project — Mata Kuliah Sains Data**
Metode: CRISP-DM | Model: Linear Regression | Framework: Streamlit

> **Shinvi Nur Najmil Jannah · NPM 237006008**
> Program Studi Informatika · Universitas Siliwangi · 2026

---

## 📌 Deskripsi Project

Sistem prediksi harga mobil berbasis Machine Learning yang dibangun untuk membantu perusahaan manufaktur otomotif dalam:

1. Memberikan **rekomendasi spesifikasi mobil** yang sedang laku di pasar
2. **Memprediksi harga** yang sesuai dengan spesifikasi yang diinputkan
3. Menyediakan **antarmuka web** yang dapat diakses end-user melalui browser

---

## 📁 Struktur Folder Project

```
shinvi_car_price_prediction/
│
├── app.py                    ← Aplikasi web Streamlit (UTAMA)
├── train_model.py            ← Script training model (jalankan di Google Colab)
├── car_price_model.pkl       ← Model Linear Regression (hasil dari Colab)
├── label_encoder.pkl         ← Label encoder untuk Vehicle_type (hasil dari Colab)
├── model_metadata.json       ← Metadata & metrik model (hasil dari Colab)
├── requirements.txt          ← Daftar library yang dibutuhkan
├── .gitignore                ← File yang diabaikan Git
└── README.md                 ← Panduan ini
```

---

## ⚙️ Alur Workflow Lengkap

```
Google Colab                    VS Code / Lokal         Streamlit Cloud
────────────────                ───────────────         ───────────────
1. Upload CSV          ──→      4. Buat folder         7. Push ke GitHub
2. Jalankan            ──→      5. Taruh .pkl files    8. Connect repo
   train_model.py               6. Jalankan app.py     9. Deploy online
3. Download .pkl files ──→         (localhost:8501)
```

---

## 🚀 LANGKAH 1 — Training Model di Google Colab

### 1.1 Buka Google Colab

Buka [colab.research.google.com](https://colab.research.google.com) dan buat notebook baru.

### 1.2 Upload file ke Colab

Di cell pertama, jalankan:

```python
from google.colab import files
uploaded = files.upload()   # pilih: Car_sales_-_Car_sales.csv
```

### 1.3 Upload train_model.py

Upload file `train_model.py` ke Colab, lalu jalankan:

```python
exec(open('train_model.py').read())
```

**Atau** copy-paste seluruh isi `train_model.py` ke dalam cell dan jalankan.

### 1.4 Download hasil

Di cell terakhir, uncomment dan jalankan:

```python
from google.colab import files
files.download('car_price_model.pkl')
files.download('label_encoder.pkl')
files.download('model_metadata.json')
```

Tiga file ini akan terdownload otomatis ke komputer Anda.

---

## 💻 LANGKAH 2 — Setup Lokal di VS Code

### 2.1 Buat folder project

```bash
mkdir shinvi_car_price_prediction
cd shinvi_car_price_prediction
```

### 2.2 Susun semua file di folder ini

```
shinvi_car_price_prediction/
├── app.py
├── train_model.py
├── car_price_model.pkl       ← dari hasil download Colab
├── label_encoder.pkl         ← dari hasil download Colab
├── model_metadata.json       ← dari hasil download Colab
├── requirements.txt
└── .gitignore
```

### 2.3 Buat Virtual Environment (sangat disarankan)

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Mac / Linux
python3 -m venv venv
source venv/bin/activate
```

### 2.4 Install semua library

```bash
pip install -r requirements.txt
```

---

## ▶️ LANGKAH 3 — Jalankan Aplikasi Lokal

```bash
streamlit run app.py
```

Buka browser dan akses:

```
http://localhost:8501
```

Untuk menghentikan: tekan `Ctrl + C` di terminal.

---

## 🌐 LANGKAH 4 — Deploy ke Streamlit Community Cloud

### 4.1 Buat akun GitHub

Daftar di [github.com](https://github.com) jika belum punya akun.

### 4.2 Buat repository baru

1. Login ke GitHub
2. Klik tombol **"New"** (pojok kiri atas atau di halaman repositories)
3. Isi:
   - **Repository name**: `shinvinurnajmiljannah_car-price-prediction`
   - **Description**: `Final Project Sains Data - Prediksi Harga Mobil`
   - Pilih **Public**
4. Klik **"Create repository"**

### 4.3 Upload file ke GitHub

**Cara A — Upload via Web (paling mudah):**

1. Buka repository yang baru dibuat
2. Klik **"Add file"** → **"Upload files"**
3. Drag & drop semua file berikut:
   - `app.py`
   - `train_model.py`
   - `car_price_model.pkl`
   - `label_encoder.pkl`
   - `model_metadata.json`
   - `requirements.txt`
   - `.gitignore`
   - `README.md`
4. Di bagian bawah, isi commit message: `Initial commit - Car Price Prediction`
5. Klik **"Commit changes"**

**Cara B — Upload via Git di terminal (lebih profesional):**

```bash
# Di dalam folder project
git init
git add .
git commit -m "Initial commit: Car Price Prediction - Shinvi Nur Najmil Jannah NPM 237006008"
git branch -M main
git remote add origin https://github.com/USERNAME/shinvinurnajmiljannah_car-price-prediction.git
git push -u origin main
```

> Ganti `USERNAME` dengan username GitHub Anda.

### 4.4 Deploy di Streamlit Community Cloud

1. Buka [share.streamlit.io](https://share.streamlit.io)
2. Klik **"Sign in with GitHub"** → login dengan akun GitHub Anda
3. Klik **"New app"**
4. Isi form deployment:
   - **Repository**: `USERNAME/shinvinurnajmiljannah_car-price-prediction`
   - **Branch**: `main`
   - **Main file path**: `app.py`
5. Klik **"Deploy!"**
6. Tunggu 2–5 menit hingga proses selesai
7. Aplikasi Anda akan live di URL seperti:

```
https://shinvinurcarprice.streamlit.app
```

---

## 🔧 Troubleshooting

| Masalah | Solusi |
|---|---|
| `ModuleNotFoundError` | Jalankan `pip install -r requirements.txt` |
| `FileNotFoundError: car_price_model.pkl` | Pastikan `.pkl` ada di folder yang sama dengan `app.py` |
| Port 8501 sudah dipakai | `streamlit run app.py --server.port 8502` |
| Streamlit Cloud error saat deploy | Cek `requirements.txt`, pastikan versi library kompatibel |
| File `.pkl` tidak terbaca di Cloud | Pastikan file ikut ter-upload ke GitHub (cek repository) |
| `ValueError: X has different number of features` | Pastikan fitur di `app.py` sama persis dengan yang di `train_model.py` |

---

## 📊 Informasi Model

| Komponen | Detail |
|---|---|
| Algoritma | Linear Regression (scikit-learn) |
| Fitur Input (X) | Engine_size, Horsepower, Fuel_capacity, Fuel_efficiency, Vehicle_type |
| Target Output (y) | Price_in_thousands (Harga dalam ribuan USD) |
| Pembagian Data | 80% Training / 20% Testing |
| Evaluasi | RMSE & R² Score |
| Metode | CRISP-DM (Cross-Industry Standard Process for Data Mining) |

---

## 📋 CRISP-DM Methodology

```
1. Business Understanding  → Prediksi harga mobil untuk perusahaan otomotif
2. Data Understanding      → Eksplorasi dataset Car Sales (EDA, visualisasi)
3. Data Preparation        → Handling missing values, encoding, feature selection
4. Modeling                → Linear Regression dengan scikit-learn
5. Evaluation              → RMSE dan R² Score
6. Deployment              → Streamlit web app (Streamlit Community Cloud)
```

---

## 👤 Informasi Mahasiswa

| | |
|---|---|
| **Nama** | Shinvi Nur Najmil Jannah |
| **NPM** | 237006008 |
| **Program Studi** | Informatika |
| **Universitas** | Universitas Siliwangi |
| **Mata Kuliah** | Sains Data |
| **Tahun** | 2026 |

---

*Final Project Mata Kuliah Sains Data · CRISP-DM Methodology · Linear Regression*
