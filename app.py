"""
====================================================
  SISTEM PREDIKSI HARGA MOBIL
  Nama  : Shinvi Nur Najmil Jannah
  NPM   : 237006008
  Prodi : Informatika - Universitas Siliwangi
  Matkul: Sains Data | Final Project 2026
====================================================
  Cara menjalankan:
    streamlit run app.py
====================================================
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import os

# ============================================================
# PAGE CONFIG
# ============================================================
st.set_page_config(
    page_title="Prediksi Harga Mobil | Shinvi Nur Najmil Jannah",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================
# CUSTOM CSS
# ============================================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&family=Space+Grotesk:wght@400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', sans-serif;
    background-color: #060b18;
    color: #e2e8f0;
}
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding: 0 2rem 4rem 2rem; max-width: 1280px; }

/* SIDEBAR */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #080e1e 0%, #0d1529 100%);
    border-right: 1px solid rgba(56,189,248,0.18);
}
[data-testid="stSidebar"] label {
    color: #7dd3fc !important;
    font-size: 0.78rem !important;
    font-weight: 600 !important;
    letter-spacing: 0.07em !important;
    text-transform: uppercase !important;
}

/* HERO */
.hero-wrap {
    background: linear-gradient(140deg,#050b1a 0%,#0a1628 45%,#050b1a 100%);
    border: 1px solid rgba(56,189,248,0.22);
    border-radius: 22px;
    padding: 3rem 3rem;
    margin: 1.5rem 0 2rem 0;
    position: relative;
    overflow: hidden;
}
.hero-wrap::before {
    content:'';position:absolute;top:-80px;right:-80px;
    width:300px;height:300px;
    background:radial-gradient(circle,rgba(56,189,248,0.12) 0%,transparent 70%);
    border-radius:50%;
}
.hero-badge {
    display:inline-block;
    background:rgba(56,189,248,0.12);
    border:1px solid rgba(56,189,248,0.4);
    color:#7dd3fc;font-size:0.68rem;font-weight:700;
    letter-spacing:0.14em;text-transform:uppercase;
    padding:0.26rem 0.85rem;border-radius:50px;margin-bottom:1.1rem;
}
.hero-title {
    font-family:'Space Grotesk',sans-serif;
    font-size:3rem;font-weight:700;color:#f0f9ff;
    line-height:1.1;margin:0 0 0.9rem 0;letter-spacing:-0.02em;
}
.hero-title span{color:#38bdf8;}
.hero-sub{font-size:0.97rem;color:#64748b;line-height:1.75;max-width:560px;}

/* METRIC CARDS */
.metric-grid{display:grid;grid-template-columns:repeat(4,1fr);gap:1rem;margin:1.5rem 0 2rem 0;}
.metric-card{
    background:linear-gradient(145deg,#080e1e,#0d1529);
    border:1px solid rgba(56,189,248,0.13);
    border-radius:16px;padding:1.4rem 1.3rem;
    position:relative;overflow:hidden;
    transition:transform .2s,border-color .2s;
}
.metric-card:hover{transform:translateY(-3px);border-color:rgba(56,189,248,0.38);}
.metric-card::before{content:'';position:absolute;top:0;left:0;right:0;height:3px;border-radius:16px 16px 0 0;}
.mc-sky::before   {background:linear-gradient(90deg,#0ea5e9,#38bdf8);}
.mc-teal::before  {background:linear-gradient(90deg,#0d9488,#2dd4bf);}
.mc-violet::before{background:linear-gradient(90deg,#7c3aed,#a78bfa);}
.mc-rose::before  {background:linear-gradient(90deg,#e11d48,#fb7185);}
.metric-icon{font-size:1.6rem;margin-bottom:0.5rem;display:block;}
.metric-label{font-size:0.67rem;font-weight:700;letter-spacing:0.1em;text-transform:uppercase;color:#475569;margin-bottom:0.3rem;}
.metric-value{font-family:'Space Grotesk',sans-serif;font-size:1.65rem;font-weight:700;color:#f0f9ff;line-height:1;}
.metric-sub{font-size:0.7rem;color:#475569;margin-top:0.22rem;}

/* SECTION TITLE */
.section-title{
    font-family:'Space Grotesk',sans-serif;font-size:1.25rem;font-weight:700;
    color:#e0f2fe;margin:2rem 0 1rem 0;
    display:flex;align-items:center;gap:0.5rem;
}
.section-title::after{
    content:'';flex:1;height:1px;
    background:linear-gradient(90deg,rgba(56,189,248,0.35),transparent);
    margin-left:0.7rem;
}

/* FORM PANEL */
.form-panel{
    background:linear-gradient(145deg,#080e1e,#0d1529);
    border:1px solid rgba(56,189,248,0.16);
    border-radius:18px;padding:1.8rem;
}
.form-hint{
    color:#475569;font-size:0.83rem;line-height:1.65;margin-bottom:1.4rem;
    padding:0.85rem 1rem;
    background:rgba(56,189,248,0.05);
    border-left:3px solid #0ea5e9;border-radius:0 8px 8px 0;
}

/* BUTTON */
.stButton > button{
    width:100% !important;
    background:linear-gradient(135deg,#0369a1,#0ea5e9) !important;
    color:#f0f9ff !important;
    font-family:'Space Grotesk',sans-serif !important;
    font-size:0.93rem !important;font-weight:700 !important;
    letter-spacing:0.08em !important;text-transform:uppercase !important;
    padding:0.82rem 2rem !important;border:none !important;
    border-radius:12px !important;cursor:pointer !important;
    transition:all .25s ease !important;
    box-shadow:0 8px 24px rgba(14,165,233,0.35) !important;
    margin-top:0.5rem !important;
}
.stButton > button:hover{
    background:linear-gradient(135deg,#0284c7,#38bdf8) !important;
    transform:translateY(-2px) !important;
    box-shadow:0 12px 30px rgba(14,165,233,0.52) !important;
}

/* RESULT CARD */
.result-card{
    background:linear-gradient(145deg,#080e1e,#0a1a2e);
    border:1px solid rgba(56,189,248,0.28);
    border-radius:18px;padding:2rem;
    position:relative;overflow:hidden;
}
.result-card::before{
    content:'';position:absolute;top:0;left:0;right:0;height:4px;
    background:linear-gradient(90deg,#0ea5e9,#38bdf8,#7dd3fc);
}
.result-price-lbl{font-size:0.67rem;font-weight:700;letter-spacing:0.14em;text-transform:uppercase;color:#38bdf8;margin-bottom:0.4rem;}
.result-price{font-family:'Space Grotesk',sans-serif;font-size:2.1rem;font-weight:700;color:#f0f9ff;line-height:1.1;}
.spec-row{display:flex;justify-content:space-between;align-items:center;padding:0.5rem 0;border-bottom:1px solid rgba(56,189,248,0.08);}
.spec-key{font-size:0.77rem;color:#475569;}
.spec-val{font-size:0.82rem;color:#bae6fd;font-weight:600;}
.insight-box{
    background:rgba(16,185,129,0.07);border:1px solid rgba(16,185,129,0.2);
    border-radius:10px;padding:0.85rem 1rem;margin-top:1.1rem;
    font-size:0.82rem;color:#6ee7b7;line-height:1.65;
}

/* MODEL CARD */
.model-card{background:linear-gradient(145deg,#080e1e,#0d1529);border:1px solid rgba(56,189,248,0.11);border-radius:14px;padding:1.5rem;}
.model-badge{display:inline-block;background:rgba(56,189,248,0.09);color:#38bdf8;font-size:0.67rem;font-weight:700;letter-spacing:0.1em;text-transform:uppercase;padding:0.2rem 0.65rem;border-radius:50px;margin-bottom:0.75rem;border:1px solid rgba(56,189,248,0.22);}
.model-stat{display:flex;justify-content:space-between;align-items:center;padding:0.52rem 0;border-bottom:1px solid rgba(255,255,255,0.04);}
.model-stat-key{font-size:0.79rem;color:#475569;}
.model-stat-val{font-size:0.84rem;font-weight:600;color:#7dd3fc;}

/* FOOTER */
.footer-card{
    background:linear-gradient(135deg,#060b18,#080e1e);
    border:1px solid rgba(56,189,248,0.1);
    border-radius:16px;padding:2.5rem;text-align:center;margin-top:3rem;
}
.footer-name{font-family:'Space Grotesk',sans-serif;font-size:1.1rem;font-weight:700;color:#e0f2fe;margin-bottom:0.4rem;}
.footer-detail{font-size:0.81rem;color:#334155;line-height:2;}

/* Streamlit overrides */
.stSelectbox > div > div{background:#0d1529!important;border:1px solid rgba(56,189,248,0.22)!important;border-radius:8px!important;color:#e2e8f0!important;}
div[data-testid="stSlider"] > div > div > div > div{background:#0ea5e9!important;}
hr{border-color:rgba(56,189,248,0.1)!important;margin:1.1rem 0!important;}
</style>
""", unsafe_allow_html=True)

# ============================================================
# LOAD MODEL & METADATA
# ============================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

@st.cache_resource
def load_model():
    model = joblib.load(os.path.join(BASE_DIR, 'car_price_model.pkl'))
    le    = joblib.load(os.path.join(BASE_DIR, 'label_encoder.pkl'))
    return model, le

@st.cache_data
def load_metadata():
    with open(os.path.join(BASE_DIR, 'model_metadata.json')) as f:
        return json.load(f)

MODEL_OK = False
try:
    model, le = load_model()
    meta      = load_metadata()
    MODEL_OK  = True
except FileNotFoundError as e:
    st.error(
        f"❌ **File model tidak ditemukan!**\n\n"
        f"Pastikan file berikut ada di folder yang sama dengan `app.py`:\n"
        f"- `car_price_model.pkl`\n"
        f"- `label_encoder.pkl`\n"
        f"- `model_metadata.json`\n\n"
        f"Detail: `{e}`"
    )
except Exception as e:
    st.error(f"❌ Error saat memuat model: `{e}`")

# ============================================================
# SIDEBAR — INPUT
# ============================================================
with st.sidebar:
    st.markdown("""
    <div style="font-family:'Space Grotesk',sans-serif;font-size:1.4rem;
                font-weight:700;color:#38bdf8;margin-bottom:0.2rem;">
        🔧 Spesifikasi Mobil
    </div>
    <div style="font-size:0.82rem;color:#ffffff;margin-bottom:1rem;line-height:1.6;">
        Atur parameter kendaraan lalu tekan <b>Prediksi Harga</b>.
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    engine_size = st.slider(
        "🔩 Engine Size (Liter)",
        min_value=1.0, max_value=6.0, value=2.5, step=0.1,
        help="Kapasitas mesin dalam liter"
    )
    horsepower = st.slider(
        "⚡ Horsepower (HP)",
        min_value=70, max_value=400, value=155, step=5,
        help="Tenaga mesin dalam horse power"
    )
    fuel_capacity = st.slider(
        "⛽ Fuel Capacity (Galon)",
        min_value=10.0, max_value=35.0, value=15.5, step=0.5,
        help="Kapasitas tangki bahan bakar"
    )
    fuel_efficiency = st.slider(
        "🌿 Fuel Efficiency (MPG)",
        min_value=10, max_value=50, value=28, step=1,
        help="Jarak tempuh per galon"
    )
    vehicle_type = st.selectbox(
        "🚗 Vehicle Type",
        options=["Passenger", "Car"],
        help="Passenger = Sedan/City Car | Car = SUV/Pickup"
    )

    st.markdown("---")
    st.markdown("""
    <div style="font-size:0.7rem;color:#ffffff;line-height:1.9;">
        <b style="color:#0ea5e9;">Panduan Segmen:</b><br>
        🔵 Economy : Engine 1.2–1.8L | 80–120 HP<br>
        🟢 Mid-Range: Engine 1.8–2.5L | 120–180 HP<br>
        🟣 Premium  : Engine 2.5–3.5L | 180–250 HP<br>
        🟠 Luxury   : Engine 3.5L+    | 250–400 HP
    </div>
    """, unsafe_allow_html=True)

    predict_btn = st.button("🚀 PREDIKSI HARGA", use_container_width=True)

# ============================================================
# HERO
# ============================================================
st.markdown("""
<div class="hero-wrap">
    <div class="hero-badge">🚗 Sains Data · CRISP-DM · Linear Regression</div>
    <h1 class="hero-title">Sistem Prediksi<br><span>Harga Mobil</span></h1>
    <p class="hero-sub">
        Platform Machine Learning untuk membantu perusahaan otomotif menentukan
        harga kendaraan yang tepat dan kompetitif berdasarkan data penjualan nyata di pasar.
    </p>
</div>
""", unsafe_allow_html=True)

st.markdown("""
<style>

.hero-sub{
    color:#B6C2D1;
    font-size:1.05rem;
    line-height:1.9;
}

</style>
""", unsafe_allow_html=True)

# ============================================================
# DASHBOARD METRICS
# ============================================================
st.markdown('<div class="section-title">📊 Dashboard Insight Pasar</div>', unsafe_allow_html=True)

if MODEL_OK:
    avg_price  = meta.get('avg_price',  27.0)
    total_data = meta.get('total_data', 157)
    top_car    = meta.get('top_car',    'Ford')
    top_sales  = meta.get('top_sales',  540.0)
    r2_val     = meta.get('r2_score',   0.96)
else:
    avg_price, total_data, top_car, top_sales, r2_val = 27.0, 157, 'Ford', 540.0, 0.96

st.markdown(f"""
<div class="metric-grid">
    <div class="metric-card mc-sky">
        <span class="metric-icon">🏆</span>
        <div class="metric-label">Brand Paling Laris</div>
        <div class="metric-value" style="font-size:1.5rem;">{top_car}</div>
        <div class="metric-sub">{top_sales:,.0f}K unit terjual</div>
    </div>
    <div class="metric-card mc-teal">
        <span class="metric-icon">💰</span>
        <div class="metric-label">Rata-rata Harga Pasar</div>
        <div class="metric-value">${avg_price:.1f}K</div>
        <div class="metric-sub">≈ Rp {avg_price*17500000:,.0f}</div>
    </div>
    <div class="metric-card mc-violet">
        <span class="metric-icon">📁</span>
        <div class="metric-label">Total Data Kendaraan</div>
        <div class="metric-value">{total_data}</div>
        <div class="metric-sub">sampel data latih</div>
    </div>
    <div class="metric-card mc-rose">
        <span class="metric-icon">🎯</span>
        <div class="metric-label">Akurasi Model (R²)</div>
        <div class="metric-value">{r2_val*100:.1f}%</div>
        <div class="metric-sub">variansi harga dijelaskan</div>
    </div>
</div>
""", unsafe_allow_html=True)

st.markdown("""
<style>

.metric-label{
    color:#94A3B8 !important;
    font-size:0.90rem;
    font-weight:600;
}

.metric-sub{
    color:#A8B3C7 !important;
    font-size:0.80rem;
    letter-spacing:0.03em;
}

</style>
""", unsafe_allow_html=True)

# ============================================================
# PREDICTION SECTION
# ============================================================
st.markdown('<div class="section-title">🔮 Prediksi Harga Kendaraan</div>', unsafe_allow_html=True)

col_form, col_result = st.columns([1.05, 1], gap="large")

st.markdown("""
<style>

.section-title{
    color:#A1AAB8;
    font-size:1.5rem;
    font-weight:700;
}

.form-hint{
    color:#B6C2D1;
    font-size:1.05rem;
    line-height:1.8;
}

</style>
""", unsafe_allow_html=True)

# ── Form (kiri) ──
with col_form:
    st.markdown("""
    <div class="form-panel">
        <div class="form-hint">
            Atur spesifikasi kendaraan menggunakan <strong>panel sidebar kiri</strong>,
            kemudian klik tombol <strong>🚀 Prediksi Harga</strong> untuk melihat
            estimasi harga beserta analisis segmen pasar.
        </div>
    """, unsafe_allow_html=True)

    st.markdown("**📋 Ringkasan Spesifikasi:**")
    c1, c2 = st.columns(2)
    with c1:
        st.metric("🔩 Engine Size",    f"{engine_size:.1f} L")
        st.metric("⛽ Fuel Capacity",  f"{fuel_capacity:.1f} Galon")
    with c2:
        st.metric("⚡ Horsepower",      f"{horsepower} HP")
        st.metric("🌿 Fuel Efficiency", f"{fuel_efficiency} MPG")
    st.metric("🚗 Vehicle Type", vehicle_type)
    st.markdown("</div>", unsafe_allow_html=True)

# ── Hasil prediksi (kanan) ──
with col_result:
    if predict_btn and MODEL_OK:
        # Encode vehicle type
        v_encoded = int(le.transform([vehicle_type])[0])

        input_data = pd.DataFrame({
            'Engine_size'    : [float(engine_size)],
            'Horsepower'     : [float(horsepower)],
            'Fuel_capacity'  : [float(fuel_capacity)],
            'Fuel_efficiency': [float(fuel_efficiency)],
            'Vehicle_type'   : [float(v_encoded)],
        })

        predicted_k   = float(model.predict(input_data)[0])
        predicted_usd = predicted_k * 1000
        predicted_idr = predicted_usd * 17500
        idr_fmt = "Rp {:,.0f}".format(predicted_idr).replace(",", ".")
        usd_fmt = "${:,.0f}".format(predicted_usd)

        # Segmentasi
        if predicted_k < 15:
            segment   = "Economy / Budget"
            seg_color = "#34d399"
            insight   = ("Kendaraan ini masuk segmen <b>ekonomi</b>. Ideal untuk pasar perkotaan "
                         "dan konsumen muda yang mengutamakan efisiensi biaya. "
                         "Strategi: tekan biaya produksi dan tawarkan garansi panjang.")
        elif predicted_k < 30:
            segment   = "Mid-Range / Family"
            seg_color = "#38bdf8"
            insight   = ("Segmen <b>menengah</b> adalah yang paling laris di pasar. Bersaing langsung "
                         "dengan Toyota Camry dan Honda Accord. "
                         "Strategi: tonjolkan fitur keselamatan dan efisiensi bahan bakar.")
        elif predicted_k < 50:
            segment   = "Premium / Upper-Mid"
            seg_color = "#a78bfa"
            insight   = ("Segmen <b>premium</b> menawarkan margin keuntungan tinggi. "
                         "Konsumen mengutamakan kenyamanan, teknologi, dan brand prestige. "
                         "Strategi: investasi pada interior berkualitas dan fitur connected-car.")
        else:
            segment   = "Luxury / High-End"
            seg_color = "#fbbf24"
            insight   = ("Segmen <b>luxury</b> memiliki pasar kecil namun sangat menguntungkan. "
                         "Kompetitor: BMW, Mercedes-Benz, Lexus. "
                         "Strategi: personalisasi produk dan layanan purna jual eksklusif.")

        st.markdown(f"""
        <div class="result-card">
            <div class="result-price-lbl">✦ Estimasi Harga Pasar Kendaraan</div>
            <div class="result-price">{idr_fmt}</div>
            <div style="font-size:1.15rem;color:#94A3B8;margin:0.35rem 0 0.2rem 0;">
                ≈ <strong style="color:#94A3B8ss;">{usd_fmt} USD</strong>
            </div>
            <div style="font-size:0.10rem;color:#CBD5E1;letter-spacing:0.05em;margin-bottom:0.9rem;">
                Kurs estimasi: Rp17.500 / USD
            </div>

            <span style="display:inline-block;background:rgba(255,255,255,1);
                color:#94A3B8;border:1px solid #94A3B8 55;
                font-size:0.67rem;font-weight:700;letter-spacing:0.1em;
                text-transform:uppercase;padding:0.2rem 0.65rem;
                border-radius:50px;margin-bottom:0.9rem;">
                {segment}
            </span>

            <hr>

            <div class="spec-row">
                <span class="spec-key">Engine Size</span>
                <span class="spec-val">{engine_size:.1f} Liter</span>
            </div>
            <div class="spec-row">
                <span class="spec-key">Horsepower</span>
                <span class="spec-val">{horsepower} HP</span>
            </div>
            <div class="spec-row">
                <span class="spec-key">Fuel Capacity</span>
                <span class="spec-val">{fuel_capacity:.1f} Galon</span>
            </div>
            <div class="spec-row">
                <span class="spec-key">Fuel Efficiency</span>
                <span class="spec-val">{fuel_efficiency} MPG</span>
            </div>
            <div class="spec-row" style="border:none;">
                <span class="spec-key">Vehicle Type</span>
                <span class="spec-val">{vehicle_type}</span>
            </div>

            <div class="insight-box">
                <strong>📌 Market Insight:</strong><br>{insight}
            </div>
        </div>
        """, unsafe_allow_html=True)

    elif predict_btn and not MODEL_OK:
        st.error("❌ Model tidak tersedia. Pastikan file `.pkl` ada di folder yang sama.")

    else:
        st.markdown("""
        <div style="
            background:linear-gradient(145deg,#080e1e,#0d1529);
            border:2px dashed rgba(56,189,248,0.18);
            border-radius:18px;padding:3.5rem 2rem;
            text-align:center;min-height:370px;
            display:flex;flex-direction:column;
            align-items:center;justify-content:center;">
            <div style="font-size:3.5rem;margin-bottom:1rem;opacity:0.35;">🚗</div>
            <div style="font-size:0.95rem;font-weight:700;color:#CBD5E1;margin-bottom:0.6rem;">
                Siap Memprediksi
            </div>
            <div style="font-size:0.8rem;color:#94A3B8;line-height:1.75;max-width:240px;">
                Atur spesifikasi kendaraan di
                <strong style="color:#94A3B8;">sidebar kiri</strong>,
                lalu tekan tombol
                <strong style="color:#93C5FD;">🚀 Prediksi Harga</strong>.
            </div>
        </div>
        """, unsafe_allow_html=True)

# ============================================================
# MODEL INFO & EVALUASI
# ============================================================
st.markdown('<div class="section-title">📈 Tentang Model & Evaluasi</div>', unsafe_allow_html=True)

if MODEL_OK:
    rmse_val = meta.get('rmse',      2.49)
    r2_pct   = meta.get('r2_score',  0.96) * 100
    n_train  = meta.get('n_training', 125)
    n_test   = meta.get('n_testing',  32)
else:
    rmse_val, r2_pct, n_train, n_test = 2.49, 96.1, 125, 32

col_m1, col_m2, col_m3 = st.columns(3)

with col_m1:
    st.markdown(f"""
    <div class="model-card">
        <div class="model-badge">Algoritma</div>
        <div style="font-family:'Space Grotesk',sans-serif;font-size:1.2rem;
                    font-weight:700;color:#B6C2D1;margin-bottom:0.8rem;">
            Linear Regression
        </div>
        <div class="model-stat">
            <span class="model-stat-key">Training Data</span>
            <span class="model-stat-val">{n_train} sampel (80%)</span>
        </div>
        <div class="model-stat">
            <span class="model-stat-key">Testing Data</span>
            <span class="model-stat-val">{n_test} sampel (20%)</span>
        </div>
        <div class="model-stat">
            <span class="model-stat-key">Dataset</span>
            <span class="model-stat-val">Car Sales</span>
        </div>
        <div class="model-stat" style="border:none;">
            <span class="model-stat-key">Framework</span>
            <span class="model-stat-val">scikit-learn</span>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("""
<style>

.model-stat-key{
    color:#9AA7B8 !important;
    font-size:0.90rem;
    font-weight:500;
}

.model-stat-val{
    color:#B0BCCB !important;
    font-size:0.90rem;
    font-weight:600;
}

</style>
""", unsafe_allow_html=True)
    
    st.markdown("""
<style>

.model-stat-val{
    color:#93C5FD !important;
    font-size:0.92rem;
    font-weight:600;
}

.target-blue{
    color:#93C5FD !important;
}

.r2-red{
    color:#D97777 !important;
}

</style>
""", unsafe_allow_html=True)

with col_m2:
    st.markdown(f"""
    <div class="model-card">
        <div class="model-badge">Metrik Evaluasi</div>
        <div style="text-align:center;padding:0.5rem 0 1.2rem 0;">
            <div style="font-family:'Space Grotesk',sans-serif;font-size:2.5rem;
                        font-weight:700;color:#D97777;">{r2_pct:.1f}%</div>
            <div style="font-size:0.68rem;color:#8693A5letter-spacing:0.1em;">R² SCORE</div>
        </div>
        <div class="model-stat">
            <span class="model-stat-key">RMSE</span>
            <span class="model-stat-val">${rmse_val:.3f}K</span>
        </div>
        <div class="model-stat" style="border:none;">
            <span class="model-stat-key">Rata-rata Error</span>
            <span class="model-stat-val">≈ ${rmse_val*1000:,.0f} USD</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

with col_m3:
    feat_html = "".join([
        f'<div class="model-stat"><span class="model-stat-key">✦ {f}</span></div>'
        for f in ['Engine Size (Liter)','Horsepower (HP)','Fuel Capacity (Galon)',
                  'Fuel Efficiency (MPG)','Vehicle Type']
    ])
    st.markdown(f"""
    <div class="model-card">
        <div class="model-badge">Fitur Prediktor (X)</div>
        <div style="margin-top:0.3rem;">
            {feat_html}
            <div class="model-stat" style="border:none;margin-top:0.4rem;">
                <span class="model-stat-key">Target (y)</span>
                <span class="model-stat-val">Price in $K</span>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("""
<style>

.footer-detail{
    color:#A8B3C7;
    font-size:0.92rem;
    line-height:1.8;
}

</style>
""", unsafe_allow_html=True)

# ============================================================
# FOOTER
# ============================================================
st.markdown("""
<div class="footer-card">
    <div style="font-size:2rem;margin-bottom:0.8rem;">🚗</div>
    <div class="footer-name">Shinvi Nur Najmil Jannah</div>
    <div class="footer-detail">
        NPM : 237006008<br>
        Program Studi Informatika · Universitas Siliwangi<br>
        Final Project · Mata Kuliah Sains Data · 2026
    </div>
    <div style="margin-top:1.5rem;font-size:0.66rem;color:#CDB5E1;
                letter-spacing:0.1em;text-transform:uppercase;">
        Built with Python · Scikit-learn · Streamlit · CRISP-DM Methodology
    </div>
</div>
""", unsafe_allow_html=True)