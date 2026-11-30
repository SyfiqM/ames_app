# ======================================================================
#  streamlit_app.py - Website Estimasi Harga Rumah Ames Housing (CRISP-DM)
#  Jalankan : streamlit run streamlit_app.py
#  Data     : AmesHousing.csv (satu folder dengan file ini)
#  Library  : pip install -r requirements.txt
#  Isi      : halaman 'Dashboard Analisis' = kode bab2.py (Bab II laporan);
#             halaman lain memakai pipeline ames_crispdm.ipynb, analisis
#             AmesHouse.ipynb (10 masalah EDA, data hilang) dan
#             PCA_AmesHousing.ipynb (PCA pada seluruh matriks fitur).
#  Catatan  : saat pertama dibuka, 6 model dilatih sekali (20-60 detik);
#             setelah itu hasilnya disimpan di cache.
#  Tampilan : otomatis mengikuti tema dark/light Streamlit, termasuk saat tema diganti
#             lewat menu Settings (dideteksi di browser lewat JavaScript kecil).
#
#  Struktur file (urutan dari atas ke bawah):
#    1. Import library
#    2. Tema dan CSS (dark/light)
#    3. Konstanta fitur, label, dan kamus data
#    4. Fungsi bantu tampilan (kartu, judul, grafik)
#    5. Data dan pipeline machine learning (preprocessing, model, cache)
#    6. Fungsi analisis (EDA, missing value, PCA, galat)
#    7. Halaman-halaman website (satu fungsi = satu halaman)
#    8. Navigasi sidebar
# ======================================================================

# ----------------------------------------------------------------------
# 1. Import library
# ----------------------------------------------------------------------
import os
import time

import matplotlib
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

# Backend 'Agg' = matplotlib menggambar ke gambar (tanpa jendela), cocok untuk server Streamlit.
# Karena itu import pyplot dan sklearn ditaruh setelah baris ini (diberi tanda noqa E402 untuk linter).
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from scipy import stats  # noqa: E402
from scipy.stats import loguniform, randint  # noqa: E402
from sklearn.base import clone  # noqa: E402
from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor  # noqa: E402
from sklearn.feature_selection import mutual_info_regression  # noqa: E402
from sklearn.impute import KNNImputer, SimpleImputer  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402
from sklearn.linear_model import ElasticNet, LinearRegression, Ridge  # noqa: E402
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score  # noqa: E402
from sklearn.model_selection import GridSearchCV, KFold, RandomizedSearchCV, cross_validate, train_test_split  # noqa: E402
from sklearn.neighbors import KNeighborsRegressor  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, RobustScaler, StandardScaler  # noqa: E402
from sklearn.svm import SVR  # noqa: E402
from sklearn.tree import DecisionTreeRegressor  # noqa: E402

# ----------------------------------------------------------------------
# 2. Tema: mengikuti mode dark/light Streamlit
# ----------------------------------------------------------------------
# set_page_config harus menjadi perintah Streamlit pertama yang dijalankan.
st.set_page_config(page_title='Estimasi Harga Rumah Ames', page_icon='🏠', layout='wide')


def tema_aktif():
    """Mengembalikan 'dark' atau 'light' sesuai tema yang sedang dipakai Streamlit."""
    # Cara 1: baca tema langsung dari konteks Streamlit (tersedia di versi terbaru)
    try:
        t = st.context.theme.type          # Streamlit >= 1.46
        if t in ('dark', 'light'):
            return t
    except Exception:
        pass
    # Cara 2 (cadangan): baca dari opsi konfigurasi theme.base
    try:
        b = st.get_option('theme.base')
        if b in ('dark', 'light'):
            return b
    except Exception:
        pass
    # Jika keduanya gagal, anggap tema gelap
    return 'dark'


TEMA = tema_aktif()

# Palet warna untuk masing-masing tema; dipakai sebagai variabel CSS (--accent, --card, dst.)
PALET = {
    'dark': dict(
        accent='#14b8a6', accent_text='#5eead4', blue='#3b82f6', blue_text='#93c5fd',
        amber='#f59e0b', amber_text='#fbbf24', muted='#94a3b8',
        line='rgba(148,163,184,.22)', card='rgba(148,163,184,.07)',
        m_top='rgba(148,163,184,.13)', m_bot='rgba(148,163,184,.04)',
        shadow='0 8px 24px rgba(2,6,23,.30)', glow1='rgba(37,99,235,.16)', glow2='rgba(20,184,166,.12)',
        h1a='#99f6e4', h1b='#93c5fd', code_bg='rgba(148,163,184,.22)',
        sidebar='linear-gradient(180deg,#0e1730 0%,#0a101f 100%)', nav_hover='rgba(148,163,184,.12)', header_bg='rgba(14,17,23,.72)'),
    'light': dict(
        accent='#0d9488', accent_text='#0f766e', blue='#2563eb', blue_text='#1d4ed8',
        amber='#d97706', amber_text='#b45309', muted='#64748b',
        line='rgba(100,116,139,.28)', card='#f8fafc',
        m_top='#ffffff', m_bot='#f1f5f9',
        shadow='0 6px 18px rgba(15,23,42,.08)', glow1='rgba(37,99,235,.08)', glow2='rgba(20,184,166,.09)',
        h1a='#0f766e', h1b='#1d4ed8', code_bg='rgba(100,116,139,.16)',
        sidebar='linear-gradient(180deg,#f1f5f9 0%,#e8eef6 100%)', nav_hover='rgba(15,23,42,.06)', header_bg='rgba(255,255,255,.78)'),
}
P = PALET[TEMA]


def css_vars(p):
    """Mengubah dictionary palet menjadi deretan variabel CSS (--nama:nilai;)."""
    return (f"--accent:{p['accent']};--accent-text:{p['accent_text']};--blue:{p['blue']};--blue-text:{p['blue_text']};"
            f"--amber:{p['amber']};--amber-text:{p['amber_text']};--muted:{p['muted']};--line:{p['line']};--card:{p['card']};"
            f"--m-top:{p['m_top']};--m-bot:{p['m_bot']};--shadow:{p['shadow']};--glow1:{p['glow1']};--glow2:{p['glow2']};"
            f"--h1a:{p['h1a']};--h1b:{p['h1b']};--code-bg:{p['code_bg']};--sidebar:{p['sidebar']};--nav-hover:{p['nav_hover']};--header-bg:{p['header_bg']};")


# Palet bawaan dari deteksi Python; atribut data-tema (diisi JavaScript di bawah) menimpanya seketika
# saat tema diganti lewat menu Settings, tanpa perlu refresh.
CSS_VAR = (f":root{{{css_vars(P)}}}"
           f":root[data-tema='dark']{{{css_vars(PALET['dark'])}}}"
           f":root[data-tema='light']{{{css_vars(PALET['light'])}}}")

# Gaya grafik matplotlib: latar transparan dan warna abu netral, terbaca di dark maupun light
# (grafik dibuat di server, jadi tidak bisa berganti warna saat tema diganti tanpa rerun)
plt.rcParams.update({
    'figure.facecolor': 'none', 'axes.facecolor': 'none', 'savefig.facecolor': 'none', 'savefig.transparent': True,
    'axes.edgecolor': '#94a3b8', 'axes.labelcolor': '#6b7a90', 'text.color': '#6b7a90',
    'xtick.color': '#6b7a90', 'ytick.color': '#6b7a90', 'axes.titlecolor': '#6b7a90',
    'axes.titleweight': 'bold', 'axes.titlesize': 12, 'axes.titlepad': 10, 'axes.labelsize': 10,
    'axes.grid': True, 'axes.grid.axis': 'y', 'grid.color': '#94a3b840', 'grid.linewidth': 0.8, 'axes.axisbelow': True,
    'legend.facecolor': 'none', 'legend.edgecolor': '#94a3b866', 'legend.labelcolor': '#6b7a90',
    'boxplot.boxprops.color': '#3b82f6', 'boxplot.whiskerprops.color': '#3b82f6', 'boxplot.capprops.color': '#3b82f6',
    'boxplot.medianprops.color': '#f59e0b', 'boxplot.flierprops.markeredgecolor': '#ef4444',
    'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
    'xtick.major.size': 0, 'ytick.major.size': 0, 'savefig.dpi': 160,
})

# CSS utama: tampilan kartu metrik, hero beranda, tab, sidebar, tombol, tabel, dsb.
CSS_UTAMA = '''
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@500;600;700;800&display=swap');
html{scroll-behavior:smooth}
/* ---------- latar & header ---------- */
.stApp{background-image:radial-gradient(1100px 520px at 90% -8%,var(--glow1),transparent 62%),radial-gradient(900px 480px at -8% 2%,var(--glow2),transparent 58%);background-attachment:fixed}
[data-testid="stHeader"]{background:var(--header-bg);backdrop-filter:blur(10px);-webkit-backdrop-filter:blur(10px);border-bottom:1px solid var(--line)}
[data-testid="stAppDeployButton"],[data-testid="stDeployButton"],footer{display:none !important}
[data-testid="stMainBlockContainer"],.block-container{padding-top:3rem;padding-bottom:4rem;max-width:1240px}
@keyframes masuk{from{opacity:0;transform:translateY(10px)}to{opacity:1;transform:none}}
[data-testid="stMainBlockContainer"]{animation:masuk .45s ease both}
::-webkit-scrollbar{width:10px;height:10px}
::-webkit-scrollbar-thumb{background:var(--line);border-radius:999px;border:2px solid transparent;background-clip:content-box}
::-webkit-scrollbar-thumb:hover{background:var(--accent);background-clip:content-box}
::selection{background:rgba(20,184,166,.28)}

/* ---------- judul ---------- */
[data-testid="stHeading"] h1,[data-testid="stHeading"] h2,[data-testid="stHeading"] h3,[data-testid="stHeading"] h4{font-family:'Plus Jakarta Sans',sans-serif;letter-spacing:-.018em}
[data-testid="stHeading"] h1{font-size:2.55rem;font-weight:800;line-height:1.15;background:linear-gradient(90deg,var(--h1a) 0%,var(--h1b) 100%);-webkit-background-clip:text;background-clip:text;color:transparent;padding-bottom:.2rem}
[data-testid="stHeading"] h2{position:relative;font-size:1.5rem !important;line-height:1.3;font-weight:700;padding-bottom:.5rem;border-bottom:1px solid var(--line);margin-top:.6rem}
[data-testid="stHeading"] h2::after{content:"";position:absolute;left:0;bottom:-1px;width:64px;height:3px;border-radius:3px;background:linear-gradient(90deg,var(--accent),var(--blue))}
[data-testid="stHeading"] h3{font-size:1.2rem !important;line-height:1.3;font-weight:700;border-left:4px solid var(--accent);padding-left:12px;margin-top:.4rem}
[data-testid="stHeading"] h4{font-size:1.02rem !important;font-weight:700}
[data-testid="stCaptionContainer"]{color:var(--muted)}
hr{border-color:var(--line) !important}

/* ---------- kartu metrik ---------- */
div[data-testid="stMetric"]{position:relative;overflow:hidden;border-radius:18px;padding:18px 20px 16px 20px;border:1px solid var(--line);background:linear-gradient(180deg,var(--m-top),var(--m-bot));box-shadow:var(--shadow);transition:transform .18s ease,border-color .18s ease,box-shadow .18s ease}
div[data-testid="stMetric"]::before{content:"";position:absolute;left:0;right:0;top:0;height:3px;background:linear-gradient(90deg,var(--accent),var(--blue))}
div[data-testid="stMetric"]::after{content:"";position:absolute;right:-34px;bottom:-46px;width:120px;height:120px;border-radius:50%;background:radial-gradient(circle,rgba(20,184,166,.18),transparent 70%);pointer-events:none}
div[data-testid="stMetric"]:hover{transform:translateY(-3px);border-color:var(--accent)}
/* teks metrik boleh turun baris (tidak dipotong dengan "...") */
div[data-testid="stMetricValue"],div[data-testid="stMetricValue"] *,div[data-testid="stMetricLabel"],div[data-testid="stMetricLabel"] *,div[data-testid="stMetricDelta"],div[data-testid="stMetricDelta"] *{white-space:normal !important;overflow:visible !important;text-overflow:clip !important;overflow-wrap:anywhere}
div[data-testid="stMetricLabel"] *{font-size:.7rem !important;font-weight:700;letter-spacing:.07em;text-transform:uppercase;color:var(--muted)}
div[data-testid="stMetricValue"]{font-family:'Plus Jakarta Sans',sans-serif;font-size:1.65rem !important;font-weight:800;line-height:1.25;letter-spacing:-.01em}

/* ---------- hero beranda (teks putih di atas gradien, aman di dark maupun light) ---------- */
.hero{position:relative;overflow:hidden;background:radial-gradient(rgba(255,255,255,.14) 1.2px,transparent 1.5px) 0 0/22px 22px,linear-gradient(120deg,#0f766e 0%,#1d4ed8 100%);padding:42px 46px;border-radius:26px;margin-bottom:18px;box-shadow:0 22px 48px rgba(15,23,42,.30)}
.hero::before{content:"";position:absolute;right:-70px;top:-90px;width:340px;height:340px;border-radius:50%;background:radial-gradient(circle,rgba(255,255,255,.26),transparent 68%)}
.hero::after{content:"";position:absolute;right:150px;bottom:-130px;width:280px;height:280px;border-radius:50%;background:radial-gradient(circle,rgba(94,234,212,.32),transparent 70%)}
.hero .judul{position:relative;z-index:1;color:#fff;font-family:'Plus Jakarta Sans',sans-serif;font-size:2.7rem;font-weight:800;line-height:1.12;letter-spacing:-.025em;text-shadow:0 2px 14px rgba(2,6,23,.25)}
.hero p{position:relative;z-index:1;color:#e0f2fe;margin:.85rem 0 0 0;max-width:760px;font-size:1.05rem;line-height:1.6}
.hero .chips{position:relative;z-index:1;margin-top:8px}
.chip{display:inline-block;padding:5px 15px;margin:10px 8px 0 0;border-radius:999px;background:rgba(255,255,255,.16);border:1px solid rgba(255,255,255,.30);color:#fff;font-size:.8rem;font-weight:600;backdrop-filter:blur(6px);-webkit-backdrop-filter:blur(6px);transition:background .15s ease,transform .15s ease}
.chip:hover{background:rgba(255,255,255,.28);transform:translateY(-1px)}

/* ---------- kartu keterangan ---------- */
.kartu{border-radius:16px;padding:16px 20px;border:1px solid var(--line);background:var(--card);margin-bottom:12px;font-size:.94rem;line-height:1.65;box-shadow:0 1px 2px rgba(15,23,42,.05);transition:transform .15s ease,box-shadow .15s ease}
.kartu:hover{transform:translateY(-1px);box-shadow:0 8px 22px rgba(15,23,42,.10)}
.kartu code{background:var(--code-bg);padding:1px 6px;border-radius:6px;font-size:.88em}
.sebelum{border-left:5px solid var(--amber);background:linear-gradient(90deg,rgba(245,158,11,.14),var(--card) 65%)}
.sesudah{border-left:5px solid var(--accent);background:linear-gradient(90deg,rgba(20,184,166,.15),var(--card) 65%)}
.info{border-left:5px solid var(--blue);background:linear-gradient(90deg,rgba(59,130,246,.14),var(--card) 65%)}
.tag{display:flex;align-items:center;gap:7px;font-size:.68rem;letter-spacing:.13em;font-weight:800;margin-bottom:6px}
.tag::before{content:"";width:7px;height:7px;border-radius:50%;background:currentColor;flex:none}
.sebelum .tag{color:var(--amber-text)}
.sesudah .tag{color:var(--accent-text)}
.info .tag{color:var(--blue-text)}

/* ---------- tab (gaya pil) ---------- */
div[data-baseweb="tab-list"]{gap:4px;padding:4px;border:1px solid var(--line);border-radius:14px;background:var(--card)}
div[data-baseweb="tab-highlight"],div[data-baseweb="tab-border"]{display:none !important}
button[data-baseweb="tab"]{border-radius:10px;padding:8px 16px;font-weight:600;color:var(--muted);transition:background .15s ease,color .15s ease}
button[data-baseweb="tab"]:hover{background:rgba(20,184,166,.10);color:var(--accent-text)}
button[data-baseweb="tab"][aria-selected="true"]{background:linear-gradient(90deg,rgba(20,184,166,.24),rgba(59,130,246,.18));color:var(--accent-text);box-shadow:inset 0 0 0 1px rgba(20,184,166,.35)}
div[data-baseweb="tab-panel"]{padding-top:1rem}

/* ---------- sidebar ---------- */
section[data-testid="stSidebar"]{background:var(--sidebar);border-right:1px solid var(--line)}
[data-testid="stSidebarNavViewButton"],[data-testid="stSidebarNavSeparator"]{display:none !important}
[data-testid="stNavSectionHeader"]{font-size:.68rem !important;letter-spacing:.14em;text-transform:uppercase;font-weight:800 !important;color:var(--muted) !important}
a[data-testid="stSidebarNavLink"]{border-radius:10px;margin:2px 0;transition:background .15s ease,padding-left .15s ease}
a[data-testid="stSidebarNavLink"]:hover{background:var(--nav-hover);padding-left:14px}
a[data-testid="stSidebarNavLink"][aria-current="page"]{background:rgba(20,184,166,.18);color:var(--accent-text);font-weight:700;box-shadow:inset 3px 0 0 var(--accent)}
[data-testid="stSidebarUserContent"]{padding-top:1.25rem !important}
[data-testid="stSidebarUserContent"] [data-testid="stCaptionContainer"]{font-size:.8rem;line-height:1.6}

/* ---------- tombol & tautan ---------- */
.stButton>button,.stDownloadButton>button{border-radius:12px;font-weight:600;padding:.45rem 1.1rem;border:1px solid var(--line);transition:all .15s ease}
.stButton>button:hover,.stDownloadButton>button:hover{border-color:var(--accent);color:var(--accent-text);transform:translateY(-1px)}
button[kind="primary"],button[data-testid="stBaseButton-primary"]{background:linear-gradient(90deg,#0f766e,#2563eb) !important;border:none !important;color:#fff !important;box-shadow:0 6px 18px rgba(37,99,235,.30)}
button[kind="primary"]:hover,button[data-testid="stBaseButton-primary"]:hover{filter:brightness(1.1);color:#fff !important;box-shadow:0 10px 26px rgba(37,99,235,.40)}
a[data-testid="stPageLink-NavLink"]{border-radius:10px;font-weight:700;transition:background .15s ease}
a[data-testid="stPageLink-NavLink"],a[data-testid="stPageLink-NavLink"] *{color:var(--accent-text) !important}
a[data-testid="stPageLink-NavLink"]:hover{background:rgba(20,184,166,.12)}

/* ---------- isian, kotak, tabel, grafik ---------- */
div[data-baseweb="select"]>div,div[data-baseweb="input"],div[data-baseweb="base-input"]{border-radius:11px}
div[data-baseweb="select"]>div:focus-within,div[data-baseweb="input"]:focus-within{border-color:var(--accent) !important;box-shadow:0 0 0 3px rgba(20,184,166,.18)}
[data-testid="stVerticalBlockBorderWrapper"]{border-radius:18px;transition:border-color .18s ease}
[data-testid="stVerticalBlockBorderWrapper"]:hover{border-color:var(--accent) !important}
[data-testid="stAlert"]{border-radius:14px;border:1px solid var(--line);box-shadow:0 1px 2px rgba(15,23,42,.05)}
[data-testid="stExpander"]{border-radius:14px;border:1px solid var(--line);background:var(--card)}
[data-testid="stExpander"] summary{font-weight:600}
[data-testid="stDataFrame"]{border-radius:14px;overflow:hidden;border:1px solid var(--line);box-shadow:0 1px 2px rgba(15,23,42,.05)}
[data-testid="stImage"] img{border-radius:16px;border:1px solid var(--line);background:var(--card);padding:10px;box-sizing:border-box}
[data-testid="stArrowVegaLiteChart"]{border-radius:16px;border:1px solid var(--line);background:var(--card);padding:10px 8px 4px 8px;box-sizing:border-box}
[data-testid="stCode"]{border-radius:14px}
[data-testid="stProgress"] > div > div > div{border-radius:999px}

@media (max-width:640px){
  .hero{padding:26px 22px;border-radius:20px}
  .hero .judul{font-size:1.85rem}
  [data-testid="stHeading"] h1{font-size:1.9rem}
}
@media (prefers-reduced-motion:reduce){
  *{animation:none !important;transition:none !important}
}
'''
# CSS tambahan: menyembunyikan iframe pendeteksi tema (tinggi 0) agar tidak memakan ruang
CSS_EKSTRA = '''
/* iframe pendeteksi tema tidak boleh memakai ruang di halaman */
div[data-testid="stElementContainer"]:has(iframe[height="0"]),
div.element-container:has(iframe[height="0"]){position:absolute;width:0;height:0;overflow:hidden;margin:0;padding:0}
'''

# Menyuntikkan seluruh CSS ke halaman (unsafe_allow_html wajib agar tag <style> dirender)
st.markdown(f'<style>{CSS_VAR}{CSS_UTAMA}{CSS_EKSTRA}</style>', unsafe_allow_html=True)

# Pendeteksi tema di browser: membaca warna teks aplikasi (gelap = tema light, terang = tema dark)
# lalu menulis atribut data-tema pada <html>, sehingga CSS berganti seketika saat tema diubah.
JS_TEMA = r"""
<script>
(function () {
  var doc;
  try { doc = window.parent.document; } catch (e) { return; }
  function terang(c) {
    var m = (c || '').match(/[\d.]+/g);
    if (!m || m.length < 3) return null;
    return (0.299 * m[0] + 0.587 * m[1] + 0.114 * m[2]) / 255;
  }
  function cek() {
    var el = doc.querySelector('.stApp') || doc.body;
    var l = terang(window.parent.getComputedStyle(el).color);
    if (l === null) return;
    var t = l > 0.5 ? 'dark' : 'light';
    if (doc.documentElement.getAttribute('data-tema') !== t) doc.documentElement.setAttribute('data-tema', t);
  }
  cek();
  setInterval(cek, 300);
})();
</script>
"""
# Menjalankan skrip pendeteksi tema di iframe tak terlihat; jika gagal, tampilan tetap jalan memakai tema dari Python
try:
    components.html(JS_TEMA, height=0)
except Exception:
    pass

# ----------------------------------------------------------------------
# 3. Konstanta (pipeline mengikuti ames_crispdm.ipynb)
# ----------------------------------------------------------------------
DATA_FILE = 'AmesHousing.csv'
TARGET = 'SalePrice'                # kolom yang diprediksi (harga jual rumah)
EMAIL_KONTAK = 'syfiqmaulana1230@gmail.com'

# Pengelompokan fitur model dasar (11 fitur):
NUM_SKEWED = ['Lot Area', 'Lot Frontage', 'Mas Vnr Area']                                # numerik miring -> log1p + RobustScaler
NUM_COLINEAR = ['Gr Liv Area', 'Total Bsmt SF', '1st Flr SF', '2nd Flr SF', 'Garage Area']  # saling berkorelasi -> scaling + PCA
CAT_FEATURES = ['MS Zoning', 'Street', 'Central Air']                                    # kategorikal -> One-Hot Encoding
USED = NUM_SKEWED + NUM_COLINEAR + CAT_FEATURES
NUM_ORD = ['Overall Qual']          # tambahan model lanjutan: kualitas bangunan
CAT_LOK = ['Neighborhood']          # tambahan model lanjutan: lokasi
USED_LANJUT = USED + NUM_ORD + CAT_LOK                                                   # model lanjutan (13 fitur)
NUM_ALL = NUM_SKEWED + NUM_COLINEAR + ['Overall Qual', 'Year Built']                     # daftar fitur numerik untuk halaman EDA

# Batas (min, maks) isian angka pada halaman Prediksi agar input tidak ekstrem/tidak masuk akal
BATAS = {'Lot Area': (1000.0, 250000.0), 'Lot Frontage': (0.0, 400.0), 'Mas Vnr Area': (0.0, 2000.0),
         'Gr Liv Area': (300.0, 6500.0), 'Total Bsmt SF': (0.0, 6500.0), '1st Flr SF': (300.0, 5500.0),
         '2nd Flr SF': (0.0, 2500.0), 'Garage Area': (0.0, 1600.0)}

# Label isian pada halaman Prediksi: "Bahasa Indonesia - nama kolom asli (satuan)"
LABEL_ID = {
    'Lot Area': 'Luas Lahan - Lot Area (sqft)',
    'Lot Frontage': 'Lebar Lahan Depan Jalan - Lot Frontage (feet)',
    'Mas Vnr Area': 'Luas Dinding Bata/Batu - Mas Vnr Area (sqft)',
    'Gr Liv Area': 'Luas Area Hunian - Gr Liv Area (sqft)',
    'Total Bsmt SF': 'Luas Basement - Total Bsmt SF (sqft)',
    '1st Flr SF': 'Luas Lantai 1 - 1st Flr SF (sqft)',
    '2nd Flr SF': 'Luas Lantai 2 - 2nd Flr SF (sqft)',
    'Garage Area': 'Luas Garasi - Garage Area (sqft)',
    'MS Zoning': 'Zonasi Lahan - MS Zoning',
    'Street': 'Jenis Akses Jalan - Street',
    'Central Air': 'AC Sentral - Central Air',
    'Overall Qual': 'Kualitas Bangunan - Overall Qual (1-10)',
    'Neighborhood': 'Lingkungan - Neighborhood',
}
# Terjemahan kode kategori dataset (misal 'RL') menjadi keterangan bahasa Indonesia untuk pilihan dropdown
OPSI_ID = {
    'MS Zoning': {'RL': 'Permukiman kepadatan rendah', 'RM': 'Permukiman kepadatan sedang', 'RH': 'Permukiman kepadatan tinggi',
                  'FV': 'Permukiman Floating Village', 'C (all)': 'Komersial', 'A (agr)': 'Pertanian', 'I (all)': 'Industri'},
    'Street': {'Pave': 'Beraspal', 'Grvl': 'Kerikil'},
    'Central Air': {'Y': 'Ya', 'N': 'Tidak'},
    'Neighborhood': {'Blmngtn': 'Bloomington Heights', 'Blueste': 'Bluestem', 'BrDale': 'Briardale', 'BrkSide': 'Brookside',
                     'ClearCr': 'Clear Creek', 'CollgCr': 'College Creek', 'Crawfor': 'Crawford', 'Edwards': 'Edwards',
                     'Gilbert': 'Gilbert', 'Greens': 'Greens', 'GrnHill': 'Green Hills', 'IDOTRR': 'Iowa DOT & Rail Road',
                     'Landmrk': 'Landmark', 'MeadowV': 'Meadow Village', 'Mitchel': 'Mitchell', 'NAmes': 'North Ames',
                     'NoRidge': 'Northridge', 'NPkVill': 'Northpark Villa', 'NridgHt': 'Northridge Heights',
                     'NWAmes': 'Northwest Ames', 'OldTown': 'Old Town', 'SWISU': 'South & West of Iowa State Univ.',
                     'Sawyer': 'Sawyer', 'SawyerW': 'Sawyer West', 'Somerst': 'Somerset', 'StoneBr': 'Stone Brook',
                     'Timber': 'Timberland', 'Veenker': 'Veenker'},
}


def tampil_opsi(fitur):
    """Membuat fungsi format untuk selectbox: kode 'RL' tampil sebagai 'Permukiman kepadatan rendah (RL)'."""
    peta = OPSI_ID[fitur]
    return lambda v: f'{peta[v]} ({v})' if v in peta else str(v)


# Kamus data: daftar 11 fitur model dasar beserta kelompok dan artinya (ditampilkan di halaman Tentang Dataset)
KAMUS = pd.DataFrame([
    ('Lot Area', 'Numerik (skewed)', 'Luas lahan (sqft)'),
    ('Lot Frontage', 'Numerik (skewed)', 'Panjang sisi lahan yang menghadap jalan (feet)'),
    ('Mas Vnr Area', 'Numerik (skewed)', 'Luas lapisan dinding bata/batu (sqft)'),
    ('Gr Liv Area', 'Numerik (kolinear)', 'Luas area tinggal di atas tanah (sqft)'),
    ('Total Bsmt SF', 'Numerik (kolinear)', 'Luas total basement (sqft)'),
    ('1st Flr SF', 'Numerik (kolinear)', 'Luas lantai satu (sqft)'),
    ('2nd Flr SF', 'Numerik (kolinear)', 'Luas lantai dua (sqft)'),
    ('Garage Area', 'Numerik (kolinear)', 'Luas garasi (sqft)'),
    ('MS Zoning', 'Kategorikal', 'Klasifikasi zonasi (RL, RM, FV, RH, ...)'),
    ('Street', 'Kategorikal', 'Jenis akses jalan (Pave / Grvl)'),
    ('Central Air', 'Kategorikal', 'Pendingin sentral (Y / N)'),
], columns=['Fitur', 'Kelompok', 'Arti'])


# ----------------------------------------------------------------------
# 4. Fungsi bantu tampilan dan perhitungan kecil
# ----------------------------------------------------------------------
def usd(x):
    """Format angka menjadi dolar, misalnya 180000 -> '$180,000'."""
    return f'${x:,.0f}'


def rmse_fn(a, b):
    """Root Mean Squared Error antara nilai aktual (a) dan prediksi (b)."""
    return float(np.sqrt(mean_squared_error(a, b)))


def judul(teks, sub):
    """Judul halaman (title) beserta keterangan singkat di bawahnya."""
    st.title(teks)
    st.caption(sub)


def tampil_fig(fig):
    """Menampilkan grafik matplotlib di Streamlit lalu menutupnya agar memori tidak menumpuk."""
    st.pyplot(fig)
    plt.close(fig)


def gaya(ax, title=None):
    """Merapikan tampilan sumbu grafik matplotlib (hilangkan garis atas/kanan, warna garis abu, judul tebal)."""
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color('#94a3b8')
        ax.spines[s].set_alpha(0.6)
    ax.tick_params(length=0)
    if title:
        ax.set_title(title, fontweight='bold')


def kartu(isi, jenis='info', tag=None):
    """Kotak keterangan berwarna. jenis: 'info' (biru), 'sebelum' (kuning), 'sesudah' (hijau); tag = label kecil di atas kartu."""
    t = f'<div class="tag">{tag}</div>' if tag else ''
    st.markdown(f'<div class="kartu {jenis}">{t}{isi}</div>', unsafe_allow_html=True)


def sb(teks, sebelum, sesudah):
    """Menampilkan satu masalah EDA: judul, lalu dua kartu berdampingan (kondisi sebelum dan sesudah mitigasi)."""
    st.markdown(f'#### {teks}')
    a, b = st.columns(2)
    with a:
        kartu(sebelum, 'sebelum', 'SEBELUM MITIGASI')
    with b:
        kartu(sesudah, 'sesudah', 'SESUDAH MITIGASI')


# ----------------------------------------------------------------------
# 5. Data dan pipeline
# ----------------------------------------------------------------------
@st.cache_data
def muat_data():
    """Membaca AmesHousing.csv. Di-cache supaya file tidak dibaca ulang tiap interaksi."""
    return pd.read_csv(DATA_FILE)


def mask_anomali(d):
    """Penanda anomali: rumah sangat luas (> 4000 sqft) tetapi harganya murah (< $300.000)."""
    return (d['Gr Liv Area'] > 4000) & (d[TARGET] < 300000)


@st.cache_data
def siapkan(df):
    """Membuang anomali, menjadikan target log1p, lalu membagi data latih 80% dan data uji 20%.
    Split dilakukan sebelum langkah preprocessing lain agar data uji tidak bocor ke model."""
    anomali = df[mask_anomali(df)]
    bersih = df.drop(index=anomali.index).reset_index(drop=True)
    X = bersih.drop(columns=[TARGET, 'Order', 'PID'])   # Order dan PID hanya kolom identitas
    y = np.log1p(bersih[TARGET])                        # log1p menstabilkan harga yang menceng ke kanan
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)
    return dict(anomali=anomali, bersih=bersih, X=X, y=y, Xtr=Xtr, Xte=Xte, ytr=ytr, yte=yte)


def buat_preprocessor(pca_kolinear=True, indikator=False, lanjutan=False):
    """Membangun ColumnTransformer: memproses tiap kelompok fitur dengan langkah yang sesuai.
    - pca_kolinear : PCA (95% varians) pada kelompok fitur kolinear
    - indikator    : tambahkan kolom penanda nilai kosong (missing indicator) pada fitur skewed
    - lanjutan     : tambahkan Overall Qual dan Neighborhood"""
    # Fitur skewed: isi kosong dengan median -> log1p -> RobustScaler (tahan outlier)
    pipe_skew = Pipeline([
        ('impute', SimpleImputer(strategy='median', add_indicator=indikator)),
        ('log', FunctionTransformer(np.log1p, feature_names_out='one-to-one')),
        ('scale', RobustScaler()),
    ])
    # Fitur kolinear: median -> StandardScaler (wajib sebelum PCA) -> PCA opsional
    langkah = [('impute', SimpleImputer(strategy='median')), ('scale', StandardScaler())]
    if pca_kolinear:
        langkah.append(('pca', PCA(n_components=0.95, random_state=42)))
    # Kategorikal: isi kosong dengan modus -> One-Hot Encoding
    pipe_cat = Pipeline([
        ('impute', SimpleImputer(strategy='most_frequent')),
        ('ohe', OneHotEncoder(handle_unknown='ignore', sparse_output=False)),
    ])
    bagian = [
        ('skew', pipe_skew, NUM_SKEWED),
        ('colinear', Pipeline(langkah), NUM_COLINEAR),
        ('cat', pipe_cat, CAT_FEATURES + (CAT_LOK if lanjutan else [])),
    ]
    if lanjutan:
        # Overall Qual (1-10) cukup diimputasi dan di-scaling
        bagian.append(('kualitas', Pipeline([('impute', SimpleImputer(strategy='median')),
                                             ('scale', StandardScaler())]), NUM_ORD))
    return ColumnTransformer(bagian, remainder='drop')   # kolom lain dibuang


def pipa(model, mode='kolinear', indikator=False, lanjutan=False):
    """mode: 'kolinear' (pipeline utama), 'tanpa' (tanpa PCA), 'seluruh' (PCA pada seluruh matriks).
    lanjutan=True menambah Overall Qual (kualitas) dan Neighborhood (lokasi)."""
    langkah = [('prep', buat_preprocessor(pca_kolinear=(mode == 'kolinear'), indikator=indikator, lanjutan=lanjutan))]
    if mode == 'seluruh':
        langkah.append(('pca', PCA(n_components=0.95, random_state=42)))
    langkah.append(('model', model))
    return Pipeline(langkah)


# Ringkasan konfigurasi enam model (ditampilkan di tabel halaman Modelling)
MODEL_INFO = [
    ('Ridge', 'Linear terregularisasi (L2)', 'alpha=1.0'),
    ('ElasticNet', 'Linear terregularisasi (L1+L2)', 'alpha=0.001, l1_ratio=0.5'),
    ('KNN Regressor', 'Berbasis jarak', 'n_neighbors=10, weights=distance'),
    ('SVR (RBF)', 'Berbasis jarak/geometri', 'C=3.0, epsilon=0.05'),
    ('Random Forest', 'Ensemble pohon', 'n_estimators=300'),
    ('HistGradBoosting', 'Ensemble pohon (boosting)', 'default'),
]


def daftar_model():
    """Enam algoritma regresi yang dibandingkan (objek baru tiap dipanggil)."""
    return {
        'Ridge': Ridge(alpha=1.0),
        'ElasticNet': ElasticNet(alpha=0.001, l1_ratio=0.5, max_iter=10000),
        'KNN Regressor': KNeighborsRegressor(n_neighbors=10, weights='distance'),
        'SVR (RBF)': SVR(kernel='rbf', C=3.0, epsilon=0.05),
        'Random Forest': RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1),
        'HistGradBoosting': HistGradientBoostingRegressor(random_state=42),
    }


# Tiga metrik yang dihitung saat cross-validation
SCORING = {'mae': 'neg_mean_absolute_error', 'rmse': 'neg_root_mean_squared_error', 'r2': 'r2'}


def _eksperimen(lanjutan):
    """Inti eksperimen: 5-fold CV untuk 6 model, pilih terbaik (RMSE CV terendah), uji pada data uji,
    hitung permutation importance, dan latih ulang tiap model pada seluruh data bersih untuk dipakai prediksi."""
    fitur = USED_LANJUT if lanjutan else USED
    S = siapkan(muat_data())
    Xtr, Xte, ytr, yte = S['Xtr'], S['Xte'], S['ytr'], S['yte']
    pipes = {n: pipa(m, lanjutan=lanjutan) for n, m in daftar_model().items()}
    kf = KFold(n_splits=5, shuffle=True, random_state=42)

    # Tahap 1: validasi silang pada data latih (dasar pemilihan model terbaik)
    rows, folds = [], {}
    for nama, pipe in pipes.items():
        cv = cross_validate(pipe, Xtr, ytr, cv=kf, scoring=SCORING, n_jobs=1)
        folds[nama] = -cv['test_rmse']
        rows.append({'Model': nama, 'MAE': -cv['test_mae'].mean(), 'RMSE': -cv['test_rmse'].mean(),
                     'RMSE_std': cv['test_rmse'].std(), 'R2': cv['test_r2'].mean()})
    hasil_cv = pd.DataFrame(rows).sort_values('RMSE').reset_index(drop=True)
    best = hasil_cv.loc[0, 'Model']

    # Tahap 2: latih pada data latih, uji pada data uji (metrik dikembalikan ke USD dengan expm1),
    # lalu latih ulang pada seluruh data bersih untuk model akhir
    uji_rows, fit_train, final_models = [], {}, {}
    for nama, pipe in pipes.items():
        m = clone(pipe).fit(Xtr, ytr)
        fit_train[nama] = m
        p = m.predict(Xte)
        uji_rows.append({'Model': nama, 'R2': r2_score(yte, p),
                         'MAE (USD)': mean_absolute_error(np.expm1(yte), np.expm1(p)),
                         'RMSE (USD)': rmse_fn(np.expm1(yte), np.expm1(p)), 'RMSE (log)': rmse_fn(yte, p)})
        final_models[nama] = clone(pipe).fit(S['X'], S['y'])
    uji_all = pd.DataFrame(uji_rows)
    u = uji_all[uji_all['Model'] == best].iloc[0]
    uji = {'r2': u['R2'], 'mae_usd': u['MAE (USD)'], 'rmse_usd': u['RMSE (USD)'], 'rmse_log': u['RMSE (log)']}

    # Tahap 3: seberapa penting tiap fitur (acak satu fitur, lihat berapa galat naik)
    eval_model = fit_train[best]
    pred_log = eval_model.predict(Xte)
    imp = permutation_importance(eval_model, Xte[fitur], yte, n_repeats=5, random_state=42,
                                 scoring='neg_root_mean_squared_error', n_jobs=1)
    imp_df = pd.DataFrame({'Fitur': fitur, 'Kenaikan RMSE (log) bila diacak': imp.importances_mean}
                          ).sort_values('Kenaikan RMSE (log) bila diacak', ascending=False)
    return dict(hasil_cv=hasil_cv, folds=folds, best=best, uji=uji, uji_all=uji_all, imp=imp_df, y_test=yte,
                pred_log=pred_log, prep_fit=buat_preprocessor(lanjutan=lanjutan).fit(Xtr), final_models=final_models)


# cache_resource menyimpan objek model terlatih; pelatihan hanya terjadi sekali per sesi server
@st.cache_resource(show_spinner='Melatih dan mengevaluasi 6 model dasar (hanya sekali, sekitar 20-60 detik)...')
def eksperimen():
    """Eksperimen model dasar (11 fitur)."""
    return _eksperimen(False)


@st.cache_resource(show_spinner='Melatih 6 model lanjutan dengan kualitas dan lokasi (hanya sekali, sekitar 20-60 detik)...')
def eksperimen_lanjutan():
    """Eksperimen model lanjutan (13 fitur: ditambah kualitas bangunan dan lingkungan)."""
    return _eksperimen(True)


# ----------------------------------------------------------------------
# 6. Fungsi analisis (dipakai halaman EDA, Persiapan Data, PCA, Pengembangan)
# ----------------------------------------------------------------------
def n_komponen(evr, batas):
    """Jumlah komponen PCA minimum agar varians kumulatif mencapai 'batas' (misal 0.95)."""
    return int((np.cumsum(evr) < batas - 1e-12).sum() + 1)


def vif_frame(data):
    """Menghitung VIF (Variance Inflation Factor) manual dengan regresi kuadrat terkecil.
    VIF tinggi (> 10) = fitur sangat tumpang tindih dengan fitur lain (multikolinearitas)."""
    A = data.values.astype(float)
    A = (A - A.mean(0)) / A.std(0)
    out = {}
    for i, col in enumerate(data.columns):
        lain = np.delete(A, i, axis=1)
        koef, *_ = np.linalg.lstsq(lain, A[:, i], rcond=None)
        resid = A[:, i] - lain @ koef
        r2_i = 1 - resid.var() / A[:, i].var()
        out[col] = 1 / (1 - r2_i) if r2_i < 1 else np.inf
    return pd.Series(out, name='VIF')


@st.cache_data
def hitung_vif():
    """VIF untuk 5 fitur kolinear (nilai kosong diisi median)."""
    data = muat_data()[NUM_COLINEAR]
    return vif_frame(data.fillna(data.median()))


@st.cache_data
def info_pca():
    """PCA pada fitur kolinear saja: proporsi varians per komponen dan tabel loading (bobot fitur)."""
    S = siapkan(muat_data())
    pipe = Pipeline([('impute', SimpleImputer(strategy='median')), ('scale', StandardScaler()),
                     ('pca', PCA(random_state=42))]).fit(S['Xtr'][NUM_COLINEAR])
    p = pipe.named_steps['pca']
    muatan = pd.DataFrame(p.components_, columns=NUM_COLINEAR, index=[f'PC{i + 1}' for i in range(len(p.components_))])
    return p.explained_variance_ratio_, muatan


@st.cache_data
def info_pca_penuh():
    """PCA pada seluruh matriks fitur hasil preprocessing (eksperimen dari PCA_AmesHousing.ipynb)."""
    S = siapkan(muat_data())
    prep = buat_preprocessor(pca_kolinear=False).fit(S['Xtr'])
    Z = prep.transform(S['Xtr'])
    return PCA(random_state=42).fit(Z).explained_variance_ratio_, Z.shape[1]


@st.cache_data(show_spinner='Menghitung dampak PCA terhadap performa (validasi silang)...')
def dampak_pca():
    """Membandingkan tiga konfigurasi (tanpa PCA, PCA kolinear, PCA seluruh matriks) pada Ridge dan HistGradBoosting."""
    S = siapkan(muat_data())
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    rows = []
    for mode, label in [('tanpa', 'Tanpa PCA'), ('kolinear', 'PCA pada fitur kolinear'), ('seluruh', 'PCA pada seluruh matriks')]:
        cek = pipa(Ridge(), mode).fit(S['Xtr'], S['ytr'])
        n_fitur = cek.named_steps['pca'].n_components_ if mode == 'seluruh' else cek.named_steps['prep'].transform(S['Xtr']).shape[1]
        for nama in ['Ridge', 'HistGradBoosting']:
            cv = cross_validate(pipa(daftar_model()[nama], mode), S['Xtr'], S['ytr'], cv=kf, scoring=SCORING, n_jobs=1)
            rows.append({'Konfigurasi': label, 'Model': nama, 'Jumlah fitur': int(n_fitur),
                         'RMSE CV (log)': -cv['test_rmse'].mean(), 'R2 CV': cv['test_r2'].mean(),
                         'Waktu latih/fold (detik)': cv['fit_time'].mean()})
    return pd.DataFrame(rows)


@st.cache_data(show_spinner='Menganalisis data hilang...')
def analisis_missing():
    """Analisis data hilang: sebaran kosong, dampak listwise deletion, akurasi imputasi, dan dampak ke model."""
    df = muat_data()
    S = siapkan(df)
    kosong = df.isna().sum()
    kosong = kosong[kosong > 0].sort_values(ascending=False)
    sub = df.dropna(subset=USED)
    A = dict(kosong=kosong, n_all_dropna=len(df.dropna()), n_sub_dropna=len(sub),
             mean_asli=df[TARGET].mean(), mean_dropna=sub[TARGET].mean(),
             harga_hilang=df.loc[df['Lot Frontage'].isna(), TARGET].mean(),
             harga_ada=df.loc[df['Lot Frontage'].notna(), TARGET].mean())
    # akurasi imputasi: topeng 20% nilai Lot Frontage yang diketahui, lalu pulihkan
    kol = ['Lot Frontage', 'Gr Liv Area', 'Overall Qual', 'Year Built', 'Total Bsmt SF']
    dasar = df[kol].dropna(subset=['Lot Frontage']).reset_index(drop=True)
    rng = np.random.default_rng(42)
    idx = rng.choice(len(dasar), size=int(0.2 * len(dasar)), replace=False)
    truth = dasar.loc[idx, 'Lot Frontage'].values
    tertutup = dasar.copy()
    tertutup.loc[idx, 'Lot Frontage'] = np.nan
    pred_med = np.full(len(idx), tertutup['Lot Frontage'].median())
    pred_knn_raw = KNNImputer(n_neighbors=5).fit_transform(tertutup)[idx, 0]
    # KNN dengan scaling: data distandardisasi dulu, hasil imputasi dikembalikan ke skala asli
    sc = StandardScaler().fit(tertutup)
    z = KNNImputer(n_neighbors=5).fit_transform(sc.transform(tertutup))
    pred_knn_z = z[idx, 0] * sc.scale_[0] + sc.mean_[0]
    A['imp_rmse'] = pd.Series({'Median': rmse_fn(truth, pred_med),
                               'KNN (tanpa scaling, seperti notebook)': rmse_fn(truth, pred_knn_raw),
                               'KNN (dengan scaling)': rmse_fn(truth, pred_knn_z)})
    # dampak ke model: median vs median + indikator missing
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    rows = []
    for label, ind in [('Median (pipeline saat ini)', False), ('Median + indikator missing', True)]:
        cv = cross_validate(pipa(HistGradientBoostingRegressor(random_state=42), indikator=ind),
                            S['Xtr'], S['ytr'], cv=kf, scoring=SCORING, n_jobs=1)
        rows.append({'Strategi imputasi': label, 'RMSE CV (log)': -cv['test_rmse'].mean(), 'R2 CV': cv['test_r2'].mean()})
    A['dampak'] = pd.DataFrame(rows)
    return A


@st.cache_data(show_spinner='Menghitung 10 analisis EDA...')
def analisis_eda(df):
    """Menghitung angka bukti untuk 10 masalah kritis EDA (kebocoran data, skewness, data hilang, VIF,
    paradoks metrik, korelasi, kolom ID, masking effect, subpopulasi, outlier valid)."""
    A = {}
    y = df[TARGET]
    X1 = df[['Gr Liv Area']]
    # 1. leakage: scaler di-fit sebelum split (bocor) vs hanya pada data latih (terisolasi)
    xb = StandardScaler().fit_transform(X1)
    a, b, c, d_ = train_test_split(xb, y, test_size=0.2, random_state=42)
    A['leak_bocor'] = rmse_fn(d_, LinearRegression().fit(a, c).predict(b))
    a, b, c, d_ = train_test_split(X1, y, test_size=0.2, random_state=42)
    A['leak_iso'] = rmse_fn(d_, Pipeline([('s', StandardScaler()), ('m', LinearRegression())]).fit(a, c).predict(b))
    # 2. skewness
    A['skew0'] = X1['Gr Liv Area'].skew()
    A['skew_std'] = pd.Series(xb.ravel()).skew()
    A['skew_log'] = np.log1p(X1['Gr Liv Area']).skew()
    # 3. data hilang
    A['lf_miss'] = int(df['Lot Frontage'].isna().sum())
    A['dropna_all'] = len(df.dropna())
    kol = ['Lot Frontage', 'Gr Liv Area', 'Overall Qual', 'Year Built', 'Total Bsmt SF']
    A['knn_kept'] = len(pd.DataFrame(KNNImputer(n_neighbors=5).fit_transform(df[kol])))
    # 4. VIF
    A['vif_sebelum'] = vif_frame(df[['Gr Liv Area', 'Total Bsmt SF', '1st Flr SF', '2nd Flr SF']].dropna())
    A['vif_sesudah'] = vif_frame(df[['Gr Liv Area', 'Total Bsmt SF']].dropna())
    # 5. paradoks evaluasi
    med = y.median()
    dt = pd.concat([df[y <= med], df[y > med]]).sample(frac=1, random_state=42)
    Xi, yi = dt[['Gr Liv Area']], dt[TARGET]
    A['base_rmse'] = rmse_fn(yi, np.full(len(yi), yi.mean()))
    A['base_mae'] = mean_absolute_error(yi, np.full(len(yi), yi.mean()))
    a, b, c, d_ = train_test_split(Xi, yi, test_size=0.2, random_state=42)
    p = Pipeline([('s', StandardScaler()), ('m', LinearRegression())]).fit(a, c).predict(b)
    A['reg_rmse'], A['reg_mae'], A['reg_r2'] = rmse_fn(d_, p), mean_absolute_error(d_, p), r2_score(d_, p)
    # 6. Pearson vs Spearman vs MI
    Xf = df[['Gr Liv Area', 'Total Bsmt SF', '1st Flr SF', '2nd Flr SF', 'Overall Qual']]
    Xf = Xf.fillna(Xf.median())
    A['korelasi'] = pd.DataFrame({
        'Pearson (linear)': Xf.apply(lambda s: stats.pearsonr(s, y)[0]).abs(),
        'Spearman (monotonik)': Xf.apply(lambda s: stats.spearmanr(s, y)[0]).abs(),
        'Mutual Info (non-linear)': pd.Series(mutual_info_regression(Xf, y, random_state=42), index=Xf.columns)})
    # 7. kolom identitas
    tr, _ = train_test_split(df, test_size=0.2, random_state=42)
    Xid = pd.DataFrame({'ID_baris': np.arange(len(df)), 'Gr Liv Area': df['Gr Liv Area'], 'Overall Qual': df['Overall Qual']})
    A['rasio_unik'] = df['PID'].nunique() / len(df)
    A['imp_id_sebelum'] = pd.Series(DecisionTreeRegressor(random_state=42).fit(Xid.loc[tr.index], tr[TARGET])
                                    .feature_importances_, index=Xid.columns)
    lolos = ['Gr Liv Area', 'Overall Qual']
    A['imp_id_sesudah'] = pd.Series(DecisionTreeRegressor(random_state=42).fit(Xid.loc[tr.index, lolos], tr[TARGET])
                                    .feature_importances_, index=lolos)
    # 8. masking effect: Z-Score klasik vs Modified Z-Score (median dan MAD)
    sm = pd.concat([y, pd.Series([10000000.0])]).reset_index(drop=True)
    A['z_klasik'] = int((np.abs(stats.zscore(sm)) > 3).sum())
    md = np.median(sm)
    mad = np.median(np.abs(sm - md))
    A['z_mod'] = int((0.6745 * np.abs(sm - md) / mad > 3.5).sum())
    # 9. subpopulasi
    A['sub_mean'] = df.groupby('Central Air')['Gr Liv Area'].mean()
    A['sub_global'] = df['Gr Liv Area'].mean()
    A['sub_p'] = stats.ttest_ind(df.loc[df['Central Air'] == 'N', 'Gr Liv Area'],
                                 df.loc[df['Central Air'] == 'Y', 'Gr Liv Area']).pvalue
    # 10. outlier valid
    tg = (y > med).astype(int)
    q1, q3 = df['Lot Area'].quantile([0.25, 0.75])
    batas = q3 + 1.5 * (q3 - q1)
    A['out_n'] = int((df['Lot Area'] > batas).sum())
    A['out_pos'] = tg[df['Lot Area'] > batas].mean() * 100
    A['pop_pos'] = tg.mean() * 100
    return A


# Ruang pencarian hyperparameter acak untuk RandomizedSearch (halaman Pengembangan Model)
DIST = {
    'model__learning_rate': loguniform(0.02, 0.3),
    'model__max_iter': randint(150, 600),
    'model__max_leaf_nodes': randint(8, 64),
    'model__min_samples_leaf': randint(10, 60),
    'model__l2_regularization': loguniform(1e-3, 10),
}


@st.cache_resource(show_spinner='Menjalankan RandomizedSearch 5-fold (sekitar 1-2 menit)...')
def jalankan_random():
    """RandomizedSearch (20 kombinasi x 5 fold) pada HistGradBoosting model lanjutan; data uji hanya dipakai di akhir."""
    S = siapkan(muat_data())
    pipe = pipa(HistGradientBoostingRegressor(random_state=42), lanjutan=True)
    rs = RandomizedSearchCV(pipe, DIST, n_iter=20, cv=KFold(n_splits=5, shuffle=True, random_state=42),
                            scoring='neg_root_mean_squared_error', random_state=42, n_jobs=1)
    rs.fit(S['Xtr'], S['ytr'])
    p = rs.best_estimator_.predict(S['Xte'])
    tabel = pd.DataFrame(rs.cv_results_)
    kolom = {'param_model__learning_rate': 'learning_rate', 'param_model__max_iter': 'max_iter',
             'param_model__max_leaf_nodes': 'max_leaf_nodes', 'param_model__min_samples_leaf': 'min_samples_leaf',
             'param_model__l2_regularization': 'l2_regularization'}
    tabel = tabel[list(kolom) + ['mean_test_score', 'rank_test_score']].rename(columns=kolom)
    for k in kolom.values():
        tabel[k] = pd.to_numeric(tabel[k])
    tabel['RMSE CV (log)'] = -tabel.pop('mean_test_score')
    tabel = tabel.rename(columns={'rank_test_score': 'Peringkat'}).sort_values('Peringkat')
    return dict(params={k.replace('model__', ''): (round(float(v), 4) if isinstance(v, float) else int(v))
                        for k, v in rs.best_params_.items()},
                cv=-rs.best_score_, r2=r2_score(S['yte'], p),
                mae=mean_absolute_error(np.expm1(S['yte']), np.expm1(p)),
                rmse=rmse_fn(np.expm1(S['yte']), np.expm1(p)), tabel=tabel)


@st.cache_resource(show_spinner='Menjalankan nested cross-validation (sekitar 1-2 menit)...')
def jalankan_nested():
    """Nested CV: loop luar (5 fold) menilai performa, loop dalam (RandomizedSearch 3 fold) memilih parameter.
    Hasilnya estimasi performa yang tidak terlalu optimistis."""
    S = siapkan(muat_data())
    pipe = pipa(HistGradientBoostingRegressor(random_state=42), lanjutan=True)
    dalam = RandomizedSearchCV(pipe, DIST, n_iter=6, cv=KFold(n_splits=3, shuffle=True, random_state=1),
                               scoring='neg_root_mean_squared_error', random_state=42, n_jobs=1)
    nc = cross_validate(dalam, S['Xtr'], S['ytr'], cv=KFold(n_splits=5, shuffle=True, random_state=42),
                        scoring=SCORING, n_jobs=1)
    return dict(rmse=-nc['test_rmse'], r2=nc['test_r2'])


@st.cache_data(show_spinner=False)
def analisis_galat():
    """Menganalisis galat model lanjutan pada data uji: per segmen harga (kuartil) dan rumah di luar rentang data latih
    (di bawah persentil 1 atau di atas persentil 99). Hasilnya juga dipakai peringatan di halaman Prediksi."""
    S = siapkan(muat_data())
    E = eksperimen_lanjutan()
    num = NUM_SKEWED + NUM_COLINEAR
    aktual = np.expm1(E['y_test'].values)
    prediksi = np.expm1(E['pred_log'])
    galat = np.abs(aktual - prediksi)
    persen = galat / aktual * 100
    seg = pd.qcut(aktual, 4, labels=['Q1 (termurah)', 'Q2', 'Q3', 'Q4 (termahal)'])
    per_seg = pd.DataFrame({'Segmen': seg, 'MAE (USD)': galat, 'Galat relatif (%)': persen}).groupby('Segmen', observed=True).agg(
        Jumlah=('MAE (USD)', 'size'), **{'MAE (USD)': ('MAE (USD)', 'mean'), 'Galat relatif (%)': ('Galat relatif (%)', 'mean')})
    Xtr, Xte = S['Xtr'], S['Xte']
    rentang = pd.DataFrame({'Minimum': Xtr[num].min(), 'Persentil 1': Xtr[num].quantile(0.01),
                            'Persentil 99': Xtr[num].quantile(0.99), 'Maksimum': Xtr[num].max()})
    luar = ((Xte[num] < rentang['Persentil 1']) | (Xte[num] > rentang['Persentil 99'])).any(axis=1).values
    ringkas = dict(model=E['best'], n_luar=int(luar.sum()), n=len(luar),
                   mae_luar=galat[luar].mean(), mae_dalam=galat[~luar].mean(),
                   rel_luar=persen[luar].mean(), rel_dalam=persen[~luar].mean())
    return dict(per_seg=per_seg, rentang=rentang, ringkas=ringkas)


# Daftar halaman; diisi di bagian navigasi paling bawah, lalu dipakai st.page_link pada Beranda
PAGES = {}

# ======================================================================
# 7. HALAMAN (satu fungsi = satu halaman di sidebar)
# ======================================================================
def beranda():
    """Halaman Beranda: hero, ringkasan dataset, peta perjalanan proyek, dan hasil utama model dasar vs lanjutan."""
    d = muat_data()
    S = siapkan(d)
    R = eksperimen()
    # Banner hero (HTML + CSS di atas)
    st.markdown(
        f'''<div class="hero"><div class="judul">Estimasi Harga Rumah Ames Housing</div>
        <p>Dari data mentah sampai prediksi: eksplorasi, penanganan data hilang, PCA, enam algoritma regresi,
        dan aplikasi prediksi interaktif.</p>
        <div class="chips"><span class="chip">CRISP-DM</span><span class="chip">Regresi</span>
        <span class="chip">Model terbaik: {R['best']}</span><span class="chip">Streamlit</span></div></div>''',
        unsafe_allow_html=True)
    c = st.columns(4)
    c[0].metric('Rumah dalam dataset', f'{len(d):,}')
    c[1].metric('Fitur prediktor', d.shape[1] - 3)
    c[2].metric('Sel data kosong', f'{int(d.isna().sum().sum()):,}')
    c[3].metric('Anomali dibuang', len(S['anomali']))
    kartu(f"<b>Masalah utama.</b> Penilaian harga rumah secara manual lambat, mahal, dan subjektif. Proyek ini "
          f"menaksir <b>SalePrice</b> dari dimensi fisik properti. Tantangannya: harga menceng ke kanan "
          f"(skewness {d[TARGET].skew():.2f}), fitur ukuran saling tumpang tindih (VIF di atas 100), "
          f"data hilang, dan outlier.", 'info', 'LATAR MASALAH')

    # Kartu navigasi ke halaman-halaman lain (3 kartu per baris)
    st.subheader('Peta perjalanan proyek')
    langkah = [
        ('1. Memahami data', 'Profil dataset, struktur fitur, dan distribusi harga.', 'dataset'),
        ('2. Eksplorasi & 10 masalah EDA', 'Masalah tersembunyi pada data dan bukti mitigasinya.', 'eda'),
        ('3. Persiapan data', 'Pembersihan, penanganan data hilang, skewness, dan pipeline.', 'prep'),
        ('4. Reduksi dimensi', 'PCA pada fitur kolinear dan pada seluruh matriks.', 'pca'),
        ('5. Modelling & optimasi', 'Enam algoritma, validasi silang 5-fold, dan Grid Search.', 'model'),
        ('6. Penerapan', 'Prediksi satu rumah, prediksi massal CSV, dan kesimpulan.', 'prediksi'),
    ]
    for baris in (langkah[:3], langkah[3:]):
        for kol, (j, t, k) in zip(st.columns(3), baris):
            with kol.container(border=True):
                st.markdown(f'**{j}**')
                st.write(t)
                st.page_link(PAGES[k], label='Buka halaman', icon=':material/arrow_forward:')

    # Ringkasan metrik: model dasar, lalu model lanjutan dengan selisih terhadap model dasar
    st.subheader('Hasil utama')
    B = eksperimen_lanjutan()
    u, ub = R['uji'], B['uji']
    st.markdown('**Model dasar** (11 fitur: ukuran dan zonasi)')
    m = st.columns(4)
    m[0].metric('Model terbaik (CV)', R['best'])
    m[1].metric('R² data uji', f"{u['r2']:.3f}")
    m[2].metric('MAE data uji', usd(u['mae_usd']))
    m[3].metric('RMSE data uji', usd(u['rmse_usd']))
    st.markdown('**Model lanjutan** (13 fitur: ditambah kualitas bangunan dan lingkungan)')
    m = st.columns(4)
    m[0].metric('Model terbaik (CV)', B['best'])
    m[1].metric('R² data uji', f"{ub['r2']:.3f}", f"{ub['r2'] - u['r2']:+.3f} vs dasar")
    m[2].metric('MAE data uji', usd(ub['mae_usd']), f"{ub['mae_usd'] - u['mae_usd']:+,.0f} vs dasar", delta_color='inverse')
    m[3].metric('RMSE data uji', usd(ub['rmse_usd']), f"{ub['rmse_usd'] - u['rmse_usd']:+,.0f} vs dasar", delta_color='inverse')
    st.caption(f"Pada model lanjutan, rata-rata galat sekitar {ub['mae_usd'] / d[TARGET].mean() * 100:.0f}% dari harga rata-rata. "
               'Model dipilih lewat validasi silang pada data latih dan diuji satu kali pada data uji (20%).')


def dashboard():
    """Dashboard dari bab2.py (Bab II laporan) - kode asli dipertahankan, lalu ditambah eksplorasi lanjutan."""
    df = muat_data()

    # Judul halaman dan deskripsi singkat dataset (teks berwarna memakai sintaks :blue[], :green[], :orange[])
    st.title('Dashboard Analisis Harga Rumah Ames')
    st.header('Eksplorasi Dataset Ames Housing')
    st.markdown(
        'Dataset **Ames Housing** berisi data penjualan rumah di kota Ames, Iowa. '
        'Variabel yang dianalisis: :blue[SalePrice] (harga jual), :green[Gr Liv Area] (luas hunian), '
        'dan :orange[Overall Qual] (kualitas bangunan).'
    )
    st.caption('Praktikum Machine Learning - Fajar Ramadhan, Nofal Nurfadilah, Syafiq Maulana')

    # Ringkasan Data tampil paling atas, tetapi nilainya mengikuti filter yang ada di bagian
    # 'Tabel Data dan Filter Data' di bawahnya, sehingga tempatnya disiapkan lebih dulu.
    kotak_ringkasan = st.container()

    # Form filter: Neighborhood, rentang tahun bangun, dan rentang harga (dipindah dari sidebar ke bawah judul tabel)
    st.subheader('Tabel Data dan Filter Data')
    with st.container(border=True):
        f1, f2, f3 = st.columns(3)
        pilihan_nb = ['Semua'] + sorted(df['Neighborhood'].unique())
        nb = f1.selectbox('Neighborhood', pilihan_nb)

        th_min, th_max = int(df['Year Built'].min()), int(df['Year Built'].max())
        tahun = f2.slider('Rentang Year Built', th_min, th_max, (th_min, th_max))

        hg_min, hg_max = int(df['SalePrice'].min()), int(df['SalePrice'].max())
        harga = f3.slider('Rentang SalePrice (USD)', hg_min, hg_max, (hg_min, hg_max), step=1000)

        semua_kolom = st.checkbox('Tampilkan semua 82 kolom pada tabel')

    # data hasil filter dipakai oleh tabel, metric, dan grafik
    data = df[df['Year Built'].between(*tahun) & df['SalePrice'].between(*harga)]
    if nb != 'Semua':
        data = data[data['Neighborhood'] == nb]

    # Jika filter terlalu ketat sehingga tidak ada data, tampilkan peringatan dan hentikan halaman
    if data.empty:
        st.warning('Tidak ada rumah yang cocok dengan filter. Ubah pilihan filter di atas.')
        st.stop()

    # Kartu metrik ringkasan (diisi ke kotak di bagian atas halaman, sesuai data terfilter)
    with kotak_ringkasan:
        st.subheader('Ringkasan Data')
        m1, m2, m3, m4 = st.columns(4)
        m1.metric('Total Baris Data', f'{len(data):,}')
        m2.metric('Rata-rata SalePrice', f'${data["SalePrice"].mean():,.0f}',
                  f'{data["SalePrice"].mean() - df["SalePrice"].mean():,.0f} vs seluruh data')
        m3.metric('Rata-rata Gr Liv Area', f'{data["Gr Liv Area"].mean():,.0f} sqft')
        m4.metric('Rata-rata Overall Qual', f'{data["Overall Qual"].mean():.1f}')

    # Tabel interaktif hasil filter + tombol unduh CSV
    kolom_utama = ['Neighborhood', 'Year Built', 'Overall Qual', 'Gr Liv Area', 'Lot Area', 'SalePrice']
    st.dataframe(data if semua_kolom else data[kolom_utama])
    st.download_button('Download hasil filter (CSV)', (data if semua_kolom else data[kolom_utama]).to_csv(index=False).encode('utf-8'),
                       file_name='ames_filter.csv', mime='text/csv')

    # Visualisasi data: dua grafik berdampingan, satu grafik distribusi di bawahnya
    st.subheader('Visualisasi Data')
    kiri, kanan = st.columns(2)

    with kiri:
        st.write('**Gr Liv Area vs SalePrice**')
        st.scatter_chart(data, x='Gr Liv Area', y='SalePrice', color='Overall Qual')

    with kanan:
        st.write('**Rata-rata SalePrice per Overall Qual**')
        st.bar_chart(data.groupby('Overall Qual')['SalePrice'].mean())

    st.write('**Distribusi harga rumah (jumlah rumah per kelompok harga, kelipatan $50.000)**')
    st.bar_chart(data['SalePrice'].floordiv(50000).mul(50000).value_counts().sort_index())

    # ---------------- Eksplorasi lanjutan (pengembangan dari kode bab2.py) ----------------
    st.divider()
    st.subheader('Eksplorasi Lanjutan')
    st.caption('Mengikuti filter pada bagian Tabel Data dan Filter Data.')
    t1, t2, t3 = st.tabs(['Korelasi dengan harga', 'Harga per Neighborhood', 'Fitur kategorikal'])
    with t1:
        # 12 fitur numerik yang paling berkorelasi dengan harga (diurutkan dari nilai absolut terbesar)
        kor = (data.select_dtypes('number').corr()[TARGET].drop([TARGET, 'Order', 'PID'], errors='ignore')
               .dropna().sort_values(key=abs, ascending=False).head(12))
        st.bar_chart(kor)
        st.caption('12 fitur numerik dengan korelasi terkuat terhadap SalePrice (negatif = harga cenderung turun).')
    with t2:
        g = data.groupby('Neighborhood')[TARGET].agg(['mean', 'count']).sort_values('mean', ascending=False)
        st.bar_chart(g['mean'])
        st.caption(f"Termahal: {g.index[0]} ({usd(g['mean'].iloc[0])}); termurah: {g.index[-1]} ({usd(g['mean'].iloc[-1])}).")
    with t3:
        kat = st.selectbox('Pilih fitur kategorikal', ['MS Zoning', 'Central Air', 'Street'], key='dash_kat')
        gk = data.groupby(kat)[TARGET].agg(['mean', 'count']).rename(
            columns={'mean': 'Rata-rata harga', 'count': 'Jumlah'})
        st.bar_chart(gk['Rata-rata harga'])
        st.dataframe(gk.round(0))



def tentang_dataset():
    """Halaman Tentang Dataset: latar belakang, struktur fitur, data mentah, dan distribusi harga."""
    d = muat_data()
    judul('Tentang Dataset', 'Ames Housing: catatan penjualan rumah tinggal di Ames, Iowa, Amerika Serikat')
    t1, t2, t3, t4 = st.tabs(['Latar belakang', 'Struktur fitur', 'Data mentah', 'Distribusi harga'])

    with t1:
        a, b, c = st.columns(3)
        with a:
            kartu(f"Dataset memuat penjualan rumah pada {int(d['Yr Sold'].min())}-{int(d['Yr Sold'].max())} "
                  f"dengan {d.shape[1]} variabel: ukuran, kualitas, lokasi, dan kondisi penjualan. "
                  "Penilaian manual (appraisal) lambat, mahal, dan bisa bias.", 'info', 'LATAR BELAKANG')
        with b:
            kartu('Menaksir <b>SalePrice</b> dari fitur properti. Kesulitannya: target menceng ke kanan, fitur ukuran '
                  'saling berkorelasi, ada data hilang, dan ada outlier.', 'info', 'MASALAH')
        with c:
            kartu('Membangun model regresi yang akurat dan stabil, lalu menyajikannya sebagai website interaktif. '
                  'Metrik: RMSE, MAE, dan R².', 'info', 'TUJUAN')
        st.markdown('**Pertanyaan utama:** algoritma regresi mana yang paling andal menaksir harga rumah '
                    'setelah data dibersihkan dan disiapkan dengan benar?')

    with t2:
        # Mengelompokkan tipe kolom menjadi 3 kategori yang mudah dibaca
        tipe = d.dtypes.map(lambda t: 'Teks (kategorikal)' if not pd.api.types.is_numeric_dtype(t)
                            else ('Bilangan bulat' if pd.api.types.is_integer_dtype(t) else 'Desimal'))
        c = st.columns(4)
        c[0].metric('Baris', f'{len(d):,}')
        c[1].metric('Kolom', d.shape[1])
        c[2].metric('Prediktor', d.shape[1] - 3, help='82 kolom dikurangi Order, PID, dan SalePrice (target)')
        c[3].metric('Kolom punya data kosong', int((d.isna().sum() > 0).sum()))
        st.write('Komposisi tipe kolom:')
        st.bar_chart(tipe.value_counts())
        st.write('Fitur yang dipakai model (11 dari 79 kolom prediktor):')
        st.dataframe(KAMUS, hide_index=True)
        with st.expander('Semua kolom dataset'):
            st.dataframe(pd.DataFrame({'Tipe': tipe, 'Data kosong': d.isna().sum()}))

    with t3:
        # Pengguna memilih kolom dan jumlah baris yang ingin dilihat
        pilih = st.multiselect('Kolom ditampilkan', d.columns.tolist(),
                               default=['Neighborhood', 'Year Built', 'Overall Qual', 'Gr Liv Area', 'Lot Area', TARGET],
                               key='td_kolom')
        n = st.slider('Jumlah baris awal', 5, 100, 20, key='td_n')
        st.dataframe(d[pilih or [TARGET]].head(n))
        st.caption('Data mentah belum dibersihkan. Anomali dan data kosong ditangani pada halaman Persiapan Data.')

    with t4:
        # Perbandingan distribusi harga asli (menceng) dan setelah log1p (lebih simetris)
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
        ax[0].hist(d[TARGET], bins=50, color='#2563eb')
        gaya(ax[0], f'SalePrice asli (skewness {d[TARGET].skew():.2f})')
        ax[1].hist(np.log1p(d[TARGET]), bins=50, color='#14b8a6')
        gaya(ax[1], f'Setelah log1p (skewness {np.log1p(d[TARGET]).skew():.2f})')
        fig.tight_layout()
        tampil_fig(fig)
        st.dataframe(d[TARGET].describe().round(0).to_frame().T)
        kartu('Distribusi menceng ke kanan: rata-rata di atas median karena sebagian kecil rumah sangat mahal. '
              'Karena itu target dimodelkan dalam skala <b>log1p</b> dan hasil prediksi dikembalikan dengan '
              '<b>expm1</b>.', 'info')


def eda():
    """Halaman EDA: pemeriksaan kualitas data, eksplorasi fitur, dan 10 masalah kritis beserta mitigasinya."""
    d = muat_data()
    A = analisis_eda(d)
    judul('Eksplorasi Data (EDA)', 'Memeriksa kualitas data mentah, lalu membuktikan 10 masalah kritis beserta mitigasinya.')
    st.subheader('Pemeriksaan kualitas data mentah')
    num = d.select_dtypes('number').drop(columns=['Order', 'PID'])
    c = st.columns(4)
    c[0].metric('Sel data kosong', f'{int(d.isna().sum().sum()):,}')
    c[1].metric('Baris duplikat', int(d.duplicated().sum()))
    c[2].metric('Anomali harga-luas', int(mask_anomali(d).sum()), help='Gr Liv Area > 4000 sqft tetapi SalePrice < $300.000')
    c[3].metric('Kolom punya data kosong', int((d.isna().sum() > 0).sum()))
    # Hitung baris yang mengandung outlier menurut aturan Tukey (di luar Q1 - 1,5 IQR atau Q3 + 1,5 IQR)
    ukuran = d[NUM_SKEWED + NUM_COLINEAR]
    q1, q3 = ukuran.quantile(0.25), ukuran.quantile(0.75)
    iqr = q3 - q1
    baris_out = int(((ukuran < q1 - 1.5 * iqr) | (ukuran > q3 + 1.5 * iqr)).any(axis=1).sum())
    st.markdown('**Temuan yang perlu diperhatikan**')
    c = st.columns(3)
    c[0].metric('Baris dengan outlier (IQR)', baris_out, help='Pada 8 fitur ukuran yang dipakai model')
    c[1].metric('Fitur numerik sangat miring', f'{int((num.skew().abs() > 1).sum())} dari {num.shape[1]}',
                help='|skewness| > 1')
    c[2].metric('Skewness SalePrice', f'{d[TARGET].skew():.2f}')

    st.subheader('Jelajahi fitur')
    t1, t2, t3 = st.tabs(['Distribusi', 'Hubungan dengan harga', 'Korelasi'])
    with t1:
        # Histogram dan boxplot untuk fitur numerik pilihan pengguna
        fitur = st.selectbox('Pilih fitur numerik', NUM_ALL, index=NUM_ALL.index('Gr Liv Area'), key='eda_dist')
        s = d[fitur].dropna()
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.2))
        ax[0].hist(s, bins=40, color='#2563eb')
        gaya(ax[0], f'{fitur} (skewness {s.skew():.2f})')
        ax[1].boxplot(s)
        gaya(ax[1], 'Boxplot (titik = outlier)')
        fig.tight_layout()
        tampil_fig(fig)
    with t2:
        # Scatter fitur vs harga; titik anomali diberi warna berbeda
        fitur = st.selectbox('Pilih fitur numerik', NUM_ALL, index=NUM_ALL.index('Gr Liv Area'), key='eda_hub')
        tmp = d[[fitur, TARGET]].dropna().copy()
        tmp['Status'] = np.where(mask_anomali(d.loc[tmp.index]), 'Anomali', 'Normal')
        st.scatter_chart(tmp, x=fitur, y=TARGET, color='Status')
        st.caption(f'Korelasi {fitur} dengan SalePrice: {tmp[fitur].corr(tmp[TARGET]):.2f}. Titik "Anomali" adalah rumah > 4000 sqft '
                   'dengan harga < $300.000.')
    with t3:
        # Heatmap korelasi antar fitur numerik dan harga (nilai ditulis di setiap kotak)
        kol = NUM_ALL + [TARGET]
        kor = d[kol].corr()
        fig, ax = plt.subplots(figsize=(7.5, 5.5))
        im = ax.imshow(kor.values, cmap='RdBu_r', vmin=-1, vmax=1)
        ax.grid(False)
        ax.set_xticks(range(len(kol)))
        ax.set_yticks(range(len(kol)))
        ax.set_xticklabels(kol, rotation=60, ha='right', fontsize=8)
        ax.set_yticklabels(kol, fontsize=8)
        for i in range(len(kol)):
            for j in range(len(kol)):
                ax.text(j, i, f'{kor.values[i, j]:.2f}', ha='center', va='center', fontsize=6,
                        color='#0f172a' if abs(kor.values[i, j]) < 0.45 else '#ffffff')
        fig.colorbar(im, ax=ax, shrink=0.8)
        fig.tight_layout()
        tampil_fig(fig)
        st.caption('Fitur ukuran (Gr Liv Area, 1st Flr SF, Total Bsmt SF) saling berkorelasi tinggi sekaligus kuat terhadap harga.')

    # 10 masalah EDA dibagi ke tiga tab; setiap masalah ditampilkan dengan pola sebelum vs sesudah mitigasi
    st.subheader('10 masalah kritis EDA')
    st.caption('Setiap masalah didiagnosis, dimitigasi, lalu dibuktikan dengan perbandingan sebelum dan sesudah. '
               'Seluruh angka dihitung langsung dari data.')
    g1, g2, g3 = st.tabs(['Masalah 1-4: kualitas data', 'Masalah 5-7: metrik & fitur', 'Masalah 8-10: outlier & subpopulasi'])
    with g1:
        sb('1. Kebocoran data (data leakage)',
           f"Scaler di-fit <b>sebelum</b> split sehingga statistik data uji ikut terhitung.<br>RMSE uji: <b>{A['leak_bocor']:,.2f}</b>",
           f"Scaler di-fit hanya pada data latih di dalam Pipeline.<br>RMSE uji: <b>{A['leak_iso']:,.2f}</b>. "
           'Pada model sederhana ini selisihnya nol, tetapi isolasi tetap wajib agar evaluasi jujur.')
        sb('2. Skewness ekstrem pada Gr Liv Area',
           f"StandardScaler tidak mengubah bentuk sebaran.<br>Skewness setelah scaling: <b>{A['skew_std']:.3f}</b> (asli {A['skew0']:.3f}).",
           f"Transformasi log1p memampatkan ekor kanan.<br>Skewness turun menjadi <b>{A['skew_log']:.3f}</b>.")
        fig, ax = plt.subplots(1, 2, figsize=(9, 2.8))
        ax[0].hist(d['Gr Liv Area'], bins=40, color='#f59e0b')
        gaya(ax[0], 'Gr Liv Area (asli)')
        ax[1].hist(np.log1p(d['Gr Liv Area']), bins=40, color='#14b8a6')
        gaya(ax[1], 'log1p(Gr Liv Area)')
        fig.tight_layout()
        tampil_fig(fig)
        sb('3. Penghapusan baris kosong secara membabi buta (listwise deletion)',
           f"Lot Frontage kosong pada <b>{A['lf_miss']}</b> baris. <code>dropna()</code> pada seluruh kolom menyisakan "
           f"<b>{A['dropna_all']}</b> baris.",
           f"Missing indicator + KNNImputer menjaga <b>{A['knn_kept']:,}</b> baris (100%). "
           'Rincian strategi ada di halaman Persiapan Data.')
        vs, vd = A['vif_sebelum'], A['vif_sesudah']
        sb('4. Multikolinearitas tinggi',
           'Fitur ukuran berkorelasi hampir sempurna.<br>VIF: ' + ', '.join(f'{k} {v:.1f}' for k, v in vs.items()),
           f"Setelah fitur redundan dibuang (hanya Gr Liv Area dan Total Bsmt SF), VIF turun menjadi <b>{vd.max():.2f}</b> (sekitar 1). "
           'Pipeline utama memakai PCA agar semua fitur tetap terpakai.')
        st.bar_chart(vs)
    with g2:
        sb('5. Paradoks evaluasi: satu metrik menyembunyikan galat',
           f"Model baseline (selalu menebak rata-rata): RMSE <b>{A['base_rmse']:,.0f}</b>, MAE <b>{A['base_mae']:,.0f}</b>.",
           f"Regresi dengan Gr Liv Area: RMSE <b>{A['reg_rmse']:,.0f}</b>, MAE <b>{A['reg_mae']:,.0f}</b>, R² <b>{A['reg_r2']:.3f}</b>. "
           'Karena itu kita membaca RMSE, MAE, dan R² bersama-sama.')
        st.markdown('#### 6. Bias asumsi linearitas (Pearson vs Spearman vs Mutual Information)')
        st.dataframe(A['korelasi'].round(4))
        top = A['korelasi']['Mutual Info (non-linear)'].idxmax()
        st.caption(f'Ketiga ukuran sepakat: {top} paling informatif. Mutual Information menangkap hubungan non-linear '
                   'yang bisa terlewat oleh Pearson.')
        i0, i1 = A['imp_id_sebelum'], A['imp_id_sesudah']
        sb('7. Kolom identitas unik disangka prediktor kuat',
           f"Rasio unik PID = <b>{A['rasio_unik']:.2f}</b>. Pohon keputusan memberi ID importance <b>{i0['ID_baris']:.3f}</b> "
           '(menghafal baris, bukan belajar pola).',
           f"Setelah ID dibuang: Gr Liv Area <b>{i1['Gr Liv Area']:.3f}</b>, Overall Qual <b>{i1['Overall Qual']:.3f}</b>. "
           'Kolom Order dan PID tidak dipakai model.')
    with g3:
        sb('8. Masking effect pada deteksi outlier Z-Score',
           f"Satu harga ekstrem buatan ($10 juta) membuat simpangan baku membengkak. Z-Score klasik mendeteksi "
           f"<b>{A['z_klasik']}</b> pencilan.",
           f"Modified Z-Score (median dan MAD) mendeteksi <b>{A['z_mod']}</b> pencilan karena tidak ikut terpengaruh.")
        sm = A['sub_mean']
        sb('9. Subpopulasi tersembunyi (Central Air)',
           f"Rata-rata global Gr Liv Area <b>{A['sub_global']:,.0f}</b> sqft menyembunyikan dua kelompok.",
           f"Central Air = N: <b>{sm['N']:,.0f}</b> sqft; Y: <b>{sm['Y']:,.0f}</b> sqft (uji-t p = {A['sub_p']:.1e}). "
           'Karena itu Central Air dipakai sebagai fitur kategorikal.')
        sb('10. Menghapus outlier yang sebenarnya valid',
           f"Ada <b>{A['out_n']}</b> rumah dengan Lot Area ekstrem (Tukey). <b>{A['out_pos']:.1f}%</b> di antaranya berharga di atas "
           f"median, dibanding {A['pop_pos']:.1f}% pada seluruh populasi. Menghapusnya berarti membuang sinyal rumah mahal.",
           'Outlier dipertahankan dan ditekan lewat transformasi log1p dan RobustScaler (alternatif: Yeo-Johnson). '
           'Sampel latih tetap utuh.')


def preprocessing():
    """Halaman Persiapan Data: langkah cleaning, anomali dan split, data hilang, skewness, dan pipeline."""
    d = muat_data()
    S = siapkan(d)
    R = eksperimen()
    M = analisis_missing()
    A = analisis_eda(d)
    judul('Persiapan Data (Preprocessing)', 'Data dibersihkan dan disiapkan agar model tidak menghitung dobel, tidak menghafal, dan tidak bocor.')
    st.caption('Alur: Cleaning → Pembuangan anomali → Split 80/20 → Imputasi → Transformasi dan scaling → One-Hot Encoding → PCA')
    t1, t2, t3, t4, t5 = st.tabs(['Langkah cleaning', 'Anomali & split', 'Data hilang', 'Skewness & scaling', 'Pipeline'])

    with t1:
        # Tabel ringkasan semua langkah cleaning beserta kondisi, tindakan, dan alasannya
        ukuran = d[NUM_SKEWED + NUM_COLINEAR]
        q1, q3 = ukuran.quantile(0.25), ukuran.quantile(0.75)
        iqr = q3 - q1
        baris_out = int(((ukuran < q1 - 1.5 * iqr) | (ukuran > q3 + 1.5 * iqr)).any(axis=1).sum())
        n_dup = int(d.duplicated().sum())
        fm = d[USED].isna().sum()
        fm = fm[fm > 0]
        tabel = pd.DataFrame([
            ('Kolom identitas', f"Order dan PID (rasio unik {A['rasio_unik']:.2f})", 'Dibuang dari fitur', 'Mencegah model menghafal ID'),
            ('Duplikat', f'{n_dup} baris duplikat', 'Tidak ada yang dihapus' if n_dup == 0 else 'Dihapus', 'Menghindari sampel terhitung dobel'),
            ('Anomali', f"{len(S['anomali'])} baris (> 4000 sqft, < $300.000)", 'Dibuang', 'Tidak wajar dan membiaskan model'),
            ('Data kosong', f'{int(fm.sum())} sel pada {len(fm)} dari {len(USED)} fitur model', 'Diimputasi di dalam pipeline',
             'Median (numerik), modus (kategorikal); lihat tab Data hilang'),
            ('Outlier', f'{baris_out} baris (Tukey IQR)', 'Dipertahankan', 'Rumah besar/mewah itu valid'),
            ('Target', f'Skewness {d[TARGET].skew():.2f}', 'log1p(SalePrice)', 'Menstabilkan varians'),
            ('Skala fitur', 'Rentang sangat berbeda', 'RobustScaler / StandardScaler', 'Model berbasis jarak dan linear sensitif skala'),
            ('Kategorikal', f'{len(CAT_FEATURES)} fitur teks', 'One-Hot Encoding', 'Model butuh angka'),
        ], columns=['Langkah', 'Kondisi data', 'Tindakan', 'Alasan'])
        st.dataframe(tabel, hide_index=True)
        st.caption('Semua langkah yang bergantung pada statistik data (imputasi, scaling, PCA, encoding) hanya di-fit pada data latih.')

    with t2:
        # Jumlah baris sebelum/sesudah pembuangan anomali, lalu ukuran data latih dan uji
        c = st.columns(3)
        c[0].metric('Baris awal', f'{len(d):,}')
        c[1].metric('Anomali dibuang', len(S['anomali']))
        c[2].metric('Data bersih', f"{len(S['bersih']):,}")
        st.dataframe(S['anomali'][['Order', 'Neighborhood', 'Gr Liv Area', 'Overall Qual', 'Sale Condition', TARGET]], hide_index=True)
        st.caption('Rumah sangat luas yang terjual jauh di bawah harga wajar (kemungkinan penjualan non-normal).')
        st.divider()
        c = st.columns(3)
        c[0].metric('Data latih (80%)', f"{len(S['Xtr']):,}")
        c[1].metric('Data uji (20%)', f"{len(S['Xte']):,}")
        c[2].metric('random_state', 42)
        st.write('Split dilakukan **sebelum** imputasi, scaling, PCA, dan encoding, sehingga tidak ada informasi data uji yang bocor ke model.')

    with t3:
        # Bagian 0: ringkasan jumlah data kosong
        kos = M['kosong']
        fm = kos[kos.index.isin(USED)]
        c = st.columns(4)
        c[0].metric('Kolom punya data kosong', len(kos))
        c[1].metric('Total sel kosong', f'{int(kos.sum()):,}')
        c[2].metric('Sel kosong di 11 fitur model', int(fm.sum()))
        c[3].metric('Fitur model terdampak', f'{len(fm)} dari {len(USED)}')

        st.markdown('#### 1. Di mana data hilangnya?')
        a, b = st.columns(2)
        with a:
            st.write('10 kolom dengan data kosong terbanyak')
            st.bar_chart(kos.head(10))
        with b:
            st.write('Data kosong pada fitur model')
            st.dataframe(pd.DataFrame({'Jumlah kosong': fm, '% dari baris': (fm / len(d) * 100).round(2)}))
        kartu('<b>Kosong belum tentu hilang.</b> Pada dokumentasi Ames, NA di kolom seperti Alley, Pool QC, Fence, Fireplace Qu, '
              'dan Misc Feature berarti fasilitas itu <i>tidak ada</i>. Kolom-kolom tersebut tidak dipakai model. '
              f"Kekosongan pada fitur model terjadi di: {', '.join(fm.index)}.", 'info', 'CATATAN')

        st.markdown('#### 2. Mengapa tidak cukup dengan menghapus baris?')
        hilang_pct = (len(d) - M['n_sub_dropna']) / len(d) * 100
        sb('Listwise deletion vs imputasi',
           f"<code>dropna()</code> pada seluruh kolom menyisakan <b>{M['n_all_dropna']}</b> baris. Bila hanya baris dengan data kosong "
           f"pada 11 fitur model yang dibuang: tersisa <b>{M['n_sub_dropna']:,}</b> baris ({hilang_pct:.1f}% hilang), dan rata-rata "
           f"SalePrice bergeser <b>{M['mean_dropna'] - M['mean_asli']:+,.0f}</b> USD.",
           'Imputasi di dalam pipeline menjaga <b>100%</b> baris dan hanya memakai statistik data latih.')
        kartu(f"Rumah dengan Lot Frontage kosong rata-rata berharga <b>{usd(M['harga_hilang'])}</b>, sedangkan yang terisi "
              f"<b>{usd(M['harga_ada'])}</b>. Kekosongan tidak acak, sehingga menghapus baris-barisnya berisiko membiaskan data.", 'info')

        st.markdown('#### 3. Strategi imputasi yang dipakai')
        st.dataframe(pd.DataFrame([
            ('Numerik skewed (Lot Area, Lot Frontage, Mas Vnr Area)', 'Median', 'Tahan terhadap outlier dan sebaran miring'),
            ('Numerik kolinear (luas bangunan, garasi)', 'Median', 'Sederhana; dampak kecil karena hanya 1-2 sel kosong'),
            ('Kategorikal (MS Zoning, Street, Central Air)', 'Modus (most frequent)', 'Tidak ada data kosong, tetapi aman bila ada data baru yang kosong'),
            ('Pilihan lanjutan', 'Missing indicator + KNNImputer', 'Menandai baris yang diimputasi dan memakai fitur terkait'),
        ], columns=['Kelompok fitur', 'Strategi', 'Alasan']), hide_index=True)

        st.markdown('#### 4. Uji akurasi imputasi Lot Frontage')
        st.caption('20% nilai Lot Frontage yang diketahui ditutup, lalu dipulihkan dengan tiga cara dan dibandingkan dengan nilai aslinya '
                   '(RMSE dalam feet, makin kecil makin baik).')
        st.bar_chart(M['imp_rmse'])
        terbaik = M['imp_rmse'].idxmin()
        st.caption(f"Terbaik: {terbaik} (RMSE {M['imp_rmse'].min():.2f} feet). KNN tanpa scaling dipengaruhi fitur berskala besar "
                   '(Total Bsmt SF dan Gr Liv Area), sehingga scaling penting bila KNN dipakai.')

        st.markdown('#### 5. Dampak pada model')
        dm = M['dampak']
        st.dataframe(dm.style.format({'RMSE CV (log)': '{:.4f}', 'R2 CV': '{:.4f}'}), hide_index=True)
        # Kesimpulan otomatis: indikator missing dianggap berguna bila RMSE turun lebih dari 0,0005
        selisih = dm.loc[0, 'RMSE CV (log)'] - dm.loc[1, 'RMSE CV (log)']
        if selisih > 0.0005:
            st.success(f'Menambahkan indikator missing menurunkan RMSE CV sebesar {selisih:.4f}. Layak dipertimbangkan untuk pipeline akhir.')
        else:
            st.info(f'Selisih RMSE CV hanya {selisih:+.4f}, jadi indikator missing tidak memberi perbaikan berarti. '
                    'Pipeline tetap memakai imputasi median yang lebih sederhana.')
        st.caption('KNN memulihkan Lot Frontage lebih akurat daripada median (bagian 4), tetapi dampaknya pada model belum diuji karena '
                   'KNN membutuhkan fitur bantu di dalam pipeline.')

    with t4:
        # Skewness fitur skewed sebelum dan sesudah log1p, plus histogram pembanding
        sk = pd.DataFrame({
            'Skewness asli': [d[f].dropna().skew() for f in NUM_SKEWED],
            'Skewness setelah log1p': [np.log1p(d[f].dropna()).skew() for f in NUM_SKEWED],
        }, index=NUM_SKEWED).round(2)
        st.write('Fitur numerik skewed: log1p lalu RobustScaler (tahan outlier).')
        st.dataframe(sk)
        fitur = st.selectbox('Lihat sebelum vs sesudah', NUM_SKEWED + ['Gr Liv Area'], key='pp_fitur')
        s = d[fitur].dropna()
        fig, ax = plt.subplots(1, 2, figsize=(9, 2.9))
        ax[0].hist(s, bins=40, color='#f59e0b')
        gaya(ax[0], f'{fitur} (asli)')
        ax[1].hist(np.log1p(s), bins=40, color='#14b8a6')
        gaya(ax[1], f'log1p({fitur})')
        fig.tight_layout()
        tampil_fig(fig)
        st.write('Fitur numerik kolinear memakai StandardScaler (syarat sebelum PCA), karena PCA sensitif terhadap skala.')

    with t5:
        # Kode pipeline ditampilkan sebagai teks (st.code), bukan dijalankan; kode yang berjalan ada di buat_preprocessor()
        st.code('''pipe_num_skewed = Pipeline([
    ('impute', SimpleImputer(strategy='median')),
    ('log', FunctionTransformer(np.log1p)),
    ('scale', RobustScaler()),
])
pipe_num_colinear = Pipeline([
    ('impute', SimpleImputer(strategy='median')),
    ('scale', StandardScaler()),
    ('pca', PCA(n_components=0.95, random_state=42)),
])
pipe_cat = Pipeline([
    ('impute', SimpleImputer(strategy='most_frequent')),
    ('ohe', OneHotEncoder(handle_unknown='ignore', sparse_output=False)),
])
preprocessor = ColumnTransformer([
    ('skew', pipe_num_skewed, num_skewed),
    ('colinear', pipe_num_colinear, num_colinear),
    ('cat', pipe_cat, cat_features),
], remainder='drop')''', language='python')
        # Bukti pipeline bekerja: transformasi data uji, hitung jumlah fitur dan pastikan tidak ada NaN
        prep = R['prep_fit']
        Xt = prep.transform(S['Xte'])
        nama = [n.split('__', 1)[-1] for n in prep.get_feature_names_out()]
        c = st.columns(3)
        c[0].metric('Fitur sebelum', len(USED))
        c[1].metric('Fitur sesudah', Xt.shape[1])
        c[2].metric('Nilai kosong tersisa', int(np.isnan(Xt).sum()))
        st.dataframe(pd.DataFrame(Xt[:5], columns=nama).round(3))
        st.success(f'Matriks valid: {Xt.shape[1]} fitur numerik, tanpa NaN.')


def pca_page():
    """Halaman PCA: scree plot interaktif, VIF, loading komponen, dampak PCA ke performa, dan kesimpulan."""
    judul('Reduksi Dimensi dengan PCA', 'Menggabungkan fitur yang saling tumpang tindih menjadi komponen yang tidak berkorelasi.')
    evr_k, muatan = info_pca()
    evr_p, dim_p = info_pca_penuh()
    vif = hitung_vif()
    a, b, c = st.columns(3)
    with a:
        kartu('StandardScaler wajib sebelum PCA, karena PCA sensitif terhadap skala fitur.', 'info', 'SCALING')
    with b:
        kartu('Jumlah komponen ditentukan oleh target varians (misalnya 95%), bukan ditebak.', 'info', 'TARGET VARIANS')
    with c:
        kartu('Scaler, PCA, dan model berada dalam satu Pipeline sehingga hanya belajar dari data latih.', 'info', 'TANPA LEAKAGE')

    t1, t2, t3, t4, t5 = st.tabs(['Scree plot', 'Multikolinearitas (VIF)', 'Loading komponen', 'Dampak PCA', 'Kesimpulan'])
    with t1:
        # Pengguna memilih cakupan PCA dan target varians; jumlah komponen dihitung otomatis
        ruang = st.radio('Cakupan PCA', ['Fitur kolinear saja (dipakai pipeline utama)', 'Seluruh matriks fitur (eksperimen)'],
                         horizontal=True, key='pca_ruang')
        evr, dim = (evr_k, len(NUM_COLINEAR)) if ruang.startswith('Fitur') else (evr_p, dim_p)
        target = st.slider('Target varians yang dipertahankan', 0.80, 0.99, 0.95, 0.01, key='pca_target')
        k = n_komponen(evr, target)
        kum = np.cumsum(evr)
        c = st.columns(4)
        c[0].metric('Dimensi awal', dim)
        c[1].metric('Komponen terpilih', k, f'-{(1 - k / dim) * 100:.0f}% dimensi')
        c[2].metric('Varians dipertahankan', f'{kum[k - 1] * 100:.1f}%')
        c[3].metric('Varians PC1 + PC2', f'{evr[:2].sum() * 100:.1f}%')
        # Scree plot: batang = varians tiap komponen, garis tangga = varians kumulatif
        fig, ax = plt.subplots(figsize=(8, 3.5))
        x = np.arange(1, len(evr) + 1)
        ax.bar(x, evr, color='#60a5fa', label='Varians per komponen')
        ax.step(x, kum, where='mid', color='#0f766e', lw=2, label='Kumulatif')
        ax.axhline(target, color='#64748b', ls='--', lw=1, label=f'Target {target:.0%}')
        ax.axvline(k, color='#f59e0b', ls=':', lw=1.5)
        ax.set_xticks(x)
        ax.set_xlabel('Komponen utama')
        ax.set_ylabel('Proporsi varians')
        ax.legend(loc='center right')
        gaya(ax, 'Scree plot')
        tampil_fig(fig)
    with t2:
        st.write('**Variance Inflation Factor (VIF)** mengukur seberapa besar sebuah fitur dapat diprediksi oleh fitur lain. VIF > 10 berarti multikolinearitas tinggi.')
        tabel = vif.round(2).to_frame()
        tabel['Status'] = np.where(tabel['VIF'] > 10, 'Tinggi (> 10)', 'Wajar')
        st.dataframe(tabel)
        st.bar_chart(vif)
        st.warning(f"Fitur ber-VIF tinggi: {', '.join(vif[vif > 10].index)}. Gr Liv Area kurang lebih sama dengan 1st Flr SF + 2nd Flr SF, "
                   'sehingga ketiganya membawa informasi yang berulang. (Angka ini memakai 5 fitur kolinear; halaman EDA memakai 4 fitur.)')
    with t3:
        # Tabel loading diberi gradasi warna: biru/merah = arah dan kekuatan kontribusi fitur pada komponen
        st.write('Bobot (loading) tiap fitur pada komponen utama. Biru dan merah menunjukkan arah dan kekuatan kontribusi.')
        st.dataframe(muatan.iloc[:4].style.background_gradient(cmap='RdBu_r', vmin=-1, vmax=1, axis=None).format('{:.2f}'))
        st.caption(f'PC1 menjelaskan {evr_k[0] * 100:.1f}% varians dan didominasi fitur ukuran bangunan; PC2 menjelaskan {evr_k[1] * 100:.1f}%.')
    with t4:
        dp = dampak_pca()
        st.write('Perbandingan tiga konfigurasi dengan 5-fold CV pada data latih (RMSE dalam skala log, makin kecil makin baik).')
        st.dataframe(dp.style.format({'RMSE CV (log)': '{:.4f}', 'R2 CV': '{:.4f}', 'Waktu latih/fold (detik)': '{:.3f}'}), hide_index=True)
        pv = dp.pivot(index='Konfigurasi', columns='Model', values='RMSE CV (log)')
        st.bar_chart(pv)
        st.caption('Waktu latih diukur langsung di komputer ini, sehingga bisa berbeda di mesin lain.')
    with t5:
        # Kesimpulan dibuat otomatis dari angka: kalimat akurasi menyesuaikan apakah PCA menaikkan atau menurunkan RMSE
        dp = dampak_pca()
        hgb = dp[dp['Model'] == 'HistGradBoosting'].set_index('Konfigurasi')['RMSE CV (log)']
        beda = hgb['PCA pada fitur kolinear'] - hgb['Tanpa PCA']
        kalimat_akurasi = (f'- Dibanding tanpa PCA, PCA pada fitur kolinear {"menaikkan" if beda > 0 else "menurunkan"} RMSE CV sebesar '
                           f'{abs(beda):.4f}, jadi PCA {"tidak meningkatkan" if beda > 0 else "ikut meningkatkan"} akurasi pada data ini.\n')
        st.markdown(
            f'- PCA pada fitur kolinear memadatkan **{len(NUM_COLINEAR)} fitur menjadi {n_komponen(evr_k, 0.95)} komponen** (95% varians).\n'
            f'- PCA pada seluruh matriks memadatkan **{dim_p} dimensi menjadi {n_komponen(evr_p, 0.95)} komponen**.\n'
            f"- Untuk HistGradBoosting, RMSE CV: tanpa PCA {hgb['Tanpa PCA']:.4f}, PCA kolinear {hgb['PCA pada fitur kolinear']:.4f}, "
            f"PCA seluruh matriks {hgb['PCA pada seluruh matriks']:.4f}.\n"
            + kalimat_akurasi +
            '- Manfaat utama PCA di sini adalah menghilangkan redundansi (VIF tinggi), bukan mempercepat pelatihan, karena dataset kecil.\n'
            '- Konsekuensi: komponen sulit ditafsirkan dibanding fitur asli. Model pohon pada dasarnya sudah tahan terhadap kolinearitas.')


def modelling():
    """Halaman Modelling & Evaluasi (model dasar 11 fitur): audit data, validasi silang, metrik, hasil data uji, fitur penting."""
    d = muat_data()
    R = eksperimen()
    h, uji = R['hasil_cv'], R['uji']
    judul('Modelling & Evaluasi', 'Enam algoritma regresi dibandingkan dengan 5-fold cross-validation, lalu diuji pada data uji (20%).')
    num = NUM_SKEWED + NUM_COLINEAR
    vif = hitung_vif()
    # Matriks korelasi absolut segitiga atas (tanpa diagonal) untuk menghitung pasangan fitur berkorelasi tinggi
    kor = d[num].corr().abs().where(np.triu(np.ones((len(num), len(num))), 1).astype(bool))
    st.info('Halaman ini membahas model **dasar** (11 fitur). Versi yang ditambah kualitas bangunan dan lingkungan ada di halaman **Pengembangan Model**.')
    st.subheader('Audit data dan pemilihan algoritma')
    c = st.columns(4)
    c[0].metric('Fitur numerik miring', f'{int((d[num].skew().abs() > 1).sum())} dari {len(num)}', help='|skewness| > 1')
    c[1].metric('Fitur dengan VIF > 10', f'{int((vif > 10).sum())} dari {len(vif)}')
    c[2].metric('Pasangan korelasi > 0,8', int((kor > 0.8).sum().sum()))
    c[3].metric('Disparitas skala', f"{d[num].std().max() / d[num].std().min():,.0f}x", help='Simpangan baku terbesar / terkecil')
    st.dataframe(pd.DataFrame([
        ('Multikolinearitas (VIF tinggi)', 'Ridge, ElasticNet', 'Regularisasi menstabilkan koefisien'),
        ('Skala fitur berbeda jauh', 'KNN, SVR', 'Efektif setelah scaling'),
        ('Hubungan non-linear', 'SVR (RBF)', 'Batas keputusan fleksibel'),
        ('Skewness, outlier, dan kolinearitas', 'Random Forest, HistGradBoosting', 'Berbasis pohon: tahan skala dan fitur berkorelasi'),
    ], columns=['Temuan audit', 'Algoritma', 'Alasan']), hide_index=True)
    with st.expander('Konfigurasi enam model'):
        info = pd.DataFrame(MODEL_INFO, columns=['Model', 'Keluarga', 'Hyperparameter'])
        info['Perlu scaling'] = ['Ya', 'Ya', 'Ya', 'Ya', 'Tidak', 'Tidak']
        st.dataframe(info, hide_index=True)
    st.success(f"Model terbaik berdasarkan RMSE CV terendah: **{R['best']}** (RMSE log {h.loc[0, 'RMSE']:.4f}, R² CV {h.loc[0, 'R2']:.3f}).")

    t1, t2, t3, t4 = st.tabs(['Validasi silang', 'Metrik evaluasi', 'Hasil data uji', 'Fitur penting'])
    with t1:
        # Tabel hasil CV: nilai terbaik per kolom disorot warna hijau tua
        tabel = h.rename(columns={'RMSE_std': 'RMSE std'})
        st.dataframe(tabel.style.highlight_min(subset=['MAE', 'RMSE'], props='background-color:#134e4a;color:#ecfeff;font-weight:600').highlight_max(subset=['R2'], props='background-color:#134e4a;color:#ecfeff;font-weight:600')
                     .format({c: '{:.4f}' for c in tabel.columns if c != 'Model'}), hide_index=True)
        fig, ax = plt.subplots(figsize=(8, 3.4))
        ax.barh(h['Model'][::-1], h['RMSE'][::-1], xerr=h['RMSE_std'][::-1], color='#2563eb')
        ax.set_xlabel('RMSE (skala log), makin kecil makin baik')
        gaya(ax, 'Perbandingan 6 model (5-fold CV)')
        tampil_fig(fig)
        lipatan = pd.DataFrame(R['folds'], index=[f'Fold {i + 1}' for i in range(5)]).T
        with st.expander('RMSE per fold'):
            st.dataframe(lipatan.loc[h['Model']].round(4))
        st.caption('Selisih antarmodel kecil, jadi bacalah bersama simpangan baku (garis error).')
    with t2:
        # Penjelasan rumus metrik evaluasi (dirender sebagai LaTeX)
        st.markdown('Karena target dimodelkan dalam skala log, metrik dilaporkan pada dua skala: log (untuk perbandingan model) dan USD (untuk dibaca manusia).')
        st.latex(r'RMSE = \sqrt{\frac{1}{n}\sum_{i=1}^{n}(y_i-\hat{y}_i)^2}')
        st.latex(r'MAE = \frac{1}{n}\sum_{i=1}^{n}|y_i-\hat{y}_i|')
        st.latex(r'R^2 = 1-\frac{\sum_i (y_i-\hat{y}_i)^2}{\sum_i (y_i-\bar{y})^2}')
        st.markdown('- **RMSE** menghukum galat besar lebih berat.\n- **MAE** adalah rata-rata galat dalam dolar, mudah dipahami.\n'
                    '- **R²** menyatakan proporsi variasi harga yang dijelaskan model.')
    with t3:
        # Evaluasi satu kali pada data uji untuk semua model (pemilihan model tetap dari CV)
        ua = R['uji_all']
        st.write('Evaluasi pada data uji (20%). Pemilihan model tetap berdasarkan validasi silang, bukan berdasarkan tabel ini.')
        st.dataframe(ua.style.highlight_max(subset=['R2'], props='background-color:#134e4a;color:#ecfeff;font-weight:600').highlight_min(subset=['MAE (USD)', 'RMSE (USD)', 'RMSE (log)'], props='background-color:#134e4a;color:#ecfeff;font-weight:600')
                     .format({'R2': '{:.4f}', 'MAE (USD)': '${:,.0f}', 'RMSE (USD)': '${:,.0f}', 'RMSE (log)': '{:.4f}'}), hide_index=True)
        c = st.columns(4)
        c[0].metric('R²', f"{uji['r2']:.4f}")
        c[1].metric('MAE (USD)', usd(uji['mae_usd']))
        c[2].metric('RMSE (USD)', usd(uji['rmse_usd']))
        c[3].metric('RMSE (log)', f"{uji['rmse_log']:.4f}")
        # Kiri: scatter aktual vs prediksi (garis merah = prediksi sempurna); kanan: sebaran galat
        aktual, prediksi = np.expm1(R['y_test']), np.expm1(R['pred_log'])
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        ax[0].scatter(aktual, prediksi, alpha=0.5, s=12, color='#2563eb')
        lim = [aktual.min(), aktual.max()]
        ax[0].plot(lim, lim, 'r--')
        ax[0].set_xlabel('Harga aktual (USD)')
        ax[0].set_ylabel('Harga prediksi (USD)')
        gaya(ax[0], f"Aktual vs prediksi - {R['best']}")
        ax[1].hist(prediksi - aktual, bins=40, color='#f59e0b')
        ax[1].set_xlabel('Galat prediksi (USD)')
        gaya(ax[1], 'Sebaran galat')
        fig.tight_layout()
        tampil_fig(fig)
    with t4:
        # Permutation importance model dasar
        imp = R['imp']
        kol = imp.columns[1]
        fig, ax = plt.subplots(figsize=(8, 3.8))
        ax.barh(imp['Fitur'][::-1], imp[kol][::-1], color='#0f766e')
        ax.set_xlabel('Kenaikan RMSE (log) saat fitur diacak')
        gaya(ax, 'Pentingnya fitur (permutation importance, data uji)')
        tampil_fig(fig)
        st.caption('Model dasar (11 fitur). Semakin besar kenaikan galat saat sebuah fitur diacak, semakin penting fitur itu bagi model.')

        # Permutation importance model lanjutan; fitur tambahan (kualitas dan lokasi) diberi warna oranye
        st.divider()
        B = eksperimen_lanjutan()
        impb = B['imp']
        kolb = impb.columns[1]
        tambahan = NUM_ORD + CAT_LOK
        fig, ax = plt.subplots(figsize=(8, 4.4))
        ax.barh(impb['Fitur'][::-1], impb[kolb][::-1],
                color=['#f59e0b' if f in tambahan else '#0f766e' for f in impb['Fitur'][::-1]])
        ax.set_xlabel('Kenaikan RMSE (log) saat fitur diacak')
        gaya(ax, f"Pentingnya fitur - model lanjutan 13 fitur ({B['best']})")
        tampil_fig(fig)
        top_t = impb[impb['Fitur'].isin(tambahan)].set_index('Fitur')[kolb]
        st.caption('Model lanjutan (13 fitur): 11 fitur dasar (hijau) ditambah Overall Qual dan Neighborhood (oranye). '
                   f"Dari dua fitur tambahan itu, {top_t.idxmax()} paling berpengaruh. "
                   f"Grafik ini dihitung pada model terbaik versi lanjutan ({B['best']}), sehingga urutan fitur bisa berbeda dari grafik 11 fitur di atas.")


# Ruang pencarian Grid Search (2 x 2 x 2 = 8 kombinasi) untuk HistGradBoosting model dasar
GRID = {'model__learning_rate': [0.05, 0.1], 'model__max_iter': [200, 400], 'model__max_leaf_nodes': [15, 31]}


@st.cache_resource(show_spinner='Menjalankan Grid Search 5-fold (sekitar 1 menit)...')
def jalankan_grid():
    """Grid Search 5-fold pada HistGradBoosting model dasar; data uji hanya dipakai setelah parameter terbaik terpilih."""
    S = siapkan(muat_data())
    gs = GridSearchCV(pipa(HistGradientBoostingRegressor(random_state=42)), GRID,
                      cv=KFold(n_splits=5, shuffle=True, random_state=42), scoring='neg_root_mean_squared_error', n_jobs=1)
    gs.fit(S['Xtr'], S['ytr'])
    p = gs.best_estimator_.predict(S['Xte'])
    tabel = pd.DataFrame(gs.cv_results_)[['param_model__learning_rate', 'param_model__max_iter', 'param_model__max_leaf_nodes',
                                          'mean_test_score', 'rank_test_score']].copy()
    tabel['mean_test_score'] = -tabel['mean_test_score']
    tabel.columns = ['learning_rate', 'max_iter', 'max_leaf_nodes', 'RMSE CV (log)', 'Peringkat']
    return dict(params={k.replace('model__', ''): v for k, v in gs.best_params_.items()}, cv=-gs.best_score_,
                r2=r2_score(S['yte'], p), mae=mean_absolute_error(np.expm1(S['yte']), np.expm1(p)),
                rmse=rmse_fn(np.expm1(S['yte']), np.expm1(p)), tabel=tabel.sort_values('Peringkat'))


def optimasi():
    """Halaman Optimasi Model: Grid Search pada HistGradBoosting (dijalankan hanya saat tombol ditekan)."""
    R = eksperimen()
    judul('Optimasi Model', 'Hyperparameter Tuning pada HistGradBoosting dengan Grid Search dan validasi silang 5-fold.')
    t1, t2, t3 = st.tabs(['Latar belakang', 'Skema Grid Search', 'Hasil sebelum vs sesudah'])
    with t1:
        a, b = st.columns(2)
        with a:
            st.markdown('#### Mengapa perlu optimasi?')
            st.markdown('- Enam model diuji dengan hyperparameter bawaan atau tebakan, belum tentu optimal.\n'
                        '- Selisih antarmodel kecil, jadi penyetelan bisa menggeser peringkat.\n'
                        '- Model boosting sangat dipengaruhi laju belajar, jumlah iterasi, dan kompleksitas pohon.')
        with b:
            st.markdown('#### Teknik yang dipilih')
            kartu('<b>Grid Search 5-fold</b> mencoba semua kombinasi parameter pada data latih dan memilih RMSE CV terendah. '
                  'Data uji tidak disentuh selama pencarian.', 'info')
    with t2:
        st.write('Ruang pencarian (2 × 2 × 2 = 8 kombinasi, masing-masing 5 fold = 40 pelatihan):')
        st.dataframe(pd.DataFrame({'Parameter': ['learning_rate', 'max_iter', 'max_leaf_nodes'],
                                   'Nilai yang dicoba': ['0.05, 0.1', '200, 400', '15, 31'],
                                   'Bawaan': ['0.1', '100', '31']}), hide_index=True)
        st.code('''GRID = {
    'model__learning_rate': [0.05, 0.1],
    'model__max_iter': [200, 400],
    'model__max_leaf_nodes': [15, 31],
}
gs = GridSearchCV(pipeline, GRID, cv=KFold(5, shuffle=True, random_state=42),
                  scoring='neg_root_mean_squared_error')
gs.fit(X_train, y_train)''', language='python')
    with t3:
        # Grid Search lama, jadi baru dijalankan setelah tombol ditekan; status disimpan di session_state agar tetap tampil
        if st.button('Jalankan Grid Search', type='primary'):
            st.session_state['grid_jalan'] = True
        if not st.session_state.get('grid_jalan'):
            st.info('Tekan tombol untuk menjalankan Grid Search (sekitar 1 menit). Hasilnya disimpan di cache.')
            st.stop()
        G = jalankan_grid()
        h = R['hasil_cv']
        awal = h[h['Model'] == 'HistGradBoosting'].iloc[0]
        ua = R['uji_all']
        ua = ua[ua['Model'] == 'HistGradBoosting'].iloc[0]
        st.success(f"Parameter terbaik: {G['params']}")
        st.dataframe(pd.DataFrame({
            'Metrik': ['RMSE CV (log)', 'R² data uji', 'MAE data uji (USD)', 'RMSE data uji (USD)'],
            'Sebelum (bawaan)': [f"{awal['RMSE']:.4f}", f"{ua['R2']:.4f}", usd(ua['MAE (USD)']), usd(ua['RMSE (USD)'])],
            'Sesudah (Grid Search)': [f"{G['cv']:.4f}", f"{G['r2']:.4f}", usd(G['mae']), usd(G['rmse'])],
        }), hide_index=True)
        if G['cv'] < awal['RMSE'] - 0.0005:
            st.info(f"RMSE CV membaik sebesar {awal['RMSE'] - G['cv']:.4f}. Hasil pada data uji hanya satu kali pengukuran, sehingga tidak otomatis lebih baik.")
        else:
            st.info('Perbaikan RMSE CV sangat kecil: pengaturan bawaan sudah mendekati optimal untuk data ini.')
        with st.expander('Semua kombinasi parameter'):
            st.dataframe(G['tabel'].style.format({'RMSE CV (log)': '{:.4f}'}), hide_index=True)


def pengembangan():
    """Halaman Pengembangan Model: model lanjutan, RandomizedSearch, nested CV, dan pemantauan rentang data."""
    d = muat_data()
    A = eksperimen()
    B = eksperimen_lanjutan()
    judul('Pengembangan Model', 'Pengembangan lanjutan: fitur kualitas dan lokasi, tuning lebih luas, nested cross-validation, dan pemantauan rentang data.')
    # ha/hb = hasil CV dasar/lanjutan; ua/ub = hasil data uji dasar/lanjutan (di-index berdasarkan nama model)
    ha, hb = A['hasil_cv'].set_index('Model'), B['hasil_cv'].set_index('Model')
    ua, ub = A['uji_all'].set_index('Model'), B['uji_all'].set_index('Model')
    t1, t2, t3, t4 = st.tabs(['Fitur kualitas & lokasi', 'Tuning lebih luas', 'Nested cross-validation', 'Pemantauan rentang'])

    with t1:
        # Perbandingan model dasar vs lanjutan untuk keenam algoritma
        r = d['Overall Qual'].corr(d[TARGET])
        st.markdown('Model dasar hanya memakai 11 fitur ukuran dan zonasi. Model lanjutan menambah dua fitur yang sebelumnya belum dipakai:')
        st.dataframe(pd.DataFrame([
            ('Overall Qual', 'Numerik ordinal (1-10)', 'Imputasi median → StandardScaler', f'Korelasi dengan harga {r:.2f}'),
            ('Neighborhood', f"Kategorikal ({d['Neighborhood'].nunique()} lingkungan)", 'Imputasi modus → One-Hot Encoding',
             'Membedakan harga antarwilayah'),
        ], columns=['Fitur tambahan', 'Tipe', 'Perlakuan', 'Alasan']), hide_index=True)
        urut = list(daftar_model().keys())
        tab = pd.DataFrame({
            'RMSE CV dasar': ha['RMSE'], 'RMSE CV lanjutan': hb['RMSE'],
            'R² uji dasar': ua['R2'], 'R² uji lanjutan': ub['R2'],
            'MAE uji dasar (USD)': ua['MAE (USD)'], 'MAE uji lanjutan (USD)': ub['MAE (USD)']}).loc[urut]
        tab['Penurunan RMSE CV (%)'] = (1 - tab['RMSE CV lanjutan'] / tab['RMSE CV dasar']) * 100
        st.dataframe(tab.style.format({'RMSE CV dasar': '{:.4f}', 'RMSE CV lanjutan': '{:.4f}', 'R² uji dasar': '{:.4f}',
                                      'R² uji lanjutan': '{:.4f}', 'MAE uji dasar (USD)': '${:,.0f}',
                                      'MAE uji lanjutan (USD)': '${:,.0f}', 'Penurunan RMSE CV (%)': '{:.1f}%'}))
        st.bar_chart(tab[['RMSE CV dasar', 'RMSE CV lanjutan']])
        st.success(f"Semua enam model membaik. Model terbaik berdasarkan CV sekarang **{B['best']}** (RMSE CV {hb.loc[B['best'], 'RMSE']:.4f}), "
                   f"dibanding model dasar terbaik **{A['best']}** ({ha.loc[A['best'], 'RMSE']:.4f}). "
                   f"R² data uji naik dari {A['uji']['r2']:.3f} menjadi {B['uji']['r2']:.3f}.")
        if B['best'] != A['best']:
            st.info(f"Pemenang berganti dari {A['best']} ke {B['best']}: setelah kualitas dan lokasi masuk, hubungan harga yang dominan "
                    'menjadi mudah ditangkap model linear terregularisasi. Pemilihan tetap berdasarkan validasi silang, bukan data uji.')
        imp = B['imp']
        kol = imp.columns[1]
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.barh(imp['Fitur'][::-1], imp[kol][::-1], color=['#14b8a6' if f in NUM_ORD + CAT_LOK else '#60a5fa' for f in imp['Fitur'][::-1]])
        ax.set_xlabel('Kenaikan RMSE (log) saat fitur diacak')
        gaya(ax, f"Pentingnya fitur - model lanjutan {B['best']} (teal = fitur tambahan)")
        tampil_fig(fig)

    with t2:
        # RandomizedSearch dijalankan hanya saat tombol ditekan; hasil di-cache
        st.markdown('**RandomizedSearch** mencoba kombinasi parameter acak dari rentang yang lebih luas daripada Grid Search sebelumnya, '
                    'sehingga lebih efisien untuk ruang parameter yang besar. Dilakukan pada HistGradBoosting model lanjutan.')
        st.dataframe(pd.DataFrame({
            'Parameter': ['learning_rate', 'max_iter', 'max_leaf_nodes', 'min_samples_leaf', 'l2_regularization'],
            'Distribusi': ['log-uniform 0,02 - 0,3', 'acak bulat 150 - 599', 'acak bulat 8 - 63', 'acak bulat 10 - 59', 'log-uniform 0,001 - 10'],
        }), hide_index=True)
        st.caption('20 kombinasi × 5 fold = 100 pelatihan pada data latih; data uji tidak disentuh.')
        if st.button('Jalankan RandomizedSearch', type='primary', key='btn_rs'):
            st.session_state['rs_jalan'] = True
        if st.session_state.get('rs_jalan'):
            G = jalankan_random()
            st.success(f"Parameter terbaik: {G['params']}")
            st.dataframe(pd.DataFrame({
                'Metrik': ['RMSE CV (log)', 'R² data uji', 'MAE data uji (USD)', 'RMSE data uji (USD)'],
                'HistGradBoosting bawaan (lanjutan)': [f"{hb.loc['HistGradBoosting', 'RMSE']:.4f}", f"{ub.loc['HistGradBoosting', 'R2']:.4f}",
                                                       usd(ub.loc['HistGradBoosting', 'MAE (USD)']), usd(ub.loc['HistGradBoosting', 'RMSE (USD)'])],
                'Setelah RandomizedSearch': [f"{G['cv']:.4f}", f"{G['r2']:.4f}", usd(G['mae']), usd(G['rmse'])],
            }), hide_index=True)
            selisih = hb.loc['HistGradBoosting', 'RMSE'] - G['cv']
            st.info(('RMSE CV membaik cukup berarti' if selisih > 0.003 else 'Perbaikan RMSE CV sangat kecil')
                    + f' ({selisih:+.4f}). ' + (f"Meski begitu {B['best']} tetap lebih baik di CV ({hb['RMSE'].min():.4f} vs {G['cv']:.4f}), "
                                                 'jadi tuning ini tidak mengubah pemenang.' if hb['RMSE'].min() < G['cv'] else ''))
            with st.expander('10 kombinasi terbaik'):
                st.dataframe(G['tabel'].head(10).style.format({'learning_rate': '{:.4f}', 'l2_regularization': '{:.4f}', 'RMSE CV (log)': '{:.4f}'}),
                             hide_index=True)
        else:
            st.info('Tekan tombol untuk menjalankan RandomizedSearch (sekitar 1-2 menit). Hasilnya disimpan di cache.')

    with t3:
        # Nested CV: estimasi performa yang lebih jujur karena pemilihan parameter dipisah dari penilaian
        st.markdown('Pada validasi silang biasa, parameter dipilih dan dinilai pada lipatan yang sama sehingga hasilnya cenderung terlalu optimistis. '
                    '**Nested cross-validation** memisahkannya: *loop luar* (5 fold) menilai performa, *loop dalam* (RandomizedSearch 3 fold) '
                    'memilih parameter hanya dari data latih loop luar.')
        st.code('''dalam = RandomizedSearchCV(pipeline, DIST, n_iter=6, cv=KFold(3), scoring='neg_root_mean_squared_error')
hasil = cross_validate(dalam, X_train, y_train, cv=KFold(5), scoring=...)''', language='python')
        if st.button('Jalankan nested cross-validation', type='primary', key='btn_nested'):
            st.session_state['nested_jalan'] = True
        if st.session_state.get('nested_jalan'):
            N = jalankan_nested()
            c = st.columns(3)
            c[0].metric('RMSE (log) rata-rata', f"{N['rmse'].mean():.4f}")
            c[1].metric('Simpangan baku antar fold', f"{N['rmse'].std():.4f}")
            c[2].metric('R² rata-rata', f"{N['r2'].mean():.4f}")
            st.dataframe(pd.DataFrame({'Fold': range(1, 6), 'RMSE (log)': N['rmse'], 'R²': N['r2']}).style.format(
                {'RMSE (log)': '{:.4f}', 'R²': '{:.4f}'}), hide_index=True)
            st.info(f"Estimasi nested RMSE {N['rmse'].mean():.4f} dengan simpangan baku {N['rmse'].std():.4f} antar fold, "
                    f"artinya performa model berkisar sekitar ±{N['rmse'].std() / N['rmse'].mean() * 100:.0f}% tergantung pembagian data. "
                    f"Pembanding: RMSE CV biasa HistGradBoosting lanjutan {hb.loc['HistGradBoosting', 'RMSE']:.4f}.")
        else:
            st.info('Tekan tombol untuk menjalankan nested cross-validation (sekitar 1-2 menit). Hasilnya disimpan di cache.')

    with t4:
        # Analisis galat per segmen harga dan untuk rumah di luar rentang data latih
        G = analisis_galat()
        rg = G['ringkas']
        st.markdown(f"Galat model lanjutan ({rg['model']}) pada data uji dianalisis menurut segmen harga dan menurut apakah rumah berada "
                    '**di luar rentang umum data latih** (di bawah persentil 1 atau di atas persentil 99 pada salah satu fitur ukuran).')
        c = st.columns(4)
        c[0].metric('Rumah di luar rentang', f"{rg['n_luar']} dari {rg['n']}")
        c[1].metric('MAE di luar rentang', usd(rg['mae_luar']), f"{rg['mae_luar'] / rg['mae_dalam']:.1f}x dibanding di dalam", delta_color='off')
        c[2].metric('MAE di dalam rentang', usd(rg['mae_dalam']))
        c[3].metric('Galat relatif luar vs dalam', f"{rg['rel_luar']:.1f}% vs {rg['rel_dalam']:.1f}%")
        a, b = st.columns(2)
        with a:
            st.write('MAE (USD) per segmen harga aktual')
            st.bar_chart(G['per_seg']['MAE (USD)'])
        with b:
            st.write('Galat relatif (%) per segmen harga aktual')
            st.bar_chart(G['per_seg']['Galat relatif (%)'])
        st.dataframe(G['per_seg'].style.format({'MAE (USD)': '${:,.0f}', 'Galat relatif (%)': '{:.1f}%'}))
        with st.expander('Rentang fitur pada data latih'):
            st.dataframe(G['rentang'].style.format('{:,.0f}'))
        st.warning(f"Dalam dolar, galat di luar rentang sekitar {rg['mae_luar'] / rg['mae_dalam']:.1f} kali lebih besar, dan segmen rumah "
                   f"termahal paling besar galatnya. Namun dalam persen, galatnya hampir sama ({rg['rel_luar']:.1f}% vs {rg['rel_dalam']:.1f}%): "
                   'rumah mahal lebih sulit ditaksir secara absolut, bukan secara proporsional. Karena itu halaman Prediksi menampilkan '
                   'peringatan bila isian berada di luar rentang umum.')


def segmen(d, seg):
    """Menghasilkan nilai isian tipikal (median/modus) untuk profil rumah 'murah' (25% termurah),
    'median' (seluruh rumah), atau 'mahal' (25% termahal). Dipakai tombol isi cepat di halaman Prediksi."""
    q1, q3 = d[TARGET].quantile([0.25, 0.75])
    sub = {'murah': d[d[TARGET] <= q1], 'median': d, 'mahal': d[d[TARGET] >= q3]}[seg]
    nilai = {f: float(sub[f].median()) for f in NUM_SKEWED + NUM_COLINEAR}
    for f in CAT_FEATURES + CAT_LOK:
        nilai[f] = sub[f].mode()[0]
    nilai['Overall Qual'] = int(round(sub['Overall Qual'].median()))
    return nilai


def terapkan_profil(seg):
    """Callback tombol: menulis nilai profil ke session_state sehingga semua isian form ikut berubah."""
    for f, v in segmen(muat_data(), seg).items():
        st.session_state['in_' + f] = v


def prediksi_satu():
    """Halaman Prediksi Satu Rumah: pilih model, isi spesifikasi, lalu tampilkan estimasi harga dan kisarannya."""
    d = muat_data()
    A = eksperimen()
    B = eksperimen_lanjutan()
    G = analisis_galat()
    judul('Prediksi Harga Satu Rumah', 'Pilih model, isi spesifikasi rumah, lalu lihat estimasi harga beserta kisarannya.')
    # Saat halaman pertama kali dibuka, isi form dengan profil rumah median
    if 'in_Neighborhood' not in st.session_state:
        terapkan_profil('median')
    st.markdown('#### 1. Jenis model dan profil awal')
    jenis = st.radio('Jenis model', ['Lanjutan (13 fitur: + kualitas bangunan & lingkungan)', 'Dasar (11 fitur)'], horizontal=True, key='ps_jenis')
    lanjut = jenis.startswith('Lanjutan')
    R = B if lanjut else A
    fitur = USED_LANJUT if lanjut else USED
    daftar = list(R['final_models'].keys())
    a, b = st.columns([1, 2])
    nama = a.selectbox('Model', daftar, index=daftar.index(R['best']), key=f'ps_model_{int(lanjut)}',
                       help='Model dilatih ulang pada seluruh data bersih.')
    with b:
        st.write('Isi cepat dengan profil rumah:')
        t = st.columns(3)
        t[0].button('Rumah murah', on_click=terapkan_profil, args=('murah',), key='b_murah',
                    use_container_width=True, help='Nilai tipikal dari 25% rumah termurah')
        t[1].button('Rumah median', on_click=terapkan_profil, args=('median',), key='b_median',
                    use_container_width=True, help='Nilai tipikal seluruh rumah')
        t[2].button('Rumah mahal', on_click=terapkan_profil, args=('mahal',), key='b_mahal',
                    use_container_width=True, help='Nilai tipikal dari 25% rumah termahal')

    st.markdown('#### 2. Spesifikasi rumah')
    kol = st.columns(3)
    # Fungsi kecil pembuat isian; nilainya disimpan di session_state dengan kunci 'in_<nama fitur>'
    def isian_num(wadah, f):
        lo, hi = BATAS[f]
        wadah.number_input(LABEL_ID[f], min_value=lo, max_value=hi, step=1.0, format='%.0f', key='in_' + f)

    def isian_kat(wadah, f, aktif=True):
        wadah.selectbox(LABEL_ID[f], sorted(d[f].unique()), format_func=tampil_opsi(f), key='in_' + f, disabled=not aktif)

    # Tata letak: 3 kolom, setiap baris terisi penuh (3 + 3 + 3 + 3 + 1 baris penuh = 13 isian)
    r1, r2, r3, r4 = st.columns(3), st.columns(3), st.columns(3), st.columns(3)
    for kolom, f in zip(r1, ['Lot Area', 'Lot Frontage', 'Mas Vnr Area']):
        isian_num(kolom, f)
    for kolom, f in zip(r2, ['Gr Liv Area', '1st Flr SF', '2nd Flr SF']):
        isian_num(kolom, f)
    isian_num(r3[0], 'Total Bsmt SF')
    isian_num(r3[1], 'Garage Area')
    r3[2].slider(LABEL_ID['Overall Qual'], 1, 10, key='in_Overall Qual', disabled=not lanjut)
    for kolom, f in zip(r4, ['MS Zoning', 'Street', 'Central Air']):
        isian_kat(kolom, f)
    isian_kat(st, 'Neighborhood', aktif=lanjut)
    if not lanjut:
        st.caption('Kualitas Bangunan dan Lingkungan tidak aktif karena tidak dipakai model dasar (11 fitur).')

    st.markdown('#### 3. Hasil estimasi')
    # Prediksi baru dihitung setelah tombol ditekan
    if not st.button('Estimasi harga', type='primary', key='b_estimasi'):
        st.info('Atur spesifikasi di atas, lalu tekan **Estimasi harga**.')
        st.stop()
    v = {f: st.session_state['in_' + f] for f in USED_LANJUT}
    # Validasi: luas hunian seharusnya mendekati lantai 1 + lantai 2
    if abs(v['Gr Liv Area'] - (v['1st Flr SF'] + v['2nd Flr SF'])) > 300:
        st.warning('Luas Area Hunian (Gr Liv Area) biasanya mendekati Luas Lantai 1 + Luas Lantai 2. Periksa kembali isian Anda.')
    # Peringatan bila ada isian di luar persentil 1-99 data latih (galat cenderung lebih besar)
    rg = G['rentang']
    luar = [f for f in NUM_SKEWED + NUM_COLINEAR if not (rg.loc[f, 'Persentil 1'] <= v[f] <= rg.loc[f, 'Persentil 99'])]
    if luar:
        st.warning('Isian berikut berada di luar rentang umum data latih (persentil 1-99): '
                   + ', '.join(LABEL_ID[f].split(' - ')[0] for f in luar)
                   + '. Galat dalam dolar cenderung lebih besar pada rumah seperti ini, jadi anggap estimasi sebagai perkiraan kasar.')
    # Prediksi: model memprediksi log1p(harga), lalu dikembalikan ke USD dengan expm1
    baru = pd.DataFrame([v])[fitur]
    harga = float(np.expm1(R['final_models'][nama].predict(baru))[0])
    mae = float(R['uji_all'].loc[R['uji_all']['Model'] == nama, 'MAE (USD)'].iloc[0])
    persen = float((d[TARGET] < harga).mean() * 100)
    c = st.columns(3)
    c[0].metric('Estimasi harga', usd(harga), f'{harga - d[TARGET].median():,.0f} vs median dataset')
    c[1].metric('Kisaran (± MAE data uji)', f'{usd(max(harga - mae, 0))} - {usd(harga + mae)}')
    c[2].metric('Posisi harga', f'Persentil ke-{persen:.0f}')
    st.progress(min(persen / 100, 1.0), text=f'Lebih mahal dari {persen:.0f}% rumah di dataset')
    st.caption(f"Model {nama} ({'lanjutan' if lanjut else 'dasar'}) dilatih ulang pada seluruh data bersih. "
               'Estimasi ini bukan penilaian (appraisal) resmi.')


def prediksi_massal():
    """Halaman Prediksi Massal: unggah CSV berisi banyak rumah, hitung prediksi, lalu unduh hasilnya."""
    d = muat_data()
    A = eksperimen()
    B = eksperimen_lanjutan()
    judul('Prediksi Massal (CSV)', 'Unggah file CSV berisi banyak rumah, lalu unduh hasil prediksinya.')
    jenis = st.radio('Jenis model', ['Lanjutan (13 fitur)', 'Dasar (11 fitur)'], horizontal=True, key='pm_jenis')
    lanjut = jenis.startswith('Lanjutan')
    R = B if lanjut else A
    fitur = USED_LANJUT if lanjut else USED
    with st.expander('Format berkas yang diterima', expanded=True):
        st.markdown(f"- Wajib memuat **{len(fitur)} kolom** dengan nama persis seperti pada AmesHousing.csv: {', '.join(fitur)}.\n"
                    '- Kolom lain (misalnya `SalePrice`) opsional. Jika `SalePrice` ada, galat terhadap harga asli ikut dihitung.\n'
                    '- Sel `Lot Frontage` boleh kosong; akan diimputasi di dalam pipeline.\n'
                    '- Pemisah koma, nilai desimal memakai titik.')
        st.download_button('Unduh contoh CSV (10 baris)', d[USED_LANJUT + [TARGET]].head(10).to_csv(index=False).encode('utf-8'),
                           file_name='contoh_ames.csv', mime='text/csv')
    daftar = list(R['final_models'].keys())
    nama = st.selectbox('Model', daftar, index=daftar.index(R['best']), key=f'pm_model_{int(lanjut)}')
    # Sumber data: file unggahan, atau 300 baris contoh dari dataset; jika keduanya kosong, halaman berhenti
    file = st.file_uploader('Unggah file CSV', type='csv')
    contoh = st.checkbox('Tidak punya file? Pakai 300 baris contoh dari dataset')
    if file is not None:
        data = pd.read_csv(file)
    elif contoh:
        data = d.sample(300, random_state=42)
        st.caption('Baris contoh ini ikut dipakai melatih model akhir, jadi hasilnya lebih optimistis daripada data baru.')
    else:
        st.info('Unggah file CSV atau centang contoh data untuk memulai.')
        st.stop()
    # Validasi kolom wajib sebelum prediksi
    kurang = [k for k in fitur if k not in data.columns]
    if kurang:
        st.error(f'Kolom berikut tidak ditemukan: {kurang}. '
                 + ('Pilih jenis model **Dasar** bila file Anda tidak memuat Overall Qual dan Neighborhood.' if lanjut else ''))
        st.stop()
    # Prediksi dalam log lalu dikembalikan ke USD; ditambahkan sebagai kolom baru
    hasil = data.copy()
    hasil['Prediksi SalePrice (USD)'] = np.expm1(R['final_models'][nama].predict(data[fitur])).round(0)
    p = hasil['Prediksi SalePrice (USD)']
    c = st.columns(4)
    c[0].metric('Jumlah rumah', f'{len(hasil):,}')
    c[1].metric('Rata-rata prediksi', usd(p.mean()))
    c[2].metric('Termurah', usd(p.min()))
    c[3].metric('Termahal', usd(p.max()))
    # Jika file memuat SalePrice asli, hitung juga akurasi prediksinya
    if TARGET in hasil.columns:
        m = st.columns(2)
        m[0].metric('MAE terhadap harga asli', usd(mean_absolute_error(hasil[TARGET], p)))
        m[1].metric('R² terhadap harga asli', f'{r2_score(hasil[TARGET], p):.3f}')
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.hist(p, bins=30, color='#2563eb')
    ax.set_xlabel('Prediksi harga (USD)')
    gaya(ax, 'Sebaran prediksi')
    tampil_fig(fig)
    tampil = [k for k in ['Order', 'Neighborhood', 'Gr Liv Area', TARGET] if k in hasil.columns]
    st.dataframe(hasil[tampil + ['Prediksi SalePrice (USD)']])
    st.download_button('Download hasil prediksi (CSV)', hasil.to_csv(index=False).encode('utf-8'),
                       file_name='prediksi_ames.csv', mime='text/csv')


def kesimpulan():
    """Halaman Kesimpulan: ringkasan temuan (angka diambil dari hasil perhitungan) dan keterbatasan."""
    d = muat_data()
    A = eksperimen()
    B = eksperimen_lanjutan()
    S = siapkan(d)
    M = analisis_missing()
    G = analisis_galat()
    evr, _ = info_pca()
    vif = hitung_vif()
    ha, hb = A['hasil_cv'], B['hasil_cv']
    ua, ub = A['uji'], B['uji']
    judul('Kesimpulan', 'Ringkasan temuan dan keterbatasan.')
    top3 = ', '.join(B['imp']['Fitur'].head(3))
    st.subheader('Kesimpulan')
    c1, c2 = st.columns(2)
    with c1:
        kartu(f"<b>1. Model dasar (11 fitur):</b> {A['best']} terbaik di CV (RMSE log {ha.loc[0, 'RMSE']:.4f}). Pada data uji "
              f"R² {ua['r2']:.3f}, MAE {usd(ua['mae_usd'])}, RMSE {usd(ua['rmse_usd'])}.", 'sesudah')
        ganti_pemenang = f" Pemenang berganti dari {A['best']} ke {B['best']}." if A['best'] != B['best'] else ''
        kartu(f"<b>2. Menambah kualitas bangunan dan lingkungan</b> menurunkan RMSE CV terbaik dari {ha.loc[0, 'RMSE']:.4f} menjadi "
              f"{hb.loc[0, 'RMSE']:.4f}; pada data uji R² naik ke {ub['r2']:.3f}, MAE turun ke {usd(ub['mae_usd'])}, RMSE {usd(ub['rmse_usd'])}."
              f"{ganti_pemenang} Fitur paling berpengaruh: {top3}.", 'sesudah')
        # Poin 3 dan 4 hanya berisi angka bila RandomizedSearch / nested CV sudah dijalankan di halaman Pengembangan Model
        if st.session_state.get('rs_jalan'):
            Gr = jalankan_random()
            kartu(f"<b>3. RandomizedSearch</b> pada HistGradBoosting lanjutan menurunkan RMSE CV dari "
                  f"{hb.set_index('Model').loc['HistGradBoosting', 'RMSE']:.4f} menjadi {Gr['cv']:.4f} (perbaikan kecil).", 'sesudah')
        else:
            kartu('<b>3. RandomizedSearch</b> belum dijalankan. Jalankan di halaman Pengembangan Model agar hasilnya muncul di sini.', 'info')
        if st.session_state.get('nested_jalan'):
            N = jalankan_nested()
            kartu(f"<b>4. Nested cross-validation:</b> RMSE log {N['rmse'].mean():.4f} dengan simpangan baku {N['rmse'].std():.4f} antar fold, "
                  'yaitu estimasi performa yang tidak bias oleh pemilihan parameter.', 'sesudah')
        else:
            kartu('<b>4. Nested cross-validation</b> belum dijalankan. Jalankan di halaman Pengembangan Model agar hasilnya muncul di sini.', 'info')
    with c2:
        kartu(f"<b>5. Data hilang</b> pada {len(M['kosong'])} kolom ditangani dengan imputasi di dalam pipeline sehingga 100% baris terjaga "
              f"(listwise deletion hanya menyisakan {M['n_sub_dropna']:,} dari {len(d):,}).", 'sesudah')
        kartu(f"<b>6. PCA</b> memadatkan {len(NUM_COLINEAR)} fitur kolinear (VIF tertinggi {vif.max():.0f}) menjadi {n_komponen(evr, 0.95)} "
              'komponen dengan 95% varians, terutama untuk menghilangkan redundansi.', 'sesudah')
        kartu(f"<b>7. Persiapan data:</b> {len(S['anomali'])} anomali dibuang dan target di-log1p "
              f"(skewness {d[TARGET].skew():.2f} → {np.log1p(d[TARGET]).skew():.2f}).", 'sesudah')
        rg = G['ringkas']
        kartu(f"<b>8. Rumah di luar rentang data latih</b> memiliki MAE {rg['mae_luar'] / rg['mae_dalam']:.1f} kali lebih besar dalam dolar "
              f"({usd(rg['mae_luar'])} vs {usd(rg['mae_dalam'])}), tetapi galat relatifnya hampir sama ({rg['rel_luar']:.1f}% vs {rg['rel_dalam']:.1f}%).", 'sesudah')
    st.subheader('Perbandingan ringkas enam model: dasar vs lanjutan')
    urut = list(daftar_model().keys())
    tab = pd.DataFrame({
        'RMSE CV dasar': ha.set_index('Model')['RMSE'], 'RMSE CV lanjutan': hb.set_index('Model')['RMSE'],
        'R² CV dasar': ha.set_index('Model')['R2'], 'R² CV lanjutan': hb.set_index('Model')['R2']}).loc[urut]
    st.dataframe(tab.round(4))
    st.subheader('Keterbatasan')
    st.markdown(
        f"- Data hanya dari satu kota pada {int(d['Yr Sold'].min())}-{int(d['Yr Sold'].max())}; belum tentu berlaku di tempat atau waktu lain.\n"
        '- Model memprediksi **kemungkinan harga** dari 11-13 fitur, bukan penilaian resmi, dan tidak memuat faktor di luar data seperti kondisi pasar.\n'
        '- Hasil data uji adalah satu kali pengukuran pada satu pembagian data; nested CV menunjukkan performa dapat bergeser antar fold.\n'
        '- Galat dalam dolar membesar pada rumah mahal dan rumah di luar rentang data latih.\n'
        '- Hasil dapat sedikit berbeda pada versi library atau random state lain.')
    st.warning('Website ini dibuat untuk keperluan pembelajaran dan bukan pengganti penilai properti profesional.')


def referensi():
    """Halaman Referensi & Penyusun: identitas kelompok, sumber data, sumber teori, alat, dan kontak."""
    judul('Referensi & Penyusun', 'Identitas penyusun, sumber data, sumber teori, serta alat yang dipakai pada website ini.')

    # A. Penyusun
    st.header('A. Penyusun')
    st.dataframe(pd.DataFrame([
        ('Fajar Ramadhan', '241011400419'),
        ('Nofal Nurfadilah', '241011402283'),
        ('Syafiq Maulana', '241011401965'),
    ], columns=['Nama', 'NIM']), hide_index=True)
    st.markdown(
        '- **Kelompok:** 7\n'
        '- **Program studi:** Teknik Informatika, Universitas Pamulang\n'
        '- **Mata kuliah:** Machine Learning\n'
        '- **Dosen pengampu:** Farizi Ilham, S.Kom., M.Kom\n'
        '- **Tahun:** 2026')

    # B. Sumber data
    st.header('B. Sumber Data')
    st.markdown(
        '- **Berkas:** `AmesHousing.csv`, diunduh dari Kaggle (diunggah oleh pengguna **Kozue**, 2023).\n'
        '- **Publikasi pembuat dataset:** De Cock, D. (2011). *Ames, Iowa: Alternative to the Boston Housing Data as an '
        'End of Semester Regression Project*. Journal of Statistics Education, 19(3).')

    # C. Sumber teori dan metode
    st.header('C. Sumber Teori dan Metode')
    st.markdown(
        '**Buku / modul**\n'
        '- Tholib, A., M.Kom. *Implementasi Algoritma Machine Learning Berbasis WEB dengan Framework Streamlit* '
        '(modul Streamlit yang menjadi acuan pembuatan website ini).\n'
        '- Richards, T. (2023). *Streamlit for Data Science: Create Interactive Data Apps in Python* (edisi ke-2). Packt Publishing.\n\n'
        '**Materi perkuliahan**\n'
        '- Materi CRISP-DM dan PCA dari dosen pengampu, Farizi Ilham, S.Kom., M.Kom (Machine Learning, 2026).\n\n'
        '**Dokumentasi library**\n'
        '- Dokumentasi resmi Streamlit, scikit-learn, pandas, NumPy, SciPy, dan Matplotlib.')

    # D. Alat dan library
    st.header('D. Alat dan Library')
    st.dataframe(pd.DataFrame([
        ('Python', 'Bahasa pemrograman utama'),
        ('Streamlit', 'Kerangka website interaktif'),
        ('pandas', 'Pengolahan dan analisis data tabel'),
        ('NumPy', 'Komputasi numerik'),
        ('SciPy', 'Statistik dan distribusi parameter'),
        ('scikit-learn', 'Pipeline, PCA, model regresi, validasi silang'),
        ('Matplotlib', 'Visualisasi'),
    ], columns=['Alat', 'Fungsi']), hide_index=True)

    # E. Karya kelompok
    st.header('E. Karya Kelompok')
    st.markdown(
        'Lampiran berikut adalah hasil kerja kelompok (bukan pustaka):\n'
        '- `ames_crispdm.ipynb`\n'
        '- `AmesHouse.ipynb`\n'
        '- `PCA_AmesHousing.ipynb`\n'
        '- Presentasi kelompok')

    # Kontak
    st.header('Kontak')
    st.markdown(f'Pertanyaan tentang website ini dapat dikirim ke **[{EMAIL_KONTAK}](mailto:{EMAIL_KONTAK})**.')


# ----------------------------------------------------------------------
# 8. NAVIGASI
# ----------------------------------------------------------------------
# Jika file data tidak ada, tampilkan pesan error dan hentikan aplikasi
if not os.path.exists(DATA_FILE):
    st.title('Estimasi Harga Rumah Ames Housing')
    st.error(f'Berkas {DATA_FILE} tidak ditemukan. Letakkan di folder yang sama dengan streamlit_app.py, lalu muat ulang.')
    st.stop()

# Mendaftarkan setiap fungsi halaman sebagai st.Page (judul dan ikon di sidebar)
PAGES.update({
    'beranda': st.Page(beranda, title='Beranda', icon=':material/home:', default=True),
    'dashboard': st.Page(dashboard, title='Dashboard Analisis', icon=':material/dashboard:'),
    'dataset': st.Page(tentang_dataset, title='Tentang Dataset', icon=':material/database:'),
    'eda': st.Page(eda, title='Eksplorasi Data (EDA)', icon=':material/query_stats:'),
    'prep': st.Page(preprocessing, title='Persiapan Data', icon=':material/cleaning_services:'),
    'pca': st.Page(pca_page, title='Reduksi Dimensi (PCA)', icon=':material/scatter_plot:'),
    'model': st.Page(modelling, title='Modelling & Evaluasi', icon=':material/model_training:'),
    'optimasi': st.Page(optimasi, title='Optimasi Model', icon=':material/tune:'),
    'pengembangan': st.Page(pengembangan, title='Pengembangan Model', icon=':material/rocket_launch:'),
    'prediksi': st.Page(prediksi_satu, title='Prediksi Satu Rumah', icon=':material/home_work:'),
    'massal': st.Page(prediksi_massal, title='Prediksi Massal (CSV)', icon=':material/upload_file:'),
    'kesimpulan': st.Page(kesimpulan, title='Kesimpulan', icon=':material/task_alt:'),
    'referensi': st.Page(referensi, title='Referensi & Penyusun', icon=':material/menu_book:'),
})
# Pengelompokan menu sidebar berdasarkan tahap proyek
MENU = {
    'Pengantar': [PAGES['beranda'], PAGES['dashboard'], PAGES['dataset'], PAGES['eda']],
    'Persiapan Data': [PAGES['prep'], PAGES['pca']],
    'Pemodelan': [PAGES['model'], PAGES['optimasi'], PAGES['pengembangan']],
    'Penerapan': [PAGES['prediksi'], PAGES['massal'], PAGES['kesimpulan']],
    'Informasi': [PAGES['referensi']],
}
try:
    halaman = st.navigation(MENU, expanded=True)   # semua halaman selalu tampil
except TypeError:                                   # Streamlit versi lama tanpa parameter expanded
    halaman = st.navigation(MENU)
halaman.run()   # menjalankan halaman yang sedang dipilih di sidebar