# ======================================================================
#  app_ames.py - Website Estimasi Harga Rumah Ames Housing (CRISP-DM)
#  Jalankan : streamlit run app_ames.py
#  Data     : AmesHousing.csv (satu folder dengan file ini)
#  Library  : pip install -r requirements.txt
#  Isi      : halaman 'Dashboard Analisis' = kode bab2.py (Bab II laporan);
#             halaman lain memakai pipeline ames_crispdm.ipynb, analisis
#             AmesHouse.ipynb (10 masalah EDA, data hilang) dan
#             PCA_AmesHousing.ipynb (PCA pada seluruh matriks fitur).
#  Catatan  : saat pertama dibuka, 6 model dilatih sekali (20-60 detik);
#             setelah itu hasilnya disimpan di cache.
# ======================================================================
import os
import time

import matplotlib
import numpy as np
import pandas as pd
import streamlit as st

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from scipy import stats  # noqa: E402
from sklearn.base import clone  # noqa: E402
from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor  # noqa: E402
from sklearn.feature_selection import mutual_info_regression  # noqa: E402
from sklearn.impute import KNNImputer, SimpleImputer  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402
from sklearn.linear_model import ElasticNet, LinearRegression, Ridge  # noqa: E402
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score  # noqa: E402
from sklearn.model_selection import GridSearchCV, KFold, cross_validate, train_test_split  # noqa: E402
from sklearn.neighbors import KNeighborsRegressor  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, RobustScaler, StandardScaler  # noqa: E402
from sklearn.svm import SVR  # noqa: E402
from sklearn.tree import DecisionTreeRegressor  # noqa: E402

st.set_page_config(page_title='Dashboard Ames Housing', page_icon='🏠', layout='wide')
st.markdown('''<style>
div[data-testid="stMetric"]{border-radius:14px;padding:14px 18px;border:1px solid rgba(128,128,128,.28);
  border-top:4px solid #3b82f6;background:rgba(128,128,128,.08)}
/* teks metrik boleh turun baris (tidak dipotong dengan "...") */
div[data-testid="stMetricValue"],div[data-testid="stMetricValue"] *,
div[data-testid="stMetricLabel"],div[data-testid="stMetricLabel"] *,
div[data-testid="stMetricDelta"],div[data-testid="stMetricDelta"] *{
  white-space:normal !important;overflow:visible !important;text-overflow:clip !important;overflow-wrap:anywhere}
div[data-testid="stMetricValue"]{font-size:1.65rem !important;line-height:1.25}
.hero{background:linear-gradient(120deg,#0f766e 0%,#2563eb 100%);padding:26px 30px;border-radius:18px;margin-bottom:10px}
.hero .judul{color:#fff;font-size:2.1rem;font-weight:800;line-height:1.2}
.hero p{color:#e3eeff;margin:.5rem 0 0 0}
.chip{display:inline-block;padding:3px 12px;margin:10px 6px 0 0;border-radius:999px;background:rgba(255,255,255,.2);
  color:#fff;font-size:.8rem}
.kartu{border-radius:12px;padding:12px 16px;border:1px solid rgba(128,128,128,.3);background:rgba(128,128,128,.07);
  margin-bottom:8px;font-size:.93rem;line-height:1.5}
.sebelum{border-left:6px solid #f59e0b}
.sesudah{border-left:6px solid #14b8a6}
.info{border-left:6px solid #3b82f6}
.tag{font-size:.68rem;letter-spacing:.09em;font-weight:700;opacity:.7;margin-bottom:2px}
</style>''', unsafe_allow_html=True)

# ----------------------------------------------------------------------
# Konstanta (pipeline mengikuti ames_crispdm.ipynb)
# ----------------------------------------------------------------------
DATA_FILE = 'AmesHousing.csv'
TARGET = 'SalePrice'
NUM_SKEWED = ['Lot Area', 'Lot Frontage', 'Mas Vnr Area']
NUM_COLINEAR = ['Gr Liv Area', 'Total Bsmt SF', '1st Flr SF', '2nd Flr SF', 'Garage Area']
CAT_FEATURES = ['MS Zoning', 'Street', 'Central Air']
USED = NUM_SKEWED + NUM_COLINEAR + CAT_FEATURES
NUM_ALL = NUM_SKEWED + NUM_COLINEAR + ['Overall Qual', 'Year Built']
BATAS = {'Lot Area': (1000.0, 250000.0), 'Lot Frontage': (0.0, 400.0), 'Mas Vnr Area': (0.0, 2000.0),
         'Gr Liv Area': (300.0, 6500.0), 'Total Bsmt SF': (0.0, 6500.0), '1st Flr SF': (300.0, 5500.0),
         '2nd Flr SF': (0.0, 2500.0), 'Garage Area': (0.0, 1600.0)}

# Label isian pada halaman Prediksi: "Bahasa Indonesia - nama kolom asli (satuan)"
LABEL_ID = {
    'Lot Area': 'Luas Lahan - Lot Area (sqft)',
    'Lot Frontage': 'Lebar Lahan Depan Jalan - Lot Frontage (feet)',
    'Mas Vnr Area': 'Luas Lapisan Dinding Bata/Batu - Mas Vnr Area (sqft)',
    'Gr Liv Area': 'Luas Area Hunian - Gr Liv Area (sqft)',
    'Total Bsmt SF': 'Luas Basement - Total Bsmt SF (sqft)',
    '1st Flr SF': 'Luas Lantai 1 - 1st Flr SF (sqft)',
    '2nd Flr SF': 'Luas Lantai 2 - 2nd Flr SF (sqft)',
    'Garage Area': 'Luas Garasi - Garage Area (sqft)',
    'MS Zoning': 'Zonasi Lahan - MS Zoning',
    'Street': 'Jenis Akses Jalan - Street',
    'Central Air': 'AC Sentral - Central Air',
}
OPSI_ID = {
    'MS Zoning': {'RL': 'Permukiman kepadatan rendah', 'RM': 'Permukiman kepadatan sedang', 'RH': 'Permukiman kepadatan tinggi',
                  'FV': 'Permukiman Floating Village', 'C (all)': 'Komersial', 'A (agr)': 'Pertanian', 'I (all)': 'Industri'},
    'Street': {'Pave': 'Beraspal', 'Grvl': 'Kerikil'},
    'Central Air': {'Y': 'Ya', 'N': 'Tidak'},
}


def tampil_opsi(fitur):
    peta = OPSI_ID[fitur]
    return lambda v: f'{peta[v]} ({v})' if v in peta else str(v)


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


def usd(x):
    return f'${x:,.0f}'


def rmse_fn(a, b):
    return float(np.sqrt(mean_squared_error(a, b)))


def judul(teks, sub):
    st.title(teks)
    st.caption(sub)


def tampil_fig(fig):
    st.pyplot(fig)
    plt.close(fig)


def gaya(ax, title=None):
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    if title:
        ax.set_title(title, fontweight='bold')


def kartu(isi, jenis='info', tag=None):
    t = f'<div class="tag">{tag}</div>' if tag else ''
    st.markdown(f'<div class="kartu {jenis}">{t}{isi}</div>', unsafe_allow_html=True)


def sb(teks, sebelum, sesudah):
    st.markdown(f'#### {teks}')
    a, b = st.columns(2)
    with a:
        kartu(sebelum, 'sebelum', 'SEBELUM MITIGASI')
    with b:
        kartu(sesudah, 'sesudah', 'SESUDAH MITIGASI')


# ----------------------------------------------------------------------
# Data dan pipeline
# ----------------------------------------------------------------------
@st.cache_data
def muat_data():
    return pd.read_csv(DATA_FILE)


def mask_anomali(d):
    return (d['Gr Liv Area'] > 4000) & (d[TARGET] < 300000)


@st.cache_data
def siapkan(df):
    anomali = df[mask_anomali(df)]
    bersih = df.drop(index=anomali.index).reset_index(drop=True)
    X = bersih.drop(columns=[TARGET, 'Order', 'PID'])
    y = np.log1p(bersih[TARGET])
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)
    return dict(anomali=anomali, bersih=bersih, X=X, y=y, Xtr=Xtr, Xte=Xte, ytr=ytr, yte=yte)


def buat_preprocessor(pca_kolinear=True, indikator=False):
    pipe_skew = Pipeline([
        ('impute', SimpleImputer(strategy='median', add_indicator=indikator)),
        ('log', FunctionTransformer(np.log1p, feature_names_out='one-to-one')),
        ('scale', RobustScaler()),
    ])
    langkah = [('impute', SimpleImputer(strategy='median')), ('scale', StandardScaler())]
    if pca_kolinear:
        langkah.append(('pca', PCA(n_components=0.95, random_state=42)))
    pipe_cat = Pipeline([
        ('impute', SimpleImputer(strategy='most_frequent')),
        ('ohe', OneHotEncoder(handle_unknown='ignore', sparse_output=False)),
    ])
    return ColumnTransformer([
        ('skew', pipe_skew, NUM_SKEWED),
        ('colinear', Pipeline(langkah), NUM_COLINEAR),
        ('cat', pipe_cat, CAT_FEATURES),
    ], remainder='drop')


def pipa(model, mode='kolinear', indikator=False):
    """mode: 'kolinear' (pipeline utama), 'tanpa' (tanpa PCA), 'seluruh' (PCA pada seluruh matriks)."""
    langkah = [('prep', buat_preprocessor(pca_kolinear=(mode == 'kolinear'), indikator=indikator))]
    if mode == 'seluruh':
        langkah.append(('pca', PCA(n_components=0.95, random_state=42)))
    langkah.append(('model', model))
    return Pipeline(langkah)


MODEL_INFO = [
    ('Ridge', 'Linear terregularisasi (L2)', 'alpha=1.0'),
    ('ElasticNet', 'Linear terregularisasi (L1+L2)', 'alpha=0.001, l1_ratio=0.5'),
    ('KNN Regressor', 'Berbasis jarak', 'n_neighbors=10, weights=distance'),
    ('SVR (RBF)', 'Berbasis jarak/geometri', 'C=3.0, epsilon=0.05'),
    ('Random Forest', 'Ensemble pohon', 'n_estimators=300'),
    ('HistGradBoosting', 'Ensemble pohon (boosting)', 'default'),
]


def daftar_model():
    return {
        'Ridge': Ridge(alpha=1.0),
        'ElasticNet': ElasticNet(alpha=0.001, l1_ratio=0.5, max_iter=10000),
        'KNN Regressor': KNeighborsRegressor(n_neighbors=10, weights='distance'),
        'SVR (RBF)': SVR(kernel='rbf', C=3.0, epsilon=0.05),
        'Random Forest': RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1),
        'HistGradBoosting': HistGradientBoostingRegressor(random_state=42),
    }


SCORING = {'mae': 'neg_mean_absolute_error', 'rmse': 'neg_root_mean_squared_error', 'r2': 'r2'}


@st.cache_resource(show_spinner='Melatih dan mengevaluasi 6 model (hanya sekali, sekitar 20-60 detik)...')
def eksperimen():
    S = siapkan(muat_data())
    Xtr, Xte, ytr, yte = S['Xtr'], S['Xte'], S['ytr'], S['yte']
    pipes = {n: pipa(m) for n, m in daftar_model().items()}
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    rows, folds = [], {}
    for nama, pipe in pipes.items():
        cv = cross_validate(pipe, Xtr, ytr, cv=kf, scoring=SCORING, n_jobs=1)
        folds[nama] = -cv['test_rmse']
        rows.append({'Model': nama, 'MAE': -cv['test_mae'].mean(), 'RMSE': -cv['test_rmse'].mean(),
                     'RMSE_std': cv['test_rmse'].std(), 'R2': cv['test_r2'].mean()})
    hasil_cv = pd.DataFrame(rows).sort_values('RMSE').reset_index(drop=True)
    best = hasil_cv.loc[0, 'Model']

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
    eval_model = fit_train[best]
    pred_log = eval_model.predict(Xte)
    imp = permutation_importance(eval_model, Xte[USED], yte, n_repeats=5, random_state=42,
                                 scoring='neg_root_mean_squared_error', n_jobs=1)
    imp_df = pd.DataFrame({'Fitur': USED, 'Kenaikan RMSE (log) bila diacak': imp.importances_mean}
                          ).sort_values('Kenaikan RMSE (log) bila diacak', ascending=False)
    return dict(hasil_cv=hasil_cv, folds=folds, best=best, uji=uji, uji_all=uji_all, imp=imp_df, y_test=yte,
                pred_log=pred_log, prep_fit=buat_preprocessor().fit(Xtr), final_models=final_models)


def n_komponen(evr, batas):
    return int((np.cumsum(evr) < batas - 1e-12).sum() + 1)


def vif_frame(data):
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
    data = muat_data()[NUM_COLINEAR]
    return vif_frame(data.fillna(data.median()))


@st.cache_data
def info_pca():
    S = siapkan(muat_data())
    pipe = Pipeline([('impute', SimpleImputer(strategy='median')), ('scale', StandardScaler()),
                     ('pca', PCA(random_state=42))]).fit(S['Xtr'][NUM_COLINEAR])
    p = pipe.named_steps['pca']
    muatan = pd.DataFrame(p.components_, columns=NUM_COLINEAR, index=[f'PC{i + 1}' for i in range(len(p.components_))])
    return p.explained_variance_ratio_, muatan


@st.cache_data
def info_pca_penuh():
    S = siapkan(muat_data())
    prep = buat_preprocessor(pca_kolinear=False).fit(S['Xtr'])
    Z = prep.transform(S['Xtr'])
    return PCA(random_state=42).fit(Z).explained_variance_ratio_, Z.shape[1]


@st.cache_data(show_spinner='Menghitung dampak PCA terhadap performa (validasi silang)...')
def dampak_pca():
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
    A = {}
    y = df[TARGET]
    X1 = df[['Gr Liv Area']]
    # 1. leakage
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
    # 8. masking effect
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


PAGES = {}

# ======================================================================
# HALAMAN
# ======================================================================
def beranda():
    d = muat_data()
    S = siapkan(d)
    R = eksperimen()
    st.markdown(
        f'''<div class="hero"><div class="judul">Estimasi Harga Rumah Ames Housing</div>
        <p>Dari data mentah sampai prediksi: eksplorasi, penanganan data hilang, PCA, enam algoritma regresi,
        dan aplikasi prediksi interaktif.</p>
        <span class="chip">CRISP-DM</span><span class="chip">Regresi</span>
        <span class="chip">Model terbaik: {R['best']}</span><span class="chip">Streamlit</span></div>''',
        unsafe_allow_html=True)
    st.caption('Disusun oleh: Fajar Ramadhan (241011400419) · Nofal Nurfadilah (241011402283) · '
               'Syafiq Maulana (241011401965)')
    c = st.columns(4)
    c[0].metric('Rumah dalam dataset', f'{len(d):,}')
    c[1].metric('Fitur prediktor', d.shape[1] - 3)
    c[2].metric('Sel data kosong', f'{int(d.isna().sum().sum()):,}')
    c[3].metric('Anomali dibuang', len(S['anomali']))
    kartu(f"<b>Masalah utama.</b> Penilaian harga rumah secara manual lambat, mahal, dan subjektif. Proyek ini "
          f"menaksir <b>SalePrice</b> dari dimensi fisik properti. Tantangannya: harga menceng ke kanan "
          f"(skewness {d[TARGET].skew():.2f}), fitur ukuran saling tumpang tindih (VIF di atas 100), "
          f"data hilang, dan outlier.", 'info', 'LATAR MASALAH')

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

    st.subheader('Hasil utama')
    u = R['uji']
    m = st.columns(4)
    m[0].metric('Model terbaik (CV)', R['best'])
    m[1].metric('R² data uji', f"{u['r2']:.3f}")
    m[2].metric('MAE data uji', usd(u['mae_usd']))
    m[3].metric('RMSE data uji', usd(u['rmse_usd']))
    st.caption(f"Rata-rata galat sekitar {u['mae_usd'] / d[TARGET].mean() * 100:.0f}% dari harga rata-rata. "
               'Model dipilih lewat validasi silang pada data latih dan diuji satu kali pada data uji (20%).')


def dashboard():
    """Dashboard dari bab2.py (Bab II laporan) - kode asli dipertahankan, lalu ditambah eksplorasi lanjutan."""
    df = muat_data()

    # 2.1 Elemen teks dan pengaturan judul
    st.title('Dashboard Analisis Harga Rumah Ames')
    st.header('Eksplorasi Dataset Ames Housing')
    st.markdown(
        'Dataset **Ames Housing** berisi data penjualan rumah di kota Ames, Iowa. '
        'Variabel yang dianalisis: :blue[SalePrice] (harga jual), :green[Gr Liv Area] (luas hunian), '
        'dan :orange[Overall Qual] (kualitas bangunan).'
    )
    st.caption('Praktikum Machine Learning - Fajar Ramadhan, Nofal Nurfadilah, Syafiq Maulana')

    # 2.4 Input form dan 2.5 sidebar: filter data
    st.sidebar.header('Filter Data')

    pilihan_nb = ['Semua'] + sorted(df['Neighborhood'].unique())
    nb = st.sidebar.selectbox('Neighborhood', pilihan_nb)

    th_min, th_max = int(df['Year Built'].min()), int(df['Year Built'].max())
    tahun = st.sidebar.slider('Rentang Year Built', th_min, th_max, (th_min, th_max))

    hg_min, hg_max = int(df['SalePrice'].min()), int(df['SalePrice'].max())
    harga = st.sidebar.slider('Rentang SalePrice (USD)', hg_min, hg_max, (hg_min, hg_max), step=1000)

    semua_kolom = st.sidebar.checkbox('Tampilkan semua 82 kolom pada tabel')

    # data hasil filter dipakai oleh tabel, metric, dan grafik
    data = df[df['Year Built'].between(*tahun) & df['SalePrice'].between(*harga)]
    if nb != 'Semua':
        data = data[data['Neighborhood'] == nb]

    if data.empty:
        st.warning('Tidak ada rumah yang cocok dengan filter. Ubah pilihan di sidebar.')
        st.stop()

    # 2.2 st.metric di dalam st.columns
    st.subheader('Ringkasan Data')
    m1, m2, m3, m4 = st.columns(4)
    m1.metric('Total Baris Data', f'{len(data):,}')
    m2.metric('Rata-rata SalePrice', f'${data["SalePrice"].mean():,.0f}',
              f'{data["SalePrice"].mean() - df["SalePrice"].mean():,.0f} vs seluruh data')
    m3.metric('Rata-rata Gr Liv Area', f'{data["Gr Liv Area"].mean():,.0f} sqft')
    m4.metric('Rata-rata Overall Qual', f'{data["Overall Qual"].mean():.1f}')

    # 2.2 st.dataframe: tabel interaktif
    st.subheader('Tabel Data')
    kolom_utama = ['Neighborhood', 'Year Built', 'Overall Qual', 'Gr Liv Area', 'Lot Area', 'SalePrice']
    st.dataframe(data if semua_kolom else data[kolom_utama])
    st.download_button('Download hasil filter (CSV)', (data if semua_kolom else data[kolom_utama]).to_csv(index=False).encode('utf-8'),
                       file_name='ames_filter.csv', mime='text/csv')

    # 2.3 Visualisasi dan 2.5 st.columns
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

    # ---------------- Pengembangan (tambahan baru) ----------------
    st.divider()
    st.subheader('Eksplorasi Lanjutan')
    st.caption('Mengikuti filter di sidebar.')
    t1, t2, t3 = st.tabs(['Korelasi dengan harga', 'Harga per Neighborhood', 'Fitur kategorikal'])
    with t1:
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
        pilih = st.multiselect('Kolom ditampilkan', d.columns.tolist(),
                               default=['Neighborhood', 'Year Built', 'Overall Qual', 'Gr Liv Area', 'Lot Area', TARGET],
                               key='td_kolom')
        n = st.slider('Jumlah baris awal', 5, 100, 20, key='td_n')
        st.dataframe(d[pilih or [TARGET]].head(n))
        st.caption('Data mentah belum dibersihkan. Anomali dan data kosong ditangani pada halaman Persiapan Data.')

    with t4:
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
        fitur = st.selectbox('Pilih fitur numerik', NUM_ALL, index=NUM_ALL.index('Gr Liv Area'), key='eda_hub')
        tmp = d[[fitur, TARGET]].dropna().copy()
        tmp['Status'] = np.where(mask_anomali(d.loc[tmp.index]), 'Anomali', 'Normal')
        st.scatter_chart(tmp, x=fitur, y=TARGET, color='Status')
        st.caption(f'Korelasi {fitur} dengan SalePrice: {tmp[fitur].corr(tmp[TARGET]):.2f}. Titik "Anomali" adalah rumah > 4000 sqft '
                   'dengan harga < $300.000.')
    with t3:
        kol = NUM_ALL + [TARGET]
        kor = d[kol].corr()
        fig, ax = plt.subplots(figsize=(7.5, 5.5))
        im = ax.imshow(kor.values, cmap='RdBu_r', vmin=-1, vmax=1)
        ax.set_xticks(range(len(kol)))
        ax.set_yticks(range(len(kol)))
        ax.set_xticklabels(kol, rotation=60, ha='right', fontsize=8)
        ax.set_yticklabels(kol, fontsize=8)
        for i in range(len(kol)):
            for j in range(len(kol)):
                ax.text(j, i, f'{kor.values[i, j]:.2f}', ha='center', va='center', fontsize=6)
        fig.colorbar(im, ax=ax, shrink=0.8)
        fig.tight_layout()
        tampil_fig(fig)
        st.caption('Fitur ukuran (Gr Liv Area, 1st Flr SF, Total Bsmt SF) saling berkorelasi tinggi sekaligus kuat terhadap harga.')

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
        st.markdown('**6. Bias asumsi linearitas (Pearson vs Spearman vs Mutual Information)**')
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
    d = muat_data()
    S = siapkan(d)
    R = eksperimen()
    M = analisis_missing()
    A = analisis_eda(d)
    judul('Persiapan Data (Preprocessing)', 'Data dibersihkan dan disiapkan agar model tidak menghitung dobel, tidak menghafal, dan tidak bocor.')
    st.caption('Alur: Cleaning → Pembuangan anomali → Split 80/20 → Imputasi → Transformasi dan scaling → One-Hot Encoding → PCA')
    t1, t2, t3, t4, t5 = st.tabs(['Langkah cleaning', 'Anomali & split', 'Data hilang', 'Skewness & scaling', 'Pipeline'])

    with t1:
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
        selisih = dm.loc[0, 'RMSE CV (log)'] - dm.loc[1, 'RMSE CV (log)']
        if selisih > 0.0005:
            st.success(f'Menambahkan indikator missing menurunkan RMSE CV sebesar {selisih:.4f}. Layak dipertimbangkan untuk pipeline akhir.')
        else:
            st.info(f'Selisih RMSE CV hanya {selisih:+.4f}, jadi indikator missing tidak memberi perbaikan berarti. '
                    'Pipeline tetap memakai imputasi median yang lebih sederhana.')
        st.caption('KNN memulihkan Lot Frontage lebih akurat daripada median (bagian 4), tetapi dampaknya pada model belum diuji karena '
                   'KNN membutuhkan fitur bantu di dalam pipeline. Ini menjadi saran pengembangan.')

    with t4:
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
        fig, ax = plt.subplots(figsize=(8, 3.5))
        x = np.arange(1, len(evr) + 1)
        ax.bar(x, evr, color='#93c5fd', label='Varians per komponen')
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
    d = muat_data()
    R = eksperimen()
    h, uji = R['hasil_cv'], R['uji']
    judul('Modelling & Evaluasi', 'Enam algoritma regresi dibandingkan dengan 5-fold cross-validation, lalu diuji pada data uji (20%).')
    num = NUM_SKEWED + NUM_COLINEAR
    vif = hitung_vif()
    kor = d[num].corr().abs().where(np.triu(np.ones((len(num), len(num))), 1).astype(bool))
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
        tabel = h.rename(columns={'RMSE_std': 'RMSE std'})
        st.dataframe(tabel.style.highlight_min(subset=['MAE', 'RMSE'], color='#bfdbfe').highlight_max(subset=['R2'], color='#bfdbfe')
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
        st.markdown('Karena target dimodelkan dalam skala log, metrik dilaporkan pada dua skala: log (untuk perbandingan model) dan USD (untuk dibaca manusia).')
        st.latex(r'RMSE = \sqrt{\frac{1}{n}\sum_{i=1}^{n}(y_i-\hat{y}_i)^2}')
        st.latex(r'MAE = \frac{1}{n}\sum_{i=1}^{n}|y_i-\hat{y}_i|')
        st.latex(r'R^2 = 1-\frac{\sum_i (y_i-\hat{y}_i)^2}{\sum_i (y_i-\bar{y})^2}')
        st.markdown('- **RMSE** menghukum galat besar lebih berat.\n- **MAE** adalah rata-rata galat dalam dolar, mudah dipahami.\n'
                    '- **R²** menyatakan proporsi variasi harga yang dijelaskan model.')
    with t3:
        ua = R['uji_all']
        st.write('Evaluasi pada data uji (20%). Pemilihan model tetap berdasarkan validasi silang, bukan berdasarkan tabel ini.')
        st.dataframe(ua.style.highlight_max(subset=['R2'], color='#bfdbfe').highlight_min(subset=['MAE (USD)', 'RMSE (USD)', 'RMSE (log)'], color='#bfdbfe')
                     .format({'R2': '{:.4f}', 'MAE (USD)': '${:,.0f}', 'RMSE (USD)': '${:,.0f}', 'RMSE (log)': '{:.4f}'}), hide_index=True)
        c = st.columns(4)
        c[0].metric('R²', f"{uji['r2']:.4f}")
        c[1].metric('MAE (USD)', usd(uji['mae_usd']))
        c[2].metric('RMSE (USD)', usd(uji['rmse_usd']))
        c[3].metric('RMSE (log)', f"{uji['rmse_log']:.4f}")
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
        imp = R['imp']
        kol = imp.columns[1]
        fig, ax = plt.subplots(figsize=(8, 3.8))
        ax.barh(imp['Fitur'][::-1], imp[kol][::-1], color='#0f766e')
        ax.set_xlabel('Kenaikan RMSE (log) saat fitur diacak')
        gaya(ax, 'Pentingnya fitur (permutation importance, data uji)')
        tampil_fig(fig)
        st.caption('Semakin besar kenaikan galat saat sebuah fitur diacak, semakin penting fitur itu bagi model.')


GRID = {'model__learning_rate': [0.05, 0.1], 'model__max_iter': [200, 400], 'model__max_leaf_nodes': [15, 31]}


@st.cache_resource(show_spinner='Menjalankan Grid Search 5-fold (sekitar 1 menit)...')
def jalankan_grid():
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


def segmen(d, seg):
    q1, q3 = d[TARGET].quantile([0.25, 0.75])
    sub = {'murah': d[d[TARGET] <= q1], 'median': d, 'mahal': d[d[TARGET] >= q3]}[seg]
    nilai = {f: float(sub[f].median()) for f in NUM_SKEWED + NUM_COLINEAR}
    for f in CAT_FEATURES:
        nilai[f] = sub[f].mode()[0]
    return nilai


def terapkan_profil(seg):
    for f, v in segmen(muat_data(), seg).items():
        st.session_state['in_' + f] = v


def prediksi_satu():
    d = muat_data()
    R = eksperimen()
    judul('Prediksi Harga Satu Rumah', 'Pilih model, isi spesifikasi rumah, lalu lihat estimasi harga beserta kisarannya.')
    if 'in_Lot Area' not in st.session_state:
        terapkan_profil('median')
    st.markdown('#### 1. Model dan profil awal')
    a, b = st.columns([1, 2])
    nama = a.selectbox('Model', list(R['final_models'].keys()), index=list(R['final_models'].keys()).index(R['best']),
                       help='Model dilatih ulang pada seluruh data bersih.', key='ps_model')
    with b:
        st.write('Isi cepat dengan profil rumah:')
        t = st.columns(3)
        t[0].button('Rumah murah (25% termurah)', on_click=terapkan_profil, args=('murah',), key='b_murah')
        t[1].button('Rumah median', on_click=terapkan_profil, args=('median',), key='b_median')
        t[2].button('Rumah mahal (25% termahal)', on_click=terapkan_profil, args=('mahal',), key='b_mahal')

    st.markdown('#### 2. Spesifikasi rumah')
    kol = st.columns(3)
    for i, f in enumerate(NUM_SKEWED + NUM_COLINEAR):
        lo, hi = BATAS[f]
        kol[i % 3].number_input(LABEL_ID[f], min_value=lo, max_value=hi, step=1.0, format='%.0f', key='in_' + f)
    for i, f in enumerate(CAT_FEATURES):
        kol[(len(NUM_SKEWED + NUM_COLINEAR) + i) % 3].selectbox(
            LABEL_ID[f], sorted(d[f].unique()), format_func=tampil_opsi(f), key='in_' + f)

    st.markdown('#### 3. Hasil estimasi')
    if not st.button('Estimasi harga', type='primary', key='b_estimasi'):
        st.info('Atur spesifikasi di atas, lalu tekan **Estimasi harga**.')
        st.stop()
    v = {f: st.session_state['in_' + f] for f in USED}
    if abs(v['Gr Liv Area'] - (v['1st Flr SF'] + v['2nd Flr SF'])) > 300:
        st.warning('Luas Area Hunian (Gr Liv Area) biasanya mendekati Luas Lantai 1 + Luas Lantai 2. Periksa kembali isian Anda.')
    baru = pd.DataFrame([v])[USED]
    harga = float(np.expm1(R['final_models'][nama].predict(baru))[0])
    mae = float(R['uji_all'].loc[R['uji_all']['Model'] == nama, 'MAE (USD)'].iloc[0])
    persen = float((d[TARGET] < harga).mean() * 100)
    c = st.columns(3)
    c[0].metric('Estimasi harga', usd(harga), f'{harga - d[TARGET].median():,.0f} vs median dataset')
    c[1].metric('Kisaran (± MAE data uji)', f'{usd(max(harga - mae, 0))} - {usd(harga + mae)}')
    c[2].metric('Posisi harga', f'Persentil ke-{persen:.0f}')
    st.progress(min(persen / 100, 1.0), text=f'Lebih mahal dari {persen:.0f}% rumah di dataset')
    st.caption(f'Model {nama} dilatih ulang pada seluruh data bersih. Estimasi ini bukan penilaian (appraisal) resmi.')


def prediksi_massal():
    d = muat_data()
    R = eksperimen()
    judul('Prediksi Massal (CSV)', 'Unggah file CSV berisi banyak rumah, lalu unduh hasil prediksinya.')
    with st.expander('Format berkas yang diterima'):
        st.markdown(f"- Wajib memuat **{len(USED)} kolom** dengan nama persis seperti pada AmesHousing.csv: {', '.join(USED)}.\n"
                    '- Kolom lain (misalnya `SalePrice`) opsional. Jika `SalePrice` ada, galat terhadap harga asli ikut dihitung.\n'
                    '- Pemisah koma, nilai desimal memakai titik.')
        st.download_button('Unduh contoh CSV (10 baris)', d[USED + [TARGET]].head(10).to_csv(index=False).encode('utf-8'),
                           file_name='contoh_ames.csv', mime='text/csv')
    nama = st.selectbox('Model', list(R['final_models'].keys()), index=list(R['final_models'].keys()).index(R['best']), key='pm_model')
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
    kurang = [k for k in USED if k not in data.columns]
    if kurang:
        st.error(f'Kolom berikut tidak ditemukan: {kurang}')
        st.stop()
    hasil = data.copy()
    hasil['Prediksi SalePrice (USD)'] = np.expm1(R['final_models'][nama].predict(data[USED])).round(0)
    p = hasil['Prediksi SalePrice (USD)']
    c = st.columns(4)
    c[0].metric('Jumlah rumah', f'{len(hasil):,}')
    c[1].metric('Rata-rata prediksi', usd(p.mean()))
    c[2].metric('Termurah', usd(p.min()))
    c[3].metric('Termahal', usd(p.max()))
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
    d = muat_data()
    R = eksperimen()
    S = siapkan(d)
    M = analisis_missing()
    evr, _ = info_pca()
    h, uji, imp = R['hasil_cv'], R['uji'], R['imp']
    vif = hitung_vif()
    judul('Kesimpulan & Saran', 'Ringkasan temuan, rekomendasi, dan keterbatasan.')
    top3 = ', '.join(imp['Fitur'].head(3))
    persen_mae = uji['mae_usd'] / d[TARGET].mean() * 100
    st.subheader('Kesimpulan')
    a, b = st.columns(2)
    with a:
        kartu(f"<b>1. Model terbaik: {R['best']}.</b> RMSE CV {h.loc[0, 'RMSE']:.4f} dan R² CV {h.loc[0, 'R2']:.3f}. "
              'Selisihnya dengan model lain kecil.', 'sesudah')
        kartu(f"<b>3. Fitur paling berpengaruh:</b> {top3}.", 'sesudah')
        kartu(f"<b>5. Data hilang</b> pada {len(M['kosong'])} kolom ditangani dengan imputasi di dalam pipeline sehingga "
              f"100% baris terjaga (listwise deletion hanya menyisakan {M['n_sub_dropna']:,} dari {len(d):,}).", 'sesudah')
    with b:
        kartu(f"<b>2. Performa data uji:</b> R² {uji['r2']:.3f}, MAE {usd(uji['mae_usd'])} (sekitar {persen_mae:.0f}% dari harga "
              f"rata-rata), RMSE {usd(uji['rmse_usd'])}.", 'sesudah')
        kartu(f"<b>4. PCA</b> memadatkan {len(NUM_COLINEAR)} fitur kolinear (VIF tertinggi {vif.max():.0f}) menjadi "
              f"{n_komponen(evr, 0.95)} komponen dengan 95% varians.", 'sesudah')
        kartu(f"<b>6. Persiapan data:</b> {len(S['anomali'])} anomali dibuang dan target di-log1p "
              f"(skewness {d[TARGET].skew():.2f} → {np.log1p(d[TARGET]).skew():.2f}).", 'sesudah')
    st.subheader('Perbandingan ringkas enam model (5-fold CV)')
    st.dataframe(h[['Model', 'MAE', 'RMSE', 'R2']].round(4), hide_index=True)
    c1, c2 = st.columns(2)
    with c1:
        st.subheader('Saran')
        kor_q = d['Overall Qual'].corr(d[TARGET])
        st.markdown(
            f"- **Tambahkan fitur kualitas dan lokasi.** `Overall Qual` berkorelasi {kor_q:.2f} dengan harga dan `Neighborhood` "
            'membedakan harga antarwilayah, tetapi keduanya belum dipakai model.\n'
            '- **Tuning lebih luas** (RandomizedSearch) dan **nested cross-validation** untuk estimasi yang lebih stabil.\n'
            '- **Pantau rumah di luar rentang data latih**, karena galat cenderung membesar di sana.\n'
            '- **Bungkus model sebagai REST API** agar dapat dipakai aplikasi lain.')
    with c2:
        st.subheader('Keterbatasan')
        st.markdown(
            f"- Data hanya dari satu kota pada {int(d['Yr Sold'].min())}-{int(d['Yr Sold'].max())}; belum tentu berlaku di tempat atau waktu lain.\n"
            '- Model memakai 11 fitur dan memprediksi **kemungkinan harga**, bukan penilaian resmi.\n'
            '- Evaluasi memakai satu kali split; hasil dapat sedikit berubah pada split atau versi library lain.')
    st.warning('Website ini dibuat untuk keperluan pembelajaran dan bukan pengganti penilai properti profesional.')


# ----------------------------------------------------------------------
# NAVIGASI
# ----------------------------------------------------------------------
if not os.path.exists(DATA_FILE):
    st.title('Estimasi Harga Rumah Ames Housing')
    st.error(f'Berkas {DATA_FILE} tidak ditemukan. Letakkan di folder yang sama dengan app_ames.py, lalu muat ulang.')
    st.stop()

PAGES.update({
    'beranda': st.Page(beranda, title='Beranda', icon=':material/home:', default=True),
    'dashboard': st.Page(dashboard, title='Dashboard Analisis', icon=':material/dashboard:'),
    'dataset': st.Page(tentang_dataset, title='Tentang Dataset', icon=':material/database:'),
    'eda': st.Page(eda, title='Eksplorasi Data (EDA)', icon=':material/query_stats:'),
    'prep': st.Page(preprocessing, title='Persiapan Data', icon=':material/cleaning_services:'),
    'pca': st.Page(pca_page, title='Reduksi Dimensi (PCA)', icon=':material/scatter_plot:'),
    'model': st.Page(modelling, title='Modelling & Evaluasi', icon=':material/model_training:'),
    'optimasi': st.Page(optimasi, title='Optimasi Model', icon=':material/tune:'),
    'prediksi': st.Page(prediksi_satu, title='Prediksi Satu Rumah', icon=':material/home_work:'),
    'massal': st.Page(prediksi_massal, title='Prediksi Massal (CSV)', icon=':material/upload_file:'),
    'kesimpulan': st.Page(kesimpulan, title='Kesimpulan & Saran', icon=':material/task_alt:'),
})
halaman = st.navigation({
    'Pengantar': [PAGES['beranda'], PAGES['dashboard'], PAGES['dataset'], PAGES['eda']],
    'Persiapan Data': [PAGES['prep'], PAGES['pca']],
    'Pemodelan': [PAGES['model'], PAGES['optimasi']],
    'Penerapan': [PAGES['prediksi'], PAGES['massal'], PAGES['kesimpulan']],
})
halaman.run()
st.sidebar.divider()
st.sidebar.caption('Tugas Machine Learning - Kelompok 7  \nInformatika, Universitas Pamulang')