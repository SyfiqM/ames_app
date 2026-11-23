# ======================================================================
#  app_ames.py - Website Estimasi Harga Rumah Ames Housing (CRISP-DM)
#  Pengembangan dari bab2.py: halaman 'Dashboard Analisis' = kode bab2.py (Bab II laporan) + halaman baru.
#  Jalankan : streamlit run app_ames.py
#  Data     : AmesHousing.csv (satu folder dengan file ini)
#  Library  : pip install -r requirements.txt
#  Catatan  : saat pertama dibuka, 6 model dilatih dan dievaluasi sekali
#             (sekitar 20-60 detik); setelah itu hasilnya disimpan di cache.
# ======================================================================
import os

import matplotlib
import numpy as np
import pandas as pd
import streamlit as st

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.base import clone  # noqa: E402
from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402
from sklearn.linear_model import ElasticNet, Ridge  # noqa: E402
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score  # noqa: E402
from sklearn.model_selection import KFold, cross_validate, train_test_split  # noqa: E402
from sklearn.neighbors import KNeighborsRegressor  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, RobustScaler, StandardScaler  # noqa: E402
from sklearn.svm import SVR  # noqa: E402

st.set_page_config(page_title='Dashboard Ames Housing', page_icon='🏠', layout='wide')
st.markdown(
    '<style>div[data-testid="stMetric"]{background:rgba(128,128,128,0.10);'
    'border:1px solid rgba(128,128,128,0.30);border-radius:14px;padding:14px 18px;}</style>',
    unsafe_allow_html=True,
)

# ----------------------------------------------------------------------
# Konstanta (sama dengan notebook ames_crispdm.ipynb)
# ----------------------------------------------------------------------
DATA_FILE = 'AmesHousing.csv'
TARGET = 'SalePrice'
NUM_SKEWED = ['Lot Area', 'Lot Frontage', 'Mas Vnr Area']
NUM_COLINEAR = ['Gr Liv Area', 'Total Bsmt SF', '1st Flr SF', '2nd Flr SF', 'Garage Area']
CAT_FEATURES = ['MS Zoning', 'Street', 'Central Air']
USED = NUM_SKEWED + NUM_COLINEAR + CAT_FEATURES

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
        ax.set_title(title, fontweight='bold', color='#2F5DA8')


# ----------------------------------------------------------------------
# Data dan pipeline (sesuai notebook)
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


def buat_preprocessor():
    pipe_skew = Pipeline([
        ('impute', SimpleImputer(strategy='median')),
        ('log', FunctionTransformer(np.log1p, feature_names_out='one-to-one')),
        ('scale', RobustScaler()),
    ])
    pipe_col = Pipeline([
        ('impute', SimpleImputer(strategy='median')),
        ('scale', StandardScaler()),
        ('pca', PCA(n_components=0.95, random_state=42)),
    ])
    pipe_cat = Pipeline([
        ('impute', SimpleImputer(strategy='most_frequent')),
        ('ohe', OneHotEncoder(handle_unknown='ignore', sparse_output=False)),
    ])
    return ColumnTransformer([
        ('skew', pipe_skew, NUM_SKEWED),
        ('colinear', pipe_col, NUM_COLINEAR),
        ('cat', pipe_cat, CAT_FEATURES),
    ], remainder='drop')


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


@st.cache_resource(show_spinner='Melatih dan mengevaluasi 6 model (hanya sekali, sekitar 20-60 detik)...')
def eksperimen():
    S = siapkan(muat_data())
    Xtr, Xte, ytr, yte = S['Xtr'], S['Xte'], S['ytr'], S['yte']
    pipes = {n: Pipeline([('prep', buat_preprocessor()), ('model', m)]) for n, m in daftar_model().items()}
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    scoring = {'mae': 'neg_mean_absolute_error', 'rmse': 'neg_root_mean_squared_error', 'r2': 'r2'}
    rows, folds = [], {}
    for nama, pipe in pipes.items():
        cv = cross_validate(pipe, Xtr, ytr, cv=kf, scoring=scoring, n_jobs=1)
        folds[nama] = -cv['test_rmse']
        rows.append({'Model': nama, 'MAE': -cv['test_mae'].mean(), 'RMSE': -cv['test_rmse'].mean(),
                     'RMSE_std': cv['test_rmse'].std(), 'R2': cv['test_r2'].mean()})
    hasil_cv = pd.DataFrame(rows).sort_values('RMSE').reset_index(drop=True)
    best = hasil_cv.loc[0, 'Model']

    eval_model = clone(pipes[best]).fit(Xtr, ytr)
    pred_log = eval_model.predict(Xte)
    uji = {
        'r2': r2_score(yte, pred_log),
        'rmse_log': float(np.sqrt(mean_squared_error(yte, pred_log))),
        'mae_log': mean_absolute_error(yte, pred_log),
        'mae_usd': mean_absolute_error(np.expm1(yte), np.expm1(pred_log)),
        'rmse_usd': float(np.sqrt(mean_squared_error(np.expm1(yte), np.expm1(pred_log)))),
    }
    imp = permutation_importance(eval_model, Xte[USED], yte, n_repeats=5, random_state=42,
                                 scoring='neg_root_mean_squared_error', n_jobs=1)
    imp_df = pd.DataFrame({'Fitur': USED, 'Kenaikan RMSE (log) bila diacak': imp.importances_mean}
                          ).sort_values('Kenaikan RMSE (log) bila diacak', ascending=False)

    prep_fit = buat_preprocessor().fit(Xtr)
    final_model = clone(pipes[best]).fit(S['X'], S['y'])
    return dict(hasil_cv=hasil_cv, folds=folds, best=best, uji=uji, imp=imp_df, y_test=yte,
                pred_log=pred_log, prep_fit=prep_fit, final_model=final_model)


@st.cache_data
def info_pca():
    S = siapkan(muat_data())
    pipe = Pipeline([('impute', SimpleImputer(strategy='median')), ('scale', StandardScaler()),
                     ('pca', PCA(random_state=42))]).fit(S['Xtr'][NUM_COLINEAR])
    p = pipe.named_steps['pca']
    muatan = pd.DataFrame(p.components_, columns=NUM_COLINEAR,
                          index=[f'PC{i + 1}' for i in range(len(p.components_))])
    return p.explained_variance_ratio_, muatan


@st.cache_data
def hitung_vif():
    data = muat_data()[NUM_COLINEAR]
    X = data.fillna(data.median()).values.astype(float)
    X = (X - X.mean(0)) / X.std(0)
    vif = {}
    for i, col in enumerate(data.columns):
        lain = np.delete(X, i, axis=1)
        koef, *_ = np.linalg.lstsq(lain, X[:, i], rcond=None)
        resid = X[:, i] - lain @ koef
        r2_i = 1 - resid.var() / X[:, i].var()
        vif[col] = 1 / (1 - r2_i) if r2_i < 1 else np.inf
    return pd.Series(vif, name='VIF')


def n_komponen(evr, batas):
    return int((np.cumsum(evr) < batas).sum() + 1)


# ======================================================================
# HALAMAN
# ======================================================================
def beranda():
    d = muat_data()
    R = eksperimen()
    evr, _ = info_pca()
    judul('Estimasi Harga Rumah Ames Housing',
          'Implementasi Machine Learning berbasis web dengan Streamlit (pendekatan CRISP-DM)')
    st.markdown(
        'Website ini memaparkan seluruh tahapan proyek **estimasi harga rumah** pada dataset *Ames Housing*: '
        'mulai dari pengenalan data, eksplorasi, preprocessing, reduksi dimensi (PCA), perbandingan enam '
        'algoritma regresi, hingga **prediksi langsung** yang bisa dicoba pengguna.')
    c = st.columns(4)
    c[0].metric('Jumlah rumah', f'{len(d):,}')
    c[1].metric('Rata-rata harga', usd(d[TARGET].mean()))
    c[2].metric('Model terbaik (CV)', R['best'])
    c[3].metric('R² data uji', f"{R['uji']['r2']:.3f}")
    st.divider()
    st.subheader('Alur pengerjaan')
    kartu = [
        ('1. Dataset', f'{len(d):,} baris, {d.shape[1]} kolom, regresi dengan target SalePrice (USD).'),
        ('2. EDA & Preprocessing', 'Menangani data hilang, anomali, skewness, multikolinearitas, dan encoding.'),
        ('3. Reduksi PCA', f'{len(NUM_COLINEAR)} fitur kolinear menjadi {n_komponen(evr, 0.95)} komponen (95% varians).'),
        ('4. Modelling', 'Enam algoritma dibandingkan dengan 5-fold CV, lalu model terbaik dipakai untuk prediksi.'),
    ]
    for kol, (j, t) in zip(st.columns(4), kartu):
        with kol.container(border=True):
            st.markdown(f'**{j}**')
            st.write(t)
    st.divider()
    st.subheader('Anggota Kelompok 7')
    anggota = [('Fajar Ramadhan', '241011400419'), ('Nofal Nurfadilah', '241011402283'),
               ('Syafiq Maulana', '241011401965')]
    for kol, (n, nim) in zip(st.columns(3), anggota):
        with kol.container(border=True):
            st.markdown(f'**{n}**')
            st.caption(f'NIM {nim}')
    st.caption('Program Studi Teknik Informatika, Fakultas Ilmu Komputer, Universitas Pamulang')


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
    judul('Tentang Dataset', 'Sumber: Ames Housing (data penjualan rumah di Ames, Iowa, Amerika Serikat)')
    t1, t2, t3 = st.tabs(['Ringkasan', 'Kamus Kolom', 'Kualitas Data'])

    with t1:
        c = st.columns(4)
        c[0].metric('Baris', f'{len(d):,}')
        c[1].metric('Kolom', d.shape[1])
        c[2].metric('Rata-rata SalePrice', usd(d[TARGET].mean()))
        c[3].metric('Median SalePrice', usd(d[TARGET].median()))
        st.markdown(
            '- **Jenis masalah:** regresi (supervised learning)\n'
            '- **Target:** `SalePrice` (harga jual rumah dalam USD), dimodelkan dalam skala `log1p`\n'
            '- **Tujuan:** menaksir harga rumah secara cepat dan objektif dari dimensi fisik properti\n'
            f'- **Catatan:** distribusi harga menceng ke kanan (skewness {d[TARGET].skew():.2f})')
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
        ax[0].hist(d[TARGET], bins=50, color='#4F86E8')
        gaya(ax[0], f'SalePrice asli (skew {d[TARGET].skew():.2f})')
        ax[1].hist(np.log1p(d[TARGET]), bins=50, color='#E58A8A')
        gaya(ax[1], f'Setelah log1p (skew {np.log1p(d[TARGET]).skew():.2f})')
        fig.tight_layout()
        tampil_fig(fig)

    with t2:
        st.write('Fitur yang dipakai model (11 dari 79 kolom prediktor):')
        st.dataframe(KAMUS, hide_index=True)
        with st.expander('Semua kolom dataset'):
            info = pd.DataFrame({'Tipe': d.dtypes.astype(str), 'Nilai kosong': d.isna().sum()})
            st.dataframe(info)

    with t3:
        kosong = d.isna().sum()
        kosong = kosong[kosong > 0].sort_values(ascending=False)
        c = st.columns(3)
        c[0].metric('Kolom dengan nilai kosong', len(kosong))
        c[1].metric('Total sel kosong', f'{int(kosong.sum()):,}')
        c[2].metric('Baris duplikat', int(d.duplicated().sum()))
        st.write('Nilai kosong pada fitur yang dipakai model (diisi di dalam pipeline, bukan dibuang):')
        fm = kosong[kosong.index.isin(USED)]
        st.dataframe(fm.rename('Jumlah kosong').to_frame() if len(fm) else
                     pd.DataFrame({'Info': ['Tidak ada nilai kosong']}))
        st.write('10 kolom dengan nilai kosong terbanyak (di seluruh dataset):')
        st.bar_chart(kosong.head(10))


def preprocessing():
    d = muat_data()
    S = siapkan(d)
    R = eksperimen()
    judul('Preprocessing', 'Menyiapkan data agar siap dilatih dan bebas dari kebocoran informasi (data leakage).')
    st.caption('Alur: Pembersihan anomali → Pengelompokan fitur → Split → Imputasi → Transformasi/Scaling → One-Hot Encoding')
    st.progress(1.0)

    with st.expander('1. Pembersihan anomali', expanded=True):
        c = st.columns(3)
        c[0].metric('Baris awal', f'{len(d):,}')
        c[1].metric('Anomali dibuang', len(S['anomali']))
        c[2].metric('Data bersih', f"{len(S['bersih']):,}")
        st.write('Anomali: rumah dengan `Gr Liv Area` > 4000 sqft tetapi `SalePrice` < $300.000 '
                 '(terlalu luas untuk harga sekecil itu, sehingga akan membiaskan model).')
        st.dataframe(S['anomali'][['Order', 'Neighborhood', 'Gr Liv Area', 'Overall Qual', 'Sale Condition', TARGET]],
                     hide_index=True)

    with st.expander('2. Pengelompokan fitur dan perlakuannya'):
        st.dataframe(pd.DataFrame([
            ('Numerik skewed', ', '.join(NUM_SKEWED), 'Imputasi median → log1p → RobustScaler'),
            ('Numerik kolinear', ', '.join(NUM_COLINEAR), 'Imputasi median → StandardScaler → PCA (95% varians)'),
            ('Kategorikal', ', '.join(CAT_FEATURES), 'Imputasi modus → One-Hot Encoding'),
        ], columns=['Kelompok', 'Fitur', 'Perlakuan']), hide_index=True)
        sk = pd.DataFrame({
            'Skewness asli': [d[f].dropna().skew() for f in NUM_SKEWED],
            'Skewness setelah log1p': [np.log1p(d[f].dropna()).skew() for f in NUM_SKEWED],
        }, index=NUM_SKEWED).round(2)
        st.write('Skewness fitur numerik skewed sebelum dan sesudah log1p:')
        st.dataframe(sk)

    with st.expander('3. Train-test split (cegah data leakage)'):
        c = st.columns(3)
        c[0].metric('Data latih (80%)', f"{len(S['Xtr']):,}")
        c[1].metric('Data uji (20%)', f"{len(S['Xte']):,}")
        c[2].metric('random_state', 42)
        st.write('Split dilakukan **sebelum** imputasi, scaling, PCA, dan encoding. Semua langkah tersebut '
                 'hanya di-*fit* pada data latih, sehingga informasi dari data uji tidak bocor ke model.')

    with st.expander('4. Pipeline preprocessing'):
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

    with st.expander('5. Hasil transformasi (matriks fitur bersih)'):
        prep = R['prep_fit']
        Xt = prep.transform(S['Xte'])
        nama = [n.split('__', 1)[-1] for n in prep.get_feature_names_out()]
        c = st.columns(3)
        c[0].metric('Fitur sebelum', len(USED))
        c[1].metric('Fitur sesudah', Xt.shape[1])
        c[2].metric('Nilai kosong tersisa', int(np.isnan(Xt).sum()))
        st.dataframe(pd.DataFrame(Xt[:5], columns=nama).round(3))
        st.success(f'Matriks preprocessing valid: {Xt.shape[1]} fitur, tanpa NaN.')


def pca_page():
    evr, muatan = info_pca()
    vif = hitung_vif()
    judul('Reduksi Dimensi dengan PCA',
          'PCA hanya diterapkan pada fitur numerik yang saling berkorelasi tinggi (kolinear), dan hanya di-fit pada data latih.')
    n90, n95 = n_komponen(evr, 0.90), n_komponen(evr, 0.95)
    c = st.columns(4)
    c[0].metric('Fitur kolinear sebelum PCA', len(NUM_COLINEAR))
    c[1].metric('Komponen untuk 90% varians', n90, f'-{(1 - n90 / len(NUM_COLINEAR)) * 100:.0f}% dimensi')
    c[2].metric('Komponen untuk 95% varians', n95, f'-{(1 - n95 / len(NUM_COLINEAR)) * 100:.0f}% dimensi')
    c[3].metric('Varians PC1 + PC2', f'{evr[:2].sum() * 100:.1f}%')

    t1, t2, t3, t4 = st.tabs(['Scree Plot', 'Multikolinearitas (VIF)', 'Interpretasi Komponen', 'Kesimpulan PCA'])
    with t1:
        k = st.slider('Pilih jumlah komponen', 1, len(evr), n95, key='pca_k')
        kum = np.cumsum(evr)
        a, b = st.columns(2)
        a.metric('Varians yang dipertahankan', f'{kum[k - 1] * 100:.1f}%')
        b.metric('Pengurangan dimensi', f'{(1 - k / len(evr)) * 100:.0f}%')
        fig, ax = plt.subplots(figsize=(8, 3.6))
        x = np.arange(1, len(evr) + 1)
        ax.bar(x, evr, color='#A9C4F5', label='Varians individual')
        ax.step(x, kum, where='mid', color='#2F5DA8', lw=2, label='Kumulatif')
        ax.axhline(0.90, color='#8899AA', ls='--', lw=1)
        ax.axhline(0.95, color='#8899AA', ls=':', lw=1)
        ax.scatter([k], [kum[k - 1]], color='#E58A8A', zorder=5, s=60)
        ax.set_xticks(x)
        ax.set_xlabel('Komponen utama')
        ax.set_ylabel('Explained variance ratio')
        ax.legend(loc='center right')
        gaya(ax, 'Scree plot')
        tampil_fig(fig)
    with t2:
        st.write('**Variance Inflation Factor** mengukur seberapa besar sebuah fitur dapat diprediksi oleh fitur lain. '
                 'VIF > 10 menandakan multikolinearitas tinggi.')
        tabel = vif.round(2).to_frame()
        tabel['Status'] = np.where(tabel['VIF'] > 10, 'Tinggi (> 10)', 'Wajar')
        st.dataframe(tabel)
        st.bar_chart(vif)
        tinggi = ', '.join(vif[vif > 10].index)
        st.warning(f'Fitur dengan VIF > 10: {tinggi}. Karena `Gr Liv Area` kurang lebih sama dengan '
                   '`1st Flr SF` + `2nd Flr SF`, fitur-fitur ini membawa informasi yang berulang.')
    with t3:
        st.write('Bobot (loading) tiap fitur pada komponen utama. Warna biru/merah menunjukkan arah dan kekuatan kontribusi.')
        st.dataframe(muatan.iloc[:4].style.background_gradient(cmap='RdBu_r', vmin=-1, vmax=1, axis=None).format('{:.2f}'))
        st.caption(f'PC1 menjelaskan {evr[0] * 100:.1f}% varians dan didominasi fitur ukuran bangunan; '
                   f'PC2 menjelaskan {evr[1] * 100:.1f}%.')
    with t4:
        st.markdown(
            f'- PCA memadatkan **{len(NUM_COLINEAR)} fitur kolinear menjadi {n95} komponen** '
            f'(95% varians) atau {n90} komponen (90% varians).\n'
            '- Reduksinya tergolong kecil karena hanya 5 fitur yang dimampatkan, bukan seluruh fitur.\n'
            '- Manfaat utamanya adalah menghilangkan redundansi (VIF tinggi), bukan menghemat dimensi secara drastis.\n'
            '- Konsekuensi: komponen sulit ditafsirkan satu per satu dibanding fitur aslinya.')


def modelling():
    R = eksperimen()
    h, uji = R['hasil_cv'], R['uji']
    judul('Modelling & Evaluasi', 'Enam algoritma regresi dibandingkan dengan 5-fold cross-validation pada data latih.')
    with st.expander('Enam algoritma yang dipakai'):
        st.dataframe(pd.DataFrame(MODEL_INFO, columns=['Model', 'Keluarga', 'Hyperparameter']), hide_index=True)
    st.success(f"Model terbaik berdasarkan RMSE CV terendah: **{R['best']}** "
               f"(RMSE log {h.loc[0, 'RMSE']:.4f}, R² CV {h.loc[0, 'R2']:.3f}).")
    t1, t2, t3, t4 = st.tabs(['Perbandingan', 'Hasil Data Uji', 'Fitur Penting', 'Cross-validation'])
    with t1:
        tabel = h.rename(columns={'RMSE_std': 'RMSE std'})
        st.dataframe(tabel.style.highlight_min(subset=['MAE', 'RMSE'], color='#cfe0fb')
                     .highlight_max(subset=['R2'], color='#cfe0fb').format({c: '{:.4f}' for c in tabel.columns if c != 'Model'}),
                     hide_index=True)
        fig, ax = plt.subplots(figsize=(8, 3.4))
        ax.barh(h['Model'][::-1], h['RMSE'][::-1], xerr=h['RMSE_std'][::-1], color='#4F86E8')
        ax.set_xlabel('RMSE (skala log) - 5-fold CV, makin kecil makin baik')
        gaya(ax, 'Perbandingan 6 model')
        tampil_fig(fig)
        st.caption('MAE dan RMSE dihitung pada skala log1p. Selisih antarmodel kecil, sehingga perbandingan '
                   'sebaiknya dibaca bersama simpangan baku (garis error pada grafik).')
    with t2:
        c = st.columns(4)
        c[0].metric('R²', f"{uji['r2']:.4f}")
        c[1].metric('MAE (USD)', usd(uji['mae_usd']))
        c[2].metric('RMSE (USD)', usd(uji['rmse_usd']))
        c[3].metric('RMSE (log)', f"{uji['rmse_log']:.4f}")
        aktual, prediksi = np.expm1(R['y_test']), np.expm1(R['pred_log'])
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        ax[0].scatter(aktual, prediksi, alpha=0.5, s=12, color='#4F86E8')
        lim = [aktual.min(), aktual.max()]
        ax[0].plot(lim, lim, 'r--')
        ax[0].set_xlabel('Harga aktual (USD)')
        ax[0].set_ylabel('Harga prediksi (USD)')
        gaya(ax[0], f"Aktual vs prediksi - {R['best']}")
        ax[1].hist(prediksi - aktual, bins=40, color='#E58A8A')
        ax[1].set_xlabel('Galat prediksi (USD)')
        gaya(ax[1], 'Sebaran galat')
        fig.tight_layout()
        tampil_fig(fig)
        st.caption('Evaluasi akhir hanya dilakukan sekali pada data uji (20%) untuk model terpilih.')
    with t3:
        imp = R['imp']
        kol = imp.columns[1]
        fig, ax = plt.subplots(figsize=(8, 3.8))
        ax.barh(imp['Fitur'][::-1], imp[kol][::-1], color='#4F86E8')
        ax.set_xlabel('Kenaikan RMSE (log) saat fitur diacak')
        gaya(ax, 'Pentingnya fitur (permutation importance, data uji)')
        tampil_fig(fig)
        st.caption('Semakin besar kenaikan galat saat sebuah fitur diacak, semakin penting fitur itu bagi model.')
    with t4:
        tabel = pd.DataFrame(R['folds'], index=[f'Fold {i + 1}' for i in range(5)]).T
        tabel['Rata-rata'] = tabel.mean(axis=1)
        tabel['Std'] = tabel.iloc[:, :5].std(axis=1)
        st.write('RMSE (skala log) per fold:')
        st.dataframe(tabel.loc[h['Model']].round(4))


def prediksi_satu():
    d = muat_data()
    R = eksperimen()
    judul('Prediksi Harga Satu Rumah', 'Isi spesifikasi rumah, lalu lihat estimasi harga otomatis.')
    contoh = {'Lot Area': 11622, 'Lot Frontage': 80.0, 'Mas Vnr Area': 0.0, 'Gr Liv Area': 1040,
              'Total Bsmt SF': 1040.0, '1st Flr SF': 1040, '2nd Flr SF': 0, 'Garage Area': 400.0,
              'MS Zoning': 'RH', 'Street': 'Pave', 'Central Air': 'Y'}
    profil = st.selectbox('Profil awal', ['Rumah contoh (dari notebook)', 'Rumah median dataset', 'Ambil dari dataset'],
                          key='ps_profil')
    awal = dict(contoh)
    if profil == 'Rumah median dataset':
        for f in NUM_SKEWED + NUM_COLINEAR:
            awal[f] = float(d[f].median())
        for f in CAT_FEATURES:
            awal[f] = d[f].mode()[0]
    elif profil == 'Ambil dari dataset':
        order = st.number_input('Nomor Order rumah', int(d['Order'].min()), int(d['Order'].max()), 1, key='ps_order')
        baris = d[d['Order'] == order].iloc[0]
        for f in NUM_SKEWED + NUM_COLINEAR:
            awal[f] = float(baris[f]) if pd.notna(baris[f]) else float(d[f].median())
        for f in CAT_FEATURES:
            awal[f] = baris[f]
        st.caption(f"Harga jual sebenarnya rumah ini: {usd(baris[TARGET])}")
    kp = f'ps_{profil}_{awal["Gr Liv Area"]}'

    with st.form('form_prediksi'):
        c1, c2, c3 = st.columns(3)
        lot = c1.number_input('Lot Area (sqft)', 1000, 220000, int(awal['Lot Area']), key=kp + 'lot')
        front = c2.number_input('Lot Frontage (feet)', 0.0, 400.0, float(awal['Lot Frontage']), key=kp + 'fr')
        mas = c3.number_input('Mas Vnr Area (sqft)', 0.0, 1700.0, float(awal['Mas Vnr Area']), key=kp + 'mas')
        gr = c1.number_input('Gr Liv Area (sqft)', 300, 6000, int(awal['Gr Liv Area']), key=kp + 'gr')
        f1 = c2.number_input('1st Flr SF (sqft)', 300, 5200, int(awal['1st Flr SF']), key=kp + 'f1')
        f2 = c3.number_input('2nd Flr SF (sqft)', 0, 2200, int(awal['2nd Flr SF']), key=kp + 'f2')
        bs = c1.number_input('Total Bsmt SF (sqft)', 0.0, 6300.0, float(awal['Total Bsmt SF']), key=kp + 'bs')
        ga = c2.number_input('Garage Area (sqft)', 0.0, 1500.0, float(awal['Garage Area']), key=kp + 'ga')
        zon_opsi = sorted(d['MS Zoning'].unique())
        zon = c3.selectbox('MS Zoning', zon_opsi, index=zon_opsi.index(awal['MS Zoning']), key=kp + 'zon')
        st_opsi = sorted(d['Street'].unique())
        jalan = c1.selectbox('Street', st_opsi, index=st_opsi.index(awal['Street']), key=kp + 'st')
        ac_opsi = sorted(d['Central Air'].unique())
        ac = c2.selectbox('Central Air', ac_opsi, index=ac_opsi.index(awal['Central Air']), key=kp + 'ac')
        kirim = st.form_submit_button('Estimasi Harga', type='primary')

    if not kirim:
        st.info('Isi atau ubah nilai di atas, lalu tekan **Estimasi Harga**.')
        st.stop()
    if abs(gr - (f1 + f2)) > 300:
        st.warning('Gr Liv Area biasanya mendekati 1st Flr SF + 2nd Flr SF. Periksa kembali isian Anda.')
    baru = pd.DataFrame([{'Lot Area': lot, 'Lot Frontage': front, 'Mas Vnr Area': mas, 'Gr Liv Area': gr,
                          'Total Bsmt SF': bs, '1st Flr SF': f1, '2nd Flr SF': f2, 'Garage Area': ga,
                          'MS Zoning': zon, 'Street': jalan, 'Central Air': ac}])[USED]
    harga = float(np.expm1(R['final_model'].predict(baru))[0])
    mae = R['uji']['mae_usd']
    persen = float((d[TARGET] < harga).mean() * 100)
    c = st.columns(3)
    c[0].metric('Estimasi harga', usd(harga), f'{harga - d[TARGET].median():,.0f} vs median dataset')
    c[1].metric('Kisaran (± MAE data uji)', f'{usd(max(harga - mae, 0))} - {usd(harga + mae)}')
    c[2].metric('Posisi harga', f'Persentil ke-{persen:.0f}')
    st.progress(min(persen / 100, 1.0), text=f'Lebih mahal dari {persen:.0f}% rumah di dataset')
    st.caption(f"Model: {R['best']} yang dilatih ulang pada seluruh data bersih. "
               'Estimasi ini bukan penilaian (appraisal) resmi.')


KOLOM_WAJIB_TEKS = ', '.join(USED)


def prediksi_massal():
    d = muat_data()
    R = eksperimen()
    judul('Prediksi Massal (CSV)', 'Unggah file CSV berisi banyak rumah, lalu unduh hasil prediksinya.')
    with st.expander('Kolom yang dibutuhkan'):
        st.write(f'File harus memiliki kolom berikut (nama persis sama): {KOLOM_WAJIB_TEKS}.')
        st.write('File `AmesHousing.csv` asli juga bisa dipakai karena sudah memuat semua kolom tersebut.')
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
    hasil['Prediksi SalePrice (USD)'] = np.expm1(R['final_model'].predict(data[USED])).round(0)
    p = hasil['Prediksi SalePrice (USD)']
    c = st.columns(4)
    c[0].metric('Jumlah rumah', f'{len(hasil):,}')
    c[1].metric('Rata-rata prediksi', usd(p.mean()))
    c[2].metric('Termurah', usd(p.min()))
    c[3].metric('Termahal', usd(p.max()))
    if TARGET in hasil.columns:
        st.metric('MAE terhadap harga asli', usd(mean_absolute_error(hasil[TARGET], p)))
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.hist(p, bins=30, color='#4F86E8')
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
    evr, _ = info_pca()
    h, uji, imp = R['hasil_cv'], R['uji'], R['imp']
    vif = hitung_vif()
    judul('Kesimpulan & Saran', 'Ringkasan hasil dan rekomendasi pengembangan.')
    top3 = ', '.join(f'`{f}`' for f in imp['Fitur'].head(3))
    persen_mae = uji['mae_usd'] / d[TARGET].mean() * 100
    st.subheader('Kesimpulan')
    st.markdown(
        f"1. **Model terbaik** berdasarkan RMSE CV adalah **{R['best']}** (RMSE log {h.loc[0, 'RMSE']:.4f}, "
        f"R² CV {h.loc[0, 'R2']:.3f}). Selisihnya dengan model lain kecil.\n"
        f"2. Pada data uji, model menjelaskan **{uji['r2'] * 100:.1f}%** variasi harga (R² {uji['r2']:.3f}) "
        f"dengan MAE {usd(uji['mae_usd'])} (sekitar {persen_mae:.0f}% dari harga rata-rata) dan RMSE {usd(uji['rmse_usd'])}.\n"
        f"3. Fitur paling berpengaruh: {top3}.\n"
        f"4. Anomali ({len(S['anomali'])} baris) dibuang, dan target di-log1p (skewness {d[TARGET].skew():.2f} → "
        f"{np.log1p(d[TARGET]).skew():.2f}).\n"
        f"5. PCA memadatkan {len(NUM_COLINEAR)} fitur kolinear (VIF tertinggi {vif.max():.0f}) menjadi "
        f"{n_komponen(evr, 0.95)} komponen dengan 95% varians.")
    st.subheader('Perbandingan ringkas enam model (5-fold CV)')
    st.dataframe(h[['Model', 'MAE', 'RMSE', 'R2']].round(4), hide_index=True)
    st.subheader('Saran')
    kor_q = d['Overall Qual'].corr(d[TARGET])
    st.markdown(
        f"- **Tambahkan fitur kualitas dan lokasi.** `Overall Qual` berkorelasi {kor_q:.2f} dengan harga dan "
        '`Neighborhood` membedakan harga antar-wilayah, tetapi keduanya belum dipakai pada model ini. '
        'Menambahkannya berpotensi menurunkan galat.\n'
        '- **Tuning hyperparameter** (misalnya GridSearch/RandomizedSearch) pada model terbaik, karena selisih antarmodel masih kecil.\n'
        '- **Pantau rumah di luar rentang data latih** (sangat luas atau sangat mahal), karena galat cenderung membesar di sana.\n'
        '- **Bungkus model sebagai REST API** (misalnya FastAPI) agar bisa dipakai aplikasi lain.')
    st.subheader('Keterbatasan')
    st.markdown(
        f"- Data hanya dari satu kota (Ames, Iowa) pada periode {int(d['Yr Sold'].min())}-{int(d['Yr Sold'].max())}, "
        'sehingga belum tentu berlaku untuk wilayah atau waktu lain.\n'
        '- Model hanya memakai 11 fitur dan memprediksi **kemungkinan harga**, bukan penilaian resmi.\n'
        '- Hasil dapat sedikit berbeda jika versi library atau random state berubah.')


# ----------------------------------------------------------------------
# NAVIGASI
# ----------------------------------------------------------------------
if not os.path.exists(DATA_FILE):
    st.title('Estimasi Harga Rumah Ames Housing')
    st.error(f'Berkas {DATA_FILE} tidak ditemukan. Letakkan di folder yang sama dengan app_ames.py, lalu muat ulang.')
    st.stop()

halaman = st.navigation({
    'Pengantar': [
        st.Page(beranda, title='Beranda', icon=':material/home:', default=True),
        st.Page(dashboard, title='Dashboard Analisis', icon=':material/dashboard:'),
        st.Page(tentang_dataset, title='Tentang Dataset', icon=':material/database:'),
    ],
    'Pengolahan & Model': [
        st.Page(preprocessing, title='Preprocessing', icon=':material/tune:'),
        st.Page(pca_page, title='Reduksi Dimensi (PCA)', icon=':material/scatter_plot:'),
        st.Page(modelling, title='Modelling & Evaluasi', icon=':material/model_training:'),
    ],
    'Penerapan': [
        st.Page(prediksi_satu, title='Prediksi Satu Rumah', icon=':material/home_work:'),
        st.Page(prediksi_massal, title='Prediksi Massal (CSV)', icon=':material/upload_file:'),
        st.Page(kesimpulan, title='Kesimpulan & Saran', icon=':material/task_alt:'),
    ],
})
halaman.run()
st.sidebar.divider()
st.sidebar.caption('Tugas Machine Learning - Kelompok 7  \nInformatika, Universitas Pamulang')