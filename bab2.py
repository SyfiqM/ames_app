# ======================================================================
#  bab2.py  -  BAB II: Implementasi Dasar Streamlit dengan Dataset Ames Housing
#  Jalankan :  streamlit run bab2.py
#  Data     :  AmesHousing.csv (satu folder dengan file ini)
#  Library  :  pip install streamlit pandas numpy
#  Catatan  :  st.scatter_chart() butuh Streamlit versi terbaru (pip install -U streamlit)
# ======================================================================
import pandas as pd
import streamlit as st

st.set_page_config(page_title='Dashboard Ames Housing', layout='wide')

# ---------------------------------------------------------------------
# 2.2 Memuat data (pengganti np.random.randn)
# ---------------------------------------------------------------------
@st.cache_data
def muat_data():
    return pd.read_csv('AmesHousing.csv')


df = muat_data()
   
# ---------------------------------------------------------------------
# 2.1 Elemen teks dan pengaturan judul
# ---------------------------------------------------------------------
st.title('Dashboard Analisis Harga Rumah Ames')
st.header('Eksplorasi Dataset Ames Housing')
st.markdown(
    'Dataset **Ames Housing** berisi data penjualan rumah di kota Ames, Iowa. '
    'Variabel yang dianalisis: :blue[SalePrice] (harga jual), :green[Gr Liv Area] (luas hunian), '
    'dan :orange[Overall Qual] (kualitas bangunan).'
)
st.write("Target *SalePrice* memiliki kemencengan (skewness), sehingga sering ditransformasi menggunakan:")
st.latex(r''' y = \log_{1p}(x) = \log(1 + x) ''')
st.caption('Praktikum Machine Learning - Fajar Ramadhan, Nofal Nurfadilah, Syafiq Maulana')

# ---------------------------------------------------------------------
# 2.4 Input form & 2.5 Sidebar: filter data
# ---------------------------------------------------------------------
st.sidebar.header('Filter Data')

pilihan_nb = ['Semua'] + sorted(df['Neighborhood'].unique())
nb = st.sidebar.selectbox('Neighborhood', pilihan_nb)

th_min, th_max = int(df['Year Built'].min()), int(df['Year Built'].max())
tahun = st.sidebar.slider('Rentang Year Built', th_min, th_max, (th_min, th_max))

hg_min, hg_max = int(df['SalePrice'].min()), int(df['SalePrice'].max())
harga = st.sidebar.slider('Rentang SalePrice (USD)', hg_min, hg_max, (hg_min, hg_max), step=1000)

semua_kolom = st.sidebar.checkbox('Tampilkan semua 82 kolom pada tabel')

# data hasil filter dipakai oleh tabel, metric, dan grafik di bawah
data = df[df['Year Built'].between(*tahun) & df['SalePrice'].between(*harga)]
if nb != 'Semua':
    data = data[data['Neighborhood'] == nb]

if data.empty:
    st.warning('Tidak ada rumah yang cocok dengan filter. Ubah pilihan di sidebar.')
    st.stop()

# ---------------------------------------------------------------------
# 2.2 st.metric di dalam st.columns (2.5 layout)
# ---------------------------------------------------------------------
st.subheader('Ringkasan Data')
m1, m2, m3, m4 = st.columns(4)
m1.metric('Total Baris Data', f'{len(data):,}')
m2.metric('Rata-rata SalePrice', f'${data["SalePrice"].mean():,.0f}',
          f'{data["SalePrice"].mean() - df["SalePrice"].mean():,.0f} vs seluruh data')
m3.metric('Rata-rata Gr Liv Area', f'{data["Gr Liv Area"].mean():,.0f} sqft')
m4.metric('Rata-rata Overall Qual', f'{data["Overall Qual"].mean():.1f}')

# ---------------------------------------------------------------------
# 2.2 st.dataframe: tabel interaktif
# ---------------------------------------------------------------------
st.subheader('Tabel Data')
kolom_utama = ['Neighborhood', 'Year Built', 'Overall Qual', 'Gr Liv Area', 'Lot Area', 'SalePrice']
st.dataframe(data if semua_kolom else data[kolom_utama])

# ---------------------------------------------------------------------
# 2.3 Visualisasi + 2.5 st.columns (grafik berjajar)
# ---------------------------------------------------------------------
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