import streamlit as st
import pandas as pd

# Menampilkan judul web
st.title('Aplikasi Data Mining: Ames Housing')
st.write('Kelompok:')
st.write('Fajar Ramadhan (241011400419)')
st.write('Nofal Nurfadilah (241011402283)')
st.write('Syafiq Maulana (241011401965)')
st.caption('Implementasi Dataset AmesHousing.csv pada Framework Streamlit')

df = pd.read_csv('AmesHousing.csv')
st.write('Jumlah baris:', df.shape[0], '| Jumlah kolom:', df.shape[1])
st.dataframe(df.head())
