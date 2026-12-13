from pathlib import Path
import numpy as np
from PIL import Image
import streamlit as st
from demo import SCENARIO_LABELS, read_image, search

ROOT=Path(__file__).resolve().parent.parent
DATASET=ROOT/'data/Mendeley_Batik_Dataset.zip'
INDEX=ROOT/'results/features/feature_index.npz'
st.set_page_config(page_title='Temu Kembali Batik',layout='wide')
st.title('Temu Kembali Citra Batik')
st.write('Cari lima citra galeri berdasarkan kemiripan warna, tekstur, dan gradien.')
if not INDEX.exists():st.error('Jalankan code/run terlebih dahulu untuk membuat indeks.');st.stop()
@st.cache_resource
def load_index():
    with np.load(INDEX,allow_pickle=False) as file:return {k:file[k] for k in file.files}
index=load_index()
scenario=st.selectbox('Skenario',list(SCENARIO_LABELS),index=6,format_func=lambda x:f'{x} — {SCENARIO_LABELS[x]}')
file=st.file_uploader('Unggah citra kueri',type=['jpg','jpeg','png','webp'])
if file:
    try:im=Image.open(file); im.load()
    except Exception:st.error('Citra tidak valid.');st.stop()
else:
    paths=index['relative_paths'][index['splits']=='query'];path=st.selectbox('Atau gunakan kueri dataset',paths);im=read_image(DATASET,str(path))
st.image(im,width=200,caption='Citra kueri')
for i,(col,(path,label,d)) in enumerate(zip(st.columns(5),search(im,index,scenario)),1):
    col.image(read_image(DATASET,path),use_container_width=True);col.caption(f'{i}. {label} · jarak {d:.6f}')
st.caption('Label hasil adalah metadata galeri, bukan prediksi kelas. Jarak tidak menyatakan probabilitas.')
