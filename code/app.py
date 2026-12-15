from pathlib import Path
import io
import base64
import html
import hashlib
from time import perf_counter
import zipfile

import numpy as np
import pandas as pd
from PIL import Image, ImageOps, UnidentifiedImageError
import streamlit as st
from demo import SCENARIO_LABELS, search

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / 'data/Mendeley_Batik_Dataset.zip'
RESULTS = ROOT / 'results'
INDEX = RESULTS / 'features/feature_index.npz'
MOTIFS = ['Kawung', 'Megamendung', 'Parang', 'Sekarjagad', 'Truntum']
DIMS = dict(zip(SCENARIO_LABELS, [512, 512, 512, 512, 768, 2276, 2532]))
DESC = {'Kawung':'Susunan elips berulang', 'Megamendung':'Ornamen menyerupai awan', 'Parang':'Pola diagonal berulang', 'Sekarjagad':'Ragam corak dalam bidang', 'Truntum':'Ornamen kecil berulang'}
METRICS = {'mAP':'mAP', 'Precision@5':'precision_at_5', 'Recall@5':'recall_at_5'}

st.set_page_config(page_title='Batik Atlas | P12', page_icon='🟫', layout='wide')
st.markdown((ROOT/'code/style.css').read_text(encoding='utf-8'), unsafe_allow_html=True)
if not DATASET.is_file() or not INDEX.is_file():
    st.error('Dataset atau indeks P12 tidak ditemukan. Ekstrak ZIP lengkap tanpa memindahkan folder data dan results.')
    st.stop()

@st.cache_resource
def load_index():
    with np.load(INDEX, allow_pickle=False) as f:
        return {k:f[k] for k in f.files}

@st.cache_data(show_spinner=False)
def table(name):
    return pd.read_csv(RESULTS/name)

@st.cache_data(show_spinner=False, max_entries=320)
def image_bytes(path):
    with zipfile.ZipFile(DATASET) as z:
        return z.read(path)


def decode(data):
    with Image.open(io.BytesIO(data)) as im:
        if im.width * im.height > 25_000_000:
            raise ValueError('Resolusi gambar terlalu besar (maksimal 25 megapiksel).')
        im.load()
        return im.copy()


def dataset_image(path):
    return decode(image_bytes(str(path)))


def view_image(im):
    return ImageOps.exif_transpose(im).convert('RGB')


def pct(x, decimals=2):
    return f'{x*100:.{decimals}f}%'


def scenario_name(s):
    return f'{s} · {SCENARIO_LABELS[s]}'


def section(text):
    st.markdown(f'<div class="section-label">{text}</div>', unsafe_allow_html=True)

index = load_index()
paths = index['relative_paths']; labels = index['labels']; splits = index['splits']
query = np.flatnonzero(splits == 'query'); gallery = np.flatnonzero(splits == 'gallery')
summary = table('summary_7_scenarios.csv')

@st.cache_data(show_spinner=False, max_entries=280)
def thumb_uri(path, side=450):
    return pil_uri(dataset_image(str(path)), side)


def pil_uri(image, side=450):
    image = view_image(image)
    image.thumbnail((side, side), Image.Resampling.LANCZOS)
    output = io.BytesIO()
    image.save(output, format='JPEG', quality=79, optimize=True)
    return 'data:image/jpeg;base64,' + base64.b64encode(output.getvalue()).decode('ascii')


def esc(text):
    return html.escape(str(text), quote=True)


def showcase_header(kicker, heading, subtitle):
    st.markdown(
        f'<section class="editorial-intro"><span>{esc(kicker)}</span><h1>{esc(heading)}</h1>'
        f'<p>{esc(subtitle)}</p></section>', unsafe_allow_html=True,
    )


def render_results(matches, known_label):
    cards = []
    for rank, (path, label, distance) in enumerate(matches, 1):
        relevant = known_label is not None and label == known_label
        state = 'matched' if relevant else ('missed' if known_label else 'neutral')
        status = 'LABEL SESUAI' if relevant else ('LABEL BERBEDA' if known_label else 'HASIL RETRIEVAL')
        cards.append(
            f'<article class="art-result"><div class="result-visual">'
            f'<img src="{thumb_uri(path, 600)}" alt="Peringkat {rank}, batik {esc(label)}">'
            f'<span class="result-position">{rank:02d}</span></div>'
            f'<div class="result-detail"><small>RANK / {rank:02d}</small>'
            f'<h3>{esc(label)}</h3><span class="distance">Jarak fitur <b>{distance:.6f}</b></span>'
            f'<span class="match-label {state}">{status}</span></div></article>'
        )
    st.markdown('<div class="art-result-grid">' + ''.join(cards) + '</div>', unsafe_allow_html=True)


def render_bars(rows, field, metric_name):
    values = [(str(row.scenario), float(getattr(row, field))*100) for row in rows.itertuples()]
    scale = max(v for _,v in values) * 1.11
    highest = max(v for _,v in values)
    html_rows = []
    for label, value in values:
        pct_width = value / scale * 100
        active = 'best' if abs(value-highest) < 1e-9 else ''
        html_rows.append(
            f'<div class="analysis-row {active}"><span>{label}</span><div class="analysis-track">'
            f'<div style="width:{pct_width:.2f}%"></div></div><strong>{value:.3f}%</strong></div>'
        )
    st.markdown(
        f'<div class="analysis-panel"><div class="analysis-title"><span>PERFORMANCE OVERVIEW / P12</span>'
        f'<h3>{esc(metric_name)} — tujuh skenario</h3></div>' +
        ''.join(html_rows) + '</div>',
        unsafe_allow_html=True,
    )



st.markdown(
    '<header class="atlas-header"><div class="atlas-id"><span class="atlas-symbol">◈</span>'
    '<div><strong>BATIK ATLAS</strong><small>CONTENT-BASED IMAGE RETRIEVAL</small></div></div>'
    '<div class="atlas-edition"><span class="online-dot"></span> FINAL PROJECT / UMM · 2026</div></header>',
    unsafe_allow_html=True,
)
# Halaman tunggal untuk demo pengujian: hasil eksperimen lengkap tetap di CSV,
# tetapi tidak memenuhi layar utama dengan dashboard ataupun tabel ringkasan.
sample_a = int(gallery[labels[gallery] == 'Kawung'][0])
sample_b = int(gallery[labels[gallery] == 'Parang'][0])
sample_c = int(gallery[labels[gallery] == 'Megamendung'][0])
st.markdown(
    '<div class="testing-hero"><div class="testing-copy">'
    '<div class="testing-overline"><span class="testing-live"></span> IMAGE RETRIEVAL / LIVE TEST</div>'
    '<h1>Pengujian <em>Citra Batik.</em></h1>'
    '<p>Pilih gambar dari dataset atau unggah gambar sendiri. Tentukan skenario, jalankan pencarian, '
    'dan periksa lima hasil terdekat dari 1.886 citra galeri asli.</p>'
    '<div class="testing-facts"><span>05 MOTIF</span><span>07 SKENARIO</span><span>TOP-5 RETRIEVAL</span></div>'
    '</div><div class="testing-photos">'
    f'<img src="{thumb_uri(paths[sample_a], 510)}" alt="Contoh Kawung">'
    f'<img src="{thumb_uri(paths[sample_b], 510)}" alt="Contoh Parang">'
    f'<img src="{thumb_uri(paths[sample_c], 510)}" alt="Contoh Megamendung">'
    '</div></div>', unsafe_allow_html=True,
)
st.markdown(
    '<div class="testing-title"><div><small>01 / MULAI PENGUJIAN</small>'
    '<h2>Pilih gambar dan metode</h2>'
    '<p>Seluruh pencarian dijalankan menggunakan indeks fitur dan metode penelitian P12.</p></div>'
    '<span class="testing-index">READY TO SEARCH</span></div>',
    unsafe_allow_html=True,
)
left, right = st.columns([1.05, .95], gap='large')
im = None
known_path = None
known_label = None
source_id = None
with left:
    with st.container(border=True, key='query_panel'):
        st.markdown('<div class="panel-heading"><span>01 / INPUT IMAGE</span><h3>Pilih gambar kueri</h3><p>Gambar yang ingin ditemukan kemiripannya.</p></div>', unsafe_allow_html=True)
        source = st.radio('Sumber gambar', ['Contoh dataset', 'Unggah gambar'], horizontal=True)
        if source == 'Contoh dataset':
            motif = st.selectbox('Motif contoh', MOTIFS)
            choices = query[labels[query] == motif].tolist()
            selected = st.selectbox('Gambar kueri', choices,
                                    format_func=lambda x: Path(str(paths[x])).name,
                                    key='sample_' + motif)
            known_path = str(paths[selected])
            known_label = str(labels[selected])
            source_id = known_path
            im = dataset_image(known_path)
        else:
            upload = st.file_uploader('Unggah JPG, PNG, WEBP atau BMP (maks. 15 MB)',
                                      type=['jpg','jpeg','png','webp','bmp'])
            if upload is not None:
                try:
                    data = upload.getvalue()
                    im = decode(data)
                    source_id = hashlib.sha256(data).hexdigest()
                except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as err:
                    st.error(f'Gambar tidak dapat dibaca: {err}')
        if im is not None:
            st.markdown(
                f'<div class="input-preview"><img src="{pil_uri(im, 660)}" alt="Gambar kueri">'
                f'<div><span>QUERY / READY</span><strong>{esc(known_label or "Foto pengguna")}</strong>'
                '<small>Siap diproses sebagai fitur visual</small></div></div>',
                unsafe_allow_html=True,
            )
with right:
    with st.container(border=True, key='method_panel'):
        st.markdown('<div class="panel-heading"><span>02 / SEARCH SETTINGS</span><h3>Atur metode pencarian</h3><p>Fitur dan jarak yang digunakan untuk ranking.</p></div>', unsafe_allow_html=True)
        s = st.selectbox('Skenario utama', list(SCENARIO_LABELS), index=6,
                         format_func=scenario_name)
        compare = st.checkbox('Bandingkan dengan metode lain')
        other = st.selectbox('Skenario pembanding',
                             [x for x in SCENARIO_LABELS if x != s],
                             format_func=scenario_name) if compare else None
        st.markdown(
            f'<div class="settings-stats"><div><small>FITUR</small><strong>{esc(SCENARIO_LABELS[s])}</strong></div>'
            f'<div><small>DIMENSI</small><strong>{DIMS[s]:,}</strong></div></div>',
            unsafe_allow_html=True,
        )
        st.caption('S1–S4: fitur warna. S5–S7: fusi fitur dengan bobot sama. Urutan ranking berdasarkan jarak terkecil.')
        clicked = st.button('Cari 5 gambar terdekat  →', type='primary',
                            use_container_width=True, disabled=im is None)
signature = (source_id, s, other)
if clicked and im is not None:
    output = []
    try:
        with st.spinner('Menghitung fitur dan mengurutkan 1.886 citra galeri…'):
            for method in [s] + ([other] if other else []):
                t = perf_counter()
                matches = search(im, index, method)
                elapsed = (perf_counter() - t)*1000
                output.append((method, matches, elapsed))
        st.session_state['retrieval'] = (signature, output)
    except Exception as err:
        st.session_state.pop('retrieval', None)
        st.error(f'Pencarian gagal: {err}')
cached = st.session_state.get('retrieval')
if cached and cached[0] == signature and im is not None:
    st.markdown(
        '<div class="editorial-section result-section"><small>VISUAL MATCHES / LIVE RETRIEVAL</small>'
        '<h2>Lima hasil terdekat.</h2><p>Seluruh hasil berasal dari proses ranking sebenarnya, '
        'bukan contoh gambar yang dipilih secara manual.</p></div>', unsafe_allow_html=True,
    )
    per_query = table('per_query.csv') if known_path else None
    for method, matches, elapsed in cached[1]:
        st.markdown(
            f'<div class="result-summary"><div><small>ACTIVE SCENARIO</small>'
            f'<strong>{esc(scenario_name(method))}</strong></div>'
            f'<div><small>GALLERY SEARCHED</small><b>1.886 IMAGES</b></div>'
            f'<div><small>SEARCH TIME</small><b>{elapsed:.1f} ms</b></div></div>',
            unsafe_allow_html=True,
        )
        render_results(matches, known_label)
        if known_label:
            hits = sum(label == known_label for _, label, _ in matches)
            R = int(np.sum(labels[gallery] == known_label))
            recorded = per_query[(per_query.scenario == method) &
                                 (per_query.query_path == known_path)]
            x,y,z = st.columns(3)
            x.metric('Precision@5 · kueri', pct(hits/5))
            y.metric('Recall@5 · kueri', pct(hits/R,3))
            if not recorded.empty:
                z.metric('AP · ranking lengkap', pct(recorded.iloc[0].average_precision))
            st.caption(f'{hits}/5 label hasil sesuai dengan {known_label}. '
                       f'AP diambil dari ranking lengkap pada arsip eksperimen P12.')
        else:
            st.info('Label unggahan baru tidak diketahui. Precision, Recall, dan AP tidak dihitung; label hasil bukan prediksi motif gambar kueri.')
        export = pd.DataFrame([{'rank':i, 'path':p, 'label':l, 'distance':d}
                               for i, (p,l,d) in enumerate(matches,1)])
        st.download_button(f'Unduh ranking {method}', export.to_csv(index=False).encode('utf-8'),
                           'ranking_'+method+'.csv', 'text/csv', key='dl_'+method)
        st.divider()
    if other:
        st.caption('Nilai jarak antarskenario tidak setara secara langsung karena ruang fitur berbeda.')
elif im is not None:
    st.markdown('<div class="input-ready">● &nbsp; Gambar siap. Klik tombol pencarian untuk menghasilkan ranking.</div>', unsafe_allow_html=True)


st.markdown(
    '<footer class="museum-footer"><div><strong>BATIK ATLAS <span>✳</span></strong>'
    '<p>An Indonesian visual heritage research archive.</p></div>'
    '<div><small>ACADEMIC PROJECT</small><p>Temu Kembali Citra<br>Universitas Muhammadiyah Malang</p></div>'
    '<div><small>RESEARCH TEAM</small><p>Tsabita Arni Safitri Azzila<br>Asa Saila Rahma</p></div></footer>',
    unsafe_allow_html=True,
)
st.caption('Dataset: Putra & Zamzami (2025), Mendeley Data v1 · [DOI 10.17632/5hp2dg7n3m.1](https://doi.org/10.17632/5hp2dg7n3m.1) · CC BY 4.0; perhatikan hak gambar pihak ketiga sebelum redistribusi publik.')
