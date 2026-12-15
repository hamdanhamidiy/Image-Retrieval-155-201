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
page = st.radio('Navigasi', ['Pencarian', 'Evaluasi', 'Koleksi', 'Metode'],
                horizontal=True, label_visibility='collapsed', key='page')

if page == 'Pencarian':
    best = summary.loc[summary.mAP.idxmax()]
    best_map = float(best.mAP) * 100
    best_p5 = float(best.precision_at_5) * 100
    gain = float(best.delta_mAP_vs_S1) * 100
    cover_motif = 'Kawung'
    cover_id = gallery[labels[gallery] == cover_motif][0]
    cover_uri = thumb_uri(paths[cover_id], 650)
    motifa = gallery[labels[gallery] == 'Parang'][0]
    motifb = gallery[labels[gallery] == 'Megamendung'][0]
    thumbnail_a = thumb_uri(paths[motifa], 510)
    thumbnail_b = thumb_uri(paths[motifb], 510)
    st.markdown(
        '<div class="dashboard-topline"><span class="dashboard-breadcrumb">HOME / DASHBOARD / BATIK RETRIEVAL</span>'
        '<span class="dashboard-status"><i></i> INDEKS PENELITIAN SIAP</span></div>'
        '<div class="dash-overview">'
        '<div class="dash-greeting"><div class="dash-kicker"><b>D</b>ashboard</div>'
        '<h1>Selamat datang<br>di Batik Atlas.</h1>'
        '<p>Laboratorium temu kembali citra batik Indonesia. '
        'Eksplorasi motif, bandingkan skenario, dan pelajari hasilnya dalam satu dashboard.</p>'
        '<span class="dash-greeting-bottom"><b>INFORMATIKA UMM</b> / FINAL PROJECT 2026</span></div>'
        '<div class="dash-hero-kpi"><div class="dash-kpi-top"><span>▥</span>'
        '<div><small>BEST RETRIEVAL PERFORMANCE</small><strong>Performa Pencarian</strong></div></div>'
        f'<div class="dash-main-number">{best_map:.2f}<span>%</span></div>'
        f'<div class="dash-kpi-under">mAP TERBAIK <b>{esc(best.scenario)}</b>'
        f'<span class="dash-gain">↑ {gain:.2f} pp vs S1</span></div>'
        '<div class="dash-kpi-decor dash-kpi-decor-one"></div><div class="dash-kpi-decor dash-kpi-decor-two"></div>'
        '</div>'
        '<div class="dash-mini-stack">'
        '<div class="dash-mini"><small>◈ &nbsp; CITRA GALERI</small><strong>1.886</strong><span>Dalam indeks pencarian</span></div>'
        f'<div class="dash-mini"><small>◉ &nbsp; PRECISION@5 TERBAIK</small>'
        f'<strong>{best_p5:.2f}%</strong><span>Evaluasi 472 kueri</span></div></div>'
        '<div class="dash-image-card"><img src="' + cover_uri + '" alt="Batik Kawung dari dataset">'
        '<div class="dash-image-overlay"><small>FEATURED MOTIF</small><strong>Kawung</strong></div></div>'
        '</div>',unsafe_allow_html=True,
    )
    rows = []
    for row in summary.itertuples():
        sid = str(row.scenario)
        is_best = sid == str(best.scenario)
        cls = 'is-best' if is_best else ''
        rows.append(
            f'<div class="overview-table-row {cls}">'
            f'<span class="scenario-chip">{esc(sid)}</span><strong>{esc(SCENARIO_LABELS[sid])}</strong>'
            f'<span>{float(row.mAP)*100:.2f}%</span><span>{float(row.precision_at_5)*100:.2f}%</span>'
            f'<span class="table-pill">{"TERBAIK" if is_best else "DIUJI"}</span></div>'
        )
    st.markdown(
        '<section class="dash-workspace"><div class="dash-workspace-head"><div>'
        '<small>RESEARCH OVERVIEW / 7 SCENARIOS</small>'
        '<h2>Ringkasan eksperimen</h2><p>Hasil asli dari tujuh skenario pada 472 citra kueri.</p></div>'
        '<div class="dash-workspace-mark">P12 <span>●</span> REPRODUCIBLE</div></div>'
        '<div class="dash-workspace-grid"><div class="overview-table">'
        '<div class="overview-table-head"><span>SKENARIO</span><span>FITUR & METRIK</span>'
        '<span>mAP</span><span>P@5</span><span>STATUS</span></div>'
        + ''.join(rows) + '</div>'
        '<div class="dash-aside"><div class="dash-aside-top">'
        '<small>START VISUAL SEARCH</small><h3>Cari motif<br>yang serupa.</h3>'
        '<p>Unggah gambar atau pilih sampel batik untuk mencari lima hasil terdekat.</p></div>'
        '<div class="dash-aside-art"><img src="' + thumbnail_a + '" alt="Motif Parang">'
        '<img src="' + thumbnail_b + '" alt="Motif Megamendung">'
        '<div class="dash-aside-circle">＋</div></div>'
        '<span class="dash-aside-foot">↓ MULAI PENCARIAN DI BAWAH</span>'
        '</div></div></section>',unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="dashboard-section-title"><div><small>SEARCH ENGINE / INTERACTIVE DEMO</small>'
        '<h2>Visual Search Studio</h2><p>Jalankan pencarian langsung dengan gambar batik, '
        'lalu tampilkan hasil berdasarkan jarak fitur sesungguhnya.</p></div>'
        '<span class="dashboard-section-index">01 / 04</span></div>',unsafe_allow_html=True,
    )
    left, right = st.columns([1.05, .95], gap='large')
    im = None
    known_path = None
    known_label = None
    source_id = None
    with left:
        with st.container(border=True):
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
        with st.container(border=True):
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

elif page == 'Evaluasi':
    showcase_header('02 / PERFORMANCE STUDY', 'Angka di balik pencarian.',
                    'Hasil tujuh skenario pada 472 kueri dan 1.886 gambar galeri yang sama. Semua angka berasal dari keluaran eksperimen P12.')
    best = summary.loc[summary.mAP.idxmax()]
    a,b,c = st.columns(3)
    a.metric(f'mAP terbaik · {best.scenario}', pct(best.mAP),
             f'+{best.delta_mAP_vs_S1*100:.2f} pp vs S1')
    b.metric('Precision@5 · S7',pct(best.precision_at_5))
    c.metric('Recall@5 · S7',pct(best.recall_at_5,3))
    st.markdown('<div class="editorial-section"><small>THE RESEARCH DATA</small><h2>Performa tujuh skenario.</h2><p>Bandingkan kualitas ranking berdasarkan metrik yang digunakan pada laporan penelitian.</p></div>', unsafe_allow_html=True)
    metric = st.radio('Pilih metrik evaluasi', list(METRICS), horizontal=True)
    field = METRICS[metric]
    render_bars(summary, field, metric)
    display = summary[['scenario','mAP','precision_at_5','recall_at_5','delta_mAP_vs_S1']].copy()
    display.insert(1,'Metode',display.scenario.map(SCENARIO_LABELS))
    for col in ['mAP','precision_at_5','recall_at_5']:
        display[col] = display[col].map(lambda value: pct(value,3))
    display['delta_mAP_vs_S1'] = display['delta_mAP_vs_S1'].map(lambda value: f'{value*100:+.3f} pp')
    with st.expander('Buka tabel angka lengkap dan unduh CSV'):
        st.dataframe(display,hide_index=True,use_container_width=True)
        st.download_button('Unduh hasil eksperimen asli',(RESULTS/'summary_7_scenarios.csv').read_bytes(),
                           'summary_7_scenarios.csv','text/csv')
    st.markdown('<div class="editorial-section"><small>PER-CLASS PERFORMANCE</small><h2>Setiap motif berbeda.</h2><p>Hasil agregat tidak berarti setiap motif memperoleh kualitas pencarian yang sama. Periksa mean AP per kelas berikut.</p></div>', unsafe_allow_html=True)
    pc = table('per_class.csv')
    motif = st.selectbox('Pilih motif',MOTIFS)
    selected = pc[pc.label == motif].copy()
    selected['mean_AP'] *= 100
    st.bar_chart(selected,x='scenario',y='mean_AP',color='#A4684F',y_label='Mean AP (%)')
    st.image(str(RESULTS/'figures/mean_AP_by_class.png'),
             caption='Heatmap mean AP per motif dari eksperimen P12',use_container_width=True)
    with st.expander('Paired bootstrap · 3.000 pengulangan'):
        st.dataframe(table('bootstrap_paired_3000.csv'),hide_index=True,use_container_width=True)
        st.caption('Interval yang dilaporkan berlaku pada kueri dalam satu split dan bukan bukti generalisasi ke semua koleksi batik.')
    st.markdown('<div class="research-note"><b>Membaca hasil dengan benar</b><p>mAP bukan akurasi klasifikasi. Recall@5 dapat tampak kecil karena setiap label memiliki ratusan citra relevan, sedangkan sistem mengambil hanya lima gambar. Peningkatan melalui fusi fitur bersifat agregat dan belum membuat semua ranking benar.</p></div>', unsafe_allow_html=True)

elif page == 'Koleksi':
    showcase_header('03 / THE BATIK ARCHIVE', 'Lima motif, ribuan cerita.',
                    'Setiap foto berasal dari data asli yang digunakan pada eksperimen. Kenali pola lalu telusuri arsip gambar.')
    st.markdown('<div class="editorial-section"><small>THE FIVE MOTIFS</small><h2>Kenali koleksinya.</h2><p>Lima label batik dari Mendeley Data versi 1. Setiap motif memiliki ciri visual yang dapat berbeda di antara gambar.</p></div>', unsafe_allow_html=True)
    motif_cards = []
    for pos,motif in enumerate(MOTIFS,1):
        subset = gallery[labels[gallery] == motif]
        im_uri = thumb_uri(paths[subset[0]],600)
        motif_cards.append(
            f'<article class="motif-feature"><div class="motif-photo">'
            f'<img src="{im_uri}" alt="Motif {esc(motif)}"><small>0{pos} / 05</small></div>'
            f'<div><h3>{esc(motif)}</h3><p>{esc(DESC[motif])}</p>'
            f'<b>{len(subset)} GAMBAR GALERI</b></div></article>'
        )
    st.markdown('<div class="motif-overview">' + ''.join(motif_cards) + '</div>', unsafe_allow_html=True)
    st.markdown('<div class="editorial-section"><small>EXPLORE THE COLLECTION</small><h2>Jelajahi arsip.</h2><p>Filter berdasarkan label motif dan lihat gambar asli yang digunakan oleh sistem pencarian.</p></div>',unsafe_allow_html=True)
    a,b = st.columns([1.5,.7])
    chosen = a.selectbox('Filter motif',['Semua motif']+MOTIFS)
    ids = gallery if chosen=='Semua motif' else gallery[labels[gallery]==chosen]
    page_size = 16
    total_pages = max(1,(len(ids)+page_size-1)//page_size)
    number = b.selectbox('Halaman',range(1,total_pages+1),key='collection_'+chosen)
    st.caption(f'{len(ids)} citra · halaman {number} dari {total_pages}')
    chunk = ids[(number-1)*page_size:number*page_size]
    cards = []
    for ix in chunk:
        motif = str(labels[ix])
        uri = thumb_uri(paths[ix],460)
        cards.append(
            f'<article class="gallery-tile"><div class="gallery-photo"><img src="{uri}" '
            f'alt="Galeri motif {esc(motif)}"><span>GALLERY / {int(ix):04d}</span></div>'
            f'<div class="gallery-desc"><b>{esc(motif)}</b><small>BATIK ARCHIVE</small></div></article>'
        )
    st.markdown('<div class="gallery-grid">' + ''.join(cards) + '</div>',unsafe_allow_html=True)

else:
    showcase_header('04 / RESEARCH METHOD', 'Dari piksel ke peringkat.',
                    'Tidak ada pelatihan model klasifikasi pada aplikasi ini. Pencarian menggunakan ekstraksi fitur dan fungsi jarak asli P12.')
    st.markdown('<div class="editorial-section"><small>HOW IT WORKS</small><h2>Proses pencarian visual.</h2><p>Setiap kueri diproses dengan representasi fitur yang sama seperti gambar dalam indeks galeri.</p></div>',unsafe_allow_html=True)
    steps = [
        ('01','Input gambar','Unggah foto atau ambil dari dataset.'),
        ('02','Praproses','Koreksi orientasi dan penyesuaian citra.'),
        ('03','Ekstraksi fitur','HSV, RGB, LBP atau HOG sesuai skenario.'),
        ('04','Jarak fitur','Euclidean, Manhattan, atau cosine.'),
        ('05','Ranking gambar','Urutkan galeri dan tampilkan lima terdekat.'),
    ]
    st.markdown('<div class="method-steps">' + ''.join(
        f'<div class="method-step"><small>{number} / STEP</small><h3>{esc(label)}</h3><p>{esc(detail)}</p></div>'
        for number,label,detail in steps
    ) + '</div>',unsafe_allow_html=True)
    st.markdown('<div class="editorial-section"><small>FEATURE LIBRARY</small><h2>Tiga jenis informasi visual.</h2><p>Warna, tekstur, dan orientasi tepi menjelaskan karakteristik yang berbeda dari suatu citra batik.</p></div>',unsafe_allow_html=True)
    descriptors = [
        ('HSV','01 / WARNA','Histogram HSV / RGB','512 dimensi. Merangkum distribusi warna, namun tidak menyimpan susunan spasial piksel.'),
        ('LBP','02 / TEKSTUR','Local Binary Pattern','256 dimensi. Mewakili pola tekstur lokal berdasarkan hubungan piksel tetangga.'),
        ('HOG','03 / GRADIEN','Histogram of Oriented Gradients','1.764 dimensi. Mewakili struktur orientasi tepi pada grid citra.'),
    ]
    st.markdown('<div class="feature-trio">' + ''.join(
        f'<article class="feature-panel"><div class="feature-initial">{token}</div><small>{esc(code)}</small>'
        f'<h3>{esc(title)}</h3><p>{esc(desc)}</p></article>'
        for token,code,title,desc in descriptors
    )+'</div>',unsafe_allow_html=True)
    st.markdown('<div class="editorial-section"><small>PROTOCOL</small><h2>Tujuh skenario, satu dataset.</h2><p>Empat perbandingan warna dan tiga kombinasi fitur diukur dengan protokol yang sama.</p></div>',unsafe_allow_html=True)
    st.dataframe(pd.DataFrame([
        {'Skenario':sid,'Deskriptor dan metrik jarak':SCENARIO_LABELS[sid],'Dimensi':DIMS[sid]}
        for sid in SCENARIO_LABELS
    ]),hide_index=True,use_container_width=True)
    st.markdown('<div class="research-note"><b>Ruang lingkup dan batasan</b><p>Dataset awal 2.448 citra; 90 salinan identik dihapus sehingga tersisa 2.358 gambar unik. Audit menandai 134 pasangan kandidat pHash dan membagi data menjadi 472 kueri serta 1.886 galeri menggunakan split group-aware seed 42. Relevansi dihitung dari kesamaan label, bukan penilaian kemiripan semantik manusia. Hasil hanya berlaku pada protokol eksperimen yang digunakan.</p></div>',unsafe_allow_html=True)


st.markdown(
    '<footer class="museum-footer"><div><strong>BATIK ATLAS <span>✳</span></strong>'
    '<p>An Indonesian visual heritage research archive.</p></div>'
    '<div><small>ACADEMIC PROJECT</small><p>Temu Kembali Citra<br>Universitas Muhammadiyah Malang</p></div>'
    '<div><small>RESEARCH TEAM</small><p>Tsabita Arni Safitri Azzila<br>Asa Saila Rahma</p></div></footer>',
    unsafe_allow_html=True,
)
st.caption('Dataset: Putra & Zamzami (2025), Mendeley Data v1 · [DOI 10.17632/5hp2dg7n3m.1](https://doi.org/10.17632/5hp2dg7n3m.1) · CC BY 4.0; perhatikan hak gambar pihak ketiga sebelum redistribusi publik.')
