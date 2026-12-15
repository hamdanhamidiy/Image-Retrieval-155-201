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



st.markdown('<div class="brand"><div class="brand-lockup"><div class="brand-mark">B.</div><div><div class="brand-name">Batik Atlas</div><div class="brand-sub">Visual retrieval laboratory</div></div></div><div class="brand-right"><span class="brand-caption"><i class="live-dot"></i>P12 · Informatika UMM</span></div></div>', unsafe_allow_html=True)
page = st.radio('Navigasi', ['Pencarian', 'Evaluasi', 'Koleksi', 'Metode'], horizontal=True, label_visibility='collapsed', key='page')

if page == 'Pencarian':
    left, right = st.columns([1.55, 1], gap='large')
    with left:
        st.markdown('<div class="hero"><div class="eyebrow">Eksplorasi budaya × Computer vision</div><h1>Jejak motif.<br><em>Ditemukan lewat visual.</em></h1><p>Jelajahi arsip batik Indonesia dengan pencarian berbasis warna, tekstur, dan arah tepi. Unggah gambar atau pilih sampel; sistem akan menyusun lima citra galeri paling dekat.</p><div class="hero-pills"><span>HSV / RGB</span><span>Local Binary Pattern</span><span>Histogram of Oriented Gradients</span></div></div>', unsafe_allow_html=True)
    with right:
        st.markdown('<div class="visual-title"><span>Cuplikan arsip penelitian</span><strong>ORIGINAL DATASET</strong></div>', unsafe_allow_html=True)
        hero_cols = st.columns(3, gap='small')
        for col, motif in zip(hero_cols, ['Kawung','Megamendung','Parang']):
            i = gallery[labels[gallery]==motif][0]
            col.image(view_image(dataset_image(paths[i])), use_container_width=True)
            col.markdown(f'<div class="motif-caption">{motif}</div>', unsafe_allow_html=True)
        st.caption('Contoh gambar langsung dari koleksi galeri P12; bukan ilustrasi buatan.')
    a,b,c = st.columns(3)
    a.metric('Gambar galeri','1.886'); b.metric('Motif batik','05'); c.metric('Metode retrieval','07')
    st.markdown('<div class="prelude"><strong>Alur demo</strong><span class="arrow">01</span>Pilih sampel / unggah foto<span class="arrow">02</span>Tentukan metode<span class="arrow">03</span>Lihat lima citra terdekat</div>', unsafe_allow_html=True)
    st.divider()
    left, right = st.columns([1, 1.1], gap='large')
    im = None; known_path = None; known_label = None; source_id = None
    with left:
        with st.container(border=True):
            section('01 / GAMBAR KUERI')
            source = st.radio('Sumber gambar', ['Contoh dataset','Unggah gambar'], horizontal=True)
            if source == 'Contoh dataset':
                motif = st.selectbox('Motif contoh', MOTIFS)
                choices = query[labels[query]==motif].tolist()
                selected = st.selectbox('Gambar kueri', choices, format_func=lambda x:Path(str(paths[x])).name, key='sample_'+motif)
                known_path = str(paths[selected]); known_label = str(labels[selected]); source_id = known_path
                im = dataset_image(known_path)
            else:
                upload = st.file_uploader('Pilih gambar (maks. 15 MB)', type=['jpg','jpeg','png','webp','bmp'])
                if upload is not None:
                    try:
                        data = upload.getvalue(); im = decode(data); source_id = hashlib.sha256(data).hexdigest()
                    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as e:
                        st.error(f'Gambar tidak bisa diproses: {e}')
            if im is not None:
                st.image(view_image(im), width=230, caption=f'Kueri · {known_label or "unggahan pengguna"}')
    with right:
        with st.container(border=True):
            section('02 / KONFIGURASI PENCARIAN')
            s = st.selectbox('Skenario utama', list(SCENARIO_LABELS), index=6, format_func=scenario_name)
            compare = st.checkbox('Bandingkan dengan skenario lain')
            other = st.selectbox('Skenario pembanding', [x for x in SCENARIO_LABELS if x!=s], format_func=scenario_name) if compare else None
            st.markdown(f'<div class="statline"><span>Dimensi fitur</span><strong>{DIMS[s]:,}</strong></div>', unsafe_allow_html=True)
            st.caption('S1–S4: baseline warna. S5–S7: fusi fitur dengan bobot sama. Semua mencari di galeri yang sama.')
            st.caption('Jarak terkecil menempati ranking pertama; bukan persentase kemiripan atau probabilitas.')
            clicked = st.button('Cari gambar serupa', type='primary', use_container_width=True, disabled=im is None)
    signature = (source_id, s, other)
    if clicked and im is not None:
        output = []
        try:
            with st.spinner('Mengekstrak fitur dan mengurutkan galeri...'):
                for method in [s]+([other] if other else []):
                    t = perf_counter(); matches = search(im, index, method); elapsed = (perf_counter()-t)*1000
                    output.append((method, matches, elapsed))
            st.session_state['retrieval'] = (signature, output)
        except Exception as e:
            st.session_state.pop('retrieval', None)
            st.error(f'Pencarian gagal: {e}')
    cached = st.session_state.get('retrieval')
    if cached and cached[0] == signature and im is not None:
        st.divider(); section('03 / HASIL PENCARIAN')
        st.markdown('<div class="small-heading">Lima gambar dengan jarak fitur terkecil</div>', unsafe_allow_html=True)
        st.caption('Urutan dihasilkan oleh indeks fitur asli. Nilai jarak bukan probabilitas atau persen kemiripan.')
        per_query = table('per_query.csv') if known_path else None
        for method, matches, elapsed in cached[1]:
            st.markdown(f'**{scenario_name(method)}**')
            st.caption(f'{len(gallery):,} citra dibandingkan · ekstraksi + pencarian pada proses ini: {elapsed:.1f} ms (tidak termasuk tampilan)')
            cols = st.columns(5, gap='small')
            for rank, (col, (path, label, dist)) in enumerate(zip(cols,matches),1):
                with col:
                    with st.container(border=True):
                        st.markdown(f'<div class="rank {"first" if rank==1 else ""}"><span>POSISI / {rank:02}</span></div>', unsafe_allow_html=True)
                        st.image(view_image(dataset_image(path)), use_container_width=True)
                        st.markdown(f'**{label}**')
                        st.caption(f'Jarak fitur · {dist:.6f}')
                        if known_label:
                            state = 'match' if label == known_label else 'different'
                            caption = 'Motif sesuai' if label == known_label else 'Label berbeda'
                            st.markdown(f'<span class="result-state {state}">{caption}</span>', unsafe_allow_html=True)
                        else:
                            st.markdown('<span class="result-state neutral">Hasil retrieval</span>', unsafe_allow_html=True)
            if known_label:
                hits=sum(label==known_label for _,label,_ in matches); R=int(np.sum(labels[gallery]==known_label))
                recorded=per_query[(per_query.scenario==method)&(per_query.query_path==known_path)]
                x,y,z=st.columns(3)
                x.metric('Precision@5 (demo)', pct(hits/5)); y.metric('Recall@5 (demo)', pct(hits/R,3));
                if not recorded.empty: z.metric('AP (arsip eksperimen)', pct(recorded.iloc[0].average_precision))
                st.caption(f'{hits}/5 hasil berlabel sama; {R} citra relevan di seluruh galeri. AP berasal dari ranking lengkap eksperimen P12 yang disimpan.')
            else:
                st.caption('Label kueri tidak diketahui. Precision, Recall, dan AP tidak dihitung; label hasil bukan prediksi motif kueri.')
            export=pd.DataFrame([{'rank':i,'path':p,'label':l,'distance':d} for i,(p,l,d) in enumerate(matches,1)])
            st.download_button(f'Unduh ranking {method}',export.to_csv(index=False).encode('utf-8'),'ranking_'+method+'.csv','text/csv',key='dl_'+method)
            st.divider()
        if other: st.caption('Bandingkan urutan gambar dan relevansi, bukan besar jarak antarskenario karena ruang fitur berbeda.')
    elif im is not None:
        st.caption('Klik Cari gambar serupa untuk memulai pencarian aktual.')

elif page == 'Evaluasi':
    section('P12 / EKSPERIMEN ASLI'); st.title('Hasil penelitian')
    st.write('Hasil tersimpan dari ZIP P12 terbaru; 472 kueri × 7 skenario, pada galeri yang sama. Tidak dihitung dari satu demo.')
    best=summary.loc[summary.mAP.idxmax()]; a,b,c=st.columns(3)
    a.metric(f'mAP terbaik · {best.scenario}',pct(best.mAP),f'+{best.delta_mAP_vs_S1*100:.2f} pp vs S1')
    b.metric('Precision@5 · S7',pct(best.precision_at_5)); c.metric('Recall@5 · S7',pct(best.recall_at_5,3))
    metric=st.radio('Metrik',list(METRICS),horizontal=True); field=METRICS[metric]
    chart=summary[['scenario',field]].copy(); chart[field]*=100
    st.bar_chart(chart,x='scenario',y=field,color='#35594C',y_label=f'{metric} (%)')
    display=summary[['scenario','mAP','precision_at_5','recall_at_5','delta_mAP_vs_S1']].copy()
    display.insert(1,'Metode',display.scenario.map(SCENARIO_LABELS))
    for col in ['mAP','precision_at_5','recall_at_5']: display[col]=display[col].map(lambda x:pct(x,3))
    display['delta_mAP_vs_S1']=display['delta_mAP_vs_S1'].map(lambda x:f'{x*100:+.3f} pp')
    st.dataframe(display,hide_index=True,use_container_width=True)
    st.download_button('Unduh hasil eksperimen asli', (RESULTS/'summary_7_scenarios.csv').read_bytes(), 'summary_7_scenarios.csv','text/csv')
    st.divider(); st.subheader('Per motif')
    pc=table('per_class.csv'); motif=st.selectbox('Motif',MOTIFS); selected=pc[pc.label==motif].copy(); selected['mean_AP']*=100
    st.bar_chart(selected,x='scenario',y='mean_AP',color='#35594C',y_label='Mean AP (%)')
    st.image(str(RESULTS/'figures/mean_AP_by_class.png'),caption='Heatmap asli eksperimen P12',use_container_width=True)
    with st.expander('Paired bootstrap (3.000 pengulangan)'):
        st.dataframe(table('bootstrap_paired_3000.csv'),hide_index=True,use_container_width=True)
        st.caption('Interval pada split yang sama; bukan bukti generalisasi lintas dataset.')
    st.caption('Recall@5 kecil karena jumlah citra relevan dalam galeri mencapai ratusan. mAP bukan akurasi klasifikasi.')

elif page == 'Koleksi':
    section('ARSIP / LIMA MOTIF'); st.title('Koleksi batik')
    st.write('Galeri penelitian yang digunakan oleh sistem pencarian.')
    cols=st.columns(5,gap='small')
    for col,motif in zip(cols,MOTIFS):
        subset=gallery[labels[gallery]==motif]
        col.image(view_image(dataset_image(paths[subset[0]])),use_container_width=True)
        col.markdown(f'**{motif}**'); col.caption(f'{len(subset)} citra · {DESC[motif]}')
    st.divider(); a,b=st.columns(2)
    chosen=a.selectbox('Filter motif',['Semua']+MOTIFS)
    ids=gallery if chosen=='Semua' else gallery[labels[gallery]==chosen]
    page_size=20; pages=max(1,(len(ids)+page_size-1)//page_size)
    number=b.selectbox('Halaman',range(1,pages+1),key='collection_'+chosen)
    st.caption(f'{len(ids)} citra · halaman {number} dari {pages}')
    for start in range(0,len(ids[(number-1)*page_size:number*page_size]),5):
        for col,i in zip(st.columns(5),ids[(number-1)*page_size+start:min((number-1)*page_size+start+5,number*page_size)]):
            col.image(view_image(dataset_image(paths[i])),use_container_width=True); col.caption(str(labels[i]))

else:
    section('METODOLOGI / P12'); st.title('Dari gambar ke ranking')
    st.write('Tidak ada training model klasifikasi. Aplikasi menggunakan fungsi ekstraksi fitur dan perhitungan jarak asli P12.')
    a,b,c=st.columns(3)
    a.metric('Data awal','2.448'); b.metric('Citra unik','2.358'); c.metric('Duplikat identik','90')
    st.caption('134 kandidat pasangan pHash; split group-aware seed 42: 472 query dan 1.886 gallery.')
    st.divider()
    for name, detail in [('01 / Preprocessing','Koreksi EXIF, RGB, resize 224 × 224 bilinear.'),('02 / Ekstraksi fitur','HSV/RGB: histogram gabungan 8³ (512). LBP: 8 tetangga, radius 1 (256). HOG: 64 × 64, 9 orientasi, sel 8 × 8 dan blok 2 × 2 (1.764).'),('03 / Normalisasi dan fusi','Histogram warna L1; LBP dan HOG L2 sesuai implementasi P12. Fusi menormalisasi tiap blok L2 dengan bobot 1/√m.'),('04 / Ranking','Euclidean, Manhattan atau Cosine; urut jarak naik, tie-break indeks galeri. Tampilkan top-5.'),('05 / Evaluasi','P@5 = proporsi top-5 relevan; R@5 = proporsi seluruh galeri relevan yang ditemukan; AP memakai ranking lengkap; mAP = rata-rata AP 472 kueri.')]:
        st.markdown(f'**{name}**'); st.write(detail)
    st.dataframe(pd.DataFrame([{'Skenario':s,'Metode':SCENARIO_LABELS[s],'Dimensi':DIMS[s]} for s in SCENARIO_LABELS]),hide_index=True,use_container_width=True)
    st.caption('Relevansi berdasarkan kesamaan label, bukan kemiripan semantik yang dinilai manusia. Satu dataset dan satu split.')

st.markdown('<div class="site-footer"><div><div class="footer-title">Batik Atlas</div><div class="footer-meta">Tsabita Arni Safitri Azzila · Asa Saila Rahma<br>Program Studi Informatika — Universitas Muhammadiyah Malang</div></div><div class="footer-meta">P12 · Image Retrieval Research Demo<br>HSV · LBP · HOG / 2026</div></div>', unsafe_allow_html=True)
st.caption('Dataset: Putra & Zamzami (2025), Mendeley Data v1 · [DOI 10.17632/5hp2dg7n3m.1](https://doi.org/10.17632/5hp2dg7n3m.1) · CC BY 4.0; perhatikan hak gambar pihak ketiga sebelum redistribusi publik.')
