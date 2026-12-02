"""Batik Atlas — interactive CBIR demonstration. Run: streamlit run app.py."""
from io import BytesIO
from pathlib import Path
from time import perf_counter
import hashlib
import json
import numpy as np
import pandas as pd
from PIL import Image, UnidentifiedImageError, ImageOps
import streamlit as st
from engine import ROOT, SCENARIOS, LABELS, DIMS, extract, represent, rank, metrics, load_index, dataset_image, image_bytes

st.set_page_config(page_title='Batik Atlas | Visual Search',page_icon='◈',layout='wide')
st.markdown('<style>'+ (ROOT/'style.css').read_text()+'</style>',unsafe_allow_html=True)
@st.cache_resource
def resources(): return load_index()
@st.cache_data(max_entries=128,show_spinner=False)
def thumb(path): return image_bytes(path)
@st.cache_data
def reports():
    return (pd.read_csv(ROOT/'assets/summary.csv'),pd.read_csv(ROOT/'assets/per_motif.csv'),pd.read_csv(ROOT/'assets/audit.csv'),json.loads((ROOT/'assets/audit.json').read_text()))
try:
    manifest,features,ig,galleries=resources(); summary,per_motif,audit,stats=reports()
except (FileNotFoundError,ValueError) as e:
    st.error(f'Indeks belum tersedia atau tidak cocok: {e}'); st.stop()
labels=manifest.label.to_numpy(); query=manifest[manifest.split=='query']; gallery=manifest.iloc[ig]
scenario_name=lambda s: f'{s} · {SCENARIOS[s][0]} / {SCENARIOS[s][1]}'

def html(s): st.markdown(s,unsafe_allow_html=True)
def search(im,scenario,query_index=None):
    start=perf_counter()
    fs={k:v[query_index] for k,v in features.items()} if query_index is not None else extract(im,SCENARIOS[scenario][2])
    q=represent(fs,scenario); order,d=rank(q,galleries[scenario],scenario)
    return order,d,(perf_counter()-start)*1000

def result_panel(order,d,truth,scenario,elapsed,show_metrics=True):
    if show_metrics:
        if truth:
            met=metrics(order,labels[ig],truth)
            a,b,c,e=st.columns(4)
            a.metric('Relevan @5',f"{met['hits']}/5"); b.metric('Precision@5',f"{met['precision']:.0%}"); c.metric('Recall@5',f"{met['recall']:.3%}"); e.metric('AP kueri',f"{met['ap']:.2%}")
        else: st.caption('Label kueri tidak diketahui. Metrik relevansi tidak dihitung.')
    cols=st.columns(5,gap='medium'); records=[]
    for k,j in enumerate(order[:5]):
        row=manifest.iloc[ig[j]]; hit=truth==row.label if truth else None
        with cols[k]:
            html(f'<div class="rank">RANK {k+1:02d}</div>'); st.image(thumb(row.rel_path),width='stretch'); html(f'<div class="result-name">{row.label}</div>')
            st.caption(f'Jarak {d[j]:.6f}')
            if hit is not None: html('<div class="match">✓ Relevan</div>' if hit else '<div class="miss">Tidak relevan</div>')
        records.append({'rank':k+1,'label':row.label,'distance':float(d[j]),'relevant':hit,'file':row.rel_path})
    st.caption(f'{scenario_name(scenario)} · {len(ig):,} citra diperiksa · {elapsed:.1f} ms (proses kueri pada run ini; bukan benchmark). Jarak lebih kecil = lebih dekat dalam skenario ini.')
    return pd.DataFrame(records)

html('<div class="brand"><div class="brandname"><span class="brandmark">◈</span>Batik Atlas<span style="font-weight:400;color:#687568"> / Visual Search</span></div><span class="eyebrow">Informatika UMM · Final Project 2026</span></div>')
nav=st.radio('Navigasi',['Pencarian','Evaluasi','Koleksi','Metodologi'],horizontal=True,label_visibility='collapsed')
if nav=='Pencarian':
    html('<div class="hero"><div class="eyebrow">01 / Content-based image retrieval</div><h1>Temukan batik<br>melalui kemiripan visual.</h1><p>Unggah gambar atau pilih kueri dari dataset. Bandingkan warna, tekstur, dan struktur tepi untuk menemukan lima citra terdekat.</p></div>')
    a,b,c=st.columns(3); a.metric('Galeri',f'{len(ig):,}'); b.metric('Motif',len(LABELS)); c.metric('Skenario',len(SCENARIOS))
    st.divider()
    left,right=st.columns([1.05,1.55],gap='large')
    with left:
        st.subheader('01  Pilih gambar')
        source=st.radio('Sumber kueri',['Contoh dataset','Unggah gambar'],horizontal=True)
        truth=None; qi=None; im=None; raw=None
        if source=='Contoh dataset':
            motif=st.selectbox('Motif contoh',LABELS)
            candidates=query[query.label==motif]
            qi=st.selectbox('Citra kueri',candidates.index.tolist(),format_func=lambda i: Path(manifest.loc[i,'rel_path']).name)
            truth=manifest.loc[qi,'label']; im=dataset_image(manifest.loc[qi,'rel_path']); raw=thumb(manifest.loc[qi,'rel_path'])
        else:
            f=st.file_uploader('JPG, PNG atau WEBP · maks. 10 MB',type=['jpg','jpeg','png','webp'])
            if f:
                raw=f.getvalue()
                try:
                    with Image.open(BytesIO(raw)) as img:
                        if img.width*img.height>25_000_000: raise ValueError('Resolusi lebih dari 25 megapiksel')
                        im=ImageOps.exif_transpose(img).convert('RGB'); im.load()
                except (UnidentifiedImageError,OSError,ValueError,Image.DecompressionBombError):
                    st.error('Gambar tidak dapat dibaca atau resolusi terlalu besar. Pilih file lain.'); im=None
                if im is not None:
                    known=st.selectbox('Label referensi (opsional)',('Tidak diketahui',)+LABELS)
                    truth=None if known=='Tidak diketahui' else known
                    if hashlib.sha256(raw).hexdigest() in set(gallery.sha256): st.warning('File identik dengan salah satu citra galeri. Hasil dapat bias; jangan gunakan sebagai evaluasi independen.')
        if im is not None:
            preview=im.copy(); preview.thumbnail((600,600)); st.image(preview,width=250,caption='Gambar kueri · label: '+(truth or 'tidak diketahui'))
    with right:
        st.subheader('02  Konfigurasi pencarian')
        scenario=st.selectbox('Skenario fitur',list(SCENARIOS),index=6,format_func=scenario_name)
        feat,dist,blocks=SCENARIOS[scenario]
        with st.container(border=True):
            html('<div class="eyebrow">Representasi terpilih</div>'); st.markdown(f'### {feat}')
            st.write(f'{sum(DIMS[b] for b in blocks):,} dimensi · Jarak {dist}')
            for b in blocks: st.caption(f'{b.upper()} — {DIMS[b]:,} komponen')
            st.caption('Fusi fitur: L2 per blok, bobot sama.' if len(blocks)>1 else 'Histogram global dengan normalisasi L1.')
        compare=st.checkbox('Bandingkan dengan skenario kedua',value=False)
        alt=None
        if compare:
            alt=st.selectbox('Skenario pembanding',[s for s in SCENARIOS if s!=scenario],format_func=scenario_name)
        go=st.button('Cari gambar serupa',type='primary',width='stretch',disabled=im is None)
        st.caption('Peringkat dihitung dari jarak fitur ke seluruh galeri, bukan dari label motif.')
    key=(hashlib.sha256(raw).hexdigest() if raw else None,truth,scenario,alt,qi)
    if go and im is not None:
        with st.spinner('Menghitung jarak fitur…'):
            st.session_state['retrieval']=(key,search(im,scenario,qi),search(im,alt,qi) if alt else None)
    if 'retrieval' in st.session_state and st.session_state['retrieval'][0]==key and im is not None:
        _,main,second=st.session_state['retrieval']; st.divider(); st.subheader('03  Lima hasil terdekat')
        st.markdown(f'**{scenario_name(scenario)}**'); table=result_panel(main[0],main[1],truth,scenario,main[2]); table.insert(0,'scenario',scenario)
        if second:
            st.divider(); st.markdown(f'**{scenario_name(alt)}**'); other=result_panel(second[0],second[1],truth,alt,second[2]); other.insert(0,'scenario',alt); table=pd.concat([table,other],ignore_index=True)
        st.download_button('Unduh hasil peringkat (CSV)',table.to_csv(index=False).encode(),file_name='batik_retrieval.csv',mime='text/csv')
    else: st.caption('Pilih gambar dan tekan Cari gambar serupa untuk menampilkan hasil aktual.')
elif nav=='Evaluasi':
    html('<div class="hero"><div class="eyebrow">02 / Experimental results</div><h1>Evaluasi retrieval.</h1><p>Perbandingan tujuh skenario pada seluruh 472 kueri dan 1.886 citra galeri.</p></div>')
    best=summary.loc[summary.mAP.idxmax()]; a,b,c=st.columns(3); a.metric('mAP tertinggi',f'{best.mAP:.2%}'); b.metric('Precision@5 tertinggi',f'{summary.precision.max():.2%}'); c.metric('Recall@5 tertinggi',f'{summary.recall.max():.3%}')
    st.caption('Angka ini dihitung ulang dari indeks demo, bukan disalin dari artikel.')
    metric=st.radio('Metrik grafik',['mAP','Precision@5','Recall@5'],horizontal=True); mc={'mAP':'mAP','Precision@5':'precision','Recall@5':'recall'}[metric]
    chart=summary.set_index('scenario')[[mc]]*100; chart.columns=[metric+' (%)']; st.bar_chart(chart,color='#36584B')
    ref=pd.DataFrame({'scenario':list(SCENARIOS),'mAP laporan':[.261595,.284153,.284232,.275089,.318206,.289301,.321100]})
    display=summary.merge(ref,on='scenario'); display['Selisih mAP (pp)']=(display.mAP-display['mAP laporan'])*100; display['Fitur']=display.scenario.map(lambda s: SCENARIOS[s][0]); display=display.rename(columns={'scenario':'Skenario','precision':'Precision@5','recall':'Recall@5','mAP':'mAP demo'})
    for col in ['Precision@5','Recall@5','mAP demo','mAP laporan']: display[col]=display[col]*100
    st.dataframe(display[['Skenario','Fitur','Precision@5','Recall@5','mAP demo','mAP laporan','Selisih mAP (pp)']],hide_index=True,width='stretch',column_config={c:st.column_config.NumberColumn(format='%.3f') for c in ['Precision@5','Recall@5','mAP demo','mAP laporan','Selisih mAP (pp)']})
    st.caption('Semua kolom metrik dalam persen; mAP laporan berasal dari Tabel 4.3. Selisih = demo − laporan dalam poin persentase. Perbedaan implementasi/versi dapat mengubah skor.')
    st.subheader('Performa per motif'); pm=per_motif.pivot(index='label',columns='scenario',values='ap').reindex(LABELS)*100; st.dataframe(pm.style.format('{:.2f}').background_gradient(cmap='YlGn',axis=None),width='stretch')
    st.caption('Mean AP per motif (%). mAP agregat merupakan rata-rata semua kueri, bukan rata-rata tak berbobot lima kelas. Recall@5 kecil karena hanya 5 hasil dari ratusan citra relevan.')
    st.download_button('Unduh evaluasi seluruh skenario',summary.to_csv(index=False),file_name='summary_7_scenarios.csv',mime='text/csv')
elif nav=='Koleksi':
    html('<div class="hero"><div class="eyebrow">03 / Dataset archive</div><h1>Jelajahi lima motif.</h1><p>Koleksi galeri yang digunakan dalam pemeringkatan. Label berasal dari dataset sumber.</p></div>')
    cols=st.columns(5)
    for col,lab in zip(cols,LABELS):
        with col:
            sub=gallery[gallery.label==lab]; st.image(thumb(sub.iloc[0].rel_path),width='stretch'); st.markdown(f'**{lab}**'); st.caption(f'{len(sub)} gambar galeri')
    st.divider(); motif=st.selectbox('Tampilkan motif',('Semua motif',)+LABELS); sub=gallery if motif=='Semua motif' else gallery[gallery.label==motif]
    size=15; page=st.number_input('Halaman',min_value=1,max_value=(len(sub)+size-1)//size,step=1,key='page_'+motif); start=(page-1)*size; st.caption(f'Menampilkan {start+1}–{min(start+size,len(sub))} dari {len(sub)} citra.')
    for i in range(start,min(start+size,len(sub)),5):
        for col,row in zip(st.columns(5),sub.iloc[i:min(i+5,start+size)].itertuples()):
            with col: st.image(thumb(row.rel_path),width='stretch'); st.caption(row.label)
elif nav=='Metodologi':
    html('<div class="hero"><div class="eyebrow">04 / Research protocol</div><h1>Dari citra ke peringkat.</h1><p>Pipeline deterministik tanpa pelatihan CNN, bobot model, atau prediksi kelas.</p></div>')
    for title,description in [('01 · Audit dan split','SHA-256 menghapus file identik; pHash DCT 64-bit dengan ambang Hamming 5 membentuk grup. Split seed 42 mempertahankan grup dalam satu sisi.'),('02 · Ekstraksi fitur','RGB 224 × 224. HSV/RGB: 512 komponen histogram; LBP: 256 kode tekstur; HOG: 1.764 komponen arah gradien pada 64 × 64.'),('03 · Fusi dan ranking','Setiap blok dinormalisasi L2 dan diberi bobot 1/√m. Jarak Euclidean, Manhattan, atau Cosine menghasilkan ranking deterministik.'),('04 · Evaluasi','P@5 = relevan/5; R@5 = relevan/jumlah label relevan di galeri; AP menilai seluruh ranking; mAP merata-ratakan AP semua kueri.')]:
        st.markdown(f'### {title}'); st.write(description)
    st.subheader('Audit dataset'); st.dataframe(audit.drop(columns='matches_proposal'),hide_index=True,width='stretch'); st.caption(f"{stats['duplicates']} duplikat identik · {stats['near_pairs']} kandidat pasangan pHash · {stats['cross_split_groups']} grup melintasi split.")
    st.info('Sistem tidak mengidentifikasi kelas gambar unggahan. Untuk gambar di luar koleksi, pencarian tetap menghasilkan peringkat walaupun tidak ada motif yang benar-benar cocok.')
    st.write('Catatan reproduksi: notebook P12 lama memakai OpenCV untuk HSV; demo menggunakan Pillow sebagaimana laporan terbaru, serta ekstraktor LBP/HOG notebook. Skor hasil hitung ulang ditampilkan terpisah dari angka laporan.')
html('<div class="footer">Batik Atlas · Tsabita Arni Safitri Azzila &amp; Asa Saila Rahma · Informatika UMM<br>Dataset: Putra &amp; Zamzami (2025), <a href="https://doi.org/10.17632/5hp2dg7n3m.1">Mendeley Data V1</a> · CC BY 4.0 · deduplikasi dan split oleh proyek ini.</div>')
