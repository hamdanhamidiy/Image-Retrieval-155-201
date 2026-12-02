from io import BytesIO
import hashlib, zipfile
import numpy as np
from PIL import Image
import pandas as pd
from engine import ROOT, SCENARIOS, DIMS, extract, represent, rank, metrics, load_index, image_bytes

def test_data_integrity():
    m,f,ig,g=load_index()
    assert len(m)==2358 and len(ig)==1886 and (m.split=='query').sum()==472
    assert m.sha256.nunique()==2358 and not (m.groupby('group_id').split.nunique()>1).any()
    with zipfile.ZipFile(ROOT/'assets/images.zip') as z:
        assert set(z.namelist())==set(m.rel_path)
    assert all(np.isfinite(x).all() for x in f.values())

def test_live_queries_match_index():
    m,f,ig,g=load_index()
    for lab in m.label.unique():
        qi=m[(m.label==lab)&(m.split=='query')].index[0]
        raw=image_bytes(m.loc[qi,'rel_path'])
        assert hashlib.sha256(raw).hexdigest()==m.loc[qi,'sha256']
        with Image.open(BytesIO(raw)) as im: fresh=extract(im)
        for b in DIMS: np.testing.assert_allclose(fresh[b],f[b][qi],rtol=1e-6,atol=1e-7)
        for s in SCENARIOS:
            a,d=rank(represent(fresh,s),g[s],s)
            b,_=rank(represent({k:v[qi] for k,v in f.items()},s),g[s],s)
            np.testing.assert_array_equal(a,b)
            assert len(a)==1886 and len(set(a[:5]))==5 and np.all(np.diff(d[a])>=0)
            assert m.loc[qi,'rel_path'] not in set(m.iloc[ig[a[:5]]].rel_path)

def test_upload_formats_and_flat_images():
    m,f,ig,g=load_index()
    for fmt in ['JPEG','PNG','WEBP']:
        buf=BytesIO(); Image.new('RGB',(100,90),'blue').save(buf,format=fmt); buf.seek(0)
        with Image.open(buf) as im: fs=extract(im)
        for s in SCENARIOS:
            a,d=rank(represent(fs,s),g[s],s)
            assert np.isfinite(d).all() and len(a)==1886

def test_metrics():
    met=metrics(np.arange(5),np.array(['A','B','A','B','B']),'A',k=2)
    assert met['precision']==.5 and met['recall']==.5 and abs(met['ap']-(1+2/3)/2)<1e-8

def test_summary():
    df=pd.read_csv(ROOT/'assets/per_query.csv'); summary=pd.read_csv(ROOT/'assets/summary.csv').set_index('scenario')
    assert len(df)==3304 and (df.groupby('scenario').size()==472).all()
    actual=df.groupby('scenario')[['precision','recall','ap']].mean().rename(columns={'ap':'mAP'})
    np.testing.assert_allclose(actual,summary,rtol=1e-12)
