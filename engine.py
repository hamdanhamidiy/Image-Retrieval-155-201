"""CBIR: Pillow color histograms as in report, P12 texture and HOG."""
from pathlib import Path
from io import BytesIO
import zipfile
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from skimage.color import rgb2gray
from skimage.feature import local_binary_pattern, hog
from scipy.spatial.distance import cdist
ROOT=Path(__file__).resolve().parent
SCENARIOS={'S1':('HSV','Euclidean',('hsv',)), 'S2':('HSV','Manhattan',('hsv',)), 'S3':('HSV','Cosine',('hsv',)), 'S4':('RGB','Euclidean',('rgb',)), 'S5':('HSV + LBP','Euclidean',('hsv','lbp')), 'S6':('HSV + HOG','Euclidean',('hsv','hog')), 'S7':('HSV + LBP + HOG','Euclidean',('hsv','lbp','hog'))}
LABELS=('Kawung','Megamendung','Parang','Sekarjagad','Truntum')
DIMS={'hsv':512,'rgb':512,'lbp':256,'hog':1764}
def preprocess(im):
    return ImageOps.exif_transpose(im).convert('RGB').resize((224,224),Image.Resampling.BILINEAR)
def histogram(arr):
    a=np.asarray(arr,dtype=np.int32)//32
    codes=(a[:,:,0]*64+a[:,:,1]*8+a[:,:,2]).ravel()
    h=np.bincount(codes,minlength=512).astype(np.float32)
    return h/h.sum()
def extract(im, blocks=tuple(DIMS)):
    im=preprocess(im); rgb=np.asarray(im); out={}
    if 'hsv' in blocks: out['hsv']=histogram(im.convert('HSV'))
    if 'rgb' in blocks: out['rgb']=histogram(rgb)
    if 'lbp' in blocks or 'hog' in blocks:
        gray8=np.uint8(np.clip(rgb2gray(rgb)*255,0,255))
        if 'lbp' in blocks:
            codes=local_binary_pattern(gray8,8,1,method='default')
            h=np.bincount(codes.astype(np.int32).ravel(),minlength=256).astype(np.float32)
            out['lbp']=h/h.sum()
        if 'hog' in blocks:
            small=np.asarray(Image.fromarray(gray8).resize((64,64),Image.Resampling.BILINEAR),dtype=np.float32)/255
            out['hog']=hog(small,orientations=9,pixels_per_cell=(8,8),cells_per_block=(2,2),block_norm='L2-Hys',feature_vector=True).astype(np.float32)
    return out
def represent(features,scenario):
    blocks=SCENARIOS[scenario][2]
    if len(blocks)==1: return features[blocks[0]]
    parts=[]
    for b in blocks:
        x=features[b]; norm=np.linalg.norm(x,axis=-1,keepdims=True)
        parts.append(x/np.where(norm>1e-12,norm,1)/np.sqrt(len(blocks)))
    return np.concatenate(parts,axis=-1).astype(np.float32)
def rank(q,g,scenario):
    metric={'Euclidean':'euclidean','Manhattan':'cityblock','Cosine':'cosine'}[SCENARIOS[scenario][1]]
    if metric=='cosine':
        norms=np.linalg.norm(g,axis=1)*np.linalg.norm(q)
        d=1-np.clip((g@q)/np.maximum(norms,1e-12),-1,1)
    else: d=cdist(q.reshape(1,-1),g,metric=metric)[0]
    return np.lexsort((np.arange(len(d)),d)),d
def metrics(order,labels,truth,k=5):
    rel=np.asarray(labels)[order]==truth; total=int(rel.sum()); hits=int(rel[:k].sum()); pos=np.flatnonzero(rel)+1
    return {'hits':hits,'precision':hits/k,'recall':hits/total if total else 0.,'ap':float(np.mean(np.arange(1,len(pos)+1)/pos)) if total else 0.,'total':total}
def load_index():
    m=pd.read_csv(ROOT/'assets/manifest.csv',dtype={'sha256':str,'phash':str})
    with np.load(ROOT/'assets/index.npz',allow_pickle=False) as f: features={k:f[k] for k in DIMS}
    if any(v.shape!=(len(m),DIMS[k]) for k,v in features.items()): raise ValueError('Indeks dan manifest tidak cocok')
    ig=np.flatnonzero(m.split.to_numpy()=='gallery')
    return m,features,ig,{s:represent({k:v[ig] for k,v in features.items()},s) for s in SCENARIOS}
def image_bytes(path):
    with zipfile.ZipFile(ROOT/'assets/images.zip') as z: return z.read(path)
def dataset_image(path):
    with Image.open(BytesIO(image_bytes(path))) as im: return preprocess(im)
