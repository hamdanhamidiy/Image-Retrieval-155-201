import sys
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'code'))
from src.cbir_batik.features import extract_histogram, extract_lbp, extract_hog, combine_feature_blocks
from src.cbir_batik.retrieval import retrieve
from src.cbir_batik.evaluation import metric_one

def test_histogram():
    im=Image.new('RGB',(224,224),(100,20,50))
    for c in ('HSV','RGB'):
        x=extract_histogram(im,c);assert x.shape==(512,) and np.isclose(x.sum(),1)

def test_texture():
    im=Image.fromarray(np.random.default_rng(42).integers(0,256,(224,224,3),dtype=np.uint8));assert extract_lbp(im).shape==(256,);assert extract_hog(im).shape==(1764,)

def test_fusion():
    a=np.array([[3,4]],dtype=np.float32);b=np.array([[2,0]],dtype=np.float32);f=combine_feature_blocks(a,b);assert np.isclose(np.linalg.norm(f[0,:2])**2,.5) and np.isclose(np.linalg.norm(f[0,2:])**2,.5)

def test_ties():
    q=np.array([1,0]);g=np.array([[1,0],[1,0],[0,1]]);assert retrieve(q,g,'euclidean')[0].tolist()==[0,1,2]

def test_full_ap():
    p,r,ap,n=metric_one(np.arange(5),'A',np.array(['A','B','A','B','A']),5);assert p==.6 and r==1 and n==3 and np.isclose(ap,(1+2/3+3/5)/3)
