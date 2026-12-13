from pathlib import Path
import zipfile, io
import numpy as np
from PIL import Image
from src.cbir_batik.features import extract_histogram, extract_lbp, extract_hog, combine_feature_blocks, l2_normalize
from src.cbir_batik.retrieval import retrieve

SCENARIO_LABELS={"S1":"HSV / Euclidean","S2":"HSV / Manhattan","S3":"HSV / Cosine","S4":"RGB / Euclidean","S5":"HSV + LBP / Euclidean","S6":"HSV + HOG / Euclidean","S7":"HSV + LBP + HOG / Euclidean"}

def search(image, index, scenario):
    gallery=np.flatnonzero(index['splits']=='gallery')
    hsv=extract_histogram(image,'HSV')
    if scenario in ('S1','S2','S3'):
        q,g,metric=hsv,index['hsv'][gallery],{'S1':'euclidean','S2':'cityblock','S3':'cosine'}[scenario]
    elif scenario=='S4':q,g,metric=extract_histogram(image,'RGB'),index['rgb'][gallery],'euclidean'
    elif scenario in ('S5','S6','S7'):
        qblocks=[l2_normalize(hsv)[None,:]];gblocks=[np.stack([l2_normalize(row) for row in index['hsv'][gallery]])]
        if scenario in ('S5','S7'):qblocks.append(extract_lbp(image)[None,:]);gblocks.append(index['lbp'][gallery])
        if scenario in ('S6','S7'):qblocks.append(extract_hog(image)[None,:]);gblocks.append(index['hog'][gallery])
        q,g,metric=combine_feature_blocks(*qblocks)[0],combine_feature_blocks(*gblocks),'euclidean'
    else:raise ValueError(scenario)
    order,ds,_=retrieve(q,g,metric)
    return [(str(index['relative_paths'][gallery[pos]]),str(index['labels'][gallery[pos]]),float(ds[pos])) for pos in order[:5]]

def read_image(dataset, path):
    with zipfile.ZipFile(dataset) as z:
        with Image.open(io.BytesIO(z.read(path))) as im:return im.copy()
