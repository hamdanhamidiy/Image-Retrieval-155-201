"""Histogram gabungan 3D 8x8x8 (512 komponen), normalisasi L1."""
from pathlib import Path
from PIL import Image, ImageOps
import cv2
import numpy as np


def image_array(source, size=(224,224)) -> np.ndarray:
    if isinstance(source, (str,Path)):
        with Image.open(source) as im:
            rgb = ImageOps.exif_transpose(im).convert('RGB')
            return np.asarray(rgb.resize(size, Image.Resampling.BILINEAR), dtype=np.uint8)
    if isinstance(source,Image.Image):
        return np.asarray(ImageOps.exif_transpose(source).convert('RGB').resize(size, Image.Resampling.BILINEAR),dtype=np.uint8)
    raise TypeError('source harus path atau PIL.Image')


def extract_histogram(source, color_space='HSV', bins=8) -> np.ndarray:
    rgb = image_array(source)
    if color_space == 'HSV':
        image = cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)
        ranges = [0,180,0,256,0,256]
    elif color_space == 'RGB':
        image = rgb
        ranges = [0,256,0,256,0,256]
    else:
        raise ValueError('color_space harus HSV atau RGB')
    feature = cv2.calcHist([image], [0,1,2], None, [bins,bins,bins], ranges).flatten().astype(np.float32)
    total = float(feature.sum())
    if total>0: feature /= total
    assert len(feature)==bins**3
    return feature


def extract_features(manifest, color_space: str, bins=8) -> np.ndarray:
    return np.stack([extract_histogram(p,color_space,bins) for p in manifest['path']], axis=0)
from skimage.feature import local_binary_pattern, hog
from skimage.color import rgb2gray
from PIL import Image
import numpy as np

LBP_POINTS=8
LBP_RADIUS=1
LBP_BINS=256
HOG_SIZE=(64,64)

def l2_normalize(v):
    v=np.asarray(v,dtype=np.float32).ravel()
    n=float(np.linalg.norm(v))
    return v/n if n>1e-12 else v

def extract_lbp(path):
    rgb=image_array(path)
    gray=rgb2gray(rgb)
    # LBP default menghasilkan kode 8-bit; histogram 256 bin merangkum tekstur lokal.
    codes=local_binary_pattern((gray*255).astype(np.uint8), LBP_POINTS, LBP_RADIUS, method='default')
    hist,_=np.histogram(codes.ravel(), bins=LBP_BINS, range=(0,LBP_BINS), density=False)
    return l2_normalize(hist)

def extract_hog(path):
    rgb=image_array(path)
    gray=rgb2gray(rgb)
    gray=np.asarray(Image.fromarray(np.uint8(np.clip(gray*255,0,255))).resize(HOG_SIZE,Image.Resampling.BILINEAR),dtype=np.float32)/255.0
    desc=hog(gray, orientations=9, pixels_per_cell=(8,8), cells_per_block=(2,2), block_norm='L2-Hys', feature_vector=True)
    return l2_normalize(desc)


# Gabungkan blok fitur dengan bobot setara setelah normalisasi L2
def combine_feature_blocks(*blocks):
    normalized=[np.stack([l2_normalize(row) for row in block]).astype(np.float32) for block in blocks]
    return np.concatenate([b/np.sqrt(len(normalized)) for b in normalized],axis=1).astype(np.float32)

