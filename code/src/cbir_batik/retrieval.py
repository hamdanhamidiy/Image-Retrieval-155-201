"""Hitung jarak penuh ke galeri; tie-break indeks galeri deterministik."""
from time import perf_counter
import numpy as np
from scipy.spatial.distance import cdist

SCENARIOS = {
    'S1_HSV_Euclidean': ('HSV','euclidean'),
    'S2_HSV_Manhattan': ('HSV','cityblock'),
    'S3_HSV_Cosine': ('HSV','cosine'),
    'S4_RGB_Euclidean': ('RGB','euclidean'),
}


def distances(query: np.ndarray, gallery: np.ndarray, metric: str) -> np.ndarray:
    q=np.asarray(query,dtype=np.float32).reshape(1,-1)
    g=np.asarray(gallery,dtype=np.float32)
    if metric == 'euclidean':
        return np.maximum(cdist(q,g,metric='euclidean')[0],0)
    if metric == 'cityblock':
        return cdist(q,g,metric='cityblock')[0]
    if metric == 'cosine':
        q_norm = float(np.linalg.norm(q))
        g_norm = np.linalg.norm(g,axis=1)
        den = np.maximum(g_norm*q_norm,1e-12)
        similarity=(g @ q.reshape(-1))/den
        similarity=np.clip(similarity,-1,1)
        # Kedua vektor nol => sama; satu nol => cosine distance maksimal.
        result=1-similarity
        result[(g_norm==0) & (q_norm==0)] = 0.0
        return result
    raise ValueError(metric)


def retrieve(query: np.ndarray, gallery: np.ndarray, metric: str):
    t0=perf_counter()
    d=distances(query,gallery,metric)
    order=np.lexsort((np.arange(len(d)),d))
    elapsed_ms=(perf_counter()-t0)*1000
    return order, d, elapsed_ms