"""P@5, R@5, AP full ranking, mAP, dan waktu/kueri."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

def metric_one(order, query_label, gallery_labels, k=5):
    labels=np.asarray(gallery_labels)
    relevant=(labels==query_label)
    R=int(relevant.sum())
    ranked=relevant[order]
    hits=ranked[:k]
    p_at_k=float(hits.sum()/k)
    r_at_k=float(hits.sum()/R) if R else 0.0
    positions=np.flatnonzero(ranked)+1
    ap=float(np.mean(np.arange(1,len(positions)+1)/positions)) if R else 0.0
    return p_at_k,r_at_k,ap,R


