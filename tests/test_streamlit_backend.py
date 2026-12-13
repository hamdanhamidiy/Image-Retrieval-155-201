"""Regression check against the original P12 saved outputs, no UI needed."""
import sys, zipfile, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'code'))
from demo import search, read_image, SCENARIO_LABELS


def main():
    data=ROOT/'data/Mendeley_Batik_Dataset.zip'
    results=ROOT/'results'
    with np.load(results/'features/feature_index.npz',allow_pickle=False) as f:
        idx={k:f[k] for k in f.files}
    q=np.flatnonzero(idx['splits']=='query'); g=np.flatnonzero(idx['splits']=='gallery')
    assert len(q)==472 and len(g)==1886
    with zipfile.ZipFile(data) as z:
        assert set(idx['relative_paths']).issubset(z.namelist())
    status=__import__('json').loads((results/'status.json').read_text())
    assert hashlib.sha256(data.read_bytes()).hexdigest()==status['dataset_sha256']
    summary=pd.read_csv(results/'summary_7_scenarios.csv').set_index('scenario')
    perq=pd.read_csv(results/'per_query.csv')
    assert len(perq)==3304
    np.testing.assert_allclose(summary.mAP,perq.groupby('scenario').average_precision.mean().reindex(summary.index),atol=1e-12)
    top=pd.read_csv(results/'top5_all_queries.csv')
    assert len(top)==16520
    # Three deterministic queries per motif, spread across the query set.
    checked=0
    for label in sorted(set(idx['labels'][q])):
        subset=q[idx['labels'][q]==label]
        for i in subset[[0,len(subset)//2,-1]]:
            path=str(idx['relative_paths'][i]); im=read_image(data,path)
            for s in SCENARIO_LABELS:
                got=search(im,idx,s)
                expected=top[(top.scenario==s)&(top.query_path==path)].sort_values('rank')
                assert [a[0] for a in got]==expected.result_path.tolist(),(path,s)
                np.testing.assert_allclose([a[2] for a in got],expected.distance,rtol=1e-5,atol=1e-7)
                checked+=1
    # A new synthetic image, not a query from the saved evaluation.
    new=Image.fromarray(np.random.default_rng(123).integers(0,256,(197,311,3),dtype=np.uint8))
    for s in SCENARIO_LABELS:
        hits=search(new,idx,s)
        assert len(hits)==5 and all(np.isfinite(x[2]) for x in hits)
        assert all(hits[i][2]<=hits[i+1][2] for i in range(4))
    print(f'PASS: {checked}/105 saved top-5 comparisons, 7/7 new-image searches, dataset SHA256, all index paths, 3304 query records and aggregate mAP.')

if __name__=='__main__': main()
