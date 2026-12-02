"""Rebuild from the original Mendeley archive, using the notebook's audit/split."""
import sys,tempfile,zipfile,json
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from engine import ROOT,extract,represent,rank,metrics,SCENARIOS,DIMS
from audit import scan_and_audit,split_group_aware,validate_proposal_counts
def main(source):
    dest=ROOT/'assets'; dest.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as temp:
        raw=Path(temp)
        with zipfile.ZipFile(source) as z:
            for i in z.infolist():
                if not (raw/i.filename).resolve().is_relative_to(raw): raise ValueError('Unsafe archive path')
            z.extractall(raw)
        u,dup,near,fail,counts=scan_and_audit(raw,5)
        m=split_group_aware(u,42,True); audit=validate_proposal_counts(m,dup,counts)
        assert audit.matches_proposal.all() and fail.empty and not (m.groupby('group_id').split.nunique()>1).any()
        print(audit.to_string(index=False),'pHash pairs',len(near),flush=True)
        feats={k:[] for k in DIMS}
        for i,p in enumerate(m.path):
            with Image.open(p) as im: f=extract(im)
            for k,v in f.items(): feats[k].append(v)
            if i%400==0: print('features',i,flush=True)
        feats={k:np.stack(v) for k,v in feats.items()}
        np.savez_compressed(dest/'index.npz',**feats)
        with zipfile.ZipFile(dest/'images.zip','w',zipfile.ZIP_DEFLATED) as z:
            for row in m.itertuples(): z.write(row.path,row.rel_path)
        m=m.drop(columns='path'); m.to_csv(dest/'manifest.csv',index=False); audit.to_csv(dest/'audit.csv',index=False)
        (dest/'audit.json').write_text(json.dumps({'raw':sum(counts.values()),'unique':len(m),'duplicates':len(dup),'near_pairs':len(near),'same_label_pairs':int(near.same_label.sum()),'failures':len(fail),'cross_split_groups':0,'seed':42},indent=2))
    evaluate(m,feats)
def evaluate(m,feats):
    iq=np.flatnonzero(m.split.to_numpy()=='query'); ig=np.flatnonzero(m.split.to_numpy()=='gallery'); labels=m.label.to_numpy(); rows=[]
    for s in SCENARIOS:
        x=represent(feats,s); g=x[ig]
        for qi in iq:
            order,_=rank(x[qi],g,s); v=metrics(order,labels[ig],labels[qi]); rows.append({'scenario':s,'query':m.rel_path.iloc[qi],'label':labels[qi],**v})
        print('evaluated',s,flush=True)
    df=pd.DataFrame(rows); df.to_csv(ROOT/'assets/per_query.csv',index=False)
    summary=df.groupby('scenario')[['precision','recall','ap']].mean().reset_index().rename(columns={'ap':'mAP'}); summary.to_csv(ROOT/'assets/summary.csv',index=False)
    df.groupby(['scenario','label'])[['precision','recall','ap']].mean().reset_index().to_csv(ROOT/'assets/per_motif.csv',index=False)
    print(summary.to_string(index=False),flush=True)
if __name__=='__main__': main(Path(sys.argv[1]))
