import argparse, hashlib, json, platform, tempfile, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src.cbir_batik.audit import scan_and_audit, split_group_aware, validate_proposal_counts
from src.cbir_batik.features import extract_features, extract_lbp, extract_hog, combine_feature_blocks, l2_normalize
from src.cbir_batik.retrieval import retrieve
from src.cbir_batik.evaluation import metric_one


def run(dataset, out):
    out.mkdir(parents=True, exist_ok=True)
    for name in ('audit','features','figures'):(out/name).mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        raw=Path(tmp)
        with zipfile.ZipFile(dataset) as z:
            if z.testzip() is not None: raise ValueError('Corrupt dataset ZIP')
            for member in z.infolist():
                if not (raw/member.filename).resolve().is_relative_to(raw.resolve()):raise ValueError('Unsafe ZIP path')
            z.extractall(raw)
        unique,dup,near,invalid,counts=scan_and_audit(raw,5)
        m=split_group_aware(unique,42,True)
        audit=validate_proposal_counts(m,dup,counts)
        assert audit.matches_proposal.all() and len(near)==134 and invalid.empty
        assert not (m.groupby('group_id').split.nunique()>1).any()
        assert len(m)==2358 and (m.split=='query').sum()==472 and (m.split=='gallery').sum()==1886
        for name,df in [('duplicates_sha256',dup),('phash_candidate_pairs',near),('invalid_or_unlabelled',invalid),('audit_vs_proposal',audit),('manifest_query_gallery',m)]:
            df=df.copy()
            for col in ('path','duplicate_path','kept_path'):
                if col in df:df[col]=df[col].map(lambda s:Path(s).relative_to(raw).as_posix())
            df.to_csv(out/'audit'/f'{name}.csv',index=False)
        print('Audit complete',len(m),flush=True)
        hsv=extract_features(m,'HSV');rgb=extract_features(m,'RGB')
        lbp=np.stack([extract_lbp(p) for p in m.path]).astype(np.float32)
        hog=np.stack([extract_hog(p) for p in m.path]).astype(np.float32)
        assert (hsv.shape[1],rgb.shape[1],lbp.shape[1],hog.shape[1])==(512,512,256,1764)
        hsv_l2=np.stack([l2_normalize(row) for row in hsv]).astype(np.float32)
        features={'S1':(hsv,'euclidean'),'S2':(hsv,'cityblock'),'S3':(hsv,'cosine'),'S4':(rgb,'euclidean'),'S5':(combine_feature_blocks(hsv_l2,lbp),'euclidean'),'S6':(combine_feature_blocks(hsv_l2,hog),'euclidean'),'S7':(combine_feature_blocks(hsv_l2,lbp,hog),'euclidean')}
        np.savez_compressed(out/'features'/'feature_index.npz',hsv=hsv,rgb=rgb,lbp=lbp,hog=hog,relative_paths=m.rel_path.to_numpy(dtype=str),labels=m.label.to_numpy(dtype=str),splits=m.split.to_numpy(dtype=str))
        iq=np.flatnonzero(m.split.to_numpy()=='query'); ig=np.flatnonzero(m.split.to_numpy()=='gallery'); labels=m.label.to_numpy(); rel=m.rel_path.to_numpy(); rows=[]; tops=[]; rankings=[]
        for name,(x,metric) in features.items():
            g=x[ig]; ranks=[]
            for qi in iq:
                order,ds,ms=retrieve(x[qi],g,metric); ranks.append(order.astype(np.int32))
                p,r,ap,R=metric_one(order,labels[qi],labels[ig],5)
                rows.append(dict(scenario=name,query_path=rel[qi],label=labels[qi],precision_at_5=p,recall_at_5=r,average_precision=ap,relevant_in_gallery=R,search_time_ms=ms))
                for rank,pos in enumerate(order[:5],1):
                    gi=ig[pos];tops.append(dict(scenario=name,query_path=rel[qi],rank=rank,result_path=rel[gi],result_label=labels[gi],distance=float(ds[pos]),relevant=bool(labels[gi]==labels[qi])))
            rankings.append(np.stack(ranks));print(name,'complete',flush=True)
        np.savez_compressed(out/'features'/'full_rankings.npz',scenario=np.array(list(features)),query_paths=np.array(rel[iq],dtype=str),gallery_paths=np.array(rel[ig],dtype=str),gallery_positions=np.stack(rankings))
        q=pd.DataFrame(rows); top=pd.DataFrame(tops); q.to_csv(out/'per_query.csv',index=False);top.to_csv(out/'top5_all_queries.csv',index=False)
        cols=['precision_at_5','recall_at_5','average_precision','search_time_ms']
        summary=q.groupby('scenario',sort=False)[cols].mean().reset_index().rename(columns={'average_precision':'mAP','search_time_ms':'mean_search_time_ms'})
        summary['delta_mAP_vs_S1']=summary.mAP-summary.mAP.iloc[0];summary.to_csv(out/'summary_7_scenarios.csv',index=False)
        perclass=q.groupby(['scenario','label'],sort=False)[cols].mean().reset_index().rename(columns={'average_precision':'mean_AP'});perclass.to_csv(out/'per_class.csv',index=False)
        pivot=q.pivot(index='query_path',columns='scenario',values='average_precision').sort_index(); rng=np.random.default_rng(42); samples=rng.integers(0,len(pivot),size=(3000,len(pivot)))
        boots=[]
        for name in ('S5','S6','S7'):
            diff=(pivot[name]-pivot.S1).to_numpy(); low,high=np.percentile(diff[samples].mean(axis=1),[2.5,97.5]);boots.append(dict(comparison=f'{name}-S1',delta_mAP=diff.mean(),ci95_low=low,ci95_high=high,bootstrap_repetitions=3000,seed=42))
        pd.DataFrame(boots).to_csv(out/'bootstrap_paired_3000.csv',index=False)
        for col in ['mAP','precision_at_5','recall_at_5']:
            fig,ax=plt.subplots(figsize=(8,4)); ax.bar(summary.scenario,summary[col]*100);ax.set_ylabel(col+' (%)');ax.grid(axis='y',alpha=.2);fig.tight_layout();fig.savefig(out/'figures'/f'{col}.png',dpi=160);plt.close(fig)
        matrix=perclass.pivot(index='label',columns='scenario',values='mean_AP');fig,ax=plt.subplots(figsize=(8,4));im=ax.imshow(matrix*100);ax.set_xticks(range(7),matrix.columns);ax.set_yticks(range(5),matrix.index);fig.colorbar(im,ax=ax,label='Mean AP (%)');fig.tight_layout();fig.savefig(out/'figures'/'mean_AP_by_class.png',dpi=160);plt.close(fig)
        print(summary.to_string(index=False),flush=True)
        import cv2, scipy, skimage, PIL
        status={'status':'completed','seed':42,'dataset_sha256':hashlib.sha256(dataset.read_bytes()).hexdigest(),'raw_count':sum(counts.values()),'duplicates':len(dup),'unique':len(m),'phash_pairs':len(near),'query':len(iq),'gallery':len(ig),'python':platform.python_version(),'dependencies':{m.__name__:m.__version__ for m in [np,pd,cv2,scipy,skimage,PIL,matplotlib]}}
        (out/'status.json').write_text(json.dumps(status,indent=2))

if __name__=='__main__':
    root=Path(__file__).resolve().parent.parent
    p=argparse.ArgumentParser();p.add_argument('--dataset',type=Path,default=root/'data/Mendeley_Batik_Dataset.zip');p.add_argument('--results',type=Path,default=root/'results');a=p.parse_args();run(a.dataset,a.results)
