"""Audit berkas, SHA-256, pHash, dan query-gallery group-aware."""
import hashlib
import random
import re
from dataclasses import dataclass
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageOps

LABELS = ('Kawung', 'Megamendung', 'Parang', 'Sekarjagad', 'Truntum')
EXPECTED = {
    'Kawung': (626, 13, 613, 123, 490),
    'Megamendung': (390, 0, 390, 78, 312),
    'Parang': (804, 45, 759, 152, 607),
    'Sekarjagad': (339, 15, 324, 65, 259),
    'Truntum': (289, 17, 272, 54, 218),
}
IMAGE_EXTS = {'.jpg','.jpeg','.png','.bmp','.webp','.tif','.tiff'}


def label_from_path(p: Path) -> str | None:
    for part in reversed(p.parts):
        normalized = re.sub(r'[^a-z]', '', part.lower())
        matches = [l for l in LABELS if l.lower() in normalized]
        if len(matches) == 1:
            return matches[0]
    return None


def perceptual_hash(path: Path) -> int:
    """pHash 64-bit: DCT 32x32, blok frekuensi 8x8, median kecuali DC."""
    with Image.open(path) as im:
        gray = np.asarray(ImageOps.exif_transpose(im).convert('L').resize((32,32), Image.Resampling.LANCZOS), dtype=np.float32)
    dct = cv2.dct(gray)
    low = dct[:8, :8].copy()
    median = float(np.median(low.reshape(-1)[1:]))
    bits = (low > median).reshape(-1)
    result = 0
    for bit in bits:
        result = (result << 1) | int(bit)
    return result


class UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n)); self.size = [1]*n
    def find(self, i):
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i
    def union(self, a,b):
        a,b = self.find(a),self.find(b)
        if a == b: return
        if self.size[a] < self.size[b]: a,b=b,a
        self.parent[b]=a; self.size[a] += self.size[b]


def scan_and_audit(raw_dir: Path, phash_threshold: int = 5):
    """Mengembalikan tabel citra unik dan tiga tabel audit; tidak mengubah data asli."""
    raw_dir = Path(raw_dir).resolve()
    candidates = sorted((p for p in raw_dir.rglob('*') if p.is_file() and p.suffix.lower() in IMAGE_EXTS), key=lambda p:str(p).lower())
    if not candidates:
        raise FileNotFoundError(f'Tidak ada gambar pada {raw_dir}. Unduh/ekstrak ZIP dataset Mendeley terlebih dahulu.')
    rows, failures, duplicates = [], [], []
    seen_hash = {}
    label_counts = {name:0 for name in LABELS}
    for p in candidates:
        lab = label_from_path(p.relative_to(raw_dir))
        if lab is None:
            failures.append({'path':str(p),'reason':'nama folder/path tidak mengandung salah satu dari lima label'})
            continue
        try:
            with Image.open(p) as im:
                im.verify()
            sha = hashlib.sha256(p.read_bytes()).hexdigest()
            label_counts[lab] += 1
        except Exception as e:
            failures.append({'path':str(p),'reason':f'gagal membaca: {type(e).__name__}: {str(e)[:140]}'})
            continue
        if sha in seen_hash:
            original = seen_hash[sha]
            duplicates.append({'duplicate_path':str(p),'kept_path':original['path'],'label':lab,'kept_label':original['label'],'sha256':sha})
            if lab != original['label']:
                failures.append({'path':str(p),'reason':f'SHA-256 identik tetapi label berbeda: {lab} versus {original["label"]}'})
            continue
        row = {'path':str(p),'rel_path':p.relative_to(raw_dir).as_posix(),'label':lab,'sha256':sha}
        seen_hash[sha] = row
        rows.append(row)
    if not rows:
        raise RuntimeError('Audit tidak menghasilkan gambar valid.')
    unique = pd.DataFrame(rows)
    unique['phash'] = [f'{perceptual_hash(Path(p)):016x}' for p in unique.path]
    unique = unique.sort_values(['label','rel_path']).reset_index(drop=True)
    hashs = [int(s,16) for s in unique.phash]
    uf = UnionFind(len(unique))
    near = []
    for i in range(len(unique)):
        for j in range(i+1,len(unique)):
            hd = (hashs[i]^hashs[j]).bit_count()
            if hd <= phash_threshold:
                same = unique.at[i,'label'] == unique.at[j,'label']
                near.append({'file_a':unique.at[i,'rel_path'],'file_b':unique.at[j,'rel_path'],'label_a':unique.at[i,'label'],'label_b':unique.at[j,'label'],'hamming':hd,'same_label':same})
                if same:
                    uf.union(i,j)
    unique['group_id'] = [f'{unique.at[uf.find(i),"label"]}-{uf.find(i):05d}' for i in range(len(unique))]
    return unique, pd.DataFrame(duplicates,columns=['duplicate_path','kept_path','label','kept_label','sha256']), pd.DataFrame(near,columns=['file_a','file_b','label_a','label_b','hamming','same_label']), pd.DataFrame(failures,columns=['path','reason']), label_counts


def split_group_aware(unique: pd.DataFrame, seed: int = 42, strict_proposal: bool = True) -> pd.DataFrame:
    """DP subset-sum: jumlah kueri per kelas dapat tepat, tanpa memecah grup pHash."""
    unique = unique.copy()
    unique['split'] = 'gallery'
    for offset, label in enumerate(LABELS):
        idx = unique.index[unique.label == label]
        sub = unique.loc[idx]
        target = EXPECTED[label][3] if strict_proposal else int(round(len(sub)*0.2))
        groups = [(g, list(fr.index)) for g, fr in sub.groupby('group_id', sort=True)]
        random.Random(seed+offset).shuffle(groups)
        paths: list[tuple[int,...] | None] = [None]*(target+1)
        paths[0] = ()
        for i, (_, members) in enumerate(groups):
            size=len(members)
            for n in range(target,size-1,-1):
                if paths[n] is None and paths[n-size] is not None:
                    paths[n] = paths[n-size] + (i,)
        if paths[target] is None:
            if strict_proposal:
                raise ValueError(f'Kuota {target} query untuk {label} tak dapat dicapai dengan grup pHash saat ini. Audit/threshold perlu ditinjau; jangan membelah grup.')
            target = max(k for k,v in enumerate(paths) if v is not None)
        selected = {i for g in paths[target] for i in groups[g][1]}
        unique.loc[list(selected),'split'] = 'query'
    return unique


def validate_proposal_counts(manifest: pd.DataFrame, dup: pd.DataFrame, label_counts: dict):
    audits=[]
    for label in LABELS:
        lab = manifest[manifest.label==label]
        obtained=(label_counts[label], len(dup[dup.label==label]),len(lab),int((lab.split=='query').sum()),int((lab.split=='gallery').sum()))
        audits.append({'label':label, 'raw_count':obtained[0],'duplicate_count':obtained[1],'unique_count':obtained[2],'query_count':obtained[3],'gallery_count':obtained[4], 'matches_proposal':obtained==EXPECTED[label]})
    return pd.DataFrame(audits)