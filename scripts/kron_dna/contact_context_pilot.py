"""Held-out A549 contact pilot. Predict a distant contact from local contact summaries."""
import json
from pathlib import Path
import numpy as np
import polars as pl
p=Path('data/interim/contacts/hg38/encode-a549-5kb')
info=json.loads((p/'hic.json').read_text())
mat=np.memmap(p/'contacts.f16',dtype='float16',mode='r').reshape(-1,info['diagonals'])
chroms=pl.read_parquet(p/'chroms.parquet')
rng=np.random.default_rng(42)
train=[]; test=[]
for r in chroms.iter_rows(named=True):
    chrom=r['chrom']
    if chrom not in ['chr1','chr2','chr3','chr4','chr8','chr9']: continue
    a=mat[r['offset']:r['offset']+r['cells']]
    # Each endpoint is summarized solely by contacts 5-50 kb from it.
    near=np.log1p(a[:,1:11].astype(float)).mean(axis=1)
    for d in [50,100,150,200]:
        ix=np.arange(len(a)-d)
        yy=a[ix,d].astype(float)
        valid=ix[np.isfinite(yy)&np.isfinite(near[ix])&np.isfinite(near[ix+d])]
        i=rng.choice(valid,min(4000,len(valid)),replace=False)
        x=near[i]; z=near[i+d]; y=np.log1p(yy[i])
        (test if chrom in ['chr8','chr9'] else train).append((d,x,z,y))
def features(d,x,z,mode):
    D=np.broadcast_to(np.array([d==v for v in [50,100,150,200]]),(len(x),4))
    return np.column_stack([D,x,z,x*z]) if mode=='pair' else D
for mode in ['distance','pair']:
    X=np.vstack([features(d,x,z,mode) for d,x,z,y in train])
    w=np.linalg.lstsq(X,np.concatenate([y for d,x,z,y in train]),rcond=None)[0]
    for shuffle in ([False,True] if mode=='pair' else [False]):
        pred=np.concatenate([features(d,x,rng.permutation(z) if shuffle else z,mode)@w for d,x,z,y in test])
        y=np.concatenate([y for d,x,z,y in test])
        print(mode,shuffle,len(y),np.mean((pred-y)**2),np.corrcoef(pred,y)[0,1])
