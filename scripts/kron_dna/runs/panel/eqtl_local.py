import polars as pl, numpy as np, os, sys
from sklearn.metrics import roc_auc_score as auc
from kron_core.paths import interim_dir   # $KRON_FM_DATA; the scratch folder is $KRON_DNA_BENCH
VB=os.environ["KRON_DNA_BENCH"]+"/eval2080/vb"; EPS=1.0
t0=pl.read_parquet(interim_dir("eval", "gtex-finemap-v1", "pairs.parquet"))
if "pos" not in t0.columns: t0=t0.rename({"position":"pos"})
def score(dirp):
    ds=[x.path for x in os.scandir(dirp+"/pred") if os.path.exists(x.path+"/index.json")]
    if not ds: return None
    d=ds[0]; s=pl.read_parquet(d+"/sites.parquet").with_row_index("at")
    mag=np.abs(np.log2((np.load(d+"/alt.npy")+EPS)/(np.load(d+"/ref.npy")+EPS))).mean(1)
    t=t0.join(s.select("chrom","pos","ref","alt","at"),on=["chrom","pos","ref","alt"]).unique(["chrom","pos","ref","alt","label"])
    y=t["label"].to_numpy(); sc=mag[t["at"].to_numpy()]; h=t["held_out"].to_numpy()
    return auc(y,sc), auc(y[h],sc[h]), len(t)
for n in sys.argv[1:]:
    r=score(f"{VB}/{n}") if os.path.isdir(f"{VB}/{n}/pred") else None
    print(n, "not merged" if r is None else "%.3f %.3f n=%d"%r, flush=True)
