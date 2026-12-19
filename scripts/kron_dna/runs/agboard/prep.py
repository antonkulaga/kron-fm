"""(11 Dec, Anton 649068710) AlphaGenome rows for the board, read as the board reads ours:
- alphagenome-folds: fold-1's chr8 rows + fold-3's chr9 rows merged into one prediction set (the fair chr8/9 read)
- binding on D's 20,000 sites (asb20k), as report_one.sh does for our models"""
import json, os, shutil, numpy as np, polars as pl
B = os.environ["KRON_DNA_BENCH"]   # the scratch folder of the benchmarks; its sibling <B>-build holds the builds
A = f"{B}-build/agvar"; C = f"{B}/agboard"; K = ["chrom", "pos", "ref", "alt"]
def merge(test):
    out = f"{C}/{test}/pred/alphagenome-folds"; shutil.rmtree(out, ignore_errors=True); os.makedirs(out)
    S, R, L = [], [], []
    for lab, ch in (("alphagenome-fold-1-chr8", "chr8"), ("alphagenome-fold-3-chr9", "chr9")):
        d = f"{A}/{test}/pred/{lab}"; s = pl.read_parquet(f"{d}/sites.parquet").with_row_index("i").filter(pl.col("chrom") == ch)
        i = s["i"].to_numpy(); S.append(s.drop("i")); R.append(np.load(f"{d}/ref.npy", mmap_mode="r")[i]); L.append(np.load(f"{d}/alt.npy", mmap_mode="r")[i])
    s = pl.concat(S); s = s.with_columns(pl.Series("site", np.arange(s.height))) if "site" in s.columns else s
    s.write_parquet(f"{out}/sites.parquet"); np.save(f"{out}/ref.npy", np.concatenate(R)); np.save(f"{out}/alt.npy", np.concatenate(L))
    shutil.copy(f"{A}/{test}/pred/alphagenome-fold-1-chr8/index.json", f"{out}/index.json"); print(test, "folds rows", s.height)
for t in ("asb", "har", "mfass", "eqtl"):
    os.makedirs(f"{C}/{t}/pred", exist_ok=True); merge(t)
d = pl.read_parquet(f"{B}/eval2080/vb/asb-D-328000/pred/D-328000/sites.parquet").select(K)
for lab, src in (("alphagenome-all-folds", f"{A}/asb/pred/alphagenome-all-folds"), ("alphagenome-folds", f"{C}/asb/pred/alphagenome-folds")):
    dst = f"{C}/asb20k/pred/{lab}"; shutil.rmtree(dst, ignore_errors=True); os.makedirs(dst)
    s = pl.read_parquet(f"{src}/sites.parquet").with_row_index("i"); j = s.join(d, on=K, how="inner").sort("i"); i = j["i"].to_numpy()
    for f in ("ref.npy", "alt.npy"): np.save(f"{dst}/{f}", np.load(f"{src}/{f}", mmap_mode="r")[i])
    j = j.drop("i"); j = j.with_columns(pl.Series("site", np.arange(len(i)))) if "site" in j.columns else j
    j.write_parquet(f"{dst}/sites.parquet"); shutil.copy(f"{src}/index.json", f"{dst}/index.json"); print(lab, "asb20k rows", len(i))
