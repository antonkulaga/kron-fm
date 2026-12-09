"""Does our DNA model add to a protein model on missense variants? A small fit on frozen inputs, trained on a
frequency-based weak-label sample (prep_coding_universe.py sample) and read on ClinVar.

    uv run python scripts/kron_dna/missense_fit.py TRAIN.parquet TEST.parquet OUT_DIR --universe DIR --llr DIR \
        --run KEY [--flags FLAGS.parquet]

TRAIN and TEST are the score tables of ``kron-dna genome-clinvar --per-class 0 --codon-store ...`` (TRAIN on the
sample's VCF, TEST on ClinVar's), both with the same ``--run``; KEY is that run's name in their columns. DIR of
``--universe`` is the coding universe (its ``annotated/``), which gives each variant its transcript, residue and
amino acids; DIR of ``--llr`` is protein_llr.py's output. Only missense rows of the universe with a protein-model
value are read; the counts say how many that leaves.

The inputs are added in groups, so each step's gain is seen:

    a  protein      the protein model's log-odds of the substitution
    b  + codon      the two amino acids (one-hot), and the change of our codon head's prediction at the codon
    c  + DNA        every other score of our model in the table (masked marginal, splice and track changes), and
                    the distance to a splice site

Two fits per group: a logistic regression and gradient-boosted trees (scikit-learn, defaults but for the seed). The
number that counts is c - a on ClinVar rows the model never saw: its paired bootstrap interval is in ``gain.csv``.
``report.csv`` has every (subset, inputs, fit) with its AUROC and interval, beside the protein model alone,
AlphaMissense and REVEL on the same rows. Subsets: all, the chromosomes held out of training, each boolean column
of ``--flags`` (chrom, pos, ref, alt + the columns), and the weak labels of a fifth of the sample's transcripts set
aside from the fit.
"""
from __future__ import annotations

import json
import time
import zlib
from pathlib import Path

import numpy as np
import polars as pl
import typer

AA = "ACDEFGHIKLMNPQRSTVWY"
GROUPS = ["a protein", "b + codon", "c + DNA"]
FITS = ["logistic", "boosted trees"]


def lookup(llr: np.ndarray, index: pl.DataFrame, transcript: list[str], residue: np.ndarray, mt: list[str],
           alphabet: str = AA) -> np.ndarray:
    """The protein model's value of each (transcript, residue, mt); NaN outside the table."""
    first = dict(zip(index["transcript"].to_list(), zip(index["first"].to_list(), index["residues"].to_list())))
    col = {a: i for i, a in enumerate(alphabet)}
    out = np.full(len(transcript), np.nan, dtype=np.float32)
    for i, (t, r, m) in enumerate(zip(transcript, residue.tolist(), mt)):
        f = first.get(t)
        if f is not None and 0 <= r < f[1] and m in col:
            out[i] = llr[f[0] + r, col[m]]
    return out


def located(scores: pl.DataFrame, universe: Path) -> pl.DataFrame:
    """The score table's rows that are missense in the universe, with transcript, residue, wt, mt, alphamissense,
    revel (one row per variant: the first transcript in the universe's order)."""
    want = scores.select("chrom", "pos", "ref", "alt").unique()
    u = (pl.scan_parquet(universe / "annotated" / "*.parquet")
         .filter(pl.col("kind").cast(pl.String) == "missense")
         .select(pl.col("chrom").cast(pl.String), "pos", "ref", "alt", pl.col("transcript").cast(pl.String),
                 "residue", "wt", "mt", "alphamissense", "revel")
         .join(want.lazy().with_columns(pl.col("pos").cast(pl.Int64)), on=["chrom", "pos", "ref", "alt"], how="semi")
         .collect().unique(["chrom", "pos", "ref", "alt"], keep="first", maintain_order=True))
    return scores.with_columns(pl.col("pos").cast(pl.Int64)).join(u, on=["chrom", "pos", "ref", "alt"], how="inner")


def features(d: pl.DataFrame, key: str) -> dict[str, tuple[np.ndarray, list[str]]]:
    """The input matrix of each group (and its column names) from a located table with an ``llr`` column."""
    codon = [c for c in d.columns if c.startswith(f"{key}:codon-delta")]
    dna = [c for c in d.columns if (c == key or c.startswith(f"{key}:") or c.startswith(f"{key}@")) and c not in codon]
    hot = lambda col: (np.array(d[col].to_list())[:, None] == np.array(list(AA))[None, :]).astype(np.float32)
    num = lambda cols: d.select([pl.col(c).cast(pl.Float32) for c in cols]).to_numpy() if cols else np.zeros((d.height, 0), np.float32)
    a = d["llr"].to_numpy().astype(np.float32)[:, None]
    b = np.concatenate([a, hot("wt"), hot("mt"), num(codon)], 1)
    dist = np.log1p(d["distance to splice site"].to_numpy().astype(np.float32))[:, None] if "distance to splice site" in d.columns \
        else np.zeros((d.height, 0), np.float32)
    c = np.concatenate([b, num(dna), dist], 1)
    names_b = ["llr"] + [f"wt {x}" for x in AA] + [f"mt {x}" for x in AA] + codon
    return {GROUPS[0]: (a, ["llr"]), GROUPS[1]: (b, names_b),
            GROUPS[2]: (c, names_b + dna + (["log distance to splice site"] if dist.shape[1] else []))}


def fit_predict(kind: str, x: np.ndarray, y: np.ndarray, others: list[np.ndarray], seed: int) -> list[np.ndarray]:
    """P(damaging) on each of ``others`` from a fit of ``kind`` on (x, y)."""
    if kind == "logistic":
        from sklearn.linear_model import LogisticRegression

        mu, sd = np.nanmean(x, 0), np.nanstd(x, 0) + 1e-6
        z = lambda v: np.nan_to_num((v - mu) / sd)
        m = LogisticRegression(max_iter=2000).fit(z(x), y)
        return [m.predict_proba(z(o))[:, 1] for o in others]
    from sklearn.ensemble import HistGradientBoostingClassifier

    m = HistGradientBoostingClassifier(random_state=seed).fit(x, y)
    return [m.predict_proba(o)[:, 1] for o in others]


def set_aside(transcripts: list[str], fraction: float = 0.2) -> np.ndarray:
    """True for the rows of the transcripts set aside from the fit (by a hash of the name, so it holds across runs)."""
    return np.array([zlib.crc32(t.encode()) % 1000 < fraction * 1000 for t in transcripts])


def paired_gain(p_c: np.ndarray, p_a: np.ndarray, y: np.ndarray, n: int, seed: int) -> tuple[float | None, list[float] | None]:
    """AUROC of c minus AUROC of a on the same rows, with a percentile interval over resamples of the rows."""
    from kron_dna.variants import auroc

    both = (auroc(-p_c, y), auroc(-p_a, y))
    if None in both:
        return None, None
    rng, v = np.random.default_rng(seed), []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        g = (auroc(-p_c[i], y[i]), auroc(-p_a[i], y[i]))
        if None not in g:
            v.append(g[0] - g[1])
    return both[0] - both[1], ([float(np.quantile(v, .025)), float(np.quantile(v, .975))] if v else None)


def main(train: Path, test: Path, out: Path, universe: Path = typer.Option(...), llr: Path = typer.Option(...),
         run: str = typer.Option(..., help="the run's name in the score tables' columns"),
         flags: Path | None = typer.Option(None, help="chrom, pos, ref, alt + boolean columns: further test subsets"),
         n_boot: int = 1000, seed: int = 0) -> None:
    from kron_dna.variants import auroc, bootstrap_ci

    values = np.load(llr / "llr.f16.npy", mmap_mode="r")
    index = pl.read_parquet(llr / "index.parquet")
    alphabet = json.loads((llr / "llr.json").read_text()).get("alphabet", AA)
    counts, tables = {}, {}
    for name, path in (("train", train), ("test", test)):
        raw = pl.read_parquet(path)
        d = located(raw, universe)
        d = d.with_columns(llr=pl.Series(lookup(values, index, d["transcript"].to_list(), d["residue"].to_numpy(),
                                                d["mt"].to_list(), alphabet)))
        counts[name] = dict(scored=raw.height, missense_in_the_universe=d.height,
                            with_a_protein_value=int(d["llr"].is_not_nan().sum()))
        tables[name] = d.filter(pl.col("llr").is_not_nan())
    tr, te = tables["train"], tables["test"]
    if flags is not None:
        f = pl.read_parquet(flags).with_columns(pl.col("pos").cast(pl.Int64))
        te = te.join(f, on=["chrom", "pos", "ref", "alt"], how="left")
        extra = [c for c in f.columns if f[c].dtype == pl.Boolean]
    else:
        extra = []
    aside = set_aside(tr["transcript"].to_list())
    y_tr, y_te = tr["label"].to_numpy().astype(int), te["label"].to_numpy().astype(int)
    subsets = {"ClinVar, all": np.ones(te.height, bool),
               "ClinVar, held-out chromosomes": te["held_out"].to_numpy().astype(bool)}
    subsets.update({f"ClinVar, {c}": te[c].fill_null(False).to_numpy() for c in extra})
    f_tr, f_te = features(tr, run), features(te, run)
    pred: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}
    for g in GROUPS:
        for kind in FITS:
            t0 = time.time()
            pred[g, kind] = tuple(fit_predict(kind, f_tr[g][0][~aside], y_tr[~aside], [f_te[g][0], f_tr[g][0][aside]], seed))
            typer.echo(f"{g}, {kind}: {f_tr[g][0].shape[1]} inputs, {time.time() - t0:.0f} s")
    rows, gains = [], []

    def row(subset, inputs, fit, score, y):
        v = auroc(score, y)
        ci = bootstrap_ci(auroc, score, y, n=n_boot, seed=seed) if v is not None and n_boot else None
        rows.append(dict(subset=subset, inputs=inputs, fit=fit, pathogenic=int((y == 1).sum()), benign=int((y == 0).sum()),
                         auroc=v, lo=ci[0] if ci else None, hi=ci[1] if ci else None))

    for subset, m in subsets.items():
        y = y_te[m]
        row(subset, "protein model alone", "-", te["llr"].to_numpy()[m], y)
        for col, label in (("alphamissense", "AlphaMissense"), ("revel", "REVEL")):
            have = m & te[col].is_not_null().to_numpy()
            row(subset, f"{label} (rows that have it)", "-", -te[col].to_numpy()[have].astype(np.float64), y_te[have])
        for (g, kind), (p, _) in pred.items():
            row(subset, g, kind, -p[m], y)
        for kind in FITS:
            d, ci = paired_gain(pred[GROUPS[2], kind][0][m], pred[GROUPS[0], kind][0][m], y, n_boot, seed)
            gains.append(dict(subset=subset, fit=kind, gain_c_minus_a=d, lo=ci[0] if ci else None, hi=ci[1] if ci else None))
    for (g, kind), (_, p) in pred.items():
        row("weak labels, transcripts set aside", g, kind, -p, y_tr[aside])
    out.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(rows).write_csv(out / "report.csv")
    pl.DataFrame(gains).write_csv(out / "gain.csv")
    te.select("chrom", "pos", "ref", "alt", "label", "held_out", "transcript", "residue", "wt", "mt", "llr",
              "alphamissense", "revel", *extra).with_columns(
        **{f"{g} / {kind}": pl.Series(p) for (g, kind), (p, _) in pred.items()}).write_parquet(out / "test_scores.parquet")
    note = dict(written=time.strftime("%Y-%m-%d %H:%M:%S %Z"), run=run, train=str(train.name), test=str(test.name),
                counts=counts, fitted_on=int((~aside).sum()), set_aside=int(aside.sum()),
                inputs={g: f_tr[g][1] for g in GROUPS}, protein_model=json.loads((llr / "llr.json").read_text()))
    (out / "fit.json").write_text(json.dumps(note, indent=1))
    with pl.Config(tbl_rows=-1, tbl_width_chars=200, fmt_str_lengths=60):
        typer.echo(str(pl.DataFrame(rows)))
        typer.echo(str(pl.DataFrame(gains)))


if __name__ == "__main__":
    typer.run(main)
