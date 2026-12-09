"""A second missense test, far larger than ClinVar's: the human deep mutational scans of ProteinGym, placed on the
genome through the coding universe (prep_coding_universe.py), so our DNA model can score them.

    uv run python scripts/kron_dna/prep_dms_test.py build PROTEINGYM_DIR UNIVERSE_DIR [--per-assay 500]
    uv run python scripts/kron_dna/prep_dms_test.py report UNIVERSE_DIR FIT_DIR

PROTEINGYM_DIR holds ``DMS_substitutions.csv`` (the list of assays) and the assays' tables (``mutant``,
``DMS_score``, ``DMS_score_bin``) anywhere below it. ``build`` keeps the human assays whose assayed sequence is one
of the universe's translations, or a stretch of one (the UniProt name first, else any transcript), and of their
single substitutions those one base change can make; of several base changes that make the same substitution, the
first. It writes ``UNIVERSE_DIR/dms/sample.parquet`` (the universe's columns, ``id``, ``assay``, ``dms_score``,
``label``: 1 where the assay calls the variant unfit, the sense of ClinVar's pathogenic) and ``sample.vcf``, laid out
as ClinVar's, which ``kron-dna genome-clinvar --vcf ... --per-class 0`` scores; ``assays.parquet`` says what became
of each assay.

``report`` reads a ``missense_fit.py`` run whose TEST table was that VCF's scores (``FIT_DIR/test_scores.parquet``)
and gives, per score, the mean over assays of the AUROC against the assay's own call and of the absolute Spearman
correlation with its measured value, with an interval over resampled assays: ``FIT_DIR/dms_report.csv`` and, per
assay, ``dms_by_assay.csv``. An assay measures one function of one protein in one cell system; only the mean over
many says something about a predictor.
"""
from __future__ import annotations

import importlib.util
import json
import re
import time
from pathlib import Path

import numpy as np
import polars as pl
import typer

app = typer.Typer(add_completion=False)
MUTANT = re.compile(r"^([A-Z])(\d+)([A-Z])$")


def locate(target: str, name: str, proteins: pl.DataFrame) -> tuple[str, int] | None:
    """(transcript, offset) of the first translation that contains ``target``, those whose protein name ends in
    ``|name`` first; ``None`` when none does. Residue i (0-based) of the target is residue offset + i there."""
    rows = list(proteins.select("transcript", "protein", "sequence").iter_rows())
    for mine in (True, False):
        for tid, prot, seq in rows:
            if (str(prot).split("|")[-1] == name) == mine:
                at = seq.find(target)
                if at >= 0:
                    return tid, at
    return None


def singles(assay: pl.DataFrame) -> pl.DataFrame:
    """The single substitutions of an assay's table: wt, position (0-based in the assayed sequence), mt, dms_score,
    label (1 = the assay's call is unfit)."""
    rows = []
    for mutant, score, fit in assay.select("mutant", "DMS_score", "DMS_score_bin").iter_rows():
        m = MUTANT.match(mutant or "")
        if m and score is not None and fit is not None:
            rows.append((m.group(1), int(m.group(2)) - 1, m.group(3), float(score), 1 - int(fit)))
    return pl.DataFrame(rows, schema=dict(wt=pl.String, at=pl.Int32, mt=pl.String, dms_score=pl.Float64, label=pl.Int8),
                        orient="row")


@app.command()
def build(proteingym: Path, universe: Path, per_assay: int = typer.Option(500, help="variants kept per assay, by "
                                                                                       "seed (0: all)"),
          seed: int = 0, tag: str = "dms") -> None:
    spec = importlib.util.spec_from_file_location("prep_coding_universe", Path(__file__).with_name("prep_coding_universe.py"))
    cu = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cu)
    proteins = pl.read_parquet(universe / "proteins.parquet")
    chrom_of = dict(proteins.select("transcript", "chrom").iter_rows())
    listing = pl.read_csv(proteingym / "DMS_substitutions.csv", infer_schema_length=None).filter(pl.col("taxon") == "Human")
    files = {p.name: p for p in proteingym.rglob("*.csv") if p.name != "DMS_substitutions.csv"}
    parts, fate = [], []
    for a in listing.iter_rows(named=True):
        row = dict(assay=a["DMS_id"], uniprot=a["UniProt_ID"], transcript=None, offset=None, singles=0, placed=0, kept=0)
        fate.append(row)
        where = locate(a["target_seq"], a["UniProt_ID"], proteins)
        if where is None or a["DMS_filename"] not in files:
            continue
        row["transcript"], row["offset"] = where
        s = singles(pl.read_csv(files[a["DMS_filename"]], infer_schema_length=None))
        row["singles"] = s.height
        u = (pl.scan_parquet(universe / "annotated" / f"{chrom_of[where[0]]}.parquet")
             .filter(pl.col("transcript").cast(pl.String) == where[0], pl.col("kind").cast(pl.String) == "missense")
             .with_columns(pl.col("chrom").cast(pl.String), pl.col("transcript").cast(pl.String),
                           pl.col("kind").cast(pl.String)).collect())
        d = (u.join(s.with_columns(residue=pl.col("at") + where[1]).drop("at"), on=["residue", "wt", "mt"], how="inner")
             .sort("g", "alt").unique(["residue", "mt"], keep="first", maintain_order=True)
             .with_columns(assay=pl.lit(a["DMS_id"])))
        row["placed"] = d.height
        if per_assay and d.height > per_assay:
            d = d.sample(per_assay, seed=seed).sort("g", "alt")
        row["kept"] = d.height
        if d.height:
            parts.append(d)
    out = universe / tag
    out.mkdir(exist_ok=True)
    pl.DataFrame(fate, schema_overrides=dict(transcript=pl.String, offset=pl.Int64)).write_parquet(out / "assays.parquet")
    s = pl.concat(parts)
    twice = s.height
    s = s.unique(["chrom", "pos", "ref", "alt"], keep="first", maintain_order=True)   # one assay per variant
    s = s.sort("chrom", "pos", "alt").with_columns(id=pl.format("d{}", pl.int_range(pl.len())))
    s.write_parquet(out / "sample.parquet")
    cu.write_vcf(s, dict(proteins.select("transcript", "gene").iter_rows()), out / "sample.vcf")
    note = dict(written=time.strftime("%Y-%m-%d %H:%M:%S %Z"), human_assays=listing.height,
                assays_placed=sum(r["kept"] > 0 for r in fate), per_assay=per_assay, seed=seed, rows=s.height,
                in_a_second_assay_and_dropped=twice - s.height, unfit=int((s["label"] == 1).sum()),
                fit=int((s["label"] == 0).sum()), proteins=s["transcript"].n_unique())
    (out / "sample.json").write_text(json.dumps(note, indent=1))
    typer.echo(json.dumps(note))


def by_assay(t: pl.DataFrame, scores: dict[str, int], least: int = 20) -> pl.DataFrame:
    """Per assay and score: AUROC against ``label`` and absolute Spearman with ``dms_score``. ``scores``: column ->
    +1 where a higher value means more damaging, -1 where a lower one does. Assays with fewer than ``least`` rows of
    a score, or with one class only, are passed over."""
    from scipy.stats import spearmanr

    from kron_dna.variants import auroc

    rows = []
    for (assay,), d in t.group_by(["assay"], maintain_order=True):
        for col, sign in scores.items():
            ok = d[col].is_not_null() & d[col].is_not_nan()
            v, y, m = d[col].filter(ok).to_numpy().astype(np.float64), d["label"].filter(ok).to_numpy(), d["dms_score"].filter(ok).to_numpy()
            if len(v) < least:
                continue
            a = auroc(-sign * v, y)
            if a is not None:
                rows.append(dict(assay=assay, score=col, n=len(v), auroc=a, spearman=abs(float(spearmanr(v, m).statistic))))
    return pl.DataFrame(rows)


def over_assays(per: pl.DataFrame, n_boot: int = 1000, seed: int = 0) -> pl.DataFrame:
    """Per score: the mean over assays of each measure, with a percentile interval over resampled assays."""
    rng, rows = np.random.default_rng(seed), []
    for (score,), d in per.group_by(["score"], maintain_order=True):
        row = dict(score=score, assays=d.height, variants=int(d["n"].sum()))
        for m in ("auroc", "spearman"):
            v = d[m].to_numpy()
            boot = v[rng.integers(0, len(v), (n_boot, len(v)))].mean(1)
            row.update({m: float(v.mean()), f"{m}_lo": float(np.quantile(boot, .025)), f"{m}_hi": float(np.quantile(boot, .975))})
        rows.append(row)
    return pl.DataFrame(rows)


@app.command()
def report(universe: Path, fit: Path, tag: str = "dms", n_boot: int = 1000) -> None:
    s = pl.read_parquet(universe / tag / "sample.parquet").select("chrom", "pos", "ref", "alt", "assay", "dms_score")
    t = pl.read_parquet(fit / "test_scores.parquet").join(s, on=["chrom", "pos", "ref", "alt"], how="inner")
    scores = {c: 1 for c in t.columns if " / " in c} | {"llr": -1, "alphamissense": 1, "revel": 1}
    per = by_assay(t, scores)
    per.write_csv(fit / "dms_by_assay.csv")
    total = over_assays(per, n_boot)
    total.write_csv(fit / "dms_report.csv")
    with pl.Config(tbl_rows=-1, tbl_width_chars=200, fmt_str_lengths=60):
        typer.echo(str(total))


if __name__ == "__main__":
    app()
