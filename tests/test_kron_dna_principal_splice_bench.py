"""principal_splice_bench: the transcript choice, the gene windows, and the pooled top-k / AP reading."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import polars as pl

spec = importlib.util.spec_from_file_location(
    "principal_splice_bench", Path(__file__).parents[1] / "scripts" / "kron_dna" / "principal_splice_bench.py")
PB = importlib.util.module_from_spec(spec)
spec.loader.exec_module(PB)


def row(kind, a, b, gene, tid, tags=(), gtype="protein_coding", ttype="protein_coding", chrom="chr3", strand="+"):
    attr = (f'gene_id "{gene}"; transcript_id "{tid}"; gene_type "{gtype}"; transcript_type "{ttype}"; '
            f'gene_name "N{gene}";' + "".join(f' tag "{t}";' for t in tags))
    return f"{chrom}\tHAVANA\t{kind}\t{a}\t{b}\t.\t{strand}\t.\t{attr}\n"


def test_one_transcript_per_protein_coding_gene_by_the_stated_order():
    lines = ["##x\n"]
    # G1: the APPRIS principal wins over a longer CCDS transcript
    lines += [row("exon", 100, 200, "G1", "T1a", ["CCDS"]), row("exon", 300, 900, "G1", "T1a", ["CCDS"]),
              row("CDS", 100, 900, "G1", "T1a", ["CCDS"]),
              row("exon", 100, 200, "G1", "T1b", ["appris_principal_2"]), row("exon", 300, 400, "G1", "T1b", ["appris_principal_2"]),
              row("exon", 500, 600, "G1", "T1b", ["appris_principal_2"])]
    # G2: no APPRIS: the complete transcript wins over an incomplete one with a longer CDS
    lines += [row("exon", 1000, 1900, "G2", "T2a", ["cds_end_NF"]), row("CDS", 1000, 1900, "G2", "T2a", ["cds_end_NF"]),
              row("exon", 1000, 1100, "G2", "T2b"), row("CDS", 1000, 1100, "G2", "T2b")]
    # not protein coding (gene or transcript): never chosen
    lines += [row("exon", 5000, 5100, "G3", "T3", gtype="lincRNA", ttype="lincRNA"),
              row("exon", 6000, 6100, "G4", "T4a", ttype="retained_intron"), row("exon", 6000, 6050, "G4", "T4b", strand="-")]
    genes, keep = PB.principal(lines)
    assert keep == {"T1b", "T2b", "T4b"}
    g = {r["gene_id"]: r for r in genes.iter_rows(named=True)}
    assert g["G1"]["introns"] == 2 and (g["G1"]["start0"], g["G1"]["end"]) == (99, 600) and g["G1"]["appris"] == 2
    assert g["G2"]["introns"] == 0 and g["G4"]["strand"] == "-" and g["G4"]["gene_name"] == "NG4"


def test_windows_tile_each_gene_and_skip_what_does_not_fit():
    W = PB.WIN
    contigs = pl.DataFrame(dict(chrom=["chr3", "chr9"], start=[0, 1000], end=[6 * W, 1000 + 3 * W], offset=[0, 6 * W]))
    bases = np.zeros(9 * W, dtype=np.uint8)
    bases[6 * W + W + 5] = 4                                             # an N on chr9
    genes = pl.DataFrame([
        dict(gene_id="A", gene_name="a", tid="t", chrom="chr3", strand="+", start0=2 * W + 10, end=2 * W + 5000, introns=3),
        dict(gene_id="B", gene_name="b", tid="t", chrom="chr3", strand="-", start0=3 * W, end=4 * W + 9, introns=3),  # 2 windows
        dict(gene_id="C", gene_name="c", tid="t", chrom="chr3", strand="+", start0=100, end=900, introns=1),          # off the contig
        dict(gene_id="D", gene_name="d", tid="t", chrom="chr9", strand="+", start0=1000 + W, end=1000 + W + 50, introns=1),  # an N
        dict(gene_id="E", gene_name="e", tid="t", chrom="chr5", strand="+", start0=W, end=W + 50, introns=1)])       # not a test chromosome
    rows, left = PB.gene_windows(genes, contigs, bases, {"chr3", "chr9"})
    assert [r["window_id"] for r in rows] == ["A_0", "B_0", "B_1"] and left == dict(off_contig=1, n_inside=1, over_cap=0)
    a = rows[0]
    assert a["end"] - a["start"] == W and a["start"] <= a["gene_start"] and a["gene_end"] <= a["end"]
    assert a["bases_offset"] == a["start"] and rows[2]["start"] == rows[1]["end"] and rows[1]["start"] <= 3 * W
    assert rows[2]["end"] >= 4 * W + 9
    rows, left = PB.gene_windows(genes, contigs, bases, {"chr3", "chr9"}, max_windows=1, seed=0)
    assert [r["gene_id"] for r in rows] == ["A"] and left["over_cap"] == 1


def test_report_reads_each_gene_on_its_strand_inside_its_span(tmp_path):
    W = PB.WIN
    rng = np.random.default_rng(0)
    win = pl.DataFrame([
        dict(window_id="A_0", chrom="chr3", start=0, end=W, bases_offset=0, gene_id="A", gene_name="a", strand="+",
             gene_start=1000, gene_end=9000),
        dict(window_id="B_0", chrom="chr3", start=W, end=2 * W, bases_offset=W, gene_id="B", gene_name="b", strand="-",
             gene_start=W + 2000, gene_end=W + 8000)])
    (tmp_path / "pred" / "perfect").mkdir(parents=True)
    (tmp_path / "pred" / "fooled").mkdir(parents=True)
    win.write_csv(tmp_path / "windows.csv")
    target = np.zeros((2, W, 4), dtype=np.uint8)
    other = np.zeros((2, W, 4), dtype=bool)
    target[0, [1500, 3000], 0] = 1                       # A: donors (+)
    target[0, [2000, 8000], 1] = 1                       # A: acceptors (+)
    target[1, [3000, 5000], 2] = 1                       # B: donors (-)
    target[1, [2500, 7000], 3] = 1                       # B: acceptors (-)
    target[0, 500, 0] = 1                                # outside A's span: not read
    other[0, 4000, 0] = True                             # another transcript's donor inside A
    np.save(tmp_path / "target_splice.npy", target)
    np.save(tmp_path / "other_sites.npy", other)
    perfect = rng.normal(size=(2, W, 4)).astype(np.float16) + 20 * target
    fooled = perfect.copy()
    fooled[0, 4000, 0] = 99                              # the model calls the other transcript's donor
    fooled[1, 3000, 0] = 99                              # a call on the wrong strand's channel: not read for B
    for lab, arr in (("perfect", perfect), ("fooled", fooled)):
        np.save(tmp_path / "pred" / lab / "splice.npy", arr)
        (tmp_path / "pred" / lab / "index.json").write_text(json.dumps(dict(label=lab, windows=[0, 1])))
    PB.report(tmp_path)
    r = pl.read_csv(tmp_path / "principal_report.csv")
    get = lambda s, site, reading: r.filter((pl.col("source") == s) & (pl.col("site") == site)
                                            & (pl.col("reading") == reading)).row(0, named=True)
    p = get("perfect", "donor", "strict")
    assert p["sites"] == 4 and p["top_k_accuracy"] == 1.0 and p["average_precision"] == 1.0 and p["bases"] == 14000
    assert p["genes"] == 2 and get("perfect", "acceptor", "strict")["top_k_accuracy"] == 1.0
    f = get("fooled", "donor", "strict")
    assert f["top_k_accuracy"] == 0.75 and f["average_precision"] < 1.0
    f2 = get("fooled", "donor", "other sites set aside")
    assert f2["top_k_accuracy"] == 1.0 and f2["average_precision"] == 1.0 and f2["bases"] == 13999
    s, y = np.array([3.0, 2.0, 1.0, 0.0]), np.array([1, 0, 1, 0])
    top, ap, k = PB.topk_and_ap(s, y)
    assert k == 2 and top == 0.5 and abs(ap - (1 + 2 / 3) / 2) < 1e-12
    # one chromosome only: the genes of the others are not read (here B moves to chr9 and is the only gene read)
    win.with_columns(chrom=pl.Series(["chr3", "chr9"])).write_csv(tmp_path / "windows.csv")
    PB.report(tmp_path, chroms="chr9")
    r9 = pl.read_csv(tmp_path / "principal_report.chr9.csv")
    row = r9.filter((pl.col("source") == "perfect") & (pl.col("site") == "donor") & (pl.col("reading") == "strict")).row(0, named=True)
    assert row["genes"] == 1 and row["sites"] == 2 and row["bases"] == 6000 and row["top_k_accuracy"] == 1.0
    assert (tmp_path / "principal_report.csv").exists()               # the whole-set report is left as it was
