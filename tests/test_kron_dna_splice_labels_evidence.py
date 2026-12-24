"""prep_splice_labels.py --evidence supported on a synthetic genome: only the introns of curated transcripts and of
models with RNA-seq support for all introns become labels; a site that only the transcripts left out have goes to
unknown.u8 and never to the labels; an annotation without any such note is refused; --evidence all is unchanged."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import typer

spec = importlib.util.spec_from_file_location(
    "prep_splice_labels", Path(__file__).resolve().parents[1] / "scripts" / "kron_dna" / "prep_splice_labels.py")
SL = importlib.util.module_from_spec(spec)
spec.loader.exec_module(SL)

CODE = {b: i for i, b in enumerate("ACGT")}
ALL = ("Supporting evidence includes similarity to: 2 Proteins, and 100% coverage of the annotated genomic feature "
       "by RNAseq alignments, including {n} sample{s} with support for all annotated introns")
PART = "Supporting evidence includes similarity to: 1 Protein, and 87% coverage of the annotated genomic feature by RNAseq alignments"
# transcript, strand, exons (0-based, end exclusive), note
TRANSCRIPTS = [
    ("NM_1.1", "+", [(100, 200), (300, 400), (500, 600)], None),                    # curated: introns 200-300, 400-500
    ("XM_1.1", "+", [(100, 200), (300, 400), (450, 600)], ALL.format(n=7, s="s")),  # 200-300 shared, 400-450 its own
    ("XM_2.1", "+", [(100, 200), (320, 400), (500, 600)], PART),                    # left out: 200-320, 400-500
    ("XM_3.1", "-", [(1000, 1100), (1200, 1300)], ALL.format(n=1, s="")),           # one sample
    ("XM_4.1", "+", [(2000, 2100), (2200, 2300)], None),                            # a model without a note
    ("XM_5.1", "-", [(3000, 3100), (3200, 3300)], ALL.format(n=9, s="s")),
]


def build(tmp_path, transcripts=TRANSCRIPTS):
    rng = np.random.default_rng(0)
    seq = list(rng.choice(list("ACGT"), 4000))
    for _, strand, exons, _ in TRANSCRIPTS:
        for (_, s), (e, _) in zip(exons, exons[1:]):                # the intron [s, e)
            seq[s:s + 2], seq[e - 2:e] = ("GT", "AG") if strand == "+" else ("CT", "AC")
    g = tmp_path / "genome" / "toy"
    g.mkdir(parents=True)
    np.array([CODE[c] for c in seq], dtype=np.uint8).tofile(g / "bases.u8")
    pl.DataFrame(dict(chrom=["c1"], start=[0], end=[4000], offset=[0])).write_parquet(g / "contigs.parquet")
    lines = []
    for tid, strand, exons, note in transcripts:
        attr = f'gene_id "g"; transcript_id "{tid}";' + (f' model_evidence "{note}";' if note else "")
        lines += [f"c1\tGnomon\texon\t{a + 1}\t{b}\t.\t{strand}\t.\t{attr}" for a, b in exons]
    gtf = tmp_path / "toy.gtf"
    gtf.write_text("\n".join(lines) + "\n")
    return g, gtf


def run(tmp_path, monkeypatch, name="labels", transcripts=TRANSCRIPTS, **kw):
    g, gtf = build(tmp_path / name, transcripts)
    monkeypatch.setattr(SL, "interim_dir", lambda *a: g)
    out = tmp_path / name / "store"
    SL.main(out, name="toy", gtf=gtf, split=None, **{**dict(evidence="supported", min_samples=1, curated=True), **kw})
    return out, json.loads((out / "splice.json").read_text())


def sites(path: Path) -> dict:
    a = np.fromfile(path, dtype=np.uint8)
    return {k: sorted(np.flatnonzero(a & (1 << b)).tolist()) for k, b in SL.BITS.items()}


def test_supported_keeps_curated_and_models_with_all_introns_seen(tmp_path, monkeypatch):
    out, meta = run(tmp_path, monkeypatch)
    assert sites(out / "splice.u8") == dict(donor_plus=[200, 400], acceptor_plus=[299, 449, 499],
                                            donor_minus=[1199, 3199], acceptor_minus=[1100, 3100])
    # XM_2's acceptor at 319 and XM_4's two sites: only transcripts left out have them. XM_2's donor at 200 and its
    # second intron are also on a kept transcript, so they are labels and not unknown.
    assert sites(out / "unknown.u8") == dict(donor_plus=[2100], acceptor_plus=[319, 2199], donor_minus=[], acceptor_minus=[])
    assert meta["unknown"]["sites"] == dict(donor_plus=1, acceptor_plus=2, donor_minus=0, acceptor_minus=0)
    assert meta["evidence"]["transcripts"]["curated"] == dict(kept=1, left_out=0)
    assert meta["evidence"]["transcripts"]["model_all_introns"] == dict(kept=3, left_out=0)
    assert meta["evidence"]["transcripts"]["model_rnaseq"] == dict(kept=0, left_out=1)
    assert meta["evidence"]["transcripts"]["model_other"] == dict(kept=0, left_out=1)
    assert "experimental support" in meta["definition"] and "GENCODE" not in meta["definition"]
    assert not (np.fromfile(out / "splice.u8", np.uint8) & np.fromfile(out / "unknown.u8", np.uint8)).any()


def test_more_samples_and_no_curated_move_sites_to_unknown(tmp_path, monkeypatch):
    out, meta = run(tmp_path, monkeypatch, name="five", min_samples=5)
    assert sites(out / "splice.u8")["donor_minus"] == [3199] and sites(out / "unknown.u8")["donor_minus"] == [1199]
    assert sites(out / "unknown.u8")["acceptor_minus"] == [1100]
    assert meta["evidence"]["transcripts"]["model_all_introns"] == dict(kept=2, left_out=1)
    out, meta = run(tmp_path, monkeypatch, name="nocur", curated=False)
    # the curated transcript's second acceptor (499) is also on XM_2 alone, which is left out: unknown now
    assert sites(out / "splice.u8")["acceptor_plus"] == [299, 449]
    assert sites(out / "unknown.u8")["acceptor_plus"] == [319, 499, 2199]
    assert meta["evidence"]["transcripts"]["curated"] == dict(kept=0, left_out=1)


def test_an_annotation_without_any_note_is_refused(tmp_path, monkeypatch):
    with pytest.raises(typer.Exit):
        run(tmp_path, monkeypatch, name="none", transcripts=[t[:3] + (None,) for t in TRANSCRIPTS if t[0].startswith("XM")])


def test_a_refusal_for_too_few_samples_says_so(tmp_path, monkeypatch):
    """Notes are there and none reaches the bar: the refusal names the bar and the most samples any model has, and
    does not say the file cannot tell (24 Dec: 95 species at 5 samples printed the sentence of the case above)."""
    models = [t for t in TRANSCRIPTS if t[0].startswith("XM")]
    with pytest.raises(typer.Exit) as e:
        run(tmp_path, monkeypatch, name="bar", transcripts=models, min_samples=20)
    text = str(e.value.exit_code)
    assert "at least 20 RNA-seq samples" in text and "3 models" in text and "is 9" in text
    assert "cannot tell" not in text
    with pytest.raises(typer.Exit) as e:
        run(tmp_path, monkeypatch, name="none2", transcripts=[t[:3] + (None,) for t in models])
    assert "cannot tell" in str(e.value.exit_code)


def test_all_is_unchanged(tmp_path, monkeypatch):
    out, meta = run(tmp_path, monkeypatch, name="all", evidence="all")
    assert sites(out / "splice.u8") == dict(donor_plus=[200, 400, 2100], acceptor_plus=[299, 319, 449, 499, 2199],
                                            donor_minus=[1199, 3199], acceptor_minus=[1100, 3100])
    assert not (out / "unknown.u8").exists() and "evidence" not in meta and "unknown" not in meta
