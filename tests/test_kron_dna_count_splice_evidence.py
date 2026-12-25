"""count_splice_evidence.py: the transcript classes and the sites each evidence rule keeps, on a GTF written here."""
import gzip
import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "kron_dna" / "count_splice_evidence.py"
spec = importlib.util.spec_from_file_location("count_splice_evidence", SCRIPT)
CSE = importlib.util.module_from_spec(spec)
spec.loader.exec_module(CSE)

ALL = ("Supporting evidence includes similarity to: 2 Proteins, and 100% coverage of the annotated genomic feature "
       "by RNAseq alignments, including {n} sample{s} with support for all annotated introns")
PART = "Supporting evidence includes similarity to: 1 Protein, and 87% coverage of the annotated genomic feature by RNAseq alignments"


def rows(tid, strand, exons, note=None):
    attr = f'gene_id "g"; transcript_id "{tid}";' + (f' model_evidence "{note}";' if note else "")
    out = [f"c1\tx\ttranscript\t{exons[0][0]}\t{exons[-1][1]}\t.\t{strand}\t.\t{attr}"]
    return out + [f"c1\tx\texon\t{a}\t{b}\t.\t{strand}\t.\t{attr}" for a, b in exons]


def test_classify():
    assert CSE.classify("NM_1.1", None) == ("curated", 0)
    assert CSE.classify("NR_1.1", ALL.format(n=3, s="s")) == ("curated", 0)
    assert CSE.classify("XM_1.1", ALL.format(n=1, s="")) == ("model_all_introns", 1)
    assert CSE.classify("XR_1.1", ALL.format(n=12, s="s")) == ("model_all_introns", 12)
    assert CSE.classify("XM_2.1", PART) == ("model_rnaseq", 0)
    assert CSE.classify("XM_3.1", "Supporting evidence includes similarity to: 4 Proteins") == ("model_other", 0)
    assert CSE.classify("XM_4.1", None) == ("model_other", 0)
    assert CSE.classify("rna-trnA", None) == ("other", 0)


def test_count(tmp_path):
    lines = []
    lines += rows("NM_1.1", "+", [(1, 100), (201, 300), (401, 500)])                       # 2 introns, curated
    lines += rows("XM_1.1", "+", [(1, 100), (201, 300), (351, 500)], ALL.format(n=7, s="s"))  # shares intron 1
    lines += rows("XM_2.1", "-", [(1001, 1100), (1201, 1300)], PART)                        # RNA-seq, not all introns
    lines += rows("XM_3.1", "-", [(2001, 2100), (2201, 2300)], ALL.format(n=1, s=""))       # one sample
    lines += rows("XM_4.1", "+", [(3001, 3100), (3103, 3200)], ALL.format(n=9, s="s"))      # a gap of 2: no intron
    lines += rows("XR_5.1", "+", [(4001, 4100)], ALL.format(n=2, s="s"))                    # one exon
    gtf = tmp_path / "a.gtf.gz"
    with gzip.open(gtf, "wt") as f:
        f.write("#gtf-version 2.2\n" + "\n".join(lines) + "\n")
    r = CSE.count(gtf)
    assert r["transcripts"] == dict(curated=1, model_all_introns=4, model_rnaseq=1, model_other=0, other=0)
    assert r["spliced_transcripts"] == dict(curated=1, model_all_introns=2, model_rnaseq=1, model_other=0, other=0)
    assert r["spliced_models_by_sample_floor"] == {"1": 2, "5": 1, "10": 0}
    assert r["introns"] == 5
    # sites: NM 4; XM_1 adds the donor of its second intron is shared (300), its acceptor 350 is new: 1; XM_2 2; XM_3 2
    assert r["splice_sites"] == 9
    k = r["sites_kept"]
    assert k["every_transcript"] == 9 and k["curated"] == 4
    assert k["all_introns_in_1_samples"] == 6 and k["all_introns_in_5_samples"] == 4 and k["all_introns_in_10_samples"] == 0
    assert k["curated_or_all_introns_in_1_samples"] == 7 and k["curated_or_all_introns_in_5_samples"] == 5
    assert k["model_rnaseq_without_the_all_introns_phrase_only"] == 2


def test_minus_strand_site_positions(tmp_path):
    gtf = tmp_path / "m.gtf"
    gtf.write_text("\n".join(rows("XM_9.1", "-", [(11, 20), (31, 40)], ALL.format(n=3, s="s"))) + "\n")
    r = CSE.count(gtf)
    assert r["splice_sites"] == 2 and r["sites_kept"]["all_introns_in_1_samples"] == 2
