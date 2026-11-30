---
license: cc-by-4.0
pretty_name: kron-fm human track stores (hg38)
tags:
- genomics
- human
- epigenomics
---

# kron-fm track stores, human (hg38)

Functional genomics tracks of the human genome (assembly GRCh38 / hg38), binned to 128-base cells, as the
training targets of the kron-fm DNA model (https://github.com/antonkulaga/kron-fm).

## Stores

| folder | tracks | what it holds | source |
|---|---|---|---|
| `hg38/rnaseq-stranded-v2-bin128` | 462 | RNA-seq signal, a plus and a minus strand track per experiment | ENCODE |
| `hg38/rnaseq-stranded-v3-bin128` | 462 | as v2, same channels; in 91 pairs whose two strands came from different ENCODE processing runs one strand is replaced by its partner of the same run | ENCODE |
| `hg38/rnaseq-rest-v2-bin128` | 42 | further RNA-seq experiments, stranded pairs | ENCODE |
| `hg38/tss3-stranded-v2-bin128` | 890 | 5' end assays as stranded pairs: CAGE, RAMPAGE and PRO-cap | ENCODE |
| `hg38/tss3-stranded-v3-bin128` | 890 | as v2, same channels; one strand of one such pair replaced | ENCODE |
| `hg38/cage-fantom5-v1-bin128` | 1,198 | CAGE 5' end counts, a plus and a minus strand track per biosample | FANTOM5 |
| `hg38/dnase-biosamples-v2-bin128` | 196 | DNase-seq, one track per biosample | ENCODE |
| `hg38/dnase-rest-v2-bin128` | 303 | further DNase-seq experiments | ENCODE |
| `hg38/atac-v1-bin128` | 105 | ATAC-seq, one track per biosample, fold change over control | ENCODE |
| `hg38/chip-histone-core-v1-bin128` | 492 | histone ChIP-seq, fold change over control | ENCODE |
| `hg38/chip-histone-rest-v1-bin128` | 1,431 | further histone ChIP-seq, fold change over control | ENCODE |
| `hg38/chip-tf-v1-bin128` | 1,643 | transcription factor ChIP-seq, fold change over control | ENCODE |
| `hg38/eclip-stranded-v1-bin128` | 1,026 | eCLIP (RNA-binding proteins), stranded pairs | ENCODE |
| `hg38/splice-usage-gtex-v2-bin128` | 216 | junction reads at splice donors and acceptors, per strand, in 54 tissues | GTEx via recount3 |
| `hg38/splice-usage-local-gtex-v1-bin128` | 216 | local splice-site usage, 0 to 1: reads using a site over those using or passing over it on the same strand (sites under 10 such reads left out), per strand, in 54 tissues | GTEx junction counts from recount3 |
| `hg38/methyl-wgbs-v1-bin128` | 127 | CpG methylation from whole-genome bisulfite sequencing | ENCODE |
| `hg38/starr-wg-v1-bin128` | 6 | whole-genome STARR-seq, signal over the input library | ENCODE |
| `hg38/benchmark-rest-v1-bin128` | 9 | 8 experiments of a published track benchmark set that the stores above lack | ENCODE |

The splice store holds junction reads per million junction reads of the tissue at each donor and acceptor base,
summed per cell. It is not a usage fraction: a highly expressed gene has larger values whatever its splicing.

## Layout

Each store folder holds a record (`binned.json`, or `methyl.json` for methylation) and its tables. A table is
`[cells, tracks]` float16, little-endian, rows in cell order; it is stored as parts of one million cells
(`<table>/part-0000.f16`, ...), and `parts.json` lists the parts with their cell ranges and byte sizes. The parts
concatenated in order are the table. Cell `k` covers bases `[128 k, 128 (k + 1))` of the genome laid out as the
placed stretches of its chromosomes in the order the record's genome layout gives (`grid` in the record).

- Signal stores have two tables. `log1p` is the mean over the cell's bases of `log1p(signal)`. `target` is the mean
  of the training target: signal over the track's non-zero mean (`nonzero_mean` in the record), to the power 0.75
  for RNA-seq, with a soft square-root clip above 10. Signal is capped at the track's `log1p_scale`.
- The methylation store has `fraction` (methylated reads over all reads on the cell's CpGs; NaN where the cell has
  fewer than 5 reads) and `reads` (the read count, clipped at 60,000).

`scripts/kron_dna/hf_tracks.py pull` in the kron-fm repository fetches a store and writes its tables back whole.

## How the stores were made and checked

Built from the source files with `scripts/kron_dna/prep_bigwig_binned.py`, `prep_methyl.py`, `prep_fantom_ctss.py`
and `prep_gtex_junctions.py` of kron-fm. Every track of every signal store was compared with its source file over
all of chromosome 1; in the stores here no track loses more than 0.5 % of the cells that carry signal in the source
(the `-v2` stores replace first versions in which byte rounding had removed weak signal). The methylation store was
checked against known biology (promoters far less methylated than the genome; cell lines known to have lost
methylation lowest). The record of each store names the source file of each track.

## Limits

- Values are per 128-base cell, not per base. Missing values inside a covered chromosome read as zero.
- RNA-seq and CAGE tracks from ENCODE are built from uniquely placed reads, so recently duplicated genes show little
  or no signal however strongly they are expressed.
- GTEx libraries are unstranded: a junction's strand is the one its splice motif implies.

## Sources and credit

- ENCODE Project Consortium data (https://www.encodeproject.org): each track's experiment and file accession are in
  the store's record. Please cite the ENCODE Consortium and the producing laboratories when you use them.
- FANTOM5 CAGE (https://fantom.gsc.riken.jp/5/), RIKEN, licensed CC BY 4.0: Lizio et al., Genome Biology 2015;
  Noguchi et al., Scientific Data 2017. One sample per biosample, the deepest.
- GTEx junction counts as processed by recount3 (Wilks et al., Genome Biology 2021), open-access summary data of the
  GTEx Consortium; samples the GTEx analysis freeze kept.

These stores are derived data. This repository is released under CC BY 4.0; the sources' own terms apply to
the underlying measurements.
