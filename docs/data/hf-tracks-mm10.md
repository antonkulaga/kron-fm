---
license: cc-by-4.0
pretty_name: kron-fm mouse track stores (mm10)
tags:
- genomics
- mouse
- epigenomics
---

# kron-fm track stores, mouse (mm10)

Functional genomics tracks of the mouse genome (assembly mm10 / GRCm38), binned to 128-base cells, as the
training targets of the kron-fm DNA model (https://github.com/antonkulaga/kron-fm).

## Stores

| folder | tracks | what it holds | source |
|---|---|---|---|
| `mm10/rna-v2-bin128` | 620 | RNA-seq signal, a plus and a minus strand track per experiment | ENCODE |
| `mm10/rna-v3-bin128` | 620 | as v2, same channels; in 38 pairs whose two strands came from different ENCODE processing runs one strand is replaced by its partner of the same run | ENCODE |
| `mm10/dnase-v2-bin128` | 436 | chromatin accessibility: 345 DNase-seq and 91 ATAC-seq tracks | ENCODE |
| `mm10/histone-core-v1-bin128` | 532 | histone ChIP-seq, fold change over control | ENCODE |
| `mm10/histone-rest-v1-bin128` | 201 | histone ChIP-seq, fold change over control | ENCODE |
| `mm10/tf-v1-bin128` | 196 | transcription factor ChIP-seq, fold change over control | ENCODE |
| `mm10/cage-fantom5-v1-bin128` | 598 | CAGE 5' end counts, a plus and a minus strand track per biosample | FANTOM5 |
| `mm10/methyl-wgbs-v1-bin128` | 85 | CpG methylation from whole-genome bisulfite sequencing | ENCODE |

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

Built from the source files with `scripts/kron_dna/prep_bigwig_binned.py` and `prep_methyl.py` of kron-fm. Every
track of every signal store was compared with its source file over all of chromosome 1; in the stores here no track
loses cells that carry signal in the source. The record of each store names the source file of each track.

## Sources and credit

- ENCODE Project Consortium data (https://www.encodeproject.org): each track's experiment and file accession are in
  the store's record. Please cite the ENCODE Consortium and the producing laboratories when you use them.
- FANTOM5 CAGE (https://fantom.gsc.riken.jp/5/), RIKEN, licensed CC BY 4.0: Lizio et al., Genome Biology 2015;
  Noguchi et al., Scientific Data 2017. One sample per biosample, the deepest.

These stores are derived data. This repository is released under CC BY 4.0; the sources' own terms apply to
the underlying measurements.
