---
license: cc-by-4.0
pretty_name: kron-fm human track stores on T2T-CHM13
tags:
- genomics
- human
- T2T
---

# kron-fm track stores, human T2T (CHM13 v2.0)

Functional genomics tracks on the telomere-to-telomere human assembly T2T-CHM13 v2.0 (with chrY of HG002), binned
to 128-base cells, as training targets of the kron-fm DNA model (https://github.com/antonkulaga/kron-fm).

## Stores

| folder | tracks | what it holds | source |
|---|---|---|---|
| `chm13v2/chip-t2t-v1-bin128` | 44 | ChIP-seq over control for H3K27ac, H3K27me3, H3K36me3, H3K4me1, H3K4me3, H3K9me3 and CTCF in 14 cell lines | ENCODE reads realigned to CHM13 by the T2T consortium |
| `chm13v2/rna-proseq-t2t-v1-bin128` | 3 | PRO-seq on both strands and RNA-seq of the CHM13 cell line | T2T consortium |

The ChIP source files hold the log2 ratio of ChIP over control; the store holds the ratio itself. The PRO-seq and
RNA-seq files are the consortium's `default` alignment variant.

## Layout

Each store folder holds a record (`binned.json`) and its tables. A table is
`[cells, tracks]` float16, little-endian, rows in cell order; it is stored as parts of one million cells
(`<table>/part-0000.f16`, ...), and `parts.json` lists the parts with their cell ranges and byte sizes. The parts
concatenated in order are the table. Cell `k` covers bases `[128 k, 128 (k + 1))` of the genome laid out as the
placed stretches of its chromosomes in the order the record's genome layout gives (`grid` in the record).

- Signal stores have two tables. `log1p` is the mean over the cell's bases of `log1p(signal)`. `target` is the mean
  of the training target: signal over the track's non-zero mean (`nonzero_mean` in the record), to the power 0.75
  for RNA-seq, with a soft square-root clip above 10. Signal is capped at the track's `log1p_scale`.

`scripts/kron_dna/hf_tracks.py pull` in the kron-fm repository fetches a store and writes its tables back whole.

## Limits

- The three CHM13 cell-line tracks do not cover chrY (the cell line has none); the store reads it as zero, and the
  record lists it under `unobserved_contigs`. Do not train or score those tracks there.
- Inside satellite arrays every mark, H3K9me3 included, is below control in these files. We have not established
  why; treat absolute levels inside satellite arrays as unverified.
- Every track was compared with its source file over all of chromosome 1 (correlation 0.9999 or better, no cell with
  signal lost).

## Sources and credit

T2T consortium tracks as distributed for the UCSC browser assembly hs1: Gershman et al., "Epigenetic patterns in a
complete human genome", Science 2022 (doi 10.1126/science.abj5089); Nurk et al., Science 2022. The ChIP-seq reads
are ENCODE Project Consortium data. The source pages state no licence; these stores are derived data, released
under CC BY 4.0, and the sources' own terms apply to the underlying measurements.
