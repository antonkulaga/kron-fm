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
| `chm13v2/k562-cage-realigned-t2t-v1-bin128` | 4 | K562 CAGE 5' ends, both strands, read counts (ENCSR000CJN) | ENCODE reads, realigned here |
| `chm13v2/k562-dnase-realigned-t2t-v1-bin128` | 2 | K562 DNase cut sites, read counts (ENCSR828ZUY) | ENCODE reads, realigned here |
| `chm13v2/k562-atac-realigned-t2t-v1-bin128` | 2 | K562 ATAC cut sites, read counts (ENCSR868FGK) | ENCODE reads, realigned here |
| `chm13v2/k562-ctcf-realigned-t2t-v1-bin128` | 2 | K562 CTCF ChIP over control (ENCSR000DWE) | ENCODE reads, realigned here |
| `chm13v2/k562-h3k4me3-realigned-t2t-v1-bin128` | 2 | K562 H3K4me3 ChIP over control (ENCSR000AKU) | ENCODE reads, realigned here |
| `chm13v2/gm12878-cage-realigned-t2t-v1-bin128` | 4 | GM12878 CAGE 5' ends, both strands, read counts (ENCSR000CKA) | ENCODE reads, realigned here |
| `chm13v2/gm12878-dnase-realigned-t2t-v1-bin128` | 2 | GM12878 DNase cut sites, read counts (ENCSR507IEF) | ENCODE reads, realigned here |
| `chm13v2/gm12878-atac-realigned-t2t-v1-bin128` | 2 | GM12878 ATAC cut sites, read counts (ENCSR095QNB) | ENCODE reads, realigned here |
| `chm13v2/gm12878-ctcf-realigned-t2t-v1-bin128` | 2 | GM12878 CTCF ChIP over control (ENCSR000DRZ) | ENCODE reads, realigned here |
| `chm13v2/gm12878-h3k4me3-realigned-t2t-v1-bin128` | 2 | GM12878 H3K4me3 ChIP over control (ENCSR000DRY) | ENCODE reads, realigned here |
| `chm13v2/hepg2-cage-realigned-t2t-v1-bin128` | 4 | HepG2 CAGE 5' ends, both strands, read counts (ENCSR000CJM) | ENCODE reads, realigned here |
| `chm13v2/hepg2-dnase-realigned-t2t-v1-bin128` | 2 | HepG2 DNase cut sites, read counts (ENCSR094FWH) | ENCODE reads, realigned here |
| `chm13v2/hepg2-atac-realigned-t2t-v1-bin128` | 2 | HepG2 ATAC cut sites, read counts (ENCSR042AWH) | ENCODE reads, realigned here |
| `chm13v2/hepg2-ctcf-realigned-t2t-v1-bin128` | 2 | HepG2 CTCF ChIP over control (ENCSR000DUG) | ENCODE reads, realigned here |
| `chm13v2/hepg2-h3k4me3-realigned-t2t-v1-bin128` | 2 | HepG2 H3K4me3 ChIP over control (ENCSR000DUF) | ENCODE reads, realigned here |
| `chm13v2/joint-<head>-realigned-t2t-v1-bin128`, `<head>` = `cage`, `dnase`, `atac`, `ctcf`, `h3k4me3` | 12 for CAGE, 6 each for the others | the three cell lines' channels of one kind in one store (K562, GM12878, HepG2 in that order), values and masks equal to the per-cell stores | ENCODE reads, realigned here |
| `chm13v2/<cell>-ctcf-realigned-t2t-v2-bin128`, `<cell>-h3k4me3-realigned-t2t-v2-bin128` (`<cell>` = `k562`, `gm12878`, `hepg2`), and `joint-ctcf-…-v2-bin128`, `joint-h3k4me3-…-v2-bin128` | 2 per cell line, 6 joint | the same ChIP channels over a smoothed control (version 2, see below); use these in place of version 1 | ENCODE reads, realigned here |
| `chm13v2/<cell>-dnase-realigned-t2t-v2-bin128` (`<cell>` = `k562`, `gm12878`, `hepg2`) and `joint-dnase-realigned-t2t-v2-bin128` | 2 per cell line, 6 joint | the same DNase channels from reads with adapters trimmed (version 2, see below); use these in place of version 1 | ENCODE reads, realigned here |
| `chm13v2/<cell>-cage-realigned-t2t-v2-bin128` (`<cell>` = `k562`, `gm12878`, `hepg2`) and `joint-cage-realigned-t2t-v2-bin128` | 4 per cell line, 12 joint | the same CAGE channels from reads with the linker taken off (version 2, see below); use these in place of version 1 | ENCODE reads, realigned here |

The ChIP source files hold the log2 ratio of ChIP over control; the store holds the ratio itself. The PRO-seq and
RNA-seq files are the consortium's `default` alignment variant.

## Realigned stores: two versions of each track, and a mask

The `realigned` stores are ENCODE reads aligned to CHM13 by us (`scripts/kron_dna/reads_t2t/` in the kron-fm
repository: bowtie2, STAR for CAGE). Each experiment is there twice. The channel named by the experiment
(`ENCSR868FGK`) holds reads placed uniquely (MAPQ 30 or more; STAR's 255 for CAGE). The channel with `multi` in its
id holds all reads, one that fits several places put at one of them at random. In duplicated sequence the unique
version is empty where signal truly is and the multi version spreads it over the copies.

- Cut-site and 5'-end tracks are whole read counts per base (the read's 5' end, no shift for Tn5), not per million.
- ChIP tracks are the ratio of ChIP to control coverage in 8-base bins, reads extended to 200 bases.
- `multi_mask.u8` is `[cells, pairs]` uint8, 1 where the two versions of a pair disagree: for counts, the larger has
  8 reads or more in the cell and over twice the smaller; for ChIP, the larger ratio is 2 or more and over twice the
  smaller. `multi_mask.json` names the pairs and gives each one's share of marked cells (over the three cell lines: CAGE 0.06 to
  0.09 %, DNase 0.44 to 1.34 %, H3K4me3 0.52 to 0.92 %, CTCF 1.61 to 2.14 %, ATAC 0.34 to 4.79 %) and its spread over chromosomes. The thresholds are our choice.
- `share.json` says the channels are not to be tied to hg38 tracks of the same experiments: those are fold
  enrichment or normalised signal of ENCODE's pipeline, another kind of value.

## ChIP version 2: a smoothed control

Version 1 divides ChIP by its control bin by bin, `(chip + 1) / (control + 1)` at 8 bases. That copies the control's
noise into the track: where the control happens to have few reads the ratio rises. Measured on 4 million random
128-base cells, a version 1 track correlates with its own control at -0.15 to -0.58, and two marks divided by the
same control (GM12878, HepG2) correlate with each other at 0.37 to 0.40.

Version 2 divides by a local background instead: per bin the largest of the control there, its mean over 1 kb and
over 10 kb, and its genome mean (`chip_ratio.py`). The alignments are the same. Against the T2T consortium's own
CHM13 ChIP tracks of the same mark in other cell lines (`chip-t2t-v1-bin128`), Pearson rises from 0.24-0.27 to
0.34-0.39 for CTCF and from 0.30-0.39 to 0.38-0.49 for H3K4me3; the correlation with the own control is -0.19 to
+0.19; the two marks sharing a control correlate at 0.19-0.20. Remaining limits: the multi-read CTCF channels still
follow their control slightly (-0.13 to -0.19), and agreement with an unrelated repressive mark (H3K9me3) is up to
+0.07 where version 1 had about -0.03. Values are on another scale than version 1 (non-zero means about 0.8
against 1.2 to 1.3). Version 1 stays in the repository for the runs trained on it.

## DNase version 2: adapters trimmed

Many DNase fragments are shorter than the reads (HepG2: 76-base reads, median fragment 98), so a read runs into
the adapter and the pair fails end-to-end alignment. Version 1 aligned the reads untrimmed and placed 39 % (HepG2),
58 % (GM12878) and 66 % (K562) of the pairs. Version 2 trims each mate's detected adapter first (fastp
`--detect_adapter_for_pe`): placed pairs 98.9 M -> 244.8 M (HepG2), 47.2 M -> 61.7 M (GM12878), 43.8 M -> 42.7 M
(K562, where trimming drops as many pairs as it rescues). The tracks show the same signal with less noise:
version 1 and 2 correlate at 0.97 to 0.995 per 128-base cell; agreement with ATAC of the same cell rises from
0.778 to 0.813 (GM12878) and 0.894 to 0.899 (HepG2) and is unchanged for K562 (0.66). Non-zero means are 20 %
higher for the HepG2 channels; the HepG2 mask marks 3.8 % of cells (version 1: 1.3 %).

## CAGE version 2: the linker taken off

ENCODE's 36-base CAGE reads start with a 9-base linker (3 library-specific bases, then CAGCAG), mostly followed by
the G the cap adds. Version 1 left the linker to the aligner's clipping: about a third of the reads then had linker
bases aligned by chance, so their 5' end lay up to 9 bases upstream, and 10 to 14 % were lost as too short. Version
2 removes the 9 bases first (`cage.sh` with `CLIP5=9`); the first aligned base is the 5' end, the cap's G clipped
where it does not match. Uniquely placed reads rise from about 65 % to 74-77 %, counts by 13 to 19 %. At 128-base
cells the two versions correlate at 0.99 and agree equally with promoter marks, so version 2 matters for per-base
use (the `ctss` tables and bigWigs behind the stores), not for training at this resolution.

## A limit of ChIP version 2: cells without data

Where neither ChIP nor control has a uniquely placed read (15 % of chr1's cells), the unique-read ChIP channel of
version 2 reads about 0.52, against 0.68 for ordinary background: no data looks mildly depleted. Version 1 had the
opposite bias (1.0 against 0.93). ENCODE's fold-change tracks are low in such places too. The mask does not mark
these cells.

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
