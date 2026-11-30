---
license: cc-by-4.0
pretty_name: kron-fm chromatin contact stores
tags:
- genomics
- hi-c
- human
- mouse
---

# kron-fm chromatin contact stores (hg38, mm10)

Chromatin contact maps at 5 kb cells out to 1 Mb, one store per biosample and assay, as training targets of the
contact heads of the kron-fm DNA model (https://github.com/antonkulaga/kron-fm).

## Stores

242 stores, one folder each: `<genome>/<assay>-<biosample>-5kb`.

| prefix | human (hg38) | mouse (mm10) | assay | source |
|---|---|---|---|---|
| `encode-` | 106 | 16 | Hi-C, one map per biosample (the deepest file) | ENCODE |
| `intact-` | 6 | 0 | intact Hi-C of six cell lines | ENCODE |
| `chiapet-<protein>-` | 87 | 5 | ChIA-PET of CTCF, POLR2A, RAD21, SMC1A | ENCODE |
| `microc-` | 3 | 1 | Micro-C | 4DN |
| `4dn-hichip-`, `4dn-plac-` | 3 | 15 | HiChIP and PLAC-seq | 4DN |

## Layout

Each store holds:

- `hic.json`: the record (source file, cell size `bin` 5000, `reach` 1000000, `diagonals` 201, normalisation).
- `chroms.parquet`: per chromosome its number of cells and the offset of its first cell.
- `contacts.f16`: `[cells, 201]` float16, little-endian. Row `i`, column `d` is the pair of cells `(i, i + d)` of one
  chromosome: observed over expected of the normalised counts. NaN marks a masked cell or a pair past the
  chromosome's end.
- `expected.f32`: the mean normalised contact per distance over unmasked pairs of the autosomes (the divisor).
- protein-centred assays (ChIA-PET, HiChIP, PLAC-seq) also hold `coverage.f32` (reads per cell) and `anchors.u8`
  with `anchors.json` (cells that are anchors of the pulled-down protein); their counts are not balanced
  (`norm` NONE), since balancing would remove the enrichment the assay measures.

## Limits

- Depth differs widely. Of the 122 `encode-` Hi-C stores, 99 (84 human, 15 mouse) have under a quarter of their
  pairs at 100 kb empty; the others are sparse and are better left out of training or scoring at 5 kb.
- One map per biosample: replicates and donors are not kept apart.
- Expected curves are taken over all autosomes read; in cell lines with large rearrangements (K562: chr9, chr22)
  pairs across a breakpoint are not treated separately.

## Sources and credit

ENCODE Project Consortium (Nature 2012; Nature 2020), https://www.encodeproject.org; 4D Nucleome (Dekker et al.,
Nature 2017; Reiff et al., Nature Communications 2022), https://data.4dnucleome.org. Only publicly released files
with a publication are included. These stores are derived data, released under CC BY 4.0; the sources' own terms
apply to the underlying measurements.
