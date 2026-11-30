# Reads realigned to T2T-CHM13

ENCODE reads of a cell line aligned to CHM13 v2.0, each track twice: from uniquely placed reads only, and with
multiply placed reads (one of the equally good places, at random). The tools are pinned in `pixi.toml` (two
environments: `dna` with bowtie2, samtools, fastp, deepTools; `rna` with STAR).

- `index.sh bowtie2|star X ENV FASTA_GZ`: the two indexes under `X/index/`.
- `make_selects.py X CELL DNASE ATAC CAGE CTCF:CONTROL H3K4ME3:CONTROL [CAP_PAIRS]`: the read lists of the
  experiments and the cell line's track selection.
- `cell.sh X ENV CELL DNASE ATAC CAGE CTCF CTCF_CONTROL H3K4ME3 H3K4ME3_CONTROL OUT`: fetch, align, bin, check, mask.
  It calls `cage.sh` (STAR; 5' end counts per strand), `chip.sh` (bowtie2; ChIP over control, 8-base bins) and
  `dnase.sh` (bowtie2 on pairs; cut sites = the reads' 5' ends, whole counts; `TRIM=1` for ATAC adapters).
- `split_store.sh X cell TRACKS_DIR`: one store per head from the cell line's selection, a mask each.

Known limits: deepTools writes values rounded to two decimals, so cut sites are written as whole counts, never
per million; the ChIP ratio keeps that rounding. ATAC cut sites are not shifted for the Tn5 offset.
