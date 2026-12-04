# Reads realigned to T2T-CHM13

ENCODE reads of a cell line aligned to CHM13 v2.0, each track twice: from uniquely placed reads only, and with
multiply placed reads (one of the equally good places, at random). The tools are pinned in `pixi.toml` (two
environments: `dna` with bowtie2, samtools, fastp, deepTools; `rna` with STAR).

The genome is the environment variable `GENOME` (the prepared genome's name, default `chm13v2`), one work folder
`X` per genome: the indexes, alignments and bigWigs of a genome live under its own `X`.

- `index.sh bowtie2|star X ENV FASTA_GZ`: the two indexes under `X/index/`.
- `make_selects.py X CELL DNASE ATAC CAGE CTCF:CONTROL H3K4ME3:CONTROL [CAP_PAIRS]`: the read lists of the
  experiments and the cell line's track selection.
- `cell.sh X ENV CELL DNASE ATAC CAGE CTCF CTCF_CONTROL H3K4ME3 H3K4ME3_CONTROL OUT`: fetch, align, bin, check, mask.
  It calls `cage.sh` (STAR; 5' end counts per strand), `chip.sh` (bowtie2; ChIP over control, 8-base bins) and
  `dnase.sh` (bowtie2 on pairs; cut sites = the reads' 5' ends, whole counts; `TRIM=1` for ATAC adapters).
- `split_store.sh X cell TRACKS_DIR`: one store per head from the cell line's selection, a mask each.
- `chip_v2.sh CHIP CONTROL X ENV`, then `chip_stores_v2.sh X TRACKS_DIR CELL...`: ChIP over a smoothed control
  (`chip_ratio.py`: the control replaced by the largest of itself, its 1 kb and 10 kb means and its genome mean),
  as version 2 stores beside version 1. The plain ratio of `chip.sh` follows the control's noise (a track against
  its own control: -0.2 to -0.5 on chr20; smoothed: about -0.1), and agrees less with independently aligned
  tracks of the same mark (0.35 against 0.46 for CTCF).
- `cross_check.py marks STORE REFERENCE_STORE OUT.json --same MARK --other MARK`: each channel against tracks of the
  same mark that someone else aligned; exits 2 when a channel follows another mark more, or its own under 0.2.
  `cross_check.py pair STORE OTHER OUT.json`: two versions, or two assays of a cell line, channel by channel. Run
  one of them on every new store before it is handed over (`chip_stores_v2.sh` does, given `REF=`).
  What it does not catch: the version 1 ChIP ratio passed this gate (0.24 to 0.27 with its own mark) while it
  mirrored its control; that shows only in a track's correlation with its own control coverage:
  `cross_check.py control STORE CONTROL.bigWig OUT.json [--channel ID] [--most 0.3]`
  (needs `uv run --with pyBigWig`; on K562 CTCF it gives -0.555 for version 1 and -0.163 for version 2, multi-read
  channel, chr1). `chip_stores_v2.sh` runs it on every channel of a cell line's store against the control
  `chip_v2.sh` recorded, and stops above `CONTROL_MOST` (0.3) in absolute value. Run on the existing CHM13 stores (3 Dec):
  all 12 version 2 channels pass (-0.19 to +0.19); of the 12 version 1 channels 10 fail (-0.36 to -0.58) and the two
  K562 H3K4me3 ones pass (-0.15, -0.16). The bar is drawn from these 12 channels of one genome.
- `lift_check.py STORE OTHER_STORE CHAIN.gz OUT.json --pair ID=OTHER_ID`: a store on one assembly against a store
  on another at matching positions, through a UCSC chain file (CHM13 to hg38: `hs1ToHg38.over.chain.gz`). Cells that
  do not lie whole in one gapless block are left out and counted (CHM13 to hg38: 89.6 % of cells map). Run 3 Dec on
  the CTCF channels against ENCODE's own hg38 tracks: K562, the same experiment, 0.66 (version 1) and 0.81
  (version 2), against 0.37 for CTCF of another cell line and 0.15 for other K562 factors. Against ENCODE's hg38 fold-change
  tracks of the same experiments (five more, fetched for the check): all six unique-read channels 0.78 to 0.93 with
  their own experiment in version 2 (0.64 to 0.84 in version 1), the same mark in another cell line 0.35 to 0.61,
  the other mark 0.09 to 0.16. A different experiment of the same cell line and mark is a poor reference: GM12878
  and HepG2 CTCF gave 0.33 and 0.34 there, no more than another cell line. DNase and CAGE the same way (version 2, unique
  reads): DNase 0.80 to 0.96 with its own experiment (one replicate of it on hg38; ours merges all), another cell
  line 0.38 to 0.51; CAGE 0.79 to 0.81 with its own experiment and strand, another cell line 0.48 to 0.68, the
  opposite strand 0.02 to 0.05. Versions 1 and 2 differ by at most 0.01 there, as expected: their fixes changed
  yield and base-exactness, not the 128-base picture. Reading a store of many channels is slow
  (2 h 25 min for 12 runs against 1,643 channels; 4 min for 20 runs against 5).
- `species_chip.sh X ENV GENOME FASTA_GZ RUNS.tsv TRACKS_DIR STORE BIOSAMPLE`: histone ChIP of one tissue of one
  species from archive runs onto any prepared genome, through the same `chip.sh`, `chip_v2.sh` and store checks as
  the human cell lines (first use: liver H3K27ac and H3K4me3 of 14 mammals, Villar 2015). `prescreen.sh` aligns
  each run's first reads alone before the pool, so a foreign library is named and stops the build.
- `track_screen.py screen STORE OUT.json --work X --tag TAG [--samples SHEET] [--declare CONDITION]`: one verdict
  over every check (reads placed per pool and per run, store against source, scale, own control, gene starts,
  peaks over background, what the samples are), pass, warn or fail each; exits 2 on a failure. It is what a
  reviewer reads in place of analysing a store again: a check a reviewer finds missing is added there as a
  function with a test. A cancer line, a cell line, a diseased or treated sample fails unless the store declares
  that condition. Not built yet and said so in every record: replicate agreement before pooling, and a mark's
  identity against a related species.
- `genome_names.py FASTA.fai --name GENOME`: stops when the aligned FASTA lacks a chromosome of the prepared genome
  (other names would give a store of zeros); `cell.sh` and the store scripts call it.

The scripts run from the repository root. `cell.sh` calls the per-assay scripts from `X/code/` (a copy that a running
job is not disturbed by edits to): copy `scripts/kron_dna/reads_t2t/*.sh` there before a run, and say in the run's
notes which commit the copy was taken at. `TRACKS_DIR` is the genome's own folder (`tracks/<genome>`): the store
names do not carry the genome.

Known limits: deepTools writes values rounded to two decimals, so cut sites are written as whole counts, never
per million; the ChIP ratio keeps that rounding. ATAC cut sites are not shifted for the Tn5 offset.

What the two versions mean, and what the scripts do not do:

- "Unique" is a threshold on the aligner's confidence, not a count of placements: bowtie2 MAPQ 30 or more for
  DNase, ATAC and ChIP; STAR MAPQ 255 (one placement) for CAGE.
- Reads of all replicates and libraries of an experiment are pooled before duplicates are marked, so two
  independent fragments with the same ends in different libraries count once. For cut sites this removes somewhat
  more than per-library marking would.
- ChIP reads are aligned single-ended (the first mate of a pair) and extended to 200 bases.
- CAGE must be single-ended; `cell.sh` stops on a paired library.
- DNase and ATAC must be paired; `dnase.sh` stops on a selection with single-ended files.
- `make_selects.py` reads ENCODE records only, and its read cap takes files in accession order, so a capped
  experiment may come from fewer replicates than it has.
- In the unique version of a cut-site track each mate is filtered by its own MAPQ, so a pair with one confident and
  one doubtful mate gives one cut site.
