# Natural variants with measured effects, as training data (design note, 6 Dec 2026)

Draft by the builder for review (Astra) before anything is built. The owner, 6 Dec: natural variants with
expression should be in training for every animal that has them, only on high-quality genomes; the new design must
allow it, and the data is added on the go.

## 1. The idea in one paragraph

Every run today trains on one reference genome per species with tracks measured on that reference. A second kind
of supervision exists: the same assay measured in several individuals or strains whose DNA differs at known
places. We give each individual or strain its own entry in the training table: **its own DNA sequence, and its own
measured tracks as targets of the heads we already have**. The model reads the changed DNA and must predict the
changed signal. Nothing in the architecture changes; such an entry is a further genome with head stores, as the
species added on 3 Dec were. Perturbations that are not in the DNA the model reads (a factor knocked out elsewhere)
are a different problem and are out of scope here.

## 2. What an entry is made of

| Part | How it is made | Check before it trains |
|---|---|---|
| Sequence | (a) the individual's own assembly, where a high-quality one exists; or (b) the species reference with the individual's phased variants written in (SNVs and indels; one sequence per haplotype for an outbred individual, one for an inbred strain) | (a) prepared as any genome; (b) every written variant read back at its place, length change of each contig equals the sum of indels, a map from reference coordinates to the new ones kept |
| Tracks | the individual's reads aligned to its own sequence (not to the reference: a read carrying the alternative allele maps worse there), binned as every track store | the existing track screens; strand and scale as the species' reference stores, so one head serves all individuals of a species |
| Allele-specific tracks, where the individual is an F1 hybrid or phased | reads assigned to a haplotype by the variants they cover; each haplotype sequence gets its own track | share of reads assigned; signal at sites without a variant is split evenly and must not be read as allele-specific |
| Split | held-out chromosomes as for the species; in addition whole individuals or strains held out | no individual in both; relatives (a strain and its F1) on the same side |

## 3. How it trains

- The species' existing heads take the individual's tracks through the same channels (assay and tissue), so a
  channel sees many sequences. The share of windows per species stays as it is; an individual's entries take their
  share from their species' share, not from human or mouse as a whole.
- Most of an individual's genome equals the reference, so most windows teach nothing new. Windows are drawn more
  often where the individual differs from the reference near a gene or a peak (a weight from the variant map), with
  a floor so the rest is still seen.
- Optional, later: a paired loss on the difference between two haplotypes' predictions at a variant against the
  measured allelic difference. An earlier paired loss on our data (counterfactual pairs, November) gave nothing on
  held-out pairs, so this is not in the first build.

## 4. How we know it worked

- **Held-out individuals, per assay**: for sites where held-out individuals differ, the correlation across
  individuals between predicted and measured signal at that site (the "across-individual" score). Published models
  trained on references do poorly here and often get the direction wrong; that is the bar.
- **Allele-specific direction** in held-out F1 hybrids: the sign of the predicted difference between the two
  haplotypes against the measured allelic ratio, at significant sites only.
- **No harm**: the species' ordinary track scores and the variant panel must stay inside their noise.
- Our eQTL test separates no models today, so it is reported and never decides.

## 5. First data, in order (candidates; sources to be verified by the writer's list)

1. Mouse inbred strains that have their own assemblies or complete variant calls, with RNA-seq and ATAC or ChIP from
   the same strains; mouse F1 hybrids with allele-specific signal.
2. Human individuals with phased genomes and many assays per tissue (EN-TEx), then cell lines with phased genomes
   and RNA-seq.
3. Rat inbred strains; cattle and other farm animals with genotypes and RNA-seq, only where the reference is
   chromosome-level and the individuals' variants are phased or the animals inbred.

## 6. Open questions for the review

1. Own assembly against reference-plus-variants: which is the safer first build, and what breaks with each?
2. Is aligning reads to the personal sequence necessary, or is lifting reference-aligned tracks enough for RNA
   and for ATAC?
3. How should window sampling be weighted so that variant-bearing windows matter without the model learning that
   "this entry is always different here"?
4. Is the across-individual score the right primary test, and how many individuals does it need before it reads
   above noise?
5. What leaks: individuals shared between public sets, cell lines derived from one donor, strains that are
   near-identical by descent?
6. Does anything in the model's context input (a species id per entry) let it memorise an individual instead of
   reading its DNA, and should individuals of a species share one id?
