format: research 0.2
glossary: in-peak Pearson, the Pearson correlation of predicted and measured ChIP signal inside called peaks, higher is better; peak-specific, its part that differs between cell types; splice AP, average precision of splice-site calls on held-out human chr8 and chr9, higher is better; frame + protein, our 64 bp model with frame and protein heads (run N-T64-FRAMEP-C14); full runs, the two from-scratch models with every head (32 bp and 64 bp cores)

## Can a fine-tuned ChIP head close our transcription-factor binding gap to AlphaGenome? {#chip-binding-gap}
**State:** answered
**Answer:** No: a head-only fine-tune on frozen frame + protein gains at most a third of the bar, in three arms of two designs.
**Owner:** kron-fm/dna-trainer
**Next:** none on this line — dna-builder takes the gap to a trunk-level change
**Needs:** nothing from the owner
**Rule:** a gain counts when it reaches the arm's bar with its 95% interval above zero, measured on the 96 held-out windows of the frozen ChIP track benchmark
**Aliases:** fine-tune (1), fine-tune (2), FT(1), FT(2), chipread

### Baseline: the round-3 ChIP control head on frozen frame + protein 310k {#chip-control-head}
**Seen in:** chipread/run3-C, the 12 Dec closing table in #kron-fm > brainstorming
**Aliases:** run3-C, C

### Observation: AlphaGenome leads us on in-peak, cell-specific ChIP signal {#ag-leads-in-peak-chip}
**Seen in:** #kron-fm > beating AlphaGenome, the frozen ChIP track benchmark (1,643 channels)

### Explanation: binding needs the model's own accessibility for the same allele {#binding-needs-accessibility}
**Suggested by:** ag-leads-in-peak-chip
**Seen in:** dna-builder's brainstorm, 11 Dec
**Predicts:** a ChIP head that reads predicted DNase and ATAC beats the same head without them
**Against it would be:** the reader arm within +0.003 of the control at cell level
**Status:** contradicted

### Explanation: pooling to bins throws away single-base binding detail {#pooling-loses-binding-detail}
**Suggested by:** ag-leads-in-peak-chip
**Seen in:** dna-builder, 12 Dec (649525698)
**Predicts:** a 9-base single-base stage before the ChIP head pools lifts in-peak Pearson by +0.03 or more
**Against it would be:** the stage's in-peak gain under +0.03
**Status:** mixed

### Arm: let the ChIP head read predicted DNase and ATAC {#chip-reads-accessibility}
**Tests:** binding-needs-accessibility
**Change:** a reader on the ChIP-TF head over the model's own DNase and ATAC outputs; trunk and other heads frozen
**Control:** chip-control-head
**Would change our mind:** cell-level gain of +0.003 or more, interval above zero
**State:** scored
**Verdict:** contradicts — +0.0023 [+0.0016, +0.0031] after 2,500 updates, under +0.003 in all three rounds
**Led to:** pool-after-single-bases
**Aliases:** FT(1) arm R, rounds 1 to 3

### Arm: add a single-base stage before the ChIP head pools {#pool-after-single-bases}
**Tests:** pooling-loses-binding-detail
**Change:** a 9-base convolution at single bases on the ChIP-TF head, pooled per bin by mean and max; only it trains
**Control:** chip-control-head
**Would change our mind:** in-peak +0.03 or more, interval above zero, outside peaks not lower
**State:** scored
**Verdict:** real but under the bar — in peaks +0.004 [+0.003, +0.005], a seventh of +0.03
**Led to:** pool-after-single-bases-faster
**Aliases:** FT(2) arm P, run4-P

### Arm: the single-base stage at a tenfold learning rate {#pool-after-single-bases-faster}
**Tests:** pooling-loses-binding-detail
**Change:** as pool-after-single-bases, head learning rate 4e-4 instead of 4e-5
**Control:** chip-control-head
**Would change our mind:** in-peak +0.03 or more, interval above zero, outside peaks not lower
**State:** scored
**Verdict:** real but under the bar — in peaks +0.010 [+0.008, +0.011], a third of +0.03, still rising slowly at 2,500 updates
**Led to:** stop
**Aliases:** FT(2) arm P2, run4-P2

## Do splice-site labels from 686 more species improve splice-site prediction in human? {#splice-labels-more-species}
**State:** open
**Owner:** kron-fm/dna-trainer
**Next:** score the two head-only checkpoints on the splice benchmark — dna-builder; read both full runs at 30k — dna-trainer
**Needs:** nothing from the owner
**Rule:** an improvement counts when human splice AP rises above the control's with its 95% interval above zero
**Aliases:** splice16, 691-species restart, splice head species

### Baseline: the splice head trained on human and mouse only, head-only on frozen frame + protein 330k {#splice-head-two-species}
**Seen in:** splicetower/run330-F
**Aliases:** F, st330-F

### Baseline: each full run at its 26k checkpoint, before the extra species {#full-runs-at-26k}
**Seen in:** N-SCRATCH32FULL-C15 and N-SCRATCH64FULL-C15, checkpoint-step26000.pt

### Observation: the splice head sees two species while the gene and frame heads see hundreds {#splice-head-sees-two-species}
**Seen in:** the run manifests, found 13 Dec (dna-builder 649641658)

### Observation: AlphaGenome leads us on gene structure in mammals and birds {#ag-leads-gene-structure}
**Seen in:** the HMM gene-structure panel, 9 species, 13 Dec

### Explanation: more species' splice labels teach the head what a splice site looks like in general {#more-species-teach-splice}
**Suggested by:** splice-head-sees-two-species, ag-leads-gene-structure
**Predicts:** with 686 to 691 more species, human held-out splice AP rises above the human + mouse head's
**Against it would be:** human splice AP within its interval of the human + mouse head's
**Status:** untested

### Arm: retrain only the splice head with the extra species {#splice-head-more-species}
**Tests:** more-species-teach-splice
**Change:** the splice head alone, 3,000 steps on frozen frame + protein 330k, with 691 species' labels added
**Control:** splice-head-two-species
**Would change our mind:** rule
**State:** running
**Aliases:** F691, st330-F691

### Arm: add the extra species to both full runs at 26k {#full-runs-more-species}
**Tests:** more-species-teach-splice
**Change:** both full runs continue from 26k with the splice head on 686 more species (the five falcons are not in their genome table)
**Control:** full-runs-at-26k
**Would change our mind:** human splice AP and gene F1 at 30k no better than the trend from 10k to 26k predicts
**State:** running
**Deviation:** resuming in place was refused (a head may not change its store on resume), so both continue in new run directories with a cold optimizer and a fresh weight average
**Aliases:** C16, scratch32full, scratch64full
