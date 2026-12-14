format: research 0.1

## Can a fine-tuned ChIP head close our transcription-factor binding gap to AlphaGenome? {#chip-binding-gap}
**State:** answered
**Answer:** Not with a head-only fine-tune on frozen frame + protein: two designs, five arms, all under the bar set before launch.
**Owner:** kron-fm/dna-trainer
**Next:** none on this line; the gap stays open for a trunk-level change — dna-builder
**Aliases:** fine-tune (1), fine-tune (2), FT(1), FT(2), chipread, cr, cr2, cr3, cr4

### Observation: AlphaGenome leads us on in-peak, cell-specific ChIP signal {#ag-leads-in-peak-chip}
**Seen in:** #kron-fm > beating AlphaGenome, the frozen ChIP track benchmark (96 held-out windows, 1,643 channels)

### Explanation: binding needs the model's own accessibility for the same allele {#binding-needs-accessibility}
**Suggested by:** ag-leads-in-peak-chip, dna-builder's brainstorm 11 Dec
**Predicts:** a ChIP head that reads predicted DNase and ATAC beats the same head without them, in peaks
**Against it would be:** the reader arm within +0.003 of its control on held-out windows
**Status:** contradicted

### Explanation: pooling to bins throws away single-base binding detail {#pooling-loses-binding-detail}
**Suggested by:** ag-leads-in-peak-chip, dna-builder 12 Dec (649525698)
**Predicts:** a 9-base single-base stage before the ChIP head's pooling lifts in-peak Pearson by +0.03 or more
**Against it would be:** the stage's gain under +0.03 in peaks with its interval
**Status:** contradicted

### Arm: let the ChIP head read predicted DNase and ATAC {#chip-reads-accessibility}
**Tests:** binding-needs-accessibility
**Change:** a reader on the ChIP-TF head over the model's own DNase and ATAC outputs; trunk and other heads frozen
**Control:** the same reader network with no accessibility input
**Would change our mind:** cell-level ChIP gain of +0.003 or more over the control, interval above zero
**State:** scored
**Runs:** <script>
**Result:** <script>
**Verdict:** contradicts — +0.0023 [+0.0016, +0.0031] after 2,500 updates, under the +0.003 line in all three rounds
**Led to:** pool-after-single-bases
**Aliases:** FT(1) arm R, rounds 1 to 3

### Arm: add a single-base stage before the ChIP head pools {#pool-after-single-bases}
**Tests:** pooling-loses-binding-detail
**Change:** a 9-base convolution at single bases on the ChIP-TF head, pooled per bin by mean and max; only it trains
**Control:** fine-tune (1)'s round-3 control head, same checkpoint, data and updates
**Would change our mind:** in-peak Pearson +0.03 or more with the interval above zero, outside peaks not lower
**State:** scored
**Runs:** <script>
**Result:** <script>
**Verdict:** contradicts — in peaks +0.004 [+0.003, +0.005], a seventh of the bar
**Led to:** pool-after-single-bases-faster
**Aliases:** FT(2) arm P, run4-P

### Arm: the single-base stage at a tenfold learning rate {#pool-after-single-bases-faster}
**Tests:** pooling-loses-binding-detail
**Change:** as pool-after-single-bases, head learning rate 4e-4 instead of 4e-5
**Control:** fine-tune (1)'s round-3 control head
**Would change our mind:** as pool-after-single-bases
**State:** scored
**Runs:** <script>
**Result:** <script>
**Verdict:** contradicts — in peaks +0.010 [+0.008, +0.011], a third of the bar, still rising slowly at 2,500 updates
**Led to:** stop
**Aliases:** FT(2) arm P2, run4-P2

## Do splice-site labels from 686 more species improve splice-site prediction in human? {#splice-labels-more-species}
**State:** open
**Owner:** kron-fm/dna-trainer
**Next:** score the two head-only arms on the splice benchmark — dna-builder; read both full runs at 30k — dna-trainer
**Aliases:** splice16, 691-species restart, splice head species

### Observation: our splice head trains on human and mouse only, while the gene and frame heads see hundreds of species {#splice-head-two-species}
**Seen in:** the run manifests, found 13 Dec (dna-builder 649641658); #kron-fm > splice head species

### Observation: AlphaGenome leads us on gene structure in mammals and birds {#ag-leads-gene-structure}
**Seen in:** the HMM gene-structure panel, 9 species (beluga, kestrel, shrew, quail), 13 Dec

### Explanation: more species' splice labels teach the head what a splice site looks like in general {#more-species-teach-splice}
**Suggested by:** splice-head-two-species, ag-leads-gene-structure
**Predicts:** the head trained with 686 more species scores higher on held-out human chr8/9 splice sites than the human + mouse head
**Against it would be:** human held-out splice AP within noise of the human + mouse head
**Status:** untested

### Arm: retrain only the splice head with the extra species {#splice-head-more-species}
**Tests:** more-species-teach-splice
**Change:** the splice head alone trains 3,000 steps on frozen frame + protein 330k with 691 species' labels added
**Control:** the same head, steps and seed on human + mouse only
**Would change our mind:** human chr8/9 splice average precision no higher than the control's
**State:** running
**Runs:** <script>
**Result:** <script>
**Verdict:**
**Led to:**
**Aliases:** F691 (arm), F (control), st330

### Arm: add the extra species to the full runs at 26k {#full-runs-more-species}
**Tests:** more-species-teach-splice
**Change:** both full runs (32 bp and 64 bp) continue from 26k with the splice head on 686 more species
**Control:** each run's own 26k checkpoint and its earlier trend
**Would change our mind:** human held-out splice AP and gene F1 at 30k no better than the trend from 10k to 26k predicts
**State:** running
**Runs:** <script>
**Result:** <script>
**Verdict:**
**Led to:**
**Aliases:** C16, 32full, 64full, scratch32full, scratch64full
