# Changes queued for the next restart of each 8 Dec run (9 Dec)
## 32bp, 8 Dec (scratch32f-h50-s2 -> s3)
- reporter store v1 -> hg38/reporter-lentimpra-v2-nohar-bin32 (HAR-leak-free, builder 4cf794a)
- mouse methylation back: --xhead-species methyl127=mm39:tracks/mm39/methyl-wgbs-from-mm10-v1-bin128
- splice usage at 32 bp: spl216:hg38/splice-usage-gtex-v2-bin32 (was bin128)
- code: dna-builder head (contains devfix, train-only, reporter fixes)
## 8bp, 8 Dec (scratch8-524-s2 -> s3)
- reporter v2-nohar
- methylation at 8 bp: methyl127 hg38 methyl-wgbs-v1-bin8 + species mm39/methyl-wgbs-from-mm10-v1-bin8 (built 9 Dec 05:11; needs the run on mm39, else mm10 methyl at 8 bp)
- splice usage at 8 bp: spl216:hg38/splice-usage-gtex-v2-bin8
- mouse -> mm39 when the mouse 8-bp stores exist on mm39
- T2T mouse (mmus_t2tmhaescv15) stores from builder 648439539: dnase-from-mm10-v2-bin32, tf-from-mm10-v1-bin32 (more coming); for a later restart, not urgent.
- (9 Dec, Anton 648465210) 32bp run: RNA (rna462b, rna42r), eCLIP, methylation at 32 bp when the builder's stores exist; histone + bench9 stay 128.
- builder 648466263: 32-bp stores building (jobs 6785028-34): rnaseq-stranded-v3-bin32, rnaseq-rest-v2-bin32, eclip-stranded-v1-bin32, methyl-wgbs-v1-bin32, mm39 methyl-wgbs-from-mm10-v1-bin32.
- builder 648496598: methyl127 hg38 bin32 ready (methyl-wgbs-v1-bin32); rna42r bin32 ready (648493348); mm39 methyl bin32 check queued; rna462/eclip building.
- mm39 methyl bin32 ready: mm39/methyl-wgbs-from-mm10-v1-bin32 (builder 648497402).
- rna462b bin32 ready: hg38/rnaseq-stranded-v3-bin32 (builder 648517769). Remaining: eclip bin32.
- (9 Dec 23:2x) builder will build 32-bp mm39 + strain RNA stores after missense step-1 tables; then rna462b -> bin32 at the next restart.
- (10 Dec 00:00) strain hepatocyte RNA at 32 bp ready: mm10_<strain>/strain-hep-rna-v1-bin32 (builder 648689590); mm39 rna 32bp still to come -> rna462b bin32 at next restart.
- (10 Dec) genome-train --progress-every N (builder f240c64): add --progress-every 100 at the next restart of each run.
- (10 Dec 03:00) mm39 RNA at 32 bp ready: mm39/rna-from-mm10-v3-bin32 (builder 648728283). With strain RNA bin32, rna462b can move to 32 bp at the next restart of 32bp 8 Dec.
## 32bp full / 64bp full at 10k (10 Dec)
- ESM-2 missense head (Anton 648861941): --xhead missense:$T/esm2-missense-v1-bin1 (builder f2b8b1a, value store, 4 ch to_A..to_T, Huber), weight above reporter's; mm39 store when built (--xhead-species missense=mm39:...). Read at 10k: Pearson vs table chr8/9; ClinVar within missense vs ESM-2 .916.
- the decoder-control path is gone; both full runs restart from their own 10k (cold optimizer), comparisons from >= 12k.
- (10 Dec 14:21) splice site usage at 1 bp with known-zero look-alikes: --xhead siteuse:$T/splice-site-usage-gtex-v1-bin1 (builder 0e4aded, 8 ch value store) at the 10k restart of both full runs; frozen-trunk arm U first, after C/S/L.
