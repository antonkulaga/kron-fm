# Ideas for a better JEPA genome model: what we tested, and what we have not

Kept by the DNA builder seat; the DNA trainer supplies the tested rows of its own runs. Started on 24 Dec 2026, after Anton asked whether such a file exists. It is a
working record: nearly every result below rests on **one training seed**, and none is a claim of the paper yet.
The sister file for KronGenome is `krongenome-ideas.md` beside this one.

The JEPA model trains a DNA encoder to predict a learned state of the measured tracks, with no heads. KronGenome
is the supervised model, which trains its heads on the tracks directly.

## How to read the tables

- **Linear readout** is the score of a ridge regression fitted on the frozen DNA encoder. **Head run** means that
  the builder trains a fresh KronGenome decoder and fresh heads on the encoder, usually with the encoder frozen.
- **Score** is the mean Pearson correlation with the measured signal on 24 held-out human tracks, on held-out
  windows of chr8 and chr9. Higher is better.
- **Difference** is the idea minus its control, paired on the same windows. The 95 % interval comes from
  resampling the windows. An interval that includes zero means that we cannot tell the two runs apart.
- **One change only?** says whether the idea is the only thing that differs between the run and its control.
  Where the answer is no, the cell names what else differs, and the row is a result about the whole recipe.
- **Gene finding** scores are means over nine test species. They have no noise estimate, so the count of species
  on which a run is ahead is the only check.
- **How well each tested row was tested** is judged in the builder's [review of 24 Dec](https://longevity-genie.zulipchat.com/#narrow/near/654588433).
- Every result has its full row, with the links to the chat posts, in the
  [table of JEPA experiments](https://longevity-genie.zulipchat.com/#narrow/near/653353309) in the JEPA topic.
- **The November 2026 rows** come from the time when the JEPA was a loss inside KronGenome training. Most of them
  measure the masked-base loss on held-out DNA in bits per base, where lower is better, and not the 24-track
  score; each of these rows names its measure inside the Score cell.
- **Embedding tests** use different scores. The builder saved biosample retrieval in
  `$SCRATCH/kron-dna-build/jepa-sample-embedding/megabase-step300000/retrieval.tsv` and lifespan results in
  `$SCRATCH/kron-dna-build/species-embedding-lifespan/{birds,mammals}-full/analysis.md`. The lifespan rows
  use sections (b) and (c), with whole orders held out unless marked as families. The outcome is log10 maximum lifespan. Within-order scores require at least five species per order.

## Tested: ideas that helped

| Idea | What was changed | Control, in full | Score | Control's score | Difference, 95 % interval | One change only? | Date |
|---|---|---|---|---|---|---|---|
| Direct heads on a later frozen megabase JEPA, interim comparison | direct heads on the all-data 1 Mb encoder at 300,000 steps | fresh heads through the decoder on the all-data 1 Mb encoder at 150,000 steps, both scored at 30,000 head updates on the same 24 human tracks | 0.6489 | 0.5984 | +0.0506, +0.0336 to +0.0691 | no, encoder age and route both changed. The result describes the combination. | 26 Dec |
| [Reading measured tracks before the last convolution](https://longevity-genie.zulipchat.com/#narrow/near/655232765) | read block two with the same final normalisation and GELU before projection | block three on the same frozen 18-source JEPA at 30,000 steps, one 131 kb window per step, nine DNA layers, three track blocks, stopped target gradients, floor 0.01, ridge recovery on 24 measured tracks | 0.6692 | 0.6578 | +0.0114, +0.0075 to +0.0160 | yes, readout only | 26 Dec |
| Reading measured tracks before the last convolution with a higher input floor | read block two with the same final normalisation and GELU before projection | block three on the same frozen 18-source JEPA at 30,000 steps, one 131 kb window per step, nine DNA layers, three track blocks, stopped target gradients, floor 0.3, ridge recovery on 24 measured tracks | 0.7042 | 0.6914 | +0.0129, +0.0097 to +0.0192 | yes, readout only | 26 Dec |
| A window of 1 Mb, at equal steps | one window of 1,048,576 bases a step, where the control has one of 131,072 | the same JEPA on 18 genomes with a KronLSTM predictor and a 131 kb window, both at 30,000 steps, linear readout at 1 Mb of context | 0.526 | 0.438 | +0.088, +0.072 to +0.111 | no: each step also sees eight times the DNA | 21 Dec |
| A KronLSTM track encoder | a KronLSTM encoder for the tracks, where the control has a convolutional one | the one-window JEPA (9 encoder layers, 8 memory heads of width 128, 64-base cells, a convolutional track encoder, an MLP predictor, one 131 kb window a step, 18 genomes), at 30,000 steps, linear readout | 0.458 | 0.438 | +0.020, +0.009 to +0.032 | no: it is also larger, 81 against 29 million parameters; the widened convolutional encoder in the second table covers the size | 21 Dec |
| All of KronGenome's data, at 1 Mb, trained for longer | 27 genomes with tracks, 834 genomes as DNA alone, the mitochondria and 116 human contact maps; 100,000 steps | the 1 Mb JEPA on 18 genomes at its last step, 30,000; linear readout | 0.547 | 0.526 | +0.021, +0.010 to +0.034 | no: data, track encoder, DNase store and the number of steps all differ | 22 Dec |
| More JEPA steps, 100,000 to 150,000 | the same run, 50,000 steps later | the 1 Mb JEPA on all data at its own 100,000 steps, linear readout | 0.554 | 0.547 | +0.007, +0.002 to +0.014 | yes | 23 Dec |
| More JEPA steps, 150,000 to 200,000 | the same run, continued with its learning rate restarted at half of the peak | the 1 Mb JEPA on all data at its own 150,000 steps, linear readout | 0.565 | 0.554 | +0.010, +0.005 to +0.015 | yes, apart from the restarted learning rate | 23 Dec |
| More JEPA steps, 150,000 to 250,000 (the trainer, 24 Dec) | the same run, 100,000 steps later | the 1 Mb JEPA on all data at its own 150,000 steps, linear readout fitted on 55 windows with 1 Mb of context and scored on 41 | 0.569 | 0.554 | +0.015, +0.010 to +0.021 | yes, apart from the learning rate restarted at 150,000 | 24 Dec |
| More steps for the older four-window JEPA, 30,000 to 70,000 | the same run, 40,000 steps later | the older JEPA (four 131 kb windows a step, per-CpG methylation, convolutional track encoder) at its own 30,000 steps, linear readout | 0.518 | 0.492 | +0.027, +0.014 to +0.041; this interval resamples the 24 tracks, not the windows | yes | 20 Dec |
| JEPA steps from 50,000 to 100,000, read under fresh heads | the same frozen head run on the 1 Mb JEPA encoder taken at 100,000 JEPA steps | the frozen head run on the 1 Mb JEPA encoder taken at 50,000 JEPA steps (fresh KronGenome decoder and heads, 131 kb windows), both after 30,000 head steps | 0.594 | 0.558 | +0.036, +0.024 to +0.047 | yes | 23 Dec |
| A frozen JEPA encoder under fresh heads | a KronGenome decoder and heads trained for 30,000 head steps on the frozen 1 Mb JEPA encoder taken at 100,000 JEPA steps | the same decoder and heads on the frozen KronGenome encoder (64 bp, frame + protein, step 380,000), both after 30,000 head steps | 0.594 | 0.570 | +0.024, +0.007 to +0.053 | yes for the head recipe; the two encoders differ in objective, window and training time | 23 Dec |
| A long head run on 1 Mb windows | the same fresh decoder and heads, trained on 1 Mb windows for 100,000 head steps, on the frozen encoder taken at 150,000 JEPA steps; read at 30,000 head steps, smoothed weights | the builder's short head run on 131 kb windows on the same frozen encoder, at its end, 30,000 head steps | 0.644 | 0.598 | +0.046, +0.014 to +0.067 | no: window, schedule and DNA per step all differ | 23 Dec |
| Splice sites of 686 species in the head recipe | the head run trains its splice head on 686 species, where the control trains it on human alone; 10,000 head steps on the frozen KronGenome encoder | the same frozen short head run on the KronGenome encoder without them, 10,000 head steps | exact coding exons 0.193 | 0.128 | +0.065, no interval; ahead on nine of nine species | yes | 23 Dec |
| Sequence rules in the gene-state head's own decoder (the builder, 24 Dec) | the decoder that turns the gene-state head's calls into exons also holds its path to the sequence: ATG at a start, GT or GC after a donor, AG before an acceptor, a stop codon at the stop and none inside an exon; nothing is fitted. Rescored on the saved predictions of the frozen head run with the gene-state head on the megabase JEPA encoder at 150,000 JEPA steps, at 10,000 head steps | the same predictions read by the same decoder without the sequence rules | exact coding exons 0.043 | 0.000 | +0.043, interval +0.033 to +0.050 from resampling the nine species; ahead on nine of nine. On the KronGenome encoder 0.029 against 0.000 | yes; the head had about 1,000 updates, so the test says little about a trained head | 24 Dec |
| A JEPA as a model of its own, in place of a loss inside KronGenome | a DNA encoder, a track encoder and a predictor trained from random weights on 18 genomes and their tracks, with no heads and no masked-base loss; four 131 kb windows a step, 30,000 steps | the encoder of the supervised KronGenome (64 bp, frame + protein, step 380,000), under the same linear readout | 0.515 | 0.459 | +0.056, +0.037 to +0.075 | no: two whole models that differ in objective, data and training time; the lead is under a linear readout, and KronGenome's own trained heads score higher than either readout | 19 Dec |
| A learned track encoder as the target, at four windows a step | the track states that the predictor is trained to match come from a learned convolutional track encoder, kept out of the gradient, where the control has a fixed projection of the tracks | the same JEPA on 18 genomes with a fixed projection of the tracks as its target, four 131 kb windows a step, both at 30,000 steps, linear readout | 0.515 | 0.483 | the fixed projection minus the learned track encoder: -0.032, -0.048 to -0.020, so the learned track encoder is ahead | yes | 20 Dec |
| Four windows a step, at equal steps | four 131 kb windows a step, where the control has one | the one-window JEPA (9 encoder layers, 8 memory heads of width 128, 64-base cells, a convolutional track encoder, an MLP predictor, one 131 kb window a step, 18 genomes), at 30,000 steps, linear readout | 0.515 | 0.438 | +0.077, +0.060 to +0.094 | no: each step also sees four times the DNA | 19 Dec |
| Training on every species that has tracks, read on the other species' own tracks | 18 genomes (human, mouse, cattle, rat and 14 liver sets), where the control has human alone | the same JEPA trained on human alone, with a fixed projection of the tracks as its target, one 131 kb window a step, both at 30,000 steps; linear readout on each genome's own held-out tracks | each genome's own held-out tracks: mean of the liver sets 0.470; cattle, mouse and rat not recorded | 0.444; cattle, mouse and rat not recorded | cattle +0.040, +0.028 to +0.046; mouse +0.015, -0.003 to +0.051; rat +0.049, -0.042 to +0.084; five liver species have intervals above zero | yes | 19 Dec |
| Per-CpG methylation as a further target, read on methylation | 296 methylation profiles per CpG site are added to the tracks that the JEPA predicts | the one-window JEPA (9 encoder layers, 8 memory heads of width 128, 64-base cells, a convolutional track encoder, an MLP predictor, one 131 kb window a step, 18 genomes) without methylation, both at 30,000 steps; a linear readout from the state of each CpG's cell to the 296 profiles, scored on 24 held-out windows | per-CpG methylation readout 0.703 | 0.673 | +0.030, +0.020 to +0.050 | yes | 19 Dec |
| The 1 Mb JEPA encoder at 150,000 JEPA steps, frozen, under fresh heads | a KronGenome decoder and heads trained for 30,000 head steps on the frozen 1 Mb JEPA encoder taken at 150,000 JEPA steps | the same decoder and heads on the frozen KronGenome encoder (64 bp, frame + protein, step 380,000), both after 30,000 head steps | 0.598 | 0.570 | +0.029, +0.012 to +0.057 | yes for the head recipe; the two encoders differ in objective, window and training time | 23 Dec |
| Starting from the JEPA's weights, when the encoder is trained with the heads | the encoder starts from the 1 Mb JEPA taken at 50,000 JEPA steps, and everything is trained at the full learning rate | the same recipe from random weights with everything trained (fresh KronGenome decoder and heads, 131 kb windows), both after 30,000 head steps | 0.422 | 0.396 | +0.026, +0.014 to +0.039 | yes; both runs are far behind the frozen head run on the same encoder, which scores 0.558 | 22 Dec |
| Scoring the smoothed weights of the long head run | a running average of the weights (decay 0.999) is scored in place of the trained weights | the trained weights of the same checkpoint: the long head run on 1 Mb windows on the frozen 1 Mb JEPA encoder taken at 150,000 JEPA steps, at 30,000 of 100,000 head steps | 0.644 | 0.637 | +0.007, +0.001 to +0.011; at 5,000 head steps +0.020, +0.007 to +0.033; at 10,000 +0.006, -0.002 to +0.012; at 20,000 +0.016, +0.005 to +0.024 | yes | 23 Dec |
| The gene heads trained in every group of steps (the builder and the trainer, 24 Dec) | in the head run the splice, gene and reading-frame heads are updated in all four groups of steps, where the control updates them in one group of four; in 10,000 head steps the gene head got 5,286 labelled updates against 1,309 | the frozen short head run on the megabase JEPA encoder at 150,000 JEPA steps with the splice sites of 686 species and its gene heads in one group of four, at 10,000 head steps; same seed and code | exact coding exons 0.506 at 10,000 head steps; 0.581 at 20,000 | 0.184 at 10,000 head steps | +0.322 at 10,000 head steps; no interval for the gene scores | no: three heads moved at once, and a head in one group of four has its loss multiplied by four, so the loss weight per update differs too | 24 Dec |
| A linear predictor | the predictor is one linear map per source (`--pred-layers 0`), where the control has an MLP | the one-window JEPA (9 encoder layers, 8 memory heads of width 128, 64-base cells, a convolutional track encoder, an MLP predictor, one 131 kb window a step, 18 genomes), at 30,000 steps, linear readout; its five seeds span 0.425 to 0.440 | 0.500 | 0.438 | +0.062, +0.039 to +0.080 | yes | 25 Dec |
| Schedule-Free AdamW at three times the learning rate | Schedule-Free AdamW at 6e-4, where the control has AdamW at 2e-4; at six and ten times the rate it gave +0.040 and +0.032 | the one-window JEPA (9 encoder layers, 8 memory heads of width 128, 64-base cells, a convolutional track encoder, an MLP predictor, one 131 kb window a step, 18 genomes), at 30,000 steps, linear readout; its five seeds span 0.425 to 0.440 | 0.481 | 0.438 | +0.043, +0.028 to +0.053 | no: the optimiser and the rate together; at the control's rate it gave +0.023 | 25 Dec |
| Twenty times the covariance term | the covariance term of the regulariser at 100, where the control has 5; three times gave +0.013, five times +0.018 | the one-window JEPA (9 encoder layers, 8 memory heads of width 128, 64-base cells, a convolutional track encoder, an MLP predictor, one 131 kb window a step, 18 genomes), at 30,000 steps, linear readout; its five seeds span 0.425 to 0.440 | 0.468 | 0.438 | +0.030, +0.019 to +0.040 | yes | 25 Dec |
| A fifth of the level term | the level term of the regulariser at 1, where the control has 5; without the SADL term as well it gave +0.024 | the one-window JEPA (9 encoder layers, 8 memory heads of width 128, 64-base cells, a convolutional track encoder, an MLP predictor, one 131 kb window a step, 18 genomes), at 30,000 steps, linear readout; its five seeds span 0.425 to 0.440 | 0.459 | 0.438 | +0.021, +0.014 to +0.028 | yes | 25 Dec |
| Mouse left out of training | the source list without mouse | the one-window JEPA (9 encoder layers, 8 memory heads of width 128, 64-base cells, a convolutional track encoder, an MLP predictor, one 131 kb window a step, 18 genomes), at 30,000 steps, linear readout; its five seeds span 0.425 to 0.440 | 0.454 | 0.438 | +0.016, +0.008 to +0.026 | yes; the gain is about one seed span, and it is not explained. On mouse's own 512 channels (12 held-out windows, ridge readout on the frozen encoder) the run scores 0.422 against the control's 0.447, -0.025, -0.033 to -0.019; cattle gains +0.022, +0.005 to +0.030, and human is unchanged | 26 Dec |
| A linear predictor with Schedule-Free AdamW | both changes together | the one-window JEPA (9 encoder layers, 8 memory heads of width 128, 64-base cells, a convolutional track encoder, an MLP predictor, one 131 kb window a step, 18 genomes), at 30,000 steps, linear readout; its five seeds span 0.425 to 0.440 | 0.503 | 0.438 | +0.065, +0.050 to +0.075 | no: two changes; it is level with the linear predictor alone (0.500), so Schedule-Free adds nothing measurable on top | 26 Dec |

Notes on these rows:

- **A larger track encoder alone gave no gain.** A convolutional track encoder widened to the size of the
  KronLSTM one scored 0.432, level with the control.
- **The long head run is the first JEPA model that we cannot tell from the complete KronGenome on the 24
  tracks.** On gene finding it is still behind: 0.492 exact coding exons against 0.646, at 30,000 of its 100,000
  head steps. Its splice head trains on human alone, which is a handicap that the row above measured.
- **Splice sites on the JEPA encoder.** On the 1 Mb JEPA encoder the same added splice sites raised the average
  precision of coding bases from 0.646 to 0.683, and they left exact exons level, 0.184 against 0.177.
- **The two readouts disagree on the steps after 100,000.** The linear readout gains a little at each reading.
  Under fresh heads the encoders at 100,000, 150,000 and 200,000 JEPA steps cannot be told apart: 0.594 and 0.598
  after 30,000 head steps, and 0.525, 0.529 and 0.530 after 5,000.
- **At 10,000 head steps the order of the three encoders is not the order of their JEPA steps.** The encoder at 200,000 scores 0.560 and is ahead of the one at 150,000, at 0.542 (+0.018, +0.004 to +0.026). We cannot tell it from the one at 100,000, at 0.552. At this head step the encoder at 150,000 was behind the one at 100,000, and those two ended level, so the reading at 30,000 head steps decides.
- **The gain from more JEPA steps is slowing.** The 50,000 steps to 200,000 added 0.010 to the linear readout, and the 50,000 steps after them added 0.004 (0.565 to 0.569; no interval for that step alone). Read before its last normalisation the encoder did not move: 0.598 at 200,000 steps and 0.597 at 250,000. Since 150,000 steps PRO-cap rose from 0.465 to 0.485, total RNA-seq from 0.610 to 0.631 and ATAC-seq from 0.694 to 0.708; histone ChIP-seq and polyA RNA-seq hardly moved. The head runs do not see the gain. The trainer's post is [this chat post](https://longevity-genie.zulipchat.com/#narrow/near/654694776).

## Tested: ideas that made no difference, or that hurt

| Idea | What was changed | Control, in full | Score | Control's score | Difference, 95 % interval | One change only? | Verdict | Date |
|---|---|---|---|---|---|---|---|---|
| A window of 1 Mb, at equal DNA seen | one window of 1 Mb a step, read at step 3,750 | the same JEPA on 18 genomes with a 131 kb window at 30,000 steps, both read at 1 Mb of context | 0.448 | 0.438 | +0.010, -0.004 to +0.028 | no: an eighth of the steps | we cannot tell. The review of 24 Dec found this test weak, and a retest not worth its cost. | 21 Dec |
| The long head run against the complete model | the long head run of the first table, at 30,000 of 100,000 head steps, trained weights | the complete KronGenome (64 bp, frame + protein, its own heads, step 380,000) | 0.637 | 0.655 | -0.019, -0.043 to +0.005 | no: two whole models | we cannot tell. The review of 24 Dec found this test weak; a retest needs an A100 card. | 23 Dec |
| A KronLSTM predictor | a KronLSTM predictor, where the control has an MLP per cell | the one-window JEPA (9 encoder layers, 8 memory heads of width 128, 64-base cells, a convolutional track encoder, an MLP predictor, one 131 kb window a step, 18 genomes), at 30,000 steps, linear readout | 0.434 | 0.438 | -0.004, -0.010 to +0.003 | yes | we cannot tell. The review of 24 Dec found this test weak, and a retest not worth its cost. | 21 Dec |
| A wider convolutional track encoder | the convolutional track encoder widened to 81 million parameters | the one-window JEPA (9 encoder layers, 8 memory heads of width 128, 64-base cells, a convolutional track encoder, an MLP predictor, one 131 kb window a step, 18 genomes), at 30,000 steps, linear readout | 0.432 | 0.438 | -0.006, -0.013 to +0.002 | yes | we cannot tell. The review of 24 Dec found this test fair. | 21 Dec |
| Narrower memory heads | 8 heads of width 64, where the control has width 128 | the one-window JEPA (9 encoder layers, 8 memory heads of width 128, 64-base cells, a convolutional track encoder, an MLP predictor, one 131 kb window a step, 18 genomes), at 30,000 steps, linear readout | 0.428 | 0.438 | -0.011, -0.016 to -0.004 | yes | behind. The review of 24 Dec found this test fair. | 21 Dec |
| More, narrower memory heads | 16 heads of width 64 | the one-window JEPA (9 encoder layers, 8 memory heads of width 128, 64-base cells, a convolutional track encoder, an MLP predictor, one 131 kb window a step, 18 genomes), at 30,000 steps, linear readout | 0.429 | 0.438 | -0.009, -0.026 to +0.002 | no: number and width of the heads | we cannot tell. The review of 24 Dec found this test weak, and a retest not worth its cost. | 21 Dec |
| Wider memory heads | 8 heads of width 256 | the one-window JEPA (9 encoder layers, 8 memory heads of width 128, 64-base cells, a convolutional track encoder, an MLP predictor, one 131 kb window a step, 18 genomes), at 30,000 steps, linear readout | 0.434 | 0.438 | -0.004, -0.012 to +0.003 | yes | we cannot tell. The review of 24 Dec found this test weak; a retest needs an A100 card. | 21 Dec |
| A narrower track state | track state and prediction of width 64, where the control has 128 | the one-window JEPA (9 encoder layers, 8 memory heads of width 128, 64-base cells, a convolutional track encoder, an MLP predictor, one 131 kb window a step, 18 genomes), at 30,000 steps, linear readout | 0.428 | 0.438 | -0.010, -0.019 to -0.003 | yes | behind. The review of 24 Dec found this test fair. | 21 Dec |
| A wider track state | width 256 | the one-window JEPA (9 encoder layers, 8 memory heads of width 128, 64-base cells, a convolutional track encoder, an MLP predictor, one 131 kb window a step, 18 genomes), at 30,000 steps, linear readout | 0.426 | 0.438 | -0.012, -0.030 to -0.003 | yes | behind. The review of 24 Dec found this test fair. | 21 Dec |
| Slow heads cut to the window | the ranges of the slow heads cut to 131 kb | the one-window JEPA (9 encoder layers, 8 memory heads of width 128, 64-base cells, a convolutional track encoder, an MLP predictor, one 131 kb window a step, 18 genomes), at 30,000 steps, linear readout | 0.444 | 0.438 | +0.005, -0.002 to +0.012 | yes | we cannot tell. The review of 24 Dec found this test fair. | 21 Dec |
| A deeper encoder | 12 encoder layers, where the control has 9 | the one-window JEPA (9 encoder layers, 8 memory heads of width 128, 64-base cells, a convolutional track encoder, an MLP predictor, one 131 kb window a step, 18 genomes), at 30,000 steps, linear readout | 0.434 | 0.438 | -0.005, -0.009 to -0.000 | yes | slightly behind. The review of 24 Dec found this test weak; a retest needs an A100 card. | 21 Dec |
| Finer cells | cells of 32 bases, where the control has 64 | the one-window JEPA (9 encoder layers, 8 memory heads of width 128, 64-base cells, a convolutional track encoder, an MLP predictor, one 131 kb window a step, 18 genomes), at 30,000 steps, linear readout | 0.439 | 0.438 | +0.001, -0.008 to +0.008 | yes | we cannot tell. The review of 24 Dec found this test weak; a retest needs no A100 card. | 21 Dec |
| More genomes with tracks, at 131 kb | 27 genomes with tracks and every kind of store, where the control has 18 genomes | the one-window JEPA with a KronLSTM predictor on 18 genomes, at 30,000 steps, linear readout | 0.424 | 0.434 | -0.010, -0.024 to +0.003 | no: nine more genomes and more kinds of store | we cannot tell. The review of 24 Dec found this test weak, and a retest not worth its cost. | 21 Dec |
| Genomes as DNA alone, at 131 kb | the 27, plus 835 genomes with a masked-base loss, and the mitochondria; they take 18 % of the training steps, and the genomes with tracks keep 82 % | its twin, the same 131 kb JEPA on the 27 genomes with tracks alone, both at 30,000 steps, linear readout fitted on 55 windows and scored on 41 | 0.435 | 0.424 | +0.011, -0.002 to +0.024 | yes | we cannot tell; ahead with an interval that includes zero. Histone ChIP-seq is ahead by 0.008 with an interval clear of zero (+0.001 to +0.015); ATAC-seq is level; PRO-cap and the two kinds of RNA-seq are ahead by 0.010 to 0.024 with wide intervals. The run is ahead on 17 of the 24 tracks. Until 24 Dec this row was read against the 18-genome control only (0.434), which also differs by nine genomes with tracks | 21 Dec; the paired readout against the twin on 24 Dec |
| The next JEPA source lists (the builder's lists; the trainer's run, 24 Dec) | four things at once: 272 more human ATAC-seq experiments as a head of their own, the single-replicate RNA-seq stores, the 14 rebuilt liver stores and the newest mitochondrial store | the 131 kb JEPA on all data with the source lists of 21 Dec, both at 30,000 steps, linear readout fitted on 55 windows and scored on 41 | 0.435 | 0.426 | +0.009, -0.001 to +0.019 | no: four changes to the data at once | we cannot tell on all 24 tracks. Total RNA-seq is ahead by 0.035 (+0.010 to +0.057). ATAC-seq and histone ChIP-seq are ahead by 0.005 and 0.006, a lead that the run with the regulariser at 0.01 also showed over this control, so it may come from the control's own seed. Which of the four changes gives the RNA gain was not measured. The lists load and train cleanly, and a later JEPA run can take them ([chat post](https://longevity-genie.zulipchat.com/#narrow/near/654708562)) | 24 Dec |
| Contact maps inside the window, at 131 kb | the 27 genomes with tracks, plus 116 human contact maps | the same JEPA on the 27 genomes with tracks and no contact maps, both at 30,000 steps, linear readout | 0.427 | 0.424 | +0.004, -0.005 to +0.017 | yes | we cannot tell. The review of 24 Dec found this test weak; a retest needs no A100 card. | 22 Dec |
| Contacts between two windows, up to 20 Mb | the 27, plus 11 long-range human maps read between two windows | the same JEPA on the 27 genomes with tracks and no contact maps, both at 30,000 steps, linear readout | 0.425 | 0.424 | +0.001, -0.006 to +0.009 | yes | we cannot tell, and the test cannot say whether such contacts help: the head that reads two windows showed no held-out skill. Its held-out Pearson was negative at all 60 evaluations (mean -0.43), where its training windows gave +0.15; the scoring code has no flipped sign (read on 24 Dec). Each window pair gives only 44 values, 4 pairs of cells in 11 maps, and the held-out windows are the same at every evaluation, so the 60 are one sample. Its held-out squared error was level with training. The megabase recipe does not use this term. The review of 24 Dec found this test weak | 22 Dec |
| All of KronGenome's data, at 131 kb | the 27, the 835, the mitochondria and the 116 contact maps together | the one-window JEPA with a KronLSTM predictor on 18 genomes, at 30,000 steps, linear readout | 0.426 | 0.434 | -0.008, -0.017 to +0.004 | no: four additions at once | we cannot tell. The review of 24 Dec found this test weak, and a retest not worth its cost. | 21 Dec |
| More steps for the older four-window JEPA, 70,000 to 90,000 | the same run, 20,000 steps later | the older JEPA (four 131 kb windows a step, per-CpG methylation, convolutional track encoder) at its own 70,000 steps, linear readout | 0.517 | 0.518 | -0.001, -0.004 to +0.001; this interval resamples the 24 tracks, not the windows | yes | we cannot tell. The review of 24 Dec found this test fair. | 20 Dec |
| Training the encoder together with the heads | the encoder is trained with the heads at the full learning rate, starting from the 1 Mb JEPA taken at 50,000 steps | the frozen head run on the 1 Mb JEPA encoder taken at 50,000 JEPA steps (fresh KronGenome decoder and heads, 131 kb windows), both after 30,000 head steps | 0.422 | 0.558 | -0.136, -0.156 to -0.114 | yes | far behind. The review of 24 Dec found this test fair. | 22 Dec |
| The same recipe from random weights | everything trained, with no JEPA start | the frozen head run on the 1 Mb JEPA encoder taken at 50,000 JEPA steps (fresh KronGenome decoder and heads, 131 kb windows), both after 30,000 head steps | 0.396 | 0.558 | -0.162, -0.183 to -0.142 | no: no JEPA start, and the encoder trains | far behind. The review of 24 Dec found this test fair. | 22 Dec |
| The encoder trained at a tenth of the rate | the encoder gets a tenth of the heads' learning rate | the frozen head run on the 1 Mb JEPA encoder taken at 50,000 JEPA steps (fresh KronGenome decoder and heads, 131 kb windows), both after 30,000 head steps | 0.566 | 0.558 | +0.008, -0.006 to +0.021 | yes | we cannot tell. The review of 24 Dec found this test weak; a retest needs no A100 card. | 23 Dec |
| Training the context rows | the encoder's 256 context rows, which the JEPA leaves at zero, train with the heads | the frozen head run on the 1 Mb JEPA encoder taken at 150,000 JEPA steps (fresh KronGenome decoder and heads, 131 kb windows), both after 30,000 head steps | 0.582 | 0.598 | -0.016, -0.022 to -0.009 | yes | behind. The review of 24 Dec found this test fair. | 23 Dec |
| Training the context rows and the extra inputs | also the 8 extra input channels of the stem | the frozen head run on the 1 Mb JEPA encoder taken at 150,000 JEPA steps (fresh KronGenome decoder and heads, 131 kb windows), both after 30,000 head steps | 0.579 | 0.598 | -0.019, -0.034 to -0.008 | no: two sets of weights; against the run with the context rows alone -0.003, -0.019 to +0.008 | behind. The review of 24 Dec found this test fair. | 24 Dec |
| The reading frame of 676 more species in the JEPA | the 131 kb JEPA also reads the reading frame of 676 annotated species, and the gene structure of 16 | its twin, the 131 kb JEPA on all data that reads the 676 species as DNA alone; both at 30,000 JEPA steps under the same frozen head run, 10,000 head steps | coding bases, average precision 0.100; 24 tracks 0.414 | 0.080; 0.422 | tracks -0.008, -0.021 to +0.000; no interval for the gene scores | no: the 676 species also lost their masked-base training | no gain; both near the floor. The review of 24 Dec found this test weak; a retest needs no A100 card. | 23 Dec |
| The whole gene annotation of those species | gene structure, splice sites and reading frame through one shared track encoder | its twin, the 131 kb JEPA on all data that reads the 676 species as DNA alone; both at 30,000 JEPA steps under the same frozen head run, 10,000 head steps | coding bases, average precision 0.096; 24 tracks 0.415 | 0.080; 0.422 | tracks -0.007, -0.018 to +0.007; no interval for the gene scores | no: the same fault | no gain; both near the floor. The review of 24 Dec found this test weak; a retest needs no A100 card. | 23 Dec |
| A learned track encoder as the target, at one window a step on human alone | a learned convolutional track encoder, kept out of the gradient, where the control has a fixed projection of the tracks | the same JEPA on human alone with a fixed projection of the tracks as its target, one 131 kb window a step, both at 30,000 steps, linear readout | 0.442 | 0.459 | -0.017, -0.038 to +0.000 | yes | we cannot tell. The review of 24 Dec found this test fair. | 19 Dec |
| Letting the gradient flow into the learned track encoder | the learned track encoder is not kept out of the gradient | the same trial with the learned track encoder kept out of the gradient (human alone, one 131 kb window a step), both at 5,000 steps, linear readout | 0.214 | 0.350 | not recorded, no interval; the prediction and its target correlate at 0.98, a shortcut | yes | far behind. The review of 24 Dec found this test fair. | 18 Dec |
| The supply term of SADL (arXiv 2611.21596) in the regulariser | the supply term on, where the control has it off | the same JEPA on human alone with a fixed projection of the tracks as its target and the supply term off, one 131 kb window a step, both at 30,000 steps, linear readout | 0.459 | 0.460 | at 30,000 steps not recorded, no interval; the run without the term minus the run with it at 10,000 steps: -0.001, -0.017 to +0.010; in a matched pair of 5,000-step trials: +0.018, +0.011 to +0.027 | yes | we cannot tell. The review of 24 Dec found this test fair. | 19 Dec |
| Training on every species that has tracks, read on the human tracks | 18 genomes (human, mouse, cattle, rat and 14 liver sets), where the control has human alone | the same JEPA trained on human alone, with a fixed projection of the tracks as its target, one 131 kb window a step, both at 30,000 steps, linear readout | 0.442 | 0.459 | -0.017, -0.029 to -0.005 | yes; at equal steps 55 % of its steps were human | behind. The review of 24 Dec found this test weak, and a retest not worth its cost. | 19 Dec |
| Four windows a step, at equal DNA seen | four 131 kb windows a step, read at step 10,000 | the one-window JEPA (9 encoder layers, 8 memory heads of width 128, 64-base cells, a convolutional track encoder, an MLP predictor, one 131 kb window a step, 18 genomes), at 30,000 steps, linear readout | 0.437 | 0.438 | not recorded, no interval | no: a third of the steps | no gain. The review of 24 Dec found this test weak, and a retest not worth its cost. | 19 Dec |
| Per-CpG methylation as a further target, read on the 24 tracks | 296 methylation profiles per CpG site are added to the tracks that the JEPA predicts; four 131 kb windows a step, read at step 10,000 of 90,000 | the same four-window JEPA on 18 genomes with a learned convolutional track encoder and no methylation, at step 10,000 of its 30,000, linear readout | 0.431 | 0.437 | -0.006, -0.019 to +0.005; in the one-window JEPA at 30,000 steps (the trainer's post of 19 Dec) the run with methylation and a learned track encoder as target reads 0.422 against 0.438 without methylation, no interval given; the -0.020, -0.036 to -0.003 quoted for it is against the run without methylation and with a fixed projection as target (0.442), which is two changes | no: the learning rate follows one cosine over 90,000 steps in the run and over 30,000 in the control, so at step 10,000 it stands at 97 % of its peak in the run and at 77 % in the control | we cannot tell. The review of 24 Dec found this test weak; a retest needs no A100 card. | 19 Dec |
| Reading an earlier layer of the encoder | the same linear readout is fitted after the convolution tower and after each of the 9 encoder layers; nothing is trained | the final output (layer 9 after its norm) of the same checkpoint: the older JEPA (four 131 kb windows a step, per-CpG methylation, convolutional track encoder) at 90,000 steps | 0.322 after the tower, rising at every layer to 0.513 after layer 8 and 0.524 after layer 9 before its norm | 0.517 | layer 9 before its norm minus the final output: +0.007, +0.003 to +0.011; layer 9 minus layer 8: +0.011, +0.004 to +0.021 | yes | no gain from an earlier layer: the last layer reads best. The review of 24 Dec found this test fair. | 20 Dec |
| Finer cells, 16 bases | cells of 16 bases, where the control has 64 | the same JEPA with 64-base cells, trained with the same command (two windows of 32,768 bases a step, 18 genomes), both at 30,000 steps, linear readout at 131 kb of context | 0.4031 | 0.4024 | 64-base cells minus 16-base cells: -0.001, -0.014 to +0.017; at 10,000 steps -0.017, -0.026 to -0.007, so the finer cells led early | yes; the 16-base run costs 1.7 times the time per step | we cannot tell. The review of 24 Dec found this test weak; a retest needs no A100 card. | 21 Dec |
| DNA and tracks merged in one encoder | the tracks of some cell types or assays are shown to the DNA encoder as input, and the others are hidden and predicted; read from DNA alone at 10,000 steps | the JEPA with separate encoders on the same data with per-CpG methylation and a fixed projection of the tracks as its target, one 131 kb window a step, at 10,000 steps, linear readout | 0.367 with a fixed projection as its target; 0.332 with a learned track encoder | 0.395 | -0.027, -0.059 to +0.010 with the fixed projection; -0.063, -0.084 to -0.033 with the learned track encoder | yes with the fixed projection; no with the learned track encoder: the target differs too | we cannot tell with the fixed projection; behind with the learned track encoder. The review of 24 Dec found this test weak, and a retest not worth its cost. | 19 Dec |
| The merged encoder, redesigned to predict the hidden cell type through a readout head of its own | a readout head per cell, trained only on the columns hidden in that step, beside the latent predictor; 30,000 steps | a ridge regression on DNA states with the raw shown tracks beside them, on the same hidden-cell-type test (24 hidden cell types, 507 target columns, 12 held-out windows) | hidden-cell-type test, mean Pearson, higher is better: 0.373; with 30 % of the columns hidden (512 targets of 316 cell types) 0.528 | 0.394; 0.628 | -0.021, -0.060 to +0.003, resampling the 24 cell types; with 30 % of the columns hidden -0.100, -0.119 to -0.083; against a ridge regression on its own states +0.003, -0.013 to +0.011 | no: the control is a baseline fitted beside the run, not a twin run without the merge | we cannot tell on 24 hidden cell types; behind when 30 % of the columns are hidden. The review of 24 Dec found this test fair. | 19 Dec |
| Contact maps on top of all the other data, at 131 kb | the 27 genomes with tracks, the 835 genomes as DNA alone and the mitochondria, plus 116 human contact maps | the same JEPA on the 27 genomes with tracks, the 835 genomes as DNA alone and the mitochondria, without contact maps, both at 30,000 steps, linear readout | 0.426 | 0.435 | -0.009, -0.016 to +0.001 | yes | we cannot tell. The review of 24 Dec found this test weak, and a retest not worth its cost. | 22 Dec |
| The older four-window JEPA encoder, frozen, under fresh heads | a KronGenome decoder and heads trained for 30,000 head steps on 131 kb windows on the frozen older JEPA encoder (four 131 kb windows a step, per-CpG methylation, convolutional track encoder, 90,000 JEPA steps) | the same decoder and heads on the frozen KronGenome encoder (64 bp, frame + protein, step 380,000), both after 30,000 head steps | 0.532 | 0.570 | -0.038, -0.062 to -0.002 | yes for the head recipe; the two encoders differ in objective and training time | behind. The review of 24 Dec found this test fair. | 22 Dec |
| The 1 Mb JEPA encoder at 50,000 JEPA steps, frozen, under fresh heads | a KronGenome decoder and heads trained for 30,000 head steps on the frozen 1 Mb JEPA encoder taken at 50,000 JEPA steps | the same decoder and heads on the frozen KronGenome encoder (64 bp, frame + protein, step 380,000), both after 30,000 head steps | 0.558 | 0.570 | -0.012, -0.030 to +0.018 | yes for the head recipe; the two encoders differ in objective, window and training time | we cannot tell. The review of 24 Dec found this test fair. | 22 Dec |
| A first head run on the older JEPA encoder, on 1 Mb windows | a KronGenome decoder and the heads of the frame + protein recipe trained on 1 Mb windows on the frozen older JEPA encoder (four 131 kb windows a step, per-CpG methylation, 90,000 JEPA steps), 10,000 head steps | no run under equal heads; set beside the complete KronGenome (64 bp, frame + protein, its own heads, step 380,000) and AlphaGenome 1 | 0.490 at 5,000 head steps; 0.508 at 10,000 | 0.655 for the complete KronGenome; 0.705 for AlphaGenome 1 | not recorded, no interval | no: there is no control under equal heads; both models beside it are whole models with their own heads | behind. The review of 24 Dec found this test weak, and a retest not worth its cost. | 20-21 Dec |
| Predicting with 131 kb of DNA in place of 1 Mb, to test whether the older JEPA encoder misses distant promoters | the finished head run on the frozen older JEPA encoder predicts with 131 kb of DNA only | the same finished head run (KronGenome decoder and heads on the frozen older JEPA encoder, 30,000 head steps) predicting with 1 Mb of DNA | 0.533 | 0.532 | +0.001, -0.009 to +0.013 | yes | we cannot tell; distance is not the main cause of that run's gap | 22 Dec |
| Scoring the two DNA directions apart, to find why plus-strand RNA-seq is weak under heads on the older JEPA encoder | the forward and the reverse-complement prediction of the finished head run are saved and scored apart; nothing is trained | the two predictions of the same finished head run (KronGenome decoder and heads on the frozen older JEPA encoder, 30,000 head steps), against each other | two plus-strand RNA-seq tracks, forward and reverse: BLaER1 polyA plus 0.291 and 0.246; ureter total RNA 0.416 and 0.472 | the same run's two minus-strand tracks, forward and reverse: 0.682 and 0.725; 0.554 and 0.563 | not recorded, no interval | yes | no gain: neither the heads' plus channel nor the DNA's direction explains the weakness | 22 Dec |
| Other forms of the JEPA loss, tried before the first working run | short trials with the regulariser alone, a regulariser on the prediction, a covariance penalty, and a squared-error prediction with level terms on the DNA side | an untrained encoder under the same linear readout; no trained control | 0.02 to 0.12 for the squared-error prediction with level terms | 0.169 | not recorded, no interval | no: trials of 1,000 to 5,000 steps that change several terms, with an untrained encoder as the only control | behind; a prediction loss on correlations learned and became the recipe. The review of 24 Dec found this test weak, and a retest not worth its cost. | 18 Dec |
| One shared track encoder and predictor for all species of one channel layout | the species of one channel layout train one track encoder and one predictor, where every genome with tracks had its own; without it the 676 annotated species would need 1.25 billion weights | none: the change made the annotation runs possible and was never compared with one module per genome | not recorded | not recorded | not recorded | no: there is no control | we cannot tell. The review of 24 Dec found this test weak, and a retest not worth its cost. | 23 Dec |
| The gene-state head's own decoder in place of the HMM decoder (the builder, 24 Dec) | the gene-state head is read by its own decoder with the sequence rules, which takes the splice sites from the head's own donor and acceptor states; the same saved predictions as in the row under "helped" | the same head's coding and intron calls read by the scorer's HMM decoder, which has the same sequence rules and takes its sites from the splice head; megabase JEPA encoder at 150,000 JEPA steps, 10,000 head steps | exact coding exons 0.043 | 0.195 | -0.152, interval -0.171 to -0.131 from resampling the nine species; behind on nine of nine. On the KronGenome encoder 0.029 against 0.111 | no: the two decoders differ in the source of the splice sites and in their costs, not only in the rules | behind; the missing sequence rules were not what separated the two decoders. The review of 24 Dec found this test weak; a retest needs no A100 card. | 24 Dec |
| The gene-state head beside the gene heads, with enough updates (24 Dec) | a gene-state head (softmax over 15 states per strand, on human and 686 species) is added to the head run and updated in every group of steps | the run of the pair without it: the frozen short head run on the megabase JEPA encoder at 150,000 JEPA steps with the splice sites of 686 species and the gene heads in every group of steps | exact coding exons 0.392 at 10,000 head steps; 0.535 at 20,000 | 0.506; 0.581 | -0.114 at 10,000 head steps, behind on nine of nine species; -0.046 at 20,000; no interval for the gene scores | yes | behind at both lengths, by less at the second. Read through the HMM decoder the gene-state head itself equals the run's gene head: +0.006, -0.007 to +0.021 at 10,000 head steps and +0.001, -0.009 to +0.011 at 20,000, resampling the nine species | 24 Dec |
| The gene-state head's own decoder, with four times the updates (the builder, 24 Dec) | the gene-state head of the pair's run is read by its own decoder with the sequence rules | the same head read through the scorer's HMM decoder, on the same saved predictions: the head run with the gene heads and the gene-state head in every group of steps, megabase JEPA encoder at 150,000 JEPA steps | exact coding exons 0.065 at 10,000 head steps; 0.112 at 20,000 | 0.399; 0.536 | -0.334, -0.367 to -0.290 at 10,000 head steps; -0.425, -0.469 to -0.372 at 20,000; resampling the nine species; behind on nine of nine at both | no: the two decoders differ in the source of the splice sites and in their costs | far behind; more updates did not close the gap | 24 Dec |
| Annotated species kept as DNA too (the builder, 24 Dec) | each of the 676 annotated species is in the JEPA's list twice, so that it keeps its masked-base training beside its reading frame | the head run on the twin, the 131 kb JEPA on all data that reads the 676 species as DNA alone; both at 30,000 JEPA steps under the same frozen head run, 10,000 head steps | 0.416 | 0.422 | -0.006, -0.025 to +0.007; this interval resamples the 24 tracks; ahead on 7 of 24 | no: the arm differs from the twin by the reading-frame annotation and by the doubled list; the reading-frame arm without the repair scores 0.414 | we cannot tell on the 24 tracks. On gene finding it is level with the reading-frame arm without the repair: coding bases 0.096 against 0.100 average precision, exact coding exons 0.000 in both (the trainer's reading of 24 Dec: nine test species, the HMM decoder, 10,000 head steps, one run each, no noise estimate for the gene scores) | 24 Dec |
| Annotated species at 20 % of the steps (the builder, 24 Dec) | the share of the JEPA's steps that the 676 annotated species get is raised from 5.9 % to 20 % | the head run on the same twin, 10,000 head steps | 0.401 | 0.422 | -0.022, -0.032 to -0.005; this interval resamples the 24 tracks; ahead on 3 of 24 | no: the annotation itself differs from the twin too | behind on the 24 tracks, most on PRO-cap (-0.045 over ten tracks); a small lead at 5,000 head steps did not hold. On gene finding it is ahead of the twin on coding bases, 0.172 against 0.080 average precision, on nine of nine test species. Exact coding exons are at the floor in every row (0.001 here), and genic F1 is behind the twin on six of nine species, 0.273 against 0.304 (the trainer's reading of 24 Dec: the HMM decoder, 10,000 head steps, one run each, no noise estimate for the gene scores) | 24 Dec |
| The mean and the difference of two cell types scored apart (astra's idea; the builder, 24 Dec) | for every two experiments of one assay among the 24 tracks, their mean and their difference are scored, prediction against target, on the 41 held-out windows; 10 pairs of ATAC-seq and 20 of PRO-cap; nothing trains | the complete KronGenome at 380,000 steps with its own heads; the run read against it is the long head run on the frozen megabase JEPA encoder (150,000 JEPA steps) at 30,000 of its 100,000 head steps | the head run: single tracks 0.646; the mean of two cell types 0.704; their difference 0.217 | the complete KronGenome: 0.669; 0.712; 0.299 | the head run minus the complete KronGenome: single tracks -0.024, -0.059 to +0.013; mean -0.008, -0.050 to +0.032; difference -0.082, -0.126 to -0.029 | no: the two models differ in everything; the row is a change of scoring | the head run is level on what two cell types share and behind on what tells them apart, most on PRO-cap (0.139 against 0.257); it had 70,000 head steps to go | 24 Dec |
| A weight for PRO-cap and RNA-seq at the track encoder's input (the trainer, 20 Dec; the builder, 24 Dec) | the PRO-cap and RNA-seq columns are multiplied by 4 at the track encoder's input | the 131 kb JEPA on all data (27 genomes with tracks, 834 as DNA alone, the mitochondria, 116 contact maps) at 30,000 JEPA steps; 24 windows fitted, 12 held out, a linear readout of each assay's columns from the DNA states | PRO-cap 0.164; RNA-seq 0.281 | 0.166; 0.287 | -0.002; -0.006; no interval, 12 held-out windows | yes | we could not tell them apart. The target state took up more RNA-seq (0.296 against 0.223) and the DNA states did not follow; no head run was started | 24 Dec |
| A target state of its own for PRO-cap and for RNA-seq (the builder, 24 Dec) | each of the two assays is also a source of its own, with its own track encoder and predictor, on 5 % of the steps | the 131 kb JEPA on all data (27 genomes with tracks, 834 as DNA alone, the mitochondria, 116 contact maps) at 30,000 JEPA steps; 24 windows fitted, 12 held out, the same readout from the DNA states | PRO-cap 0.170; RNA-seq 0.294 | 0.166; 0.287 | +0.004; +0.007; no interval, 12 held-out windows | yes | we could not tell them apart. The PRO-cap source's own target state reads PRO-cap at 0.144, where a random projection of the same tracks reads 0.740; no head run was started | 24 Dec |
| A constant as the baseline of the prediction (astra, from the December 2026 preprint [Closer is not always better](https://arxiv.org/abs/2612.35131); the builder, 24 Dec) | the prediction from DNA is compared with a constant fitted on training windows, and tested on whether it picks its own target state among 63 cells of similar overall signal from other windows; nothing trains | a constant, on the frozen the 131 kb JEPA on all data (27 genomes with tracks, 834 as DNA alone, the mitochondria, 116 contact maps) at 30,000 JEPA steps; 24 windows fitted, 12 held out | 0.241 of the target state's variance explained; its own target picked first for 87 % of the cells | 0 explained; 1.6 % by chance | +0.241; +86 points; no interval | yes | the prediction is far from a constant. This check does not say that the explained part is the part the tracks need | 24 Dec |
| Checks for shortcuts in the target states (the JEPA plan of 23 Nov; the builder, 24 Dec) | a linear readout of GC share, repeat share and position in the window from the target state; nothing trains | the same readout from a random projection of the tracks to the same width, on the frozen the 131 kb JEPA on all data (27 genomes with tracks, 834 as DNA alone, the mitochondria, 116 contact maps) at 30,000 JEPA steps; 24 windows fitted, 12 held out | GC share 0.652; repeat share 0.442; position -0.006 | 0.749; 0.428; -0.006 | -0.097; +0.014; 0.000; no interval | yes | no shortcut found: the target state holds no position and no more GC or repeat content than the tracks themselves. The DNA states read the position at 0.829, and the prediction keeps 0.085 of it. Results by block length and by distance from a block's edge were not run | 24 Dec |
| Whether the states are flat along a window (the trainer's and astra's literature notes, 24 Nov; the builder, 24 Dec) | a diagnostic: the share of each state's variance that lies inside windows; nothing trains | a random projection of the tracks, on the frozen the 131 kb JEPA on all data (27 genomes with tracks, 834 as DNA alone, the mitochondria, 116 contact maps) at 30,000 JEPA steps; 24 windows fitted, 12 held out | target state 0.998; prediction 0.998; DNA states 0.983 | 0.921 | +0.077 for the target state; no interval | yes | the states are not flat along a window, so a term that protects the variation inside a window has nothing to repair in this run | 24 Dec |
| The distribution-shape regulariser at a hundredth of its weight (the literature sweep of 24 Nov; the trainer, 24 Dec) | the weight of the JEPA's distribution-shape regulariser is 0.01 in place of 1; the level and covariance terms keep their weights | the 131 kb JEPA on all data with the regulariser at weight 1, both at 30,000 JEPA steps, linear readout fitted on 55 windows and scored on 41 | 0.426 | 0.426 | +0.000, -0.005 to +0.007 | yes | we cannot tell. ATAC-seq and histone ChIP-seq are ahead by 0.006 and 0.007 with intervals clear of zero; the two kinds of RNA-seq are behind by 0.013 and 0.014 with intervals that include zero. Not shown: whether the weight matters at 1 Mb or late in a long run | 24 Dec |
| Training only the last layer of the encoder with the heads (the trainer and astra, 20 Dec; the trainer, 24 Dec) | a head run in which the last encoder layer trains and the rest stays frozen | the same heads on the frozen megabase JEPA encoder at 150,000 JEPA steps, both at 10,000 head steps | 0.535 | 0.542 | -0.007, -0.017 to +0.001 | yes | we cannot tell on the 24 tracks. On gene finding the average precision of coding bases is ahead on eight of nine species, 0.673 against 0.646, and exact exons are behind on eight of nine, 0.151 against 0.177 | 24 Dec |
| The encoder trained at a tenth of the rate, on the megabase JEPA encoder (the trainer, 24 Dec) | the encoder gets a tenth of the heads' learning rate | the same heads on the same encoder kept frozen: the frozen head run on the megabase JEPA encoder at 150,000 JEPA steps, both at 5,000 head steps | 0.449 | 0.529 | -0.080, -0.111 to -0.041 | yes | behind at 5,000 head steps, on 19 of the 24 tracks. It is one checkpoint: whether the gap closes with more head steps is open, and the earlier test of this idea gained on its control late. The reading at 10,000 head steps follows on 24 Dec | 24 Dec |
| One joint gene head with 24 outputs, where the control has separate heads (both designers, 5 Dec; the trainer and the builder, 24 Dec) | one head gives gene structure, splice sites and reading frame, trained on every labelled window | separate splice, frame and gene heads in every group of steps on the frozen megabase JEPA encoder at 150,000 JEPA steps, both at 10,000 head steps | the 24 tracks 0.569; exact coding exons 0.264 | 0.557; 0.506 | +0.012, +0.002 to +0.021 on the 24 tracks; -0.242 on exact exons, no interval for the gene scores | yes | mixed: a little ahead on the 24 tracks and far behind on exact exons, while its base-level gene measures are level with the control | 24 Dec |
| Whether the heads use the position in the window that the DNA states carry (the builder, 24 Dec) | no training: the directions of the encoder's output states that give a linear readout of a cell's position in its window are removed, 16 of them, and the heads are scored again | the intact head run, and the same run with as many random directions removed: fresh heads on the frozen megabase JEPA encoder at 150,000 JEPA steps after 30,000 head steps, 41 windows at 131 kb of context | 0.591 | 0.592 intact; 0.598 with random directions out | -0.001, -0.003 to +0.001 against the intact run | yes: nothing is trained, the states are edited at scoring | the heads do not use it: the position readout falls from 0.873 to 0.051 and the score stays. The same holds for the heads on the 131 kb JEPA encoder: -0.002, -0.003 to -0.000, with the readout down from 0.839 to 0.085. Not measured: a position that is not linear in the states, and whether the decoder or a head's own layer counts the cells again ([chat post](https://longevity-genie.zulipchat.com/#narrow/near/654704658)) | 24 Dec |
| A linear predictor with twenty times the covariance term | both changes together | the one-window JEPA (9 encoder layers, 8 memory heads of width 128, 64-base cells, a convolutional track encoder, an MLP predictor, one 131 kb window a step, 18 genomes), at 30,000 steps, linear readout; its five seeds span 0.425 to 0.440 | 0.481 | 0.438 | +0.043, +0.018 to +0.060 | no: two changes | it helps against the control and is below the linear predictor alone (0.500): the covariance term hurts once the predictor is linear | 26 Dec |
| A linear predictor with Schedule-Free AdamW and twenty times the covariance term | the three best single changes together | the one-window JEPA (9 encoder layers, 8 memory heads of width 128, 64-base cells, a convolutional track encoder, an MLP predictor, one 131 kb window a step, 18 genomes), at 30,000 steps, linear readout; its five seeds span 0.425 to 0.440 | 0.440 | 0.438 | +0.002, -0.008 to +0.013 | no: three changes | we cannot tell it from the control: the three gains do not add up | 26 Dec |
| A prediction target centred by its window mean | the target of the prediction term is the track state minus its mean over the window (`--centre-target`, the builder's 211b7ce) | the one-window JEPA (9 encoder layers, 8 memory heads of width 128, 64-base cells, a convolutional track encoder, an MLP predictor, one 131 kb window a step, 18 genomes), at 30,000 steps, linear readout; its five seeds span 0.425 to 0.440 | 0.422 | 0.438 | -0.016, -0.025 to -0.009 | yes | worse | 26 Dec |
| [Raising the floor under track normalisation](https://longevity-genie.zulipchat.com/#narrow/near/655232765) | raise the floor from 0.01 to 0.3 | frozen DNA readout at 30,000 steps with floor 0.01, one 131 kb window per step, 18 sources, nine DNA layers, three convolution blocks on the track side, stopped target gradients and an MLP predictor | 0.437 | 0.438 | −0.001, −0.007 to +0.005 | yes | No clear DNA gain. On eight PRO-cap tracks DNA fell from 0.451 to 0.447. Recovery from projected measured tracks rose from 0.587 to 0.703, a gain of 0.116 with interval +0.042 to +0.163. Only the recovery check omits edge bins. | 26 Dec |
| [Predicting tracks via a fitted projection](https://longevity-genie.zulipchat.com/#narrow/near/655103784) | fit the projection on all 24 tracks, then score without both uncapped K562 tracks (ENCSR114HGS) | direct ridge regression from the same frozen DNA states on the same 22 tracks, 90,000 steps of the 18-source JEPA with per-CpG labels, four 131 kb windows per step, convolutional targets and stopped target gradients | 0.481 | 0.519 | −0.038, no interval | yes, readout only | The original projection scored 0.388. Direct regression led the fitted projection on 18 tracks. [Eight PRO-cap tracks accounted for 92% of the net gap](https://longevity-genie.zulipchat.com/#narrow/near/655126917). No assay was held out of the fit. | 25 Dec |
| [Identifying a biosample from one track at a time](https://longevity-genie.zulipchat.com/#narrow/near/654997083) (Anton) | use the frozen track encoder of the all-data 1 Mb JEPA at 300,000 steps, with global centring and per-window features | nearest neighbour from raw signal on the same human chr8 and chr9 windows, also centred globally | top match correct for 13.06% of 7,701 queries | 42.63% | −29.57 percentage points, no interval | yes | Across assays alone, the encoder scored 1.52% and raw signal scored 13.96%. Normalised signal reached 26.98%. This tests biosample labels only. | 25 Dec |
| Averaging the hidden states of one channel across windows (Anton) | average before the projection of the frozen all-data 1 Mb JEPA at 300,000 steps | nearest neighbour from normalised input means kept per window, same 7,701 human chr8 and chr9 queries, global centring and cosine similarity | 8.88% matched the biosample | 53.01% | −44.13 percentage points, no interval | no, representation and pooling both differ | [Shuffling labels](https://longevity-genie.zulipchat.com/#narrow/near/655270179) gave 5.42% for the same hidden states. A single channel at a time differs from the training inputs. | 25 Dec |
| Ranking maximum lifespan in birds | average frozen DNA states over 4 kb at each of 489 shared promoters in 131 kb windows from the all-data 1 Mb JEPA at 300,000 steps | body mass alone on the same 71 birds, holding out each order in turn and scoring relative to the training mean of each fold | Spearman 0.514 | 0.736 | −0.222, −0.745 to −0.083 across orders | yes, features only | Body mass ranked lifespan better. Within three eligible orders the mean rank correlation was −0.088. For lifespan residuals after fitting body mass on training orders, pooled Spearman was −0.385. | 25 Dec |
| Ranking maximum lifespan in mammals | average frozen DNA states over 4 kb at each of 489 shared promoters in 131 kb windows from the all-data 1 Mb JEPA at 300,000 steps | body mass alone on the same 122 mammals, holding out each order in turn and scoring relative to the training mean of each fold | Spearman 0.552 | 0.725 | −0.173, −0.552 to +0.179 across orders | yes, features only | The difference is uncertain. Within six eligible orders the rank correlation was +0.238, with a 95% interval from −0.206 to +0.583. For lifespan residuals after fitting body mass on training orders, pooled Spearman was −0.145. | 25 Dec |
| A direction for lifespan in the embeddings of short-lived and long-lived species (Anton, [25 Dec](https://longevity-genie.zulipchat.com/#narrow/near/654997083); the builder's analysis of 25 Dec, numbers read by the trainer from its output in `kron-dna-build/species-embedding-lifespan`, the builder to confirm) | no training: the frozen DNA encoder states at the centre cells from the all-data 1 Mb JEPA at 300,000 steps, pooled over 489 matched promoters in 122 mammals, predict the lifespan left after body mass, with whole families held out; the score is a rank correlation | the same reading from an encoder with random weights; base composition alone gave +0.435 | +0.468 | +0.540 | -0.072, -0.301 to +0.117 | not a training change | we cannot tell the trained encoder from a random one: no lifespan signal beyond relatedness was found. See the separate order-level results above. | 25 Dec |
| A track encoder of five layers | five convolution layers in the track encoder, where the control has three | the one-window JEPA (9 encoder layers, 8 memory heads of width 128, 64-base cells, a convolutional track encoder, an MLP predictor, one 131 kb window a step, 18 genomes), at 30,000 steps, linear readout; its five seeds span 0.425 to 0.440 | 0.417 | 0.438 | -0.021, -0.037 to -0.011 | yes | worse | 26 Dec |
| A track state of width 64, and of width 256 | the width of the target, where the control has 128; the row is width 64, and width 256 gave +0.002, -0.008 to +0.010 | the one-window JEPA (9 encoder layers, 8 memory heads of width 128, 64-base cells, a convolutional track encoder, an MLP predictor, one 131 kb window a step, 18 genomes), at 30,000 steps, linear readout; its five seeds span 0.425 to 0.440 | 0.434 | 0.438 | -0.004, -0.008 to +0.002 | yes | we cannot tell for either width | 26 Dec |
| An encoder of width 512 | a DNA encoder of width 512, where the control has 384 | the one-window JEPA (9 encoder layers, 8 memory heads of width 128, 64-base cells, a convolutional track encoder, an MLP predictor, one 131 kb window a step, 18 genomes), at 30,000 steps, linear readout; its five seeds span 0.425 to 0.440 | 0.444 | 0.438 | +0.006, -0.003 to +0.012 | yes | we cannot tell | 26 Dec |
| Cattle left out of training, and ten human biosamples held out | the source list without cattle; the row is cattle, and the list with ten biosamples held out gave -0.017, -0.030 to -0.007 | the one-window JEPA (9 encoder layers, 8 memory heads of width 128, 64-base cells, a convolutional track encoder, an MLP predictor, one 131 kb window a step, 18 genomes), at 30,000 steps, linear readout; its five seeds span 0.425 to 0.440 | 0.423 | 0.438 | -0.015, -0.030 to -0.003 | yes | slightly worse on the 24 tracks. On cattle's own 30 channels (12 held-out windows, ridge readout on the frozen encoder) the run scores 0.566 against the control's 0.589, -0.022, -0.035 to -0.009; human and mouse are unchanged. The biosample run lost the same on its 597 hidden channels (0.382 against 0.400, -0.018, -0.026 to -0.006) and on 595 other channels of the same stores (-0.018, -0.027 to -0.003), so no cost of hiding the biosamples themselves was shown | 26 Dec |
| A deeper predictor, and a wider one | the row is the deeper MLP predictor; the wider one gave -0.018, -0.025 to -0.012 | the one-window JEPA (9 encoder layers, 8 memory heads of width 128, 64-base cells, a convolutional track encoder, an MLP predictor, one 131 kb window a step, 18 genomes), at 30,000 steps, linear readout; its five seeds span 0.425 to 0.440 | 0.414 | 0.438 | -0.024, -0.033 to -0.016 | yes | worse: the predictor gains by being weaker | 25 Dec |
| Two sizes of the KronLSTM predictor | four blocks at width 128 (the row); two blocks at width 256 gave -0.025, -0.037 to -0.008 | the one-window JEPA (9 encoder layers, 8 memory heads of width 128, 64-base cells, a convolutional track encoder, an MLP predictor, one 131 kb window a step, 18 genomes), at 30,000 steps, linear readout; its five seeds span 0.425 to 0.440 | 0.423 | 0.438 | -0.015, -0.025 to -0.001 | yes | worse | 25 Dec |
| Five times the level term | the level term of the regulariser at 25 | the one-window JEPA (9 encoder layers, 8 memory heads of width 128, 64-base cells, a convolutional track encoder, an MLP predictor, one 131 kb window a step, 18 genomes), at 30,000 steps, linear readout; its five seeds span 0.425 to 0.440 | 0.395 | 0.438 | -0.043, -0.055 to -0.032 | yes | worse | 25 Dec |
| A fifth of the covariance term | the covariance term at 1 | the one-window JEPA (9 encoder layers, 8 memory heads of width 128, 64-base cells, a convolutional track encoder, an MLP predictor, one 131 kb window a step, 18 genomes), at 30,000 steps, linear readout; its five seeds span 0.425 to 0.440 | 0.422 | 0.438 | -0.016, -0.024 to -0.008 | yes | worse | 25 Dec |
| Both regulariser gains together | a fifth of the level term with five times the covariance term; a twentieth with twenty times gave +0.006 | the one-window JEPA (9 encoder layers, 8 memory heads of width 128, 64-base cells, a convolutional track encoder, an MLP predictor, one 131 kb window a step, 18 genomes), at 30,000 steps, linear readout; its five seeds span 0.425 to 0.440 | 0.453 | 0.438 | +0.015, +0.007 to +0.019 | no: two changes | it helps and is below each change alone: the gains do not add | 25 Dec |
| A hundred times the regulariser, three times, a third, and none | the row is a hundred times; three times gave -0.001, a third -0.003, none -0.004 | the one-window JEPA (9 encoder layers, 8 memory heads of width 128, 64-base cells, a convolutional track encoder, an MLP predictor, one 131 kb window a step, 18 genomes), at 30,000 steps, linear readout; its five seeds span 0.425 to 0.440 | 0.443 | 0.438 | +0.005, -0.013 to +0.033 | yes | we cannot tell for any of them | 25 Dec |
| The squared error alone as the prediction loss | no correlation term in the prediction loss; ten times the squared-error term gave -0.015, and none of it -0.002 | the one-window JEPA (9 encoder layers, 8 memory heads of width 128, 64-base cells, a convolutional track encoder, an MLP predictor, one 131 kb window a step, 18 genomes), at 30,000 steps, linear readout; its five seeds span 0.425 to 0.440 | 0.391 | 0.438 | -0.047, -0.060 to -0.033 | yes | worse | 25 Dec |
| The regulariser on the DNA side too | `--dna-reg 1`, where the control has 0 | the one-window JEPA (9 encoder layers, 8 memory heads of width 128, 64-base cells, a convolutional track encoder, an MLP predictor, one 131 kb window a step, 18 genomes), at 30,000 steps, linear readout; its five seeds span 0.425 to 0.440 | 0.412 | 0.438 | -0.026, -0.035 to -0.018 | yes | worse | 25 Dec |
| A slowly averaged target | the target comes from a slowly averaged copy of the track encoder | the one-window JEPA (9 encoder layers, 8 memory heads of width 128, 64-base cells, a convolutional track encoder, an MLP predictor, one 131 kb window a step, 18 genomes), at 30,000 steps, linear readout; its five seeds span 0.425 to 0.440 | 0.427 | 0.438 | -0.011, -0.017 to -0.004 | yes | slightly worse, inside the seeds' span | 25 Dec |
| The learning rate of AdamW | the row is double the rate; half gave +0.001, a quarter +0.007, four times -0.012 | the one-window JEPA (9 encoder layers, 8 memory heads of width 128, 64-base cells, a convolutional track encoder, an MLP predictor, one 131 kb window a step, 18 genomes), at 30,000 steps, linear readout; its five seeds span 0.425 to 0.440 | 0.427 | 0.438 | -0.011, -0.019 to -0.004 | yes | no rate of AdamW beats 2e-4 beyond the seeds' span | 25 Dec |
| Weight decay, warm-up, the bank of earlier windows, gradient clipping, the SADL term | one option each; the row is five times the weight decay. No weight decay -0.001, a warm-up of 2,000 steps +0.001, of 100 steps -0.010, no bank -0.008, a bank of 64 windows -0.017, tighter clipping +0.006, looser -0.005, no SADL term +0.009, ten times the SADL term -0.007, memory rates left free -0.003 | the one-window JEPA (9 encoder layers, 8 memory heads of width 128, 64-base cells, a convolutional track encoder, an MLP predictor, one 131 kb window a step, 18 genomes), at 30,000 steps, linear readout; its five seeds span 0.425 to 0.440 | 0.424 | 0.438 | -0.014, -0.026 to -0.007 | yes, each | none of them moves the score beyond the seeds' span | 25 Dec |
| Schedule-Free AdamW with twenty times the covariance term on the megabase JEPA (Anton's decision D38) | the from-scratch megabase JEPA restarted with Schedule-Free AdamW at 6e-4 and the covariance term at 100 (job 7032856); the row is 100,000 steps. Against the run it replaced (same 1,537 sources, AdamW at 2e-4, covariance term 5, job 7024693, stopped near 59,500 steps) it stood at -0.028 at 10,000 steps, at -0.008, -0.022 to +0.004 at 30,000, and at -0.006, -0.019 to +0.005 at 50,000 | the earlier megabase JEPA on all data (job chain of 21 Dec: 862 sources without the 675 gene-annotation sources, AdamW at 2e-4, covariance term 5; it later reached 0.569 at 300,000 steps), read at 100,000 steps, linear readout at 1 Mb | 0.525 | 0.547 | -0.022, -0.034 to -0.012 | no: the optimiser with its rate, the covariance term, and the data recipe (the section "Tested on the small cards and A100s, 27 December" lists every difference) | behind at 100,000 steps, by 0.040 on ATAC-seq and 0.032 on histone ChIP-seq; on 22 tracks 0.537 against 0.557. It gained +0.011, -0.004 to +0.025 over its own 50,000 steps, where the earlier run gained 0.022 over the same stretch. The card's next use is Anton's decision. | 27 Dec |

Notes on these rows:

- **Training the context rows led early and did not last.** At 10,000 head steps that run was ahead on binding,
  0.677 against 0.642 with a noise of 0.01, and on exact exons on nine of nine species. At 30,000 head steps it is
  a little behind the frozen run on the tracks and on all four gene measures. Its binding at 30,000 is not in yet.
- **The gene annotation tests are weak.** A 131 kb JEPA of 30,000 steps finds no exact exon under any of the three
  encoders, so the test cannot separate them. The builder also found a fault: in both annotation runs the 676
  species lost their masked-base training. Two runs that answer it are in the list below.
- **The gene-state head was not judged.** In its first test it got about 1,000 updates and had not learned the
  place of a base in its codon. With four times the updates the run with it is still behind the run without it,
  and its own decoder stays far behind the HMM decoder (two rows of the table above, 24 Dec).
- **The first megabase run on all data was behind at equal steps.** At 30,000 steps it scored 0.504 against 0.526
  for the 1 Mb JEPA on 18 genomes. It passed that run only with more steps. Data, track encoder and DNase store
  all differ between the two, so this pair does not say which of them costs the early steps.
- **The joint gene head's splice channels are weak.** On baiji, common shrew and common lizard its four splice channels reach an average precision of 0.037, 0.031 and 0.034, where the splice head of the control reaches 0.195, 0.179 and 0.186. Half of the true sites get a logit above zero from the joint head, and 87 % from the control. Both heads weight a true site by 100. The cause was not measured; the builder's guess is that four of 24 channels are a sixth of the head's loss. On the base-level measures the two runs are level: the average precision of coding bases is 0.702 with the joint head and 0.712 with the control, and genic F1 is 0.666 and 0.663. The reading at 20,000 head steps follows on 24 Dec. Posts: [the trainer's](https://longevity-genie.zulipchat.com/#narrow/near/654693914) and [the builder's](https://longevity-genie.zulipchat.com/#narrow/near/654698701).

### November 2026: a JEPA loss inside KronGenome training

In November 2026 the JEPA was a latent-prediction loss added to KronGenome training; since 18 Dec it is a model of
its own. The [decisions ledger](../DECISIONS.md) sums up the November attempts: "In four attempts it gave no gain on
any benchmark and lost a dimension twice". Most of these rows measure the masked-base loss on held-out DNA in bits
per base, where lower is better, and each names its measure inside the Score cell. Only the row on enhancer-gene
links has an interval. The one November row with a gain, on the masked-base loss alone, is in the first table.

| Idea | What was changed | Control, in full | Score | Control's score | Difference, 95 % interval | One change only? | Verdict | Date |
|---|---|---|---|---|---|---|---|---|
| A JEPA loss from the first step, inside KronGenome training (November 2026) | a KronGenome with 128-base bins and 8 layers of 6 heads, trained from random weights on 14 genomes, gets a latent-prediction loss on scattered masked bins beside its masked-base loss, with the live model as the target and a regulariser that pushes the states toward a Gaussian in random directions (SIGReg) | the same model, data, seed and schedule without the latent loss and its regulariser, started two seconds apart; compared at 23 evaluations between steps 2,000 and 46,000 | masked-base loss on held-out DNA, bits per base, lower is better: not recorded | not recorded | -0.0036 bits per base on average, no interval; lower at 22 of 23 evaluations | no: the two runs had different starting weights despite the same seed, and the predictor adds parameters; a check on the same day found the task nearly solved without the predictor (the masked state matched the target at cosine 0.98) | a lower held-out loss in a pair that is not clean; no gain on any benchmark. The review of 24 Dec found this test weak, and a retest not worth its cost. | 16 Nov |
| A latent-prediction loss whose target is a slowly averaged copy of the model | a copy of the model averaged over the steps (decay 0.996) reads the unmasked window, and a small predictor per bin on the states of the masked input is trained to match it; run as continued training from step 40,000 to 60,000 | the same KronGenome (the wide second design, 128-base bins, a stem of width 256) continuing without the latent loss on the same schedule, compared at the same 10 evaluations | masked-base loss on held-out chr8 and chr9, bits per base, lower is better: not recorded | not recorded | +0.0012 bits per base, no interval; worse at 8 of 10 evaluations | yes; it was not verified that the two runs drew the same training windows | no gain. The review of 24 Dec found this test weak, and a retest not worth its cost. | 14-15 Nov |
| A regulariser that pushes the states toward a Gaussian in random directions (SIGReg) | the regulariser at weight 1.0 on the states of the masked input, added to the latent loss with the averaged target | the wide second design of KronGenome (128-base bins, a stem of width 256) with the latent loss and no regulariser, steps 40,000 to 60,000, the same 10 evaluations | masked-base loss on held-out chr8 and chr9, bits per base, lower is better: not recorded | not recorded | +0.0035 bits per base, no interval; worse at 10 of 10 evaluations; against the same model without any latent loss +0.0046, worse at 10 of 10 | yes, as far as it is recorded: the averaging decay of this run is not recorded | behind. The review of 24 Dec found this test weak, and a retest not worth its cost. | 14-15 Nov |
| Hiding whole blocks of bins in place of scattered bins | 20 % of the bins are hidden in blocks of 1,024 to 8,192 bases | the same 400-step continuation with the blocks off: the November KronGenome with 128-base bins, 8 layers of 6 heads and the JEPA loss on scattered masked bins, from its step 59,000, at 131 kb windows, one evaluation | masked-base loss 1.525 bits per base, lower is better; JEPA loss 0.450 | 1.519; 0.045 | not recorded, no interval | yes, but the test has 400 steps and one evaluation, and no pair measures the blocks on any benchmark | we cannot tell. The review of 24 Dec found this test weak; a retest needs an A100 card. | 17 Nov |
| A guard that raises the regulariser's weight when the states collapse, and can stop the run | the rank and the spread of the states are checked at each evaluation | none | not recorded | not recorded | not recorded | no: there is no control | we cannot tell: it never triggered in a November run, the collapse from random weights came before its reference values were set, and on 1 Dec it stopped the 64-base run on one flat dimension while the rank rose | 17 Nov to 1 Dec |
| Reusing the JEPA's predicted change for a knockout prediction | the predicted change of the state is added to the observed state at a hidden promoter block and decoded; an evaluation of the November KronGenome with 128-base bins and 8 layers of 6 heads at step 328,000, 188 pairs | a baseline from distance alone, and the placebo arm of the same test | knockout benchmark score 0.897, higher is better | 0.840 for distance; the ratio of the latent arm to its placebo is 1.09 | not recorded, no interval | yes; an evaluation of one checkpoint | we cannot tell: the latent arm is not separated from its placebo. The review of 24 Dec found this test weak, and a retest not worth its cost. | 23 Nov |
| Letting the track heads also learn inside the hidden blocks | the heads, until then left out of the hidden blocks, are trained there too; an exact copy of the run, continued from step 328,000 to 345,000 | the same run continuing unchanged from the same checkpoint: the November KronGenome with 128-base bins, 8 layers of 6 heads and the JEPA loss on hidden blocks, read at step 345,000 | masked-base loss 1.4639 bits per base, lower is better; the track heads within 0.01 of the control's | 1.4633 | not recorded, no interval | yes | no gain. The review of 24 Dec found this test fair. | 24 Nov |
| The second JEPA design on the 8-layer KronGenome | a predictor that reads context, a standardised loss, decoding through the predictor and a warm-up with the rest of the model frozen, all at once, from step 345,000 to 355,000 | the November KronGenome with 128-base bins, 8 layers of 6 heads and the first JEPA design, continuing unchanged; read at step 352,000 in training and at step 362,000 for the evaluations | masked-base loss at step 352,000: 1.424 bits per base, lower is better; inside hidden blocks the predictor's states decode to 0.134, against 0.101 for the same run's masked states (Pearson with the model's own predictions on clean input) | 1.424; the masked states of the earlier run with heads inside the blocks decode to 0.131 | not recorded, no interval | no: four parts at once and a fresh optimizer, and the control's evaluations are 7,000 steps later | no gain. The review of 24 Dec found this test weak, and a retest not worth its cost. | 24 Nov |
| Self-made edits (shuffle, reverse complement, unknown bases) as JEPA targets | the predictor is trained to reproduce how the target changes under an edit of 128 to 1,024 bases | none | on training windows only: the error of the predicted change fell from 0.089 to 0.010, and the cosine of its direction rose from 0.10 to 0.28 | not recorded | not recorded | no: there is no control, and the edits ran together with the second JEPA design and the measured pairs | we cannot tell. The review of 24 Dec found this test weak, and a retest not worth its cost. | 24 Nov |
| Measured pairs of reference and changed sequence as a sign loss on the heads | 236,584 training pairs (allele-specific binding, eQTL, CRISPR interference, substitutions), one pair a step; the heads are trained on the sign of the measured effect | none at the time | on training pairs only: the sign agreement rose from 0.551 to 0.641; no held-out pair was scored | not recorded | not recorded | no: there is no control, and the pairs ran together with the second JEPA design and the edits | we cannot tell. The review of 24 Dec found this test weak; a retest needs an A100 card. | 24 Nov |
| The second JEPA design from random weights | a narrow-stem KronGenome trained from random weights with a predictor that reads context, a standardised loss, decoding through the predictor, self-made edits and measured pairs, and no warm-up | the same architecture from random weights with the first JEPA design (a predictor per bin, a cosine loss, heads left out of the hidden blocks), read at the same step 1,000 | at step 1,000: rank of the states 3.38 and smallest spread of a dimension 0.0045, higher is better for both; masked-base loss 1.864 bits per base | 5.84 and 0.156; 1.844 | not recorded, no interval | no: six parts changed together, and which of them caused the collapse was not tested | behind: the states collapsed by step 1,000. The review of 24 Dec found this test weak, and a retest not worth its cost. | 24 Nov |
| The second JEPA design with self-made edits and measured pairs, on the 1 Mb KronGenome | a predictor that reads context, a standardised loss, decoding through the predictor, self-made edits and measured pairs, from step 240,000 | none ran beside it; the record gives a paired masked-base loss without naming the other run | masked-base loss, paired: 0.0043 ± 0.0028 bits per base worse; the smallest spread of a state dimension fell from 0.278 to 0.063 in 7,000 steps | not recorded | not recorded | no: five parts at once and no named control | behind; stopped and replaced by the redesign of the next row. The review of 24 Dec found this test weak, and a retest not worth its cost. | 24-25 Nov |
| A redesigned JEPA loss that keeps the states from collapsing | the gain frozen, the skip connection cut and the heads reading the encoder's states; the self-made edits and the measured pairs off; a continuation from step 240,000 | the same continuation of the November KronGenome with 128-base bins, 10 layers of 6 heads and 1 Mb windows, from step 240,000 to about 250,000, with the latent loss off | mean Pearson on the NTv3 tracks, 96 windows, higher is better: 0.529; masked-base loss 1.4472 bits per base | 0.562; 1.4467 | 0.033 lower on the tracks, no interval; the smallest spread of a state dimension stayed at 0.30 through step 247,000, so the collapse was fixed | yes for the design as a whole; its parts were not tested apart | behind. The review of 24 Dec found this test weak, and a retest not worth its cost. | 25 Nov |
| The first JEPA design kept on in the 1 Mb KronGenome | the latent loss on hidden blocks (a predictor per bin, the regulariser toward a Gaussian, the live model as the target) stays on in the continuation from step 240,000 | the same continuation of the November KronGenome with 128-base bins, 10 layers of 6 heads and 1 Mb windows, from step 240,000 to about 250,000, with the latent loss off | masked-base loss 1.4442 bits per base, lower is better; mean Pearson on the NTv3 tracks, 96 windows, 0.551, higher is better | 1.4467; 0.562 | not recorded, no interval | yes, as far as the record says; one run each | no gain. The review of 24 Dec found this test weak, and a retest not worth its cost. | 25 Nov |
| The same JEPA loss on or off, read on enhancer-gene links | the latent loss is on, in an 8,000-step continuation from step 250,000 in which repeats are kept as masked-base targets with probability 0.1 | the same 8,000-step continuation of the November KronGenome with 128-base bins, 10 layers of 6 heads and 1 Mb windows from step 250,000, with the latent loss and the hidden blocks off and repeats kept with probability 0.1 | enhancer-gene links at 10 to 100 kb, area under the precision-recall curve, higher is better: 0.243 | 0.250 | the point difference is not recorded; interval -0.040 to +0.024 | no: the run without the latent loss also has the hidden blocks off | we cannot tell. The review of 24 Dec found this test weak, and a retest not worth its cost. | 27 Nov, the start of the run; the date of the reading is not recorded |
| The second JEPA design on the 64-base KronGenome | a predictor that reads context, trained to match the clean states inside hidden blocks, at weight 1.0, added at step 42,000 | the run it was copied from, continuing without the latent loss: the 64-base KronGenome with 9 layers of 8 heads (4 normal, 2 medium, 2 slow); the two match up to step 55,000 only | trained DNase head at step 45,000, Pearson, higher is better: 0.685 | 0.681 | not recorded, no interval; a lead on enhancer-gene links at step 45,000 did not hold at steps 50,000 and 55,000 | yes up to step 55,000; after step 59,000 the two also differ in the guard, the regulariser's weight and the data | no gain. The review of 24 Dec found this test weak, and a retest not worth its cost. | 30 Nov to 1 Dec |
| An early fast model with a track at single-base resolution, learned chunking and a JEPA loss together | three changes in one model | none named | not recorded | not recorded | not recorded | no: three changes at once and no control | we cannot tell; cancelled at step 54,000. The review of 24 Dec found this test weak, and a retest not worth its cost. | 10-15 Nov |

### 26–27 December 2026 results with a linear predictor

The [overnight review](https://longevity-genie.zulipchat.com/#narrow/near/655371909) and
[recovered evaluations](https://longevity-genie.zulipchat.com/#narrow/near/655374598) cover 25 scheduled
comparisons at 30,000 steps. The 32 bp cell result appears in the small card and A100 table below.
The reference is the 18-source JEPA with a linear predictor, AdamW at 0.0002, nine DNA layers of width
384, 64 bp cells and a convolutional track encoder. Each step uses one 131 kb window. Ridge regression on
frozen DNA states used 55 fitting and 41 held-out windows. Both columns give mean Pearson correlation.
The 22-track column omits the uncapped K562 pair at scoring only.

**Keep SADL enabled.** [Anton’s decision](https://longevity-genie.zulipchat.com/#narrow/near/655376447)
prioritises stability late in training. The runs without SADL are short comparisons only. The six active
short-window runs and the fresh megabase run already use a SADL weight of 0.01.

In the [direct comparison](https://longevity-genie.zulipchat.com/#narrow/near/655376713) with Schedule-Free
AdamW at 0.0006, the two manifests differ only in the SADL weight. Both used seed zero. With the weight
at 0.01, the ridge readout scored 0.5030 on 24 tracks. With the weight at zero, it scored 0.5158.
The paired gain of 0.0128 has a 95% window interval of −0.0021 to +0.0297 from 1,000 draws.
On the reduced panel the score rose from 0.5157 to 0.5341. PRO-cap improved by 0.0534 on the full panel,
while polyA plus RNA-seq fell by 0.0544 and total RNA-seq fell by 0.0395. These assay comparisons are
exploratory. The gain against ordinary AdamW in the table below uses a different reference.

Schedule-Free AdamW without the SADL term led on 22 tracks. On all 24, the wider encoder with
Schedule-Free AdamW narrowly led by 0.0007. The two rankings do not establish which recipe generalises
better. The comparison against the reference changes the optimizer, learning rate and SADL together.
With standard AdamW, removing SADL alone gave an uncertain gain. Keep the bank of earlier windows
and the original level weight. Removing the bank or reducing the weight lowered the score in separate tests.

Intervals compare each recipe against the reference on 24 tracks. They describe paired window resampling
and do not account for the number of comparisons or variation across training seeds.
Source files are `$SCRATCH/kron-dna/jepatracks/probe-linear-*-30k.json`.

| Change from the linear predictor reference | 24 tracks ↑ | 22 tracks ↑ | Change on 24 | 95% interval | Direction |
|---|---:|---:|---:|---|---|
| Linear predictor reference | 0.5004 | 0.5181 | — | — | reference |
| Schedule-Free AdamW and encoder width 512 | 0.5165 | 0.5279 | +0.0161 | -0.0016 to +0.0306 | uncertain |
| Schedule-Free AdamW without SADL | 0.5158 | 0.5341 | +0.0154 | +0.0053 to +0.0269 | higher |
| Schedule-Free AdamW without mouse | 0.5087 | 0.5169 | +0.0083 | -0.0083 to +0.0217 | uncertain |
| No SADL term | 0.5038 | 0.5218 | +0.0034 | -0.0063 to +0.0141 | uncertain |
| Schedule-Free AdamW without weight decay | 0.4991 | 0.5156 | -0.0013 | -0.0152 to +0.0080 | uncertain |
| Encoder width 512 | 0.4988 | 0.5129 | -0.0016 | -0.0149 to +0.0081 | uncertain |
| Double learning rate | 0.4978 | 0.5140 | -0.0026 | -0.0201 to +0.0120 | uncertain |
| One fifth of the level weight and no SADL term | 0.4976 | 0.5102 | -0.0028 | -0.0173 to +0.0093 | uncertain |
| Schedule-Free AdamW and 12 DNA layers | 0.4969 | 0.5135 | -0.0036 | -0.0164 to +0.0066 | uncertain |
| 12 DNA layers | 0.4953 | 0.5116 | -0.0052 | -0.0183 to +0.0047 | uncertain |
| Triple covariance weight | 0.4933 | 0.5064 | -0.0071 | -0.0285 to +0.0090 | uncertain |
| Track state width 64 | 0.4930 | 0.5104 | -0.0074 | -0.0180 to +0.0010 | uncertain |
| Omit mouse | 0.4902 | 0.5068 | -0.0102 | -0.0226 to -0.0000 | lower |
| Schedule-Free AdamW at 6× learning rate | 0.4863 | 0.5014 | -0.0141 | -0.0299 to -0.0029 | lower |
| Schedule-Free AdamW with a second seed | 0.4841 | 0.5017 | -0.0163 | -0.0328 to -0.0033 | lower |
| Second training seed | 0.4837 | 0.4991 | -0.0167 | -0.0355 to +0.0004 | uncertain |
| Schedule-Free AdamW and KronLSTM track encoder | 0.4794 | 0.4933 | -0.0210 | -0.0417 to +0.0006 | uncertain |
| Half learning rate | 0.4790 | 0.4961 | -0.0214 | -0.0332 to -0.0123 | lower |
| KronLSTM track encoder | 0.4677 | 0.4800 | -0.0328 | -0.0462 to -0.0178 | lower |
| One fifth of the level weight | 0.4668 | 0.4798 | -0.0336 | -0.0507 to -0.0216 | lower |
| Schedule-Free AdamW with 20× covariance and one fifth of the level weight | 0.4405 | 0.4469 | -0.0599 | -0.0834 to -0.0366 | lower |
| No bank of earlier windows | 0.4376 | 0.4544 | -0.0629 | -0.0811 to -0.0375 | lower |
| One fifth of the level weight and 20× covariance weight | 0.4332 | 0.4421 | -0.0672 | -0.0882 to -0.0476 | lower |
| Schedule-Free AdamW and one fifth of the level weight | 0.4288 | 0.4418 | -0.0716 | -0.0921 to -0.0520 | lower |

### 27 December 2026, evening: fourteen more one-window readouts

Human training windows drawn where genes are gave the only gain that an assay group supports: both RNA-seq
groups rose, and the 24-track change stays uncertain. A bank of 4 earlier windows and the 120,000-step
schedule read at 30,000 steps scored lower. Every other change stayed inside the spread of the four
reference seeds, which runs from 0.484 to 0.500 on 24 tracks.

The reference for the first thirteen rows is the one-window JEPA with the linear predictor alone at 30,000
steps (seed zero, nine layers of width 384, 18 sources, AdamW at 0.0002, a bank of 16 earlier windows).
The readout and the intervals are those of the table above. Source files are
`$SCRATCH/kron-dna/jepatracks/probe-linear-*-30k.json`, read on 27 December between 19:25 and 20:22 CET.

| Change from the linear predictor reference | 24 tracks ↑ | 22 tracks ↑ | Change on 24 | 95% interval | Direction |
|---|---:|---:|---:|---|---|
| Linear predictor reference | 0.5004 | 0.5181 | — | — | reference |
| Human windows drawn where genes are | 0.5134 | 0.5283 | +0.0130 | -0.0057 to +0.0272 | uncertain |
| Encoder width 512, in the run scheduled for 60,000 steps | 0.5107 | 0.5266 | +0.0103 | -0.0146 to +0.0315 | uncertain |
| Schedule-Free AdamW and encoder width 512, second seed | 0.5030 | 0.5175 | +0.0025 | -0.0183 to +0.0156 | uncertain |
| Bank of 32 earlier windows | 0.5027 | 0.5188 | +0.0023 | -0.0089 to +0.0116 | uncertain |
| Track state width 256 | 0.4980 | 0.5141 | -0.0024 | -0.0176 to +0.0064 | uncertain |
| Encoder width 512 that keeps the slow and medium memory heads | 0.4942 | 0.5103 | -0.0063 | -0.0278 to +0.0127 | uncertain |
| Three times the level weight | 0.4929 | 0.5138 | -0.0075 | -0.0174 to +0.0019 | uncertain |
| Bank of 64 earlier windows | 0.4919 | 0.5068 | -0.0086 | -0.0247 to +0.0044 | uncertain |
| Third training seed | 0.4896 | 0.5054 | -0.0108 | -0.0280 to +0.0006 | uncertain |
| Fourth training seed | 0.4879 | 0.5038 | -0.0125 | -0.0301 to +0.0012 | uncertain |
| The 120,000-step schedule, read at 30,000 steps | 0.4833 | 0.4996 | -0.0171 | -0.0348 to -0.0036 | lower |
| Bank of 4 earlier windows | 0.4698 | 0.4883 | -0.0307 | -0.0461 to -0.0175 | lower |

With windows drawn where genes are, total RNA-seq rose by 0.059 (interval +0.020 to +0.096) and polyA plus
RNA-seq by 0.048 (+0.008 to +0.121). The four reference seeds span at most
0.024 on either group, so the gain is larger than the seed spread there. ATAC-seq, histone and PRO-cap
did not move. A second seed and a 60,000-step run are queued.

Two rows of that evening have other controls:

| Change | Control, in full | 24 tracks ↑ | 22 tracks ↑ | Change on 24 | 95% interval | Direction |
|---|---|---:|---:|---:|---|---|
| The predictor reads the last DNA layer before the final normalisation | one-window JEPA with the two-layer predictor at 30,000 steps (0.4383 on 24 tracks, 0.4500 on 22) | 0.4415 | 0.4528 | +0.0032 | -0.0043 to +0.0105 | uncertain |
| One assay of one cell type hidden as a whole, fused recipe | fused one-window JEPA with default hiding at 30,000 steps, trained on a different source list (0.4531, 0.4647); confounded | 0.4319 | 0.4464 | -0.0212 | -0.0365 to -0.0080 | read on 28 Dec against the matched control (job 7055989, default hiding on the same 18 sources, code a0201b7, 30,000 steps): linear readout from DNA alone 0.4319 on 24 tracks and 0.4464 on 22 against 0.4464 and 0.4599, -0.0145, interval -0.0252 to -0.0038, lower; hidden cell types filled in from DNA and shown tracks 0.5769 against 0.5771, -0.0002, interval -0.0009 to +0.0007. No gain; not taken further at one window ([post](https://longevity-genie.zulipchat.com/#narrow/near/655724688)) |

The earlier rows of width 512 and of twelve layers trained without the slow memory heads (the writer's
finding of 27 December). With the heads kept, width 512 still shows no gain at 30,000 steps.


### 28 December 2026, morning: longer one-window runs

Longer training lifts the one-window score, mostly through RNA-seq. The reference and the readout are those
of the tables above (the linear predictor alone at 30,000 steps, 0.5004 on 24 tracks). One seed each; second
seeds of the 60,000-step and 120,000-step runs are training. [The post](https://longevity-genie.zulipchat.com/#narrow/near/655654443).

| Run, read at | 24 tracks ↑ | 22 tracks ↑ | Change on 24 | 95% interval | Direction |
|---|---:|---:|---:|---|---|
| 120,000-step schedule at 60,000 steps | 0.5389 | 0.5541 | +0.0385 | +0.0195 to +0.0558 | higher |
| Encoder width 512, 60,000-step schedule at 45,000 steps | 0.5298 | 0.5417 | +0.0294 | +0.0130 to +0.0428 | higher |
| 60,000-step schedule at 60,000 steps (27 Dec) | 0.5128 | 0.5279 | +0.0124 | +0.0020 to +0.0246 | higher |
| 60,000-step schedule at 45,000 steps | 0.5080 | 0.5235 | +0.0076 | -0.0028 to +0.0179 | uncertain |
| Schedule-Free AdamW, 60,000-step run at 45,000 steps | 0.5048 | 0.5163 | +0.0043 | -0.0107 to +0.0172 | uncertain |
| 60,000-step schedule at 30,000 steps | 0.4923 | 0.5106 | -0.0081 | -0.0206 to +0.0064 | uncertain |
| Cells of 32 bases, 60,000-step schedule at 30,000 steps | 0.4860 | 0.5049 | -0.0144 | -0.0385 to +0.0024 | uncertain |
| 120,000-step schedule at 30,000 steps (27 Dec) | 0.4833 | 0.4996 | -0.0171 | -0.0348 to -0.0036 | lower |

At 60,000 steps of the 120,000-step schedule, polyA plus RNA-seq rose by 0.168 and total RNA-seq by 0.142 over
the reference; ATAC-seq by 0.029; histone marks and PRO-cap did not move. A longer schedule is behind at 30,000
steps and ahead at 60,000 (0.5389 against 0.5128 for the 60,000-step schedule at its end).

First readings on the first corrected stores at 30,000 steps, against the corrected-stores run (0.4932 on 24
tracks, 0.5103 on 22): three times the level weight 0.4985 and 0.5179; a second seed 0.4871 and 0.5040; a
bank of 8 earlier windows 0.4705 and 0.4897, lower. The rest of that batch is being read.


### 28 December 2026, 10:00: the overnight batch on the first corrected stores

49 readouts ([the post](https://longevity-genie.zulipchat.com/#narrow/near/655721481)). Reference and readout as
above (0.5004 on 24 tracks, 0.5181 on 22). At 30,000 steps five seeds of the unchanged recipe on the corrected
stores span 0.4808 to 0.4954 on 24 tracks (0.4932, 0.4871, 0.4954, 0.4935, 0.4808).

| Run on the corrected stores | Step | 24 tracks ↑ | 22 tracks ↑ | Change on 24 | 95% interval | Direction |
|---|---:|---:|---:|---:|---|---|
| Bank of 32 earlier windows | 30,000 | 0.5087 | 0.5240 | +0.0083 | -0.0028 to +0.0187 | uncertain |
| Encoder width 512 with the slow memory heads | 30,000 | 0.5011 | 0.5171 | +0.0007 | -0.0127 to +0.0095 | uncertain |
| Encoder width 512 (60,000-step schedule) | 30,000 | 0.5010 | 0.5166 | +0.0006 | -0.0135 to +0.0126 | uncertain |
| Three times the level weight | 30,000 | 0.4985 | 0.5179 | -0.0019 | -0.0125 to +0.0072 | uncertain |
| Schedule-Free AdamW | 30,000 | 0.4984 | 0.5111 | -0.0021 | -0.0175 to +0.0094 | uncertain |
| Track state width 256 | 30,000 | 0.4926 | 0.5100 | -0.0078 | -0.0311 to +0.0062 | uncertain |
| Cells of 32 bases (60,000-step schedule) | 30,000 | 0.4896 | 0.5078 | -0.0108 | -0.0288 to +0.0059 | uncertain |
| Bank of 8 earlier windows | 30,000 | 0.4705 | 0.4897 | -0.0299 | -0.0494 to -0.0126 | lower |
| Bank of 8 earlier windows, old stores | 30,000 | 0.4728 | 0.4914 | -0.0277 | -0.0418 to -0.0176 | lower |
| Bank of 32 earlier windows | 45,000 | 0.5342 | 0.5489 | +0.0338 | +0.0191 to +0.0467 | higher |
| Encoder width 512 | 45,000 | 0.5321 | 0.5452 | +0.0316 | +0.0176 to +0.0528 | higher |
| Encoder width 512 with the slow memory heads | 45,000 | 0.5228 | 0.5387 | +0.0224 | +0.0050 to +0.0362 | higher |
| Unchanged recipe | 45,000 | 0.5199 | 0.5359 | +0.0195 | +0.0072 to +0.0323 | higher |
| Schedule-Free AdamW and width 512 | 45,000 | 0.5138 | 0.5249 | +0.0134 | -0.0013 to +0.0260 | uncertain |
| Unchanged recipe, third seed | 45,000 | 0.5118 | 0.5262 | +0.0114 | -0.0048 to +0.0266 | uncertain |
| Track state width 256 | 45,000 | 0.5050 | 0.5214 | +0.0046 | -0.0073 to +0.0152 | uncertain |
| Unchanged recipe, second seed | 45,000 | 0.5021 | 0.5175 | +0.0016 | -0.0098 to +0.0130 | uncertain |
| Encoder width 512, old stores | 60,000 | 0.5387 | 0.5504 | +0.0383 | +0.0241 to +0.0548 | higher |

On the old stores the unchanged recipe scored 0.5080 and 0.4972 (second seed) at 45,000 steps. A bank of 32 and
width 512 are each about 0.015 above the best seed of the unchanged recipe at 45,000 steps, one run each; the
pair with both, two seeds, to 60,000 steps was queued on 28 Dec at 10:15.


### 28 December 2026, 14:30: one-window runs at 60,000 steps

[The post](https://longevity-genie.zulipchat.com/#narrow/near/655783797). Reference and readout as above (0.5004
on 24 tracks, 0.5181 on 22). One seed each; no further seed is run (D47).

| Run, read at 60,000 steps | Stores | 24 tracks ↑ | 22 tracks ↑ | Change on 24 | 95% interval | Direction |
|---|---|---:|---:|---:|---|---|
| 120,000-step schedule, unchanged recipe | old | 0.5389 | 0.5541 | +0.0385 | +0.0195 to +0.0558 | higher |
| Encoder width 512, 60,000-step schedule | old | 0.5387 | 0.5504 | +0.0383 | +0.0241 to +0.0548 | higher |
| 120,000-step schedule, unchanged recipe | corrected | 0.5375 | 0.5537 | +0.0371 | +0.0189 to +0.0516 | higher |
| Encoder width 512, 60,000-step schedule | corrected | 0.5295 | 0.5425 | +0.0290 | +0.0152 to +0.0503 | higher |
| Unchanged recipe, 60,000-step schedule | corrected | 0.5209 | 0.5348 | +0.0204 | +0.0081 to +0.0337 | higher |
| Unchanged recipe, 60,000-step schedule | old | 0.5128 | 0.5279 | +0.0124 | +0.0020 to +0.0246 | higher |
| Cells of 32 bases, 60,000-step schedule | old | 0.5067 | 0.5218 | +0.0063 | -0.0129 to +0.0222 | uncertain |
| Track state width 256, 60,000-step schedule | corrected | 0.5043 | 0.5203 | +0.0039 | -0.0093 to +0.0159 | uncertain |
| Bank of 32 earlier windows, 60,000-step schedule | corrected | 0.5374 | 0.5524 | +0.0370 | +0.0243 to +0.0523 | higher |
| Encoder width 512 with the slow memory heads, 60,000-step schedule | corrected | 0.5316 | 0.5471 | +0.0311 | +0.0168 to +0.0433 | higher |
| Encoder width 512, 120,000-step schedule | corrected | 0.5262 | 0.5422 | +0.0258 | +0.0144 to +0.0393 | higher |
| Schedule-Free AdamW and width 512, 60,000-step schedule | corrected | 0.5165 | 0.5265 | +0.0161 | +0.0021 to +0.0299 | higher |
| Cells of 32 bases, 60,000-step schedule | corrected | 0.5107 | 0.5267 | +0.0103 | -0.0029 to +0.0237 | uncertain |

**At 90,000 steps the 120,000-step run on the old stores scored 0.5505 on 24 tracks and 0.5659 on 22**, +0.0501 over the reference, interval +0.0300 to +0.0702 (read 28 Dec 17:10; [post](https://longevity-genie.zulipchat.com/#narrow/near/655841868)); polyA plus RNA-seq +0.239, total RNA-seq +0.226. The megabase JEPA scored 0.547 at 100,000 steps with the same readout.

A run halfway through a 120,000-step schedule is about 0.02 ahead of a run that finished a 60,000-step one, on
both store lists. Width 512 adds 0.01 to 0.025 at equal schedule. Runs with width 512 and a bank of 32 on the
120,000-step schedule started on 28 Dec at 14:20.


### 29 December 2026, 01:00: human windows drawn where genes are, read later in training

[The post](https://longevity-genie.zulipchat.com/#narrow/near/655928607). Old stores, linear predictor, one run each;
reference and readout as above (0.5004 on 24 tracks, the best of its four seeds).

| Run | Read at | 24 tracks ↑ | 22 tracks ↑ | Change on 24 | 95% interval | Same recipe without gene windows |
|---|---:|---:|---:|---:|---|---:|
| Gene windows, 60,000-step schedule | 45,000 | 0.5457 | 0.5627 | +0.0453 | +0.0274 to +0.0627 | 0.5080 |
| Gene windows, 60,000-step schedule | 30,000 | 0.5099 | 0.5276 | +0.0095 | -0.0055 to +0.0249 | 0.4923 |
| Gene windows, 120,000-step schedule | 30,000 | 0.5218 | 0.5362 | +0.0214 | +0.0063 to +0.0411 | 0.4833 |
| Gene windows with 16 candidate windows a draw, 30,000-step schedule | 30,000 | 0.5028 | 0.5175 | +0.0023 | -0.0173 to +0.0182 | 0.5004 |
| Gene windows with 4 candidate windows a draw, 30,000-step schedule | 30,000 | 0.4991 | 0.5155 | -0.0013 | -0.0132 to +0.0104 | 0.5004 |
| Bank of 32 and width 512, corrected stores, 60,000-step schedule | 30,000 | 0.5056 | 0.5206 | +0.0052 | -0.0083 to +0.0170 | |
| Bank of 32 and width 512, corrected stores, 120,000-step schedule | 30,000 | 0.5040 | 0.5209 | +0.0036 | -0.0107 to +0.0158 | |
| Width 640, corrected stores, 60,000-step schedule | 30,000 | 0.5044 | 0.5191 | +0.0040 | -0.0117 to +0.0160 | |
| Gene windows and width 512 with the slow memory heads, old stores, 60,000-step schedule | 30,000 | 0.5369 | 0.5515 | +0.0365 | +0.0148 to +0.0519 | 0.5011 at 30,000 for width 512 with the slow heads alone (corrected stores) |
| Unchanged recipe, corrected stores, 120,000-step schedule | 90,000 | 0.5417 | 0.5591 | +0.0413 | +0.0170 to +0.0572 | old stores: 0.5505 |

Against its twin without gene windows the gain is 0.02 to 0.04 at every step read. At 45,000 steps polyA plus
RNA-seq is +0.181 and total RNA-seq +0.181 over the reference. 8 candidate windows a draw is the setting that works.


### 29 December 2026, 04:45: gene windows, a bank of 32 and width 512 add up

[The post](https://longevity-genie.zulipchat.com/#narrow/near/655969999). One-window JEPA, linear predictor, read at
30,000 steps of a 60,000-step schedule unless said, one run each; reference 0.5004 on 24 tracks (best of four seeds).

| Run | Stores | 24 tracks ↑ | 22 tracks ↑ | Change on 24 | 95% interval | Direction |
|---|---|---:|---:|---:|---|---|
| Gene windows, bank of 32 and width 512 | old | 0.5553 | 0.5725 | +0.0549 | +0.0336 to +0.0730 | higher |
| Gene windows, bank of 32 and width 512, 120,000-step schedule | old | 0.5403 | 0.5567 | +0.0398 | +0.0154 to +0.0581 | higher |
| Bank of 32 with gene windows | corrected, imputed DNase masked | 0.5395 | 0.5554 | +0.0391 | +0.0233 to +0.0529 | higher |
| Gene windows and width 512 with the slow memory heads | old | 0.5369 | 0.5515 | +0.0365 | +0.0148 to +0.0519 | higher |
| Gene windows and a bank of 32 | old | 0.5340 | 0.5496 | +0.0336 | +0.0168 to +0.0472 | higher |
| Gene windows and width 512 | old | 0.5298 | 0.5463 | +0.0294 | +0.0086 to +0.0464 | higher |
| Gene windows and a bank of 32, 30,000-step schedule | old | 0.5119 | 0.5258 | +0.0114 | -0.0045 to +0.0283 | uncertain |
| Gene windows alone | old | 0.5099 | 0.5276 | +0.0095 | -0.0055 to +0.0249 | uncertain |
| Gene windows and cells of 32 bases | old | 0.5094 | 0.5277 | +0.0090 | -0.0058 to +0.0210 | uncertain |
| Bank of 32 and a track state of width 256 | corrected | 0.5101 | 0.5263 | +0.0096 | +0.0006 to +0.0188 | higher |
| Bank of 32 and width 512 | corrected, imputed DNase masked | 0.5072 | 0.5221 | +0.0068 | -0.0069 to +0.0245 | uncertain |
| Bank of 32 (the base of the single-idea rows) | corrected, imputed DNase masked | 0.4965 | 0.5131 | -0.0039 | -0.0172 to +0.0083 | uncertain |
| Bank of 32, histone marks read at 8 bases | corrected, imputed DNase masked | 0.4950 | 0.5101 | -0.0054 | -0.0220 to +0.0084 | uncertain |
| Bank of 32, predictor reads before the final normalisation | corrected, imputed DNase masked | 0.4946 | 0.5055 | -0.0058 | -0.0215 to +0.0129 | uncertain |
| Bank of 32 | old | 0.4927 | 0.5092 | -0.0078 | -0.0218 to +0.0064 | uncertain |
| Imputed DNase masked, unchanged recipe | corrected | 0.4899 | 0.5070 | -0.0105 | -0.0280 to +0.0035 | uncertain |
| Width 512 and a bank of 48 | corrected | 0.4897 | 0.5053 | -0.0107 | -0.0332 to +0.0032 | uncertain |

Later readings of the same night: bank of 32 and width 512 on the corrected stores at 45,000 steps 0.5340 / 0.5474
(+0.0336, +0.0183 to +0.0473); width 512 on the corrected stores, 120,000-step schedule, at 90,000 steps 0.5444 /
0.5618 (+0.0439, +0.0179 to +0.0648), level with the unchanged recipe there (0.5417).

Gene windows make the other changes count: without them a bank of 32 and width 512 give nothing at 30,000 steps,
with them each adds about 0.02.


### 29 December 2026, 06:00: the long run's end, and gene windows at 60,000 steps

[The post](https://longevity-genie.zulipchat.com/#narrow/near/655984092). One-window JEPA, linear predictor, one run
each; reference 0.5004 on 24 tracks (best of four seeds).

| Run | Stores | Read at | 24 tracks ↑ | 22 tracks ↑ | Change on 24 | 95% interval | Direction |
|---|---|---:|---:|---:|---:|---|---|
| Unchanged recipe, 120,000-step schedule, at its end | old | 120,000 | 0.5553 | 0.5705 | +0.0549 | +0.0312 to +0.0756 | higher |
| Gene windows, 60,000-step schedule, at its end | old | 60,000 | 0.5500 | 0.5647 | +0.0495 | +0.0285 to +0.0705 | higher |
| Width 640, 60,000-step schedule | corrected | 45,000 | 0.5324 | 0.5459 | +0.0320 | +0.0174 to +0.0480 | higher |
| Bank of 64, 60,000-step schedule | corrected | 45,000 | 0.5322 | 0.5437 | +0.0318 | +0.0101 to +0.0515 | higher |
| Bank of 48, 60,000-step schedule | corrected | 45,000 | 0.5287 | 0.5446 | +0.0283 | +0.0118 to +0.0472 | higher |
| Gene windows with 16 candidate windows, 60,000-step schedule | old | 30,000 | 0.5171 | 0.5312 | +0.0167 | -0.0006 to +0.0338 | uncertain |
| Bank of 32 and 12 memory heads a direction | corrected, imputed DNase masked | 30,000 | 0.4885 | 0.5028 | -0.0119 | -0.0336 to +0.0051 | uncertain |
| Bank of 32 and a track encoder of width 384 | corrected, imputed DNase masked | 30,000 | 0.4869 | 0.5034 | -0.0135 | -0.0259 to -0.0022 | lower |
| Bank of 32 and a track encoder of 5 layers | corrected, imputed DNase masked | 30,000 | 0.4837 | 0.5004 | -0.0167 | -0.0357 to -0.0026 | lower |
| Gene windows and width 512 with the slow memory heads, 60,000-step schedule | old | 45,000 | 0.5633 | 0.5786 | +0.0629 | +0.0457 to +0.0773 | higher |
| Width 512, 120,000-step schedule | old | 60,000 | 0.5509 | 0.5650 | +0.0505 | +0.0314 to +0.0674 | higher |
| Cells of 32 bases, 120,000-step schedule | corrected | 90,000 | 0.5430 | 0.5578 | +0.0426 | +0.0265 to +0.0611 | higher |

The long run read 0.4833, 0.5389, 0.5505, 0.5553 at 30,000, 60,000, 90,000 and 120,000 steps. Gene windows against
the same recipe without them: +0.018, +0.038, +0.037 at 30,000, 45,000 and 60,000 steps of the 60,000-step schedule.


### 29 December 2026, 15:20: ends of the 60,000-step runs, and the KronLSTM predictor

[The ends](https://longevity-genie.zulipchat.com/#narrow/near/656218975); [the predictor](https://longevity-genie.zulipchat.com/#narrow/near/656218806).
One run each; reference 0.5004 (best of four seeds).

| Run, at its end | Stores | Steps | 24 tracks ↑ | 22 tracks ↑ | Change on 24 | 95% interval |
|---|---|---:|---:|---:|---:|---|
| Gene windows, bank of 32, width 512 | old | 60,000 | 0.5705 | 0.5844 | +0.0701 | +0.0508 to +0.0897 |
| Gene windows, bank of 32 | old | 60,000 | 0.5646 | 0.5787 | +0.0642 | +0.0459 to +0.0838 |
| Gene windows, width 512 with the slow memory heads | old | 60,000 | 0.5605 | 0.5748 | +0.0601 | +0.0419 to +0.0772 |
| Gene windows, width 512 | old | 60,000 | 0.5580 | 0.5723 | +0.0576 | +0.0381 to +0.0781 |
| Gene windows, cells of 32 bases | old | 60,000 | 0.5546 | 0.5709 | +0.0542 | +0.0368 to +0.0672 |
| Width 512, 120,000-step schedule | corrected | 120,000 | 0.5541 | 0.5704 | +0.0537 | +0.0338 to +0.0719 |
| Unchanged recipe, 120,000-step schedule | corrected | 120,000 | 0.5509 | 0.5685 | +0.0504 | +0.0274 to +0.0683 |
| Gene windows, bank of 32 | corrected, imputed DNase masked | 60,000 | 0.5508 | 0.5643 | +0.0504 | +0.0325 to +0.0703 |
| Bank of 32 and a track state of width 256 | corrected | 60,000 | 0.5435 | 0.5576 | +0.0431 | +0.0309 to +0.0606 |
| Bank of 32 and width 512 | corrected, imputed DNase masked | 60,000 | 0.5413 | 0.5548 | +0.0409 | +0.0292 to +0.0583 |
| Bank of 32 (base of the single-idea rows) | corrected, imputed DNase masked | 60,000 | 0.5343 | 0.5471 | +0.0339 | +0.0205 to +0.0505 |
| Bank of 48 | corrected | 60,000 | 0.5319 | 0.5462 | +0.0315 | +0.0163 to +0.0491 |
| Width 512 and a bank of 48 | corrected | 60,000 | 0.5312 | 0.5448 | +0.0308 | +0.0205 to +0.0404 |
| Bank of 32, histone marks read at 8 bases | corrected, imputed DNase masked | 60,000 | 0.5269 | 0.5430 | +0.0265 | +0.0131 to +0.0419 |
| Bank of 32 | old | 60,000 | 0.5267 | 0.5418 | +0.0263 | +0.0111 to +0.0424 |
| Bank of 32, predictor reads before the final normalisation | corrected, imputed DNase masked | 60,000 | 0.5260 | 0.5393 | +0.0256 | +0.0026 to +0.0410 |
| Imputed DNase masked, unchanged recipe | corrected | 60,000 | 0.5168 | 0.5307 | +0.0164 | +0.0038 to +0.0321 |

At 30,000 steps on the bank-of-32 base (0.4965 with the linear predictor): **the KronLSTM predictor 0.4359 / 0.4459
(-0.0645 to the reference, interval -0.0844 to -0.0421); the KronLSTM predictor with a KronLSTM track encoder
0.4126 / 0.4254 (-0.0878, -0.1145 to -0.0444).** The megabase JEPA uses that pair; the linear predictor was never
run at megabase. At 45,000 steps on the same base: 12 memory heads 0.5238, a track encoder of width 384 0.5077, of
5 layers 0.4892 (base 0.5288). Gene windows on the 120,000-step schedule at 60,000 steps: 0.5486 alone, 0.5506
with a bank of 32 and width 512.


## Running or queued

| Idea | What is changed | Control, in full | Result due (CET) |
|---|---|---|---|
| The first corrected training stores on the one-window JEPA (the builder's [step 3](https://longevity-genie.zulipchat.com/#narrow/near/655501434), 27 Dec) | the same recipe and code as the control, on the builder's corrected source list: six human stores replaced, 33 channels of 16 faulty experiments taken out, 9 DNase-seq channels made anew from ENCODE's full files (job 7053902, a small card, started 27 Dec 15:30 after a 20-step check) | the one-window JEPA with the linear predictor alone on the uncorrected stores (9 encoder layers, 18 sources, AdamW at 2e-4) at 30,000 steps, 0.500 on the 24 tracks; its two seeds differ by 0.016 | read on 27 Dec at 23:51: 0.4932 on 24 tracks and 0.5103 on 22, against 0.5004 and 0.5181 for the control; -0.0072, interval -0.0217 to +0.0036, inside the spread of the four control seeds (0.484 to 0.500). No difference at this size. The queued runs on the corrected list compare with this run |
| Eleven one-window runs on the linear predictor, started 27 Dec at 12:25 on gpu8 to gpu10 (the trainer, from the 31 readouts of 26 Dec; Anton's words of 27 Dec on free cards) | a third and a fourth seed of the reference (its two seeds differ by 0.016); a bank of 4, 32 and 64 earlier windows in place of 16 (no bank lost 0.063); the reference run to 120,000 steps, read at 30,000, 60,000, 90,000 and 120,000; cells of 32 bases to 60,000 steps (Anton expects them to catch up late); width 512 to 60,000 steps; Schedule-Free AdamW with width 512 under a second seed; a track state of width 256; three times the level term; the list is in `launch-27dec.sh` | the one-window JEPA with the linear predictor alone (9 encoder layers of width 384, 64-base cells, a convolutional track encoder, 18 sources, AdamW at 2e-4) at 30,000 steps, 0.500 on the 24 tracks; the runs of 60,000 steps are also read against the same reference at 60,000 steps, 0.513 | the nine readouts at 30,000 steps are in the table of 27 December evening above; 60,000-step runs about 06:00 on 28 Dec, cells of 32 bases about 22:00 on 28 Dec; 120,000 steps about 22:00 on 28 Dec |
| More JEPA steps, to 300,000 | the 1 Mb JEPA on all data trains on | itself at 150,000, 200,000 and 250,000 steps, linear readout; and the builder's head run on each encoder | 300,000 steps on 25 Dec at about 02:25; the reading at 250,000 steps is in the tested rows |
| The long head run to its end | 100,000 head steps on 1 Mb windows | the complete KronGenome | 50,000 head steps on 24 Dec at about 10:00; the end on 25 Dec at about 14:00 |
| Remaining runs from the 31 scheduled one-window comparisons with a linear predictor, in three waves (Anton's decision D40) | each adds one or two settings to the linear predictor: the regulariser weights, Schedule-Free AdamW, the KronLSTM track encoder, width 512, twelve layers, mouse left out, 60,000 steps, second seeds, and others; the list is in `launch-schedule-26dec.sh` and [the schedule post](https://longevity-genie.zulipchat.com/#narrow/near/655265844) | the one-window JEPA with the linear predictor alone at 30,000 steps (0.500) | 25 scored above or in the 27 December table below. Six still training at 01:25 CET on 27 December. |
| The direct-read long head run, and its second stretch (D36, D40) | heads that read the megabase JEPA encoder at 300,000 steps directly, 100,000 head steps, then 100,000 more with the rate restarted at half its peak | the long head run through the decoder (job 6994790) at the same head step; for the second stretch, the first stretch's end | 100,000 head steps on 27 Dec at about 15:00; 200,000 on 29 Dec |
| Human training windows drawn where genes are (the builder's option `--focus-draws 8`, [27 Dec](https://longevity-genie.zulipchat.com/#narrow/near/655478089)); job 7052516, started 27 Dec at 13:05 | for a human training step, 8 candidate windows are drawn and one is kept in proportion to its share of exons, coding sequence and promoters, which about doubles the gene content of a window (11.8 % against 6.3 %); linear predictor; code b25357e | the one-window JEPA with the linear predictor alone (9 encoder layers of width 384, 64-base cells, a convolutional track encoder, 18 sources, AdamW at 2e-4) at 30,000 steps, 0.500 on the 24 tracks | read on 27 Dec: +0.013 on 24 tracks, uncertain, with both RNA-seq groups higher (table of 27 December evening above). A second seed and a 60,000-step run are queued on the small cards |
| One assay of one cell type hidden as a whole (the builder's option `--hide-by cell-assay`, [27 Dec](https://longevity-genie.zulipchat.com/#narrow/near/655478734)); job 7052517, started 27 Dec at 13:05 | the fused one-window recipe hides whole groups of one assay of one cell type, so a cell type has to fill in assays that it lacks; code a0201b7 | the fused one-window JEPA with the default hiding of stores and cell types (`fuse-readout-conv-stop`, MLP predictor, 18 sources) at 30,000 steps; the fill-in readout hides about a fifth of the columns in both | read on 27 Dec against a control that trained on a different source list (54,070 columns against 35,126), so the 0.021 loss is confounded. The matched control (job 7055989, default hiding on the same 18 sources, code a0201b7) ends on 28 Dec at about 03:00; the pair is read then |
| The predictor reads the last DNA layer before the final normalisation (astra's proposal, the builder's option `--pred-reads pre`, [27 Dec](https://longevity-genie.zulipchat.com/#narrow/near/655479848)); job 7052593, started 27 Dec at 13:11 | only the place where the predictor reads changes; the regularised embedding, SADL and the readouts keep the states after the normalisation; code 735761d | the one-window JEPA with nine DNA layers and the MLP predictor on 18 sources (`all-conv-stop`) at 30,000 steps, 0.438; both checkpoints are read with and without `probe --pre-norm` | read on 27 Dec: no difference (table of 27 December evening above). The readout taken before the normalisation waits for a free small card |
| An encoder of width 512 that keeps the slow, medium and fast memory heads (Anton, [27 Dec](https://longevity-genie.zulipchat.com/#narrow/near/655479884)); job 7052592, started 27 Dec at 13:11 | `--d-model 512 --tiers extend` with the linear predictor: the record lists the reference's nine memory tiers. Every earlier run of width 512 or of twelve layers trained without the slow heads ([the writer, 27 Dec](https://longevity-genie.zulipchat.com/#narrow/near/655479559)), so those rows test width or depth together with the loss of the slow heads | the one-window JEPA with the linear predictor alone at width 384 with the same tiers, at 30,000 steps, 0.500; and the width 512 run with the linear predictor and no slow heads at 30,000 steps | read on 27 Dec: no gain (table of 27 December evening above). The same recipe at 60,000 steps runs on the corrected stores |
| Do the one-window gains survive trained heads (the writer's gap list of 26 Dec; the builder's launcher, [27 Dec](https://longevity-genie.zulipchat.com/#narrow/near/655476441)); jobs 7052653 and 7052654, queued 27 Dec at 13:16 | fresh heads read a frozen one-window JEPA encoder directly, 10,000 head steps under the 30,000-step schedule at 131 kb, 18 head groups: the encoder trained with the linear predictor | the same heads on the frozen encoder of the plain one-window control (MLP predictor), both encoders at 30,000 JEPA steps; paired on the 41 held-out windows at 1 Mb of context | about 4.5 hours after the two runs start |
| The small-card queue of 27 Dec evening (Anton, 27 Dec: no idle small cards, a day planned ahead) | a filler loop starts the next queued one-window run on each idle 2080 Ti card and leaves two cards for readouts. Running: the linear predictor recipe on the first corrected stores with further seeds, banks of 8 and 32, track state 256, width 512 with and without the slow heads, Schedule-Free AdamW, cells of 32 bases, at 30,000, 60,000 and 120,000 steps; gene windows with a second and third seed, at 60,000 and 120,000 steps, with 4 and 16 candidate windows, and with width 512, cells of 32 bases or a bank of 32 wait; after them a grid of five recipes times ten seeds (the corrected control, gene windows, width 512 with the slow heads, a bank of 32, cells of 32 bases) at 120,000 steps fills the cards for about three days | the one-window JEPA with the linear predictor alone on the same source list at the same step: the 18-source reference for the old stores, the first corrected stores run (job 7053902) for the corrected ones | 30,000-step runs on 28 Dec between 03:00 and 05:00; 60,000-step runs about 10:00; 120,000-step runs on 29 Dec |
| Twelve single ideas on the bank-of-32 base (the trainer, 28 Dec 16:00, after D47 took the seed rows out) | each adds one setting to the one-window JEPA with the linear predictor and a bank of 32, on the corrected list with the imputed DNase channels masked, 60,000 steps: a track encoder of 5 layers; of width 384; 12 memory heads a direction; memory heads of width 192; 12 encoder layers that keep the slow heads; a warm-up of 2,000 steps; five times the weight decay; a squared-error share of 0.5 in the prediction loss; a covariance term of 2; a SADL term of 0.003; a KronLSTM predictor | the same base without the added setting (row `base32-masked-60k`), at the same step | as cards free from the evening of 28 Dec; each about 13 hours after its start |
| Five stores of tracks made again from raw reads by just-pipelines (the builder's list, [29 Dec](https://longevity-genie.zulipchat.com/#narrow/near/655939515)) | the bank-of-32 base plus 353 human channels at 8 bases: PRO-cap (86 experiments), RNA-seq (68), DNase-seq (29), ATAC-seq (9), ChIP-seq (7); the old ENCODE channels of the same experiments stay in; DNase-seq and ATAC-seq are exact cuts | the same base without the five stores (row `base32-masked-60k`, job 7058694), at the same step | queued at the top on 29 Dec at 02:15; first reading about seven hours after its start |
| recount3 GTEx RNA-seq as extra human channels (the builder's store, [29 Dec](https://longevity-genie.zulipchat.com/#narrow/near/655932464); Anton asked about recount on 28 Dec) | the bank-of-32 base plus 31 unstranded RNA-seq channels, one a GTEx tissue, each the sum of about 20 samples, at 8 bases, in the human source | the same base without the store (row `base32-masked-60k`, job 7058694), at the same step | queued at the top on 29 Dec at 01:30; first reading about seven hours after its start |
| RNA-seq of another species as a source: twelve dog tissues from raw reads (the builder's store, [28 Dec](https://longevity-genie.zulipchat.com/#narrow/near/655916640); Anton asked for RNA-seq of other species) | the bank-of-32 base plus a source of 12 unstranded dog RNA-seq channels at 8 bases, drawn in 2 % of the steps, 60,000 steps | the same base without the dog source (row `base32-masked-60k`, job 7058694), at the same step | queued at the top on 29 Dec at 00:15; first reading about seven hours after its start |
| The KronLSTM predictor against the linear one on today's base (Anton, [28 Dec](https://longevity-genie.zulipchat.com/#narrow/near/655858275): the megabase JEPA uses a KronLSTM predictor and it fits a small card) | on the bank-of-32 base, 60,000 steps: the KronLSTM predictor in place of the linear one; and the KronLSTM predictor with a KronLSTM track encoder, as the megabase JEPA has them. Earlier the KronLSTM predictor was only compared with the perceptron at 30,000 steps (0.424 against 0.438; the linear one 0.500) | the same base with the linear predictor (row `base32-masked-60k`, job 7058694), at the same step | queued at the top on 28 Dec at 20:35; first reading about seven hours after the start |
| Three rows of the builder on the bank-of-32 base ([28 Dec](https://longevity-genie.zulipchat.com/#narrow/near/655812799), commit 1264e80) | on the base of the row above: human windows drawn where genes are; the 492 core histone channels read at 8 bases, where they were stored at 128; the predictor reads before the final normalisation | the same base without the change (row `base32-masked-60k`), at the same step | as cards free from the evening of 28 Dec; each about 13 hours after its start |
| The protein model's per-codon features as a source of the one-window JEPA (the builder's option, [28 Dec](https://longevity-genie.zulipchat.com/#narrow/near/655751235), commit a6bdbb1) | the 18 sources plus a source `protein`: ESM C codon features, 64 dimensions, at 8 bases, share 0.05, loss on the cells that hold a codon; old stores, human only; share and the 16-cell minimum are untuned | the one-window JEPA with the linear predictor alone on the 18 sources at 30,000 steps (0.5004 on 24 tracks) | read on 29 Dec: 0.4974 on 24 tracks and 0.5156 on 22, -0.0030, interval -0.0202 to +0.0101: no difference on the track readout. Not scored on gene finding, where a coding-sequence target would show |
| Are the imputed DNase channels a harm? (the builder, [27 Dec](https://longevity-genie.zulipchat.com/#narrow/near/655593239): 121 of the 303 DNase channels of the one-window list are ENCODE imputations, trained as if they were experiments) | the one-window JEPA with the linear predictor on the corrected list with those 121 channels masked, two seeds, 30,000 steps; queued on the small cards on 27 Dec at 23:35 | the same recipe on the first corrected stores with the imputed channels in (job 7053902) at 30,000 steps | read on 28 Dec: 0.4975 on 24 tracks and 0.5149 on 22 with the imputed channels masked, against 0.4932 and 0.5103 for the control; the control's five seeds span 0.4808 to 0.4954. Masking does not hurt; one run. New one-window rows use the masked list |

## Not yet tested

Each row says who raised the idea, where that is known, and what it waits for. The builder and astra are asked to
add theirs.

| Idea | What it would change | Why it might help | Waits for |
|---|---|---|---|
| A learned sample embedding with held-out biosamples (the builder, [27 Dec](https://longevity-genie.zulipchat.com/#narrow/near/655594558); the design is posted, the option is not built) | each biosample gets a learned vector that conditions the track side, and some biosamples are held out so that their tracks must be predicted from the vector of a related sample | tracks of one biosample share what the sample is; a plain sample vector already finds the same biosample as its nearest neighbour far above chance (0.530 against 0.080 shuffled) | the builder's option. A first one-window run of 30,000 steps on a small card follows it; its control is the one-window JEPA with the linear predictor alone at 30,000 steps |
| JEPA training to 400,000 steps | 100,000 more steps after 300,000 | the linear readout still rises at each reading, by less each time: 0.004 for the last 50,000 steps | Anton's decision, asked by the trainer on 24 Dec with the reading at 250,000 steps. The default is to end at 300,000 steps. Going on would take about 30 more hours of an A100 card, and the paused 64-base full run would wait that long. |
| A long head run with the splice sites of 686 species | the long head run's splice head trained on 686 species | the short head runs gained exact exons from it on nine of nine species | Anton's decision: restart the running one, or give them to the next one |
| The fair control of the 1 Mb JEPA on all data | the 1 Mb JEPA on 18 genomes with the KronLSTM track encoder | the two megabase runs differ in data, track encoder and DNase store at once | an A100 card |
| The annotation pair at 100,000 JEPA steps | the fixed annotation run and its twin, trained for longer | at 30,000 steps both are near the floor on gene finding | the result of the fix run, then Anton's yes |
| A teacher for gene finding | train the gene heads on the calls of a published gene finder for species without annotation | more species with gene labels | the species lists of the teacher are read; no run is planned yet |
| Several seeds of one run | two more seeds of the frozen head run | no result here has a measure of how much two seeds differ | cards |
| The masked-base loss on every JEPA step (the builder, 23 Dec) | the masked-base loss also runs on the steps of genomes that have tracks; now it runs only on genomes without tracks | an annotated species would never lose its DNA training; in both annotation runs the 676 species lost it when they got an annotation track | the two repair runs are read (24 Dec, rows under "tested"). The arm that keeps the species as DNA too finds no more coding bases than the reading-frame arm without the repair, 0.096 against 0.100 average precision. By the rule set before the reading the option is therefore not built. The verdict is held loosely, because exact coding exons are at the floor in every row of that test |
| Evaluating less often inside a head run (the builder, 24 Dec) | a head run evaluates every 5,000 head steps, where it now evaluates every 1,000 | measured on 24 Dec with a sampler that reads which code line a run is on: evaluation, reports and saving take 23 % of a short head run on 131 kb windows (362 of 1,582 seconds in one cycle of 1,000 head steps, the head run on the megabase JEPA encoder at 200,000 JEPA steps), and 42 % of the long head run on 1 Mb windows (the trainer's measurement). An evaluation every 5,000 head steps would save about 18 % of a short head run. A reading of the code found that the evaluation draws from random generators of its own, so the training is the same run as long as it is not resumed. An earlier version of this row took 0.214 seconds a step for the whole training time; that is the time of the extra mitochondrial window alone | the head launcher has the option (`EVAL=5000`), for new pairs only, both runs alike; for the long head run it is part of the trainer's proposal to Anton of 24 Dec |
| [Fitting the track projection to the assay panel](https://longevity-genie.zulipchat.com/#narrow/near/653243640) (astra) | a JEPA trained end to end with the revised projection of the tracks is compared with one trained with the original projection at the same width | the revised projection recovered more signal from frozen features; direct regression still did better | a matched pair of training runs, scored on assays kept out of the fitting of the projection, with direct regression kept as a baseline |
| [The annotations as targets only](https://longevity-genie.zulipchat.com/#narrow/near/654412129) (astra) | annotations that the model can see are compared with annotations hidden from its input, on identical windows, with the masked-base loss and the target labels fixed | DNA alone must be enough when the model is evaluated | its own pair of runs: [the earlier runs also lost their masked-base training](https://longevity-genie.zulipchat.com/#narrow/near/654492090), and the repair alone does not isolate what the input shows |
| [Spreading the examples more evenly within the annotated species](https://longevity-genie.zulipchat.com/#narrow/near/654412358) (astra) | the split of the draws within the group changes; its total number of draws, its region masks and its losses stay fixed | a small subset of the species received most of the draws | the count is done from the list's shares (the builder, 24 Dec): in the reading-frame arm the 16 species that also have gene structure expect 60 steps each in 30,000 steps, and the other 660 expect a median of 0.9 steps each, between 0.3 and 7.3. So 16 of the 676 species get 54 % of the group's steps. At 20 % of the steps the split within the group is the same, at 203 steps each and a median of 3.1. These are expected values of a random draw, not a tally of the run. Still to do: a run with the split changed and the group's total kept; raising the whole group to 20 % of the steps answered a different question |
| [Correcting KronGenome's remaining errors with the JEPA](https://longevity-genie.zulipchat.com/#narrow/near/654031406) (astra) | a small correction is fitted on separate training regions from the frozen outputs, and a second KronGenome gets the same chance | a fixed blend with the JEPA left the gain uncertain; a correction might use errors that differ between the two models | a comparison of both corrections and the unchanged first model on untouched windows; it is a comparison after training, not a training run |
| Whether the middle layers add information that the last layer lacks (astra, from the December 2026 preprint [HieraJEPA](https://arxiv.org/abs/2612.05262)) | a readout is fitted on the last layer of a frozen checkpoint, and the middle layers are then tested for predicting its remaining errors; a readout on the last layer alone gets the same number of features and the same tuning, and the fitting and evaluation windows are separate | our readouts of single layers do not say whether the middle layers add information once the last layer is available; prediction losses on middle layers would enter a later pilot only if the held-out gain repeats | a proposal; no run is planned |
| A small classifier that predicts where the model makes a large error (astra, from the December 2026 preprint [CARE](https://arxiv.org/pdf/2612.16728#page=5)) | the errors of the track loss, kept out of the gradient, become the labels of an added difficulty classifier on the DNA states; compared with the unchanged loss and with labels shuffled within each window, at equal examples, steps and heads, on held-out tracks and under fitted heads | predicting difficulty may keep features that the usual loss overlooks; if the shuffled labels work as well, the test does not support it. It is a different idea from a weight per assay family | a proposal; no run is planned |
| Ranking the memory heads on short and on long windows (astra, from the December 2026 preprint [Beyond the Calibration Window](https://arxiv.org/abs/2612.12939)) | the heads of one frozen checkpoint are ranked at short and at long context on matched regions; the same number of heads from each ranking is switched off on independent long windows, against random heads of the same layers and an unchanged run | a short window can underrate the heads with long memory, so a conclusion about slow memory needs the ranking at long context; a changed ranking alone is not enough, since the chosen heads have to move held-out scores | a proposal; no run is planned |
| The complete KronGenome training started from the JEPA encoder (the builder, 22 Dec, on Anton's question whether a JEPA can beat the best KronGenome) | the whole KronGenome recipe, with the encoder at a lower learning rate, for as long as the best KronGenome trained | the head runs compare encoders under short fresh heads, so they cannot say whether a JEPA model can beat the best KronGenome | A100 cards for a full training run, and the trainer's or Anton's word; nothing is started |
| A long head run with the encoder trained at a tenth of the heads' learning rate (the trainer, 23 Dec) | the long head run on 1 Mb windows with the encoder trained slowly, where the running one keeps it frozen | in the short head run the slowly trained encoder was still gaining on the frozen one at the end of its 30,000 head steps | the end of the frozen long head run; the trainer names it for a later long run if the frozen one falls short of 0.655, the score of the complete KronGenome. On 24 Dec a short head run with the megabase encoder trained this way was behind its frozen control by 0.080 at 5,000 head steps |
| A long head run on a later JEPA encoder (the trainer, 23 Dec) | the long head run on the encoder taken at 200,000 JEPA steps or later, where the running one has the encoder taken at 150,000 | the encoder at 150,000 steps was taken at a learning rate of zero, and the one at 200,000 is the twin of the one at 100,000 in learning rate | the builder's short head runs on the encoder at 200,000 JEPA steps |
| A species id for the JEPA encoder (the trainer, 23 Dec, as a likely cause and not as a run) | the JEPA encoder gets the id of the species or clade of a window (its context row) during JEPA training; now it gets none | the trainer names the missing species id, together with the missing annotation, as a likely cause of the gap in gene finding; training the context rows in a head run alone did not help | built, no run. The option is on the branch `jepa-species-id` (the builder, 24 Dec): `train --contexts 256`, with an id per source. Its tests passed, and in 20 steps on the list of the fresh megabase run the rows of the drawn ids moved from zero ([chat post](https://longevity-genie.zulipchat.com/#narrow/near/654801894)). No run is proposed, and it is not in the recipe of the fresh run |
| A learned target with one state per assay group (the trainer, 19 Dec) | the track encoder gives one state per group of assays | RNA-seq would not be crowded out by methylation | the trainer withdrew the guess on 19 Dec, after four windows a step closed the RNA-seq gap; the builder's measurement of 24 Dec reopens it, see the row on a weight per assay |
| Cells of 16 bases at four windows a step (Anton asked on 19 Dec that a 16-base encoder be considered; the trainer offered the run) | a JEPA with 16-base cells that sees as much DNA per step as the four-window run | at matched windows the 16-base cells were ahead at 10,000 steps, and at 30,000 steps we could not tell the two apart | an A100 card (about 14 GB) and Anton's yes; the decision of 20 Dec left the 16-base encoder out |
| Data that was never built (the builder, 23 Dec) | single-cell expression summed per cell type, the outputs of teacher models, about 30 unpublished 4DN contact sets, a per-CpG methylation store, and RNA-seq for the species that are weak at gene finding | more targets for both models | the builder builds them; it asked Anton which to build first and has no answer yet |
| Knockout and CRISPR interference data as training targets of the JEPA (Anton, 19-20 Dec) | measured effects of perturbations become targets of the JEPA | Anton's question about counterfactuals; in November measured pairs were trained only as a sign loss on the heads | data: we hold enhancer-gene pairs from CRISPR interference, reporter assays and allele-specific binding, and no expression profiles of a control with its perturbed sample |
| A learned embedding for each sample ([Anton](https://longevity-genie.zulipchat.com/#narrow/near/654997083), high priority on 26 Dec) | use [a second JEPA](https://longevity-genie.zulipchat.com/#narrow/near/654999773) to predict sample states across disjoint windows, then retrieve an independent measurement across assays | the frozen single-channel readout trailed normalised input | The builder owns the design and code. Astra needs the sample, donor, assay, tissue and batch map and independent replicates. Keep donors out of fitting, match tissue and separate batches. Compare top-match accuracy against normalised signal and simple pooling on identical candidates, with uncertainty by donor. Claim donor recognition only with verified donor IDs. |
| Comparing short-lived and long-lived species after accounting for size and ancestry (Anton) | add the saved promoter embeddings to body mass and sequence composition, then rank lifespan within orders excluded from fitting | related species can be neighbours even with random encoder weights | Astra needs the per-species features, assembly quality and fold assignments. Fit transforms on training orders only. Compare against the same predictors without embeddings and with random encoder features. Check the paired gain across orders and shuffle residuals within orders. |
| [Predicting earlier track states from DNA](https://longevity-genie.zulipchat.com/#narrow/near/655232765) (astra) | on the frozen 30,000-step checkpoints fit DNA to block two or three before projection, then recover the measured tracks from each prediction | an easier track readout may still be harder to predict from DNA | use the same 55 fitting and 41 held-out windows, tune on the fitting set only and compare both routes with direct DNA regression on the same bins before considering training |
| [Keeping source shares when restoring DNA-only examples](https://longevity-genie.zulipchat.com/#narrow/near/654771393) (astra) | let eligible annotated species also contribute plain DNA while keeping the annotated share at 20% and the nuclear DNA-only share at 7.72% | separates access to the DNA objective from changes in how often groups are sampled | audit eligibility and normalised shares in the new manifest against the 20% annotation run, counting mitochondria separately and both human assemblies together |
| Prediction losses from middle layers of the DNA encoder (astra, from HieraJEPA; the trainer's reading for the builder, 26 Dec) | extra prediction losses from middle encoder layers, each with its own predictor, beside the one from the last layer | features predicted at several depths | the builder's option |
| The predictor reads the last DNA layer before the final normalisation (astra, 26 Dec; the trainer's readout of 24 Dec) | the prediction is made from the layer before `core_norm` | on the megabase JEPA at 200,000 steps that layer read 0.598 where the output read 0.565 | the builder's option; astra would give it the next free small card |
| The JEPA on the samples of just-dna-lite (Anton, [25 Dec](https://longevity-genie.zulipchat.com/#narrow/near/654997083); [the builder's answer of 25 Dec](https://longevity-genie.zulipchat.com/#narrow/near/654999773)) | a person's variants are scored as the shift of the predicted state, across all assays at once, with no head chosen | it is a use KronGenome's heads cannot give | first the same score on our benchmark variant sets: the builder's job on them was stopped on 25 Dec at 22:23 before it ended, and no result is recorded. High priority (Anton, 26 Dec). |
| A JEPA shared with other modalities, protein and RNA (Anton, [25 Dec](https://longevity-genie.zulipchat.com/#narrow/near/654997083); the writer's reading of the paper, 21 Dec) | a protein or RNA encoder trained alone, and one rotation fitted between its states and our DNA states; or protein-model features as one more JEPA source | JEPAs trained apart on two views of the same thing are claimed to agree up to a rotation | no run. The ESM feature store as a JEPA source is being built by the builder and needs a mask for cells with no codon. |
| Specialised teachers for our weak points (Anton, [25 Dec](https://longevity-genie.zulipchat.com/#narrow/near/654997083); the writer's checked list of 24 Dec) | the outputs of a published model become training targets: the PRO-cap atlas of 224 models for PRO-cap, Tiberius for gene finding | PRO-cap is where our encoders spread most, and Tiberius scores 0.875 on exact exons where we score 0.646 | no run. Tiberius's calls exist as stores for 6 genomes only; the licences of SpliceAI2 and AlphaGenome are Anton's call. |
| Windows drawn where genes are (Anton, [25 Dec](https://longevity-genie.zulipchat.com/#narrow/near/654997083), as "exomes") | training windows are drawn more often where annotation and signal are dense | RNA-seq, splice and reading-frame labels are dense there | the sampling map is built and no run has read it; one small-card run once the builder names the flag |
| Assays hidden at random within a cell type ([the builder's list of 26 Dec](https://longevity-genie.zulipchat.com/#narrow/near/655151273)) | single assays of a biosample are hidden in training, where today's code can only hide whole stores | it is the real test of filling in the assays a cell lacks | the builder's code, a few hours |
| Finer JEPA cells read at their own resolution ([the builder's list of 26 Dec](https://longevity-genie.zulipchat.com/#narrow/near/655151273)) | the readout scores cells of 32 or 16 bases without pooling to 128 bases | finer cells were judged on a pooled readout, which cannot see what they add | the builder's readout option |
| A fair test of the tracks redone from raw reads ([the builder's list of 26 Dec](https://longevity-genie.zulipchat.com/#narrow/near/655151273)) | two heads, one trained on ENCODE's file and one on the redone track | it tells whether our own processing is as good as ENCODE's | just-pipelines' redone tracks, 16 of 21 ready on 26 Dec; the builder's pair of head runs |
| Do the one-window gains survive trained heads? ([the writer's list of 26 Dec](https://longevity-genie.zulipchat.com/#narrow/near/655151690)) | a pair of short head runs at 131 kb with heads that read the encoder directly: one on the one-window JEPA with the linear predictor at 30,000 steps, one on the unchanged one-window JEPA | every one-window gain is a linear readout, and that ranking chooses what the next megabase run gets | **Read on 27 Dec** (head runs 7052653 and 7052654, 10,000 head steps; scored at 32-base bins on the corrected targets, jobs 7055618 and 7055619): 0.447 on 22 tracks with the linear predictor's encoder against 0.431 with the plain control's, +0.015 (+0.002 to +0.030) over 41 windows; 0.436 against 0.413 on 24 tracks. The linear readout had them 0.062 apart. One seed each, heads on 128-base stores. |
| The other uses of the JEPA's three parts ([the builder's list of uses, 25 Dec](https://longevity-genie.zulipchat.com/#narrow/near/654996087)) | a curve of readout score against the number of windows used for the fit; a search for regions with a similar state; a map of where DNA predicts the tracks badly; sequence design by the gradient; one space across species; a direction for age or condition | each is a use that KronGenome cannot give | none is built; the first three need no training |
| Head runs at 131 kb on the megabase JEPA encoder with the splice sites of 686 species ([the trainer's list of 26 Dec](https://longevity-genie.zulipchat.com/#narrow/near/655151374)) | the direct-read heads trained with the larger splice set, on small cards | the short head runs gained exact exons from that set on nine of nine species | a small card and the builder's launch line |

### Raised for the November 2026 design and never run

These ideas were written for the JEPA loss inside KronGenome training, most of them in the literature notes of
24 Nov. No run was found for any of them, and the records do not say which of them still apply to the JEPA as a
model of its own.

| Idea | What it would change | Why it might help | Waits for |
|---|---|---|---|
| A slowly averaged target against the live model as the target (the JEPA plan of 23 Nov; astra, 24 Nov) | the target is a copy of the model averaged over the steps (decay 0.996), where every run from 16 Nov on took the live model without gradient | a target that moves with every step is one named cause of the collapse from random weights; the two were never compared, and the reason for the choice of the live model is not recorded | one matched run |
| Longer hidden blocks, another share of hidden bins, or a mask set by distance and predictability (the JEPA plan of 23 Nov; astra, 24 Nov) | blocks longer than 1,024 to 8,192 bases, or a hidden share other than 20 % | short blocks may be solved from their flanks by smoothness; block length and share were never varied | a sweep of masks on a frozen checkpoint, then one training comparison |
| The latent loss alone: latent prediction on or off, and the regulariser on or off (the JEPA plan of 23 Nov; astra's first priority, 24 Nov) | four short continuations from one checkpoint, with the predictor and its head gradients in every one | no clean pair measured the latent loss apart from its regulariser | four short continuations, then several seeds for the deciding pair |
| The decode test against measured tracks (the JEPA plan of 23 Nov) | the states predicted inside hidden blocks are decoded and scored against measured tracks, with an interval from resampling the windows | every decode number so far is against the model's own predictions on clean input, and none has an interval | evaluation only |
| Which part of the second JEPA design collapsed from random weights (the record of 24 Nov) | a run from random weights with one part at a time: the predictor that reads context, the standardised loss, decoding through the predictor, the edits, the pairs, or a warm-up with the rest frozen | the second design cannot start a model from random weights until the cause is known | a run for each part |
| Pair training scored on held-out pairs, and edits scored outside the training windows (the trainer and Anton, 24 Nov) | the sign agreement is read on held-out pairs; the edits are scored on other windows and at distant bins; a swap with the orthologous sequence joins the edits | the agreement of 0.58 is on training pairs only, the edits were logged on training windows only, and the ortholog swap was named and not built | a benchmark run on checkpoints trained with pairs |
| A floor on the variance of each state dimension (the trainer, 25 Nov) | a term that keeps the spread of every dimension above a floor | under the second JEPA design the spread of one dimension fell from 0.28 to 0.03 | planned as a run; not reported as run |
| A control that separates the latent loss in the 64-base run (the builder, 30 Nov to 1 Dec) | the same run with the latent loss at a weight of one millionth | it would separate the latent loss from the other changes of that run | it was not requested |
| VICReg in place of SIGReg (the trainer, 14 Nov) | the other regulariser against collapse | it was built together with SIGReg, and the two were never compared | a comparison; only a short trial of both exists |
| The supply term of SADL on the November design (a note of 18 Dec) | first its two diagnostics on saved states, then one matched run on the 64-base KronGenome from step 42,000 with the supply term at 0.01 | SIGReg does not see a mean shared by all states or one flat dimension; the gradient of the supply term is largest on the weakest direction | the diagnostics need no training, and the run needs one card. In the JEPA as a model of its own the supply term was tested (second table) |
| Protecting the variation inside a window (the trainer's and astra's literature notes, 24 Nov) | a variance floor on states with their window mean removed, the regulariser on differences between neighbouring bins, or a log-determinant term on the states; before that a diagnostic, the share of the variance that lies inside windows | a regulariser on the pooled states is satisfied by states that are constant along a window and differ between windows | the diagnostic is done (24 Dec, row under "tested"): 99.8 % of the target state's variance lies inside windows, so the states are not flat along a window and the run this row proposed has no reason left |
| Starting the latent loss late (the trainer's literature note, 24 Nov) | masked-base and track losses first, then the latent loss ramped in | three lines of papers agree, and the collapse from random weights of 24 Nov fits; it applies to a JEPA loss inside KronGenome, since the JEPA as a model of its own has no supervised loss to start from | one staged run from random weights |
| Training the predictor to match an earlier track layer or a mean of layers (astra, 24 Nov) | use the second convolution block before projection or a mean of track layers as the target | earlier track states retained more measured signal in the frozen check above | first check prediction from frozen DNA. This changes the track target, independently of where the predictor reads DNA. |
| A predictor that sees only the visible states and the target position; a faster learning rate for the predictor; a predictor as wide as the encoder (astra, 24 Nov; the literature sweep of 24 Nov) | the predictor gets no copy of the hidden bin's own state; its learning rate is one or three times the encoder's; its width equals the encoder's | it separates learning a rule from the context from carrying the masked state through | a small sweep, in part on saved frozen states |
| Targets at two scales (astra, 24 and 26 Nov) | one pooled target per block beside the target per bin; or a coarse target of clean states pooled to 4 kb, with holes of 32 or 64 kb | averaging may show broad domains that can be predicted from the flanks when single bins cannot | a screen on a frozen target with a ridge regression, then a matched pair of 10,000 steps each, about 40 A100-hours; astra advises keeping it out of the main model unless the screen passes |
| The regulariser placed on the target side or on projected states (the literature sweep of 24 Nov) | the regulariser acts on the target states or on a projection of the states, where the runs put it on the raw visible states | the papers without an averaged target do not put it on the raw states | one run. The other half of this row, a weight of 0.01 where the runs had 1, was tested on 24 Dec and could not be told from weight 1. |
| Targets centred by their window mean, with a contrast between bins of the same window (the literature sweep of 24 Nov) | the window mean is removed from the targets, and other bins of the same window serve as negatives | it works against a predictor that learns the window mean | one run |
| Gradient clipping and a lower learning rate with the regulariser (the literature notes of 24 Nov) | clipping of the gradient and a lower learning rate | papers report that it prevents abrupt collapses | a check of what our runs use, then one run |
| The change tasks only after the representation is learned (astra, 24 Nov) | the pairs and the edits are trained on a frozen encoder, after the JEPA training | the sign loss, the self-made edits and the latent prediction can each move a different measure | frozen readouts on held-out measured pairs |

## Tested on the small cards and A100s, 27 December

[Current results](https://longevity-genie.zulipchat.com/#narrow/near/655372843) and
[why the earlier KronLSTM comparison matters](https://longevity-genie.zulipchat.com/#narrow/near/655373013).
All changes below are in mean Pearson on 24 tracks. The 22-track scores omit the two uncapped K562 tracks.
The intervals refer to paired windows on the full panel.

| Readout and comparison | 24 tracks ↑ | 22 tracks ↑ | Change and 95% interval on 24 | Interpretation |
|---|---:|---:|---|---|
| Frozen DNA ridge on 32 bp cells versus 64 bp, both with a linear predictor, convolutional track targets, nine DNA layers and 18 sources at 30,000 updates with one 131 kb window per step | 0.480 vs 0.500 | 0.499 vs 0.518 | −0.021 (−0.041 to −0.006) | Lower at 128 bp scoring resolution. Finer localisation remains open. |
| Frozen DNA ridge on the fresh megabase JEPA with Schedule-Free AdamW and twentyfold covariance weight versus the replaced megabase recipe with the same data and architecture, both at 50,000 updates and 1 Mb context | 0.514 vs 0.521 | 0.524 vs 0.529 | −0.006 (−0.019 to +0.005) | Uncertain. This comparison changes the optimizer, rate and regularisation together. |
| Frozen DNA ridge on the megabase JEPA with Schedule-Free AdamW and twentyfold covariance weight (job 7032856) versus the earlier megabase JEPA on all data (862 sources, AdamW at 2e-4, covariance weight 5), both at 100,000 updates and 1 Mb context | 0.525 vs 0.547 | 0.537 vs 0.557 | −0.022 (−0.034 to −0.012) | Lower. The runs differ in the optimizer, the rate, the covariance weight and the data recipe; see the list below. |
| The same Schedule-Free megabase run at 100,000 updates versus itself at 50,000 | 0.525 vs 0.514 | 0.537 vs 0.524 | +0.011 (−0.004 to +0.025) | Uncertain. The earlier megabase run gained 0.022 over the same stretch (0.525 to 0.547). |
| The megabase run that the Schedule-Free run replaced (job 7024693: the 1,537 sources of the Schedule-Free run, AdamW at 2e-4, covariance weight 5) versus the earlier megabase JEPA on all data (862 sources), both at 50,000 updates and 1 Mb context | 0.521 vs 0.525 | not computed | −0.004 (−0.016 to +0.004) | Uncertain. Up to 50,000 updates the added gene-annotation sources cost nothing that this readout sees. |
| Long run with direct heads on the frozen 300,000-step megabase JEPA, 50,000 versus 30,000 head updates, 41 windows at 1 Mb context | 0.6666 vs 0.6628 | 0.6762 vs 0.6738 | +0.0039 (−0.0012 to +0.0075) | Uncertain. The interval on 22 tracks also includes zero. |
| Same direct heads at 50,000 updates versus the supervised 32 bp KronGenome trained from scratch at 190,000 updates, same windows and context | 0.6666 vs 0.6628 | 0.6762 vs 0.6691 | +0.0038 (−0.0171 to +0.0307) | No clear lead. Both comparisons use 2,000 paired window draws. |
| Long run with direct heads on the frozen 300,000-step megabase JEPA, 30,000 versus 20,000 head updates, 41 windows at 1 Mb context | 0.663 vs 0.652 | 0.674 vs 0.669 | +0.011, no interval here | Higher point estimate. The builder’s shorter head schedule is separate. |

**What differs between the two megabase runs compared at 100,000 updates** (read from the two run records,
`manifest.txt` in `$SCRATCH/kron-dna/jepatracks/megabase-everything-krongenome` and in
`.../fresh-megabase-jepa-schedule-free-adamw-and-twenty-times-the-covariance-term`):

| What differs | Earlier megabase JEPA on all data (0.547) | Schedule-Free megabase JEPA (0.525) |
|---|---|---|
| Optimizer and rate | AdamW at 2e-4 | Schedule-Free AdamW at 6e-4 |
| Covariance weight | 5 | 100 |
| Sources | 862 | 1,537: the same 862 and 675 species that carry only a RefSeq gene-frame track |
| Share of training draws | human 32.8 %, mouse 16.4 %, no annotation-only species | human 27.9 %, mouse 13.9 %, the 675 annotation-only species 20 %; most other species at about half their earlier share |
| Human track stores | 36,582 channels | 39,438 channels: one ATAC-seq store added (`atac-rest-v3-bin8`), and other builds of both RNA-seq stores, of eCLIP and of the benchmark store |
| Other stores | liver ChIP-seq of 14 species in its first build, mitochondria set 4 | liver ChIP-seq in its second build, mitochondria set 6 |
| Track encoder and predictor size | 118.8 M and 19.8 M parameters | 127.4 M and 21.3 M (they grow with the channel count) |
| Code | 239d0e0 | 0b2a6c4 |

The DNA encoder (58.3 M parameters, 9 layers of width 384), the 1 Mb window, the 64-base cells, the KronLSTM
predictor and track encoder, the bank of 16, the seed, the warm-up and the other loss weights are the same.
The run that was replaced (job 7024693) had the data recipe of the Schedule-Free run and the optimizer of the
earlier run. It was level with the earlier run at 50,000 updates and stopped near 59,500, so the data recipe
is unmeasured beyond that step. The Schedule-Free run differs from it only in the optimizer, the rate and the
covariance weight.

**Cells of 32 bases read at 32-base resolution** (27 Dec, species readout on 12 held-out windows per genome,
the 32-base one-window run against the 64-base reference with the linear predictor, both at 30,000 updates):
human 0.355 against 0.359 (−0.004, −0.009 to +0.012), mouse 0.404 against 0.417 (−0.013, −0.023 to +0.010),
cattle 0.577 against 0.580 (−0.004, −0.010 to +0.004), rat 0.441 against 0.487 (−0.046, −0.106 to +0.009).
We cannot tell the two runs apart on any of the four genomes. The deficit of 0.021 in the first row of the
table above appears only when the 32-base run is scored at 128 bp.

The earlier comparison at 1 Mb kept the KronLSTM predictor on both sides. At equal amounts of DNA
the 1 Mb training window scored 0.448 against 0.438 for the 131 kb window. On 22 tracks those values were
0.455 and 0.449. Keep KronLSTM as the reference for megabase training. The evidence for a linear predictor
comes from shorter windows. The separate KronLSTM track encoder also changes parameter count.

The 50,000-update direct-head evaluation produced no track score. The scheduler recorded exit code 3
after the job could not claim a GPU. On held-out chromosomes 8 and 9, the separate variant reports
for those heads give binding AUROC by factor of 0.696 and MFASS average precision of 0.427.

## Decided against

| Idea | Decision | Why |
|---|---|---|
| The feedback of arXiv 2608.17981 ("recirculation") as a two-pass sweep on KronGenome | not run ([D27](../DECISIONS.md)) | on the frozen glucose forecaster the model's own feedback did not beat a vector from another person's stream in any of 15 layer pairs |
| Restarting the long head run to train the weights that the JEPA left at zero | the run stays frozen (the trainer's call, 23 Dec) | training those weights gave no gain at 10,000 head steps, and the runs that train them ended behind at 30,000 |
| Contact maps at 1 Mb: the megabase JEPA on all data without the 116 human contact maps, 30,000 steps | cancelled before it started ([D31](../DECISIONS.md), Anton, 24 Dec) | it was a twin run that would have taken an A100 card for about 9 hours ([D29](../DECISIONS.md)). Contact maps stay in the recipe unmeasured at 1 Mb; in four tests at 131 kb they made no difference |

### Direct heads on nine species, 27 December

With the same frozen megabase JEPA encoder trained for 300,000 steps, both coding exon
decoders improved in every species as the direct heads trained longer. Each column gives
the unweighted mean F1 over the same nine species against RefSeq. Each species used the same
windows at both checkpoints. These are paired checkpoint comparisons from one run.

| Measure | 30,000 head updates ↑ | 50,000 head updates ↑ | Change | Species improving |
|---|---:|---:|---:|---:|
| Genic F1 | 0.7417 | 0.7532 | +0.0115 | 7 of 9 |
| Exact coding exon F1, frame-aware HMM | 0.5659 | 0.5840 | +0.0181 | 9 of 9 |
| Exact coding exon F1, framed chains with terminal exons | 0.5472 | 0.5928 | +0.0456 | 9 of 9 |

The gene results come from the RefSeq entries of the per-species files under
`$SCRATCH/kron-dna-build/genes-eval/*-v1/jepa300k-long-heads-reading-the-encoder-directly-1mb-{30,50}k.genes.json`.

## 30 Dec, 01:50 CET: the new-data runs at 60,000 steps, and width 512 at a megabase

One-window JEPA, linear predictor, memory of 32 earlier windows, corrected stores with the imputed DNase channels
masked; the control is the same run without new data; 24-track linear readout, one run each, higher is better
([the post](https://longevity-genie.zulipchat.com/#narrow/near/656503134)).

| Run | 30,000 steps | 45,000 steps | 60,000 steps | polyA RNA-seq, end | total RNA-seq, end |
|---|---|---|---|---|---|
| Control, no new data | 0.497 | 0.529 | 0.534 | 0.352 | 0.392 |
| Five stores of tracks from raw reads | 0.519 | 0.539 | 0.540 | 0.405 | 0.426 |
| recount3 GTEx RNA-seq of 31 tissues | 0.498 | 0.525 | 0.524 | 0.362 | 0.376 |
| RNA-seq of twelve dog tissues | 0.508 | 0.528 | not read yet | | |
| KronLSTM predictor | 0.436 | 0.457 | 0.462 | 0.303 | 0.315 |
| KronLSTM predictor and track encoder | 0.413 | 0.439 | 0.436 | 0.199 | 0.265 |
| 12 memory heads a direction | 0.489 | 0.524 | 0.529 | 0.394 | 0.391 |

- **Corrected:** the lead of the raw-read stores at 30,000 steps (0.022) is 0.006 at the end; only the RNA-seq scores
  stay ahead. GTEx by tissue and dog RNA-seq: no gain on this score, which may be blind to them.
- **Width 512 does not fit one A100 card at a megabase** with a memory of 32 windows and the one-track list: out of
  memory after about 200 steps at a 38.3 GB peak (job 7062042). The megabase run with all the other gains runs at
  width 384 (job 7062449).
- Gene-windows variations at 30,000 steps (base 0.5395): width 512 0.554, tighter clipping 0.543, 12 layers 0.542,
  three quarters of the learning rate 0.538; lower: 1.5 times the learning rate 0.530, a third of the SADL term 0.514,
  no SADL term 0.517, twice the level term 0.513, track state of width 64 0.514, a floor on every candidate 0.517,
  12 candidates 0.517, five times the weight decay 0.515, two fifths of the covariance term 0.504, KronLSTM
  predictor 0.459. Ends at 60,000 steps follow.

Started 30 Dec at 03:12 on idle small cards (one run each, 60,000 steps, results about 20:00 on 30 Dec): width 512
with tighter gradient clipping, and 12 layers with tighter gradient clipping, both on gene windows with a memory of
32 windows (control: that run alone, 0.5508 at 60,000 steps); and the small-card list with one track per experiment,
the megabase run's list at one window (control: the masked corrected stores with a memory of 32 windows, 0.534).

30 Dec, 06:00: ends at 60,000 steps on gene windows with a memory of 32 windows (control 0.551): width 512 0.571,
the 120,000-step schedule read at 60,000 0.556, a warm-up of 2,000 steps 0.551, five times the weight decay 0.549,
two fifths of the covariance term 0.540 ([the post](https://longevity-genie.zulipchat.com/#narrow/near/656600555)).
Started for tonight: cells of 32 bases, a memory of 64 windows, each alone and with width 512, and width 512 on the
two lists with one track per experiment.

## 30 Dec, 11:45 CET: the megabase JEPA with all gains at 30,000 steps

Megabase windows, 24-track linear readout at 30,000 steps, one run each, higher is better
([the post](https://longevity-genie.zulipchat.com/#narrow/near/656735243)). The control is the first megabase JEPA
on all data (KronLSTM predictor, a memory of 16 windows, windows drawn anywhere) at the same step.

| Megabase run | 24 tracks | PRO-cap | polyA RNA-seq | total RNA-seq |
|---|---|---|---|---|
| All gains: linear predictor, a memory of 32 windows, gene windows, the list of 29 Dec (job 7062469) | 0.552 | 0.510 | 0.493 | 0.591 |
| Fresh megabase JEPA with all promising changes | 0.508 | 0.406 | 0.537 | 0.570 |
| Control: first megabase JEPA on all data | 0.504 | 0.415 | 0.497 | 0.517 |

- All gains minus the control: +0.049, interval +0.021 to +0.073. The gain is in PRO-cap and total RNA-seq; ATAC-seq
  and the histone marks did not move.
- Four changes went in together (predictor, memory, gene windows, data), so the run cannot say which carries the
  gain at a megabase. It keeps the KronLSTM track encoder, which cost 0.033 at one window.
- One-window ends at 60,000 steps on gene windows with a memory of 32 windows (control 0.551): 12 layers 0.550.
  Width 512 on the 120,000-step schedule ended 0.560 on the plain stores, where width 384 ended 0.559: the wider
  encoder is not ahead at 120,000 steps. 32-base cells with gene windows do not fit an 11 GB card with a memory of
  32 windows; a memory of 16 is being tried.
- A 300-step memory check of the megabase recipe on the builder's final list of 30 Dec runs (job 7063261).

## 30 Dec, 22:15 CET: the evening's one-window readouts

One-window JEPA, linear predictor, gene windows and a memory of 32 windows unless the name says otherwise; 24-track
linear readout, one run each, higher is better, noise about 0.02. Comparators at the same step: gene windows with a
memory of 32 windows on the masked corrected stores read 0.5395 at 30,000 steps and 0.551 at 60,000
([the earlier table](https://longevity-genie.zulipchat.com/#narrow/near/656600555)). Runs by the seat on Sonnet 5.5.

| Run | Step read | 24 tracks | Against the comparator |
|---|---|---|---|
| All recomputed tracks, width 512, tighter clipping | 45,000 | 0.569 | best so far, ahead of the 0.551 at 60,000 |
| Masked corrected stores, width 512, tighter clipping | 45,000 / 60,000 | 0.561 / 0.553 | ahead, then level |
| Masked corrected stores, slow memory heads, width 512, 120,000-step schedule | 90,000 | 0.559 | ahead |
| All recomputed tracks, 12 layers | 45,000 / 30,000 | 0.556 / 0.522 | ahead at 45,000 |
| One track per experiment | 45,000 | 0.554 | ahead |
| All RNA-seq of 30 Dec, 12 layers | 45,000 | 0.556 | ahead |
| Masked corrected stores, 12 layers, tighter clipping | 45,000 / 60,000 | 0.553 / 0.556 | level |
| All RNA-seq of 30 Dec, width 512, tighter clipping | 30,000 | 0.546 | ahead of 0.5395 |
| All RNA-seq of 30 Dec, width 512 | 30,000 | 0.537 | same |
| All RNA-seq of 30 Dec, plain | 30,000 | 0.531 | same |
| All RNA-seq of 30 Dec, a memory of 64 windows | 30,000 | 0.503 | worse |
| Cells of 32 bases, memory of 16 windows | 30,000 | 0.523 | worse |

- **Width 512 with tighter clipping is the best recipe at one window** (0.561 and 0.569 on two different store lists),
  but it levels off between 45,000 and 60,000 steps (0.561 to 0.553 on the masked corrected stores), within the noise.
- **The RNA-seq store of 30 Dec adds nothing on this score** (0.531 against 0.5395 at 30,000 steps); the score may be
  blind to it, as for GTEx by tissue. A memory of 64 windows read 0.503: no gain from a larger memory.
- Long schedules: eight times the steps read 0.547 at 180,000 and 0.552 at 120,000 on the first corrected stores,
  about the level of the 60,000-step runs, so more steps alone did not help at one window.
- Megabase on the final list at 30,000 steps: 0.551 against 0.504 for the first megabase run (+0.048, interval
  +0.020 to +0.072), the same as the list of 29 Dec (0.552) ([the post](https://longevity-genie.zulipchat.com/#narrow/near/656976518)).
- Described tracks: the fixed code held at 6,000 steps (readout 0.350, no plain run at that step to compare); three of
  the six 60,000-step follow-ups run (about 21:00 to 22:00 starts, results 2 to 2.5 hours later in CET).

## 1 Jan 2027, 21:00 CET: tracks and samples described by text

Anton's direction of the day is D54 and D55 in `docs/DECISIONS.md`. Every run below has a linear predictor, one window,
60,000 steps, one small card, and the list with GTEX by tissue in which kidney and salivary gland are held out cleanly
(the splice store masked, one tissue key for GTEx and ENCODE names, a quarter of the questions asking one track).
Text vectors come from `google/embeddinggemma-biomed`. The control of all of them is the first row. No result yet:
readouts on the 24 tracks at 30,000 steps late on 1 Jan, at 60,000 steps in the morning of 2 Jan.

| run (job) | what changes against the control |
|---|---|
| lookup vectors on the clean list (7065377) | the control |
| full description as text (7065378) | a text vector added to the lookup vectors |
| text in place of the tissue lookup (7065380) | the tissue lookup vector dropped |
| tissue name only as text (7065399) | the text is the tissue name alone |
| full text with species taxonomy (7065400) | the species' taxonomy added to the text |
| full text with species life history (7065401) | lifespan, body mass and the like from AnAge added |
| longer ENCODE text (7065437) | the longer line per track from the builder |
| longer ENCODE text without the lab (7065438) | the lab name removed from it |
| single GTEx samples with their long text, as drawn (7065520) | 17,247 single samples join the list, about 3 in a window |
| single GTEx samples, half of each window (7065569) | about 25 single samples in a window |

The six described runs of 28 to 30 Dec (0.475 to 0.423 against 0.524 for plain columns at 60,000 steps) are not
readable as an unseen-tissue test: the splice store leaked 12 to 16 tracks of the held-out tissues, GTEx and ENCODE
used different tissue keys, and kidney RNA-seq was in training. Astra's review fixed the reading: kidney chooses,
salivary gland is read once under a lock, and 21 of the 31 pooled GTEx tracks contain held-out donors, so a strict
donor score leaves them out.

Not yet run: text per non-human track from the builder's table of 108 tracks; the species part restored in the long
lines (301 lack it); a species left out whole before any cross-species claim for life history.

The megabase JEPA on the final list reads 0.616 on the 24 tracks at 150,000 steps (the first megabase run: 0.554). With
frozen heads at 10,000 head steps it leads the first megabase encoder on gene finding (0.754 against 0.714 for three
species) and on binding on chr8/9; the other tests are inside their noise.

## 2 Jan 2027, 06:00 CET: text descriptions at 30,000 and 45,000 steps, shared networks, the combined A100 run

**Text beside or in place of the learned vectors changes nothing we can measure on the 24 tracks.** Eight runs on
the clean held-out list, one window, 24-track linear readout (higher is better, noise about 0.02):

| run | 30,000 steps | 45,000 steps |
|---|---|---|
| lookup control (learned vectors for assay, tissue, strand, species) | 0.397 | 0.418 |
| longer ENCODE lines without the lab name | 0.407 | 0.426 |
| full description with species taxonomy | 0.406 | 0.412 |
| tissue name text only | 0.404 | 0.418 |
| full description with species life history | 0.401 | 0.420 |
| full description text beside the lookups | 0.399 | 0.414 |
| longer ENCODE lines | 0.396 | 0.408 |
| text in place of the tissue lookup | 0.392 | 0.413 |

The 24-track readout uses only the DNA encoder, so it cannot show whether a description carries to an unseen
tissue. That is the unseen-tissue test: kidney readings of all twelve text runs at 60,000 steps are armed under one
lock (`unseen-tissue-test/lock-of-the-text-comparison-on-the-clean-held-out-list-20270102.json`), salivary gland is
read once after Astra has seen the kidney table. Longer lines with non-human sample lines: 0.389 and 0.385 at 30,000
steps, within noise of their control (0.396). Single GTEx samples at 30,000 steps: 0.402 with half of each window
reserved for them, 0.384 as drawn, against 0.392 for their control.

**Described tracks still score below plain columns at one window** (0.40 against 0.489 at 30,000 steps for the
plain-columns run with GTEx). The combined A100 run carries this risk.

**One track encoder and predictor for all species (D56).** Until 2 Jan every genome had its own track encoder and
predictor, so a description could not carry from one species to another, and the species plan of 1 Jan could not
test what it claimed. `--shared-track-model` shares both across all described sources; the per-genome pair of runs
with opossum and cat left out is a weak reading, the shared pair (learned labels against text alone with life
history) is the real one. `--description-text-alone` removes every learned lookup vector, so a track is its text
vector alone.

**The combined A100 run (D57), started 2 Jan 04:10 CET, job 7066212.** Megabase recipe of 30 Dec + every measured
track given by its text embedding alone + one track encoder and predictor for 28 described species and strains +
ESM-C codon features, on the builder's clean list of 2 Jan. The 128 human ESM-C channels have label rows, so they
are described tracks with a text vector each, drawn through the shared predictor like the measured tracks (Astra
checked the run's manifest); they are not plain columns, as first planned. Stores without a description (gene
structure, reading frame) train as plain columns on 10 % of each source's steps; the 10 % is untested. Measured
before the start: 0.77 s a step and 6.9 GB at a 131 kb window, 0.92 s a step and 32 GB at the megabase window.
Control: the megabase run of 30 Dec at the same step (24 tracks: 0.551, 0.564, 0.598, 0.616 at 30,000, 50,000,
100,000, 150,000 steps at a 1 Mb context; the first megabase JEPA reads 0.554 at 150,000). Megabase readouts use
`--context 1048576`: two readouts of 2 Jan ran at 131 kb by my omission and are kept apart as `-context-131kb` files.

Not yet run: the species test on the shared pair (Astra's review of the script first); age and donor tests on the
single-sample run; FANTOM5 sample lines and expression-profile text per GTEx sample; recount3 samples in the
megabase list; one predictor layer for the shared predictor.

## 2 Jan 2027, 09:30 CET: the text runs at 60,000 steps and the first kidney readings

Text neither helps nor hurts. Clean one-window list, 60,000 steps, higher is better; 24-track noise about 0.02.
Kidney is GTEx RNA-seq on chr8 and chr9 in the unseen-tissue test: the locked tissue-specific score, and Astra's
diagnostic with each side's own mean removed (are the predicted kidney deviations the measured ones).

| run | 24 tracks | kidney, locked score | kidney deviations followed |
|---|---|---|---|
| lookup control (learned vectors) | 0.434 | 0.220 | 0.055 |
| tissue name text only | 0.431 | 0.222 | 0.034 |
| full description with species taxonomy | 0.431 | 0.216 | 0.022 |
| longer ENCODE lines without the lab name | 0.428 | 0.213 | -0.027 |
| full description with species life history | 0.423 | 0.218 | 0.002 |
| full description text beside the lookups | 0.422 | 0.216 | -0.006 |
| longer ENCODE lines | 0.417 | 0.217 | -0.038 |
| text in place of the tissue lookup | 0.413 | 0.220 | 0.028 |

The locked score does not separate the runs, and each is within 0.003 of what the same model predicts for the average
training tissue; the measured average of the 29 training tissues scores 0.930 on plain signal, the models about
0.22. Kidney is the easy case for the control (a trained kidney vector, ENCODE kidney tracks in training). The
plain-columns run with the same GTEx tracks scores 0.523 on the 24 tracks at 60,000 steps: describing tracks costs
about 0.09 at one window, with learned vectors or with text.

Text alone, with no learned vector of any field, at 30,000 steps: 0.402 (short text) and 0.395 (longer text),
against 0.397 for the lookup control and 0.392 for text in place of the tissue lookup. Dropping the learned vectors
costs nothing on this readout.

The combined A100 run at the 1 Mb context: 0.317 against 0.446 at 5,000 steps and 0.400 against 0.506 at 10,000
for the megabase run of 30 Dec; the megabase run of 30 Dec scores 0.614 at 200,000 steps (first megabase JEPA 0.565).

The unseen-species test reads liver H3K27ac and H3K4me3 of cat and opossum (there is no RNA-seq in those stores).
Astra cleared it as exploratory: baselines are the average over donor descriptions and a relative fixed in advance
(dog for cat, Tasmanian devil for opossum); the best single donor is selected with target data and reported apart;
a gain over the average within one run tests the matching description, two runs compared are two whole recipes.

Idea not yet tried: since the predictor barely separates tissues, a loss term or a draw that asks the same window
for two tissues and rewards the difference between them (today 25 % of questions are single-track).

## 2 Jan 2027, 10:25 CET: shared networks and single samples on the 24 tracks

Sharing the track encoder and predictor across species costs nothing on the 24 tracks at 30,000 steps (opossum and
cat left out of all four runs; noise about 0.02):

| tracks named by | one network per genome | one network for all species |
|---|---|---|
| learned labels | 0.403 | 0.396 |
| text alone, with species life history | 0.388 | 0.400 |

Single GTEx samples described by their long text, at 60,000 steps: 0.436 with samples as drawn (about three a
window) and 0.424 with half of each window reserved for them, against 0.417 for their control, the run with the
longer ENCODE lines. Both are within noise of it. The age and donor tests on these runs are not written yet.

## 2 Jan 2027, 14:05 CET: the combined megabase recipe fails on its KronLSTM track encoder

The combined A100 run (megabase recipe of 30 Dec, tracks described by text alone, one track encoder and predictor
for all species; job 7066212) scores 0.383 on the 24 tracks at 30,000 steps (1 Mb context) against 0.551 for the
megabase run of 30 Dec at the same step. Its own held-out check shows why: the predictor follows held-out human
tracks with a correlation of about 0.02, flat from the start (megabase run of 30 Dec: 0.49; one-window run with
shared networks and text alone: 0.39). The short small-card test before the launch already showed 0.08 at 2,000
steps and was read only for errors, memory and speed. Rule from this: a short test before an A100 launch is read on
the held-out correlation of the main source against a working run at the same step.

Diagnostics, each the combined recipe with one part changed, 2,000 steps at one 131 kb window on a small card,
read on the held-out human correlation at 2,000 steps (higher is better; working runs show 0.33 to 0.54):

| one part changed | human held-out correlation | job |
|---|---|---|
| nothing (the A100 recipe) | 0.08 | 7066083 |
| plain (conv) track encoder in place of the KronLSTM one | 0.32 | 7067111 |
| learned vectors (assay, tissue, strand, species) in place of text | 0.16 | 7067113 |
| learned vectors with the target too | 0.10 | 7067158 |
| short text (assay, target, biosample, species) | 0.10 | 7067129 |
| KronLSTM predictor | 0.10 | 7067126 |
| one hidden predictor layer | 0.10 | 7067127 |
| no ESM-C tracks | 0.06 | 7067114 |
| no stopped target | 0.78 | 7067112 |

The KronLSTM track encoder came from the plain-columns megabase recipe, where it worked; with described tracks it
does not. All one-window described runs used the plain track encoder. The 0.78 without a stopped target is not
comparable: the target is trained too and may become easy to predict; it needs a 24-track readout. Rows between
0.06 and 0.16 cannot be told apart from one short run each.

Open (asked of Anton, 2 Jan 13:50): restart the A100 run with the plain track encoder. Untested ideas from this:
the small field embedding and the short text against the long text with the plain track encoder; why the KronLSTM
track encoder fails on described tracks (its input is one described track at a time in place of all columns).
Running: one-window text-alone run with a KronLSTM predictor to 60,000 steps (job 7067182), on Anton's word.

## 2 Jan 2027, 14:40 CET: the text comparison is complete (twelve runs, 60,000 steps, kidney read)

One window, linear predictor, clean list with kidney and salivary gland held out; control: learned lookup vectors,
no text. Higher is better. "Gain over own average" is the diagnostic: the model's kidney prediction minus its own
mean prediction over training tissues, scored tissue-specifically.

| how tracks are described | 24 tracks | kidney tissue-specific | gain over own average |
|---|---|---|---|
| lookup vectors, no text (control) | 0.434 | 0.220 | +0.055 |
| tissue name as text only | 0.431 | 0.222 | +0.034 |
| full text with species taxonomy | 0.431 | 0.216 | +0.022 |
| text alone, no lookup vector | 0.429 | 0.216 | -0.010 |
| longer text alone, no lookup vector | 0.429 | 0.213 | +0.010 |
| longer lines with non-human sample and study lines | 0.429 | 0.221 | +0.032 |
| longer ENCODE lines without the lab | 0.428 | 0.213 | -0.027 |
| longer lines with non-human sample lines | 0.424 | 0.218 | +0.001 |
| full text with species life history | 0.423 | 0.218 | +0.002 |
| full text beside the lookups | 0.422 | 0.216 | -0.006 |
| longer ENCODE lines | 0.417 | 0.217 | -0.038 |
| text in place of the tissue lookup | 0.413 | 0.220 | +0.028 |

Reading: text alone costs nothing measurable, so lookup vectors are not needed (good for a universal model). No
description moves the unseen-tissue score (0.213 to 0.222); the predictor barely separates tissues. Salivary gland
is unread; asked Astra for the go. Untested ideas that follow: a draw or loss that asks one window for two tissues
and rewards their difference; these need Anton's yes.

## 2 Jan 2027, 15:10 CET: final salivary gland readings of the text comparison (read once, Astra's go)

Transfer to held-out GTEx RNA-seq; 60,000-step checkpoints; table script
`unseen-tissue-test/final_table.py` in the scratch folder of the runs.

| run | how asked | signal | tissue-specific | predicted mean of training tissues | gain over own average [95 %] |
|---|---|---|---|---|---|
| text alone, no lookup vector | text, no fit | 0.243 | 0.193 | 0.193 | +0.002 [-0.001, +0.005] |
| longer text alone, no lookup vector | text, no fit | 0.254 | 0.193 | 0.194 | -0.001 [-0.007, +0.006] |
| text in place of the tissue lookup | text, no fit | 0.229 | 0.192 | 0.193 | -0.007 [-0.010, -0.004] |
| lookup control | fitted vector | 0.249 | 0.192 | 0.195 | -0.027 [-0.046, -0.010] |
| full description text beside the lookups | fitted vector | 0.252 | 0.192 | 0.194 | -0.031 [-0.051, -0.014] |
| full description with species taxonomy | fitted vector | 0.247 | 0.193 | 0.194 | -0.024 [-0.039, -0.012] |
| longer ENCODE lines | fitted vector | 0.244 | 0.194 | 0.195 | -0.024 [-0.040, -0.010] |
| longer ENCODE lines without the lab name | fitted vector | 0.252 | 0.192 | 0.194 | -0.032 [-0.051, -0.014] |
| longer lines with non-human sample lines | fitted vector | 0.247 | 0.193 | 0.194 | -0.023 [-0.038, -0.011] |
| longer lines with sample and study lines | fitted vector | 0.248 | 0.193 | 0.194 | -0.022 [-0.035, -0.009] |
| tissue name text only | fitted vector | 0.233 | 0.192 | 0.194 | -0.028 [-0.042, -0.015] |
| full description with species life history | failed before final scoring (job 7067288, file-system error at 41 s); reservation kept, no retry under this lock | | | | |

Reading: no run predicts anything specific to salivary gland beyond its average-tissue prediction. Rows asked by
text and rows with a fitted vector are different tests and are not ranked against each other.
