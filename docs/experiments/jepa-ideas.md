# Ideas for a better JEPA genome model: what we tested, and what we have not

Kept by the DNA trainer seat. Started on 24 Dec 2026, after Anton asked whether such a file exists. It is a
working record: nearly every result below rests on **one training seed**, and none is a claim of the paper yet.
The sister file for KronGenome is `krongenome-ideas.md` beside this one (not yet written).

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
- Every result has its full row, with the links to the chat posts, in the
  [table of JEPA experiments](https://longevity-genie.zulipchat.com/#narrow/near/653353309) in the JEPA topic.

## Tested: ideas that helped

| Idea | What was changed | Control, in full | Score | Control's score | Difference, 95 % interval | One change only? | Date |
|---|---|---|---|---|---|---|---|
| A window of 1 Mb, at equal steps | one window of 1,048,576 bases a step, where the control has one of 131,072 | the same JEPA on 18 genomes with a KronLSTM predictor and a 131 kb window, both at 30,000 steps, linear readout at 1 Mb of context | 0.526 | 0.438 | +0.088, +0.072 to +0.111 | no: each step also sees eight times the DNA | 21 Dec |
| A KronLSTM track encoder | a KronLSTM encoder for the tracks, where the control has a convolutional one | the one-window JEPA (9 encoder layers, 8 memory heads of width 128, 64-base cells, a convolutional track encoder, an MLP predictor, one 131 kb window a step, 18 genomes), at 30,000 steps, linear readout | 0.458 | 0.438 | +0.020, +0.009 to +0.032 | no: it is also larger, 81 against 29 million parameters; the widened convolutional encoder in the second table covers the size | 21 Dec |
| All of KronGenome's data, at 1 Mb, trained for longer | 27 genomes with tracks, 834 genomes as DNA alone, the mitochondria and 116 human contact maps; 100,000 steps | the 1 Mb JEPA on 18 genomes at its last step, 30,000; linear readout | 0.547 | 0.526 | +0.021, +0.010 to +0.034 | no: data, track encoder, DNase store and the number of steps all differ | 22 Dec |
| More JEPA steps, 100,000 to 150,000 | the same run, 50,000 steps later | the 1 Mb JEPA on all data at its own 100,000 steps, linear readout | 0.554 | 0.547 | +0.007, +0.002 to +0.014 | yes | 23 Dec |
| More JEPA steps, 150,000 to 200,000 | the same run, continued with its learning rate restarted at half of the peak | the 1 Mb JEPA on all data at its own 150,000 steps, linear readout | 0.565 | 0.554 | +0.010, +0.005 to +0.015 | yes, apart from the restarted learning rate | 23 Dec |
| JEPA steps from 50,000 to 100,000, read under fresh heads | the same frozen head run on the 1 Mb JEPA encoder taken at 100,000 JEPA steps | the frozen head run on the 1 Mb JEPA encoder taken at 50,000 JEPA steps (fresh KronGenome decoder and heads, 131 kb windows), both after 30,000 head steps | 0.594 | 0.558 | +0.036, +0.024 to +0.047 | yes | 23 Dec |
| A frozen JEPA encoder under fresh heads | a KronGenome decoder and heads trained for 30,000 head steps on the frozen 1 Mb JEPA encoder taken at 100,000 JEPA steps | the same decoder and heads on the frozen KronGenome encoder (64 bp, frame + protein, step 380,000), both after 30,000 head steps | 0.594 | 0.570 | +0.024, +0.007 to +0.053 | yes for the head recipe; the two encoders differ in objective, window and training time | 23 Dec |
| A long head run on 1 Mb windows | the same fresh decoder and heads, trained on 1 Mb windows for 100,000 head steps, on the frozen encoder taken at 150,000 JEPA steps; read at 30,000 head steps, smoothed weights | the builder's short head run on 131 kb windows on the same frozen encoder, at its end, 30,000 head steps | 0.644 | 0.598 | +0.046, +0.014 to +0.067 | no: window, schedule and DNA per step all differ | 23 Dec |
| Splice sites of 686 species in the head recipe | the head run trains its splice head on 686 species, where the control trains it on human alone; 10,000 head steps on the frozen KronGenome encoder | the same frozen short head run on the KronGenome encoder without them, 10,000 head steps | exact coding exons 0.193 | 0.128 | +0.065, no interval; ahead on nine of nine species | yes | 23 Dec |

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

## Tested: ideas that made no difference, or that hurt

| Idea | What was changed | Control, in full | Score | Control's score | Difference, 95 % interval | One change only? | Verdict | Date |
|---|---|---|---|---|---|---|---|---|
| A window of 1 Mb, at equal DNA seen | one window of 1 Mb a step, read at step 3,750 | the same JEPA on 18 genomes with a 131 kb window at 30,000 steps, both read at 1 Mb of context | 0.448 | 0.438 | +0.010, -0.004 to +0.028 | no: an eighth of the steps | we cannot tell | 21 Dec |
| The long head run against the complete model | the long head run of the first table, at 30,000 of 100,000 head steps, trained weights | the complete KronGenome (64 bp, frame + protein, its own heads, step 380,000) | 0.637 | 0.655 | -0.019, -0.043 to +0.005 | no: two whole models | we cannot tell | 23 Dec |
| A KronLSTM predictor | a KronLSTM predictor, where the control has an MLP per cell | the one-window JEPA (9 encoder layers, 8 memory heads of width 128, 64-base cells, a convolutional track encoder, an MLP predictor, one 131 kb window a step, 18 genomes), at 30,000 steps, linear readout | 0.434 | 0.438 | -0.004, -0.010 to +0.003 | yes | we cannot tell | 21 Dec |
| A wider convolutional track encoder | the convolutional track encoder widened to 81 million parameters | the one-window JEPA (9 encoder layers, 8 memory heads of width 128, 64-base cells, a convolutional track encoder, an MLP predictor, one 131 kb window a step, 18 genomes), at 30,000 steps, linear readout | 0.432 | 0.438 | -0.006, -0.013 to +0.002 | yes | we cannot tell | 21 Dec |
| Narrower memory heads | 8 heads of width 64, where the control has width 128 | the one-window JEPA (9 encoder layers, 8 memory heads of width 128, 64-base cells, a convolutional track encoder, an MLP predictor, one 131 kb window a step, 18 genomes), at 30,000 steps, linear readout | 0.428 | 0.438 | -0.011, -0.016 to -0.004 | yes | behind | 21 Dec |
| More, narrower memory heads | 16 heads of width 64 | the one-window JEPA (9 encoder layers, 8 memory heads of width 128, 64-base cells, a convolutional track encoder, an MLP predictor, one 131 kb window a step, 18 genomes), at 30,000 steps, linear readout | 0.429 | 0.438 | -0.009, -0.026 to +0.002 | no: number and width of the heads | we cannot tell | 21 Dec |
| Wider memory heads | 8 heads of width 256 | the one-window JEPA (9 encoder layers, 8 memory heads of width 128, 64-base cells, a convolutional track encoder, an MLP predictor, one 131 kb window a step, 18 genomes), at 30,000 steps, linear readout | 0.434 | 0.438 | -0.004, -0.012 to +0.003 | yes | we cannot tell | 21 Dec |
| A narrower track state | track state and prediction of width 64, where the control has 128 | the one-window JEPA (9 encoder layers, 8 memory heads of width 128, 64-base cells, a convolutional track encoder, an MLP predictor, one 131 kb window a step, 18 genomes), at 30,000 steps, linear readout | 0.428 | 0.438 | -0.010, -0.019 to -0.003 | yes | behind | 21 Dec |
| A wider track state | width 256 | the one-window JEPA (9 encoder layers, 8 memory heads of width 128, 64-base cells, a convolutional track encoder, an MLP predictor, one 131 kb window a step, 18 genomes), at 30,000 steps, linear readout | 0.426 | 0.438 | -0.012, -0.030 to -0.003 | yes | behind | 21 Dec |
| Slow heads cut to the window | the ranges of the slow heads cut to 131 kb | the one-window JEPA (9 encoder layers, 8 memory heads of width 128, 64-base cells, a convolutional track encoder, an MLP predictor, one 131 kb window a step, 18 genomes), at 30,000 steps, linear readout | 0.444 | 0.438 | +0.005, -0.002 to +0.012 | yes | we cannot tell | 21 Dec |
| A deeper encoder | 12 encoder layers, where the control has 9 | the one-window JEPA (9 encoder layers, 8 memory heads of width 128, 64-base cells, a convolutional track encoder, an MLP predictor, one 131 kb window a step, 18 genomes), at 30,000 steps, linear readout | 0.434 | 0.438 | -0.005, -0.009 to -0.000 | yes | slightly behind | 21 Dec |
| Finer cells | cells of 32 bases, where the control has 64 | the one-window JEPA (9 encoder layers, 8 memory heads of width 128, 64-base cells, a convolutional track encoder, an MLP predictor, one 131 kb window a step, 18 genomes), at 30,000 steps, linear readout | 0.439 | 0.438 | +0.001, -0.008 to +0.008 | yes | we cannot tell | 21 Dec |
| More genomes with tracks, at 131 kb | 27 genomes with tracks and every kind of store, where the control has 18 genomes | the one-window JEPA with a KronLSTM predictor on 18 genomes, at 30,000 steps, linear readout | 0.424 | 0.434 | -0.010, -0.024 to +0.003 | no: nine more genomes and more kinds of store | we cannot tell | 21 Dec |
| Genomes as DNA alone, at 131 kb | the 27, plus 835 genomes with a masked-base loss, and the mitochondria | the one-window JEPA with a KronLSTM predictor on 18 genomes, at 30,000 steps, linear readout | 0.435 | 0.434 | +0.001, -0.009 to +0.011 | no: against the 18-genome control it also adds the nine genomes with tracks | we cannot tell | 21 Dec |
| Contact maps inside the window, at 131 kb | the 27 genomes with tracks, plus 116 human contact maps | the same JEPA on the 27 genomes with tracks and no contact maps, both at 30,000 steps, linear readout | 0.427 | 0.424 | +0.004, -0.005 to +0.017 | yes | we cannot tell | 22 Dec |
| Contacts between two windows, up to 20 Mb | the 27, plus 11 long-range human maps read between two windows | the same JEPA on the 27 genomes with tracks and no contact maps, both at 30,000 steps, linear readout | 0.425 | 0.424 | +0.001, -0.006 to +0.009 | yes | we cannot tell | 22 Dec |
| All of KronGenome's data, at 131 kb | the 27, the 835, the mitochondria and the 116 contact maps together | the one-window JEPA with a KronLSTM predictor on 18 genomes, at 30,000 steps, linear readout | 0.426 | 0.434 | -0.008, -0.017 to +0.004 | no: four additions at once | we cannot tell | 21 Dec |
| More steps for the older four-window JEPA | 70,000 and 90,000 steps | the older JEPA (four 131 kb windows a step, per-CpG methylation, convolutional track encoder) at its own 30,000 steps, linear readout | 0.518, 0.517 | 0.515 | +0.003 and +0.002, no interval | yes | no gain | 20 Dec |
| Training the encoder together with the heads | the encoder is trained with the heads at the full learning rate, starting from the 1 Mb JEPA taken at 50,000 steps | the frozen head run on the 1 Mb JEPA encoder taken at 50,000 JEPA steps (fresh KronGenome decoder and heads, 131 kb windows), both after 30,000 head steps | 0.422 | 0.558 | -0.136, -0.156 to -0.114 | yes | far behind | 22 Dec |
| The same recipe from random weights | everything trained, with no JEPA start | the frozen head run on the 1 Mb JEPA encoder taken at 50,000 JEPA steps (fresh KronGenome decoder and heads, 131 kb windows), both after 30,000 head steps | 0.396 | 0.558 | -0.162, -0.183 to -0.142 | no: no JEPA start, and the encoder trains | far behind | 22 Dec |
| The encoder trained at a tenth of the rate | the encoder gets a tenth of the heads' learning rate | the frozen head run on the 1 Mb JEPA encoder taken at 50,000 JEPA steps (fresh KronGenome decoder and heads, 131 kb windows), both after 30,000 head steps | 0.566 | 0.558 | +0.008, -0.006 to +0.021 | yes | we cannot tell | 23 Dec |
| Training the context rows | the encoder's 256 context rows, which the JEPA leaves at zero, train with the heads | the frozen head run on the 1 Mb JEPA encoder taken at 150,000 JEPA steps (fresh KronGenome decoder and heads, 131 kb windows), both after 30,000 head steps | 0.582 | 0.598 | -0.016, -0.022 to -0.009 | yes | behind | 23 Dec |
| Training the context rows and the extra inputs | also the 8 extra input channels of the stem | the frozen head run on the 1 Mb JEPA encoder taken at 150,000 JEPA steps (fresh KronGenome decoder and heads, 131 kb windows), both after 30,000 head steps | 0.579 | 0.598 | -0.019, -0.034 to -0.008 | no: two sets of weights; against the run with the context rows alone -0.003, -0.019 to +0.008 | behind | 24 Dec |
| The reading frame of 676 more species in the JEPA | the 131 kb JEPA also reads the reading frame of 676 annotated species, and the gene structure of 16 | its twin, the 131 kb JEPA on all data that reads the 676 species as DNA alone; both at 30,000 JEPA steps under the same frozen head run, 10,000 head steps | coding bases, average precision 0.100; 24 tracks 0.414 | 0.080; 0.422 | tracks -0.008, -0.021 to +0.000; no interval for the gene scores | no: the 676 species also lost their masked-base training | no gain; both near the floor | 23 Dec |
| The whole gene annotation of those species | gene structure, splice sites and reading frame through one shared track encoder | its twin, the 131 kb JEPA on all data that reads the 676 species as DNA alone; both at 30,000 JEPA steps under the same frozen head run, 10,000 head steps | coding bases, average precision 0.096; 24 tracks 0.415 | 0.080; 0.422 | tracks -0.007, -0.018 to +0.007; no interval for the gene scores | no: the same fault | no gain; both near the floor | 23 Dec |

Notes on these rows:

- **Training the context rows led early and did not last.** At 10,000 head steps that run was ahead on binding,
  0.677 against 0.642 with a noise of 0.01, and on exact exons on nine of nine species. At 30,000 head steps it is
  a little behind the frozen run on the tracks and on all four gene measures. Its binding at 30,000 is not in yet.
- **The gene annotation tests are weak.** A 131 kb JEPA of 30,000 steps finds no exact exon under any of the three
  encoders, so the test cannot separate them. The builder also found a fault: in both annotation runs the 676
  species lost their masked-base training. Two runs that answer it are in the list below.
- **The gene-state head was not judged.** In its first test it got about 1,000 updates and had not learned the
  place of a base in its codon. A pair with four times the updates runs now.
- **The first megabase run on all data was behind at equal steps.** At 30,000 steps it scored 0.504 against 0.526
  for the 1 Mb JEPA on 18 genomes. It passed that run only with more steps. Data, track encoder and DNase store
  all differ between the two, so this pair does not say which of them costs the early steps.

## Running or queued

| Idea | What is changed | Control, in full | Result due (CET) |
|---|---|---|---|
| More JEPA steps, to 300,000 | the 1 Mb JEPA on all data trains on | itself at 150,000 and at 200,000 steps, linear readout; and the builder's head run on each encoder | 250,000 steps on 24 Dec at about 11:15; 300,000 on 25 Dec |
| The long head run to its end | 100,000 head steps on 1 Mb windows | the complete KronGenome | 50,000 head steps on 24 Dec at about 10:00; the end on 25 Dec at about 14:00 |
| Annotated species kept as DNA too | each of the 676 species is in the list twice, so that it keeps its masked-base training | the twin without annotation | linear readout on 24 Dec at about 03:15; gene finding at about 09:30 |
| Annotated species at 20 % of the steps | their share of the steps raised from 5.9 % | the same twin | the same times |
| The gene-state head with enough updates | splice sites of 686 species and the gene heads trained in every group of steps, with and without the gene-state head | the run of the pair without the gene-state head | 24 Dec at about 03:35 and 08:00 |
| Contact maps at 1 Mb | the 1 Mb JEPA on all data without the 116 contact maps, 30,000 steps | the 1 Mb JEPA on all data at the same step, which scored 0.504 | 26 Dec at about 06:30 |

## Not yet tested

Each row says who raised the idea, where that is known, and what it waits for. The builder and astra are asked to
add theirs.

| Idea | What it would change | Why it might help | Waits for |
|---|---|---|---|
| JEPA training to 400,000 steps | 100,000 more steps after 300,000 | the linear readout still rises a little at each reading | Anton's decision, asked with the reading at 250,000 steps |
| A long head run with the splice sites of 686 species | the long head run's splice head trained on 686 species | the short head runs gained exact exons from it on nine of nine species | Anton's decision: restart the running one, or give them to the next one |
| The fair control of the 1 Mb JEPA on all data | the 1 Mb JEPA on 18 genomes with the KronLSTM track encoder | the two megabase runs differ in data, track encoder and DNase store at once | an A100 card |
| A weight per assay family in the JEPA loss | more weight on PRO-cap and RNA-seq | the frozen states read those assays worst | the builder's design |
| The annotation pair at 100,000 JEPA steps | the fixed annotation run and its twin, trained for longer | at 30,000 steps both are near the floor on gene finding | the result of the fix run, then Anton's yes |
| The next JEPA source lists | 272 more human ATAC-seq experiments, the 14 rebuilt liver stores, the newest mitochondrial store | more and cleaner tracks | the lists are built; no run is planned yet |
| A teacher for gene finding | train the gene heads on the calls of a published gene finder for species without annotation | more species with gene labels | the species lists of the teacher are read; no run is planned yet |
| Several seeds of one run | two more seeds of the frozen head run | no result here has a measure of how much two seeds differ | cards |

## Decided against

| Idea | Decision | Why |
|---|---|---|
| The feedback of arXiv 2608.17981 ("recirculation") as a two-pass sweep on KronGenome | not run ([D27](../DECISIONS.md)) | on the frozen glucose forecaster the model's own feedback did not beat a vector from another person's stream in any of 15 layer pairs |
| Restarting the long head run to train the weights that the JEPA left at zero | the run stays frozen (the trainer's call, 23 Dec) | training those weights gave no gain at 10,000 head steps, and the runs that train them ended behind at 30,000 |
