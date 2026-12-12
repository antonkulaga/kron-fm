# Decisions — kron-fm

The person's calls on this repository's work and rules, one entry each (the seats kit's base, D267). A later call that
changes one names it as amended; entries are never edited. Started 12 Dec 2026 by the DNA trainer with the calls of
11 Dec; earlier calls live in the Zulip topic `#kron-fm > human decisions`.

## D1 — The benchmark board ranks every model on the same tests (2026-12-11)

Anton asked whether the board's mean rank could be trusted when AlphaGenome lacks some tests ("my major issue if I can
trust the rank calculation ... or because of this ommisions it is commputed wrongly?"), then: "so then recompute the
benchmark table with what you recommend". Decided: the headline rank, which sets the order and the medals, uses only
the tests every model has (binding, HAR, MFASS); a second column ranks our own runs among themselves on all five tests
(adding both gene-finding tests). Why: a mean over different test sets favoured whichever model skipped its weak tests.
Rejected: one mean rank over the tests each model has (the old board).

## D2 — AlphaGenome-gap fine-tunes run one after another; 32bp 8 Dec keeps its card (2026-12-11)

Asked whether to stop "32bp, 8 Dec" so a second A100 could run the fine-tunes in parallel, Anton: "I do not think
training with two cards will speed things up too much". Decided: the run keeps training; the fine-tunes run in series.
Rejected: stopping it for a second card. (The first fine-tune then fit on 2080 Ti cards, so no A100 was needed.)

## D3 — Try AlphaGenome zero-shot on gene structure (2026-12-11)

Anton: "but if it is far out of trianing can we at least try? Maybe its zero shot is good". Decided: score AlphaGenome
on our gene-finding species zero-shot, first its splice sites (average precision beside our splice head), then gene
structure through our decoder if the first carries over; evaluation only, as its terms require. Rejected: leaving its
gene-finding cells as "not run".

## D4 — Answered questions are marked on the question itself (2026-12-11)

Anton, in `human decisions`: "what I want is to edit and put the first checkbox or similar icon before the question so
I will scan visually". Decided: each seat edits its own question message to open with ✅ (or ↩️ when withdrawn) once
answered, and posts new questions as kept messages so they can be edited. Rejected: a closing line only.
