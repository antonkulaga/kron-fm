"""Keep only the choices where the anchor and **both** candidates are copy-neutral in **both** cell lines.

    uv run python scripts/kron_dna/contact_pair_filter.py RESULT.json CHAIN CALLS_X.bed.gz CALLS_Y.bed.gz OUT.json

The two-map disagreement test (`contact_pair_maps.py`) says whether the head's answer depends on which map
it is asked about. A map-specific **artifact** can do that too, and copy number is the obvious one: K562 is
heavily aneuploid and GM12878 is not. This restricts the test to loci where neither line has a catalogued
aberration, so that explanation is not available.

**The accounting comes before the score** (astra, 652243089). A choice is excluded for one of two reasons
and they are counted apart, because they mean different things:

- **abnormal** — one of the three intervals overlaps an `amp`, `het.del` or `homo.del` call in either line.
  The locus is known not to be neutral.
- **no call** — no interval overlaps an abnormal call, but some part of some interval has no call at all:
  a chain gap, or sequence the assay never covered. **Absence of a call is not evidence of neutrality**,
  so these are dropped too, and counted separately so a reader can see how much of the loss is ignorance
  rather than aberration.

Abnormal takes precedence where both apply, so the counts do not double-count a choice.

**Why one saved number per choice is enough.** The two candidates of a choice are the cells at
``anchor ∓ separation × cell``: both are the same distance from the anchor, which is what makes the choice
sound. So the anchor cell's offset and the separation determine all three intervals, and this runs on a
finished result file with no model and no card.

**What a small retained count means.** If few choices survive, the filtered score is not a quiet negative —
it is unavailable, and the count is the finding. A chromosome with zero retained choices is reported as
such rather than as a number.
"""
from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import numpy as np

ABNORMAL = ("amp", "het.del", "homo.del")


def merge(spans: list) -> list:
    """Overlapping half-open spans merged, sorted."""
    out: list = []
    for a, b in sorted(spans):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(a, b) for a, b in out]


def covered_by(spans: list, start: int, end: int) -> bool:
    """Whether ``[start, end)`` lies wholly inside the merged ``spans``. A span list that leaves a hole in
    the middle does not cover it: partial coverage is not coverage, because the uncovered part is exactly
    where an unlisted aberration would sit."""
    if end <= start:
        return False
    for a, b in spans:
        if a <= start and end <= b:
            return True
        if a >= end:
            break
    return False


def overlaps(spans: list, start: int, end: int) -> bool:
    """Whether ``[start, end)`` touches any of the merged ``spans`` at all."""
    for a, b in spans:
        if a < end and start < b:
            return True
        if a >= end:
            break
    return False


def classify(normal: dict, abnormal: dict, intervals: list) -> str:
    """``"keep"``, ``"abnormal"`` or ``"no call"`` for one choice's three intervals, given the merged
    ``normal`` and ``abnormal`` spans of **both** lines as ``{line: spans}``.

    Abnormal wins over a missing call, so the two counts partition the excluded choices."""
    for line in abnormal:
        for start, end in intervals:
            if overlaps(abnormal[line], start, end):
                return "abnormal"
    for line in normal:
        for start, end in intervals:
            if not covered_by(normal[line], start, end):
                return "no call"
    return "keep"


def intervals_of(anchor_cell_at: int, separation_cells: int, cell: int) -> list:
    """The three intervals of one choice: the anchor cell and the two candidates at ``∓ separation``."""
    off = separation_cells * cell
    return [(anchor_cell_at, anchor_cell_at + cell),
            (anchor_cell_at - off, anchor_cell_at - off + cell),
            (anchor_cell_at + off, anchor_cell_at + off + cell)]


def read_calls(path: str | Path, chain, want: set) -> tuple[dict, dict]:
    """``(normal, abnormal)`` as ``{chrom: merged spans}`` in the target assembly, projecting each hg19 call
    block by block. ``chain``: as :func:`liftover.load_chain` gives it; ``want``: hg19 chromosomes to read."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import liftover as LO                                                     # noqa: E402
    norm: dict = {}
    abn: dict = {}
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt") as f:
        for line in f:
            r = line.rstrip("\n").split("\t")
            if len(r) < 4 or r[0] not in want:
                continue
            into = abn if r[3] in ABNORMAL else norm if r[3] == "normal" else None
            if into is None:
                continue
            for q, a, b in LO.project(chain, r[0], int(r[1]), int(r[2]))[0]:
                into.setdefault(q, []).append((a, b))
    return ({k: merge(v) for k, v in norm.items()}, {k: merge(v) for k, v in abn.items()})


def main(argv: list[str]) -> None:
    result, chain_path = Path(argv[0]), Path(argv[1])
    calls_x, calls_y, out_json = Path(argv[2]), Path(argv[3]), Path(argv[4])
    o = dict(a.split("=", 1) for a in argv[5:] if "=" in a)
    chroms = o.get("chroms", "chr8,chr9").split(",")
    here = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(here / "src"))
    sys.path.insert(0, str(here / "scripts" / "kron_dna"))
    import polars as pl                                                        # noqa: E402
    import liftover as LO                                                      # noqa: E402
    import contact_partner_probe as PP                                         # noqa: E402

    contigs = pl.read_parquet(o.get("contigs", str(
        here.parent / "kron-fm/data/interim/genome/hg38/contigs.parquet")))
    layout = [(int(r["offset"]), int(r["offset"]) + int(r["end"]) - int(r["start"]), r["chrom"],
               int(r["start"])) for r in contigs.iter_rows(named=True)]

    def place(pos: int):
        """``(chrom, position within that chromosome)`` for a genome offset.

        The result file's offsets are in the genome's own laid-out space, where every contig follows the
        last; a call set is in chromosome coordinates. Comparing the two directly silently retains nothing,
        which is how this was caught: chr8 is 142.5 Mb called normal in both lines and the filter kept 0 of
        606 choices, every one of them as "no call"."""
        for lo, hi, ch, start in layout:
            if lo <= pos < hi:
                return ch, start + (pos - lo)
        return "?", pos

    res = json.loads(result.read_text())
    pc = res["per_choice"]
    if "anchor_cell_at" not in pc:
        raise SystemExit(f"{result} predates anchor_cell_at: rescore before filtering")
    cell = int(res["cell"])
    chain = LO.load_chain(chain_path, want=set(chroms))
    normal, abnormal = {}, {}
    for tag, path in (("x", calls_x), ("y", calls_y)):
        normal[tag], abnormal[tag] = read_calls(path, chain, set(chroms))

    score = np.array(pc["score"])
    anchor = np.array(pc["anchor"])
    sep = np.array(pc["separation_cells"])
    cell_at = np.array(pc["anchor_cell_at"])
    verdict = []
    for k in range(len(score)):
        ch, here = place(int(cell_at[k]))
        iv = intervals_of(here, int(sep[k]), cell)
        per_line_normal = {t: normal[t].get(ch, []) for t in normal}
        per_line_abn = {t: abnormal[t].get(ch, []) for t in abnormal}
        verdict.append(classify(per_line_normal, per_line_abn, iv))
    verdict = np.array(verdict)
    where = np.array([place(int(x))[0] for x in cell_at])

    report: dict = {}
    print(f"{result.name}: {len(score):,} choices, {len(np.unique(anchor))} anchors")
    for ch in sorted(set(where)):
        m = where == ch
        keep = m & (verdict == "keep")
        row = dict(choices=int(m.sum()), anchors=int(len(np.unique(anchor[m]))),
                   retained_choices=int(keep.sum()), retained_anchors=int(len(np.unique(anchor[keep]))),
                   excluded_abnormal=int((m & (verdict == "abnormal")).sum()),
                   excluded_no_call=int((m & (verdict == "no call")).sum()))
        if keep.sum() >= 50:
            v, lo, hi = PP.by_window_pair(score[keep], anchor[keep], seed=0)
            row["score"] = v
            row["ci95"] = [lo, hi]
            print(f"  {ch}: {row['retained_choices']:,}/{row['choices']:,} choices, "
                  f"{row['retained_anchors']}/{row['anchors']} anchors retained; "
                  f"excluded {row['excluded_abnormal']:,} abnormal, {row['excluded_no_call']:,} no call; "
                  f"score {v:.4f} [{lo:.4f}, {hi:.4f}]")
        else:
            row["score"] = None
            print(f"  {ch}: {row['retained_choices']:,}/{row['choices']:,} choices, "
                  f"{row['retained_anchors']}/{row['anchors']} anchors retained; "
                  f"excluded {row['excluded_abnormal']:,} abnormal, {row['excluded_no_call']:,} no call; "
                  f"**score unavailable** (fewer than 50 choices survive)")
        report[ch] = row
    keep_all = verdict == "keep"
    whole = None
    if keep_all.sum() >= 50:
        v, lo, hi = PP.by_window_pair(score[keep_all], anchor[keep_all], seed=0)
        whole = dict(score=v, ci95=[lo, hi], retained_choices=int(keep_all.sum()),
                     retained_anchors=int(len(np.unique(anchor[keep_all]))))
        print(f"  all: {keep_all.sum():,} choices retained, score {v:.4f} [{lo:.4f}, {hi:.4f}]")
    out_json.write_text(json.dumps(dict(
        result=result.name, calls=[calls_x.name, calls_y.name], cell=cell, by_chromosome=report,
        pooled=whole, null=0.5,
        note="A choice is kept only where the anchor and both candidate cells lie wholly inside explicit "
             "normal calls in both lines. Excluded choices are counted as 'abnormal' (one of the three "
             "overlaps an amp or deletion call in either line) or 'no call' (some part has no call at all: "
             "a chain gap, or sequence the assay never covered); abnormal takes precedence where both "
             "apply. Absence of a call is not evidence of neutrality, which is why 'no call' is dropped "
             "rather than kept. A chromosome with fewer than 50 retained choices has no score, not a "
             "quiet negative one."), indent=1))
    print(f"wrote {out_json}")


if __name__ == "__main__":
    main(sys.argv[1:])
