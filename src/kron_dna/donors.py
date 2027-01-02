"""The donor draw (``genome-train --donor-draw HEAD:STORE:SHARE``): a training window of the primary genome shown
as one person's own two haplotypes and scored against that person's own track.

A track head's store may hold experiments on cell lines of people whose phased genomes are in a haplotype panel (an
allele-site store with genotypes, :mod:`kron_dna.alleles`). Without the draw such a channel is trained on the
reference sequence, as every channel is: the model never sees what in the sequence makes one person's track differ
from another's. With it, a share of the primary genome's training windows becomes a *donor window*:

* a donor is drawn uniformly among the people who have a channel of the head observed at the window;
* both of the person's haplotypes are written into the window's reference bases (single-base substitutions only,
  so no coordinate moves): the model's input is their mean, 1.0 where they agree and 0.5 + 0.5 at a heterozygous
  position (:func:`kron_dna.genome.diploid_channels`);
* the window trains that person's channels of the head and nothing else measured on other people or on the
  reference: no other head, no other channel of this head. The masked-base loss stays, its target the person's
  base (one of the two at a heterozygous position, each haplotype as likely to be the one asked).

No donor window is drawn in a contig without a site of the panel (a chromosome the panel leaves out, chrY, an
unplaced scaffold): there the person's sequence is not known and the reference would be shown in their name.

Which person a channel belongs to is read from the head store's ``samples.json`` (its ``channels``: ``id`` and
``biosample_term``): the cell line's name is the panel's sample name, or Coriell's GM prefix for the panel's NA
(GM18858 is the line of NA18858). A split table (``--donor-split``, the columns ``sample_1000g`` and ``split``)
keeps every person not in its ``train`` part out of the draw, whatever the store observes.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from kron_dna.alleles import AlleleSites


def panel_name(biosample: str, panel) -> str | None:
    """The panel sample a cell line was made from: its own name, or NA for Coriell's GM; None when neither is in
    ``panel``."""
    for name in (biosample, "NA" + biosample[2:] if biosample.startswith("GM") else None):
        if name and name in panel:
            return name
    return None


def part_of(path: Path, part: str = "train") -> set[str]:
    """The people of one part of a donor split table (tab-separated; ``sample_1000g``, ``split``)."""
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
    if not rows or "sample_1000g" not in rows[0] or "split" not in rows[0]:
        raise ValueError(f"{path}: a donor split table has the columns sample_1000g and split")
    return {r["sample_1000g"] for r in rows if r["split"] == part}


def train_part(path: Path) -> set[str]:
    """The people of a donor split table's training part."""
    return part_of(path, "train")


class DonorDraw:
    """The people of a head's channels: who may be drawn at a window, their channels, their two haplotypes.

    ``sites``: the panel; ``panel``: its sample names in the order of its haplotypes (sample k: 2k, 2k + 1);
    ``ids``: the head's channel ids; ``channels``: the store's ``samples.json`` rows; ``train``: the people a split
    allows (None: no split given, every person with a channel)."""

    def __init__(self, sites: AlleleSites, panel: list[str], ids: list[str], channels: list[dict],
                 train: set[str] | None = None) -> None:
        if sites.carriers is None:
            raise ValueError("the panel has no genotypes (carriers.bits)")
        if 2 * len(panel) != sites.n_hap:
            raise ValueError(f"the panel names {len(panel)} samples for {sites.n_hap} haplotypes")
        row = {n: k for k, n in enumerate(panel)}
        where = {i: k for k, i in enumerate(ids)}
        self.sites = sites
        self.names: list[str] = []                    # the people who may be drawn
        self.sample: list[int] = []                   # each one's row of the panel
        self.of = np.full(len(ids), -1, dtype=np.int64)       # per channel of the head: its person here, or -1
        donor: dict[str, int] = {}
        no_person, not_train, elsewhere = 0, set(), 0
        for c in channels:
            if c.get("id") not in where:
                elsewhere += 1                        # a row of the table for a channel this head does not hold
                continue
            name = panel_name(str(c.get("biosample_term") or ""), row)
            if name is None:
                no_person += 1
                continue
            if train is not None and name not in train:
                not_train.add(name)
                continue
            if name not in donor:
                donor[name] = len(self.names)
                self.names.append(name)
                self.sample.append(row[name])
            self.of[where[c["id"]]] = donor[name]
        lo = np.searchsorted(sites.offset, sites.c_off)
        hi = np.searchsorted(sites.offset, sites.c_off + sites.c_len)
        self.has_sites = hi > lo                      # per contig of the layout, sorted by offset as sites.c_off
        self.counts = dict(channels=len(ids), donors=len(self.names), donor_channels=int((self.of >= 0).sum()),
                           channels_without_a_person=no_person, people_kept_out_by_the_split=len(not_train),
                           split_given=train is not None, contigs_with_sites=int(self.has_sites.sum()),
                           contigs=int(len(self.has_sites)), rows_of_other_channels=elsewhere)

    @classmethod
    def open(cls, sites: AlleleSites, panel_dir: Path, head_store: Path, ids: list[str],
             split: Path | None = None) -> "DonorDraw":
        """From the panel's ``samples.txt``, the head store's ``samples.json`` and, when given, a split table."""
        names = (Path(panel_dir) / "samples.txt").read_text().split()
        table = Path(head_store) / "samples.json"
        if not table.exists():
            raise ValueError(f"{head_store} has no samples.json: nothing says whose experiment a channel is")
        return cls(sites, names, ids, json.loads(table.read_text())["channels"],
                   None if split is None else train_part(split))

    def pick(self, observed: np.ndarray, at: int, rng: np.random.Generator) -> int | None:
        """A person for the window that starts at layout offset ``at``: uniform over the people with a channel in
        ``observed`` ([channels] bool: what the head supervises there). None in a contig without a site of the
        panel, or where no such channel is observed (nothing is drawn from ``rng`` then)."""
        k = int(np.searchsorted(self.sites.c_off, at, side="right")) - 1
        if k < 0 or not self.has_sites[k]:
            return None
        who = np.unique(self.of[observed & (self.of >= 0)])
        return int(rng.choice(who)) if len(who) else None

    def channels(self, donor: int, observed: np.ndarray) -> np.ndarray:
        """[channels] bool: the person's own channels among the observed ones."""
        return (self.of == donor) & observed

    def write(self, codes: np.ndarray, at: int, donor: int, rng: np.random.Generator
              ) -> tuple[np.ndarray, np.ndarray, int]:
        """The person's two haplotypes of the reference bases ``codes`` (layout offsets ``at:at + len(codes)``), in
        random order, and the number of bases they change between them. ``codes`` is left as it was."""
        hap = 2 * self.sample[donor] + int(rng.integers(0, 2))
        first, second = codes.copy(), codes.copy()
        n = self.sites.apply(first, at, hap) + self.sites.apply(second, at, hap ^ 1)
        return first, second, n
