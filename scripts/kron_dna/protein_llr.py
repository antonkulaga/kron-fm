"""A protein language model's log-odds of every amino-acid substitution at every residue of the transcripts of a
coding universe (prep_coding_universe.py), so a variant's protein-side score is a lookup by (transcript, residue, mt).

    python scripts/kron_dna/protein_llr.py UNIVERSE_DIR OUT_DIR [--model facebook/esm2_t33_650M_UR50D]

Needs ``transformers`` (not a dependency of this repository: run it from an environment that has it) and the model's
weights in the Hugging Face cache. One unmasked pass per window of a protein (the *wild-type marginal*: the model sees
the true residue; cheaper by the protein's length than masking each residue in turn, and a little weaker; say which
one a number comes from). A protein longer than ``--window`` residues is read in windows that overlap by half; a
residue takes its values from the window whose centre is nearest.

OUT_DIR: ``llr.f16.npy`` ``[residues of all transcripts, 20]``, ``log p(aa) - log p(wild type)`` in the order of
``ALPHABET`` (0 at the wild type; NaN at a residue the model has no letter for: ``*``, ``X``); ``index.parquet``
(transcript, first row, residues); ``llr.json``.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import polars as pl
import typer

ALPHABET = "ACDEFGHIKLMNPQRSTVWY"


def windows(length: int, size: int) -> list[tuple[int, int]]:
    """Half-overlapping windows ``[lo, hi)`` of at most ``size`` residues that cover ``length``."""
    if length <= size:
        return [(0, length)]
    step = size // 2
    los = list(range(0, length - size, step)) + [length - size]
    return [(lo, lo + size) for lo in los]


def owner(length: int, wins: list[tuple[int, int]]) -> np.ndarray:
    """For each residue the index of the window whose centre is nearest (the first of equals)."""
    centre = np.array([(lo + hi - 1) / 2 for lo, hi in wins])
    return np.abs(np.arange(length)[:, None] - centre[None, :]).argmin(1)


def assemble(length: int, wins: list[tuple[int, int]], parts: list[np.ndarray]) -> np.ndarray:
    """``[length, K]`` from each window's ``[hi - lo, K]`` values, by :func:`owner`."""
    own = owner(length, wins)
    out = np.zeros((length, parts[0].shape[1]), dtype=parts[0].dtype)
    for k, (lo, hi) in enumerate(wins):
        mine = np.flatnonzero(own == k)
        out[mine] = parts[k][mine - lo]
    return out


def main(universe: Path, out: Path, model: str = "facebook/esm2_t33_650M_UR50D",
         window: int = typer.Option(1020, help="residues per pass"), device: str = "cuda",
         limit: int = typer.Option(0, help="the first N transcripts only (a smoke run)")) -> None:
    import torch
    from transformers import AutoTokenizer, EsmForMaskedLM

    prot = pl.read_parquet(universe / "proteins.parquet")
    if limit:
        prot = prot.head(limit)
    tok = AutoTokenizer.from_pretrained(model)
    net = EsmForMaskedLM.from_pretrained(model).to(device).eval()
    if device.startswith("cuda"):
        net = net.half()
    cols = torch.tensor(tok.convert_tokens_to_ids(list(ALPHABET)), device=device)
    letter = {a: i for i, a in enumerate(ALPHABET)}
    out.mkdir(parents=True, exist_ok=True)
    total = int(prot["residues"].sum())
    llr = np.lib.format.open_memmap(out / "llr.f16.npy", mode="w+", dtype=np.float16, shape=(total, len(ALPHABET)))
    first, at, t0 = [], 0, time.time()
    for n, seq in enumerate(prot["sequence"].to_list()):
        wins = windows(len(seq), window)
        parts = []
        for lo, hi in wins:
            piece = "".join(a if a in letter else "X" for a in seq[lo:hi])
            ids = tok(piece, return_tensors="pt")["input_ids"].to(device)
            with torch.no_grad():
                lp = torch.log_softmax(net(ids).logits[0, 1:1 + hi - lo].float(), -1)[:, cols]
            parts.append(lp.cpu().numpy())
        lp = assemble(len(seq), wins, parts)
        wt = np.array([letter.get(a, -1) for a in seq])
        v = lp - lp[np.arange(len(seq)), np.maximum(wt, 0)][:, None]
        v[wt < 0] = np.nan
        llr[at:at + len(seq)] = v
        first.append(at)
        at += len(seq)
        if n % 500 == 0:
            typer.echo(f"{n + 1}/{prot.height} proteins, {time.time() - t0:.0f} s")
    llr.flush()
    prot.select("transcript", "residues").with_columns(first=pl.Series(first)).write_parquet(out / "index.parquet")
    note = dict(written=time.strftime("%Y-%m-%d %H:%M:%S %Z"), model=model, window=window, alphabet=ALPHABET,
                transcripts=prot.height, residues=total, reading="wild-type marginal: one unmasked pass per window",
                seconds=round(time.time() - t0))
    (out / "llr.json").write_text(json.dumps(note, indent=1))
    typer.echo(json.dumps(note))


if __name__ == "__main__":
    typer.run(main)
