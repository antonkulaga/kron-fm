"""Inspect a KronPPG encoder's KronLSTM heads with the KronLSTM paper's methods (arXiv 2610.26834), no training.

usage: kron_ppg_inspect_heads.py OUT CHECKPOINT [CHECKPOINT...] --data FOLDER [FOLDER...]
       [--windows 1024] [--trace 64] [--ranks 16 32] [--random 3] [--device cuda]

For every checkpoint, on the same held-out windows (the pretraining's subject-level val split, which is a hash of
each subject's id and so the same for every checkpoint; ``--windows`` split evenly over the sources):

1. ``spectra.tsv``: per layer and head, how many directions hold 99 % of the squared weight of its query, key,
   value and output projections, and the effective rank (exp of the entropy of the squared singular values).
2. ``memory.tsv``: per layer and head, the decay's timescale on real PPG (the median and slow 90th percentile of
   -1/g, in seconds), and what becomes of one association k0 v0^T written at a step: how much of it is left 1 s,
   6 s and 24 s later under decay alone and under the full recurrence (decay plus the erase that later writes
   make). Where the full value falls far below the decay-only value, later writes overwrite it; where both fall,
   it is forgotten by decay. The recurrence is the vendored naive reference's (``ops/kronlstm/naive.py``), run in
   float64 on the gates the trained layer produced.
3. ``ablation.tsv``: the held-out next-patch loss (mean L1 in scaled units, lower is better) with each layer's
   mixer muted, each head muted, and each head's weakest r output directions removed against r random ones
   (``--random`` draws, mean and spread). A head whose muting costs nothing is retained but unused.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch

import kron_core.vendor.fla.layers.kronlstm as kl
from kron_ppg.data import Pool, WindowSet
from kron_ppg.model import patchify
from kron_ppg.train import load_encoder

p = argparse.ArgumentParser()
p.add_argument("out", type=Path)
p.add_argument("checkpoints", nargs="+", type=Path)
p.add_argument("--data", nargs="+", type=Path, required=True)
p.add_argument("--windows", type=int, default=1024)
p.add_argument("--batch", type=int, default=128)
p.add_argument("--trace", type=int, default=64)
p.add_argument("--ranks", nargs="+", type=int, default=[16, 32])
p.add_argument("--random", type=int, default=3)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--device", default="cuda")
a = p.parse_args()
a.out.mkdir(parents=True, exist_ok=True)
dev = torch.device(a.device)
torch.backends.cuda.matmul.allow_tf32 = False


def log(*x):
    print(time.strftime("%H:%M:%S"), *x, flush=True)


# ---- the held-out windows --------------------------------------------------------------------------------------
pool = Pool.load(a.data)
val = pool.split()["val"]
rng = np.random.default_rng(a.seed)
by_source = {}
for j in val:
    by_source.setdefault(pool.subject[j].split("/")[0], []).append(j)
cap = a.windows // len(by_source)                       # the same share per source where it has the windows
pick = np.sort(np.concatenate([rng.choice(v, size=min(cap, len(v)), replace=False) for v in by_source.values()]))
ws = WindowSet(pool, pick)
X = torch.stack([ws[i][0] for i in range(len(ws))])
source = [pool.subject[j].split("/")[0] for j in pick]
log(f"{len(pick)} val windows of {len(val):,}; by source:", dict(zip(*np.unique(source, return_counts=True))))


def loss_of(model) -> float:
    total, n = 0.0, 0
    with torch.no_grad():
        for s in range(0, len(X), a.batch):
            x = X[s:s + a.batch].to(dev)
            patches, ok = patchify(x, model.config.patch)
            loss = model.next_patch_loss(model.encode(patches, ok), patches, ok)
            total += float(loss) * len(x)
            n += len(x)
    return total / n


# ---- capture each mixer's kernel inputs --------------------------------------------------------------------------
captured: dict[int, dict[str, torch.Tensor]] = {}
current = {"layer": None}


def recorder(fn):
    def wrapped(*args, **kw):
        if current["layer"] is not None:
            captured[current["layer"]] = {n: kw[n].detach().double().cpu() for n in ("q", "k", "v", "g", "beta")}
            captured[current["layer"]]["c"] = kw["target_gate"].detach().double().cpu()
        return fn(*args, **kw)
    return wrapped


kl.chunk_kronlstm = recorder(kl.chunk_kronlstm)
kl.fused_recurrent_kronlstm = recorder(kl.fused_recurrent_kronlstm)


def spectrum(w: torch.Tensor) -> tuple[int, float]:
    s2 = torch.linalg.svdvals(w.double()) ** 2
    e = s2 / s2.sum()
    n99 = int(torch.searchsorted(torch.cumsum(e, 0), torch.tensor(0.99, dtype=e.dtype))) + 1
    ent = -(e.clamp_min(1e-300) * e.clamp_min(1e-300).log()).sum()
    return n99, float(ent.exp())


def retention(cap: dict[str, torch.Tensor], starts: list[int], horizons: list[int]) -> dict[str, np.ndarray]:
    """What is left of k0 v0^T written at each start, per head, under decay alone and under the full recurrence.

    The recurrence is linear in the state: S' = D S - beta* (k^T D S v) k v^T + (new write). So one written
    association M evolves on its own as M <- D M - beta* (k^T D M v) k v^T, and k0^T M v0 is how much of it a
    read with the same key still finds (1 at the write). v is unit norm here (normalize_v), so beta* = beta.
    """
    k, v, g, beta = cap["k"], cap["v"], cap["g"], cap["beta"]   # (B, T, H, D); beta (B, T, H)
    B, T, H, K = k.shape
    full = {h: [] for h in horizons}
    decay = {h: [] for h in horizons}
    for t0 in starts:
        k0, v0 = k[:, t0], v[:, t0]                                 # (B, H, K)
        M = k0.unsqueeze(-1) * v0.unsqueeze(-2)                       # (B, H, K, V)
        dk = k0 ** 2                                                  # decay-only: sum_k k0_k^2 prod D_k
        for t in range(t0 + 1, min(T, t0 + max(horizons) + 1)):
            D = g[:, t].exp()                                         # (B, H, K)
            M = M * D.unsqueeze(-1)
            dk = dk * D
            y = torch.einsum("bhk,bhkv,bhv->bh", k[:, t], M, v[:, t])
            M = M - (beta[:, t] * y)[..., None, None] * k[:, t].unsqueeze(-1) * v[:, t].unsqueeze(-2)
            if t - t0 in full:
                full[t - t0].append(torch.einsum("bhk,bhkv,bhv->bh", k0, M, v0))
                decay[t - t0].append(dk.sum(-1))
    return {f"{kind}_{h}": torch.cat(d[h]).median(0).values.numpy() for kind, d in (("full", full), ("decay", decay))
            for h in horizons if d[h]}


spectra_rows, memory_rows, ablation_rows = [], [], []
for ckpt in a.checkpoints:
    name = ckpt.parent.name
    model = load_encoder(ckpt, dev).eval()
    c = model.config
    head_dim = c.d_model // c.n_heads
    sec = c.patch / c.sample_rate
    log(f"{name}: {c.n_layers} layers x {c.n_heads} heads x {head_dim}, {sec:.2f} s per step")

    # 1. spectra
    for li, blk in enumerate(model.blocks):
        m = blk.mixer
        W, O = m.qkv_proj.weight.detach().cpu(), m.o_proj.weight.detach().cpu()
        kd = m.key_dim
        for h in range(c.n_heads):
            sl = slice(h * head_dim, (h + 1) * head_dim)
            row = {"model": name, "layer": li, "head": h, "width": head_dim}
            for proj, w in (("query", W[:kd][sl]), ("key", W[kd:2 * kd][sl]), ("value", W[2 * kd:][sl]),
                            ("output", O[:, sl])):
                row[f"{proj}_n99"], row[f"{proj}_eff_rank"] = spectrum(w)
            spectra_rows.append(row)

    # 2. memory on real PPG: windows whose every patch is valid, so the kernel sees them unpacked
    patches, ok = patchify(X.to(dev), c.patch)
    whole = ok.all(1).nonzero().squeeze(1).cpu().numpy()
    whole = torch.as_tensor(np.sort(np.random.default_rng(a.seed).permutation(whole)[:a.trace]), device=dev)
    hooks = [blk.mixer.register_forward_pre_hook(lambda mod, args, li=li: current.__setitem__("layer", li))
             for li, blk in enumerate(model.blocks)]
    with torch.no_grad():
        model.encode(patches[whole], ok[whole])
    for hk in hooks:
        hk.remove()
    current["layer"] = None
    steps = patches.shape[1]
    horizons = [round(s / sec) for s in (1, 6, 24)]
    starts = [5, 20, 35] if steps > 35 + max(horizons) else [5]
    for li in range(c.n_layers):
        cap = captured[li]
        tau = (-1.0 / cap["g"].clamp(max=-1e-12)) * sec              # seconds, per (B, T, H, K)
        kept = retention(cap, starts, horizons)
        for h in range(c.n_heads):
            t = tau[:, :, h].flatten()
            row = {"model": name, "layer": li, "head": h, "windows": int(len(whole)),
                   "tau_median_s": float(t.median()), "tau_p90_s": float(t.quantile(0.9)),
                   "erase_gate_mean": float(cap["beta"][:, :, h].mean()),
                   "write_gate_mean": float(cap["c"][:, :, h].mean())}
            for hz, s in zip(horizons, (1, 6, 24)):
                if f"full_{hz}" in kept:
                    row[f"kept_decay_{s}s"] = float(kept[f"decay_{hz}"][h])
                    row[f"kept_full_{s}s"] = float(kept[f"full_{hz}"][h])
            memory_rows.append(row)
    captured.clear()
    log(f"{name}: spectra and memory done")

    # 3. ablation
    base = loss_of(model)
    base2 = loss_of(model)
    ablation_rows.append({"model": name, "layer": -1, "head": -1, "what": "none", "r": 0, "loss": base,
                          "delta": 0.0, "spread": abs(base2 - base)})
    gen = torch.Generator().manual_seed(a.seed)
    for li, blk in enumerate(model.blocks):
        O = blk.mixer.o_proj.weight
        keep = O.detach().clone()
        with torch.no_grad():
            O.zero_()
        loss = loss_of(model)
        ablation_rows.append({"model": name, "layer": li, "head": -1, "what": "layer muted", "r": head_dim,
                              "loss": loss, "delta": loss - base, "spread": 0.0})
        with torch.no_grad():
            O.copy_(keep)
        for h in range(c.n_heads):
            sl = slice(h * head_dim, (h + 1) * head_dim)
            Wh = keep[:, sl].double()
            with torch.no_grad():
                O[:, sl] = 0
            loss = loss_of(model)
            ablation_rows.append({"model": name, "layer": li, "head": h, "what": "head muted", "r": head_dim,
                                  "loss": loss, "delta": loss - base, "spread": 0.0})
            _, _, Vt = torch.linalg.svd(Wh, full_matrices=False)    # Vt rows: input directions, strongest first
            for r in a.ranks:
                weak = Vt[-r:].T                                       # (D, r)
                with torch.no_grad():
                    O[:, sl] = (Wh - Wh @ weak @ weak.T).to(O.dtype)
                lw = loss_of(model)
                rand = []
                for _ in range(a.random):
                    Q, _ = torch.linalg.qr(torch.randn(head_dim, r, generator=gen, dtype=torch.float64))
                    Q = Q.to(Wh.device)
                    with torch.no_grad():
                        O[:, sl] = (Wh - Wh @ Q @ Q.T).to(O.dtype)
                    rand.append(loss_of(model))
                ablation_rows.append({"model": name, "layer": li, "head": h, "what": "weakest removed", "r": r,
                                      "loss": lw, "delta": lw - base, "spread": 0.0})
                ablation_rows.append({"model": name, "layer": li, "head": h, "what": "random removed", "r": r,
                                      "loss": float(np.mean(rand)), "delta": float(np.mean(rand)) - base,
                                      "spread": float(np.std(rand))})
            with torch.no_grad():
                O.copy_(keep)
        log(f"{name}: layer {li} ablated")
    del model
    torch.cuda.empty_cache()

for fname, rows in (("spectra", spectra_rows), ("memory", memory_rows), ("ablation", ablation_rows)):
    pl.DataFrame(rows).write_csv(a.out / f"{fname}.tsv", separator="\t", float_precision=5)
log("wrote", a.out)
