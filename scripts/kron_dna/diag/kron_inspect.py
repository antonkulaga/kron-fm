"""What each KronLSTM head of a KronGenome checkpoint writes, erases and keeps (inspection step 2, Anton 649944167;
the KronLSTM paper, Hartl et al. 2026, arXiv:2610.26834). Inference only; one card; nothing in the model changes.

    python scripts/kron_dna/diag/kron_inspect.py gates CKPT BENCH OUT.json [--windows 16]

On the held-out benchmark windows (1 Mb of context each, as ``ablate.py``), every KronLSTM call of the core is
observed through a wrapper around the layer's ``chunk_kronlstm`` (the layer module's own name for it, swapped for
the run): its keys, values, decay ``g``, erase strength ``beta`` and write gate ``target_gate`` per token and head,
and its final memory state. Per layer, direction and head, averaged over windows:

- ``beta`` and ``write`` (the target gate): means over all tokens, over repeat tokens and over the rest (a token is
  a repeat when most of its bases are repeat-masked; the backward mixer sees the window reversed, its mask too);
- decay: per key dimension the time-mean log-decay, as a half-life in bases (ln 2 / -g, times the core's bin), the
  head's median over its key dimensions and the share of dimensions with a half-life above 32 kb (long memory);
- ``fill``: the effective rank of the final state [K, V] (exp of the entropy of its normalised singular values),
  against K: how full the head's memory is at the window's end.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

_spec = importlib.util.spec_from_file_location("ablate", Path(__file__).with_name("ablate.py"))
AB = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(AB)

LONG = 32768                                         # bases: a key dimension whose half-life exceeds this is long memory


class Observer:
    """Wraps the layer module's ``chunk_kronlstm``; a pre-hook on each KronLSTM names the call it belongs to."""

    def __init__(self, model, unit: int):
        import kron_core.vendor.fla.layers.kronlstm as KL
        self.KL, self.orig, self.unit = KL, KL.chunk_kronlstm, unit
        self.cur, self.rep_tok = None, None
        self.acc = defaultdict(lambda: defaultdict(float))
        self.hooks = []
        for name, mod in model.named_modules():
            if isinstance(mod, KL.KronLSTM):
                self.hooks.append(mod.register_forward_pre_hook(lambda m, a, k=None, n=name: self._at(n)))
        KL.chunk_kronlstm = self._wrapped

    def _at(self, name: str) -> None:
        self.cur = name

    def close(self) -> None:
        self.KL.chunk_kronlstm = self.orig
        for h in self.hooks:
            h.remove()

    def _wrapped(self, q, k, v, g, beta, initial_state=None, output_final_state=False, **kw):
        o, state = self.orig(q=q, k=k, v=v, g=g, beta=beta, initial_state=initial_state, output_final_state=True, **kw)
        with torch.no_grad():
            self._observe(g, beta, kw.get("target_gate"), state)
        return o, (state if output_final_state else None)

    def _observe(self, g, beta, c, state) -> None:
        name = self.cur
        a = self.acc[name]
        t = beta.shape[1]
        rep = self.rep_tok
        if rep is not None and rep.shape[0] == t:
            if "backward" in name:
                rep = rep.flip(0)
            rep = rep.to(beta.device)
        else:
            rep = None
        for key, x in (("beta", beta), ("write", c)):
            if x is None:
                continue
            x = x[0].float()                                   # [T, H]
            a[f"{key}_sum"] = a[f"{key}_sum"] + x.sum(0).cpu()
            a[f"{key}_n"] += t
            if rep is not None:
                a[f"{key}_rep_sum"] = a[f"{key}_rep_sum"] + x[rep].sum(0).cpu()
                a[f"{key}_rep_n"] += int(rep.sum())
                a[f"{key}_oth_sum"] = a[f"{key}_oth_sum"] + x[~rep].sum(0).cpu()
                a[f"{key}_oth_n"] += int((~rep).sum())
        gm = g[0].float().mean(0)                              # [H, K] (vector decay) or [H]
        if gm.dim() == 1:
            gm = gm.unsqueeze(-1)
        half = (math.log(2) / (-gm).clamp_min(1e-12)) * self.unit   # bases
        a["half_median_sum"] = a["half_median_sum"] + half.median(-1).values.cpu()
        a["long_share_sum"] = a["long_share_sum"] + (half > LONG).float().mean(-1).cpu()
        if state is not None:
            s = state[0].float()                               # [H, K, V]
            sv = torch.linalg.svdvals(s)
            p = sv / sv.sum(-1, keepdim=True).clamp_min(1e-12)
            erank = torch.exp(-(p * p.clamp_min(1e-12).log()).sum(-1))
            a["fill_sum"] = a["fill_sum"] + erank.cpu()
            a["k_dim"] = s.shape[1]
        a["calls"] += 1

    def table(self) -> list[dict]:
        rows = []
        for name, a in sorted(self.acc.items()):
            n = max(a["calls"], 1)
            heads = len(a["half_median_sum"]) if not isinstance(a["half_median_sum"], float) else 0
            for h in range(heads):
                r = dict(module=name, direction="backward" if "backward" in name else "forward", head=h,
                         half_life_median_bases=float(a["half_median_sum"][h] / n),
                         long_memory_share=float(a["long_share_sum"][h] / n))
                for key in ("beta", "write"):
                    if f"{key}_n" in a and a[f"{key}_n"]:
                        r[key] = float(a[f"{key}_sum"][h] / a[f"{key}_n"])
                        if a.get(f"{key}_rep_n"):
                            r[f"{key}_repeat"] = float(a[f"{key}_rep_sum"][h] / a[f"{key}_rep_n"])
                        if a.get(f"{key}_oth_n"):
                            r[f"{key}_other"] = float(a[f"{key}_oth_sum"][h] / a[f"{key}_oth_n"])
                if not isinstance(a["fill_sum"], float):
                    r["fill_rank"] = float(a["fill_sum"][h] / n)
                    r["fill_share"] = r["fill_rank"] / a["k_dim"]
                rows.append(r)
        return rows


def cmd_gates(a):
    win, gen, r = AB.windows(a.bench, a.windows), AB.Genome(), AB.Runner(a.ckpt)
    obs = Observer(r.model, r.unit)
    t0 = time.time()
    try:
        for w, row in enumerate(win.iter_rows(named=True)):
            off = int(row["bases_offset"])
            codes = gen.codes(row["chrom"], row["start"] - AB.FL, row["end"] + AB.FL)
            lo = off - AB.FL
            rp = np.zeros(len(codes), bool)
            s0, s1 = max(lo, 0), min(lo + len(codes), len(gen.repeat))
            rp[s0 - lo:s1 - lo] = gen.repeat[s0:s1] > 0
            tok = rp[:len(rp) // r.unit * r.unit].reshape(-1, r.unit).mean(1) > 0.5
            obs.rep_tok = torch.from_numpy(tok)
            r.run(torch.from_numpy(codes).to(r.dev))
            if w % 4 == 0:
                print(f"window {w + 1}/{win.height}, {time.time() - t0:.0f} s", flush=True)
    finally:
        obs.close()
    rows = obs.table()
    res = dict(ckpt=a.ckpt, step=int(r.state.get("step", -1)), windows=win.height, bin=r.unit, heads=rows)
    json.dump(res, open(a.out, "w"), indent=1)
    by_dir = defaultdict(list)
    for x in rows:
        by_dir[x["direction"]].append(x)
    for d, xs in by_dir.items():
        print(d, "heads", len(xs), "median half-life (bases)",
              round(float(np.median([x["half_life_median_bases"] for x in xs]))),
              "mean fill share", round(float(np.mean([x.get("fill_share", np.nan) for x in xs])), 3), flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gates"); g.add_argument("ckpt"); g.add_argument("bench"); g.add_argument("out")
    g.add_argument("--windows", type=int, default=16)
    a = p.parse_args()
    {"gates": cmd_gates}[a.cmd](a)


if __name__ == "__main__":
    main()
