"""Fit one ridge age head on several wrist-age runs' people and write it as a run folder that
`kron-ppg wrist-age-export` reads (head.pt, metrics.json). usage: combine_head.py OUT ENCODER RUN[+RUN...]"""
import json, sys
from pathlib import Path
import numpy as np, torch
from kron_ppg.wrist_age import People, fit_ridge, linear_head
R = Path("data/output/runs/kron-ppg")
out, encoder, runs = R / sys.argv[1], sys.argv[2], sys.argv[3].split("+")
ps = [People.load(R / r / "people.npz") for r in runs]
x, y = np.concatenate([p.x for p in ps]), np.concatenate([p.age for p in ps])
src = np.concatenate([p.source for p in ps])
m = fit_ridge(x, y)
w, b = linear_head(m)
out.mkdir(parents=True, exist_ok=True)
torch.save({"encoder": encoder, "weight": torch.tensor(w, dtype=torch.float32), "bias": b, "alpha": m.alpha},
           out / "head.pt")
meta = {"encoder": encoder, "runs": runs, "people": int(len(y)), "alpha": float(m.alpha), "lowpass_hz": None,
        "sources": {s: {"people": int((src == s).sum()), "age_min": float(y[src == s].min()),
                        "age_max": float(y[src == s].max())} for s in np.unique(src)}}
(out / "metrics.json").write_text(json.dumps(meta, indent=2) + "\n")
print(json.dumps(meta, indent=1))
