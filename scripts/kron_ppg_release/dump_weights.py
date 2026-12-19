"""Encoder and release head as plain arrays (weights.npz) plus config.json, for the safetensors file the Hub gets.
usage (kron-fm venv): dump_weights.py HEAD_RUN OUT"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

from kron_ppg.train import load_encoder

run, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
head = torch.load(run / "head.pt", map_location="cpu", weights_only=True)
encoder = load_encoder(head["encoder"], "cpu")
arrays = {f"encoder.{k}": v.detach().float().numpy() for k, v in encoder.state_dict().items()}
arrays["age_head.weight"] = head["weight"].numpy().astype(np.float32)
arrays["age_head.bias"] = np.array([head["bias"]], dtype=np.float32)
np.savez(out / "weights.npz", **arrays)
meta = json.loads((run / "metrics.json").read_text())
stream = json.loads((run / "onnx" / "stream.json").read_text())
config = {"encoder": encoder.config.to_dict(), "parameters": int(sum(p.numel() for p in encoder.parameters())),
          "age_head": {"kind": "ridge on the mean window embedding", "alpha": meta.get("alpha"),
                       "people": meta.get("people"), "sources": meta.get("sources")},
          "app": stream.get("app", {})}
(out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
print(len(arrays), "arrays;", config["parameters"], "encoder parameters")
