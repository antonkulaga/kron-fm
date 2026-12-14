# /// script
# requires-python = ">=3.11"
# dependencies = ["huggingface_hub>=0.26", "safetensors>=0.4", "numpy"]
# ///
"""Assemble and upload the GlucoPhone wrist-age model to the Hugging Face Hub.

usage: uv run --script publish.py HEAD_RUN DUMP HEADS_JSON REPO [--public --license ID] [--dry-run]
HEAD_RUN holds onnx/ and fixtures/; DUMP holds weights.npz and config.json (dump_weights.py); HEADS_JSON is
heads_x-c1p.json (results only: the restricted test sets' numbers, never their data).
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from safetensors.numpy import save_file

p = argparse.ArgumentParser()
p.add_argument("head_run", type=Path)
p.add_argument("dump", type=Path)
p.add_argument("heads", type=Path)
p.add_argument("repo")
p.add_argument("--public", action="store_true")
p.add_argument("--license", default=None, help="an SPDX id; none marks it pending")
p.add_argument("--dry-run", action="store_true")
p.add_argument("--out", type=Path, default=None)
a = p.parse_args()
if a.public and not a.license:
    raise SystemExit("a public release needs --license")

out = a.out or a.dump / "hub"
if out.exists():
    shutil.rmtree(out)
out.mkdir(parents=True)
for name in ("stream.onnx", "stream.int8.onnx", "stream.json"):
    shutil.copy(a.head_run / "onnx" / name, out / name)
shutil.copytree(a.head_run / "fixtures", out / "fixtures")
z = np.load(a.dump / "weights.npz")
save_file({k: np.ascontiguousarray(z[k]) for k in z.files}, str(out / "model.safetensors"))
shutil.copy(a.dump / "config.json", out / "config.json")
config = json.loads((a.dump / "config.json").read_text())
stream = json.loads((out / "stream.json").read_text())
heads = json.loads(a.heads.read_text())
app = stream["app"]
syn = json.loads((out / "fixtures" / "synthetic" / "fixture.json").read_text())
gal = json.loads((out / "fixtures" / "galaxyppg" / "fixture.json").read_text())

NAMES = {"wrist": "permissive wrist sets - **released**", "wrist_vitaldb": "+ VitalDB (finger)",
         "wrist_finger": "+ VitalDB + BIDMC (finger)"}
rows = []
for k, label in NAMES.items():
    h = heads[k]
    au = next(v for t, v in h.items() if "aurora" in t)
    dr = next(v for t, v in h.items() if "dreamt" in t)
    rows.append(f"| {label} | {h['train_people']:,} | {au['mae']} | {au['median']} | {au['mean_error']:+} | {au['r']} "
                f"| {dr['mae']} | {dr['median']} | {dr['mean_error']:+} | {dr['r']} |")
src = config["age_head"]["sources"] or {}
src_rows = "\n".join(f"| {s} | {v['people']} | {v['age_min']:.0f}-{v['age_max']:.0f} |" for s, v in sorted(src.items()))


def fx(f):
    return "\n".join(f"| {w['index']} | {'accepted' if w['accepted'] else 'refused (' + w['reason'] + ')'} | "
                     f"{w['periodicity']} | {w['fp32']['pool_count']:.0f} | {w['fp32']['age']:.3f} | "
                     f"{w['int8']['age']:.3f} |" for w in f["windows"])


lic = a.license or "other"
rel_au = heads["wrist"][next(t for t in heads["wrist"] if "aurora" in t)]
bias = (f"reads people about {-rel_au['mean_error']:.0f} years too young on average" if rel_au["mean_error"] <= -1
        else f"reads people about {rel_au['mean_error']:.0f} years too old on average" if rel_au["mean_error"] >= 1
        else "has little average offset there")
card = f"""---
license: {lic}
library_name: onnx
tags: [ppg, photoplethysmography, wearable, galaxy-watch, biological-age, onnx, streaming]
pipeline_tag: tabular-regression
---

# KronPPG wrist age (GlucoPhone)

A small streaming model that reads a smartwatch's green PPG and estimates the wearer's age. It runs on the
phone: one ONNX graph takes 5 s chunks of signal and keeps its state between them.

**The age it gives is rough.** On a wide-age cohort it is off by {rel_au['mae']} years on average (always guessing
the median age is off by {rel_au['median']}) and {bias} (table below). It ranks people by age much better than it
places them: its estimates correlate with age at r = {rel_au['r']}, and once its average offset is removed the error
falls to {rel_au['mae_offset_removed']} years. Calibrating it on a few dozen Galaxy
Watch wearers of known age is what makes the number usable. It is not a medical device and says nothing about
health.

{"**Licence: pending.** The owner has not yet chosen the weights' licence; do not reuse them until it is set." if not a.license else ""}

## Files

| File | What |
|---|---|
| `stream.onnx` | the encoder and age head as one streaming graph, float32 ({stream.get('bytes', 0) / 1e6:.1f} MB) |
| `stream.int8.onnx` | int8 projections, with the age head, input embedding and recurrent gates kept float32 ({app['int8']['bytes'] / 1e6:.1f} MB); age within {app['int8']['age_vs_fp32_years']:.2f} y of float32 on the export check |
| `stream.json` | inputs, outputs, state shapes and the app recipe |
| `model.safetensors`, `config.json` | the same weights for PyTorch (kron-fm's `kron_ppg`) |
| `fixtures/` | parity fixtures: raw input, gate verdicts and expected outputs after each window |

## The app recipe

{app['recipe']}.

- The graph's inputs are `samples` (1, {stream['chunk_samples']}), `valid` (1, {stream['chunk_patches']}), `pool_sum`, `pool_count` and one
  `recurrent_state_i` / `conv_state_i` per layer (shapes in `stream.json`). Each output `X_next` is fed back as `X`.
- At the start of every accepted 30 s window, zero every `recurrent_state_i` and `conv_state_i`; keep `pool_sum`
  and `pool_count`. A refused window is skipped entirely and changes nothing.
- A median chunk takes {app['chunk_ms_median']:.1f} ms on one CPU thread ({app['int8']['chunk_ms_median']:.1f} ms int8), about
  {app['cpu_seconds_per_hour_of_signal']:.1f} s of CPU per hour of signal.

## Parity fixtures

Each fixture is a raw stream with an accepted, a refused and an accepted 30 s window. `fixture.json` gives the gate's
verdict, the scaled samples' first values and hash, and the pool count and age after each window from both graphs,
with tolerances.

Synthetic (`kron_ppg.parity.synthetic_raw()`, seed 7):

| Window | Gate | Periodicity | Pool count | Age fp32 | Age int8 |
|---|---|---|---|---|---|
{fx(syn)}

GalaxyPPG participant {gal['source']['participant']}, Galaxy Watch5 green PPG at 25 Hz (CC BY 4.0), from {gal['source'].get('offset_s_cut', 0) + gal['source']['offset_s_in_source']:.0f} s:

| Window | Gate | Periodicity | Pool count | Age fp32 | Age int8 |
|---|---|---|---|---|---|
{fx(gal)}

## Training

- **Encoder** ({config['parameters']:,} parameters; KronLSTM, {config['encoder']['n_layers']} layers, width {config['encoder']['d_model']}, 25 Hz, 5-sample patches): self-supervised
  next-patch prediction with a participant contrast, 160,000 steps, on openly licensed PPG only: VitalDB, GalaxyPPG,
  Galaxy Watch Active 2, PPG-DaLiA, UTSA-PPG and WF-PPG.
- **Age head**: ridge regression on each person's mean window embedding, from the people below.

| Source | People | Ages |
|---|---|---|
{src_rows}

## Evaluation

Mean absolute error in years (lower is better) on two cohorts the heads never saw, against always guessing the
cohort's median age. Mean error below zero means the head reads people too young. The cohorts' data are under
research-only terms and are not distributed; only these numbers are.

| Head trained on | People | Wide-age cohort MAE | Median guess | Mean error | r | Wristband cohort MAE | Median guess | Mean error | r |
|---|---|---|---|---|---|---|---|---|---|
{chr(10).join(rows)}

The wide-age cohort is a finger-PPG cuffless blood-pressure set; the wristband cohort is a sleep study on a
different wristband. Neither is a Galaxy Watch.

## Limits

- The wrist training sets span ages 20-55, so the head knows little of older wrists and reads them young.
- Every number above is from devices other than the Galaxy Watch it is meant for; a device's own scale needs its
  own calibration.
- One person's estimate moves with signal quality and the number of accepted windows; average many.

## Data credits

VitalDB (Lee et al. 2022, Sci Data 9:279; CC BY 4.0) · GalaxyPPG (Zenodo 14635823; CC BY 4.0) · Galaxy Watch
Active 2 free-living (Baigutanova et al. 2025, Sci Data; CC BY 4.0) · PPG-DaLiA (Reiss et al. 2019, Sensors 19:3079;
CC BY 4.0) · UTSA-PPG (Xu et al. 2025, IEEE ICHI; MIT) · WF-PPG (2025, Sci Data, figshare 27011998; CC BY 4.0) ·
BIDMC (Pimentel et al. 2016, IEEE TBME 64:1914; ODC-By 1.0).

Code: https://github.com/antonkulaga/kron-fm (`kron_ppg`).
"""
(out / "README.md").write_text(card)
print(f"assembled {out}: {sorted(x.name for x in out.iterdir())}")
if a.dry_run:
    raise SystemExit(0)
from huggingface_hub import HfApi

api = HfApi()
api.create_repo(a.repo, repo_type="model", private=not a.public, exist_ok=True)
info = api.upload_folder(repo_id=a.repo, folder_path=str(out), commit_message="GlucoPhone wrist-age model")
print("uploaded", a.repo, "revision", info.oid)
