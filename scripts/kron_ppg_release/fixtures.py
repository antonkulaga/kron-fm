"""Parity fixtures for a release graph: a synthetic watch stream and a GalaxyPPG Galaxy Watch5 stretch, each
accepted-refused-accepted. usage: fixtures.py ONNX_DIR OUT [REVISION]"""
import json, sys
import numpy as np
from pathlib import Path
from kron_ppg.parity import build, find_pattern, galaxyppg_recording, recipe_windows, synthetic_raw
from kron_ppg.readers import read_galaxyppg
onnx_dir, out = Path(sys.argv[1]), Path(sys.argv[2])
rev = next((a for a in sys.argv[3:] if not a.startswith("--")), None)
integer = "--integer" in sys.argv  # whole-count raw input, as a watch store keeps it
suffix = "_int" if integer else ""
r = build(onnx_dir, synthetic_raw(), 25.0, out / f"synthetic{suffix}",
          {"kind": "synthetic", "function": "kron_ppg.parity.synthetic_raw()", "seed": 7, "seconds": 90}, rev, integer=integer)
print("synthetic", [(w["accepted"], w["fp32"]["pool_count"], round(w["fp32"]["age"] or 0, 3)) for w in r["windows"]])
folder = Path("data/input/ppg/galaxyppg")
subjects = [s["subject"] for s in read_galaxyppg(folder).subjects]
for subject in sorted(subjects):
    try:
        raw, fs = galaxyppg_recording(folder, subject)
    except KeyError:
        continue
    ws = recipe_windows(np.rint(raw) if integer else raw, fs)
    # clear margins from the gate's 0.35, so a tiny numeric difference in an app cannot flip a verdict
    start = next((i for i in range(len(ws) - 2) if ws[i]["accepted"] and ws[i]["periodicity"] > 0.5
                  and not ws[i + 1]["accepted"] and ws[i + 1]["reason"] == "aperiodic" and ws[i + 1]["periodicity"] < 0.25
                  and ws[i + 2]["accepted"] and ws[i + 2]["periodicity"] > 0.5), None)
    if start is None:
        continue
    raw = raw[int(round(ws[start]["start_s"] * fs)):]
    try:
        r = build(onnx_dir, raw, fs, out / f"galaxyppg{suffix}",
                  {"kind": "public recording", "dataset": "GalaxyPPG (Zenodo record 14635823, CC BY 4.0)",
                   "file": f"Dataset/{subject}/GalaxyWatch/PPG.csv", "column": "ppg", "participant": subject,
                   "url": "https://zenodo.org/records/14635823", "offset_s_cut": ws[start]["start_s"]}, rev, integer=integer)
    except ValueError as e:
        print(subject, e); continue
    print("galaxyppg", subject, [(w["accepted"], w["reason"], w["fp32"]["pool_count"], round(w["fp32"]["age"] or 0, 3)) for w in r["windows"]])
    break
