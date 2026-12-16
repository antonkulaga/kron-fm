# /// script
# requires-python = ">=3.11"
# ///
"""Draft GlucoWatch phone manifest (anymodel.draft.json) for a KronPPG streaming age graph.

The app's AnyManifest (glucowatch core/anymodel) has no input kind for a raw PPG waveform yet, no stateful streaming
and no values output for a recorded signal, so this is a proposal, named .draft so the app's catalogue does not read
it. usage: anymodel_draft.py STREAM_JSON GRAPH_PATH OUT [--int8 GRAPH] [--caveat TEXT] [--final]
"""
import json
import sys
from pathlib import Path

meta = json.loads(Path(sys.argv[1]).read_text())
graph, out = sys.argv[2], Path(sys.argv[3])
int8 = sys.argv[sys.argv.index("--int8") + 1] if "--int8" in sys.argv else None
caveat = sys.argv[sys.argv.index("--caveat") + 1] if "--caveat" in sys.argv else None
if caveat and len(caveat) > 800:
    raise SystemExit(f"caveat is {len(caveat)} characters; the app shows at most 800")
final = "--final" in sys.argv  # GlucoWatch reads input kind ppg from v0.1.41: write anymodel.json, no draft note
state = [n for n in meta["inputs"] if n not in ("samples", "valid")]
draft = {
    **({} if final else {"draft": "proposal: needs app support for input kind 'ppg', stateful streaming and a values output for a recording"}),
    "file": graph,
    **({"file_int8": int8} if int8 else {}),
    "task": "ppg-age",
    **({"caveat": caveat} if caveat else {}),
    "licence": "AGPL-3.0",
    "input": {
        "kind": "ppg",
        "source": "watch green PPG, Samsung Health Sensor SDK (Galaxy Watch); raw counts as the SDK gives them",
        "invert": True,
        "tensor": "samples",
        "valid_tensor": "valid",
        "rate_hz": int(meta["sample_rate"]),
        "chunk_samples": int(meta["chunk_samples"]),
        "patch_samples": int(meta["patch"]),
        "window_seconds": 30,
        "min_seconds": 30,
        "max_seconds": 600,
        "recipe": meta.get("app", {}).get("recipe", meta.get("preprocessing")),
    },
    "state": {
        "inputs": state,
        "outputs": [n + "_next" for n in state],
        "shapes": meta["state_shapes"],
        "start": "zeros",
        "reset_each_window": [n for n in state if not n.startswith("pool_")],
        "carry_across_windows": [n for n in state if n.startswith("pool_")],
    },
    "window_quality": {"metric": "periodicity", "min": 0.35, "max_abs_scaled": 20,
                       "refused_window": "skipped entirely, changes no state"},
    "output": {
        "kind": "values",
        "tensor": "age",
        "read": "after the last chunk of the last accepted window",
        "values": [{"name": "ppg_age", "unit": "years", "low": 0, "high": 100}],
    },
    "fixtures": "fixtures/*/fixture.json: raw input, gate verdicts and expected pool_count and age after each window",
}
out.write_text(json.dumps(draft, indent=2) + "\n")
print("wrote", out)
