# GlucoPhone wrist-age release (GlucoseDao/kron-ppg-wrist-age)

How the published model was made, run from the repository root after `kron-ppg pretrain` (encoder) and
`kron-ppg wrist-age` (per-person embeddings of each age set):

1. `python scripts/kron_ppg_release/combine_head.py rel-head-c1p-wrist <encoder checkpoint> rel-wrist-c1p`
   fits the ridge age head on the named runs' people and writes `head.pt` and `metrics.json`.
2. `kron-ppg wrist-age-export data/output/runs/kron-ppg/rel-head-c1p-wrist` writes `onnx/stream.onnx`,
   `stream.int8.onnx` and `stream.json` (with the app recipe and its checks).
3. `python scripts/kron_ppg_release/fixtures.py <run>/onnx <run>/fixtures` writes the parity fixtures
   (a synthetic stream and a GalaxyPPG stretch, each accepted, refused, accepted, with clear margins from the gate).
4. `python scripts/kron_ppg_release/dump_weights.py <run> <dump>` writes the weights as arrays and `config.json`.
5. `uv run --script scripts/kron_ppg_release/publish.py <run> <dump> <heads.json> GlucoseDao/kron-ppg-wrist-age
   --public --license agpl-3.0` assembles the card and files and uploads them (`--dry-run` to only assemble).

`heads.json` holds the head comparison on two held-out cohorts (results only; their data are under research-only
terms and never leave the cluster).

`anymodel_draft.py STREAM_JSON GRAPH OUT [--int8 GRAPH] [--caveat TEXT] [--final]` writes GlucoWatch's phone
manifest (input kind `ppg`, stateful streaming, a values output, a caveat the app shows as given). GlucoWatch reads it
from v0.1.41; with `--final` it has no draft note and is published as `anymodel.json` next to both graphs. `GlucoseDao/kron-ppg-age` got its fixtures the same way (`fixtures.py` on its `onnx/stream.onnx`, with
the int8 entries dropped since it has no int8 graph).
