"""(10 Dec, Anton 648873375: radically improve splicing; builder + Astra 648879693 / 648879764) frozen-trunk splice-head test.
Everything frozen, the decoder included; only a fresh splice head trains (--init-fresh xheads.splice --train-only xheads.splice).
  ARM=C: the run's own splice head kind, fresh (control)
  ARM=S: --xhead-tower splice=short (one residual block, 9 bases)
  ARM=L: --xhead-tower splice=long (16 blocks, 5,000 bases a side, width 64)
All arms: same seed, windows and steps, --rc kept, --mask-prob 0 (clean input). Trunk: frame + protein 210k (has a manifest;
D 328k has none, and its splice AP is within .02 of D's). Other heads, pairs, codon and contact losses are left out.
  ARM=UL|US|UC: a fresh siteuse head (long / short tower / plain) on the site-usage store, only it trains
usage: mkargs.py RUN_DIR CKPT STEPS ARM"""
import re, shlex, sys
from kron_core.paths import interim_dir   # $KRON_FM_DATA
run, ckpt, steps, arm = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
a = shlex.split([l for l in open(f"{run}/manifest.txt") if l.startswith("args: ")][-1][len("args: "):])
KEEP = ("genes", "frame", "splice")   # genes + frame kept frozen: the genome file assigns them species stores; only splice trains
drop = {"--init", "--start-step", "--stop-step", "--curriculum", "--steps", "--tokens-per-step", "--eval-window", "--mask-prob",
        "--xhead-rebuilt", "--xhead-cycle", "--split-cards", "--cards", "--init-fresh", "--train-only", "--xhead-tower"}
drop_pref = ("--cf-", "--codon", "--contact")
out, i = [], 0
def val(i): return a[i + 1] if i + 1 < len(a) and not a[i + 1].startswith("--") else None
while i < len(a):
    f, v = a[i], val(i); step = 2 if v is not None else 1
    if f in drop or f.startswith(drop_pref):
        i += step; continue
    if f in ("--xhead", "--xhead-species", "--xhead-f1", "--xhead-softmax"):
        if re.split(r"[=:]", v, 1)[0] in KEEP:
            out += [f, v]
        i += step; continue
    out += [f] + ([v] if v is not None else []); i += step
species = {re.split(r"[=:]", out[j + 1])[1] for j in range(len(out) - 1) if out[j] == "--xhead-species"}
keep, j = [], 0
while j < len(out):
    if out[j] == "--xhead-genome-split" and out[j + 1].split("=", 1)[0] not in species:
        j += 2; continue
    keep.append(out[j]); j += 1
H = "xheads.siteuse" if arm.startswith("U") else "xheads.splice"
if arm.startswith("U"):   # (10 Dec, builder 0e4aded) site usage at 1 bp with known-zero look-alikes, a new head on the same trunk
    keep += ["--xhead", "siteuse:" + str(interim_dir("tracks", "hg38", "splice-site-usage-gtex-v1-bin1"))]
# (10 Dec, round 2, builder 322e21a) F / T / TT start from the trunk's own trained splice head (no --init-fresh):
#   F: the head fine-tuned alone; T: + long tower on top (splice=long+), head and tower train; TT: tower only (head frozen)
R2 = {"F": ("xheads.splice", None), "T": ("xheads.splice", "splice=long+"), "TT": ("xheads.splice.top", "splice=long+")}
fresh = [] if arm in R2 else ["--init-fresh", H]
if arm in R2:
    H = R2[arm][0]
keep += ["--init", ckpt] + fresh + ["--train-only", H, "--mask-prob", "0",
         "--curriculum", f"131072:{steps}", "--steps", str(steps), "--tokens-per-step", "131072", "--stop-step", str(steps),
         "--eval-window", "131072"]
tower = {"C": None, "S": "splice=short", "L": "splice=long", "UL": "siteuse=long", "US": "siteuse=short", "UC": None,
         "F": None, "T": "splice=long+", "TT": "splice=long+"}[arm]
if tower:
    keep += ["--xhead-tower", tower]
print(shlex.join(keep))
