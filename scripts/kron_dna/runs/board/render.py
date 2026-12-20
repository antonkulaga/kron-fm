"""(3 Dec, Anton: "a genomic benchmarks topic to keep benchmark tables updated, with a datetime column for each
measurement") render results.tsv + genes.tsv as the standing post of #kron-fm>genomic benchmarks."""
import csv, re, sys, datetime, os
from kron_core.paths import runs_dir
B = os.path.dirname(os.path.abspath(__file__))
rows = list(csv.DictReader(open(f"{B}/results.tsv"), delimiter="\t"))
genes = {r["label"]: r for r in csv.DictReader(open(f"{B}/genes.tsv"), delimiter="\t")}
genes6 = {r["label"]: r for r in csv.DictReader(open(f"{B}/genes6.tsv"), delimiter="\t")}
NAME = {"D": "D", "A": "A", "A3": "A3", "F": "F", "tiers": "old-data control: 64bp 9x8h 4n-2m-2s",
        "jepa": "64bp 9x8h 4n-2m-2s + JEPA, old data", "old64": "64bp 10x6h all normal, old data",
        "spectrum": "32bp 10x6h, 6 spread 1kb-1Mb, old data", "side": "32bp 10x6h + KronLSTM 8bp, old data",
        "kpall4": "32bp 10x6h + KronLSTM 2/4/8/16bp, old data", "old32": "32bp 10x6h all normal, old data (paused)",
        "tiers14": "64bp 9x8h 4n-2m-2s", "frame14": "64bp 9x8h 4n-2m-2s + frame", "framep14": "64bp 9x8h 4n-2m-2s + frame + protein", "scratch96": "from scratch: 64bp 9x8h, 96 per head, depth-graded", "scratch32f": "from scratch: 32bp no decoder, 9x8h, 96 per head", "scratch128": "64bp, 6 Dec (from scratch: 9x8h, 128/head)", "scratch128f": "32bp, 6 Dec (from scratch: fused, 9x8h, 128/head)",  "scratch32h50": "32bp, 8 Dec (from scratch: fused, 128/head, human 50% early, pair loss; reporter + mm39 from 10k)",  "scratch64full": "64bp full, 11 Dec (from scratch: the 32bp full setup with a 64-bp core)", "scratch32full": "32bp full, 10 Dec (from scratch: U-Net decoder, all tracks at 32 bp but histone + bench9, reporter v2, mm39)", "scratch8bp": "8bp, 8 Dec (from scratch: 8-bp core, 524 kb windows; 8-bp tracks + reporter from 10k)", "jepa14": "64bp 9x8h 4n-2m-2s + JEPA", "spectrum14": "32bp 10x6h, 6 spread 1kb-1Mb",
        "old6414": "64bp 10x6h all normal", "side14": "32bp 10x6h + KronLSTM 8bp", "kpall414": "32bp 10x6h + KronLSTM 2/4/8/16bp",
        "alphagenome1": "AlphaGenome 1 (Google DeepMind, released v1 weights at 131 kb; chr8/9 columns from its fold models, which held those chromosomes out; binding on the 14,528 of D's 20,000 sites it has tracks for; no genic F1)",
        "untrained": "untrained"}
REF = ["D", "A", "A3", "F", "alphagenome1"]

# (3 Dec, Anton: "give full picture") held-out bits/base on each run's 32 fixed windows at the benchmarked step
RUNS = str(runs_dir("kron-dna"))   # under $KRON_FM_DATA
DIRS = {"tiers": ["N-T64-C13B", "N-T64-C13", "N-T64-T2T"], "jepa": ["N-T64-JEPA-C13B", "N-T64-JEPA-C13"], "old64": ["N-OLD64-C13B", "N-OLD64-C13"],
        "spectrum": ["N-SPECC-C13B", "N-SPECC-C13"], "side": ["N-KP-C13C", "N-KP-C13B", "N-KP-C13"], "kpall4": ["N-KP-ALL4-C13C", "N-KP-ALL4-C13B", "N-KP-ALL4-C13"],
        "old32": ["N-OLD32-T2T"], "tiers14": ["N-T64-C14"], "jepa14": ["N-T64-JEPA-C14"], "spectrum14": ["N-SPECC-C14"], "old6414": ["N-OLD64-C14"],
        "side14": ["N-KP-C14"], "kpall414": ["N-KP-ALL4-C14"]}
_fx = {}
# (7 Dec, Anton 647689140: "change the background of rows so we can see which are still training") Zulip tables have no
# row colour, so each row starts with its state: training (a kron-dna job of that run is in the queue), paused/stopped, released
import getpass, subprocess
_q = subprocess.run(["squeue", "-u", getpass.getuser(), "-h", "-o", "%j"], capture_output=True, text=True).stdout.split()
_live = {j[len("kron-dna-"):] for j in _q if j.startswith("kron-dna-")}
LIVE_DIRS = dict(DIRS, framep14=["N-T64-FRAMEP-C14"], frame14=["N-T64-FRAME-C14"], scratch128=["N-SCRATCH128A-C14", "N-SCRATCH128A-S2-C14"],
                 scratch128f=["N-SCRATCH128A-32F-C14", "N-SCRATCH128A-32F-S2-C14"])
LIVE_DIRS["scratch32h50"] = ["N-SCRATCH32F-H50-C15", "N-SCRATCH32F-H50-S2-C15", "N-SCRATCH32F-H50-S3-C15"]
LIVE_DIRS["scratch32full"] = ["N-SCRATCH32FULL-C15"]
LIVE_DIRS["scratch64full"] = ["N-SCRATCH64FULL-C15"]
LIVE_DIRS["scratch8bp"] = ["N-SCRATCH8-524-C15", "N-SCRATCH8-524-S2-C15"]
def state(run):
    if run in REF: return "📦"
    return "🟢" if any(d in _live for d in LIVE_DIRS.get(run, [])) else "⏸"
def fixed(run, step):
    if run not in _fx:
        d = {}
        for dn in reversed(DIRS.get(run, [])):
            try:
                for l in open(f"{RUNS}/{dn}/train.log", errors="ignore"):
                    m = re.match(r"step (\d+): held-out ([0-9.]+) bits/base on the 32 fixed", l)
                    if m: d[int(m.group(1))] = m.group(2)
            except OSError: pass
        _fx[run] = d
    return _fx[run].get(step * 1000, "-")


def split(l):
    m = re.match(r"(.+)-(\d+)k$", l)
    return (m.group(1), int(m.group(2))) if m else (l, -1)


def f(x):
    try: return float(x)
    except ValueError: return None


D = next(r for r in rows if r["label"] == "D-328k")
latest = {}
for r in rows:
    run, step = split(r["label"])
    if run not in latest or step > split(latest[run]["label"])[1]: latest[run] = r


def delta(r, k):
    a, b = f(r[k]), f(D[k])
    return "-" if a is None or b is None else f"{a - b:+.3f}"


def gene6(run):
    g = [v for k, v in genes6.items() if split(k)[0] == run]
    if not g: return "not run", ""
    g = max(g, key=lambda v: split(v["label"])[1])
    return g["genic_mean6"], f" ({split(g['label'])[1]}k)" if run not in REF else ""


def gene(run):
    g = [v for k, v in genes.items() if split(k)[0] == run]
    if not g: return "not run", ""
    g = max(g, key=lambda v: split(v["label"])[1])
    return g["genic_mean3"], f" ({split(g['label'])[1]}k)" if run not in REF else ""


now = datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=1))).strftime("%Y-%m-%d %H:%M")
order = REF + sorted(k for k in latest if k not in REF and k != "untrained") + (["untrained"] if "untrained" in latest else [])   # (7 Dec, Anton 647764216) every benchmarked run, new ones included
# (6 Dec, Anton 647412428: "too much extra text in benchmarks, the table should be good enough") one header line, the table, nothing else
out = [f"Latest benchmarked checkpoint of every model, {now} CET. 🥇🥈🥉 = top 3 per column; noise: binding ±.01, HAR ±.03, MFASS ±.035, genes (6) ±.021; eQTL separates no models. Held-out bits compare only within one run. Genes (3) includes kestrel, whose genus (5 falcons) is in the new-species training.", "",
       "| Model (step) | mean rank among all models ↓ (tests ranked) | measured | held-out bits, fixed ↓ | binding ↑ | binding chr8/9 ↑ | HAR ↑ | HAR chr8/9 ↑ | MFASS splice ↑ | eQTL ↑ | vs D: binding / HAR / MFASS | genic F1, 3 species ↑ | genic F1, 6 short-lived ↑ |",
       "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
# (3 Dec, Anton: "for benchmark table you have to use bold font for best numbers") best of each column in bold, untrained excluded
COLS = ["bind", "bind89", "har", "har89", "mfass", "eqtl"]
best = {c: max((f(latest[k][c]) for k in order if k in latest and k != "untrained" and f(latest[k][c]) is not None), default=None) for c in COLS}
g6best = max((f(gene6(k)[0]) for k in order if k in latest and f(gene6(k)[0]) is not None), default=None)
gbest = max((f(gene(k)[0]) for k in order if k in latest and f(gene(k)[0]) is not None), default=None)
# (3 Dec, Anton: "best results in bold ... as well as best overall model") mean rank over binding, HAR, Vex-seq and both genic F1 columns
# (the whole-genome values; eQTL left out since it does not separate trained models), over the columns a model has
RANKC = ["bind", "har", "mfass"]
cand = [k for k in order if k in latest and k != "untrained"]
def colval(k, c): return f(gene(k)[0]) if c == "genic" else f(gene6(k)[0]) if c == "genic6" else f(latest[k][c])
ranks = {k: [] for k in cand}
for c in RANKC + ["genic", "genic6"]:
    vals = sorted({colval(k, c) for k in cand if colval(k, c) is not None}, reverse=True)
    for k in cand:
        v = colval(k, c)
        if v is not None: ranks[k].append(1 + sum(1 for x in [colval(j, c) for j in cand] if x is not None and x > v))
mrank = {k: sum(v) / len(v) for k, v in ranks.items() if v}
full = [k for k in mrank if len(ranks[k]) >= 4 or k == "alphagenome1"] or list(mrank)   # (11 Dec, Anton 649068710) AlphaGenome ranked on the 3 tests it has  # best overall only among models with at least 4 of the 5 tests
top = min(full, key=mrank.get)
podium = sorted(full, key=mrank.get)[:3]
# (3 Dec, Anton: "bold is barely seen", top 3 marked) Zulip has no cell colours: medals for the top 3 of a column, first also bold
def top3(vals): return sorted({v for v in vals if v is not None}, reverse=True)[:3]
MED = ["🥇", "🥈", "🥉"]
def mark(v, t):
    x = f(v)
    if x is None or not t: return v
    for i, b in enumerate(t):
        if abs(x - b) < 1e-9: return f"{MED[i]} **{v}**" if i == 0 else f"{MED[i]} {v}"
    return v
def bold(v, b): return v
# (7 Dec, Anton 647764216) rows: finished/released first, then training, then paused; best mean rank first within each
_grp = {"📦": 0, "🟢": 1, "⏸": 2}
# (11 Dec, Anton 649068710) one ranking by mean rank, finished or still running; models with under 4 of the 5 tests after
order = sorted([k for k in order if k != "untrained"], key=lambda k: (0 if len(ranks.get(k, [])) >= 4 or k == "alphagenome1" else 1, mrank.get(k, 99))) + [k for k in order if k == "untrained"]
T3 = {c: top3([f(latest[k][c]) for k in order if k in latest and k != "untrained"]) for c in COLS}
T3["genic"] = top3([f(gene(k)[0]) for k in order if k in latest]); T3["genic6"] = top3([f(gene6(k)[0]) for k in order if k in latest])
for run in order:
    if run not in latest: continue
    r = dict(latest[run]); s = split(r["label"])[1]
    if run != "untrained":
        for c in COLS: r[c] = mark(r[c], T3[c])
    g, gs = gene(run); g = mark(g, T3["genic"])
    g6, g6s = gene6(run); g6 = mark(g6, T3["genic6"])
    # (10 Dec, Anton 648742955: highlight step numbers and model date) name and step bold, description after
    _nm = NAME.get(run, run); _short, _sep, _det = _nm.partition(" (")
    lab = f"**{_short}** · **step {s}k**" + (f" ({_det}" if _sep else "") if s >= 0 else f"**{_short}**" + (f" ({_det}" if _sep else "")
    if run != "untrained": lab = f"{state(run)} {lab}"
    mr = f"{mrank[run]:.1f} ({len(ranks[run])} tests)" if run in mrank else "-"
    if run in podium:  # (3 Dec, Anton: "Also overall give medals to models")
        i = podium.index(run); lab = f"{MED[i]} **{lab}**" if i == 0 else f"{MED[i]} {lab}"; mr = f"**{mr}**" if i == 0 else mr
    vs = "0 / 0 / 0" if run == "D" else f"{delta(latest[run], 'bind')} / {delta(latest[run], 'har')} / {delta(latest[run], 'mfass')}"
    out.append(f"| {lab} | {mr} | {r['measured']} | {fixed(run, s) if run not in REF and run != 'untrained' else '-'} | {r['bind']} | {r['bind89']} | {r['har']} | {r['har89']} | {r['mfass']} | {r['eqtl']} | {vs} | {g}{gs} | {g6}{g6s} |")
newk = [k for k in full if k not in REF]
nbest = min(newk, key=mrank.get) if newk else None
print("\n".join(out))
