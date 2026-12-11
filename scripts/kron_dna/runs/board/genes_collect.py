"""(5 Dec, Anton 647382930) read finished genes_latest-*.out files and add each label's means to genes.tsv (beluga,
kestrel, whale shark) and genes6.tsv (the six short-lived species) when all of a set's species are scored; prints the
labels added. Measured time = the output file's last write, CET."""
import glob, os, re, datetime, zoneinfo
B = os.path.dirname(os.path.abspath(__file__)); P = os.path.join(os.path.dirname(B), "panel")
S3 = ["dleu_asm228892v3", "fnau_bfalnau1", "rtyp_asm164234v2"]
S6 = ["sara_msorara2", "zviv_rzooviv2", "cjap_wenbrp24", "epus_aengput4", "pret_malev2", "bmor_asm3026992v2"]
def have(f): return {l.split("\t")[0] for l in open(f) if l.strip()}
g3, g6 = os.path.join(B, "genes.tsv"), os.path.join(B, "genes6.tsv")
done3, done6 = have(g3), have(g6)
scores = {}
for f in sorted(glob.glob(os.path.join(P, "genes_latest-*.out")) + glob.glob(os.path.join(P, "genes_hmm-*.out"))):   # (6 Dec) + the frame-aware scorer
    txt = open(f).read()
    if "DONE" not in txt:
        continue
    t = datetime.datetime.fromtimestamp(os.path.getmtime(f), zoneinfo.ZoneInfo("Europe/Berlin")).strftime("%Y-%m-%d %H:%M")
    sp = None
    for line in txt.splitlines():
        m = re.match(r"== (\S+) ", line)
        if m: sp = m.group(1); continue
        m = re.match(r"(\S+) vs refseq: Genic F1 ([0-9.]+)", line)
        if m and sp: scores.setdefault(m.group(1), {})[sp] = (float(m.group(2)), t)
added = []
for lab, d in scores.items():
    for S, f, done in ((S3, g3, done3), (S6, g6, done6)):
        if lab not in done and all(s in d for s in S):
            mean = sum(d[s][0] for s in S) / len(S); t = max(d[s][1] for s in S)
            open(f, "a").write(f"{lab}\t{t}\t{mean:.3f}\n"); added.append(lab); done.add(lab)
print(" ".join(sorted(set(added))))
