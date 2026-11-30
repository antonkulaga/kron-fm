"""Read lists (fastq) of ENCODE experiments, one select file per experiment, and the cell line's track selection.
    make_selects.py X CELL DNASE ATAC CAGE CTCF:CONTROL H3K4ME3:CONTROL [--cap-pairs N for DNASE]"""
import json, sys, urllib.parse, urllib.request
X, cell, dnase, atac, cage, ctcf, k4 = sys.argv[1:8]
cap = int(sys.argv[8]) if len(sys.argv) > 8 else 0
def get(url):
    return json.load(urllib.request.urlopen(urllib.request.Request(url, headers={"Accept": "application/json"}), timeout=120))
def files(e):
    q = {"type": "File", "dataset": f"/experiments/{e}/", "file_format": "fastq", "status": "released", "format": "json", "limit": "all", "frame": "object"}
    return sorted(get("https://www.encodeproject.org/search/?" + urllib.parse.urlencode(q))["@graph"], key=lambda f: f["accession"])
def write(e, limit=0):
    fs, rows, pairs = files(e), [], 0
    for f in fs:
        if f.get("paired_end") == "2":
            continue
        mate = (f.get("paired_with") or "").strip("/").split("/")[-1]
        if limit and pairs >= limit:
            break
        pairs += f.get("read_count", 0)
        rep = f.get("biological_replicates", [""])[0]
        rows.append([e, f["accession"], f"https://www.encodeproject.org{f['href']}", f.get("paired_end", ""), mate, rep, f.get("run_type", "")])
        if mate:
            m = next(g for g in fs if g["accession"] == mate)
            rows.append([e, mate, f"https://www.encodeproject.org{m['href']}", "2", f["accession"], rep, m.get("run_type", "")])
    with open(f"{X}/fastq/{e}.select.tsv", "w") as o:
        o.write("experiment\tfile\turl\tpaired_end\tpaired_with\treplicate\trun_type\n")
        for r in rows: o.write("\t".join(map(str, r)) + "\n")
    print(e, len(rows), "files", pairs // 10**6, "M reads or pairs", "of", len(fs), "files")
exps = [dnase, atac, cage, *ctcf.split(":"), *k4.split(":")]
exps = list(dict.fromkeys(exps))
for e in exps:
    write(e, cap if e == dnase else 0)
open(f"{X}/fastq/{cell}-list.txt", "w").write("\n".join(exps) + "\n")
c, h = ctcf.split(":")[0], k4.split(":")[0]
rows = []
def add(exp, file, assay, target, what, channel):
    rows.append([len(rows), exp, file, assay, cell, target, what, channel])
for v, w, s_ in (("u", "uniquely placed", ""), ("m", "with multiply placed", "multi")):
    add(f"{dnase}{v}", f"{dnase}{v}", "DNase-seq", "", f"cut sites, {w} pairs", f"{dnase}{s_}")
    add(f"{atac}t{v}", f"{atac}t{v}", "ATAC-seq", "", f"cut sites, {w} pairs", f"{atac}{s_}")
    for s, sw in (("P", "plus"), ("M", "minus")):
        add(f"{cage}{v}", f"{cage}{v}_{s}", "CAGE", "", f"{sw} strand 5 prime end counts, {w} reads", f"{cage}{s_}_{s}")
    add(f"{c}{v}", f"{c}{v}", "TF ChIP-seq", "CTCF", f"ChIP over control, {w} reads", f"{c}{s_}")
    add(f"{h}{v}", f"{h}{v}", "Histone ChIP-seq", "H3K4me3", f"ChIP over control, {w} reads", f"{h}{s_}")
with open(f"{X}/select-{cell.lower()}-v1.tsv", "w") as f:
    f.write("\t".join(["i", "experiment", "file", "assay", "biosample", "target", "output_type", "channel"]) + "\n")
    for r in rows: f.write("\t".join(map(str, r)) + "\n")
