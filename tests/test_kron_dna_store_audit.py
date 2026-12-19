"""``scripts/kron_dna/runs/store_audit.py``: the disk-against-recipe table and its exit status."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "store_audit", Path(__file__).parents[1] / "scripts/kron_dna/runs/store_audit.py")
A = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(A)


def make(tmp: Path) -> tuple[Path, Path]:
    tracks, genomes = tmp / "tracks", tmp / "genome"
    def store(p: Path, kind: str, n: int) -> None:
        p.mkdir(parents=True)
        json.dump({"ids": [f"c{i}" for i in range(n)]}, open(p / kind, "w"))
    store(tracks / "hg38" / "atac-bin32", "binned.json", 5)
    store(tracks / "hg38" / "atac-bin128", "binned.json", 5)
    store(tracks / "rat" / "liver", "binned.json", 4)
    store(tracks / "strain_x" / "rna", "binned.json", 1)
    (tracks / "cow" / "genes").mkdir(parents=True)                       # labels only: not a track set
    json.dump({}, open(tracks / "cow" / "genes" / "labels.json", "w"))
    store(genomes / "ntv3_cattle" / "ntv3", "dense.json", 30)
    return tracks, genomes


def test_disk_lists_measured_sets_only_and_the_ntv3_collection(tmp_path):
    disk = A.on_disk(*make(tmp_path))
    assert set(disk) == {"hg38", "rat", "strain_x", "ntv3_cattle (NTv3)"}
    assert [p.name for p in disk["hg38"]] == ["atac-bin128", "atac-bin32"]
    assert A.channels(disk["ntv3_cattle (NTv3)"][0]) == 30


def test_audit_marks_used_held_out_and_missing(tmp_path):
    tracks, genomes = make(tmp_path)
    args = f"--xhead atac105:{tracks}/hg38/atac-bin32 --xhead-species 'rna=strain_y:{tracks}/other/rna'"
    used = A.used_paths(args)
    assert f"{tracks}/hg38/atac-bin32" in used
    rows, missing = A.audit(A.on_disk(tracks, genomes), used, {"strain_x"})
    state = {r[0]: r[3] for r in rows}
    assert state == {"hg38": "used", "rat": "NOT USED", "strain_x": "held out", "ntv3_cattle (NTv3)": "NOT USED"}
    assert missing == ["rat", "ntv3_cattle (NTv3)"]
    by = {r[0]: r for r in rows}
    assert by["hg38"][1:3] == (2, 1) and by["hg38"][4] == ""
    assert by["ntv3_cattle (NTv3)"][4] == "ntv3 (30 channels)"


def test_a_set_that_enters_by_the_genome_table_counts_and_a_binned_ntv3_copy_counts_for_its_per_base_set(tmp_path):
    tracks, genomes = make(tmp_path)
    table = tmp_path / "genomes.tsv"
    binned = tracks / "ntv3_cattle" / "ntv3-v1-bin32"
    binned.mkdir(parents=True)
    json.dump({"ids": ["a", "b"]}, open(binned / "binned.json", "w"))
    table.write_text("# a comment\ngenome\tshare\thead\tstore\n"
                     "rat\t0.1\tgenes,chip\tgene-labels,liver\n"
                     f"ntv3_cattle\t0.1\tntv3\t{binned}\n"
                     "cow\t0.1\t-\t-\n")
    text = f"--xhead atac105:{tracks}/hg38/atac-bin32 --genome-file {table} --steps 5"
    got = A.table_paths(text, tracks)
    assert got == {f"{tracks}/rat/gene-labels", f"{tracks}/rat/liver", str(binned)}
    rows, missing = A.audit(A.on_disk(tracks, genomes), A.used_paths(text) | got, {"strain_x"})
    state = {r[0]: r[3] for r in rows}
    assert state["rat"] == "used" and state["ntv3_cattle"] == "used" and state["ntv3_cattle (NTv3)"] == "used"
    assert missing == []

