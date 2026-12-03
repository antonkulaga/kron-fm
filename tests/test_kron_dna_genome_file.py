"""multigenome.read_genome_file: hundreds of further genomes as one table instead of one flag each."""
from __future__ import annotations

from pathlib import Path

import pytest

from kron_dna import multigenome as MG

TABLE = """# the wide set
genome\tshare\tcontext\theld\thead\tstore\tsplit
aaa_x1\t0.001\t90\t\tgenes\tgene-structure-refseq\tsplit-orthologs-v1/split.u8
bbb_y2\t0.002\t-\tchrA+chrB\tgenes,splice\tgene-structure-refseq,/abs/splice\t-

ccc_z3\t0.003
"""


def test_rows_become_the_three_options(tmp_path):
    f = tmp_path / "g.tsv"
    f.write_text(TABLE)
    genomes, species, splits = MG.read_genome_file(f, lambda n: Path("/T") / n)
    assert genomes == ["aaa_x1:0.001:90", "bbb_y2:0.002:0:chrA+chrB", "ccc_z3:0.003:0"]
    assert species == ["genes=aaa_x1:/T/aaa_x1/gene-structure-refseq", "genes=bbb_y2:/T/bbb_y2/gene-structure-refseq",
                       "splice=bbb_y2:/abs/splice"]
    assert splits == ["aaa_x1=/T/aaa_x1/split-orthologs-v1/split.u8"]
    specs = MG.parse_genome_specs(genomes, primary="hg38")           # the texts are what --genome takes
    assert [s.context for s in specs] == [90, 0, 0] and specs[1].held_out == ("chrA", "chrB")


@pytest.mark.parametrize("text", [
    "genome\tshare\naaa\t0.1\naaa\t0.1\n",                             # listed twice
    "genome\tweight\naaa\t0.1\n",                                      # an unknown column, and no share
    "genome\tshare\thead\tstore\naaa\t0.1\tgenes,splice\tonly-one\n",  # heads and stores do not pair up
    "genome\tshare\naaa\t0.1\textra\n",                                # more cells than columns
    "# nothing\n",
])
def test_a_bad_table_is_refused(tmp_path, text):
    f = tmp_path / "g.tsv"
    f.write_text(text)
    with pytest.raises(MG.GenomeSpecError):
        MG.read_genome_file(f, lambda n: Path("/T") / n)


def test_the_hint_column_is_read_apart_and_leaves_the_rest_alone(tmp_path):
    f = tmp_path / "g.tsv"
    f.write_text("genome\tshare\thead\tstore\thint\naaa\t0.1\tgenes\tlab\tgene-structure-miniprot-x\nbbb\t0.1\t-\t-\t-\n"
                 "ccc\t0.1\tgenes\tlab\t/abs/h\n")
    genomes, species, splits = MG.read_genome_file(f, lambda n: Path("/T") / n)
    assert len(genomes) == 3 and len(species) == 2 and splits == []
    assert MG.read_genome_hints(f, lambda n: Path("/T") / n) == {"aaa": "/T/aaa/gene-structure-miniprot-x", "ccc": "/abs/h"}
    f.write_text(TABLE)
    assert MG.read_genome_hints(f, lambda n: Path("/T") / n) == {}


def test_held_out_scoring_takes_the_tables_genomes_in_turn():
    scored = [0, 1, 3, 4, 5, 6, 7]                     # genome 2 has no held-out set; 0 and 1 came by --genome
    assert MG.eval_turn(scored, 2, 0, 5) == set(scored)
    assert MG.eval_turn(scored, 2, 9, 5) == set(scored)
    turns = [MG.eval_turn(scored, 2, 2, t) for t in range(5)]
    assert all({0, 1} <= t and len(t) == 4 for t in turns)
    assert turns[0] == {0, 1, 3, 4} and turns[1] == {0, 1, 5, 6} and turns[2] == {0, 1, 7, 3}
    seen = set().union(*turns[:3]) - {0, 1}
    assert seen == {3, 4, 5, 6, 7}                    # every genome of the table within ceil(5 / 2) evaluations
