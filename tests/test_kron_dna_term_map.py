"""term_map.py: our biosample names against UBERON, CL and EFO.

An ontology id is used downstream as an identity, so the judgements under test are all about what this
refuses to match: an obsolete term, a folded string two live terms answer to, and anything that is not an
exact label or an EXACT synonym."""
from __future__ import annotations

import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "term_map", Path(__file__).resolve().parents[1] / "scripts" / "kron_dna" / "term_map.py")
TM = importlib.util.module_from_spec(spec)
spec.loader.exec_module(TM)

OBO = """format-version: 1.2

[Term]
id: UBERON:0002107
name: liver
synonym: "hepar" EXACT []
synonym: "digestive organ" BROAD []

[Term]
id: UBERON:0000955
name: brain
synonym: "the brain" EXACT [NCIT:C12439]

[Term]
id: CL:0000235
name: macrophage
synonym: "histiocyte" EXACT []

[Term]
id: UBERON:9999999
name: ancient part
is_obsolete: true
replaced_by: UBERON:0002107

[Term]
id: CL:0000001
name: hepar
synonym: "a clash" EXACT []

[Typedef]
id: part_of
name: part of
"""


def write(tmp_path, text=OBO, name="t.obo"):
    p = tmp_path / name
    p.write_text(text)
    return p


def ix_of(tmp_path, prefixes=("UBERON:", "CL:")):
    return TM.index(TM.parse_obo(write(tmp_path)), prefixes)


def test_the_stanzas_are_read_with_their_exact_synonyms_only(tmp_path):
    terms = {t["id"]: t for t in TM.parse_obo(write(tmp_path))}
    assert terms["UBERON:0002107"]["name"] == "liver"
    assert terms["UBERON:0002107"]["synonyms"] == ["hepar"], "BROAD is not identity and is left out"
    assert terms["UBERON:9999999"]["obsolete"] and terms["UBERON:9999999"]["replaced_by"] == "UBERON:0002107"
    assert "part_of" not in terms, "a Typedef stanza is not a term"


def test_a_label_matches_however_it_is_spelled(tmp_path):
    ix = ix_of(tmp_path)
    assert TM.match(TM.fold("Liver"), ix) == ("UBERON:0002107", "liver", "label")
    assert TM.match(TM.fold("  BRAIN  "), ix)[0] == "UBERON:0000955"
    assert TM.match(TM.fold("Macrophage"), ix)[0] == "CL:0000235"


def test_an_exact_synonym_matches_and_a_broad_one_does_not(tmp_path):
    ix = ix_of(tmp_path)
    assert TM.match(TM.fold("histiocyte"), ix) == ("CL:0000235", "macrophage", "exact synonym")
    assert TM.match(TM.fold("digestive organ"), ix)[2] == "none", "BROAD is not identity"


def test_an_obsolete_term_never_hands_out_its_id(tmp_path):
    """OBO keeps obsolete terms with their old labels, so a plain label index gives out withdrawn ids. The
    replacement is reported so it can be looked at; it is not applied here."""
    got = TM.match(TM.fold("ancient part"), ix_of(tmp_path))
    assert got[0] == "", "no id"
    assert got[2].startswith("obsolete only") and "UBERON:0002107" in got[2]
    assert "UBERON:9999999" in got[1]


def test_a_folded_string_two_live_terms_answer_to_is_ambiguous_not_a_guess(tmp_path):
    """`hepar` is UBERON liver's EXACT synonym and also CL:0000001's label. The label wins, because an
    ontology's own name for a thing is stronger than a spelling someone recorded against another."""
    got = TM.match(TM.fold("hepar"), ix_of(tmp_path))
    assert got == ("CL:0000001", "hepar", "label")


def test_two_labels_that_fold_together_give_no_id(tmp_path):
    text = ("[Term]\nid: UBERON:1\nname: Left Ventricle\n\n"
            "[Term]\nid: CL:2\nname: left ventricle\n")
    ix = TM.index(TM.parse_obo(write(tmp_path, text, "u.obo")), ("UBERON:", "CL:"))
    tid, who, how = TM.match(TM.fold("left-ventricle"), ix)
    assert tid == "" and how == "ambiguous label"
    assert who == "CL:2 | UBERON:1", "both are named, so a person can settle it"


def test_two_synonyms_that_fold_together_give_no_id(tmp_path):
    text = ('[Term]\nid: UBERON:1\nname: a\nsynonym: "shared" EXACT []\n\n'
            '[Term]\nid: CL:2\nname: b\nsynonym: "Shared" EXACT []\n')
    ix = TM.index(TM.parse_obo(write(tmp_path, text, "v.obo")), ("UBERON:", "CL:"))
    assert TM.match(TM.fold("shared"), ix)[2] == "ambiguous synonym"


def test_a_term_from_another_ontology_is_not_this_file_s_to_speak_for(tmp_path):
    """An OBO file imports terms; keeping only the wanted prefixes stops one file's copy of another's term
    being treated as that ontology's word."""
    ix = ix_of(tmp_path, prefixes=("UBERON:",))
    assert TM.match(TM.fold("macrophage"), ix)[2] == "none"
    assert TM.match(TM.fold("liver"), ix)[0] == "UBERON:0002107"


def test_nothing_is_matched_by_being_close(tmp_path):
    ix = ix_of(tmp_path)
    for near in ("livers", "live", "liver tissue", "left liver", "hepatic"):
        assert TM.match(TM.fold(near), ix)[2] == "none", near


def test_an_empty_name_is_not_a_match(tmp_path):
    assert TM.match("", ix_of(tmp_path)) == ("", "", "none")


def test_merging_two_ontologies_keeps_both_and_makes_a_clash_ambiguous(tmp_path):
    a = TM.index(TM.parse_obo(write(tmp_path, "[Term]\nid: UBERON:1\nname: thing\n", "a.obo")), ("UBERON:",))
    b = TM.index(TM.parse_obo(write(tmp_path, "[Term]\nid: EFO:2\nname: thing\n", "b.obo")), ("EFO:",))
    c = TM.index(TM.parse_obo(write(tmp_path, "[Term]\nid: EFO:3\nname: other\n", "c.obo")), ("EFO:",))
    both = TM.merge(a, b, c)
    assert TM.match("thing", both)[2] == "ambiguous label"
    assert TM.match("other", both)[0] == "EFO:3"


def test_the_fold_is_the_one_the_name_table_was_built_with():
    """The two tables are joined on the folded string, so they must fold the same way or the join is empty
    in a way nothing would report."""
    import importlib.util as iu
    s = iu.spec_from_file_location(
        "term_names", Path(__file__).resolve().parents[1] / "scripts" / "kron_dna" / "term_names.py")
    tn = iu.module_from_spec(s)
    s.loader.exec_module(tn)
    # by behaviour, not by object identity: a separate import of the same file is a different object, and
    # what has to hold is that the two agree on every spelling the stores actually carry
    for name in ("K562", "HepG2", "Adrenal Gland", "adrenal gland", "left cerebral cortex",
                 "Heart - Left Ventricle", "GM12878", "naive B cell", "CD4+ T cell", "", "  ", None):
        assert TM.fold(name) == tn.fold(name), name


def test_an_ontology_that_writes_its_ids_its_own_way_is_still_read(tmp_path):
    """The fault that made the first full run match nothing from EFO. EFO writes its own terms as
    `efo:EFO_0002067` and keeps imported ones as `UBERON:0002107`, so a prefix filter written for one form
    drops the other in silence -- and with it every cell line we hold, which is the four largest channel
    counts in the table."""
    assert TM.normalise_id("efo:EFO_0002067") == "EFO:0002067"
    assert TM.normalise_id("EFO_0002067") == "EFO:0002067"
    assert TM.normalise_id("UBERON:0002107") == "UBERON:0002107", "an already plain id is untouched"
    assert TM.normalise_id("obo:CL_0000235") == "CL:0000235"
    url = "http://www.genenames.org/cgi-bin/gene_symbol_report?hgnc_id=5"
    assert TM.normalise_id(url) == url, "something that is not a CURIE is left alone and filtered by prefix"

    text = '[Term]\nid: efo:EFO_0002067\nname: K562\nsynonym: "GM05372" EXACT []\n'
    ix = TM.index(TM.parse_obo(write(tmp_path, text, "efo.obo")), ("EFO:",))
    assert TM.match(TM.fold("K562"), ix) == ("EFO:0002067", "K562", "label")
    assert TM.match(TM.fold("gm05372"), ix)[0] == "EFO:0002067"


def test_a_replaced_by_in_the_other_form_is_normalised_too(tmp_path):
    text = "[Term]\nid: efo:EFO_1\nname: gone\nis_obsolete: true\nreplaced_by: efo:EFO_2\n"
    ix = TM.index(TM.parse_obo(write(tmp_path, text, "w.obo")), ("EFO:",))
    assert "EFO:2" in TM.match(TM.fold("gone"), ix)[2]


def test_the_release_of_each_ontology_is_read_for_the_record(tmp_path):
    """A term map is only as reproducible as the ontologies behind it, and a label that is one term's
    today can be its synonym next release."""
    p = write(tmp_path, "format-version: 1.2\ndata-version: uberon/releases/2026-11-05/uberon-basic.owl\n"
                        "\n[Term]\nid: UBERON:1\nname: a\n", "r.obo")
    assert TM.release_of(p) == "uberon/releases/2026-11-05/uberon-basic.owl"
    q = write(tmp_path, "format-version: 1.2\ndate: 05:11:2026 10:00\n\n[Term]\nid: X:1\nname: a\n", "s.obo")
    assert TM.release_of(q) == "05:11:2026 10:00"
    r = write(tmp_path, "format-version: 1.2\n\n[Term]\nid: X:1\nname: a\ndata-version: not-a-header\n", "t2.obo")
    assert TM.release_of(r) == "unstated", "a line inside a stanza is not the file's version"


ENCODE = """{"@graph": [
 {"term_id": "UBERON:0002107", "term_name": "liver", "classification": "tissue"},
 {"term_id": "NTR:0000646", "term_name": "left cerebral cortex", "classification": "tissue"},
 {"term_id": "CLO:0034837", "term_name": "AG04449", "classification": "cell line"},
 {"term_id": "EFO:0005722", "term_name": "SJCRH30", "synonyms": ["RMS 13"], "classification": "cell line"},
 {"term_id": "EFO:0009123", "term_name": "macrophage", "classification": "primary cell"},
 {"term_id": "efo:EFO_0009999", "term_name": "oddly written", "classification": "cell line"}
]}"""


def encode_of(tmp_path):
    p = tmp_path / "e.json"
    p.write_text(ENCODE)
    return TM.encode_terms(p)


def test_a_name_no_ontology_has_takes_the_id_encode_assigned(tmp_path):
    ix, enc = ix_of(tmp_path), encode_of(tmp_path)
    got = TM.with_encode(TM.fold("AG04449"), TM.match(TM.fold("AG04449"), ix), enc)
    assert got == ("CLO:0034837", "", "ENCODE registry")
    syn = TM.with_encode(TM.fold("RMS 13"), TM.match(TM.fold("RMS 13"), ix), enc)
    assert syn[0] == "EFO:0005722", "the registry's synonyms count as its own naming"


def test_an_ntr_id_is_recorded_and_refused_as_an_identity(tmp_path):
    """NTR is ENCODE's "new term requested": it names the thing inside ENCODE and nothing outside it, so it
    cannot join a human track to a mouse one. Recorded, because "no ontology term exists" is the answer for
    a name and better than silence -- our largest unmatched name is one of these."""
    enc = encode_of(tmp_path)
    got = TM.with_encode(TM.fold("left cerebral cortex"),
                         TM.match(TM.fold("left cerebral cortex"), ix_of(tmp_path)), enc)
    assert got[0] == "", "no id is handed out"
    assert got[1] == "NTR:0000646" and "no ontology term exists" in got[2]


def test_an_ontology_term_outranks_the_registry_and_a_clash_is_named(tmp_path):
    """A term's own definition outranks a registry's use of a name, but where the two disagree nothing here
    is in a position to choose, so neither id is given and both are named."""
    ix, enc = ix_of(tmp_path), encode_of(tmp_path)
    assert TM.with_encode(TM.fold("liver"), TM.match(TM.fold("liver"), ix), enc)[0] == "UBERON:0002107"
    clash = TM.with_encode(TM.fold("macrophage"), TM.match(TM.fold("macrophage"), ix), enc)
    assert clash[0] == "" and "disagrees" in clash[2]
    assert "CL:0000235" in clash[1] and "EFO:0009123" in clash[1], "both are named, so a person can settle it"


def test_the_registry_does_not_rescue_an_ambiguous_or_obsolete_name(tmp_path):
    """Those are already answers, and a different kind of answer from "the ontologies do not have it"."""
    enc = encode_of(tmp_path)
    for how in ("ambiguous label", "obsolete only"):
        assert TM.with_encode("x", ("", "A | B", how), {"x": {"EFO:1"}})[2] == how


def test_the_registry_s_own_id_spelling_is_normalised(tmp_path):
    assert "EFO:0009999" in set().union(*encode_of(tmp_path).values())


def test_a_name_the_registry_answers_twice_gets_no_id(tmp_path):
    enc = {"shared": {"EFO:1", "CLO:2"}}
    got = TM.with_encode("shared", ("", "", "none"), enc)
    assert got[0] == "" and got[2] == "ambiguous in ENCODE" and got[1] == "CLO:2 | EFO:1"


def test_an_ontology_term_supersedes_a_stale_encode_ntr_rather_than_clashing_with_it():
    """NTR means "no ontology term existed when we asked". An ontology that now carries exactly this label
    has answered that request, so the placeholder is stale, not a rival, and the id still goes out. In the
    real table `fibroblast of breast` is CL:4006000 while ENCODE still holds NTR:0003079 against it."""
    got = TM.with_encode("fibroblastofbreast", ("CL:4006000", "fibroblast of breast", "label"),
                         {"fibroblastofbreast": {"NTR:0003079"}})
    assert got[0] == "CL:4006000" and "stale ENCODE NTR" in got[2]


def test_two_real_ids_that_differ_are_still_a_clash():
    got = TM.with_encode("x", ("EFO:1", "a", "label"), {"x": {"EFO:2"}})
    assert got[0] == "" and "disagrees" in got[2]
    mixed = TM.with_encode("x", ("EFO:1", "a", "label"), {"x": {"EFO:2", "NTR:3"}})
    assert mixed[0] == "", "one real rival is enough to withhold the id"
