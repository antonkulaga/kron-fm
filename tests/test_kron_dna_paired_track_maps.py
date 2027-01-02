import pytest

from kron_dna.paired_track_maps import paired_maps


def example():
    mapping = dict(tracks=4, map=[dict(head="old", id="x_M", channel=1, track=2),
                                  dict(head="untouched", id="y", channel=0, track=3)])
    stores = dict(old=dict(genome="ref", ids=["x_P", "x_M"]),
                  new=dict(genome="ref", ids=["x_M", "x_P"]))
    return mapping, stores


def test_reordered_channels_match_by_id_and_exclude_unaffected_heads():
    mapping, stores = example()
    mapping["map"][0]["same_file"] = True
    a, b = paired_maps(mapping, stores, {"old": "new"})
    assert len(mapping["map"]) == 2 and mapping["map"][0]["same_file"]
    assert a["map"] == [dict(head="old", id="x_M", channel=1, track=2)]
    assert b == dict(tracks=4, map=[dict(head="new", id="x_M", channel=0, track=2)])


@pytest.mark.parametrize("change", [{"genome": "other"}, {"ids": ["x_P"]}, {"ids": ["x_M", "x_M"]}])
def test_bad_alternate(change):
    mapping, stores = example()
    stores["new"].update(change)
    with pytest.raises(ValueError):
        paired_maps(mapping, stores, {"old": "new"})


def test_wrong_source_channel():
    mapping, stores = example()
    mapping["map"][0]["channel"] = -1
    with pytest.raises(ValueError, match="source channel"):
        paired_maps(mapping, stores, {"old": "new"})
