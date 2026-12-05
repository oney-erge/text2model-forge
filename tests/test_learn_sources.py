from text2model_forge.learn.sources import SOURCES


def test_d1_sources_are_registered_with_their_terms():
    objaverse = SOURCES["uniml3d-objaverse"]
    assert objaverse.location == "C:/Users/oneye/t2mf-native/data/uniml3d/features/objaverse/"
    assert "Objaverse-XL per object" in objaverse.licence
    assert "ODC-BY 1.0" in objaverse.licence
    assert "category == bipedal" in objaverse.notes
    assert "Mixamo" in objaverse.notes
    assert objaverse.use == "research"

    cmu = SOURCES["cmu-mocap"]
    assert cmu.location == "http://mocap.cs.cmu.edu/allasfamc.zip"
    assert cmu.licence == (
        "This data is free for use in research projects. You may include this data in "
        "commercially-sold products, but you may not resell this data directly, even in converted form."
    )
    assert cmu.attribution == (
        "The data used in this project was obtained from mocap.cs.cmu.edu. "
        "The database was created with funding from NSF EIA-0196217."
    )
    assert cmu.use == "commercial"
    assert not cmu.evaluation_only

    accad = SOURCES["accad-open-motion"]
    assert accad.licence == (
        "Open Motion Project by ACCAD/The Ohio State University is licensed under a "
        "Creative Commons Attribution 3.0 Unported License."
    )
    assert accad.attribution == accad.licence
    assert "Female1_bvh.zip" in accad.notes
    assert "Male1_bvh.zip" in accad.notes
    assert "Male2_bvh.zip" in accad.notes
    assert accad.use == "commercial"
    assert not accad.evaluation_only

    quaternius = SOURCES["quaternius-ual-standard"]
    assert quaternius.licence == "CC0"
    assert quaternius.use == "excluded"
    assert quaternius.evaluation_only
    assert "never enters training" in quaternius.notes
