import zipfile
from pathlib import Path

from text2model_forge.learn.provenance import (
    parse_accad_bvh_takes,
    parse_cmu_trial_index,
    write_accad_takes_csv,
    write_cmu_trial_index_csv,
    write_forge_source,
)


def test_parse_cmu_trial_index_extracts_subject_trial_description_and_rate(tmp_path: Path) -> None:
    html = tmp_path / "trial-index.html"
    html.write_text(
        """
        <TABLE>
          <TR>
            <TD COLSPAN=8><CENTER>Subject #7 (walk) file index</CENTER></TD>
          </TR>
          <TR>
            <TD>Image</TD><TD>Trial #</TD><TD>Motion Description</TD>
          </TR>
          <TR><TD></TD><TD>1</TD><TD>walk</TD><TD><A HREF="/subjects/07/07_01.amc">amc</A></TD><TD></TD><TD></TD><TD>Animated</TD><TD>120</TD></TR>
          <TR>
            <TD COLSPAN=8><CENTER>Subject #12 (run)</CENTER></TD>
          </TR>
          <TR><TD></TD><TD>2</TD><TD>run</TD><TD></TD><TD></TD><TD></TD><TD></TD><TD>60</TD></TR>
        </TABLE>
        """,
        encoding="utf-8",
    )

    records = parse_cmu_trial_index(html)

    assert [(r.subject, r.trial, r.description, r.frame_rate) for r in records] == [
        ("07", "01", "walk", 120.0),
        ("12", "02", "run", 60.0),
    ]


def test_write_cmu_trial_index_csv(tmp_path: Path) -> None:
    html = tmp_path / "trial-index.html"
    html.write_text(
        "Subject #1\n"
        '<TR><TD></TD><TD>1</TD><TD>walk</TD><TD></TD><TD></TD><TD></TD><TD></TD><TD>120</TD></TR>',
        encoding="utf-8",
    )
    records = parse_cmu_trial_index(html)
    output = tmp_path / "trials.csv"
    write_cmu_trial_index_csv(output, records)
    assert output.read_text(encoding="utf-8").splitlines() == [
        "subject,trial,description,frame_rate",
        "01,01,walk,120.0",
    ]


def test_write_forge_source_records_verified_source_files(tmp_path: Path) -> None:
    source_dir = tmp_path / "cmu-mocap"
    zip_path = source_dir / "allasfamc.zip"
    zip_path.parent.mkdir(parents=True)
    zip_path.write_bytes(b"zip")

    record = write_forge_source(
        source_dir,
        "cmu-mocap",
        [(zip_path, "http://mocap.cs.cmu.edu/allasfamc.zip")],
        notes="test note",
    )

    output = source_dir / "FORGE_SOURCE.json"
    assert output.is_file()
    assert record.source_id == "cmu-mocap"
    assert record.bucket == "commercial"
    assert record.files[0].bytes == 3
    assert record.files[0].url == "http://mocap.cs.cmu.edu/allasfamc.zip"
    assert "test note" in output.read_text(encoding="utf-8")


def test_parse_accad_bvh_takes_reads_action_names_from_archives(tmp_path: Path) -> None:
    archive = tmp_path / "Male1_bvh.zip"
    with zipfile.ZipFile(archive, "w") as archive_file:
        archive_file.writestr("Male1_A1_Stand.bvh", "ROOT Hips")
        archive_file.writestr("Male1_B3_Walk.bvh", "ROOT Hips")

    records = parse_accad_bvh_takes(tmp_path)
    output = tmp_path / "takes.csv"
    write_accad_takes_csv(output, records)

    assert [(r.take_id, r.performer_id, r.action_description) for r in records] == [
        ("Male1_A1_Stand", "male1", "A1 Stand"),
        ("Male1_B3_Walk", "male1", "B3 Walk"),
    ]
    assert output.read_text(encoding="utf-8").splitlines()[0] == (
        "source_zip,filename,take_id,performer_id,action_description"
    )
