import json

import pytest

from scripts.playback_report import digest, evidence


def test_offline_report_rejects_mixed_exports_and_unchecked_motion(tmp_path):
    build, verified, frames, engines = (tmp_path / name for name in ("build", "verified", "frames", "engines"))
    for directory in (build, verified, frames, engines, build / "review"):
        directory.mkdir()
    for name in ("asset", "actions", "in-place"):
        (build / f"{name}.glb").write_bytes(name.encode())
    source = digest(build / "asset.glb")
    comparison = build / "review" / "comparison.png"
    comparison.write_bytes(b"comparison")

    def save(path, **fields):
        path.write_text(json.dumps(fields), encoding="utf-8")

    save(build / "build.json", asset_sha256=source, source_sha256="raw", image_sha256="image")
    save(build / "review" / "review.json", comparison_sha256=digest(comparison), image_sha256="image",
         raw={"sha256": "raw"}, back_evidence="inferred")
    clip = dict(source_sha256=source, duration_s=2, phases=[{}, {}], blockers=[], sample_fps=240)
    save(verified / "review.json", playback=clip, blockers=[], asset_sha256=source)
    save(frames / "playback.json", source_sha256=source, duration_s=2)
    imports = [dict(passed=True, sourceSha256=source, sequence={"passed": True},
                    packageSha256=digest(build / f"{label}.glb")) for label in ("actions", "in-place")]
    save(engines / "imports.json", source_sha256=source, imports=imports)
    args = build, verified, frames, engines
    assert evidence(*args)[0] == source
    save(engines / "imports.json", source_sha256=source, imports=imports[:1]*2)
    with pytest.raises(ValueError, match="both imported"):
        evidence(*args)
    save(engines / "imports.json", source_sha256=source, imports=imports)
    save(verified / "review.json", playback=dict(clip, sample_fps=16), blockers=[], asset_sha256=source)
    with pytest.raises(ValueError, match="dense"):
        evidence(*args)
    save(verified / "review.json", playback=clip, blockers=[], asset_sha256=source)
    save(frames / "playback.json", source_sha256="stale", duration_s=2)
    with pytest.raises(ValueError, match="mixed"):
        evidence(*args)
