"""D8's projection-time surface repairs (docs/plan.md N.4 item 5): recolor_part, fill_hidden, exclude_region."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "resources" / "adapters"))

import surface_edit_ops as ops  # noqa: E402
from text2model_forge.anchors import ConceptAnchors, PartAnchor  # noqa: E402
from text2model_forge.studio_models import validate_stage_overrides  # noqa: E402
from text2model_forge.surface_edits import anchored_requirements, build_surface_edits, requested  # noqa: E402


def _grid(n: int = 21):
    """A flat n x n vertex grid in the X-Z plane (facing -Y), with its edges."""
    xs, zs = np.meshgrid(np.linspace(-1, 1, n), np.linspace(0, 2, n))
    positions = np.stack([xs.ravel(), np.zeros(n * n), zs.ravel()], axis=1)
    edges = [(r * n + c, r * n + c + 1) for r in range(n) for c in range(n - 1)]
    edges += [(r * n + c, (r + 1) * n + c) for r in range(n - 1) for c in range(n)]
    return positions, np.array(edges)


def test_a_concept_box_lands_where_the_registration_put_the_concept() -> None:
    # A 1000 x 800 concept whose subject spans x 100..900, y 0..800, scaled by 0.5 and pasted at (20, 30).
    box = ops.map_box([500, 500, 600, 750], (1000, 800), (100, 0, 900, 800), 0.5, (20, 30))
    np.testing.assert_allclose(box, [(500 - 100) * 0.5 + 20, 400 * 0.5 + 30, (600 - 100) * 0.5 + 20, 600 * 0.5 + 30])
    xy = np.array([[230.0, 240.0], [10.0, 10.0], [np.nan, np.nan]])
    assert ops.in_box(xy, box).tolist() == [True, False, False]


def test_recolor_moves_only_the_parts_own_pixels_and_blends_the_edge() -> None:
    positions, edges = _grid()
    count = len(positions)
    colors = np.tile([0.5, 0.2, 0.6, 1.0], (count, 1))                     # the paint: purple everywhere
    xy = np.stack([(positions[:, 0] + 1) * 50, (2 - positions[:, 2]) * 50], axis=1)   # a 100 x 100 "image"
    concept = np.tile([0.2, 0.2, 0.9], (count, 1))                         # the concept: blue around ...
    cork = (np.abs(positions[:, 0]) <= 0.3) & (positions[:, 2] >= 1.4)
    concept[cork] = [0.45, 0.30, 0.15]                                     # ... a brown cork at the top
    box = np.array([20.0, 0.0, 80.0, 50.0])                                # the anchor box: the top middle
    out, size = ops.recolor_region(colors, xy, np.ones(count, bool), concept, box, (115, 77, 38), strength=1.0,
                                   tolerance=18.0, edges=edges)
    assert size == int(cork.sum())
    np.testing.assert_allclose(out[cork, :3], np.tile(np.array([115, 77, 38]) / 255, (cork.sum(), 1)))
    inside_box_not_cork = ops.in_box(xy, box) & ~cork
    ring = np.zeros(count, bool)
    ring[edges[cork[edges[:, 0]], 1]] = True
    ring[edges[cork[edges[:, 1]], 0]] = True
    ring &= ~cork
    assert np.allclose(out[ring, :3], 0.5 * colors[ring, :3] + 0.5 * np.array([115, 77, 38]) / 255)
    far = inside_box_not_cork & ~ring
    np.testing.assert_allclose(out[far], colors[far])                     # blue-concept pixels in the box stay
    with pytest.raises(ValueError):
        ops.recolor_region(colors, xy, np.ones(count, bool), concept, box, (0, 0, 0), strength=1.5, tolerance=18)


def test_hidden_surface_fills_from_the_mirror_side_or_grows_from_neighbours() -> None:
    positions, edges = _grid()
    colors = np.tile([0.0, 0.0, 0.0, 1.0], (len(positions), 1)).astype(float)
    left = positions[:, 0] > 0
    colors[left, :3] = [0.9, 0.1, 0.1]
    colors[~left, :3] = [0.1, 0.1, 0.9]
    covered = ~((positions[:, 0] < -0.5) & (positions[:, 2] > 1.0))          # a hidden patch on the right side
    mirrored = ops.fill_hidden(colors, covered, "symmetry", positions=positions)
    np.testing.assert_allclose(mirrored[~covered, :3], np.tile([0.9, 0.1, 0.1], ((~covered).sum(), 1)))
    grown = ops.fill_hidden(colors, covered, "growth", edges=edges)
    np.testing.assert_allclose(grown[~covered, :3], np.tile([0.1, 0.1, 0.9], ((~covered).sum(), 1)), atol=1e-9)
    mean = ops.fill_hidden(colors, covered, "mean")
    np.testing.assert_allclose(mean[~covered, :3], np.tile(colors[covered, :3].mean(0), ((~covered).sum(), 1)))
    np.testing.assert_allclose(grown[covered], colors[covered])            # seen colours never change


def test_exclusion_takes_the_concept_out_of_the_box() -> None:
    xy = np.array([[10.0, 10.0], [60.0, 60.0], [np.nan, np.nan]])
    assert ops.exclusion_mask(xy, [np.array([50.0, 50.0, 70.0, 70.0])]).tolist() == [False, True, False]


def _anchors() -> ConceptAnchors:
    return ConceptAnchors(image_sha256="a" * 64, cutout_sha256="b" * 64, parts=[
        PartAnchor(subject="cork", requirement_ids=["req_color_cork_brown"], status="located", box=(400, 50, 600, 200),
                   dominant_rgb=(115, 77, 38)),
        PartAnchor(subject="label", requirement_ids=["req_material_label"], status="located", box=(300, 400, 700, 600)),
        PartAnchor(subject="handle", requirement_ids=["req_color_handle_red"], status="unavailable")])


def test_overrides_resolve_against_the_located_anchors_only() -> None:
    edits = requested({"surface_recolor": [{"requirement_id": "req_color_cork_brown", "strength": 0.8, "tolerance": 18}],
                       "surface_exclude": [{"requirement_id": "req_material_label"}], "surface_fill_hidden": "growth"})
    built = build_surface_edits(edits, _anchors())
    assert built == {"fill_hidden": "growth", "exclude": [{"requirement_id": "req_material_label", "box": [300, 400, 700, 600]}],
                     "recolor": [{"requirement_id": "req_color_cork_brown", "box": [400, 50, 600, 200], "rgb": [115, 77, 38],
                                  "strength": 0.8, "tolerance": 18.0}]}
    with pytest.raises(ValueError, match="no located anchor"):
        build_surface_edits(requested({"surface_recolor": [{"requirement_id": "req_color_handle_red"}]}), _anchors())
    with pytest.raises(ValueError, match="no located anchor with a colour"):
        build_surface_edits(requested({"surface_recolor": [{"requirement_id": "req_material_label"}]}), _anchors())
    assert anchored_requirements(_anchors(), with_colour=True) == {"req_color_cork_brown"}
    assert requested({"seed": 3}) is None


@pytest.mark.parametrize("bad", [
    {"surface_recolor": [{"requirement_id": "req_x", "strength": 2.0}]},
    {"surface_fill_hidden": "paint_everything"},
    {"surface_exclude": [{"requirement_id": ""}]},
    {"surface_recolor": [{"requirement_id": f"req_{n}"} for n in range(4)]},
])
def test_malformed_repair_overrides_are_refused_at_decision_time(bad) -> None:
    with pytest.raises(ValueError, match="surface repair overrides"):
        validate_stage_overrides(bad)


def test_the_optimizer_maps_each_repair_to_overrides_with_its_target(tmp_path: Path) -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from test_stage_optimizer import ScriptedClient, _card, ask, optimizer, proposal_payload

    from text2model_forge.stage_optimizer import CATALOGS, _op_id

    assert {"surface.recolor_part", "surface.fill_hidden", "surface.exclude_region"} <= {
        _op_id(op) for op in CATALOGS["D8"].operations}
    card = {**_card("req_color_cork_brown"), "stage": "D8",
            "options": [{"operation": "surface.recolor_part", "for_check": "req_color_cork_brown", "cause": "paint drift",
                         "record": "no recorded outcome yet"}]}
    client = ScriptedClient(proposal_payload({"op": "surface.recolor_part", "strength": 0.9, "tolerance": 20},
                                             root_cause="wrong_color", target_check="req_color_cork_brown"))
    proposal = ask(optimizer(tmp_path, client), stage_id="D8", card=card, current_settings={})
    assert proposal.overrides == {"surface_recolor": [{"requirement_id": "req_color_cork_brown", "strength": 0.9,
                                                       "tolerance": 20.0}], "surface_reuse_paint": True}
    validate_stage_overrides(proposal.overrides)
    assert "CHOSEN SKILL (surface.recolor_part)" in client.calls[0]["messages"][0]["content"][0]["text"]


def test_a_repair_attempt_starts_from_the_previous_attempts_paint(tmp_path: Path) -> None:
    """Each D8 attempt bakes into its own folder; a projection-time repair copies the latest earlier paint in, so the
    bake's cache can reuse it instead of repainting (pre-commit review, 6 December)."""
    from text2model_forge.studio_pipeline import StudioCoordinator

    first = tmp_path / "D8_surface" / "iteration-01" / "production"
    (first / "work" / "views").mkdir(parents=True)
    (first / "surface_provenance.json").write_text("{}", encoding="utf-8")
    (first / "work" / "views.json").write_text("{}", encoding="utf-8")
    (first / "work" / "views" / "painted_00.png").write_bytes(b"png")
    third = tmp_path / "D8_surface" / "iteration-03"
    seeded = StudioCoordinator._seed_previous_paint(third, third / "production")
    assert seeded == first and (third / "production" / "work" / "views" / "painted_00.png").read_bytes() == b"png"
    assert StudioCoordinator._seed_previous_paint(third, third / "production") is None      # never overwrites
    lone = tmp_path / "other" / "iteration-01"
    assert StudioCoordinator._seed_previous_paint(lone, lone / "production") is None        # nothing earlier
