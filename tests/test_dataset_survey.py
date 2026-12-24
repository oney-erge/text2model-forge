"""The training-data survey (``learn.dataset_survey``, ``resources/registry/datasets.json``)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from text2model_forge.learn import dataset_survey as ds

# Real clauses, quoted on 5 December 2026.
MIXAMO = ("You may not use the Services, Software, or Content to directly or indirectly create, train, test, or "
          "otherwise improve any machine learning algorithms or artificial intelligence systems.")
AMASS = ("Any other use, in particular any use for commercial purposes, is prohibited. This license also prohibits "
         "the use of the Dataset to train methods/algorithms/neural networks/etc. for commercial use of any kind.")
PIXABAY = "Pixabay content, including AI-generated content, can't be used to train machine learning models."
CC_BY = "This work is licensed under a Creative Commons Attribution 4.0 International License."
CC_BY_NC = "Licensed under the Creative Commons Attribution-NonCommercial 4.0 International License (CC BY-NC 4.0)."
SFU = "This dataset of motions is free for research purposes. The data cannot be used for commercial products or resale."


@pytest.mark.parametrize(("text", "flag", "verdict"), [
    (MIXAMO, "ml_restriction", "no"),
    (AMASS, "ml_restriction", "no"),
    (PIXABAY, "ml_restriction", "no"),
    (CC_BY, "permissive", "yes"),
    (CC_BY_NC, "noncommercial", "research-only"),
    (SFU, "research_only", "research-only"),
])
def test_scan_finds_the_clause_that_matters(text: str, flag: str, verdict: str) -> None:
    flags = ds.scan_terms(text)
    assert flag in flags, flags
    assert ds.suggest_verdict(flags) == verdict


def test_non_commercial_text_is_never_called_permissive() -> None:
    assert "permissive" not in ds.scan_terms(CC_BY_NC)
    assert "ml_mention" in ds.scan_terms("You may use the data to train machine learning models.")
    assert "ml_restriction" not in ds.scan_terms("You may use the data to train machine learning models.")


@pytest.mark.parametrize(("tag", "hint"), [
    ("cc-by-4.0", "yes"), ("cc0-1.0", "yes"), ("mit", "yes"), ("cc-by-nc-sa-4.0", "research-only"),
    ("cc-by-nc-4.0", "research-only"), ("cc-by-nd-4.0", "ask"), ("other", "ask"), (None, None),
])
def test_licence_tag_hints(tag, hint) -> None:
    assert ds.licence_tag_hint(tag) == hint


def test_review_flags_stricter_terms_and_opportunities_only() -> None:
    assert ds.needs_review("yes", "no") and ds.needs_review("per-item", "research-only")
    assert ds.needs_review("ask", "yes")          # a licence we hoped for turned up
    assert not ds.needs_review("yes", "ask")      # custom wording, nothing found: no noise
    assert not ds.needs_review("no", "research-only")


class FakeWeb:
    """Serves canned responses by URL prefix and records requests."""

    def __init__(self, routes: dict[str, tuple[int, str]]):
        self.routes, self.seen = routes, []

    def __call__(self, url: str, headers: dict[str, str]) -> tuple[int, str]:
        self.seen.append(url)
        for prefix, response in self.routes.items():
            if url.startswith(prefix):
                return response
        return 404, ""


def test_refresh_measures_and_screens_without_touching_the_verdict(monkeypatch) -> None:
    monkeypatch.setattr(ds.time, "sleep", lambda _: None)
    web = FakeWeb({
        "https://huggingface.co/api/datasets/org/set": (200, json.dumps(
            {"downloads": 1234, "likes": 7, "gated": True, "tags": ["license:cc-by-nc-4.0"]})),
        "https://huggingface.co/datasets/org/set/raw": (200, CC_BY_NC),
        "https://api.github.com/repos/org/code": (200, json.dumps({"stargazers_count": 3400,
                                                                     "license": {"spdx_id": "MIT"}})),
        "https://raw.githubusercontent.com/org/code": (200, "Code is MIT. " + AMASS),
        "https://example.org/terms": (200, "<html><body><p>" + SFU + "</p></body></html>"),
        "https://api.crossref.org": (200, json.dumps({"message": {"items": [{"title": ["A Dataset of Motions"], "is-referenced-by-count": 812}]}})),
        "https://api.semanticscholar.org": (200, json.dumps({"data": [
            {"title": "A Dataset of Motions", "citationCount": 812, "year": 2021}]})),
    })
    entry = {"id": "x", "verdict": "yes", "hf": "org/set", "github": "org/code",
             "licence_url": "https://example.org/terms", "paper": "A dataset of motions"}
    auto = ds.refresh_entry(entry, web, today="2026-12-05")
    assert entry["verdict"] == "yes", "a human verdict is never changed"
    assert auto["citations"] == 812 and auto["hf"]["downloads"] == 1234 and auto["github"]["stars"] == 3400
    assert auto["licence_tag"] == "cc-by-nc-4.0"
    assert auto["suggested"] == "no" and auto["needs_review"]
    assert ds.popularity(entry) == "812 cites, 1.2k HF dl/mo, ★3.4k"
    # A later refresh that sees another licence tag says so.
    web.routes["https://huggingface.co/api/datasets/org/set"] = (200, json.dumps({"tags": ["license:cc-by-4.0"]}))
    assert any("licence tag changed" in note for note in ds.refresh_entry(entry, web)["notes"])


def test_pdf_licences_are_noted_not_scanned() -> None:
    entry = {"id": "m", "verdict": "no", "licence_url": "https://example.org/terms.pdf"}
    auto = ds.refresh_entry(entry, FakeWeb({}), with_citations=False)
    assert "PDF" in auto["notes"][0] and not auto["needs_review"]


def test_discover_lists_only_unknown_datasets_and_keeps_first_seen(monkeypatch) -> None:
    monkeypatch.setattr(ds.time, "sleep", lambda _: None)
    web = FakeWeb({
        "https://huggingface.co/api/datasets?": (200, json.dumps([
            {"id": "known/set", "downloads": 9, "tags": []},
            {"id": "new/mocap", "downloads": 500, "likes": 3, "tags": ["license:cc-by-4.0"]}])),
        "https://api.github.com/search/repositories": (200, json.dumps({"items": [
            {"full_name": "someone/motion-data", "html_url": "https://github.com/someone/motion-data",
             "stargazers_count": 42, "license": {"spdx_id": "NOASSERTION"}, "description": "mocap"}]})),
    })
    registry = {"datasets": [{"id": "k", "hf": "known/set"}],
                "discovered": [{"id": "hf:new/mocap", "first_seen": "2026-11-01"}]}
    found = {d["id"]: d for d in ds.discover(registry, web, log=lambda _: None)}
    assert set(found) == {"hf:new/mocap", "gh:someone/motion-data"}
    assert found["hf:new/mocap"]["hint"] == "yes" and found["hf:new/mocap"]["first_seen"] == "2026-11-01"
    assert found["gh:someone/motion-data"]["licence_tag"] is None


def test_render_writes_between_markers_only(tmp_path: Path) -> None:
    registry = ds.load()
    document = tmp_path / "survey.md"
    document.write_text(f"# Head\n\nkept\n\n{ds.TABLE_START}\nold\n{ds.TABLE_END}\n\n## Tail\n\nkept too\n", "utf-8")
    ds.render(registry, document)
    text = document.read_text("utf-8")
    assert text.startswith("# Head\n\nkept") and text.rstrip().endswith("kept too") and "\nold\n" not in text
    assert "### Human motion" in text and "⛔ No" in text and "[CMU Graphics Lab Motion Capture Database]" in text


def test_the_registry_is_consistent() -> None:
    registry = ds.load()
    rows = registry["datasets"]
    assert len({r["id"] for r in rows}) == len(rows)
    for r in rows:
        assert r["verdict"] in registry["verdicts"] and r["verdict"] in ds.VERDICT_LABELS, r["id"]
        assert r["fit"] in registry["fits"] and r["group"] in registry["groups"], r["id"]
        assert r["why"] and r["licence"] and r["size"], r["id"]
    by_id = {r["id"]: r for r in rows}
    # The owner's rule (5 December): data whose terms bar ML training is never used.
    for excluded in ("mixamo", "amass", "humanml3d", "deformingthings4d", "pexels", "pixabay", "mocaponline"):
        assert by_id[excluded]["verdict"] == "no", excluded
    for in_use in ("cmu-mocap", "accad"):
        assert by_id[in_use]["verdict"] == "yes"


@pytest.mark.parametrize("text", [
    "So we carefully split the dataset to make sure that the music in the training set does not overlap.",
    "ZeroEGGS turns speech audio into gesture animation, including styles it never saw in training.",
    "We also filtered out 31 broken models in the training dataset which do not affect the final model.",
    "The trainer section controls GPU usage (multi-node training is not tested).",
])
def test_ordinary_training_talk_is_not_a_licence_ban(text: str) -> None:
    assert "ml_restriction" not in ds.scan_terms(text)


def test_an_acknowledged_suggestion_stops_flagging(monkeypatch) -> None:
    web = FakeWeb({"https://example.org/t": (200, CC_BY_NC)})
    entry = {"id": "a", "verdict": "yes", "licence_url": "https://example.org/t"}
    assert ds.refresh_entry(entry, web, with_citations=False)["needs_review"]
    entry["reviewed"] = {"suggested": "research-only"}
    assert not ds.refresh_entry(entry, web, with_citations=False)["needs_review"]
    entry["scan"] = False
    assert "not scanned" in ds.refresh_entry(entry, web, with_citations=False)["notes"][0]


def test_citations_come_from_a_title_match_only(monkeypatch) -> None:
    monkeypatch.setattr(ds.time, "sleep", lambda _: None)
    monkeypatch.delenv("OPENALEX_API_KEY", raising=False)
    web = FakeWeb({"https://api.crossref.org/works": (200, json.dumps({"message": {"items": [
        {"title": ["Something Else Entirely"], "is-referenced-by-count": 9999},
        {"title": ["Robust Motion In-Betweening"], "is-referenced-by-count": 321}]}}))})
    assert ds.citations(web, "Robust motion in-betweening") == 321
    assert not any("openalex" in url for url in web.seen), "OpenAlex needs a key now"
    assert ds.citations(FakeWeb({}), "Robust motion in-betweening") is None
