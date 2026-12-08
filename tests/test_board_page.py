"""Owner review boards (learn/curation/board.py, learn/synth/v3_board.board_key): sections, counts, keys, export."""
from __future__ import annotations

import re
from pathlib import Path

from text2model_forge.learn.curation.board import write_board
from text2model_forge.learn.synth.v3_board import board_key


def test_cards_are_grouped_under_counted_sections_with_the_pass_share(tmp_path: Path) -> None:
    cards = [{"id": f"a{k}", "media": f"gifs/a{k}.gif", "title": "walk", "section": "walk_forward"} for k in range(3)]
    cards += [{"id": f"b{k}", "media": f"gifs/b{k}.gif", "title": "idle", "section": "idle"} for k in range(2)]
    page = write_board(tmp_path, cards, title="t", key="d7-characters:human", pass_share=20 / 24).read_text(encoding="utf-8")
    assert page.count('<h2 class="sec"') == 2 and page.count('class="grid"') == 2
    assert page.count('data-sec="walk_forward"') == 4                     # the heading and its three cards
    assert "const NEED=0.8333" in page and "Mark every undecided card Useful" in page
    assert ".decisions.json" in page and 'const KEY="d7-characters:human"' in page


def test_a_board_without_sections_still_has_one_grid(tmp_path: Path) -> None:
    page = write_board(tmp_path, [{"id": "x", "media": "x.gif"}], title="t").read_text(encoding="utf-8")
    assert page.count('class="grid"') == 1 and "<h2" not in page


def test_every_board_folder_has_its_own_key_and_d6_v3_keeps_its_old_ones() -> None:
    train = Path("C:/train")
    assert board_key(train / "d6-v3" / "quadruped", "quadruped") == "d6-v3:quadruped"      # decisions already made stay
    keys = {board_key(train / "d6-v3-fills" / "quadruped", "quadruped"), board_key(train / "d6-v3-fills" / "lizard", "quadruped"),
            board_key(train / "d7-characters" / "human", "humanoid"), board_key(train / "d6-v3" / "quadruped", "quadruped")}
    assert len(keys) == 4


def test_the_page_script_is_balanced(tmp_path: Path) -> None:
    page = write_board(tmp_path, [{"id": "x", "media": "x.gif", "section": "s"}], title="t").read_text(encoding="utf-8")
    script = re.search(r"<script>(.*)</script>", page, re.S).group(1)
    for a, b in ("()", "{}", "[]"):
        assert script.count(a) == script.count(b), (a, b)
