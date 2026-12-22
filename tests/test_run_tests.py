"""The runner has to find the tests a change can break, and to share the work evenly."""

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def runner():
    spec = importlib.util.spec_from_file_location("run_tests", ROOT / "scripts" / "run_tests.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_a_change_leads_to_the_tests_that_load_it(runner):
    def names(*changed):
        return {path.stem for path in runner.reached({ROOT / name for name in changed})}

    language = "src/text2model_forge/asset_language/"
    scenery = names(language + "scenery.py")
    # The kit loads it inside a function, only when a set asks for it.
    assert {"test_scenery", "test_diorama"} <= scenery and "test_studio" not in scenery and len(scenery) < 20
    assert len(names(language + "program.py")) > 5 * len(scenery)
    assert "test_program_sprites" in names("resources/blender/render_program_sprites.py")
    assert "test_motion_deliver" in names("resources/training/forge_motion/deliver.py")
    assert names("tests/test_scenery.py") == {"test_scenery"} and names("docs/a page.md") == {"test_run_tests"}


def test_the_slowest_files_go_to_different_processes(runner):
    files = [Path(f"test_{name}.py") for name in "abcdef"]
    seconds = {"test_a.py": 60, "test_b.py": 50, "test_c.py": 30, "test_d.py": 25}
    made = runner.shares(files, 3, seconds)
    assert sorted(path for share in made for path in share) == files
    assert not any({"test_a.py", "test_b.py"} <= {path.name for path in share} for share in made)
    assert max(sum(seconds.get(path.name, 30) for path in share) for share in made) <= 90
    assert len(runner.shares(files[:2], 8, {})) == 2
