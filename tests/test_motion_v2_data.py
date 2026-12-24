"""T2 v2's data side (no torch): families, per-family root statistics, joint dropout, prompt tokens, known frames."""
from __future__ import annotations

import numpy as np
import pytest
from motion_v2_support import TOKENS, WINDOW, spider, tree, write_cache

from forge_motion.data import WindowDataset, collate, compute_stats, load_stats, normalize, select_joints  # noqa: E402
from forge_motion.families import FAMILIES, family_index  # noqa: E402
from forge_motion.features import CHANNELS  # noqa: E402
from text2model_forge.learn.curation.taxonomy import FAMILY_SUBJECT  # noqa: E402


def test_the_family_tokens_are_the_taxonomys_families_and_an_unknown_one_is_other() -> None:
    assert set(FAMILIES) == set(FAMILY_SUBJECT)
    assert FAMILIES[-1] == "other"            # a checkpoint indexes by position: only ever append; "other" stays last
    assert family_index("quadruped") == FAMILIES.index("quadruped")
    assert family_index(None) == family_index("a mythical thing") == len(FAMILIES) - 1


def _leaves(parents: list[int]) -> list[int]:
    return [j for j in range(len(parents)) if j not in parents]


def test_joint_dropout_keeps_the_root_the_spine_and_every_end_effector_when_they_fit() -> None:
    parents = spider(legs=6, segments=3, toes=8)                    # 69 joints
    graph, depth = tree(parents)
    kept = select_joints(graph, 0, 68, np.random.default_rng(0))
    assert len(kept) == 68 and 0 in kept and set(_leaves(parents)) <= set(kept)
    assert 1 not in kept                                            # the one joint that is neither root, spine nor end effector


def test_joint_dropout_without_room_keeps_the_spine_and_samples_the_end_effectors() -> None:
    parents = spider(legs=6, segments=3, toes=8)
    graph, depth = tree(parents)
    leaves = set(_leaves(parents))
    spine = set(range(len(parents))) - leaves - {0, 1}              # the limb chains that lead to branching joints
    first = select_joints(graph, 0, 30, np.random.default_rng(1))
    second = select_joints(graph, 0, 30, np.random.default_rng(2))
    for kept in (first, second):
        assert len(kept) == 30 and 0 in kept and spine <= set(kept)
    assert set(first) != set(second)                                # a different random share of end effectors each time
    assert list(first) == sorted(first)                             # joints stay in skeleton order


def test_a_small_skeleton_is_kept_whole() -> None:
    graph, depth = tree(spider(legs=2, segments=3, toes=2))
    assert list(select_joints(graph, 0, 64, np.random.default_rng(0))) == list(range(len(depth)))


def test_root_statistics_per_family_normalise_each_family_on_its_own_scale(tmp_path) -> None:
    clips = ([{"split": "train", "family": "quadruped", "caption": "a", "root_offset": 1.0}] * 40
             + [{"split": "train", "family": "bird", "caption": "b", "root_offset": 5.0}] * 40
             + [{"split": "train", "family": "serpent", "caption": "c", "root_offset": 9.0}] * 3)
    write_cache(tmp_path, parents=spider(2, 3, 2), clips=clips)
    summary = compute_stats(tmp_path, family_root=True)
    assert summary["separate_root"] and set(summary["family_root"]) == {"quadruped", "bird"}   # 3 serpent windows: too few
    stats = load_stats(tmp_path)
    assert set(stats["family_root"]) == {"quadruped", "bird"}
    assert np.allclose(stats["family_root"]["quadruped"][0][6:9], 1.0, atol=0.3)
    assert np.allclose(stats["family_root"]["bird"][0][6:9], 5.0, atol=0.3)
    window = np.zeros((WINDOW, 2, CHANNELS), np.float32)
    window[:, 0, 6:9] = 5.0                                                    # a bird's root at its own mean
    assert np.abs(normalize(window, stats, 0, "bird")[:, 0, 6:9]).max() < 0.5
    assert normalize(window, stats, 0, "quadruped")[:, 0, 6:9].min() > 2.0     # but far from a quadruped's
    assert np.array_equal(normalize(window, stats, 0, "serpent"), normalize(window, stats, 0, None))   # shared fallback
    assert np.array_equal(normalize(window, stats, 0, "other"), normalize(window, stats, 0))


def test_a_cache_without_family_statistics_normalises_as_before(tmp_path) -> None:
    write_cache(tmp_path, parents=spider(2, 3, 2), clips=[{"split": "train", "family": "bird", "caption": "a"}] * 5)
    compute_stats(tmp_path, separate_root=True)
    stats = load_stats(tmp_path)
    assert "family_root" not in stats
    window = np.ones((WINDOW, 2, CHANNELS), np.float32)
    assert np.array_equal(normalize(window, stats, 0, "bird"), normalize(window, stats, 0))


def test_v2_items_carry_prompt_tokens_family_loop_a_known_prefix_and_dropped_joints(tmp_path) -> None:
    parents = spider(legs=6, segments=3, toes=8)                    # 69 joints, over the 64-joint budget
    clips = [{"split": "train", "family": "quadruped", "caption": "a quadruped trots", "loop": True},
             {"split": "val", "family": "quadruped", "caption": "a quadruped trots", "loop": True}]
    write_cache(tmp_path, parents=parents, clips=clips)
    compute_stats(tmp_path)
    train = WindowDataset(tmp_path, split="train", v2=True, known_probability=1.0, text_dropout=0.0)
    item = train[0]
    assert train.joints_used(train.clips[0]) == 64
    assert item["x"].shape == (WINDOW, 64, CHANNELS)
    assert item["skeleton"].shape[0] == item["names"].shape[0] == item["graph"].shape[0] == item["graph"].shape[1] == 64
    assert (item["skeleton"][:, 6] == 0).sum() == 1                 # the root survives
    assert item["family"] == family_index("quadruped") and item["loop"] == 1.0
    assert item["text_tokens"].shape == (TOKENS, 512) and 3 <= item["text_token_mask"].sum() <= 5
    assert not item["text_tokens"][int(item["text_token_mask"].sum()):].any()           # padding is zeros
    assert item["known"][0] == 1 and item["known"][-1] == 0 and 1 <= item["known"].sum() <= WINDOW // 2

    validation = WindowDataset(tmp_path, split="val", v2=True, known_probability=1.0)    # evaluated like inference
    held = validation[0]
    assert held["x"].shape[1] == 69 and validation.joints_used(validation.clips[0]) == 69 and held["known"].sum() == 0


def test_a_dropped_prompt_leaves_no_tokens_and_v1_items_are_unchanged(tmp_path) -> None:
    write_cache(tmp_path, parents=spider(6, 3, 8), clips=[{"split": "train", "family": "quadruped", "caption": "a"}])
    compute_stats(tmp_path)
    dropped = WindowDataset(tmp_path, split="train", v2=True, text_dropout=1.0)[0]
    assert dropped["has_text"] == 0.0 and not dropped["text_tokens"].any() and not dropped["text_token_mask"].any()
    plain = WindowDataset(tmp_path, split="train")[0]
    assert plain["x"].shape[1] == 69 and not {"text_tokens", "family", "loop", "known"} & set(plain)


def test_v2_needs_the_token_cache_and_says_how_to_make_it(tmp_path) -> None:
    write_cache(tmp_path, parents=spider(2, 3, 2), clips=[{"split": "train", "family": "bird", "caption": "a"}])
    compute_stats(tmp_path)
    (tmp_path / "caption_tokens.npy").unlink()
    with pytest.raises(FileNotFoundError, match="embed-tokens"):
        WindowDataset(tmp_path, split="train", v2=True)


def test_collate_stacks_the_v2_inputs(tmp_path) -> None:
    write_cache(tmp_path, parents=spider(6, 3, 8), clips=[{"split": "train", "family": "bird", "caption": "a", "loop": True}] * 2)
    compute_stats(tmp_path)
    dataset = WindowDataset(tmp_path, split="train", v2=True, known_probability=1.0)
    batch = collate([dataset[0], dataset[1]])
    assert batch["text_tokens"].shape == (2, TOKENS, 512) and batch["text_token_mask"].shape == (2, TOKENS)
    assert batch["family"].dtype == np.int64 and list(batch["family"]) == [family_index("bird")] * 2
    assert list(batch["loop"]) == [1.0, 1.0] and batch["known"].shape == (2, WINDOW)
    assert batch["x"].shape == (2, WINDOW, 64, CHANNELS) and batch["joint_mask"].shape == (2, 64)


def test_persona_captions_stand_in_for_the_caption_in_training_and_never_in_validation(tmp_path) -> None:
    parents = spider(legs=2, segments=2, toes=0)
    clips = [{"split": "train", "family": "humanoid", "caption": "a person walks", "persona_captions": ["an ogre lumbers"]},
             {"split": "val", "family": "humanoid", "caption": "a person walks", "persona_captions": ["an ogre lumbers"]}]
    write_cache(tmp_path, parents=parents, clips=clips)
    compute_stats(tmp_path)
    captions = np.load(tmp_path / "captions.npz")
    embedding = {str(t): e for t, e in zip(captions["texts"], captions["embeddings"])}
    always = WindowDataset(tmp_path, split="train", text_dropout=0.0, persona_probability=1.0)[0]
    never = WindowDataset(tmp_path, split="train", text_dropout=0.0, persona_probability=0.0)[0]
    held = WindowDataset(tmp_path, split="val", persona_probability=1.0)[0]
    assert np.allclose(always["text"], embedding["an ogre lumbers"])
    assert np.allclose(never["text"], embedding["a person walks"])
    assert np.allclose(held["text"], embedding["a person walks"])


def test_m4_ablations_skip_datasets_and_run_without_personas_or_props() -> None:
    from forge_motion.go import RECIPES, chosen_datasets

    datasets = RECIPES["t2-any"]["datasets"]
    fills = [d for d in datasets if "d6-v3-fills" in d]
    assert len(fills) == 8                                   # no arthropod fill: the spider turn was dropped (11D)
    assert "train/d6-v3-fills/arthropod" not in datasets
    assert chosen_datasets(datasets, "d6-v3-fills") == [d for d in datasets if d not in fills]
    assert chosen_datasets(datasets, "") == datasets
    assert "train/d7-characters/floating" not in chosen_datasets(datasets, "d6-v3-fills, d7-characters/floating")
    assert "train/forge-curation-20261208-v1/review-corpus" in datasets                 # the intake joined M4 (11E)
    assert "train/forge-curation-20261208-v1/review-corpus" not in chosen_datasets(datasets, "review-corpus")
    with pytest.raises(SystemExit):
        chosen_datasets(datasets, "train")
