"""Prompt-pair datasets in anagrams/prompts.py and the committed CSV files."""
import os

import pytest

from anagrams.prompts import (
    CUSTOM_STYLES, CUSTOM_SUBJECTS, DATASETS, all_prompts, cifar_pairs, custom_pairs,
    dataset_path, load_pairs, write_pairs,
)

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def unordered(pairs):
    return {frozenset((p["subject_a"], p["subject_b"])) for p in pairs}


def test_cifar_has_every_pair_of_the_ten_classes_once():
    pairs = cifar_pairs()
    assert len(pairs) == 45
    assert len(unordered(pairs)) == 45
    assert len({p["pair_id"] for p in pairs}) == 45
    assert all(p["prompt_a"].startswith("a painting of ") for p in pairs)


def test_cifar_prompts_use_the_right_article():
    prompts = {p["prompt_a"] for p in cifar_pairs()} | {p["prompt_b"] for p in cifar_pairs()}
    assert "a painting of an airplane" in prompts
    assert "a painting of an automobile" in prompts
    assert "a painting of a truck" in prompts
    assert len(prompts) == 10


def test_custom_set_has_fifty_distinct_pairs_of_two_different_subjects():
    pairs = custom_pairs()
    assert len(pairs) == 50
    assert len(unordered(pairs)) == 50
    for p in pairs:
        assert p["subject_a"] != p["subject_b"]
        assert p["style"] in CUSTOM_STYLES
        assert {p["subject_a"], p["subject_b"]} <= set(CUSTOM_SUBJECTS)
        assert p["prompt_a"] == f"{p['style']} {p['subject_a']}"


def test_custom_set_is_deterministic_and_avoids_cifar_classes():
    assert custom_pairs() == custom_pairs()
    assert custom_pairs(seed=1) != custom_pairs()
    cifar_subjects = {s for p in cifar_pairs() for s in (p["subject_a"], p["subject_b"])}
    assert not cifar_subjects & set(CUSTOM_SUBJECTS)


@pytest.mark.parametrize("name", sorted(DATASETS))
def test_committed_csv_matches_the_generator(name):
    """Fails if someone edits a CSV by hand or changes the lists without regenerating."""
    expected = {p["pair_id"]: p for p in DATASETS[name]()}
    assert load_pairs(dataset_path(name, os.path.join(REPO, "prompts"))) == expected


def test_csv_round_trips(tmp_path):
    path = str(tmp_path / "pairs.csv")
    write_pairs(cifar_pairs(), path)
    assert list(load_pairs(path).values()) == cifar_pairs()


def test_load_pairs_rejects_other_files(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("a,b\n1,2\n")
    with pytest.raises(ValueError):
        load_pairs(str(path))


def test_all_prompts_includes_subjects_and_the_empty_prompt():
    prompts = all_prompts(cifar_pairs())
    assert "" in prompts
    assert "an airplane" in prompts
    assert "a painting of an airplane" in prompts
    assert len(prompts) == 10 + 10 + 1
