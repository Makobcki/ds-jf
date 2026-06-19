"""Unit tests for quality evaluation and Elo rating calculation engines."""

import torch

from evaluation.human_eval.elo import EloRatingEngine
from evaluation.metrics.evaluator import MultiDimensionalEvaluator


def test_elo_rating_engine() -> None:
    """Verifies that Elo rating calculations and updates operate correctly."""
    engine = EloRatingEngine(default_rating=1000.0, k_factor=32.0)

    # Initial rating check
    assert engine.get_rating("model_a") == 1000.0
    assert engine.get_rating("model_b") == 1000.0

    # Expected score check
    prob_a = engine.expected_score(1000.0, 1000.0)
    assert prob_a == 0.5

    # Update ratings: model_a wins
    r_a, r_b = engine.update_ratings("model_a", "model_b", "A_wins")
    assert r_a > 1000.0, f"Expected model_a rating to increase, got {r_a}"
    assert r_b < 1000.0, f"Expected model_b rating to decrease, got {r_b}"
    assert r_a + r_b == 2000.0, "Elo updates should be zero-sum"

    # Update ratings: tie
    r_a_tie, r_b_tie = engine.update_ratings("model_a", "model_b", "tie")
    # Since model_a had a higher rating, it should drop slightly on a tie, and model_b should rise
    assert r_a_tie < r_a
    assert r_b_tie > r_b


def test_multi_dimensional_evaluator() -> None:
    """Verifies MultiDimensionalEvaluator runs evaluation loops correctly."""
    evaluator = MultiDimensionalEvaluator()

    batch_size = 2
    images = torch.randn(batch_size, 3, 32, 32)
    prompts = ["a beautiful sunset", "a futuristic city"]

    scores = evaluator.evaluate_batch(images, prompts)
    assert "clip_fid" in scores
    assert "image_reward" in scores
    assert "hps_v2" in scores
    assert "dpg_bench_clip_proxy" in scores

    for k, v in scores.items():
        assert isinstance(v, (int, float)), f"Expected numeric score for {k}, got {type(v)}"

    dataset_scores = evaluator.evaluate_dataset("dummy_dir", prompts)
    assert "avg_clip_fid" in dataset_scores
    assert "avg_image_reward" in dataset_scores
    assert "avg_hps_v2" in dataset_scores
    assert "avg_dpg_bench_clip_proxy" in dataset_scores


def test_optional_inception_fid() -> None:
    """Verifies that MultiDimensionalEvaluator can compute inception_fid when requested."""
    evaluator = MultiDimensionalEvaluator(use_inception_fid=True)
    if not getattr(evaluator, "use_inception_fid", False):
        import pytest

        pytest.skip("torchmetrics not installed or initialization failed")

    batch_size = 2
    images = torch.randn(batch_size, 3, 32, 32)
    prompts = ["a beautiful sunset", "a futuristic city"]

    scores = evaluator.evaluate_batch(images, prompts)
    assert "inception_fid" in scores
    assert isinstance(scores["inception_fid"], (int, float))

    dataset_scores = evaluator.evaluate_dataset("dummy_dir", prompts)
    assert "avg_inception_fid" in dataset_scores
