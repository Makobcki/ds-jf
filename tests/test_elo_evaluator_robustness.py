"""Tests for Elo rating calculations and model evaluation robustness."""

import pytest
import torch

from evaluation.human_eval.elo import EloRatingEngine
from evaluation.metrics.evaluator import MultiDimensionalEvaluator


def test_elo_invalid_outcome() -> None:
    """Verifies that invalid outcomes trigger a ValueError in Elo rating updates."""
    engine = EloRatingEngine()
    with pytest.raises(ValueError, match="Invalid outcome"):
        engine.update_ratings("model_a", "model_b", "invalid_outcome")


def test_elo_rating_differential_updates() -> None:
    """Verifies that winning against a higher rated opponent yields a larger rating increase.

    than winning against a lower rated opponent.
    """
    engine = EloRatingEngine(default_rating=1000.0, k_factor=32.0)

    # Setup ratings
    # model_weak has 800, model_mid has 1000, model_strong has 1200
    engine.ratings["weak"] = 800.0
    engine.ratings["mid"] = 1000.0
    engine.ratings["strong"] = 1200.0

    # 1. Mid wins against Weak
    engine_copy_1 = EloRatingEngine(default_rating=1000.0, k_factor=32.0)
    engine_copy_1.ratings = engine.ratings.copy()
    r_mid_win_weak, _ = engine_copy_1.update_ratings("mid", "weak", "A_wins")
    diff_mid_weak = r_mid_win_weak - 1000.0

    # 2. Mid wins against Strong
    engine_copy_2 = EloRatingEngine(default_rating=1000.0, k_factor=32.0)
    engine_copy_2.ratings = engine.ratings.copy()
    r_mid_win_strong, _ = engine_copy_2.update_ratings("mid", "strong", "A_wins")
    diff_mid_strong = r_mid_win_strong - 1000.0

    # Win against strong opponent should reward more points
    assert diff_mid_strong > diff_mid_weak, (
        f"Expected diff_mid_strong ({diff_mid_strong}) > diff_mid_weak ({diff_mid_weak})"
    )


def test_evaluator_batch_shapes() -> None:
    """Tests that MultiDimensionalEvaluator accepts different image shapes and batches."""
    evaluator = MultiDimensionalEvaluator(device="cpu")

    # 1. Standard batch
    imgs = torch.randn(4, 3, 64, 64)
    prompts = ["a", "b", "c", "d"]
    scores = evaluator.evaluate_batch(imgs, prompts)
    assert isinstance(scores["clip_fid"], float)
    assert scores["clip_fid"] >= 0.0

    # 2. Single image batch
    imgs_single = torch.randn(1, 3, 32, 32)
    scores_single = evaluator.evaluate_batch(imgs_single, ["a"])
    assert isinstance(scores_single["clip_fid"], float)
    assert scores_single["clip_fid"] >= 0.0
