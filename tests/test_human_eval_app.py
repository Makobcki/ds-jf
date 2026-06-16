"""Tests for the human evaluation assessor web application."""

import contextlib
import os
import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from evaluation.human_eval.app import app


@pytest.fixture
def temp_env():
    """Sets up a temporary directory with mock images and DB path."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        db_path = tmp_path / "test_eval.db"
        image_dir = tmp_path / "test_images"
        image_dir.mkdir()

        # Create dummy images for two models and a few prompts
        # Pattern: {model_name}_{idx}_{prompt_clean}.png
        models = ["model_a", "model_b"]
        for idx in range(3):
            for model in models:
                img_path = image_dir / f"{model}_{idx}_prompt_{idx}.png"
                with open(img_path, "wb") as f:
                    # Just write dummy bytes to pretend it's a PNG
                    f.write(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR...")

        with (
            patch("evaluation.human_eval.app.DB_PATH", db_path),
            patch("evaluation.human_eval.app.DEFAULT_IMAGE_DIR", image_dir),
            patch.dict(os.environ, {"HUMAN_EVAL_IMAGE_DIR": str(image_dir)}),
        ):
            # Re-initialize DB and scan images for the test
            from evaluation.human_eval.app import discover_models_and_images, init_db

            init_db()
            discover_models_and_images(image_dir)
            yield client

            # Clean up db connection / file
            if db_path.exists():
                with contextlib.suppress(Exception):
                    db_path.unlink()


client = TestClient(app)


def test_serve_index(temp_env) -> None:
    """Verifies that the root URL serves the HTML index page."""
    response = client.get("/")
    assert response.status_code == 200
    assert "Human Evaluation Assessor" in response.text
    assert "<html" in response.text


def test_api_stats(temp_env) -> None:
    """Verifies the stats API returns correct initial count."""
    response = client.get("/api/stats")
    assert response.status_code == 200
    data = response.json()
    assert "total_votes" in data
    assert "total_models" in data
    assert data["total_models"] == 2
    assert data["total_votes"] == 0


def test_api_next_comparison_and_vote(temp_env) -> None:
    """Verifies the pairwise comparison flow and voting logic."""
    # 1. Get next comparison
    response = client.get("/api/next_comparison")
    assert response.status_code == 200
    data = response.json()
    assert "match_id" in data
    assert "prompt" in data
    assert "left_image_url" in data
    assert "right_image_url" in data

    match_id = data["match_id"]

    # Verify image endpoints return 200
    res_img_l = client.get(data["left_image_url"])
    assert res_img_l.status_code == 200

    res_img_r = client.get(data["right_image_url"])
    assert res_img_r.status_code == 200

    # 2. Submit vote
    vote_res = client.post("/api/vote", json={"match_id": match_id, "choice": "left"})
    assert vote_res.status_code == 200
    vote_data = vote_res.json()
    assert vote_data["success"] is True
    assert "new_rating_a" in vote_data
    assert "new_rating_b" in vote_data

    # 3. Check stats after vote
    stats_res = client.get("/api/stats")
    assert stats_res.json()["total_votes"] == 1

    # 4. Check leaderboard
    lb_res = client.get("/api/leaderboard")
    assert lb_res.status_code == 200
    lb_data = lb_res.json()
    assert len(lb_data) == 2
    # The winner should have higher rating than default 1000
    assert lb_data[0]["elo"] > 1000.0
    assert lb_data[1]["elo"] < 1000.0

    # 5. Check history
    hist_res = client.get("/api/history")
    assert hist_res.status_code == 200
    hist_data = hist_res.json()
    assert len(hist_data) == 1
    assert hist_data[0]["outcome"] == "A_wins"
