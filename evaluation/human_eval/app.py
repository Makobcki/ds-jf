#!/usr/bin/env python3
"""FastAPI web server for visual blind A/B preference testing and Elo calculation."""

import argparse
import logging
import os
import re
import sqlite3
import uuid
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from pydantic import BaseModel

from evaluation.human_eval.elo import EloRatingEngine
from evaluation.human_eval.llm_judge import LLMJudge

# Setup logger
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("human_eval_app")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    init_db()
    image_dir = get_image_dir()
    discover_models_and_images(image_dir)
    yield


app = FastAPI(title="DS-JF Human Assessor", lifespan=lifespan)
# Path configuration
DB_PATH = Path(__file__).parent / "human_eval.db"
DEFAULT_IMAGE_DIR = Path(__file__).parent.parent / "test_results"

# In-memory match sessions
# match_id -> match_details
active_matches: dict[str, dict[str, Any]] = {}

DEFAULT_PROMPTS = [
    "A photorealistic dog running in a sunny park, highly detailed, 8k",
    "A futuristic cyberpunk city with neon lights, flying cars, rain slicked streets",
    "A cozy wooden cabin in the mountains covered with snow, warm light glowing from windows",
    "A close up portrait of an astronaut looking at the camera, reflections of Earth in visor",
    "An oil painting of a mystical forest with glowing mushrooms and a hidden portal",
]


class VoteRequest(BaseModel):
    match_id: str
    choice: str  # "left", "right", "tie"


class AutoJudgeRequest(BaseModel):
    provider: str = "openai"


def init_db() -> None:
    """Initializes the SQLite database schema."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS models (
            model_name TEXT PRIMARY KEY,
            elo_rating REAL DEFAULT 1000.0,
            matches_count INTEGER DEFAULT 0,
            wins INTEGER DEFAULT 0,
            losses INTEGER DEFAULT 0,
            ties INTEGER DEFAULT 0
        )
    """)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS matches (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            prompt TEXT,
            model_a TEXT,
            model_b TEXT,
            outcome TEXT,
            old_elo_a REAL,
            old_elo_b REAL,
            new_elo_a REAL,
            new_elo_b REAL,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    """)
    conn.commit()
    conn.close()
    logger.info("Database initialized successfully.")


def get_image_dir() -> Path:
    """Gets the image directory from environment variable or default."""
    env_dir = os.environ.get("HUMAN_EVAL_IMAGE_DIR")
    if env_dir:
        return Path(env_dir)
    return DEFAULT_IMAGE_DIR


def discover_models_and_images(image_dir: Path) -> dict[int, dict[str, str]]:
    """Scans the image directory and groups images by prompt index and model."""
    data: dict[int, dict[str, str]] = {}
    if not image_dir.exists():
        logger.warning(
            f"Image directory {image_dir} does not exist. Human assessor will not find any images."
        )
        return data

    # Match filenames: prefix_idx_prompt.png
    for path in image_dir.glob("*.png"):
        filename = path.name
        match = re.match(r"^(.+)_(\d+)_(.+)\.png$", filename)
        if match:
            model_name = match.group(1)
            prompt_idx = int(match.group(2))
            if prompt_idx not in data:
                data[prompt_idx] = {}
            data[prompt_idx][model_name] = str(path)

    # Initialize model ratings in DB for discovered models if not present
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    models = set()
    for idx_data in data.values():
        models.update(idx_data.keys())

    for model in models:
        cursor.execute("INSERT OR IGNORE INTO models (model_name) VALUES (?)", (model,))
    conn.commit()
    conn.close()

    logger.info(f"Discovered {len(models)} models across {len(data)} prompts.")
    return data


@app.get("/api/stats")
async def get_stats() -> JSONResponse:
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("SELECT COUNT(*) FROM matches")
    total_votes = cursor.fetchone()[0]
    cursor.execute("SELECT COUNT(*) FROM models")
    total_models = cursor.fetchone()[0]
    conn.close()
    return JSONResponse({"total_votes": total_votes, "total_models": total_models})


@app.get("/api/next_comparison")
async def get_next_comparison() -> JSONResponse:
    image_dir = get_image_dir()
    image_data = discover_models_and_images(image_dir)

    if not image_data:
        raise HTTPException(
            status_code=400, detail="No evaluation images discovered in results folder."
        )

    import random

    available_indices = list(image_data.keys())
    # Try to pick a prompt index with at least 2 models
    valid_indices = [idx for idx in available_indices if len(image_data[idx]) >= 2]
    if not valid_indices:
        raise HTTPException(
            status_code=400, detail="No prompts have images from at least 2 models for comparison."
        )

    idx = random.choice(valid_indices)
    models_available = list(image_data[idx].keys())
    model_a, model_b = random.sample(models_available, 2)

    # Blind the match
    swap = random.choice([True, False])
    left_model = model_b if swap else model_a
    right_model = model_a if swap else model_b

    match_id = str(uuid.uuid4())
    active_matches[match_id] = {
        "prompt_idx": idx,
        "prompt": DEFAULT_PROMPTS[idx] if idx < len(DEFAULT_PROMPTS) else f"Prompt {idx}",
        "left_model": left_model,
        "right_model": right_model,
        "left_path": image_data[idx][left_model],
        "right_path": image_data[idx][right_model],
    }

    return JSONResponse(
        {
            "match_id": match_id,
            "prompt": active_matches[match_id]["prompt"],
            "left_image_url": f"/api/image/{match_id}/left",
            "right_image_url": f"/api/image/{match_id}/right",
        }
    )


@app.get("/api/image/{match_id}/{side}")
async def get_match_image(match_id: str, side: str) -> FileResponse:
    if match_id not in active_matches:
        raise HTTPException(status_code=404, detail="Match session expired or not found.")
    match = active_matches[match_id]
    if side == "left":
        path = match["left_path"]
    elif side == "right":
        path = match["right_path"]
    else:
        raise HTTPException(status_code=400, detail="Invalid side requested.")

    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail="Image file not found on disk.")

    return FileResponse(path)


@app.post("/api/vote")
async def register_vote(vote: VoteRequest) -> JSONResponse:
    if vote.match_id not in active_matches:
        raise HTTPException(status_code=404, detail="Match session expired or not found.")

    match = active_matches[vote.match_id]
    left_model = match["left_model"]
    right_model = match["right_model"]

    # Model A is left, Model B is right
    model_a = left_model
    model_b = right_model

    if vote.choice == "left":
        outcome = "A_wins"
    elif vote.choice == "right":
        outcome = "B_wins"
    elif vote.choice == "tie":
        outcome = "tie"
    else:
        raise HTTPException(status_code=400, detail="Invalid choice. Must be left, right, or tie.")

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    # Get current ratings
    cursor.execute("SELECT elo_rating FROM models WHERE model_name = ?", (model_a,))
    rating_a = cursor.fetchone()[0]
    cursor.execute("SELECT elo_rating FROM models WHERE model_name = ?", (model_b,))
    rating_b = cursor.fetchone()[0]

    # Calculate new ratings
    elo_engine = EloRatingEngine()
    elo_engine.ratings[model_a] = rating_a
    elo_engine.ratings[model_b] = rating_b
    new_rating_a, new_rating_b = elo_engine.update_ratings(model_a, model_b, outcome)

    # Update ratings and statistics in DB
    def update_model_stats(
        name: str, elo: float, is_win: bool, is_loss: bool, is_tie: bool
    ) -> None:
        cursor.execute(
            """
            UPDATE models 
            SET elo_rating = ?,
                matches_count = matches_count + 1,
                wins = wins + ?,
                losses = losses + ?,
                ties = ties + ?
            WHERE model_name = ?
        """,
            (elo, int(is_win), int(is_loss), int(is_tie), name),
        )

    if outcome == "A_wins":
        update_model_stats(model_a, new_rating_a, True, False, False)
        update_model_stats(model_b, new_rating_b, False, True, False)
    elif outcome == "B_wins":
        update_model_stats(model_a, new_rating_a, False, True, False)
        update_model_stats(model_b, new_rating_b, True, False, False)
    else:
        update_model_stats(model_a, new_rating_a, False, False, True)
        update_model_stats(model_b, new_rating_b, False, False, True)

    # Save match details
    cursor.execute(
        """
        INSERT INTO matches (prompt, model_a, model_b, outcome, old_elo_a, old_elo_b, new_elo_a, new_elo_b)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    """,
        (
            match["prompt"],
            model_a,
            model_b,
            outcome,
            rating_a,
            rating_b,
            new_rating_a,
            new_rating_b,
        ),
    )

    conn.commit()
    conn.close()

    # Clean session
    del active_matches[vote.match_id]

    return JSONResponse(
        {
            "success": True,
            "model_a": model_a,
            "model_b": model_b,
            "new_rating_a": new_rating_a,
            "new_rating_b": new_rating_b,
        }
    )


@app.post("/api/auto_judge")
async def auto_judge(req: AutoJudgeRequest) -> JSONResponse:
    image_dir = get_image_dir()
    image_data = discover_models_and_images(image_dir)
    if not image_data:
        raise HTTPException(status_code=400, detail="No evaluation images discovered.")

    import random

    valid_indices = [idx for idx in image_data if len(image_data[idx]) >= 2]
    if not valid_indices:
        raise HTTPException(status_code=400, detail="Not enough models to compare.")

    idx = random.choice(valid_indices)
    prompt = DEFAULT_PROMPTS[idx] if idx < len(DEFAULT_PROMPTS) else f"Prompt {idx}"
    models_available = list(image_data[idx].keys())
    model_a, model_b = random.sample(models_available, 2)
    path_a = image_data[idx][model_a]
    path_b = image_data[idx][model_b]

    try:
        judge = LLMJudge(provider=req.provider)
        choice = judge.evaluate(prompt, path_a, path_b)
    except Exception as e:
        logger.error(f"LLM Judge error: {e}")
        raise HTTPException(status_code=500, detail=str(e)) from e

    if choice == "left":
        outcome = "A_wins"
    elif choice == "right":
        outcome = "B_wins"
    else:
        outcome = "tie"

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("SELECT elo_rating FROM models WHERE model_name = ?", (model_a,))
    rating_a = cursor.fetchone()[0]
    cursor.execute("SELECT elo_rating FROM models WHERE model_name = ?", (model_b,))
    rating_b = cursor.fetchone()[0]

    elo_engine = EloRatingEngine()
    elo_engine.ratings[model_a] = rating_a
    elo_engine.ratings[model_b] = rating_b
    new_rating_a, new_rating_b = elo_engine.update_ratings(model_a, model_b, outcome)

    def update_model_stats(
        name: str, elo: float, is_win: bool, is_loss: bool, is_tie: bool
    ) -> None:
        cursor.execute(
            """
            UPDATE models 
            SET elo_rating = ?,
                matches_count = matches_count + 1,
                wins = wins + ?,
                losses = losses + ?,
                ties = ties + ?
            WHERE model_name = ?
        """,
            (elo, int(is_win), int(is_loss), int(is_tie), name),
        )

    if outcome == "A_wins":
        update_model_stats(model_a, new_rating_a, True, False, False)
        update_model_stats(model_b, new_rating_b, False, True, False)
    elif outcome == "B_wins":
        update_model_stats(model_a, new_rating_a, False, True, False)
        update_model_stats(model_b, new_rating_b, True, False, False)
    else:
        update_model_stats(model_a, new_rating_a, False, False, True)
        update_model_stats(model_b, new_rating_b, False, False, True)

    cursor.execute(
        """
        INSERT INTO matches (prompt, model_a, model_b, outcome, old_elo_a, old_elo_b, new_elo_a, new_elo_b)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    """,
        (prompt, model_a, model_b, outcome, rating_a, rating_b, new_rating_a, new_rating_b),
    )

    conn.commit()
    conn.close()

    return JSONResponse(
        {
            "success": True,
            "model_a": model_a,
            "model_b": model_b,
            "outcome": outcome,
            "choice": choice,
        }
    )


@app.get("/api/leaderboard")
async def get_leaderboard() -> JSONResponse:
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        SELECT model_name, elo_rating, matches_count, wins, losses, ties
        FROM models
        ORDER BY elo_rating DESC
    """)
    rows = cursor.fetchall()
    conn.close()

    leaderboard = []
    for r in rows:
        win_rate = 0.0
        if r[2] > 0:
            # wins + 0.5 * ties / matches
            win_rate = ((r[3] + 0.5 * r[5]) / r[2]) * 100.0

        leaderboard.append(
            {
                "model_name": r[0],
                "elo": round(r[1], 1),
                "matches": r[2],
                "wins": r[3],
                "losses": r[4],
                "ties": r[5],
                "win_rate": round(win_rate, 1),
            }
        )
    return JSONResponse(leaderboard)


@app.get("/api/history")
async def get_history() -> JSONResponse:
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        SELECT id, prompt, model_a, model_b, outcome, old_elo_a, old_elo_b, new_elo_a, new_elo_b, timestamp
        FROM matches
        ORDER BY timestamp DESC
        LIMIT 10
    """)
    rows = cursor.fetchall()
    conn.close()

    history = []
    for r in rows:
        history.append(
            {
                "id": r[0],
                "prompt": r[1],
                "model_a": r[2],
                "model_b": r[3],
                "outcome": r[4],
                "elo_change_a": round(r[7] - r[5], 1),
                "elo_change_b": round(r[8] - r[6], 1),
                "timestamp": r[9],
            }
        )
    return JSONResponse(history)


@app.get("/", response_class=HTMLResponse)
async def serve_index(request: Request) -> HTMLResponse:
    html_content = """
<!DOCTYPE html>
<html lang="ru">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Human Evaluation Assessor - Dual-Space Jamba Flow</title>
    <link href="https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700&family=JetBrains+Mono&display=swap" rel="stylesheet">
    <style>
        :root {
            --bg-color: #0f111a;
            --card-bg: rgba(22, 26, 43, 0.7);
            --border-color: rgba(255, 255, 255, 0.08);
            --text-primary: #f8fafc;
            --text-secondary: #94a3b8;
            --accent-green: #10b981;
            --accent-blue: #3b82f6;
            --accent-purple: #8b5cf6;
            --accent-pink: #ec4899;
            --shadow-glow: 0 0 30px rgba(139, 92, 246, 0.15);
            --transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
        }

        * {
            box-sizing: border-box;
            margin: 0;
            padding: 0;
        }

        body {
            background-color: var(--bg-color);
            color: var(--text-primary);
            font-family: 'Outfit', sans-serif;
            min-height: 100vh;
            display: flex;
            flex-direction: column;
            overflow-x: hidden;
            background-image: 
                radial-gradient(at 0% 0%, rgba(59, 130, 246, 0.1) 0px, transparent 50%),
                radial-gradient(at 100% 100%, rgba(236, 72, 153, 0.1) 0px, transparent 50%);
        }

        header {
            padding: 1.5rem 2rem;
            border-bottom: 1px solid var(--border-color);
            background: rgba(15, 17, 26, 0.8);
            backdrop-filter: blur(12px);
            position: sticky;
            top: 0;
            z-index: 100;
            display: flex;
            justify-content: space-between;
            align-items: center;
        }

        .logo {
            font-weight: 700;
            font-size: 1.5rem;
            background: linear-gradient(135deg, var(--accent-blue), var(--accent-purple), var(--accent-pink));
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            display: flex;
            align-items: center;
            gap: 0.5rem;
        }

        .logo span {
            font-size: 0.75rem;
            background: rgba(139, 92, 246, 0.15);
            color: var(--accent-purple);
            padding: 0.2rem 0.6rem;
            border-radius: 20px;
            border: 1px solid rgba(139, 92, 246, 0.3);
            text-transform: uppercase;
            letter-spacing: 0.05em;
        }

        .stats-badge {
            display: flex;
            gap: 1.5rem;
            font-size: 0.9rem;
            color: var(--text-secondary);
        }

        .stat-item {
            display: flex;
            align-items: center;
            gap: 0.5rem;
        }

        .stat-val {
            color: var(--text-primary);
            font-weight: 600;
            font-family: 'JetBrains Mono', monospace;
        }

        main {
            flex: 1;
            max-width: 1400px;
            width: 100%;
            margin: 0 auto;
            padding: 2rem;
            display: grid;
            grid-template-columns: 1fr 380px;
            gap: 2rem;
        }

        @media (max-width: 1024px) {
            main {
                grid-template-columns: 1fr;
            }
        }

        .workspace {
            display: flex;
            flex-direction: column;
            gap: 2rem;
        }

        .prompt-card {
            background: var(--card-bg);
            border: 1px solid var(--border-color);
            border-radius: 16px;
            padding: 1.5rem 2rem;
            backdrop-filter: blur(16px);
            box-shadow: var(--shadow-glow);
            position: relative;
            overflow: hidden;
        }

        .prompt-card::before {
            content: '';
            position: absolute;
            top: 0;
            left: 0;
            width: 4px;
            height: 100%;
            background: linear-gradient(to bottom, var(--accent-blue), var(--accent-purple));
        }

        .prompt-label {
            font-size: 0.75rem;
            text-transform: uppercase;
            letter-spacing: 0.1em;
            color: var(--text-secondary);
            margin-bottom: 0.5rem;
        }

        .prompt-text {
            font-size: 1.25rem;
            font-weight: 500;
            line-height: 1.5;
        }

        .comparison-grid {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 1.5rem;
        }

        @media (max-width: 640px) {
            .comparison-grid {
                grid-template-columns: 1fr;
            }
        }

        .image-card {
            background: var(--card-bg);
            border: 1px solid var(--border-color);
            border-radius: 20px;
            overflow: hidden;
            display: flex;
            flex-direction: column;
            cursor: pointer;
            transition: var(--transition);
            position: relative;
        }

        .image-card:hover {
            transform: translateY(-4px);
            border-color: rgba(139, 92, 246, 0.4);
            box-shadow: 0 10px 30px rgba(139, 92, 246, 0.1);
        }

        .image-container {
            position: relative;
            width: 100%;
            padding-bottom: 100%; /* Square ratio */
            background: #090a10;
        }

        .image-container img {
            position: absolute;
            top: 0;
            left: 0;
            width: 100%;
            height: 100%;
            object-fit: contain;
            transition: var(--transition);
        }

        .image-card:hover .image-container img {
            scale: 1.02;
        }

        .image-label {
            padding: 1rem;
            text-align: center;
            font-weight: 600;
            letter-spacing: 0.05em;
            text-transform: uppercase;
            font-size: 0.9rem;
            border-top: 1px solid var(--border-color);
            background: rgba(15, 17, 26, 0.4);
        }

        .action-bar {
            display: flex;
            justify-content: center;
            align-items: center;
            gap: 1rem;
            margin-top: 1rem;
            flex-wrap: wrap;
        }

        .btn {
            background: var(--card-bg);
            border: 1px solid var(--border-color);
            color: var(--text-primary);
            padding: 0.8rem 1.8rem;
            border-radius: 12px;
            font-size: 0.95rem;
            font-weight: 600;
            cursor: pointer;
            transition: var(--transition);
            display: flex;
            align-items: center;
            gap: 0.5rem;
            outline: none;
        }

        .btn:hover {
            background: rgba(255, 255, 255, 0.05);
            border-color: rgba(255, 255, 255, 0.2);
        }

        .btn-left {
            border-color: rgba(59, 130, 246, 0.3);
            background: rgba(59, 130, 246, 0.05);
        }

        .btn-left:hover {
            background: rgba(59, 130, 246, 0.2);
            border-color: var(--accent-blue);
            box-shadow: 0 0 15px rgba(59, 130, 246, 0.3);
        }

        .btn-right {
            border-color: rgba(236, 72, 153, 0.3);
            background: rgba(236, 72, 153, 0.05);
        }

        .btn-right:hover {
            background: rgba(236, 72, 153, 0.2);
            border-color: var(--accent-pink);
            box-shadow: 0 0 15px rgba(236, 72, 153, 0.3);
        }

        .btn-tie {
            border-color: rgba(139, 92, 246, 0.3);
            background: rgba(139, 92, 246, 0.05);
        }

        .btn-tie:hover {
            background: rgba(139, 92, 246, 0.2);
            border-color: var(--accent-purple);
            box-shadow: 0 0 15px rgba(139, 92, 246, 0.3);
        }

        .shortcut-badge {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.7rem;
            background: rgba(255, 255, 255, 0.15);
            padding: 0.1rem 0.3rem;
            border-radius: 4px;
            margin-left: 0.3rem;
        }
        
        .btn-auto {
            border-color: rgba(16, 185, 129, 0.3);
            background: rgba(16, 185, 129, 0.05);
            margin-top: 0.5rem;
            width: 100%;
            justify-content: center;
        }
        
        .btn-auto:hover {
            background: rgba(16, 185, 129, 0.2);
            border-color: var(--accent-green);
            box-shadow: 0 0 15px rgba(16, 185, 129, 0.3);
        }

        .sidebar {
            display: flex;
            flex-direction: column;
            gap: 2rem;
        }

        .panel {
            background: var(--card-bg);
            border: 1px solid var(--border-color);
            border-radius: 16px;
            padding: 1.5rem;
            backdrop-filter: blur(16px);
        }

        .panel-title {
            font-size: 1.1rem;
            font-weight: 600;
            margin-bottom: 1rem;
            display: flex;
            justify-content: space-between;
            align-items: center;
        }

        .panel-title span {
            font-size: 0.8rem;
            color: var(--text-secondary);
            font-weight: 400;
        }

        .leaderboard-list {
            display: flex;
            flex-direction: column;
            gap: 0.75rem;
        }

        .leaderboard-item {
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 0.6rem 0.8rem;
            border-radius: 10px;
            background: rgba(15, 17, 26, 0.4);
            border: 1px solid transparent;
            transition: var(--transition);
        }

        .leaderboard-item:hover {
            border-color: rgba(255, 255, 255, 0.05);
            background: rgba(15, 17, 26, 0.6);
        }

        .model-info {
            display: flex;
            align-items: center;
            gap: 0.6rem;
        }

        .model-rank {
            font-family: 'JetBrains Mono', monospace;
            font-weight: 700;
            color: var(--text-secondary);
            width: 20px;
        }

        .model-rank.rank-1 { color: #fbbf24; }
        .model-rank.rank-2 { color: #94a3b8; }
        .model-rank.rank-3 { color: #b45309; }

        .model-name {
            font-weight: 500;
            font-size: 0.95rem;
        }

        .model-stats {
            display: flex;
            align-items: center;
            gap: 1rem;
        }

        .model-elo {
            font-family: 'JetBrains Mono', monospace;
            font-weight: 700;
            color: var(--accent-green);
            background: rgba(16, 185, 129, 0.1);
            padding: 0.15rem 0.5rem;
            border-radius: 6px;
        }

        .model-matches {
            font-size: 0.75rem;
            color: var(--text-secondary);
        }

        .history-list {
            display: flex;
            flex-direction: column;
            gap: 0.75rem;
            max-height: 350px;
            overflow-y: auto;
        }

        .history-item {
            padding: 0.6rem 0.8rem;
            border-radius: 10px;
            background: rgba(15, 17, 26, 0.4);
            font-size: 0.85rem;
            border: 1px solid var(--border-color);
        }

        .history-outcome {
            display: flex;
            justify-content: space-between;
            margin-bottom: 0.25rem;
            font-weight: 500;
        }

        .history-outcome span.win {
            color: var(--accent-green);
        }

        .history-outcome span.tie {
            color: var(--accent-purple);
        }

        .history-prompt {
            color: var(--text-secondary);
            font-size: 0.8rem;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }

        /* Lightbox modal styles */
        .lightbox {
            display: none;
            position: fixed;
            top: 0;
            left: 0;
            width: 100vw;
            height: 100vh;
            background: rgba(5, 6, 10, 0.95);
            z-index: 1000;
            justify-content: center;
            align-items: center;
            cursor: zoom-out;
            opacity: 0;
            transition: opacity 0.25s ease;
        }

        .lightbox.active {
            display: flex;
            opacity: 1;
        }

        .lightbox img {
            max-width: 90%;
            max-height: 90%;
            object-fit: contain;
            border-radius: 8px;
            box-shadow: 0 10px 50px rgba(0, 0, 0, 0.8);
            transform: scale(0.95);
            transition: transform 0.25s cubic-bezier(0.4, 0, 0.2, 1);
        }

        .lightbox.active img {
            transform: scale(1);
        }

        .loading-screen {
            display: flex;
            flex-direction: column;
            justify-content: center;
            align-items: center;
            height: 400px;
            gap: 1rem;
        }

        .spinner {
            width: 40px;
            height: 40px;
            border: 3px solid rgba(139, 92, 246, 0.1);
            border-top: 3px solid var(--accent-purple);
            border-radius: 50%;
            animation: spin 1s linear infinite;
        }

        @keyframes spin {
            0% { transform: rotate(0deg); }
            100% { transform: rotate(360deg); }
        }

        /* Scrollbar styling */
        ::-webkit-scrollbar {
            width: 6px;
        }
        ::-webkit-scrollbar-track {
            background: transparent;
        }
        ::-webkit-scrollbar-thumb {
            background: rgba(255, 255, 255, 0.1);
            border-radius: 4px;
        }
        ::-webkit-scrollbar-thumb:hover {
            background: rgba(255, 255, 255, 0.2);
        }
    </style>
</head>
<body>

    <header>
        <div class="logo">
            DS-JF Assessor <span>Alpha</span>
        </div>
        <div class="stats-badge">
            <div class="stat-item">
                Моделей: <span class="stat-val" id="stat-models">-</span>
            </div>
            <div class="stat-item">
                Всего голосов: <span class="stat-val" id="stat-votes">-</span>
            </div>
        </div>
    </header>

    <main>
        <div class="workspace">
            <div class="prompt-card">
                <div class="prompt-label">Текущий промпт (Blind A/B test)</div>
                <div class="prompt-text" id="prompt-display">Загрузка промпта...</div>
            </div>

            <div id="loading-area" class="loading-screen">
                <div class="spinner"></div>
                <div style="color: var(--text-secondary)">Подготовка изображений...</div>
            </div>

            <div id="comparison-area" style="display: none;" class="workspace">
                <div class="comparison-grid">
                    <div class="image-card" onclick="openLightbox('left')">
                        <div class="image-container">
                            <img id="img-left" src="" alt="Вариант А">
                        </div>
                        <div class="image-label">Вариант А</div>
                    </div>
                    <div class="image-card" onclick="openLightbox('right')">
                        <div class="image-container">
                            <img id="img-right" src="" alt="Вариант Б">
                        </div>
                        <div class="image-label">Вариант Б</div>
                    </div>
                </div>

                <div class="action-bar">
                    <button class="btn btn-left" onclick="submitVote('left')">
                        Голосовать за А <span class="shortcut-badge">A</span>
                    </button>
                    <button class="btn btn-tie" onclick="submitVote('tie')">
                        Ничья <span class="shortcut-badge">S</span>
                    </button>
                    <button class="btn btn-right" onclick="submitVote('right')">
                        Голосовать за Б <span class="shortcut-badge">D</span>
                    </button>
                    <button class="btn btn-auto" onclick="autoJudge()" id="btn-auto-judge">
                        🤖 Auto-Judge (LLM)
                    </button>
                </div>
            </div>
        </div>

        <div class="sidebar">
            <div class="panel">
                <div class="panel-title">
                    Рейтинг моделей (Elo)
                </div>
                <div class="leaderboard-list" id="leaderboard-container">
                    <div style="color: var(--text-secondary); text-align: center; padding: 1rem;">Загрузка лидерборда...</div>
                </div>
            </div>

            <div class="panel">
                <div class="panel-title">
                    История оценок
                </div>
                <div class="history-list" id="history-container">
                    <div style="color: var(--text-secondary); text-align: center; padding: 1rem;">Загрузка истории...</div>
                </div>
            </div>
        </div>
    </main>

    <div class="lightbox" id="lightbox" onclick="closeLightbox()">
        <img id="lightbox-img" src="" alt="Zoomed View">
    </div>

    <script>
        let currentMatchId = null;
        let leftImageUrl = "";
        let rightImageUrl = "";

        async function fetchStats() {
            try {
                const res = await fetch('/api/stats');
                const data = await res.json();
                document.getElementById('stat-models').textContent = data.total_models;
                document.getElementById('stat-votes').textContent = data.total_votes;
            } catch (err) {
                console.error("Failed to load stats", err);
            }
        }

        async function fetchLeaderboard() {
            try {
                const res = await fetch('/api/leaderboard');
                const data = await res.json();
                const container = document.getElementById('leaderboard-container');
                container.innerHTML = '';
                
                if (data.length === 0) {
                    container.innerHTML = '<div style="color: var(--text-secondary); text-align: center; padding: 1rem;">Нет данных</div>';
                    return;
                }

                data.forEach((model, i) => {
                    const item = document.createElement('div');
                    item.className = 'leaderboard-item';
                    
                    let rankClass = '';
                    if (i === 0) rankClass = 'rank-1';
                    else if (i === 1) rankClass = 'rank-2';
                    else if (i === 2) rankClass = 'rank-3';

                    item.innerHTML = `
                        <div class="model-info">
                            <span class="model-rank ${rankClass}">#${i + 1}</span>
                            <span class="model-name">${model.model_name}</span>
                        </div>
                        <div class="model-stats">
                            <span class="model-matches">${model.matches} оценок</span>
                            <span class="model-elo">${model.elo}</span>
                        </div>
                    `;
                    container.appendChild(item);
                });
            } catch (err) {
                console.error("Failed to load leaderboard", err);
            }
        }

        async function fetchHistory() {
            try {
                const res = await fetch('/api/history');
                const data = await res.json();
                const container = document.getElementById('history-container');
                container.innerHTML = '';

                if (data.length === 0) {
                    container.innerHTML = '<div style="color: var(--text-secondary); text-align: center; padding: 1rem;">Нет истории</div>';
                    return;
                }

                data.forEach(match => {
                    const item = document.createElement('div');
                    item.className = 'history-item';
                    
                    let outcomeText = '';
                    if (match.outcome === 'A_wins') {
                        outcomeText = `<span class="win">${match.model_a} выиграл</span> у ${match.model_b}`;
                    } else if (match.outcome === 'B_wins') {
                        outcomeText = `<span class="win">${match.model_b} выиграл</span> у ${match.model_a}`;
                    } else {
                        outcomeText = `<span class="tie">Ничья</span> между ${match.model_a} и ${match.model_b}`;
                    }

                    item.innerHTML = `
                        <div class="history-outcome">
                            ${outcomeText}
                        </div>
                        <div class="history-prompt" title="${match.prompt}">
                            ${match.prompt}
                        </div>
                    `;
                    container.appendChild(item);
                });
            } catch (err) {
                console.error("Failed to load history", err);
            }
        }

        async function loadNextComparison() {
            document.getElementById('loading-area').style.display = 'flex';
            document.getElementById('comparison-area').style.display = 'none';

            try {
                const res = await fetch('/api/next_comparison');
                if (!res.ok) {
                    const errorData = await res.json();
                    throw new Error(errorData.detail || "Error fetching next comparison");
                }
                const data = await res.json();

                currentMatchId = data.match_id;
                leftImageUrl = data.left_image_url;
                rightImageUrl = data.right_image_url;

                document.getElementById('prompt-display').textContent = data.prompt;
                
                // Preload images before displaying
                const imgL = document.getElementById('img-left');
                const imgR = document.getElementById('img-right');

                let loadedCount = 0;
                const onImageLoad = () => {
                    loadedCount++;
                    if (loadedCount === 2) {
                        document.getElementById('loading-area').style.display = 'none';
                        document.getElementById('comparison-area').style.display = 'flex';
                    }
                };

                imgL.onload = onImageLoad;
                imgR.onload = onImageLoad;

                imgL.src = leftImageUrl;
                imgR.src = rightImageUrl;

            } catch (err) {
                document.getElementById('prompt-display').textContent = "Ошибка при загрузке: " + err.message;
                document.getElementById('loading-area').style.display = 'none';
            }
        }

        async function submitVote(choice) {
            if (!currentMatchId) return;

            try {
                const res = await fetch('/api/vote', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ match_id: currentMatchId, choice: choice })
                });

                if (res.ok) {
                    // Update stats, lists and load next
                    fetchStats();
                    fetchLeaderboard();
                    fetchHistory();
                    loadNextComparison();
                } else {
                    alert("Ошибка при отправке голоса.");
                }
            } catch (err) {
                console.error("Failed to submit vote", err);
            }
        }

        async function autoJudge() {
            const btn = document.getElementById('btn-auto-judge');
            const originalText = btn.innerHTML;
            btn.innerHTML = '🤖 Оценка...';
            btn.disabled = true;
            
            try {
                const res = await fetch('/api/auto_judge', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ provider: "openai" })
                });

                if (res.ok) {
                    fetchStats();
                    fetchLeaderboard();
                    fetchHistory();
                    loadNextComparison();
                } else {
                    const data = await res.json();
                    alert("Ошибка авто-оценки: " + (data.detail || res.statusText));
                }
            } catch (err) {
                console.error("Failed to auto judge", err);
                alert("Не удалось вызвать LLM Judge. Проверьте API ключ в консоли сервера.");
            } finally {
                btn.innerHTML = originalText;
                btn.disabled = false;
            }
        }

        function openLightbox(side) {
            const lightbox = document.getElementById('lightbox');
            const lightboxImg = document.getElementById('lightbox-img');
            lightboxImg.src = side === 'left' ? leftImageUrl : rightImageUrl;
            lightbox.classList.add('active');
        }

        function closeLightbox() {
            document.getElementById('lightbox').classList.remove('active');
        }

        // Keyboard navigation
        document.addEventListener('keydown', (e) => {
            if (document.getElementById('lightbox').classList.contains('active')) {
                if (e.key === 'Escape') closeLightbox();
                return;
            }

            const key = e.key.toLowerCase();
            if (key === 'a' || key === 'ф') {
                submitVote('left');
            } else if (key === 's' || key === 'ы') {
                submitVote('tie');
            } else if (key === 'd' || key === 'в') {
                submitVote('right');
            }
        });

        // Initial loading
        window.addEventListener('DOMContentLoaded', () => {
            fetchStats();
            fetchLeaderboard();
            fetchHistory();
            loadNextComparison();
        });
    </script>
</body>
</html>
    """
    return HTMLResponse(content=html_content)


def main() -> None:
    parser = argparse.ArgumentParser(description="DS-JF Human Evaluation Assessor Web App")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Web server host")
    parser.add_argument("--port", type=int, default=8000, help="Web server port")
    parser.add_argument(
        "--image_dir", type=str, default=None, help="Directory containing comparison images"
    )
    args = parser.parse_args()

    if args.image_dir:
        os.environ["HUMAN_EVAL_IMAGE_DIR"] = args.image_dir

    # Force database and image directory scanning on launch
    init_db()
    image_dir = get_image_dir()
    discover_models_and_images(image_dir)

    logger.info(f"Starting human evaluation web app on http://{args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
