"""CLI tool to pre-compute and cache text embeddings (CLIP/T5)."""

import argparse
import sys

from training.logger import setup_logger

logger = setup_logger("prepare_text_cache")


def main() -> None:
    """Pre-computes and caches text embeddings."""
    parser = argparse.ArgumentParser(description="DS-JF Text Cache Preparation CLI")
    parser.add_argument(
        "--metadata_path", type=str, required=True, help="Path to metadata JSON or CSV"
    )
    parser.add_argument(
        "--output_dir", type=str, required=True, help="Directory to save cached text embeddings"
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default="laion/CLIP-ViT-H-14-laion2B-s32B-b79K",
        help="Text encoder name",
    )

    args = parser.parse_args()

    import csv
    import json
    from pathlib import Path

    import torch
    from transformers import AutoTokenizer, CLIPTextModel

    logger.info(
        "Starting text embedding caching from %s using model %s...",
        args.metadata_path,
        args.model_name,
    )

    metadata_path = Path(args.metadata_path)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not metadata_path.exists():
        logger.error("Metadata file %s does not exist.", args.metadata_path)
        sys.exit(1)

    metadata = {}
    if metadata_path.suffix.lower() == ".json":
        try:
            with open(metadata_path) as f:
                data = json.load(f)
            if isinstance(data, dict):
                metadata = data
            elif isinstance(data, list):
                for item in data:
                    key = None
                    text = None
                    for k in ["image_name", "image", "file_name", "file", "id", "key"]:
                        if k in item:
                            key = item[k]
                            break
                    for k in ["prompt", "caption", "text", "label"]:
                        if k in item:
                            text = item[k]
                            break
                    if key is not None and text is not None:
                        metadata[Path(key).stem] = text
        except Exception as e:
            logger.error("Failed to parse JSON metadata: %s", e)
            sys.exit(1)
    else:
        # Assume CSV
        try:
            with open(metadata_path, newline="") as f:
                reader = csv.reader(f)
                header = next(reader, None)
                if header:
                    key_idx = -1
                    text_idx = -1
                    for idx, col in enumerate(header):
                        col_lower = col.lower().strip()
                        if col_lower in ["image_name", "image", "file_name", "file", "id", "key"]:
                            key_idx = idx
                        if col_lower in ["prompt", "caption", "text", "label"]:
                            text_idx = idx
                    if key_idx != -1 and text_idx != -1:
                        for row in reader:
                            if len(row) > max(key_idx, text_idx):
                                metadata[Path(row[key_idx]).stem] = row[text_idx]
                    else:
                        # Fallback to first column as key, second as text
                        for row in reader:
                            if len(row) >= 2:
                                metadata[Path(row[0]).stem] = row[1]
                else:
                    logger.error("CSV file %s is empty.", args.metadata_path)
                    sys.exit(1)
        except Exception as e:
            logger.error("Failed to parse CSV metadata: %s", e)
            sys.exit(1)

    if not metadata:
        logger.error("No valid metadata parsed from %s.", args.metadata_path)
        sys.exit(1)

    logger.info("Found %d prompts to cache.", len(metadata))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info("Using device: %s", device)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    text_encoder = CLIPTextModel.from_pretrained(args.model_name)
    text_encoder.to(device)  # type: ignore
    text_encoder.eval()

    for stem, prompt in metadata.items():
        try:
            inputs = tokenizer(
                prompt,
                padding="max_length",
                max_length=77,
                truncation=True,
                return_tensors="pt",
            )
            input_ids = inputs["input_ids"].to(device)
            attention_mask = inputs["attention_mask"].to(device)

            with torch.no_grad():
                outputs = text_encoder(input_ids=input_ids, attention_mask=attention_mask)
                embeddings = outputs.last_hidden_state.squeeze(0).cpu()  # (77, 1024)

            out_path = output_dir / f"{stem}.pt"
            torch.save(embeddings.to(dtype=torch.bfloat16), out_path)
            logger.info(
                "Saved text embedding for %s to %s (shape: %s)",
                stem,
                out_path,
                list(embeddings.shape),
            )
        except Exception as e:
            logger.error("Failed to process prompt for %s: %s", stem, e)

    logger.info("Text embedding cache preparation finished successfully.")
    sys.exit(0)


if __name__ == "__main__":
    main()
