import json
from pathlib import Path

from huggingface_hub import hf_hub_download


def main() -> None:
    repo_id = "diffusers/dog-example"
    files = [
        "alvan-nee-9M0tSjb-cpA-unsplash.jpeg",
        "alvan-nee-Id1DBHv4fbg-unsplash.jpeg",
        "alvan-nee-bQaAJCbNq3g-unsplash.jpeg",
        "alvan-nee-brFsZ7qszSY-unsplash.jpeg",
        "alvan-nee-eoqnr8ikwFE-unsplash.jpeg",
    ]

    base_dir = Path("data/test_real_dataset")
    images_dir = base_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    metadata = {}
    print(f"Downloading files from HF dataset '{repo_id}'...")
    for filename in files:
        try:
            hf_hub_download(
                repo_id=repo_id, filename=filename, repo_type="dataset", local_dir=str(images_dir)
            )
            stem = Path(filename).stem
            metadata[stem] = "A cute puppy sitting on the grass."
            print(f"Downloaded {filename}")
        except Exception as e:
            print(f"Failed to download {filename}: {e}")

    metadata_path = base_dir / "metadata.json"
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"Metadata saved to {metadata_path}")


if __name__ == "__main__":
    main()
