import json
from pathlib import Path

import requests


def download_file(url: str, output_path: str | Path) -> None:
    print(f"Downloading {url} to {output_path}...")
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    }
    response = requests.get(url, headers=headers, timeout=20)
    response.raise_for_status()
    with open(output_path, "wb") as f:
        f.write(response.content)
    print(f"Finished downloading {output_path}")


def main() -> None:
    base_dir = Path("data/test_real_dataset")
    images_dir = base_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    urls = {
        "cat.jpg": "https://picsum.photos/id/219/512/512",
        "sunset.jpg": "https://picsum.photos/id/10/512/512",
        "forest.jpg": "https://picsum.photos/id/28/512/512",
        "castle.jpg": "https://picsum.photos/id/1040/512/512",
    }

    metadata = {
        "cat": "A close-up photo of a cute animal looking at the camera.",
        "sunset": "A beautiful sunset over the mountains.",
        "forest": "A green forest with tall trees and path.",
        "castle": "A historical building in the field.",
    }

    for name, url in urls.items():
        try:
            download_file(url, images_dir / name)
        except Exception as e:
            print(f"Failed to download {name}: {e}")

    metadata_path = base_dir / "metadata.json"
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"Metadata saved to {metadata_path}")


if __name__ == "__main__":
    main()
