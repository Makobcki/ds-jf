# ruff: noqa
import json
import tarfile
from pathlib import Path


def main():
    tar_path = Path("data/jackyhate/data_1024_10K/data_000000.tar")
    out_dir = Path("data/jackyhate_full")
    images_dir = out_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    
    metadata = {}
    num_samples = 5000
    extracted_count = 0
    
    print(f"Opening tar archive {tar_path}...")
    with tarfile.open(tar_path, "r") as tar:
        members = tar.getmembers()
        # Sort members to process them sequentially by group key
        members.sort(key=lambda m: m.name)
        
        current_key = None
        img_member = None
        json_member = None
        
        for member in members:
            stem = Path(member.name).stem
            suffix = Path(member.name).suffix.lower()
            
            if current_key is None:
                current_key = stem
            
            if stem != current_key:
                # Process the completed group
                if img_member and json_member:
                    # Read and save image content
                    img_data = tar.extractfile(img_member).read()
                    img_name = Path(img_member.name).name
                    with open(images_dir / img_name, "wb") as f_img:
                        f_img.write(img_data)
                    
                    # Read json and parse prompt
                    f_json = tar.extractfile(json_member)
                    if f_json:
                        data = json.loads(f_json.read().decode("utf-8"))
                        prompt = data.get("prompt", "")
                        metadata[current_key] = prompt
                        
                    extracted_count += 1
                    if extracted_count % 500 == 0 or extracted_count <= 5:
                        print(f"Extracted {extracted_count}/{num_samples} samples...")
                    
                    if extracted_count >= num_samples:
                        break
                
                # Start a new group
                current_key = stem
                img_member = None
                json_member = None
            
            if suffix in [".jpg", ".png", ".jpeg"]:
                img_member = member
            elif suffix == ".json":
                json_member = member
                
        # Handle the very last group if needed
        if extracted_count < num_samples and img_member and json_member:
            img_data = tar.extractfile(img_member).read()
            img_name = Path(img_member.name).name
            with open(images_dir / img_name, "wb") as f_img:
                f_img.write(img_data)
            
            f_json = tar.extractfile(json_member)
            if f_json:
                data = json.loads(f_json.read().decode("utf-8"))
                prompt = data.get("prompt", "")
                metadata[current_key] = prompt
            extracted_count += 1
            print(f"Extracted last sample {extracted_count}/{num_samples}")

    metadata_path = out_dir / "metadata.json"
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"Successfully extracted {extracted_count} samples and saved metadata to {metadata_path}")

if __name__ == "__main__":
    main()
