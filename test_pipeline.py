from PIL import Image

from models.pipeline import DSJFPipeline


def main() -> None:
    # Initialize the pipeline from the test config
    pipeline = DSJFPipeline.from_config("configs/test_model_config.yaml")

    # Generate/load a dummy image
    img_path = "sample_sunset_512.png"
    print(f"Loading image {img_path}")
    image = Image.open(img_path).convert("RGB")

    import torchvision.transforms as T

    transform = T.Compose([T.Resize((128, 128)), T.ToTensor(), T.Normalize([0.5], [0.5])])
    device = next(pipeline.parameters()).device
    t_img = transform(image).unsqueeze(0).to(device)

    print("Testing pipeline.reconstruct...")
    try:
        out_img = pipeline.reconstruct(t_img)["reconstructed"]
        print("Decoded image shape:", out_img.shape)

        print("Encode + Decode test passed successfully.")
    except Exception as e:
        print("Failed:", e)


if __name__ == "__main__":
    main()
