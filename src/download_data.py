from pathlib import Path

from huggingface_hub import snapshot_download


def main() -> None:
    raw_dir = Path("data/raw")
    raw_dir.mkdir(parents=True, exist_ok=True)

    print("Downloading dataset 'Home Credit Default Risk' from Hugging Face...")
    snapshot_download(
        repo_id="mohameddhameem/home-credit-default-risk",
        repo_type="dataset",
        local_dir=raw_dir,
    )
    print(f"Done! The files saved in: {raw_dir.resolve()}")


if __name__ == "__main__":
    main()
