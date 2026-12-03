from pathlib import Path
from huggingface_hub import snapshot_download

MODEL_ID = "nvidia/llama-nemotron-embed-1b-v2"
LOCAL_DIR = Path("./models/llama-nemotron-embed-1b-v2")


def download_embedding_model() -> None:
    """Downloads the embedding model weights locally for air-gapped execution."""
    LOCAL_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {MODEL_ID} to {LOCAL_DIR.resolve()}...")
    snapshot_download(
        repo_id=MODEL_ID,
        local_dir=str(LOCAL_DIR),
        local_dir_use_symlinks=False,
    )
    print("Download complete. Safe to disconnect from the internet.")


if __name__ == "__main__":
    download_embedding_model()