"""Download two heterogeneous multilingual NLI backbones locally for offline training."""
from pathlib import Path
from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parent.parent / "Multilingual_4Tracks"
HF_DIR = ROOT / "hf_models"
HF_DIR.mkdir(parents=True, exist_ok=True)

models = [
    ("mdeberta_v3_xnli", "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"),
    ("xlm_roberta_large_xnli", "joeddav/xlm-roberta-large-xnli"),
]

for folder, repo_id in models:
    dst = HF_DIR / folder
    print(f"Downloading {repo_id} -> {dst} ...", flush=True)
    # Try safetensors first; fallback to pytorch_model.bin if safetensors not present
    snapshot_download(
        repo_id=repo_id,
        local_dir=str(dst),
        ignore_patterns=["*.h5", "*.ot", "*.msgpack", "*.onnx", "onnx/*"],
    )
    files = [p.name for p in dst.iterdir()]
    print(f"  Done {folder}: {files}", flush=True)
