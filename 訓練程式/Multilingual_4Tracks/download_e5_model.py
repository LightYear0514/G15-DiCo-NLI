"""Download intfloat/multilingual-e5-base locally for offline embedding extraction."""
from pathlib import Path
from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parent.parent / "Multilingual_4Tracks"
DST = ROOT / "hf_models" / "multilingual_e5_base"
DST.mkdir(parents=True, exist_ok=True)

print(f"Downloading intfloat/multilingual-e5-base -> {DST} ...", flush=True)
snapshot_download(
    repo_id="intfloat/multilingual-e5-base",
    local_dir=str(DST),
    ignore_patterns=["*.h5", "*.ot", "*.msgpack", "*.onnx", "onnx/*"],
)
assert (DST / "config.json").exists(), "Missing config.json!"
has_weights = (DST / "model.safetensors").exists() or (DST / "pytorch_model.bin").exists()
assert has_weights, "Missing model weight file!"
print("Done! Files:", [p.name for p in sorted(DST.iterdir())], flush=True)
