"""Download WordNet and fixed-revision DeBERTa-v3-NLI backbone locally into project folder."""
from pathlib import Path
import nltk
from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parent
NLTK_DIR = ROOT / "nltk_data"
HF_DIR = ROOT / "hf_pretrained_deberta_nli"

NLTK_DIR.mkdir(parents=True, exist_ok=True)
print("Downloading NLTK wordnet...", flush=True)
nltk.download("wordnet", download_dir=str(NLTK_DIR), quiet=False)

print("Downloading MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli (fixed revision)...", flush=True)
snapshot_download(
    repo_id="MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli",
    revision="6f5cf0a2b59cabb106aca4c287eed12e357e90eb",
    local_dir=str(HF_DIR),
    ignore_patterns=["*.bin", "*.h5", "*.ot", "*.msgpack"],
)
print("Done downloading offline assets!", flush=True)
