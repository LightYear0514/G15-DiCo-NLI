"""Prepare local DiCo-NLI inputs without modifying the source folders."""
import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "訓練程式"
GROUP_F = ROOT / "Track1_M19_M20_GroupF"
PHASE1 = ROOT / "Track1_M19_Phase1"
MULTI = ROOT / "Multilingual_4Tracks"


def copy_input(source, target):
    if not source.is_file():
        raise FileNotFoundError(source)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if source.read_bytes() != target.read_bytes():
            raise FileExistsError(f"Existing file differs: {target}")
        return
    shutil.copy2(source, target)


def prepare_data(official):
    targets = [*sorted((ROOT / "G15").glob("M??_*")), GROUP_F, PHASE1]
    for split in ("train", "dev"):
        folder = official / "final_data" / split
        for file in sorted(folder.glob(f"dico_nli_{split}_track*.csv")):
            copy_input(file, MULTI / "final_data" / split / file.name)
            if "_track1_" in file.name:
                for target in targets:
                    copy_input(file, target / "data" / file.name)
        if not (folder / f"dico_nli_{split}_track1_participant_labeled.csv").is_file():
            raise FileNotFoundError(folder)
    scorer = official / "evaluation_functions"
    if not (scorer / "__init__.py").is_file():
        raise FileNotFoundError(scorer)
    for file in scorer.glob("*.py"):
        copy_input(file, MULTI / "evaluation_functions" / file.name)


def prepare_ensemble(models):
    base = GROUP_F / "base_inputs"
    for tag in ("m06", "m10", "m15", "m16", "m18"):
        folder = next(models.glob(tag.upper() + "_*"))
        out = folder / "outputs"
        if tag in ("m06", "m10"):
            copy_input(out / "best_config.json", base / f"{tag}_best_config.json")
        if tag == "m06":
            copy_input(folder / "train_m06.py", base / "train_m06.py")
            continue
        pred = out / "tables" / "dev_predictions.csv"
        copy_input(pred, base / f"{tag}_dev_predictions.csv")
        if tag == "m10":
            for split in ("train", "dev"):
                name = f"{split}_embeddings.npz"
                copy_input(out / "cache" / name, base / f"m10_{name}")
            continue
        copy_input(pred, PHASE1 / "inputs" / f"{tag}_dev_predictions.csv")
        copy_input(out / "metrics.json", PHASE1 / "inputs" / f"{tag}_metrics.json")
        weights = next((out / "models").glob("*/model.safetensors")).parent
        for file in weights.iterdir():
            if file.is_file():
                copy_input(file, GROUP_F / "base_checkpoints" / tag / file.name)
        if tag == "m15":
            source = out / "tables" / "internal_split.csv"
            for target in (GROUP_F, PHASE1):
                copy_input(source, target / "data" / source.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("official", type=Path, help="Official DiCo-NLI checkout")
    parser.add_argument("--models", type=Path, help="M01–M18 directory with trained outputs")
    args = parser.parse_args()
    prepare_data(args.official)
    if args.models:
        prepare_ensemble(args.models)
    print("Local inputs prepared.")
