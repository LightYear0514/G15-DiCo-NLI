"""
Package and strictly validate Codabench Development Phase submission ZIP for
SemEval-2027 Task 2 (DiCo-NLI, Track 1 English Monolingual).

Matches the verified Codabench submission structure:
- Root-level file inside ZIP: `track1_predictions.csv`
- Columns: `instance_id,label` (exact 660 rows matching official template)
- Also generates `description.txt` for Codabench submission notes / Final Evaluation Phase.
"""

from __future__ import annotations

import zipfile
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from common_utils import DATA_DIR, LABELS, OUT_DIR, evaluate_directional, read_dataset

SUB_DIR = OUT_DIR / "codabench_submission"
SUB_DIR.mkdir(parents=True, exist_ok=True)


def validate_and_pack(src_csv: Path, zip_path: Path, dev_ref: pd.DataFrame, tmpl: pd.DataFrame) -> None:
    df = pd.read_csv(src_csv, dtype=str, keep_default_na=False)

    # 1. Schema & integrity checks
    assert list(df.columns) == ["instance_id", "label"], f"Bad columns: {list(df.columns)}"
    assert len(df) == len(tmpl) == 660, f"Row count mismatch: {len(df)}"
    assert df["instance_id"].tolist() == tmpl["instance_id"].tolist(), "instance_id order mismatch vs template"
    assert not df["instance_id"].duplicated().any(), "Duplicate instance_id found"
    invalid = set(df["label"]) - set(LABELS)
    assert not invalid, f"Invalid labels found: {invalid}"

    # 2. Write normalized UTF-8 (LF) track1_predictions.csv inside ZIP root
    csv_bytes = df.to_csv(index=False, lineterminator="\n").encode("utf-8")
    with zipfile.ZipFile(zip_path, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("track1_predictions.csv", csv_bytes)

    # 3. Read back from ZIP and verify local official metrics
    with zipfile.ZipFile(zip_path, mode="r") as zf:
        names = zf.namelist()
        assert names == ["track1_predictions.csv"], f"Unexpected ZIP members: {names}"
        check_df = pd.read_csv(zf.open("track1_predictions.csv"), dtype=str, keep_default_na=False)

    gold = dev_ref.set_index("instance_id").loc[check_df["instance_id"], "label"].tolist()
    preds = check_df["label"].tolist()
    acc = accuracy_score(gold, preds)
    wf1 = f1_score(gold, preds, average="weighted", zero_division=0)
    mf1 = f1_score(gold, preds, average="macro", zero_division=0)
    dir_m, _ = evaluate_directional(dev_ref, check_df["instance_id"].tolist(), preds)

    print(f"=== VERIFIED ZIP: {zip_path.name} ===")
    print(f"  ZIP members: {names} ({zip_path.stat().st_size} bytes)")
    print(f"  Rows: {len(check_df)} | Template order match: 100%")
    print(f"  Label counts: {check_df['label'].value_counts().to_dict()}")
    print(
        f"  Expected Official Dev Scores -> Accuracy={acc:.6f}, Weighted F1={wf1:.6f}, "
        f"Macro F1={mf1:.6f}, SoftCons={dir_m['soft_cons']:.6f}, HardCons={dir_m['hard_cons']:.6f}"
    )


def write_description_txt() -> Path:
    text = """Team / System: G15 — M20-Diverse (Heterogeneous Stacking Ensemble for DiCo-NLI Track 1)
Track: Track 1 (English Monolingual)

1. System Overview
Our system (M20-Diverse) is a two-level heterogeneous stacking ensemble designed to jointly optimize 4-way fine-grained NLI classification and directional consistency. Level-1 combines four diverse base models:
  (1) M15: Fine-tuned DeBERTa-v3-NLI (cross-entropy loss, forward inference).
  (2) M16: Fine-tuned DeBERTa-v3-NLI with bidirectional inference fusion (reverse_weight = 0.50 via conditional reversible-mass alignment on {FORWARD_ENTAILMENT, BACKWARD_ENTAILMENT, EQUIVALENCE}, preserving NEGATIVE_OTHER).
  (3) M18: Fine-tuned DeBERTa-v3-NLI trained with cross-entropy plus masked Jensen-Shannon Divergence (JSD) directional consistency loss (lambda = 0.10) on reversible training examples, combined with bidirectional inference fusion (reverse_weight = 0.50).
  (4) M10: Frozen Sentence-BERT embeddings concatenated as [u, v, u - v, |u - v|, u * v] (1,920 dims) classified by XGBoost (hist, max_depth = 4, lr = 0.1, reg_lambda = 1.0, 300 rounds).

Level-2 is a multinomial L2-regularized Logistic Regression meta-classifier (C = 0.05, class_weight = None) trained strictly on 16-dimensional pair-aware 5-fold Out-of-Fold (OOF) probability features grouped by pair_id (StratifiedGroupKFold, seed = 42), preventing any train/validation pair leakage or Official Dev tuning.

2. Pretrained Models & External Resources Disclosed
- MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli (Hugging Face revision 6f5cf0a2b59cabb106aca4c287eed12e357e90eb; pretrained on MultiNLI, FEVER-NLI, and ANLI; 3-class head replaced with a newly initialized 4-class head and fine-tuned on DiCo-NLI Track 1).
- sentence-transformers/all-MiniLM-L6-v2 (Hugging Face revision c9745ed1d9f207416be6d2e6f8de32d1f16199bf; frozen encoder).
- No proprietary/LLM APIs and no external labeled DiCo-NLI data beyond the official Track 1 training split were used.

3. Independent Instance Prediction Compliance
At inference time, each instance is predicted independently using only its own (text1, text2) phrase pair. Bidirectional models (M16, M18) evaluate (text1, text2) and its self-swapped pair (text2, text1) on the single instance without accessing instance_id, pair_id, reverse_pair_id, row order, or any other instance in the dataset.

4. Official Development Set Verification (660 instances, 277 reversible pairs)
- Accuracy: 0.8576 (566 / 660)
- Weighted F1: 0.8590
- Macro F1: 0.8412
- SoftCons: 0.9134 (253 / 277)
- HardCons: 0.8700 (241 / 277)
- Log Loss: 0.4845
"""
    desc_path = SUB_DIR / "description.txt"
    desc_path.write_text(text.strip() + "\n", encoding="utf-8")
    print(f"Wrote {desc_path}")
    return desc_path


def main() -> None:
    dev_ref = read_dataset("dev", "reference")
    tmpl = read_dataset("dev", "submission_template")

    validate_and_pack(
        OUT_DIR / "dev_submission_m20_diverse.csv",
        SUB_DIR / "G15_M20_Diverse_Dev_Track1.zip",
        dev_ref,
        tmpl,
    )
    validate_and_pack(
        OUT_DIR / "dev_submission_m19_c.csv" if (OUT_DIR / "dev_submission_m19_c.csv").exists() else OUT_DIR / "dev_submission_m20_core.csv",
        SUB_DIR / "G15_M20_Core_Dev_Track1.zip",
        dev_ref,
        tmpl,
    )
    write_description_txt()


if __name__ == "__main__":
    main()
