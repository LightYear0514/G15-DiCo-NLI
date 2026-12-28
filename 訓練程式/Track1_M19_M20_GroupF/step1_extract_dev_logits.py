"""
Step 1: Extract exact Official Dev raw logits (forward & reversed) from the frozen
full-train checkpoints of M15, M16, M18 and verify exact reproduction against saved
dev_predictions.csv.
"""

from __future__ import annotations

import time
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding

from common_utils import (
    BASE_CKPTS_DIR,
    BASE_INPUTS_DIR,
    LABELS,
    MAX_LENGTH,
    OOF_DIR,
    fuse_bidirectional,
    read_dataset,
    softmax_np,
)


def tokenize_pairs(df: pd.DataFrame, tokenizer, reverse: bool = False):
    t1 = df["text2"].tolist() if reverse else df["text1"].tolist()
    t2 = df["text1"].tolist() if reverse else df["text2"].tolist()
    enc = tokenizer(t1, t2, truncation=True, max_length=MAX_LENGTH)
    return [{k: enc[k][i] for k in enc} for i in range(len(df))]


@torch.inference_mode()
def infer_logits(model, items, tokenizer, device: torch.device, batch_size: int = 32) -> np.ndarray:
    model.eval()
    dl = DataLoader(
        items,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=DataCollatorWithPadding(tokenizer, return_tensors="pt"),
    )
    parts = []
    for batch in dl:
        batch = {k: v.to(device) for k, v in batch.items()}
        logits = model(**batch).logits
        parts.append(logits.detach().cpu().float().numpy())
    return np.vstack(parts).astype(np.float64)


def main() -> None:
    OOF_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Step 1] Extracting Dev raw logits on device={device}", flush=True)
    if device.type == "cuda":
        print(f"  GPU: {torch.cuda.get_device_name(0)}", flush=True)

    dev_df = read_dataset("dev", "participant_labeled")
    out_dict = {"instance_id": dev_df["instance_id"].to_numpy()}

    for tag in ("m15", "m16", "m18"):
        t0 = time.perf_counter()
        ckpt = BASE_CKPTS_DIR / tag
        tokenizer = AutoTokenizer.from_pretrained(ckpt, local_files_only=True, use_fast=False)
        model = AutoModelForSequenceClassification.from_pretrained(
            ckpt, local_files_only=True, use_safetensors=True
        ).float().to(device)

        fwd_items = tokenize_pairs(dev_df, tokenizer, reverse=False)
        rev_items = tokenize_pairs(dev_df, tokenizer, reverse=True)

        fwd_logits = infer_logits(model, fwd_items, tokenizer, device)
        rev_logits = infer_logits(model, rev_items, tokenizer, device)

        fwd_probs = softmax_np(fwd_logits)
        rev_probs = softmax_np(rev_logits)
        bi_probs = fuse_bidirectional(fwd_probs, rev_probs, weight=0.5)

        # Cross-check against saved dev_predictions.csv
        saved_df = pd.read_csv(BASE_INPUTS_DIR / f"{tag}_dev_predictions.csv")
        saved_probs = saved_df[[f"prob_{c}" for c in LABELS]].to_numpy(dtype=np.float64)
        compare = fwd_probs if tag == "m15" else bi_probs
        max_diff = float(np.max(np.abs(compare - saved_probs)))
        pred_match = float(np.mean(np.argmax(compare, axis=1) == np.argmax(saved_probs, axis=1)))
        print(
            f"  {tag.upper()}: done in {time.perf_counter()-t0:.2f}s | "
            f"max |prob - saved| = {max_diff:.2e} | argmax match = {pred_match*100:.2f}%",
            flush=True,
        )
        if max_diff > 1e-3:
            raise AssertionError(f"Dev logit mismatch for {tag}: max_diff={max_diff}")

        out_dict[f"{tag}_fwd_logits"] = fwd_logits
        out_dict[f"{tag}_rev_logits"] = rev_logits
        out_dict[f"{tag}_fwd_probs"] = fwd_probs
        out_dict[f"{tag}_bi_probs"] = bi_probs

        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    out_path = OOF_DIR / "dev_logits_m15_m16_m18.npz"
    np.savez_compressed(out_path, **out_dict)
    print(f"[Step 1] Saved verified Dev logits -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
