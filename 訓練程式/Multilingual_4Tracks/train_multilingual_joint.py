"""
Joint Multilingual DiCo-NLI Training (Tracks 1, 2, 3, 4) with Zero-Leakage Validation.
Models:
  1. mDeBERTa-v3-base-xnli (CE + masked JSD cw=0.1 + Bidirectional NLI RW=0.50)
  2. XLM-RoBERTa-large-xnli (CE + masked JSD cw=0.1 + Bidirectional NLI RW=0.50)

Hardware optimizations:
  - TF32 enabled for matmul & cuDNN
  - BF16 autocast (native on RTX 5070 Ti Blackwell)
  - Batch size 32 (micro-bs 16 x grad_accum 2 for XLM-R-large)

Zero-leakage protocol:
  - Internal 80/20 pair-aware validation split uses the exact same pair_ids as Track 1 internal_split.csv
    across all 4 tracks (zero pair_id overlap between internal train, internal val, and Official Dev).
  - Best epoch is chosen strictly by Internal Val 4-track Macro Weighted F1.
  - Final model is refit on 100% of joint train (27,378 rows) for best_epoch and evaluated once on Official Dev.
"""

from __future__ import annotations

import gc
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    get_linear_schedule_with_warmup,
)

# Enable TF32 for faster matmul on Ampere/Ada/Blackwell GPUs
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

ROOT = Path(__file__).resolve().parent.parent / "Multilingual_4Tracks"
DATA_TRAIN_DIR = ROOT / "final_data" / "train"
DATA_DEV_DIR = ROOT / "final_data" / "dev"
HF_DIR = ROOT / "hf_models"
OUT_DIR = ROOT / "outputs"
CACHE_DIR = OUT_DIR / "logits_cache"
M19_M20_DIR = Path(__file__).resolve().parent.parent / "Track1_M19_M20_GroupF"

SEED = 42
MAX_LENGTH = 128
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.1
GRAD_CLIP = 1.0
CW = 0.1
RW = 0.5

LABELS = ["BACKWARD_ENTAILMENT", "EQUIVALENCE", "FORWARD_ENTAILMENT", "NEGATIVE_OTHER"]
LABEL_TO_ID = {lbl: i for i, lbl in enumerate(LABELS)}
REV = {
    "FORWARD_ENTAILMENT": "BACKWARD_ENTAILMENT",
    "BACKWARD_ENTAILMENT": "FORWARD_ENTAILMENT",
    "EQUIVALENCE": "EQUIVALENCE",
}
REV_IDS = {LABEL_TO_ID[x] for x in REV}


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def softmax_np(logits: np.ndarray) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64)
    z = z - np.max(z, axis=1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=1, keepdims=True)


def fuse_bidirectional(forward: np.ndarray, reverse: np.ndarray, weight: float = RW) -> np.ndarray:
    cols = [LABEL_TO_ID[x] for x in REV]
    flipped = [LABEL_TO_ID[REV[x]] for x in REV]
    p = forward[:, cols]
    q = reverse[:, flipped]
    mass = p.sum(axis=1, keepdims=True)
    q_mass = q.sum(axis=1, keepdims=True)
    aligned = np.divide(q * mass, q_mass, out=p.copy(), where=q_mass > 0)
    out = forward.copy()
    out[:, cols] = (1.0 - weight) * p + weight * aligned
    return out


def load_all_tracks(split: str) -> pd.DataFrame:
    base = DATA_TRAIN_DIR if split == "train" else DATA_DEV_DIR
    frames = []
    for t in (1, 2, 3, 4):
        df = pd.read_csv(base / f"dico_nli_{split}_track{t}_participant_labeled.csv", dtype=str, keep_default_na=False)
        df["track"] = t
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def get_internal_val_pair_ids() -> set:
    """Reuse exact Track 1 internal_split.csv validation pair_ids across all 4 tracks."""
    t1 = pd.read_csv(DATA_TRAIN_DIR / "dico_nli_train_track1_participant_labeled.csv", dtype=str, keep_default_na=False)
    sp = pd.read_csv(M19_M20_DIR / "data" / "internal_split.csv", dtype=str, keep_default_na=False)
    sp_map = dict(zip(sp["instance_id"], sp["split"]))
    val_pids = set(t1.loc[t1["instance_id"].map(sp_map) == "validation", "pair_id"])
    tr_pids = set(t1.loc[t1["instance_id"].map(sp_map) == "train", "pair_id"])
    assert not (val_pids & tr_pids), "Pair overlap in internal_split!"
    return val_pids


def replace_head_to_4(model) -> torch.nn.Module:
    """Replace 3-class NLI output linear layer with fresh 4-class linear layer for DeBERTa or XLM-R."""
    init_std = getattr(model.config, "initializer_range", 0.02)
    if isinstance(model.classifier, torch.nn.Linear):
        old = model.classifier
        new = torch.nn.Linear(old.in_features, len(LABELS), device=old.weight.device, dtype=old.weight.dtype)
        torch.nn.init.normal_(new.weight, mean=0.0, std=init_std)
        torch.nn.init.zeros_(new.bias)
        model.classifier = new
    elif hasattr(model.classifier, "out_proj") and isinstance(model.classifier.out_proj, torch.nn.Linear):
        old = model.classifier.out_proj
        new = torch.nn.Linear(old.in_features, len(LABELS), device=old.weight.device, dtype=old.weight.dtype)
        torch.nn.init.normal_(new.weight, mean=0.0, std=init_std)
        torch.nn.init.zeros_(new.bias)
        model.classifier.out_proj = new
    else:
        raise ValueError(f"Unsupported classifier structure: {type(model.classifier)}")
    model.num_labels = len(LABELS)
    model.config.num_labels = len(LABELS)
    model.config.id2label = {i: lbl for i, lbl in enumerate(LABELS)}
    model.config.label2id = dict(LABEL_TO_ID)
    return model


def consistency_jsd(logits_fwd: torch.Tensor, logits_rev: torch.Tensor) -> torch.Tensor:
    perm = [LABEL_TO_ID[REV.get(c, c)] for c in LABELS]
    logp = torch.nn.functional.log_softmax(logits_fwd.float(), dim=1)
    logq = torch.nn.functional.log_softmax(logits_rev[:, perm].float(), dim=1)
    logm = torch.logaddexp(logp, logq) - math.log(2.0)
    js = 0.5 * ((logp.exp() * (logp - logm)).sum(dim=1) + (logq.exp() * (logq - logm)).sum(dim=1))
    return js.clamp_min(0.0)


def tokenize_df(df: pd.DataFrame, tokenizer, reverse: bool = False, labeled: bool = True) -> List[Dict]:
    t1 = df["text2"].tolist() if reverse else df["text1"].tolist()
    t2 = df["text1"].tolist() if reverse else df["text2"].tolist()
    enc = tokenizer(t1, t2, truncation=True, max_length=MAX_LENGTH)
    labels = df["label"].tolist() if labeled else None
    items = []
    for i in range(len(df)):
        row = {k: enc[k][i] for k in enc}
        if labeled:
            row["labels"] = LABEL_TO_ID[labels[i]]
        items.append(row)
    return items


@torch.inference_mode()
def infer_logits(model, items: List[Dict], tokenizer, device: torch.device, batch_size: int = 64) -> np.ndarray:
    model.eval()
    dl = DataLoader(
        items,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=DataCollatorWithPadding(tokenizer, return_tensors="pt"),
    )
    parts = []
    for batch in dl:
        batch = {k: v.to(device) for k, v in batch.items() if k != "labels"}
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(**batch).logits
        parts.append(logits.detach().cpu().float().numpy())
    return np.vstack(parts).astype(np.float64)


def init_model(model_dir: Path, lr: float, total_steps: int, device: torch.device):
    set_seed(SEED)
    has_st = (model_dir / "model.safetensors").exists()
    model = AutoModelForSequenceClassification.from_pretrained(
        model_dir, local_files_only=True, trust_remote_code=False, use_safetensors=has_st
    ).float()
    set_seed(SEED)
    model = replace_head_to_4(model).to(device)

    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if param.requires_grad:
            (no_decay if name.endswith(".bias") or "LayerNorm." in name or "layer_norm." in name else decay).append(param)
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": WEIGHT_DECAY}, {"params": no_decay, "weight_decay": 0.0}],
        lr=lr,
    )
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=math.ceil(total_steps * WARMUP_RATIO),
        num_training_steps=total_steps,
    )
    return model, optimizer, scheduler


def train_one_epoch(
    model, optimizer, scheduler, paired_items, collator, micro_bs: int, grad_accum: int, ep: int, device: torch.device
) -> float:
    def collate_paired(rows):
        orig = collator([r[0] for r in rows])
        indices = [i for i, r in enumerate(rows) if r[0]["labels"] in REV_IDS]
        rev = collator([r[1] for i, r in enumerate(rows) if i in indices]) if indices else None
        return orig, rev, indices

    rng = torch.Generator().manual_seed(SEED + ep - 1)
    dl = DataLoader(paired_items, batch_size=micro_bs, shuffle=True, collate_fn=collate_paired, generator=rng)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    loss_sum, count = 0.0, 0

    for step, (orig, rev, indices) in enumerate(dl, start=1):
        orig = {k: v.to(device) for k, v in orig.items()}
        n = len(orig["labels"])
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            outputs = model(**orig)
            ce = outputs.loss
            cons = ce.new_zeros(())
            if CW > 0 and indices:
                rev = {k: v.to(device) for k, v in rev.items()}
                rev_logits = model(**rev).logits
                cons = consistency_jsd(outputs.logits[indices], rev_logits).sum() / n
            loss = (ce + CW * cons) / grad_accum
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite training loss")
        loss.backward()
        loss_sum += float((ce + CW * cons).item()) * n
        count += n
        if step % grad_accum == 0 or step == len(dl):
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
    return loss_sum / max(1, count)


def eval_tracks_wf1(df: pd.DataFrame, fwd_logits: np.ndarray, rev_logits: np.ndarray) -> Tuple[float, Dict[int, float]]:
    probs = fuse_bidirectional(softmax_np(fwd_logits), softmax_np(rev_logits), RW)
    preds = np.argmax(probs, axis=1)
    y_true = np.array([LABEL_TO_ID[x] for x in df["label"]], dtype=np.int64)
    per_t = {}
    for t in (1, 2, 3, 4):
        m = (df["track"].to_numpy() == t)
        per_t[t] = float(f1_score(y_true[m], preds[m], average="weighted", zero_division=0))
    return float(np.mean(list(per_t.values()))), per_t


def run_model_family(
    tag: str,
    model_dir: Path,
    lr: float,
    micro_bs: int,
    grad_accum: int,
    max_epochs: int,
    train_all: pd.DataFrame,
    dev_all: pd.DataFrame,
    val_pids: set,
    device: torch.device,
) -> None:
    cache_path = CACHE_DIR / f"{tag}_val_and_dev_logits.npz"
    meta_path = CACHE_DIR / f"{tag}_meta.json"
    if cache_path.exists() and meta_path.exists():
        print(f"[{tag}] Cached logits already exist -> {cache_path}", flush=True)
        return

    print("=" * 72, flush=True)
    print(f"[{tag}] Starting Joint Multilingual Training (lr={lr}, eff_bs={micro_bs*grad_accum}, max_epochs={max_epochs})", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False, use_fast=False)
    collator = DataCollatorWithPadding(tokenizer, return_tensors="pt")

    val_mask = train_all["pair_id"].isin(val_pids).to_numpy()
    tr_df = train_all.loc[~val_mask].reset_index(drop=True)
    va_df = train_all.loc[val_mask].reset_index(drop=True)
    print(f"[{tag}] Internal split: train={len(tr_df)}, val={len(va_df)}, dev={len(dev_all)}", flush=True)

    tr_fwd = tokenize_df(tr_df, tokenizer, reverse=False, labeled=True)
    tr_rev = tokenize_df(tr_df, tokenizer, reverse=True, labeled=False)
    tr_paired = list(zip(tr_fwd, tr_rev))

    va_fwd = tokenize_df(va_df, tokenizer, reverse=False, labeled=False)
    va_rev = tokenize_df(va_df, tokenizer, reverse=True, labeled=False)

    # Stage 1: Internal Val epoch selection
    steps_per_ep = math.ceil(math.ceil(len(tr_paired) / micro_bs) / grad_accum)
    model, opt, sched = init_model(model_dir, lr, steps_per_ep * max_epochs, device)

    best_ep = 1
    best_macro4 = -1.0
    best_val_fwd = best_val_rev = None
    history = []

    for ep in range(1, max_epochs + 1):
        t0 = time.perf_counter()
        tr_loss = train_one_epoch(model, opt, sched, tr_paired, collator, micro_bs, grad_accum, ep, device)
        vf = infer_logits(model, va_fwd, tokenizer, device)
        vr = infer_logits(model, va_rev, tokenizer, device)
        macro4, per_t = eval_tracks_wf1(va_df, vf, vr)
        dt = time.perf_counter() - t0
        history.append({"epoch": ep, "tr_loss": tr_loss, "val_macro4_wf1": macro4, "val_per_track": per_t, "seconds": dt})
        print(
            f"  [{tag} VAL] ep={ep}/{max_epochs} ({dt:.1f}s) loss={tr_loss:.4f} | "
            f"macro4={macro4:.4f} (T1={per_t[1]:.4f}, T2={per_t[2]:.4f}, T3={per_t[3]:.4f}, T4={per_t[4]:.4f})",
            flush=True,
        )
        if macro4 > best_macro4:
            best_macro4 = macro4
            best_ep = ep
            best_val_fwd = vf
            best_val_rev = vr

    del model, opt, sched
    gc.collect()
    torch.cuda.empty_cache()

    print(f"[{tag}] Selected best_epoch={best_ep} (val macro4 W-F1={best_macro4:.4f}). Starting 100% train refit...", flush=True)

    # Stage 2: Refit on 100% of joint train (27,378 rows) for best_ep (same schedule horizon = max_epochs)
    full_fwd = tokenize_df(train_all, tokenizer, reverse=False, labeled=True)
    full_rev = tokenize_df(train_all, tokenizer, reverse=True, labeled=False)
    full_paired = list(zip(full_fwd, full_rev))
    dev_fwd = tokenize_df(dev_all, tokenizer, reverse=False, labeled=False)
    dev_rev = tokenize_df(dev_all, tokenizer, reverse=True, labeled=False)

    full_steps_per_ep = math.ceil(math.ceil(len(full_paired) / micro_bs) / grad_accum)
    model, opt, sched = init_model(model_dir, lr, full_steps_per_ep * max_epochs, device)
    t_refit = time.perf_counter()
    for ep in range(1, best_ep + 1):
        t0 = time.perf_counter()
        tr_loss = train_one_epoch(model, opt, sched, full_paired, collator, micro_bs, grad_accum, ep, device)
        print(f"  [{tag} REFIT] ep={ep}/{best_ep} ({time.perf_counter()-t0:.1f}s) loss={tr_loss:.4f}", flush=True)

    dev_f_logits = infer_logits(model, dev_fwd, tokenizer, device)
    dev_r_logits = infer_logits(model, dev_rev, tokenizer, device)
    dev_macro4, dev_per_t = eval_tracks_wf1(dev_all, dev_f_logits, dev_r_logits)
    print(
        f"[{tag} DEV] refit total={time.perf_counter()-t_refit:.1f}s | "
        f"DEV macro4={dev_macro4:.4f} (T1={dev_per_t[1]:.4f}, T2={dev_per_t[2]:.4f}, T3={dev_per_t[3]:.4f}, T4={dev_per_t[4]:.4f})",
        flush=True,
    )

    # Save refit checkpoint for future Test Set inference!
    ckpt_out = OUT_DIR / "checkpoints" / tag
    ckpt_out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(ckpt_out, safe_serialization=True)
    tokenizer.save_pretrained(ckpt_out)

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        val_fwd_logits=best_val_fwd,
        val_rev_logits=best_val_rev,
        dev_fwd_logits=dev_f_logits,
        dev_rev_logits=dev_r_logits,
        val_track=va_df["track"].to_numpy(dtype=np.int32),
        dev_track=dev_all["track"].to_numpy(dtype=np.int32),
    )
    meta_path.write_text(
        json.dumps(
            {
                "tag": tag,
                "lr": lr,
                "effective_batch_size": micro_bs * grad_accum,
                "max_epochs": max_epochs,
                "best_epoch": best_ep,
                "best_val_macro4_wf1": best_macro4,
                "dev_macro4_wf1": dev_macro4,
                "dev_per_track_wf1": dev_per_t,
                "history": history,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    del model, opt, sched
    gc.collect()
    torch.cuda.empty_cache()


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Joint Multilingual Pipeline on {device} ({torch.cuda.get_device_name(0) if device.type=='cuda' else 'cpu'})", flush=True)
    print(f"TF32 matmul={torch.backends.cuda.matmul.allow_tf32}, cudnn={torch.backends.cudnn.allow_tf32}", flush=True)

    train_all = load_all_tracks("train")
    dev_all = load_all_tracks("dev")
    val_pids = get_internal_val_pair_ids()

    # Model 1: mDeBERTa-v3-base-xnli (278M params, fast, strong multilingual disentangled attention)
    run_model_family(
        tag="mdeberta_v3_xnli_jsd_bi",
        model_dir=HF_DIR / "mdeberta_v3_xnli",
        lr=3e-5,
        micro_bs=32,
        grad_accum=1,
        max_epochs=5,
        train_all=train_all,
        dev_all=dev_all,
        val_pids=val_pids,
        device=device,
    )

    # Model 2: XLM-RoBERTa-large-xnli (560M params, heterogeneous large backbone, excels at Basque & cross-lingual)
    run_model_family(
        tag="xlmr_large_xnli_jsd_bi",
        model_dir=HF_DIR / "xlm_roberta_large_xnli",
        lr=1.5e-5,
        micro_bs=16,
        grad_accum=2,
        max_epochs=4,
        train_all=train_all,
        dev_all=dev_all,
        val_pids=val_pids,
        device=device,
    )
    print("ALL MULTILINGUAL JOINT MODELS COMPLETED!", flush=True)


if __name__ == "__main__":
    main()
