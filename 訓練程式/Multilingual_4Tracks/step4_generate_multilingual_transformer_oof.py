"""
Step 4: Complete 5-fold Pair-aware OOF for mDeBERTa-v3-base-xnli and XLM-RoBERTa-large-xnli.
Reuses verified Fold 0 validation logits and full-train refit Official Dev logits from
outputs/logits_cache/{tag}_val_and_dev_logits.npz (saving ~35 minutes!).
Only trains Folds 1, 2, 3, 4 with exact matching hyperparameters, scheduler horizon,
CW=0.1, RW=0.5, SEED=42, TF32=True, BF16=True.
"""

from __future__ import annotations

import gc
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold

import train_multilingual_joint as tmj

ROOT = Path(__file__).resolve().parent.parent / "Multilingual_4Tracks"
CACHE_DIR = ROOT / "outputs" / "logits_cache"
FOLD_CKPT_DIR = CACHE_DIR / "fold_ckpts"
HF_DIR = ROOT / "hf_models"
M19_M20_DIR = Path(__file__).resolve().parent.parent / "Track1_M19_M20_GroupF"

N_SPLITS = 5


def build_multilingual_folds(train_all: pd.DataFrame) -> np.ndarray:
    t1 = pd.read_csv(
        ROOT / "final_data" / "train" / "dico_nli_train_track1_participant_labeled.csv",
        dtype=str,
        keep_default_na=False,
    )
    sgkf = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=tmj.SEED)
    pair_to_fold = {}
    for fold, (_, va_idx) in enumerate(sgkf.split(t1[["text1", "text2"]], t1["label"], groups=t1["pair_id"])):
        for pid in t1.iloc[va_idx]["pair_id"].unique():
            assert pid not in pair_to_fold
            pair_to_fold[pid] = fold
    fold_ids = train_all["pair_id"].map(pair_to_fold).fillna(-1).to_numpy(dtype=np.int32)
    assert (fold_ids < 0).sum() == 0

    sp = pd.read_csv(M19_M20_DIR / "data" / "internal_split.csv", dtype=str, keep_default_na=False)
    sp_map = dict(zip(sp["instance_id"], sp["split"]))
    val_pids = set(t1.loc[t1["instance_id"].map(sp_map) == "validation", "pair_id"])
    assert set(train_all.loc[fold_ids == 0, "pair_id"]) == val_pids
    assert int((fold_ids == 0).sum()) == 5481
    return fold_ids


def run_oof_family(
    tag: str,
    model_dir: Path,
    lr: float,
    micro_bs: int,
    grad_accum: int,
    schedule_horizon: int,
    train_epochs: int,
    train_all: pd.DataFrame,
    fold_ids: np.ndarray,
    device: torch.device,
) -> None:
    out_path = CACHE_DIR / f"oof_{tag}.npz"
    if out_path.exists():
        print(f"[{tag}] Full 5-fold OOF cache already exists -> {out_path}", flush=True)
        return

    print("=" * 72, flush=True)
    print(
        f"[{tag}] Completing 5-fold OOF (lr={lr}, eff_bs={micro_bs*grad_accum}, "
        f"train_epochs={train_epochs}, schedule_horizon={schedule_horizon})",
        flush=True,
    )

    FOLD_CKPT_DIR.mkdir(parents=True, exist_ok=True)
    cached_path = CACHE_DIR / f"{tag}_val_and_dev_logits.npz"
    meta_path = CACHE_DIR / f"{tag}_meta.json"
    cached = np.load(cached_path)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    n = len(train_all)
    oof_fwd_logits = np.zeros((n, len(tmj.LABELS)), dtype=np.float64)
    oof_rev_logits = np.zeros((n, len(tmj.LABELS)), dtype=np.float64)

    # Verify and reuse Fold 0
    f0_idx = np.where(fold_ids == 0)[0]
    assert len(f0_idx) == cached["val_fwd_logits"].shape[0] == 5481, (
        f"Fold 0 shape mismatch: len={len(f0_idx)}, cached={cached['val_fwd_logits'].shape}"
    )
    f0_df = train_all.iloc[f0_idx].reset_index(drop=True)
    f0_m4, f0_per_t = tmj.eval_tracks_wf1(f0_df, cached["val_fwd_logits"], cached["val_rev_logits"])
    diff = abs(f0_m4 - float(meta["best_val_macro4_wf1"]))
    assert diff < 1e-6, f"Fold 0 cached W-F1 mismatch! recomputed={f0_m4}, meta={meta['best_val_macro4_wf1']}, diff={diff}"
    oof_fwd_logits[f0_idx] = cached["val_fwd_logits"]
    oof_rev_logits[f0_idx] = cached["val_rev_logits"]
    print(
        f"  [{tag}] Reused & verified Fold 0 cache (diff={diff:.2e}, macro4={f0_m4:.4f} | "
        f"T1={f0_per_t[1]:.4f}, T2={f0_per_t[2]:.4f}, T3={f0_per_t[3]:.4f}, T4={f0_per_t[4]:.4f})",
        flush=True,
    )

    from transformers import AutoTokenizer, DataCollatorWithPadding

    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False, use_fast=False)
    collator = DataCollatorWithPadding(tokenizer, return_tensors="pt")
    full_fwd = tmj.tokenize_df(train_all, tokenizer, reverse=False, labeled=True)
    full_rev = tmj.tokenize_df(train_all, tokenizer, reverse=True, labeled=False)

    t_all = time.perf_counter()
    for fold in range(1, N_SPLITS):
        va_idx = np.where(fold_ids == fold)[0]
        tr_idx = np.where(fold_ids != fold)[0]
        # Verify zero pair leakage
        assert not (set(train_all.iloc[tr_idx]["pair_id"]) & set(train_all.iloc[va_idx]["pair_id"]))

        fold_file = FOLD_CKPT_DIR / f"{tag}_fold{fold}.npz"
        if fold_file.exists():
            d = np.load(fold_file)
            assert np.array_equal(d["va_idx"], va_idx), f"va_idx mismatch in cached {fold_file}"
            oof_fwd_logits[va_idx] = d["fwd_logits"]
            oof_rev_logits[va_idx] = d["rev_logits"]
            fm4, _ = tmj.eval_tracks_wf1(train_all.iloc[va_idx].reset_index(drop=True), d["fwd_logits"], d["rev_logits"])
            print(f"  [{tag}] Loaded cached Fold {fold} (macro4={fm4:.4f})", flush=True)
            continue

        t_fold = time.perf_counter()
        tr_paired = [(full_fwd[i], full_rev[i]) for i in tr_idx]
        va_fwd = [full_fwd[i] for i in va_idx]
        va_rev = [full_rev[i] for i in va_idx]
        steps_per_ep = math.ceil(math.ceil(len(tr_paired) / micro_bs) / grad_accum)

        model, opt, sched = tmj.init_model(model_dir, lr, steps_per_ep * schedule_horizon, device)
        for ep in range(1, train_epochs + 1):
            t_ep = time.perf_counter()
            tr_loss = tmj.train_one_epoch(model, opt, sched, tr_paired, collator, micro_bs, grad_accum, ep, device)
            print(
                f"  [{tag} FOLD {fold}] ep={ep}/{train_epochs} ({time.perf_counter()-t_ep:.1f}s) loss={tr_loss:.4f}",
                flush=True,
            )

        f_fwd = tmj.infer_logits(model, va_fwd, tokenizer, device)
        f_rev = tmj.infer_logits(model, va_rev, tokenizer, device)
        fm4, fpt = tmj.eval_tracks_wf1(train_all.iloc[va_idx].reset_index(drop=True), f_fwd, f_rev)
        print(
            f"  [{tag} FOLD {fold} DONE] ({time.perf_counter()-t_fold:.1f}s) | "
            f"macro4={fm4:.4f} (T1={fpt[1]:.4f}, T2={fpt[2]:.4f}, T3={fpt[3]:.4f}, T4={fpt[4]:.4f})",
            flush=True,
        )

        oof_fwd_logits[va_idx] = f_fwd
        oof_rev_logits[va_idx] = f_rev
        np.savez_compressed(fold_file, va_idx=va_idx, fwd_logits=f_fwd, rev_logits=f_rev)

        del model, opt, sched
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Final full 5-fold OOF metrics
    oof_m4, oof_pt = tmj.eval_tracks_wf1(train_all, oof_fwd_logits, oof_rev_logits)
    print(
        f"[{tag} ALL 5-FOLD OOF] ({time.perf_counter()-t_all:.1f}s) | "
        f"MACRO-4={oof_m4:.4f} (T1={oof_pt[1]:.4f}, T2={oof_pt[2]:.4f}, T3={oof_pt[3]:.4f}, T4={oof_pt[4]:.4f})",
        flush=True,
    )

    np.savez_compressed(
        out_path,
        fold_ids=fold_ids,
        oof_fwd_logits=oof_fwd_logits,
        oof_rev_logits=oof_rev_logits,
        dev_fwd_logits=cached["dev_fwd_logits"],
        dev_rev_logits=cached["dev_rev_logits"],
    )
    print(f"[{tag}] Saved complete 5-fold OOF + Dev logits -> {out_path}", flush=True)


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"[Step 4] Multilingual Transformer 5-Fold OOF on {device} "
        f"({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'}) | "
        f"TF32 matmul={torch.backends.cuda.matmul.allow_tf32}",
        flush=True,
    )
    train_all = tmj.load_all_tracks("train")
    fold_ids = build_multilingual_folds(train_all)

    # Model 1: mDeBERTa-v3-base-xnli (best_epoch=3, schedule_horizon=5)
    run_oof_family(
        tag="mdeberta_v3_xnli_jsd_bi",
        model_dir=HF_DIR / "mdeberta_v3_xnli",
        lr=3e-5,
        micro_bs=32,
        grad_accum=1,
        schedule_horizon=5,
        train_epochs=3,
        train_all=train_all,
        fold_ids=fold_ids,
        device=device,
    )

    # Model 2: XLM-RoBERTa-large-xnli (best_epoch=4, schedule_horizon=4)
    run_oof_family(
        tag="xlmr_large_xnli_jsd_bi",
        model_dir=HF_DIR / "xlm_roberta_large_xnli",
        lr=1.5e-5,
        micro_bs=16,
        grad_accum=2,
        schedule_horizon=4,
        train_epochs=4,
        train_all=train_all,
        fold_ids=fold_ids,
        device=device,
    )
    print("[Step 4] ALL MULTILINGUAL TRANSFORMER 5-FOLD OOF COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
