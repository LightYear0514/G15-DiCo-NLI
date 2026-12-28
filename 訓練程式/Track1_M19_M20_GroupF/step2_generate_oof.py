"""
Step 2: Generate Pair-aware 5-fold Out-of-Fold (OOF) predictions and raw logits
for M15, M16, M18, M10, and calibrated M06.

Design guarantees zero leakage:
- All 5 base models share the exact same StratifiedGroupKFold(n_splits=5, shuffle=True, seed=42)
  grouped by pair_id (verified Fold 0 == saved internal_split.csv).
- M15 (epoch 7, forward) and M16 (epoch 6, bidirectional RW=0.50) share the exact same pure-CE
  training trajectory (lr=5e-5, bs=8, horizon=8, seed=42) matching train_m15.py & train_m16.py.
- M18 uses the exact CE + 0.1 * masked JSD training loop (lr=3e-5, bs=8, horizon=8, epochs=6,
  seed=42) matching train_m18.py.
- M10 uses the frozen SBERT embeddings cache (m10_train_embeddings.npz / m10_dev_embeddings.npz)
  with exact locked XGBoost hyperparameters (max_depth=4, lr=0.1, reg_lambda=1.0, rounds=300).
- M06 fits TF-IDF, shared cosine, StandardScaler, LinearSVC (C=1.0, balanced), and an inner
  3-fold pair-aware Platt calibrator strictly inside each outer fold.
- Per-fold DeBERTa results are cached under cache_oof/fold_ckpts/ for full resumability.
"""

from __future__ import annotations

import gc
import importlib.util
import json
import math
import random
import time
from pathlib import Path
from typing import Dict, List, Tuple

import nltk
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, log_loss
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    get_linear_schedule_with_warmup,
)
from xgboost import XGBClassifier

from common_utils import (
    BASE_INPUTS_DIR,
    LABELS,
    LABEL_TO_ID,
    MAX_LENGTH,
    MODEL_ID,
    MODEL_REVISION,
    N_SPLITS,
    OOF_DIR,
    REV,
    ROOT,
    SEED,
    build_pair_aware_folds,
    fuse_bidirectional,
    read_dataset,
    softmax_np,
)

LOCAL_PRETRAINED_DIR = ROOT / "hf_pretrained_deberta_nli"
LOCAL_NLTK_DIR = ROOT / "nltk_data"
if str(LOCAL_NLTK_DIR) not in nltk.data.path:
    nltk.data.path.insert(0, str(LOCAL_NLTK_DIR))

WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.1
GRAD_CLIP = 1.0
SCHEDULE_HORIZON = 8
FOLD_CKPT_DIR = OOF_DIR / "fold_ckpts"


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def replace_nli_head(model) -> torch.nn.Module:
    if model.config.num_labels != 3 or model.classifier.out_features != 3:
        raise ValueError("Expected a 3-class NLI checkpoint")
    old = model.classifier
    new = torch.nn.Linear(
        old.in_features, len(LABELS), device=old.weight.device, dtype=old.weight.dtype
    )
    torch.nn.init.normal_(new.weight, mean=0.0, std=model.config.initializer_range)
    torch.nn.init.zeros_(new.bias)
    model.classifier = new
    model.num_labels = len(LABELS)
    model.config.num_labels = len(LABELS)
    model.config.id2label = {i: lbl for i, lbl in enumerate(LABELS)}
    model.config.label2id = dict(LABEL_TO_ID)
    return model


def initialize_deberta(lr: float, device: torch.device, steps_per_epoch: int, horizon: int = SCHEDULE_HORIZON):
    set_seed(SEED)
    if LOCAL_PRETRAINED_DIR.exists():
        model = AutoModelForSequenceClassification.from_pretrained(
            LOCAL_PRETRAINED_DIR, local_files_only=True, trust_remote_code=False, use_safetensors=True
        ).float()
    else:
        model = AutoModelForSequenceClassification.from_pretrained(
            MODEL_ID, revision=MODEL_REVISION, trust_remote_code=False, use_safetensors=True
        ).float()
    set_seed(SEED)
    model = replace_nli_head(model).to(device)
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if param.requires_grad:
            (no_decay if name.endswith(".bias") or "LayerNorm." in name else decay).append(param)
    optimizer = torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": WEIGHT_DECAY},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=lr,
    )
    total_steps = steps_per_epoch * horizon
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=math.ceil(total_steps * WARMUP_RATIO),
        num_training_steps=total_steps,
    )
    return model, optimizer, scheduler


def tokenize_items(df: pd.DataFrame, tokenizer, reverse: bool = False, labeled: bool = True) -> List[Dict]:
    t1 = df["text2"].tolist() if reverse else df["text1"].tolist()
    t2 = df["text1"].tolist() if reverse else df["text2"].tolist()
    enc = tokenizer(t1, t2, truncation=True, max_length=MAX_LENGTH)
    items = []
    labels = df["label"].tolist() if labeled else None
    for i in range(len(df)):
        row = {k: enc[k][i] for k in enc}
        if labeled:
            row["labels"] = LABEL_TO_ID[labels[i]]
        items.append(row)
    return items


@torch.inference_mode()
def predict_logits(model, items: List[Dict], tokenizer, device: torch.device, batch_size: int = 32) -> np.ndarray:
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
        logits = model(**batch).logits
        parts.append(logits.detach().cpu().float().numpy())
    return np.vstack(parts).astype(np.float64)


def consistency_jsd(logits_forward: torch.Tensor, logits_reverse: torch.Tensor) -> torch.Tensor:
    perm = [LABEL_TO_ID[REV.get(c, c)] for c in LABELS]
    logp = torch.nn.functional.log_softmax(logits_forward.float(), dim=1)
    logq = torch.nn.functional.log_softmax(logits_reverse[:, perm].float(), dim=1)
    logm = torch.logaddexp(logp, logq) - math.log(2.0)
    js = 0.5 * ((logp.exp() * (logp - logm)).sum(dim=1) + (logq.exp() * (logq - logm)).sum(dim=1))
    return js.clamp_min(0.0)


def train_epoch_ce(model, optimizer, scheduler, batches, device: torch.device, use_bf16: bool = True) -> float:
    model.train()
    loss_sum, count = 0.0, 0
    for batch in batches:
        batch = {k: v.to(device) for k, v in batch.items()}
        n = len(batch["labels"])
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16 and device.type == "cuda"):
            loss = model(**batch).loss
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite CE loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        optimizer.step()
        scheduler.step()
        loss_sum += float(loss.item()) * n
        count += n
    return loss_sum / max(1, count)


def train_epoch_jsd(
    model, optimizer, scheduler, batches, device: torch.device, cw: float = 0.1, use_bf16: bool = True
) -> float:
    model.train()
    loss_sum, count = 0.0, 0
    for original, reverse, indices in batches:
        original = {k: v.to(device) for k, v in original.items()}
        n = len(original["labels"])
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16 and device.type == "cuda"):
            outputs = model(**original)
            ce = outputs.loss
            consistency = ce.new_zeros(())
            if cw > 0 and indices:
                reverse = {k: v.to(device) for k, v in reverse.items()}
                rev_logits = model(**reverse).logits
                js = consistency_jsd(outputs.logits[indices], rev_logits)
                consistency = js.sum() / n
            loss = ce + cw * consistency
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite JSD loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        optimizer.step()
        scheduler.step()
        loss_sum += float(loss.item()) * n
        count += n
    return loss_sum / max(1, count)


def generate_m10_oof(train_df: pd.DataFrame, dev_df: pd.DataFrame, fold_ids: np.ndarray) -> None:
    out_path = OOF_DIR / "oof_m10.npz"
    if out_path.exists():
        print(f"[M10] Cached OOF found -> {out_path}", flush=True)
        return
    t0 = time.perf_counter()
    print("[M10] Generating 5-fold pair-aware OOF using cached SBERT embeddings...", flush=True)
    tr_cache = np.load(BASE_INPUTS_DIR / "m10_train_embeddings.npz", allow_pickle=False)
    dv_cache = np.load(BASE_INPUTS_DIR / "m10_dev_embeddings.npz", allow_pickle=False)

    def fuse_sbert(u, v):
        return np.concatenate([u, v, u - v, np.abs(u - v), u * v], axis=1).astype(np.float64, copy=False)

    X_tr = fuse_sbert(tr_cache["u"], tr_cache["v"])
    X_dv = fuse_sbert(dv_cache["u"], dv_cache["v"])
    y_tr = np.array([LABEL_TO_ID[x] for x in train_df["label"]], dtype=np.int32)

    cfg = json.loads((BASE_INPUTS_DIR / "m10_best_config.json").read_text(encoding="utf-8"))
    oof_probs = np.zeros((len(train_df), len(LABELS)), dtype=np.float64)

    for fold in range(N_SPLITS):
        tr_mask = fold_ids != fold
        va_mask = fold_ids == fold
        clf = XGBClassifier(
            objective="multi:softprob",
            num_class=len(LABELS),
            eval_metric="mlogloss",
            n_estimators=int(cfg["best_round"]),
            max_depth=int(cfg["max_depth"]),
            learning_rate=float(cfg["learning_rate"]),
            reg_lambda=float(cfg["reg_lambda"]),
            reg_alpha=0.0,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=1,
            gamma=0,
            tree_method="hist",
            max_bin=64,
            n_jobs=4,
            random_state=SEED,
            verbosity=0,
        )
        clf.fit(X_tr[tr_mask], y_tr[tr_mask])
        oof_probs[va_mask] = clf.predict_proba(X_tr[va_mask])
        f_wf1 = f1_score(y_tr[va_mask], np.argmax(oof_probs[va_mask], axis=1), average="weighted")
        print(f"  M10 fold {fold}: val_wf1={f_wf1:.6f}", flush=True)

    # Also read exact saved dev predictions for M10
    saved_dev = pd.read_csv(BASE_INPUTS_DIR / "m10_dev_predictions.csv")
    dev_probs = saved_dev[[f"prob_{c}" for c in LABELS]].to_numpy(dtype=np.float64)

    oof_wf1 = f1_score(y_tr, np.argmax(oof_probs, axis=1), average="weighted")
    oof_ll = log_loss(y_tr, oof_probs)
    print(f"[M10] OOF complete in {time.perf_counter()-t0:.1f}s | OOF W-F1={oof_wf1:.6f}, LogLoss={oof_ll:.6f}", flush=True)
    np.savez_compressed(out_path, oof_probs=oof_probs, dev_probs=dev_probs, fold_ids=fold_ids)


def generate_m06_oof(train_df: pd.DataFrame, dev_df: pd.DataFrame, fold_ids: np.ndarray) -> None:
    out_path = OOF_DIR / "oof_m06_calibrated.npz"
    if out_path.exists():
        print(f"[M06] Cached calibrated OOF found -> {out_path}", flush=True)
        return
    t0 = time.perf_counter()
    print("[M06] Generating 5-fold pair-aware OOF + inner 3-fold Platt calibration...", flush=True)

    spec = importlib.util.spec_from_file_location("m06_mod", BASE_INPUTS_DIR / "train_m06.py")
    m06 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m06)
    m06.wordnet_ready()

    cfg = json.loads((BASE_INPUTS_DIR / "m06_best_config.json").read_text(encoding="utf-8"))
    raw_tr = m06.raw_features(train_df)
    raw_dv = m06.raw_features(dev_df)
    y_tr = np.array([LABEL_TO_ID[x] for x in train_df["label"]], dtype=np.int32)

    oof_margins = np.zeros((len(train_df), len(LABELS)), dtype=np.float64)
    oof_cal_probs = np.zeros((len(train_df), len(LABELS)), dtype=np.float64)

    def fit_calibrated_svm(df_sub: pd.DataFrame, raw_sub: pd.DataFrame, y_sub: np.ndarray):
        # Inner 3-fold pair-aware OOF margins for leak-free Platt calibration
        inner_sgkf = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=SEED)
        inner_margins = np.zeros((len(df_sub), len(LABELS)), dtype=np.float64)
        for itr, iva in inner_sgkf.split(df_sub[["text1", "text2"]], y_sub, groups=df_sub["pair_id"]):
            t_tr, f_tr, _, st = m06.fit_features(df_sub.iloc[itr], raw_sub.iloc[itr], cfg)
            t_va, f_va, _ = m06.transform_features(df_sub.iloc[iva], raw_sub.iloc[iva], st)
            X_itr = m06.fuse(t_tr, f_tr, cfg["feature_weight"])
            X_iva = m06.fuse(t_va, f_va, cfg["feature_weight"])
            svm_in, _ = m06.fit_svm(cfg, X_itr, y_sub[itr])
            inner_margins[iva] = svm_in.decision_function(X_iva)
        calibrator = LogisticRegression(C=1.0, max_iter=1000, random_state=SEED)
        calibrator.fit(inner_margins, y_sub)

        # Fit full outer-train SVM
        t_full, f_full, _, st_full = m06.fit_features(df_sub, raw_sub, cfg)
        X_full = m06.fuse(t_full, f_full, cfg["feature_weight"])
        svm_full, _ = m06.fit_svm(cfg, X_full, y_sub)
        return svm_full, st_full, calibrator

    for fold in range(N_SPLITS):
        tr_idx = np.where(fold_ids != fold)[0]
        va_idx = np.where(fold_ids == fold)[0]
        svm, st, cal = fit_calibrated_svm(train_df.iloc[tr_idx], raw_tr.iloc[tr_idx], y_tr[tr_idx])
        t_va, f_va, _ = m06.transform_features(train_df.iloc[va_idx], raw_tr.iloc[va_idx], st)
        X_va = m06.fuse(t_va, f_va, cfg["feature_weight"])
        margins = svm.decision_function(X_va)
        probs = cal.predict_proba(margins)
        oof_margins[va_idx] = margins
        oof_cal_probs[va_idx] = probs
        f_wf1 = f1_score(y_tr[va_idx], np.argmax(probs, axis=1), average="weighted")
        print(f"  M06 fold {fold}: cal val_wf1={f_wf1:.6f}", flush=True)

    # Full-train calibrated M06 for Official Dev
    svm_all, st_all, cal_all = fit_calibrated_svm(train_df, raw_tr, y_tr)
    t_dv, f_dv, _ = m06.transform_features(dev_df, raw_dv, st_all)
    X_dv = m06.fuse(t_dv, f_dv, cfg["feature_weight"])
    dev_margins = svm_all.decision_function(X_dv)
    dev_cal_probs = cal_all.predict_proba(dev_margins)

    oof_wf1 = f1_score(y_tr, np.argmax(oof_cal_probs, axis=1), average="weighted")
    oof_ll = log_loss(y_tr, oof_cal_probs)
    print(f"[M06] Calibrated OOF complete in {time.perf_counter()-t0:.1f}s | OOF W-F1={oof_wf1:.6f}, LogLoss={oof_ll:.6f}", flush=True)
    np.savez_compressed(
        out_path,
        oof_margins=oof_margins,
        oof_cal_probs=oof_cal_probs,
        dev_margins=dev_margins,
        dev_cal_probs=dev_cal_probs,
        fold_ids=fold_ids,
    )


def generate_m15_m16_oof(train_df: pd.DataFrame, fold_ids: np.ndarray, device: torch.device) -> None:
    out_path = OOF_DIR / "oof_m15_m16.npz"
    if out_path.exists():
        print(f"[M15/M16] Cached OOF found -> {out_path}", flush=True)
        return

    FOLD_CKPT_DIR.mkdir(parents=True, exist_ok=True)
    tok_src = LOCAL_PRETRAINED_DIR if LOCAL_PRETRAINED_DIR.exists() else MODEL_ID
    tok_kw = {"local_files_only": True} if LOCAL_PRETRAINED_DIR.exists() else {"revision": MODEL_REVISION}
    tokenizer = AutoTokenizer.from_pretrained(tok_src, trust_remote_code=False, use_fast=False, **tok_kw)
    collator = DataCollatorWithPadding(tokenizer, return_tensors="pt")
    full_fwd = tokenize_items(train_df, tokenizer, reverse=False, labeled=True)
    full_rev = tokenize_items(train_df, tokenizer, reverse=True, labeled=False)
    y_tr = np.array([LABEL_TO_ID[x] for x in train_df["label"]], dtype=np.int32)

    n = len(train_df)
    m15_fwd_logits = np.zeros((n, len(LABELS)), dtype=np.float64)
    m15_rev_logits = np.zeros((n, len(LABELS)), dtype=np.float64)
    m16_fwd_logits = np.zeros((n, len(LABELS)), dtype=np.float64)
    m16_rev_logits = np.zeros((n, len(LABELS)), dtype=np.float64)

    t_all = time.perf_counter()
    for fold in range(N_SPLITS):
        fold_file = FOLD_CKPT_DIR / f"m15_m16_fold{fold}.npz"
        tr_idx = np.where(fold_ids != fold)[0]
        va_idx = np.where(fold_ids == fold)[0]

        if fold_file.exists():
            d = np.load(fold_file)
            m16_fwd_logits[va_idx] = d["m16_fwd_logits"]
            m16_rev_logits[va_idx] = d["m16_rev_logits"]
            m15_fwd_logits[va_idx] = d["m15_fwd_logits"]
            m15_rev_logits[va_idx] = d["m15_rev_logits"]
            print(f"[M15/M16] Loaded cached fold {fold}", flush=True)
            continue

        t0 = time.perf_counter()
        tr_items = [full_fwd[i] for i in tr_idx]
        va_fwd = [full_fwd[i] for i in va_idx]
        va_rev = [full_rev[i] for i in va_idx]
        steps_per_epoch = math.ceil(len(tr_items) / 8)

        model, optimizer, scheduler = initialize_deberta(
            lr=5e-5, device=device, steps_per_epoch=steps_per_epoch, horizon=SCHEDULE_HORIZON
        )
        f_m16_fwd = f_m16_rev = f_m15_fwd = f_m15_rev = None

        for ep in range(1, 8):  # Epochs 1..7 (capture M16 @ ep6, M15 @ ep7)
            rng = torch.Generator().manual_seed(SEED + ep - 1)
            dl = DataLoader(tr_items, batch_size=8, shuffle=True, collate_fn=collator, generator=rng)
            tr_loss = train_epoch_ce(model, optimizer, scheduler, dl, device, use_bf16=True)
            if ep == 6:
                f_m16_fwd = predict_logits(model, va_fwd, tokenizer, device)
                f_m16_rev = predict_logits(model, va_rev, tokenizer, device)
                bi_p = fuse_bidirectional(softmax_np(f_m16_fwd), softmax_np(f_m16_rev), 0.5)
                wf1_16 = f1_score(y_tr[va_idx], np.argmax(bi_p, axis=1), average="weighted")
                print(f"  [M15/M16] fold {fold} ep6 (M16): tr_loss={tr_loss:.4f}, val_bi_wf1={wf1_16:.6f}", flush=True)
            elif ep == 7:
                f_m15_fwd = predict_logits(model, va_fwd, tokenizer, device)
                f_m15_rev = predict_logits(model, va_rev, tokenizer, device)
                fwd_p = softmax_np(f_m15_fwd)
                wf1_15 = f1_score(y_tr[va_idx], np.argmax(fwd_p, axis=1), average="weighted")
                print(
                    f"  [M15/M16] fold {fold} ep7 (M15): tr_loss={tr_loss:.4f}, val_fwd_wf1={wf1_15:.6f} "
                    f"({time.perf_counter()-t0:.1f}s)",
                    flush=True,
                )

        m16_fwd_logits[va_idx] = f_m16_fwd
        m16_rev_logits[va_idx] = f_m16_rev
        m15_fwd_logits[va_idx] = f_m15_fwd
        m15_rev_logits[va_idx] = f_m15_rev
        np.savez_compressed(
            fold_file,
            va_idx=va_idx,
            m16_fwd_logits=f_m16_fwd,
            m16_rev_logits=f_m16_rev,
            m15_fwd_logits=f_m15_fwd,
            m15_rev_logits=f_m15_rev,
        )
        del model, optimizer, scheduler
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    m15_fwd_probs = softmax_np(m15_fwd_logits)
    m15_bi_probs = fuse_bidirectional(m15_fwd_probs, softmax_np(m15_rev_logits), 0.5)
    m16_fwd_probs = softmax_np(m16_fwd_logits)
    m16_bi_probs = fuse_bidirectional(m16_fwd_probs, softmax_np(m16_rev_logits), 0.5)

    print(
        f"[M15/M16] 5-fold OOF finished in {time.perf_counter()-t_all:.1f}s | "
        f"M15 OOF W-F1={f1_score(y_tr, np.argmax(m15_fwd_probs, 1), average='weighted'):.6f} | "
        f"M16 OOF W-F1={f1_score(y_tr, np.argmax(m16_bi_probs, 1), average='weighted'):.6f}",
        flush=True,
    )
    np.savez_compressed(
        out_path,
        fold_ids=fold_ids,
        m15_fwd_logits=m15_fwd_logits,
        m15_rev_logits=m15_rev_logits,
        m15_fwd_probs=m15_fwd_probs,
        m15_bi_probs=m15_bi_probs,
        m16_fwd_logits=m16_fwd_logits,
        m16_rev_logits=m16_rev_logits,
        m16_fwd_probs=m16_fwd_probs,
        m16_bi_probs=m16_bi_probs,
    )


def generate_m18_oof(train_df: pd.DataFrame, fold_ids: np.ndarray, device: torch.device) -> None:
    out_path = OOF_DIR / "oof_m18.npz"
    if out_path.exists():
        print(f"[M18] Cached OOF found -> {out_path}", flush=True)
        return

    FOLD_CKPT_DIR.mkdir(parents=True, exist_ok=True)
    tok_src = LOCAL_PRETRAINED_DIR if LOCAL_PRETRAINED_DIR.exists() else MODEL_ID
    tok_kw = {"local_files_only": True} if LOCAL_PRETRAINED_DIR.exists() else {"revision": MODEL_REVISION}
    tokenizer = AutoTokenizer.from_pretrained(tok_src, trust_remote_code=False, use_fast=False, **tok_kw)
    collator = DataCollatorWithPadding(tokenizer, return_tensors="pt")
    full_fwd = tokenize_items(train_df, tokenizer, reverse=False, labeled=True)
    full_rev = tokenize_items(train_df, tokenizer, reverse=True, labeled=False)
    rev_label_ids = {LABEL_TO_ID[x] for x in REV}
    y_tr = np.array([LABEL_TO_ID[x] for x in train_df["label"]], dtype=np.int32)

    def collate_paired(rows):
        orig = collator([r[0] for r in rows])
        indices = [i for i, r in enumerate(rows) if r[0]["labels"] in rev_label_ids]
        rev = collator([r[1] for i, r in enumerate(rows) if i in indices]) if indices else None
        return orig, rev, indices

    n = len(train_df)
    m18_fwd_logits = np.zeros((n, len(LABELS)), dtype=np.float64)
    m18_rev_logits = np.zeros((n, len(LABELS)), dtype=np.float64)

    t_all = time.perf_counter()
    for fold in range(N_SPLITS):
        fold_file = FOLD_CKPT_DIR / f"m18_fold{fold}.npz"
        tr_idx = np.where(fold_ids != fold)[0]
        va_idx = np.where(fold_ids == fold)[0]

        if fold_file.exists():
            d = np.load(fold_file)
            m18_fwd_logits[va_idx] = d["m18_fwd_logits"]
            m18_rev_logits[va_idx] = d["m18_rev_logits"]
            print(f"[M18] Loaded cached fold {fold}", flush=True)
            continue

        t0 = time.perf_counter()
        tr_paired = [(full_fwd[i], full_rev[i]) for i in tr_idx]
        va_fwd = [full_fwd[i] for i in va_idx]
        va_rev = [full_rev[i] for i in va_idx]
        steps_per_epoch = math.ceil(len(tr_paired) / 8)

        model, optimizer, scheduler = initialize_deberta(
            lr=3e-5, device=device, steps_per_epoch=steps_per_epoch, horizon=SCHEDULE_HORIZON
        )
        for ep in range(1, 7):  # Epochs 1..6
            rng = torch.Generator().manual_seed(SEED + ep - 1)
            dl = DataLoader(tr_paired, batch_size=8, shuffle=True, collate_fn=collate_paired, generator=rng)
            tr_loss = train_epoch_jsd(model, optimizer, scheduler, dl, device, cw=0.1, use_bf16=True)

        f_fwd = predict_logits(model, va_fwd, tokenizer, device)
        f_rev = predict_logits(model, va_rev, tokenizer, device)
        bi_p = fuse_bidirectional(softmax_np(f_fwd), softmax_np(f_rev), 0.5)
        wf1_18 = f1_score(y_tr[va_idx], np.argmax(bi_p, axis=1), average="weighted")
        print(
            f"  [M18] fold {fold} ep6: tr_loss={tr_loss:.4f}, val_bi_wf1={wf1_18:.6f} "
            f"({time.perf_counter()-t0:.1f}s)",
            flush=True,
        )

        m18_fwd_logits[va_idx] = f_fwd
        m18_rev_logits[va_idx] = f_rev
        np.savez_compressed(fold_file, va_idx=va_idx, m18_fwd_logits=f_fwd, m18_rev_logits=f_rev)

        del model, optimizer, scheduler
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    m18_fwd_probs = softmax_np(m18_fwd_logits)
    m18_bi_probs = fuse_bidirectional(m18_fwd_probs, softmax_np(m18_rev_logits), 0.5)
    print(
        f"[M18] 5-fold OOF finished in {time.perf_counter()-t_all:.1f}s | "
        f"M18 OOF W-F1={f1_score(y_tr, np.argmax(m18_bi_probs, 1), average='weighted'):.6f}",
        flush=True,
    )
    np.savez_compressed(
        out_path,
        fold_ids=fold_ids,
        m18_fwd_logits=m18_fwd_logits,
        m18_rev_logits=m18_rev_logits,
        m18_fwd_probs=m18_fwd_probs,
        m18_bi_probs=m18_bi_probs,
    )


def main() -> None:
    OOF_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Step 2] Running 5-fold Pair-aware OOF on device={device}", flush=True)
    if device.type == "cuda":
        print(f"  GPU: {torch.cuda.get_device_name(0)}", flush=True)

    train_df = read_dataset("train", "participant_labeled")
    dev_df = read_dataset("dev", "participant_labeled")
    fold_ids = build_pair_aware_folds(train_df)
    print(f"  Verified 5-fold pair-aware splits (n={len(train_df)}, Fold 0 == internal_split.csv)", flush=True)

    generate_m10_oof(train_df, dev_df, fold_ids)
    generate_m06_oof(train_df, dev_df, fold_ids)
    generate_m15_m16_oof(train_df, fold_ids, device)
    generate_m18_oof(train_df, fold_ids, device)
    print("[Step 2] ALL 5-fold OOF predictions & logits generated successfully!", flush=True)


if __name__ == "__main__":
    main()
