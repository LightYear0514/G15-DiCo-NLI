"""
Step 3: Generate Multilingual M10 (intfloat/multilingual-e5-base + XGBoost)
5-fold Pair-aware OOF & Official Dev predictions across Tracks 1-4.
"""

from __future__ import annotations

import gc
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score, log_loss
from sklearn.model_selection import StratifiedGroupKFold
from transformers import AutoModel, AutoTokenizer
from xgboost import XGBClassifier

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

ROOT = Path(__file__).resolve().parent.parent / "Multilingual_4Tracks"
DATA_TRAIN_DIR = ROOT / "final_data" / "train"
DATA_DEV_DIR = ROOT / "final_data" / "dev"
HF_E5_DIR = ROOT / "hf_models" / "multilingual_e5_base"
CACHE_DIR = ROOT / "outputs" / "logits_cache"
M19_M20_DIR = Path(__file__).resolve().parent.parent / "Track1_M19_M20_GroupF"

SEED = 42
N_SPLITS = 5
MAX_LENGTH = 128
LABELS = ["BACKWARD_ENTAILMENT", "EQUIVALENCE", "FORWARD_ENTAILMENT", "NEGATIVE_OTHER"]
LABEL_TO_ID = {lbl: i for i, lbl in enumerate(LABELS)}
REV = {
    "FORWARD_ENTAILMENT": "BACKWARD_ENTAILMENT",
    "BACKWARD_ENTAILMENT": "FORWARD_ENTAILMENT",
    "EQUIVALENCE": "EQUIVALENCE",
}


def load_all_tracks(split: str) -> pd.DataFrame:
    base = DATA_TRAIN_DIR if split == "train" else DATA_DEV_DIR
    frames = []
    for t in (1, 2, 3, 4):
        df = pd.read_csv(
            base / f"dico_nli_{split}_track{t}_participant_labeled.csv",
            dtype=str,
            keep_default_na=False,
        )
        df["track"] = t
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def build_multilingual_folds(train_all: pd.DataFrame) -> np.ndarray:
    t1 = pd.read_csv(
        DATA_TRAIN_DIR / "dico_nli_train_track1_participant_labeled.csv",
        dtype=str,
        keep_default_na=False,
    )
    sgkf = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    pair_to_fold = {}
    for fold, (_, va_idx) in enumerate(sgkf.split(t1[["text1", "text2"]], t1["label"], groups=t1["pair_id"])):
        for pid in t1.iloc[va_idx]["pair_id"].unique():
            assert pid not in pair_to_fold, f"Duplicate pair_id across folds: {pid}"
            pair_to_fold[pid] = fold

    fold_ids = train_all["pair_id"].map(pair_to_fold).fillna(-1).to_numpy(dtype=np.int32)
    assert (fold_ids < 0).sum() == 0, "Unassigned rows in fold_ids!"

    # Verify Fold 0 strictly matches Track 1 internal_split.csv
    sp = pd.read_csv(M19_M20_DIR / "data" / "internal_split.csv", dtype=str, keep_default_na=False)
    sp_map = dict(zip(sp["instance_id"], sp["split"]))
    val_pids = set(t1.loc[t1["instance_id"].map(sp_map) == "validation", "pair_id"])
    f0_pids = set(train_all.loc[fold_ids == 0, "pair_id"])
    assert f0_pids == val_pids, "Fold 0 pair_ids do not match internal_split.csv!"
    assert int((fold_ids == 0).sum()) == 5481, f"Expected 5481 Fold 0 rows, got {(fold_ids == 0).sum()}"
    return fold_ids


def fuse_bidirectional(forward: np.ndarray, reverse: np.ndarray, weight: float = 0.5) -> np.ndarray:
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


@torch.inference_mode()
def extract_e5_embeddings(train_all: pd.DataFrame, dev_all: pd.DataFrame) -> dict[str, np.ndarray]:
    emb_path = CACHE_DIR / "e5_embeddings_all_tracks.npz"
    if emb_path.exists():
        print(f"[E5] Loading cached embeddings -> {emb_path}", flush=True)
        d = np.load(emb_path)
        return {k: d[k] for k in ("u_train", "v_train", "u_dev", "v_dev")}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[E5] Extracting multilingual-e5-base embeddings on {device} ...", flush=True)
    t0 = time.perf_counter()

    all_phrases = (
        train_all["text1"].tolist()
        + train_all["text2"].tolist()
        + dev_all["text1"].tolist()
        + dev_all["text2"].tolist()
    )
    unique_texts = list(dict.fromkeys(all_phrases))
    text_to_idx = {s: i for i, s in enumerate(unique_texts)}
    print(f"  Unique phrases across all 4 tracks (train+dev): {len(unique_texts)}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(HF_E5_DIR, local_files_only=True)
    model = AutoModel.from_pretrained(HF_E5_DIR, local_files_only=True).to(device)
    model.eval()

    bs = 256
    prefixed = ["query: " + s for s in unique_texts]
    chunks = []
    for start in range(0, len(prefixed), bs):
        batch_texts = prefixed[start : start + bs]
        enc = tokenizer(
            batch_texts,
            max_length=MAX_LENGTH,
            padding=True,
            truncation=True,
            return_tensors="pt",
        )
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out = model(**enc)
            hidden = out.last_hidden_state.float()
        mask = enc["attention_mask"].unsqueeze(-1).expand(hidden.size()).float()
        summed = torch.sum(hidden * mask, dim=1)
        counts = torch.clamp(mask.sum(dim=1), min=1e-9)
        emb = F.normalize(summed / counts, p=2, dim=1)
        chunks.append(emb.cpu().numpy().astype(np.float32))

    mat = np.vstack(chunks).astype(np.float32)
    assert np.isfinite(mat).all(), "Non-finite E5 embeddings!"

    u_train = mat[[text_to_idx[s] for s in train_all["text1"].tolist()]]
    v_train = mat[[text_to_idx[s] for s in train_all["text2"].tolist()]]
    u_dev = mat[[text_to_idx[s] for s in dev_all["text1"].tolist()]]
    v_dev = mat[[text_to_idx[s] for s in dev_all["text2"].tolist()]]

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(emb_path, u_train=u_train, v_train=v_train, u_dev=u_dev, v_dev=v_dev)
    print(f"[E5] Saved embeddings in {time.perf_counter()-t0:.1f}s -> {emb_path} (dim={mat.shape[1]})", flush=True)

    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {"u_train": u_train, "v_train": v_train, "u_dev": u_dev, "v_dev": v_dev}


def fuse_features(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    return np.concatenate([u, v, u - v, np.abs(u - v), u * v], axis=1).astype(np.float32, copy=False)


def make_xgb(use_cuda: bool) -> XGBClassifier:
    kwargs = dict(
        objective="multi:softprob",
        num_class=len(LABELS),
        eval_metric="mlogloss",
        n_estimators=300,
        max_depth=4,
        learning_rate=0.1,
        reg_lambda=1.0,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=1,
        tree_method="hist",
        max_bin=64,
        random_state=SEED,
        verbosity=0,
    )
    if use_cuda:
        kwargs["device"] = "cuda"
    else:
        kwargs["n_jobs"] = 12
    return XGBClassifier(**kwargs)


def test_xgb_cuda() -> bool:
    try:
        X = np.random.randn(64, 16).astype(np.float32)
        y = np.random.randint(0, 4, size=64)
        clf = make_xgb(use_cuda=True)
        clf.set_params(n_estimators=2)
        clf.fit(X, y)
        return True
    except Exception as e:
        print(f"[XGB] CUDA unavailable ({e}), falling back to CPU n_jobs=12", flush=True)
        return False


def print_metrics(name: str, y_true: np.ndarray, tracks: np.ndarray, probs: np.ndarray) -> None:
    preds = np.argmax(probs, axis=1)
    per_t = {t: float(f1_score(y_true[tracks == t], preds[tracks == t], average="weighted")) for t in (1, 2, 3, 4)}
    m4 = float(np.mean(list(per_t.values())))
    ll = float(log_loss(y_true, np.clip(probs.astype(np.float64), 1e-12, 1.0)))
    print(
        f"  {name:22s} | MACRO-4={m4:.4f} (T1={per_t[1]:.4f}, T2={per_t[2]:.4f}, T3={per_t[3]:.4f}, T4={per_t[4]:.4f}) | LL={ll:.4f}",
        flush=True,
    )


def main() -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    out_path = CACHE_DIR / "oof_ml_m10_e5_xgb.npz"

    train_all = load_all_tracks("train")
    dev_all = load_all_tracks("dev")
    fold_ids = build_multilingual_folds(train_all)
    y_tr = np.array([LABEL_TO_ID[x] for x in train_all["label"]], dtype=np.int32)
    y_dv = np.array([LABEL_TO_ID[x] for x in dev_all["label"]], dtype=np.int32)
    tr_tracks = train_all["track"].to_numpy(dtype=np.int32)
    dv_tracks = dev_all["track"].to_numpy(dtype=np.int32)

    print(
        f"[Step 3] Verified 5-fold pair-aware split: train={len(train_all)}, dev={len(dev_all)}, "
        f"Fold0={int((fold_ids==0).sum())}",
        flush=True,
    )

    embs = extract_e5_embeddings(train_all, dev_all)
    X_tr_fwd = fuse_features(embs["u_train"], embs["v_train"])
    X_tr_rev = fuse_features(embs["v_train"], embs["u_train"])
    X_dv_fwd = fuse_features(embs["u_dev"], embs["v_dev"])
    X_dv_rev = fuse_features(embs["v_dev"], embs["u_dev"])

    use_cuda = test_xgb_cuda()
    print(f"[XGB] Feature dim={X_tr_fwd.shape[1]}, using CUDA={use_cuda}", flush=True)

    n_tr, n_dv = len(train_all), len(dev_all)
    joint_oof_fwd = np.zeros((n_tr, 4), dtype=np.float64)
    joint_oof_rev = np.zeros((n_tr, 4), dtype=np.float64)
    pertrack_oof_fwd = np.zeros((n_tr, 4), dtype=np.float64)
    pertrack_oof_rev = np.zeros((n_tr, 4), dtype=np.float64)
    pertrack_dev_fwd = np.zeros((n_dv, 4), dtype=np.float64)
    pertrack_dev_rev = np.zeros((n_dv, 4), dtype=np.float64)

    # 1. Joint Multilingual XGBoost (5-fold OOF + Full-train Dev)
    t0 = time.perf_counter()
    print("[XGB] Training Joint Multilingual 5-fold OOF...", flush=True)
    for f in range(N_SPLITS):
        tr_m = fold_ids != f
        va_m = fold_ids == f
        clf = make_xgb(use_cuda)
        clf.fit(X_tr_fwd[tr_m], y_tr[tr_m])
        joint_oof_fwd[va_m] = clf.predict_proba(X_tr_fwd[va_m])
        joint_oof_rev[va_m] = clf.predict_proba(X_tr_rev[va_m])
        wf1 = f1_score(y_tr[va_m], np.argmax(joint_oof_fwd[va_m], 1), average="weighted")
        print(f"  Joint fold {f}: val_wf1={wf1:.4f}", flush=True)
        del clf

    clf_full = make_xgb(use_cuda)
    clf_full.fit(X_tr_fwd, y_tr)
    joint_dev_fwd = clf_full.predict_proba(X_dv_fwd).astype(np.float64)
    joint_dev_rev = clf_full.predict_proba(X_dv_rev).astype(np.float64)
    del clf_full
    print(f"[XGB] Joint completed in {time.perf_counter()-t0:.1f}s", flush=True)

    # 2. Per-Track XGBoost (5-fold OOF + Full-train Dev)
    t0 = time.perf_counter()
    print("[XGB] Training Per-Track 5-fold OOF...", flush=True)
    for t in (1, 2, 3, 4):
        t_tr_mask = tr_tracks == t
        t_dv_mask = dv_tracks == t
        for f in range(N_SPLITS):
            tr_m = t_tr_mask & (fold_ids != f)
            va_m = t_tr_mask & (fold_ids == f)
            clf = make_xgb(use_cuda)
            clf.fit(X_tr_fwd[tr_m], y_tr[tr_m])
            pertrack_oof_fwd[va_m] = clf.predict_proba(X_tr_fwd[va_m])
            pertrack_oof_rev[va_m] = clf.predict_proba(X_tr_rev[va_m])
            del clf
        clf_t = make_xgb(use_cuda)
        clf_t.fit(X_tr_fwd[t_tr_mask], y_tr[t_tr_mask])
        pertrack_dev_fwd[t_dv_mask] = clf_t.predict_proba(X_dv_fwd[t_dv_mask])
        pertrack_dev_rev[t_dv_mask] = clf_t.predict_proba(X_dv_rev[t_dv_mask])
        del clf_t
        print(f"  Per-track T{t} done", flush=True)
    print(f"[XGB] Per-track completed in {time.perf_counter()-t0:.1f}s", flush=True)

    # Bidirectional fusion
    joint_oof_bi = fuse_bidirectional(joint_oof_fwd, joint_oof_rev, 0.5)
    joint_dev_bi = fuse_bidirectional(joint_dev_fwd, joint_dev_rev, 0.5)
    pertrack_oof_bi = fuse_bidirectional(pertrack_oof_fwd, pertrack_oof_rev, 0.5)
    pertrack_dev_bi = fuse_bidirectional(pertrack_dev_fwd, pertrack_dev_rev, 0.5)

    print("\n=== ML-M10 (multilingual-e5-base + XGBoost) OOF RESULTS ===")
    print_metrics("Joint OOF Fwd", y_tr, tr_tracks, joint_oof_fwd)
    print_metrics("Joint OOF Bi", y_tr, tr_tracks, joint_oof_bi)
    print_metrics("PerTrack OOF Fwd", y_tr, tr_tracks, pertrack_oof_fwd)
    print_metrics("PerTrack OOF Bi", y_tr, tr_tracks, pertrack_oof_bi)

    print("\n=== ML-M10 (multilingual-e5-base + XGBoost) OFFICIAL DEV RESULTS ===")
    print_metrics("Joint Dev Fwd", y_dv, dv_tracks, joint_dev_fwd)
    print_metrics("Joint Dev Bi", y_dv, dv_tracks, joint_dev_bi)
    print_metrics("PerTrack Dev Fwd", y_dv, dv_tracks, pertrack_dev_fwd)
    print_metrics("PerTrack Dev Bi", y_dv, dv_tracks, pertrack_dev_bi)

    np.savez_compressed(
        out_path,
        fold_ids=fold_ids,
        joint_oof_fwd=joint_oof_fwd,
        joint_oof_rev=joint_oof_rev,
        joint_oof_bi=joint_oof_bi,
        joint_dev_fwd=joint_dev_fwd,
        joint_dev_rev=joint_dev_rev,
        joint_dev_bi=joint_dev_bi,
        pertrack_oof_fwd=pertrack_oof_fwd,
        pertrack_oof_rev=pertrack_oof_rev,
        pertrack_oof_bi=pertrack_oof_bi,
        pertrack_dev_fwd=pertrack_dev_fwd,
        pertrack_dev_rev=pertrack_dev_rev,
        pertrack_dev_bi=pertrack_dev_bi,
    )
    print(f"\n[Step 3] Saved ML-M10 OOF & Dev -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
