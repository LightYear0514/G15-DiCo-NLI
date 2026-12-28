"""Shared constants, scoring, bidirectional fusion, and calibration utilities for M19/M20."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
)
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
BASE_INPUTS_DIR = ROOT / "base_inputs"
BASE_CKPTS_DIR = ROOT / "base_checkpoints"
OOF_DIR = ROOT / "cache_oof"
OUT_DIR = ROOT / "outputs"

SEED = 42
N_SPLITS = 5
MAX_LENGTH = 128
MODEL_ID = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
MODEL_REVISION = "6f5cf0a2b59cabb106aca4c287eed12e357e90eb"

LABELS: List[str] = [
    "BACKWARD_ENTAILMENT",
    "EQUIVALENCE",
    "FORWARD_ENTAILMENT",
    "NEGATIVE_OTHER",
]
SHORT_LABELS: List[str] = ["BE", "EQ", "FE", "NO"]
LABEL_TO_ID: Dict[str, int] = {lbl: idx for idx, lbl in enumerate(LABELS)}
LABEL_ARRAY = np.array(LABELS)
REV: Dict[str, str] = {
    "FORWARD_ENTAILMENT": "BACKWARD_ENTAILMENT",
    "BACKWARD_ENTAILMENT": "FORWARD_ENTAILMENT",
    "EQUIVALENCE": "EQUIVALENCE",
}


def read_dataset(split: str, kind: str = "participant_labeled") -> pd.DataFrame:
    path = DATA_DIR / f"dico_nli_{split}_track1_{kind}.csv"
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    if "instance_id" not in df or df.instance_id.eq("").any() or df.instance_id.duplicated().any():
        raise ValueError(f"Invalid instance_id in {path}")
    return df


def build_pair_aware_folds(train_df: pd.DataFrame) -> np.ndarray:
    """Build 5-fold pair-aware StratifiedGroupKFold (seed=42) and verify Fold 0 == internal_split.csv."""
    splitter = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    fold_ids = np.full(len(train_df), -1, dtype=np.int32)
    for fold, (tr_idx, va_idx) in enumerate(
        splitter.split(train_df[["text1", "text2"]], train_df["label"], groups=train_df["pair_id"])
    ):
        # Verify zero pair_id overlap between train and val
        tr_pairs = set(train_df.iloc[tr_idx]["pair_id"])
        va_pairs = set(train_df.iloc[va_idx]["pair_id"])
        if tr_pairs & va_pairs:
            raise AssertionError(f"Pair leakage in fold {fold}!")
        fold_ids[va_idx] = fold
    if (fold_ids < 0).any():
        raise AssertionError("Unassigned rows in fold_ids")

    # Verify Fold 0 matches internal_split.csv
    internal_split = pd.read_csv(DATA_DIR / "internal_split.csv")
    split_map = dict(zip(internal_split["instance_id"], internal_split["split"]))
    expected_val = np.array([split_map[i] == "validation" for i in train_df["instance_id"]])
    if not np.array_equal(fold_ids == 0, expected_val):
        raise AssertionError("Fold 0 does not match saved internal_split.csv!")
    return fold_ids


def softmax_np(logits: np.ndarray) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64)
    z = z - np.max(z, axis=1, keepdims=True)
    exp_z = np.exp(z)
    return exp_z / np.sum(exp_z, axis=1, keepdims=True)


def fuse_bidirectional(forward: np.ndarray, reverse: np.ndarray, weight: float = 0.5) -> np.ndarray:
    """Exact conditional_reversible_mass_v1 fusion from train_m16.py / train_m18.py."""
    forward = np.asarray(forward, dtype=np.float64)
    reverse = np.asarray(reverse, dtype=np.float64)
    if forward.shape != reverse.shape or forward.ndim != 2 or forward.shape[1] != len(LABELS):
        raise ValueError("Bidirectional probability shape mismatch")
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


def fit_temperature(logits: np.ndarray, y_true_ids: np.ndarray) -> float:
    """Fit scalar temperature T > 0 on OOF logits minimizing negative log-likelihood."""
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(y_true_ids, dtype=np.int64)

    def nll(log_t: float) -> float:
        t = math.exp(log_t)
        scaled = z / t
        scaled = scaled - np.max(scaled, axis=1, keepdims=True)
        log_probs = scaled - np.log(np.sum(np.exp(scaled), axis=1, keepdims=True))
        return float(-np.mean(log_probs[np.arange(len(y)), y]))

    res = minimize_scalar(nll, bounds=(-2.5, 3.0), method="bounded")
    return float(math.exp(res.x))


def apply_temperature(logits: np.ndarray, temperature: float) -> np.ndarray:
    return softmax_np(np.asarray(logits, dtype=np.float64) / float(temperature))


def compute_brier_score(y_true: List[str], probs: np.ndarray) -> float:
    y_idx = np.array([LABEL_TO_ID[lbl] for lbl in y_true], dtype=np.int64)
    one_hot = np.zeros_like(probs, dtype=np.float64)
    one_hot[np.arange(len(y_idx)), y_idx] = 1.0
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))


def compute_ece(y_true: List[str], probs: np.ndarray, n_bins: int = 15) -> float:
    y_idx = np.array([LABEL_TO_ID[lbl] for lbl in y_true], dtype=np.int64)
    pred_idx = np.argmax(probs, axis=1)
    conf = np.max(probs, axis=1)
    acc = (pred_idx == y_idx).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_idx)
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        mask = (conf >= lo) & (conf <= hi) if b == 0 else (conf > lo) & (conf <= hi)
        cnt = int(mask.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(acc[mask].mean()) - float(conf[mask].mean()))
    return float(ece)


def evaluate_directional(
    reference: pd.DataFrame, ids: List[str], preds: List[str]
) -> Tuple[Dict[str, float | int], pd.DataFrame]:
    gold = reference.set_index("instance_id").loc[ids]
    pred_map = dict(zip(ids, preds))
    seen = set()
    rows = []
    for i, row in gold.iterrows():
        if row.label not in REV:
            continue
        j = row.reverse_pair_id
        if (
            j not in gold.index
            or j == i
            or gold.loc[j, "reverse_pair_id"] != i
            or gold.loc[j, "label"] != REV[row.label]
        ):
            raise ValueError(f"Reversible pair missing or inconsistent: {i}")
        key = frozenset((i, j))
        if key in seen:
            continue
        seen.add(key)
        a, b = pred_map[i], pred_map[j]
        rows.append(
            {
                "instance_id": i,
                "reverse_pair_id": j,
                "gold": row.label,
                "prediction": a,
                "reverse_prediction": b,
                "soft": int(a in REV and REV[a] == b),
                "hard": int(a == row.label and b == gold.loc[j, "label"]),
            }
        )
    detail = pd.DataFrame(rows)
    return (
        {
            "soft_cons": float(detail["soft"].mean()),
            "hard_cons": float(detail["hard"].mean()),
            "reversible_pairs": len(detail),
            "soft_pass_pairs": int(detail["soft"].sum()),
            "hard_pass_pairs": int(detail["hard"].sum()),
            "consistent_but_wrong_pairs": int(((detail["soft"] == 1) & (detail["hard"] == 0)).sum()),
            "inconsistent_pairs": int((detail["soft"] == 0).sum()),
        },
        detail,
    )


def full_evaluation(
    y_true: List[str],
    probs: np.ndarray,
    ids: List[str],
    reference: pd.DataFrame,
    m15_preds: List[str] | None = None,
) -> Tuple[Dict, pd.DataFrame, pd.DataFrame, np.ndarray]:
    probs = np.clip(np.asarray(probs, dtype=np.float64), 1e-12, 1.0)
    probs = probs / probs.sum(axis=1, keepdims=True)
    preds = [LABELS[i] for i in np.argmax(probs, axis=1)]

    acc = float(accuracy_score(y_true, preds))
    wf1 = float(f1_score(y_true, preds, average="weighted", zero_division=0))
    mf1 = float(f1_score(y_true, preds, average="macro", zero_division=0))
    ll = float(log_loss(y_true, probs, labels=LABELS))
    brier = compute_brier_score(y_true, probs)
    ece = compute_ece(y_true, probs, n_bins=15)
    dir_summary, dir_detail = evaluate_directional(reference, ids, preds)
    cm = confusion_matrix(y_true, preds, labels=LABELS)
    cls_rep = classification_report(y_true, preds, labels=LABELS, output_dict=True, zero_division=0)

    metrics = {
        "correct_count": int(sum(p == y for p, y in zip(preds, y_true))),
        "total_count": len(y_true),
        "accuracy": acc,
        "weighted_f1": wf1,
        "macro_f1": mf1,
        "log_loss": ll,
        "brier_score": brier,
        "ece_15": ece,
        **dir_summary,
        "eq_recall": float(cls_rep["EQUIVALENCE"]["recall"]),
        "eq_f1": float(cls_rep["EQUIVALENCE"]["f1-score"]),
        "no_recall": float(cls_rep["NEGATIVE_OTHER"]["recall"]),
        "no_f1": float(cls_rep["NEGATIVE_OTHER"]["f1-score"]),
    }

    if m15_preds is not None:
        changed = fixed = regressed = w2w = 0
        for y, p_new, p_base in zip(y_true, preds, m15_preds):
            if p_new != p_base:
                changed += 1
                if p_base != y and p_new == y:
                    fixed += 1
                elif p_base == y and p_new != y:
                    regressed += 1
                else:
                    w2w += 1
        metrics.update(
            {
                "changed_vs_m15": changed,
                "fixed_vs_m15": fixed,
                "regressed_vs_m15": regressed,
                "wrong_to_wrong_vs_m15": w2w,
                "net_gain_vs_m15": fixed - regressed,
            }
        )

    per_class = pd.DataFrame(
        [
            {
                "label": lbl,
                "precision": float(cls_rep[lbl]["precision"]),
                "recall": float(cls_rep[lbl]["recall"]),
                "f1": float(cls_rep[lbl]["f1-score"]),
                "support": int(cls_rep[lbl]["support"]),
            }
            for lbl in LABELS
        ]
    )
    return metrics, per_class, dir_detail, cm
