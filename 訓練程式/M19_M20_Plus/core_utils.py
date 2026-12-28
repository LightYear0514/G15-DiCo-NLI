"""Shared utilities for the zero-leakage M19+ and M20+ ablation suite.

All reads from existing G15 directories are strictly read-only.
All outputs are written inside M19_M20_Plus_Ablations/outputs/.
"""

from __future__ import annotations

import math
import sys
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

SUITE_ROOT = Path(__file__).resolve().parent
EN_DIR = Path(__file__).resolve().parent.parent / "Track1_M19_M20_GroupF"
ML_DIR = Path(__file__).resolve().parent.parent / "Multilingual_4Tracks"

OUT_DIR = SUITE_ROOT / "outputs"
CACHE_DIR = OUT_DIR / "cache"
TABLES_DIR = OUT_DIR / "tables"
FIGURES_DIR = OUT_DIR / "figures"
SUB_DIR = OUT_DIR / "submissions"

SEED = 42
N_SPLITS = 5

LABELS: List[str] = [
    "BACKWARD_ENTAILMENT",
    "EQUIVALENCE",
    "FORWARD_ENTAILMENT",
    "NEGATIVE_OTHER",
]
SHORT_LABELS: List[str] = ["BE", "EQ", "FE", "NO"]
LABEL_TO_ID: Dict[str, int] = {lbl: idx for idx, lbl in enumerate(LABELS)}
REV: Dict[str, str] = {
    "FORWARD_ENTAILMENT": "BACKWARD_ENTAILMENT",
    "BACKWARD_ENTAILMENT": "FORWARD_ENTAILMENT",
    "EQUIVALENCE": "EQUIVALENCE",
}
REV_PERM: List[int] = [LABEL_TO_ID[REV.get(c, c)] for c in LABELS]  # [2, 1, 0, 3]

# Make official evaluation_functions importable
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))
from evaluation_functions import score_files  # noqa: E402


def ensure_dirs() -> None:
    for d in (OUT_DIR, CACHE_DIR, TABLES_DIR, FIGURES_DIR, SUB_DIR):
        d.mkdir(parents=True, exist_ok=True)


def read_en_dataset(split: str, kind: str = "participant_labeled") -> pd.DataFrame:
    path = EN_DIR / "data" / f"dico_nli_{split}_track1_{kind}.csv"
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    if "instance_id" not in df or df.instance_id.eq("").any() or df.instance_id.duplicated().any():
        raise ValueError(f"Invalid instance_id in {path}")
    return df


def read_ml_all_tracks(split: str) -> pd.DataFrame:
    base = ML_DIR / "final_data" / split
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


def read_ml_refs(split: str) -> Dict[int, pd.DataFrame]:
    base = ML_DIR / "final_data" / split
    return {
        t: pd.read_csv(base / f"dico_nli_{split}_track{t}_reference.csv", dtype=str, keep_default_na=False)
        for t in (1, 2, 3, 4)
    }


def build_en_pair_aware_folds(train_df: pd.DataFrame) -> np.ndarray:
    """Exact 5-fold pair-aware StratifiedGroupKFold (seed=42) verified against internal_split.csv."""
    splitter = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    fold_ids = np.full(len(train_df), -1, dtype=np.int32)
    for fold, (tr_idx, va_idx) in enumerate(
        splitter.split(train_df[["text1", "text2"]], train_df["label"], groups=train_df["pair_id"])
    ):
        tr_pairs = set(train_df.iloc[tr_idx]["pair_id"])
        va_pairs = set(train_df.iloc[va_idx]["pair_id"])
        if tr_pairs & va_pairs:
            raise AssertionError(f"Pair leakage in fold {fold}!")
        fold_ids[va_idx] = fold
    if (fold_ids < 0).any():
        raise AssertionError("Unassigned rows in fold_ids")

    internal_split = pd.read_csv(EN_DIR / "data" / "internal_split.csv", dtype=str, keep_default_na=False)
    split_map = dict(zip(internal_split["instance_id"], internal_split["split"]))
    expected_val = np.array([split_map[i] == "validation" for i in train_df["instance_id"]])
    if not np.array_equal(fold_ids == 0, expected_val):
        raise AssertionError("Fold 0 does not match saved internal_split.csv!")
    return fold_ids


def softmax_np(logits: np.ndarray) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64)
    z = z - np.max(z, axis=1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=1, keepdims=True)


def normalize_probs(probs: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    p = np.clip(np.asarray(probs, dtype=np.float64), eps, 1.0)
    return p / np.sum(p, axis=1, keepdims=True)


def fuse_bidirectional(forward: np.ndarray, reverse: np.ndarray, weight: float = 0.5) -> np.ndarray:
    """Exact conditional_reversible_mass_v1 fusion matching common_utils.py."""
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


def align_reversed(probs: np.ndarray) -> np.ndarray:
    return np.asarray(probs, dtype=np.float64)[:, REV_PERM]


def fit_temperature(logits: np.ndarray, y_true_ids: np.ndarray) -> float:
    """Fit scalar temperature T > 0 minimizing NLL on given logits/labels."""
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


def nested_temperature_scale(
    oof_fwd_logits: np.ndarray,
    oof_rev_logits: np.ndarray,
    dev_fwd_logits: np.ndarray,
    dev_rev_logits: np.ndarray,
    y_ids: np.ndarray,
    fold_ids: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, List[float]]:
    """Leak-free nested Temperature Scaling inside each outer OOF fold + full-OOF T for Dev."""
    oof_fwd_cal = np.zeros_like(oof_fwd_logits, dtype=np.float64)
    oof_rev_cal = np.zeros_like(oof_rev_logits, dtype=np.float64)
    fold_temps: List[float] = []
    for f in range(N_SPLITS):
        tr = fold_ids != f
        va = fold_ids == f
        t_f = fit_temperature(oof_fwd_logits[tr], y_ids[tr])
        fold_temps.append(t_f)
        oof_fwd_cal[va] = softmax_np(oof_fwd_logits[va] / t_f)
        oof_rev_cal[va] = softmax_np(oof_rev_logits[va] / t_f)
    t_full = fit_temperature(oof_fwd_logits, y_ids)
    dev_fwd_cal = softmax_np(dev_fwd_logits / t_full)
    dev_rev_cal = softmax_np(dev_rev_logits / t_full)
    return oof_fwd_cal, oof_rev_cal, dev_fwd_cal, dev_rev_cal, t_full, fold_temps


def centered_log_probs(probs: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    """Centered log-probability transform: lp - mean(lp), invariant to softmax shift."""
    lp = np.log(np.clip(np.asarray(probs, dtype=np.float64), eps, 1.0))
    return lp - lp.mean(axis=1, keepdims=True)


def smoothed_log_probs(probs: np.ndarray, alpha: float = 0.02) -> np.ndarray:
    """Uniform-smoothed centered log-probability transform preventing extreme log spikes."""
    p = normalize_probs(probs)
    ps = (1.0 - alpha) * p + alpha * 0.25
    lp = np.log(ps)
    return lp - lp.mean(axis=1, keepdims=True)


def uncertainty_features(probs: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Returns (n, 2): [Shannon entropy, top1 - top2 probability margin]."""
    p = normalize_probs(probs, eps=eps)
    entropy = -np.sum(p * np.log(p), axis=1, keepdims=True)
    s = np.sort(p, axis=1)
    margin = s[:, -1:] - s[:, -2:-1]
    return np.hstack([entropy, margin])


def jsd_divergence(p: np.ndarray, q: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Row-wise Jensen-Shannon divergence (n, 1) between two probability distributions."""
    pp = normalize_probs(p, eps=eps)
    qq = normalize_probs(q, eps=eps)
    m = 0.5 * (pp + qq)
    js = 0.5 * (
        np.sum(pp * np.log(pp / m), axis=1, keepdims=True)
        + np.sum(qq * np.log(qq / m), axis=1, keepdims=True)
    )
    return np.clip(js, 0.0, None)


def reversible_dir_jsd(p_fwd: np.ndarray, p_rev: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Directional JSD (n, 1) on the normalized 3-class reversible distribution [BE, EQ, FE]."""
    cols = [0, 1, 2]
    pp = np.clip(np.asarray(p_fwd, dtype=np.float64)[:, cols], eps, 1.0)
    pp = pp / pp.sum(axis=1, keepdims=True)
    qq = np.clip(align_reversed(p_rev)[:, cols], eps, 1.0)
    qq = qq / qq.sum(axis=1, keepdims=True)
    m = 0.5 * (pp + qq)
    js = 0.5 * (
        np.sum(pp * np.log(pp / m), axis=1, keepdims=True)
        + np.sum(qq * np.log(qq / m), axis=1, keepdims=True)
    )
    return np.clip(js, 0.0, None)


def compute_ece(y_idx: np.ndarray, probs: np.ndarray, n_bins: int = 15) -> float:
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


def evaluate_directional(reference: pd.DataFrame, ids: List[str], preds: List[str]) -> Dict[str, float | int]:
    gold = reference.set_index("instance_id").loc[ids]
    pred_map = dict(zip(ids, preds))
    seen = set()
    soft_ok = hard_ok = total = 0
    for i, row in gold.iterrows():
        if row.label not in REV:
            continue
        j = row.reverse_pair_id
        if not j or j not in gold.index or j == i:
            continue
        key = frozenset((i, j))
        if key in seen:
            continue
        seen.add(key)
        a, b = pred_map[i], pred_map[j]
        total += 1
        if a in REV and REV[a] == b:
            soft_ok += 1
        if a == row.label and b == gold.loc[j, "label"]:
            hard_ok += 1
    return {
        "soft_cons": float(soft_ok / total) if total else 0.0,
        "hard_cons": float(hard_ok / total) if total else 0.0,
        "reversible_pairs": total,
        "soft_pass_pairs": soft_ok,
        "hard_pass_pairs": hard_ok,
        "consistent_but_wrong_pairs": soft_ok - hard_ok,
        "inconsistent_pairs": total - soft_ok,
    }


def evaluate_probs(
    y_true: List[str],
    probs: np.ndarray,
    ids: List[str],
    reference: pd.DataFrame,
    baseline_preds: List[str] | None = None,
    official_ref_csv: Path | None = None,
    tmp_pred_csv: Path | None = None,
    template_csv: Path | None = None,
) -> Dict:
    p = normalize_probs(probs)
    pred_ids = np.argmax(p, axis=1)
    preds = [LABELS[i] for i in pred_ids]
    y_idx = np.array([LABEL_TO_ID[x] for x in y_true], dtype=np.int64)

    acc = float(accuracy_score(y_true, preds))
    wf1 = float(f1_score(y_true, preds, average="weighted", zero_division=0))
    mf1 = float(f1_score(y_true, preds, average="macro", zero_division=0))
    ll = float(log_loss(y_idx, p, labels=[0, 1, 2, 3]))
    ece = compute_ece(y_idx, p, n_bins=15)
    dir_m = evaluate_directional(reference, ids, preds)
    cls_rep = classification_report(y_true, preds, labels=LABELS, output_dict=True, zero_division=0)

    metrics: Dict = {
        "correct_count": int(np.sum(pred_ids == y_idx)),
        "total_count": len(y_true),
        "accuracy": acc,
        "weighted_f1": wf1,
        "macro_f1": mf1,
        "log_loss": ll,
        "ece_15": ece,
        **dir_m,
        "eq_recall": float(cls_rep["EQUIVALENCE"]["recall"]),
        "eq_f1": float(cls_rep["EQUIVALENCE"]["f1-score"]),
        "no_recall": float(cls_rep["NEGATIVE_OTHER"]["recall"]),
        "no_precision": float(cls_rep["NEGATIVE_OTHER"]["precision"]),
        "no_f1": float(cls_rep["NEGATIVE_OTHER"]["f1-score"]),
    }

    if official_ref_csv is not None and tmp_pred_csv is not None:
        pred_map = dict(zip(ids, preds))
        if template_csv is not None:
            tmpl = pd.read_csv(template_csv, dtype=str, keep_default_na=False)
            out_df = tmpl[["instance_id"]].copy()
            out_df["label"] = out_df["instance_id"].map(pred_map)
        else:
            out_df = pd.DataFrame({"instance_id": ids, "label": preds})
        assert not out_df["label"].isna().any(), f"NaN predictions in {tmp_pred_csv}"
        tmp_pred_csv.parent.mkdir(parents=True, exist_ok=True)
        out_df.to_csv(tmp_pred_csv, index=False, lineterminator="\n")
        rep = score_files(str(official_ref_csv), str(tmp_pred_csv), write_outputs=False).to_dict()
        metrics["official_weighted_f1"] = float(rep["weighted_f1"])
        metrics["official_soft_cons"] = float(rep["soft_cons"])
        metrics["official_hard_cons"] = float(rep["hard_cons"])
        # Cross-verify local matches official
        assert abs(metrics["official_weighted_f1"] - metrics["weighted_f1"]) < 1e-6, (
            f"Local vs official W-F1 mismatch: {metrics['weighted_f1']} vs {metrics['official_weighted_f1']}"
        )
        assert abs(metrics["official_soft_cons"] - metrics["soft_cons"]) < 1e-6, (
            f"Local vs official SoftCons mismatch: {metrics['soft_cons']} vs {metrics['official_soft_cons']}"
        )
        assert abs(metrics["official_hard_cons"] - metrics["hard_cons"]) < 1e-6, (
            f"Local vs official HardCons mismatch: {metrics['hard_cons']} vs {metrics['official_hard_cons']}"
        )

    if baseline_preds is not None:
        fixed = regressed = w2w = 0
        for y, pn, pb in zip(y_true, preds, baseline_preds):
            if pn != pb:
                if pb != y and pn == y:
                    fixed += 1
                elif pb == y and pn != y:
                    regressed += 1
                else:
                    w2w += 1
        metrics["fixed_vs_m15"] = fixed
        metrics["regressed_vs_m15"] = regressed
        metrics["wrong_to_wrong_vs_m15"] = w2w
        metrics["net_gain_vs_m15"] = fixed - regressed

    return metrics


def save_verified_submission(
    ids: List[str],
    probs: np.ndarray,
    template_csv: Path,
    out_csv: Path,
    official_ref_csv: Path | None = None,
) -> Dict[str, float] | None:
    tmpl = pd.read_csv(template_csv, dtype=str, keep_default_na=False)
    preds = [LABELS[int(i)] for i in np.argmax(normalize_probs(probs), axis=1)]
    pred_map = dict(zip(ids, preds))
    out_df = tmpl[["instance_id"]].copy()
    out_df["label"] = out_df["instance_id"].map(pred_map)
    assert list(out_df.columns) == ["instance_id", "label"]
    assert out_df["instance_id"].tolist() == tmpl["instance_id"].tolist()
    assert not out_df["instance_id"].duplicated().any()
    assert set(out_df["label"]).issubset(set(LABELS))
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_csv, index=False, lineterminator="\n")
    if official_ref_csv is not None:
        rep = score_files(str(official_ref_csv), str(out_csv), write_outputs=False).to_dict()
        return {k: float(v) for k, v in rep.items() if isinstance(v, (int, float, np.floating))}
    return None
