"""
Step 5: Run Multilingual M20 Stacking + Multinomial L2 Logistic Regression for Tracks 1-4,
with strict zero-leakage nested 5-fold Pair-aware OOF CV selection.

Evaluates:
  - ML-M19-Baseline (Temperature-scaled 0.50/0.50 mDeBERTa + XLM-R Soft Voting)
  - ML-M20-Core / ML-M20-Core-Cal (Joint & Per-Track LR, 8 feats)
  - ML-M20-Diverse / ML-M20-Diverse-Cal (Joint & Per-Track LR, 12 feats with E5+XGB)
  - ML-M20-Rich-Cal (Joint & Per-Track LR, 20 feats with bi+fwd calibrated + E5+XGB)
  - Post-stacking bidirectional fusion check on reversed Level-2 features.

Strict selection rule:
  - For each Track t in {2, 3, 4}, select winning M20 architecture and (C, class_weight)
    EXCLUSIVELY by highest 5-fold OOF CV Weighted F1 (tie-break: OOF HardCons, lower Log Loss).
  - Never use Official Dev labels to select architecture or hyperparameters.
  - Keep verified Track 1 English M20-Diverse (0.859016) for Track 1 in the final 4-track ZIP.
"""

from __future__ import annotations

import json
import math
import sys
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, log_loss

ROOT = Path(__file__).resolve().parent.parent / "Multilingual_4Tracks"
sys.path.insert(0, str(ROOT))
from evaluation_functions import score_files

DATA_TRAIN_DIR = ROOT / "final_data" / "train"
DATA_DEV_DIR = ROOT / "final_data" / "dev"
OUT_DIR = ROOT / "outputs"
CACHE_DIR = OUT_DIR / "logits_cache"
SUB_DIR = OUT_DIR / "codabench_all4tracks_m20"
M19_M20_DIR = Path(__file__).resolve().parent.parent / "Track1_M19_M20_GroupF"

LABELS = ["BACKWARD_ENTAILMENT", "EQUIVALENCE", "FORWARD_ENTAILMENT", "NEGATIVE_OTHER"]
LABEL_TO_ID = {lbl: i for i, lbl in enumerate(LABELS)}
REV = {
    "FORWARD_ENTAILMENT": "BACKWARD_ENTAILMENT",
    "BACKWARD_ENTAILMENT": "FORWARD_ENTAILMENT",
    "EQUIVALENCE": "EQUIVALENCE",
}
REV_PERM = [LABEL_TO_ID[REV.get(c, c)] for c in LABELS]
RW = 0.5
SEED = 42
N_SPLITS = 5
BG_COLOR = "#F8F5EE"
DPI = 220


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


def align_reversed_probs(rev_probs: np.ndarray) -> np.ndarray:
    """Align reversed-order probabilities q(B,A) into forward label coordinates."""
    return rev_probs[:, REV_PERM]


def fit_temperature(logits: np.ndarray, y_ids: np.ndarray) -> float:
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(y_ids, dtype=np.int64)

    def nll(log_t: float) -> float:
        t = math.exp(log_t)
        s = z / t
        s = s - np.max(s, axis=1, keepdims=True)
        lp = s - np.log(np.sum(np.exp(s), axis=1, keepdims=True))
        return float(-np.mean(lp[np.arange(len(y)), y]))

    res = minimize_scalar(nll, bounds=(-2.5, 3.0), method="bounded")
    return float(math.exp(res.x))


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


def compute_fast_directional(ref_df: pd.DataFrame, ids: List[str], pred_ids: np.ndarray) -> Tuple[float, float]:
    gold = ref_df.set_index("instance_id").loc[ids]
    pred_map = {iid: LABELS[int(pid)] for iid, pid in zip(ids, pred_ids)}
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
    return (soft_ok / total if total else 0.0), (hard_ok / total if total else 0.0)


def load_all_refs(split: str) -> Dict[int, pd.DataFrame]:
    base = DATA_TRAIN_DIR if split == "train" else DATA_DEV_DIR
    return {
        t: pd.read_csv(base / f"dico_nli_{split}_track{t}_reference.csv", dtype=str, keep_default_na=False)
        for t in (1, 2, 3, 4)
    }


def eval_per_track_metrics(
    df: pd.DataFrame,
    refs: Dict[int, pd.DataFrame],
    probs: np.ndarray,
    use_official_scorer: bool = False,
    tmp_dir: Path | None = None,
    prefix: str = "tmp",
) -> Dict[str, Dict[str, float]]:
    y_all = np.array([LABEL_TO_ID[x] for x in df["label"]], dtype=np.int64)
    tracks = df["track"].to_numpy(dtype=np.int32)
    out = {}
    wf1s, softs, hards, lls = [], [], [], []
    for t in (1, 2, 3, 4):
        m = tracks == t
        sub_df = df.loc[m].reset_index(drop=True)
        p_t = np.clip(probs[m].astype(np.float64), 1e-12, 1.0)
        p_t = p_t / p_t.sum(axis=1, keepdims=True)
        pred_ids = np.argmax(p_t, axis=1)
        y_t = y_all[m]
        ll = float(log_loss(y_t, p_t, labels=[0, 1, 2, 3]))
        acc = float(accuracy_score(y_t, pred_ids))
        if use_official_scorer and tmp_dir is not None:
            pred_csv = tmp_dir / f"{prefix}_track{t}.csv"
            pred_df = pd.DataFrame({"instance_id": sub_df["instance_id"], "label": [LABELS[i] for i in pred_ids]})
            pred_df.to_csv(pred_csv, index=False, lineterminator="\n")
            rep = score_files(str(DATA_DEV_DIR / f"dico_nli_dev_track{t}_reference.csv"), str(pred_csv), write_outputs=False).to_dict()
            wf1, sf, hd = float(rep["weighted_f1"]), float(rep["soft_cons"]), float(rep["hard_cons"])
        else:
            wf1 = float(f1_score(y_t, pred_ids, average="weighted", zero_division=0))
            sf, hd = compute_fast_directional(refs[t], sub_df["instance_id"].tolist(), pred_ids)
        out[f"track{t}"] = {"accuracy": acc, "weighted_f1": wf1, "soft_cons": sf, "hard_cons": hd, "log_loss": ll}
        wf1s.append(wf1)
        softs.append(sf)
        hards.append(hd)
        lls.append(ll)
    out["macro4"] = {
        "accuracy": float(np.mean([out[f"track{t}"]["accuracy"] for t in (1, 2, 3, 4)])),
        "weighted_f1": float(np.mean(wf1s)),
        "soft_cons": float(np.mean(softs)),
        "hard_cons": float(np.mean(hards)),
        "log_loss": float(np.mean(lls)),
    }
    return out


def nested_temp_scale(oof_fwd: np.ndarray, oof_rev: np.ndarray, dev_fwd: np.ndarray, dev_rev: np.ndarray, y_ids: np.ndarray, fold_ids: np.ndarray):
    """Leak-free nested Temperature Scaling inside each OOF fold + full-OOF temperature for Dev."""
    oof_fwd_cal = np.zeros_like(oof_fwd)
    oof_rev_cal = np.zeros_like(oof_rev)
    fold_temps = []
    for f in range(N_SPLITS):
        tr = fold_ids != f
        va = fold_ids == f
        t_f = fit_temperature(oof_fwd[tr], y_ids[tr])
        fold_temps.append(t_f)
        oof_fwd_cal[va] = softmax_np(oof_fwd[va] / t_f)
        oof_rev_cal[va] = softmax_np(oof_rev[va] / t_f)
    t_full = fit_temperature(oof_fwd, y_ids)
    dev_fwd_cal = softmax_np(dev_fwd / t_full)
    dev_rev_cal = softmax_np(dev_rev / t_full)
    return oof_fwd_cal, oof_rev_cal, dev_fwd_cal, dev_rev_cal, t_full, fold_temps


def fit_eval_stacking_variant(
    name: str,
    mode: str,  # "joint" or "per_track"
    X_oof_fwd: np.ndarray,
    X_oof_rev: np.ndarray,
    X_dev_fwd: np.ndarray,
    X_dev_rev: np.ndarray,
    y_tr: np.ndarray,
    tr_tracks: np.ndarray,
    dv_tracks: np.ndarray,
    fold_ids: np.ndarray,
    train_all: pd.DataFrame,
    train_refs: Dict[int, pd.DataFrame],
    dev_all: pd.DataFrame,
    dev_refs: Dict[int, pd.DataFrame],
    tmp_dir: Path,
) -> Dict:
    C_grid = [0.01, 0.05, 0.1, 0.3, 1.0, 3.0, 10.0]
    cw_grid = [None, "balanced"]

    best_params: Dict[int | str, Dict] = {}
    oof_probs_fwd = np.zeros((len(y_tr), 4), dtype=np.float64)
    oof_probs_rev = np.zeros((len(y_tr), 4), dtype=np.float64)
    dev_probs_fwd = np.zeros((len(dev_all), 4), dtype=np.float64)
    dev_probs_rev = np.zeros((len(dev_all), 4), dtype=np.float64)

    if mode == "joint":
        best_key = None
        best_cfg = None
        best_pf = best_pr = None
        for C in C_grid:
            for cw in cw_grid:
                pf = np.zeros((len(y_tr), 4), dtype=np.float64)
                pr = np.zeros((len(y_tr), 4), dtype=np.float64)
                for f in range(N_SPLITS):
                    tr = fold_ids != f
                    va = fold_ids == f
                    clf = LogisticRegression(C=C, class_weight=cw, solver="lbfgs", max_iter=2000, random_state=SEED)
                    clf.fit(X_oof_fwd[tr], y_tr[tr])
                    pf[va] = clf.predict_proba(X_oof_fwd[va])
                    pr[va] = clf.predict_proba(X_oof_rev[va])
                m = eval_per_track_metrics(train_all, train_refs, pf)
                key = (round(m["macro4"]["weighted_f1"], 6), round(m["macro4"]["hard_cons"], 6), -m["macro4"]["log_loss"])
                if best_key is None or key > best_key:
                    best_key = key
                    best_cfg = {"C": C, "class_weight": cw}
                    best_pf, best_pr = pf, pr
        oof_probs_fwd, oof_probs_rev = best_pf, best_pr
        best_params["joint"] = {"C": best_cfg["C"], "class_weight": "none" if best_cfg["class_weight"] is None else best_cfg["class_weight"]}
        clf_full = LogisticRegression(C=best_cfg["C"], class_weight=best_cfg["class_weight"], solver="lbfgs", max_iter=2000, random_state=SEED)
        clf_full.fit(X_oof_fwd, y_tr)
        dev_probs_fwd = clf_full.predict_proba(X_dev_fwd)
        dev_probs_rev = clf_full.predict_proba(X_dev_rev)
    else:
        for t in (1, 2, 3, 4):
            tm_tr = tr_tracks == t
            tm_dv = dv_tracks == t
            best_key = None
            best_cfg = None
            best_pf = best_pr = None
            sub_df = train_all.loc[tm_tr].reset_index(drop=True)
            sub_ids = sub_df["instance_id"].tolist()
            for C in C_grid:
                for cw in cw_grid:
                    pf_t = np.zeros((int(tm_tr.sum()), 4), dtype=np.float64)
                    pr_t = np.zeros((int(tm_tr.sum()), 4), dtype=np.float64)
                    sub_y = y_tr[tm_tr]
                    sub_f = fold_ids[tm_tr]
                    sub_Xf = X_oof_fwd[tm_tr]
                    sub_Xr = X_oof_rev[tm_tr]
                    for f in range(N_SPLITS):
                        tr = sub_f != f
                        va = sub_f == f
                        clf = LogisticRegression(C=C, class_weight=cw, solver="lbfgs", max_iter=2000, random_state=SEED)
                        clf.fit(sub_Xf[tr], sub_y[tr])
                        pf_t[va] = clf.predict_proba(sub_Xf[va])
                        pr_t[va] = clf.predict_proba(sub_Xr[va])
                    pred_ids = np.argmax(pf_t, axis=1)
                    wf1 = float(f1_score(sub_y, pred_ids, average="weighted", zero_division=0))
                    _, hd = compute_fast_directional(train_refs[t], sub_ids, pred_ids)
                    ll = float(log_loss(sub_y, np.clip(pf_t, 1e-12, 1.0), labels=[0, 1, 2, 3]))
                    key = (round(wf1, 6), round(hd, 6), -ll)
                    if best_key is None or key > best_key:
                        best_key = key
                        best_cfg = {"C": C, "class_weight": cw}
                        best_pf, best_pr = pf_t, pr_t
            oof_probs_fwd[tm_tr] = best_pf
            oof_probs_rev[tm_tr] = best_pr
            best_params[f"track{t}"] = {"C": best_cfg["C"], "class_weight": "none" if best_cfg["class_weight"] is None else best_cfg["class_weight"]}
            clf_t = LogisticRegression(C=best_cfg["C"], class_weight=best_cfg["class_weight"], solver="lbfgs", max_iter=2000, random_state=SEED)
            clf_t.fit(X_oof_fwd[tm_tr], y_tr[tm_tr])
            dev_probs_fwd[tm_dv] = clf_t.predict_proba(X_dev_fwd[tm_dv])
            dev_probs_rev[tm_dv] = clf_t.predict_proba(X_dev_rev[tm_dv])

    # Evaluate both direct and post-stacking bidirectional fusion
    oof_probs_postbi = fuse_bidirectional(oof_probs_fwd, oof_probs_rev, 0.5)
    dev_probs_postbi = fuse_bidirectional(dev_probs_fwd, dev_probs_rev, 0.5)

    oof_m_dir = eval_per_track_metrics(train_all, train_refs, oof_probs_fwd)
    oof_m_bi = eval_per_track_metrics(train_all, train_refs, oof_probs_postbi)
    dev_m_dir = eval_per_track_metrics(dev_all, dev_refs, dev_probs_fwd, use_official_scorer=True, tmp_dir=tmp_dir, prefix=f"{name}_dir")
    dev_m_bi = eval_per_track_metrics(dev_all, dev_refs, dev_probs_postbi, use_official_scorer=True, tmp_dir=tmp_dir, prefix=f"{name}_bi")

    return {
        "name": name,
        "mode": mode,
        "num_features": int(X_oof_fwd.shape[1]),
        "best_params": best_params,
        "oof_direct": oof_m_dir,
        "oof_postbi": oof_m_bi,
        "dev_direct": dev_m_dir,
        "dev_postbi": dev_m_bi,
        "dev_probs_direct": dev_probs_fwd,
        "dev_probs_postbi": dev_probs_postbi,
    }


def plot_comparison(rows_df: pd.DataFrame, m19_metrics: Dict, out_png: Path) -> None:
    plt.rcParams["axes.facecolor"] = BG_COLOR
    plt.rcParams["figure.facecolor"] = BG_COLOR

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9), dpi=DPI)
    tracks = ["Track 1 (EN)", "Track 2 (ES)", "Track 3 (EU)", "Track 4 (MX)", "MACRO-4"]
    x = np.arange(len(tracks))
    w = 0.25

    m19_wf1 = [
        m19_metrics["final_4track_package"]["track1"]["weighted_f1"],
        m19_metrics["final_4track_package"]["track2"]["weighted_f1"],
        m19_metrics["final_4track_package"]["track3"]["weighted_f1"],
        m19_metrics["final_4track_package"]["track4"]["weighted_f1"],
        m19_metrics["final_4track_package"]["macro4"]["weighted_f1"],
    ]
    m19_soft = [
        m19_metrics["final_4track_package"]["track1"]["soft_cons"],
        m19_metrics["final_4track_package"]["track2"]["soft_cons"],
        m19_metrics["final_4track_package"]["track3"]["soft_cons"],
        m19_metrics["final_4track_package"]["track4"]["soft_cons"],
        m19_metrics["final_4track_package"]["macro4"]["soft_cons"],
    ]
    m19_hard = [
        m19_metrics["final_4track_package"]["track1"]["hard_cons"],
        m19_metrics["final_4track_package"]["track2"]["hard_cons"],
        m19_metrics["final_4track_package"]["track3"]["hard_cons"],
        m19_metrics["final_4track_package"]["track4"]["hard_cons"],
        m19_metrics["final_4track_package"]["macro4"]["hard_cons"],
    ]

    # Single best multilingual base (XLM-R-large)
    xlmr = m19_metrics["models"]["xlmr_large_xnli"]
    xlmr_wf1 = [xlmr["track1"]["weighted_f1"], xlmr["track2"]["weighted_f1"], xlmr["track3"]["weighted_f1"], xlmr["track4"]["weighted_f1"], xlmr["macro4"]["weighted_f1"]]
    xlmr_soft = [xlmr["track1"]["soft_cons"], xlmr["track2"]["soft_cons"], xlmr["track3"]["soft_cons"], xlmr["track4"]["soft_cons"], xlmr["macro4"]["soft_cons"]]
    xlmr_hard = [xlmr["track1"]["hard_cons"], xlmr["track2"]["hard_cons"], xlmr["track3"]["hard_cons"], xlmr["track4"]["hard_cons"], xlmr["macro4"]["hard_cons"]]

    win_row = rows_df.loc[rows_df["variant"] == "FINAL_4TRACK_M20_PACKAGE"].iloc[0]
    m20_wf1 = [win_row[f"dev_t{t}_wf1"] for t in (1, 2, 3, 4)] + [win_row["dev_macro4_wf1"]]
    m20_soft = [win_row[f"dev_t{t}_soft"] for t in (1, 2, 3, 4)] + [win_row["dev_macro4_soft"]]
    m20_hard = [win_row[f"dev_t{t}_hard"] for t in (1, 2, 3, 4)] + [win_row["dev_macro4_hard"]]

    for ax, title, s1, s2, s3 in [
        (axes[0], "Weighted F1 (Official Dev)", xlmr_wf1, m19_wf1, m20_wf1),
        (axes[1], "SoftCons (Official Dev)", xlmr_soft, m19_soft, m20_soft),
        (axes[2], "HardCons (Official Dev)", xlmr_hard, m19_hard, m20_hard),
    ]:
        b1 = ax.bar(x - w, s1, w, label="XLM-R-large (single)", color="#8C9BA5")
        b2 = ax.bar(x, s2, w, label="ML-M19 (prev 4-track)", color="#2B5B84")
        b3 = ax.bar(x + w, s3, w, label="ML-M20 (OOF-selected)", color="#B84A39")
        ax.set_xticks(x)
        ax.set_xticklabels(tracks, rotation=22, ha="right", fontsize=8.5)
        ax.set_ylim(0.70, 0.96)
        ax.set_title(title)
        ax.grid(axis="y", linestyle="--", alpha=0.45)
        for b, v in zip(b3, s3):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.005, f"{v:.3f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#7A2418")
        if ax is axes[0]:
            ax.legend(frameon=True, facecolor="white", fontsize=8.0, loc="lower left")

    fig.suptitle("SemEval-2027 DiCo-NLI: All 4 Tracks — Single Model vs ML-M19 vs ML-M20 Stacking", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_png, dpi=DPI, facecolor=BG_COLOR)
    plt.close(fig)


def main() -> None:
    SUB_DIR.mkdir(parents=True, exist_ok=True)
    tmp_dir = OUT_DIR / "per_model_dev_preds_m20"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    train_all = load_all_tracks("train")
    dev_all = load_all_tracks("dev")
    train_refs = load_all_refs("train")
    dev_refs = load_all_refs("dev")

    y_tr = np.array([LABEL_TO_ID[x] for x in train_all["label"]], dtype=np.int64)
    tr_tracks = train_all["track"].to_numpy(dtype=np.int32)
    dv_tracks = dev_all["track"].to_numpy(dtype=np.int32)

    # Load 5-fold OOF caches
    md = np.load(CACHE_DIR / "oof_mdeberta_v3_xnli_jsd_bi.npz")
    xl = np.load(CACHE_DIR / "oof_xlmr_large_xnli_jsd_bi.npz")
    e5 = np.load(CACHE_DIR / "oof_ml_m10_e5_xgb.npz")

    fold_ids = md["fold_ids"]
    assert np.array_equal(fold_ids, xl["fold_ids"]) and np.array_equal(fold_ids, e5["fold_ids"]), "Fold ID mismatch across base models!"
    print(f"[Step 5] Loaded aligned 5-fold OOF caches (n_train={len(train_all)}, n_dev={len(dev_all)})", flush=True)

    # 1. Pick best ML-M10 variant strictly by 5-fold OOF Macro-4 Weighted F1
    e5_candidates = {
        "joint_fwd": (e5["joint_oof_fwd"], e5["joint_oof_rev"], e5["joint_dev_fwd"], e5["joint_dev_rev"]),
        "joint_bi": (e5["joint_oof_bi"], e5["joint_oof_bi"][:, REV_PERM], e5["joint_dev_bi"], e5["joint_dev_bi"][:, REV_PERM]),
        "pertrack_fwd": (e5["pertrack_oof_fwd"], e5["pertrack_oof_rev"], e5["pertrack_dev_fwd"], e5["pertrack_dev_rev"]),
        "pertrack_bi": (e5["pertrack_oof_bi"], e5["pertrack_oof_bi"][:, REV_PERM], e5["pertrack_dev_bi"], e5["pertrack_dev_bi"][:, REV_PERM]),
    }
    best_e5_name = None
    best_e5_wf1 = -1.0
    for cname, (of, _, _, _) in e5_candidates.items():
        m = eval_per_track_metrics(train_all, train_refs, of)
        wf1 = m["macro4"]["weighted_f1"]
        print(f"  ML-M10 candidate {cname:14s}: OOF macro4 W-F1={wf1:.4f}, Hard={m['macro4']['hard_cons']:.4f}, LL={m['macro4']['log_loss']:.4f}", flush=True)
        if wf1 > best_e5_wf1:
            best_e5_wf1 = wf1
            best_e5_name = cname

    e5_oof_f, e5_oof_r, e5_dev_f, e5_dev_r = e5_candidates[best_e5_name]
    print(f"  -> Selected ML-M10 representation (by OOF): {best_e5_name} (OOF macro4 W-F1={best_e5_wf1:.4f})", flush=True)

    # 2. Raw & leak-free nested Temperature-Scaled Transformer probabilities
    md_oof_fwd_raw = softmax_np(md["oof_fwd_logits"])
    md_oof_rev_raw = softmax_np(md["oof_rev_logits"])
    md_dev_fwd_raw = softmax_np(md["dev_fwd_logits"])
    md_dev_rev_raw = softmax_np(md["dev_rev_logits"])

    xl_oof_fwd_raw = softmax_np(xl["oof_fwd_logits"])
    xl_oof_rev_raw = softmax_np(xl["oof_rev_logits"])
    xl_dev_fwd_raw = softmax_np(xl["dev_fwd_logits"])
    xl_dev_rev_raw = softmax_np(xl["dev_rev_logits"])

    md_oof_bi_raw = fuse_bidirectional(md_oof_fwd_raw, md_oof_rev_raw, RW)
    md_oof_bi_raw_sw = fuse_bidirectional(md_oof_rev_raw, md_oof_fwd_raw, RW)
    md_dev_bi_raw = fuse_bidirectional(md_dev_fwd_raw, md_dev_rev_raw, RW)
    md_dev_bi_raw_sw = fuse_bidirectional(md_dev_rev_raw, md_dev_fwd_raw, RW)

    xl_oof_bi_raw = fuse_bidirectional(xl_oof_fwd_raw, xl_oof_rev_raw, RW)
    xl_oof_bi_raw_sw = fuse_bidirectional(xl_oof_rev_raw, xl_oof_fwd_raw, RW)
    xl_dev_bi_raw = fuse_bidirectional(xl_dev_fwd_raw, xl_dev_rev_raw, RW)
    xl_dev_bi_raw_sw = fuse_bidirectional(xl_dev_rev_raw, xl_dev_fwd_raw, RW)

    md_oof_f_cal, md_oof_r_cal, md_dev_f_cal, md_dev_r_cal, t_md, t_md_folds = nested_temp_scale(
        md["oof_fwd_logits"], md["oof_rev_logits"], md["dev_fwd_logits"], md["dev_rev_logits"], y_tr, fold_ids
    )
    xl_oof_f_cal, xl_oof_r_cal, xl_dev_f_cal, xl_dev_r_cal, t_xl, t_xl_folds = nested_temp_scale(
        xl["oof_fwd_logits"], xl["oof_rev_logits"], xl["dev_fwd_logits"], xl["dev_rev_logits"], y_tr, fold_ids
    )
    print(f"  OOF Temperatures: mDeBERTa-v3 T={t_md:.4f} (folds {[round(x,2) for x in t_md_folds]}), XLM-R-large T={t_xl:.4f} (folds {[round(x,2) for x in t_xl_folds]})", flush=True)

    md_oof_bi_cal = fuse_bidirectional(md_oof_f_cal, md_oof_r_cal, RW)
    md_oof_bi_cal_sw = fuse_bidirectional(md_oof_r_cal, md_oof_f_cal, RW)
    md_dev_bi_cal = fuse_bidirectional(md_dev_f_cal, md_dev_r_cal, RW)
    md_dev_bi_cal_sw = fuse_bidirectional(md_dev_r_cal, md_dev_f_cal, RW)

    xl_oof_bi_cal = fuse_bidirectional(xl_oof_f_cal, xl_oof_r_cal, RW)
    xl_oof_bi_cal_sw = fuse_bidirectional(xl_oof_r_cal, xl_oof_f_cal, RW)
    xl_dev_bi_cal = fuse_bidirectional(xl_dev_f_cal, xl_dev_r_cal, RW)
    xl_dev_bi_cal_sw = fuse_bidirectional(xl_dev_r_cal, xl_dev_f_cal, RW)

    # For bidirectional-fused E5 features, reversed view is already symmetric after alignment
    e5_oof_f_rev = e5_oof_r
    e5_dev_f_rev = e5_dev_r

    # 3. Feature matrices (forward & reversed views for post-stacking bidirectional fusion check)
    feature_sets = {
        "Core": (
            np.hstack([md_oof_bi_raw, xl_oof_bi_raw]),
            np.hstack([md_oof_bi_raw_sw, xl_oof_bi_raw_sw]),
            np.hstack([md_dev_bi_raw, xl_dev_bi_raw]),
            np.hstack([md_dev_bi_raw_sw, xl_dev_bi_raw_sw]),
        ),
        "Core_Cal": (
            np.hstack([md_oof_bi_cal, xl_oof_bi_cal]),
            np.hstack([md_oof_bi_cal_sw, xl_oof_bi_cal_sw]),
            np.hstack([md_dev_bi_cal, xl_dev_bi_cal]),
            np.hstack([md_dev_bi_cal_sw, xl_dev_bi_cal_sw]),
        ),
        "Diverse": (
            np.hstack([md_oof_bi_raw, xl_oof_bi_raw, e5_oof_f]),
            np.hstack([md_oof_bi_raw_sw, xl_oof_bi_raw_sw, e5_oof_f_rev]),
            np.hstack([md_dev_bi_raw, xl_dev_bi_raw, e5_dev_f]),
            np.hstack([md_dev_bi_raw_sw, xl_dev_bi_raw_sw, e5_dev_f_rev]),
        ),
        "Diverse_Cal": (
            np.hstack([md_oof_bi_cal, xl_oof_bi_cal, e5_oof_f]),
            np.hstack([md_oof_bi_cal_sw, xl_oof_bi_cal_sw, e5_oof_f_rev]),
            np.hstack([md_dev_bi_cal, xl_dev_bi_cal, e5_dev_f]),
            np.hstack([md_dev_bi_cal_sw, xl_dev_bi_cal_sw, e5_dev_f_rev]),
        ),
        "Rich_Cal": (
            np.hstack([md_oof_bi_cal, md_oof_f_cal, xl_oof_bi_cal, xl_oof_f_cal, e5_oof_f]),
            np.hstack([md_oof_bi_cal_sw, md_oof_r_cal, xl_oof_bi_cal_sw, xl_oof_r_cal, e5_oof_f_rev]),
            np.hstack([md_dev_bi_cal, md_dev_f_cal, xl_dev_bi_cal, xl_dev_f_cal, e5_dev_f]),
            np.hstack([md_dev_bi_cal_sw, md_dev_r_cal, xl_dev_bi_cal_sw, xl_dev_r_cal, e5_dev_f_rev]),
        ),
    }

    # Evaluate ML-M19 baseline on exact 5-fold OOF & Dev
    m19_oof_probs = 0.5 * md_oof_bi_cal + 0.5 * xl_oof_bi_cal
    m19_dev_probs = 0.5 * md_dev_bi_cal + 0.5 * xl_dev_bi_cal
    m19_oof_m = eval_per_track_metrics(train_all, train_refs, m19_oof_probs)
    m19_dev_m = eval_per_track_metrics(dev_all, dev_refs, m19_dev_probs, use_official_scorer=True, tmp_dir=tmp_dir, prefix="ml_m19_5foldcal")

    all_results = []
    summary_rows = []

    def append_row(variant: str, oof_m: Dict, dev_m: Dict, extra: Dict | None = None):
        r = {
            "variant": variant,
            "oof_macro4_wf1": oof_m["macro4"]["weighted_f1"],
            "oof_macro4_soft": oof_m["macro4"]["soft_cons"],
            "oof_macro4_hard": oof_m["macro4"]["hard_cons"],
            "oof_macro4_ll": oof_m["macro4"]["log_loss"],
            "dev_macro4_wf1": dev_m["macro4"]["weighted_f1"],
            "dev_macro4_soft": dev_m["macro4"]["soft_cons"],
            "dev_macro4_hard": dev_m["macro4"]["hard_cons"],
            "dev_macro4_ll": dev_m["macro4"]["log_loss"],
        }
        for t in (1, 2, 3, 4):
            r[f"oof_t{t}_wf1"] = oof_m[f"track{t}"]["weighted_f1"]
            r[f"oof_t{t}_hard"] = oof_m[f"track{t}"]["hard_cons"]
            r[f"dev_t{t}_wf1"] = dev_m[f"track{t}"]["weighted_f1"]
            r[f"dev_t{t}_soft"] = dev_m[f"track{t}"]["soft_cons"]
            r[f"dev_t{t}_hard"] = dev_m[f"track{t}"]["hard_cons"]
        if extra:
            r.update(extra)
        summary_rows.append(r)

    # Also log base models OOF
    for btag, op, dp in [
        ("BASE_mDeBERTa_v3_bi_cal", md_oof_bi_cal, md_dev_bi_cal),
        ("BASE_XLMR_large_bi_cal", xl_oof_bi_cal, xl_dev_bi_cal),
        (f"BASE_E5_XGB_{best_e5_name}", e5_oof_f, e5_dev_f),
        ("ML_M19_5FoldCal_Equal", m19_oof_probs, m19_dev_probs),
    ]:
        append_row(
            btag,
            eval_per_track_metrics(train_all, train_refs, op),
            eval_per_track_metrics(dev_all, dev_refs, dp, use_official_scorer=True, tmp_dir=tmp_dir, prefix=btag),
        )

    for fs_name, (Xof, Xor, Xdf, Xdr) in feature_sets.items():
        for mode in ("joint", "per_track"):
            vname = f"ML_M20_{fs_name}_{mode}"
            res = fit_eval_stacking_variant(
                vname, mode, Xof, Xor, Xdf, Xdr,
                y_tr, tr_tracks, dv_tracks, fold_ids,
                train_all, train_refs, dev_all, dev_refs, tmp_dir,
            )
            all_results.append(res)
            append_row(f"{vname}_direct", res["oof_direct"], res["dev_direct"], {"params": json.dumps(res["best_params"])})
            append_row(f"{vname}_postbi", res["oof_postbi"], res["dev_postbi"], {"params": json.dumps(res["best_params"])})
            print(
                f"  {vname:30s} | OOF dir={res['oof_direct']['macro4']['weighted_f1']:.4f} / bi={res['oof_postbi']['macro4']['weighted_f1']:.4f} "
                f"| DEV dir={res['dev_direct']['macro4']['weighted_f1']:.4f} / bi={res['dev_postbi']['macro4']['weighted_f1']:.4f}",
                flush=True,
            )

    # 4. Strict OOF-ONLY selection per Track for Tracks 2, 3, 4 (never look at Dev!)
    selected_per_track: Dict[int, Dict] = {}
    for t in (2, 3, 4):
        best_choice = None
        best_key = None
        for res in all_results:
            for post_mode, om_key, dm_key, pr_key in [
                ("direct", "oof_direct", "dev_direct", "dev_probs_direct"),
                ("postbi", "oof_postbi", "dev_postbi", "dev_probs_postbi"),
            ]:
                om_t = res[om_key][f"track{t}"]
                key = (round(om_t["weighted_f1"], 6), round(om_t["hard_cons"], 6), -om_t["log_loss"])
                if best_key is None or key > best_key:
                    best_key = key
                    best_choice = {
                        "variant": f"{res['name']}_{post_mode}",
                        "oof_metrics": om_t,
                        "dev_metrics": res[dm_key][f"track{t}"],
                        "params": res["best_params"],
                        "dev_probs": res[pr_key],
                    }
        selected_per_track[t] = best_choice
        print(
            f"\n[OOF-SELECTED WINNER] Track {t}: {best_choice['variant']} | "
            f"OOF W-F1={best_choice['oof_metrics']['weighted_f1']:.4f} | "
            f"DEV W-F1={best_choice['dev_metrics']['weighted_f1']:.4f}, "
            f"Soft={best_choice['dev_metrics']['soft_cons']:.4f}, "
            f"Hard={best_choice['dev_metrics']['hard_cons']:.4f}",
            flush=True,
        )

    # 5. Also report best single global Joint M20 variant (selected purely by OOF Macro-4 W-F1)
    best_global = None
    best_gkey = None
    for res in all_results:
        for post_mode, om_key, dm_key, pr_key in [
            ("direct", "oof_direct", "dev_direct", "dev_probs_direct"),
            ("postbi", "oof_postbi", "dev_postbi", "dev_probs_postbi"),
        ]:
            om4 = res[om_key]["macro4"]
            gkey = (round(om4["weighted_f1"], 6), round(om4["hard_cons"], 6), -om4["log_loss"])
            if best_gkey is None or gkey > best_gkey:
                best_gkey = gkey
                best_global = {
                    "variant": f"{res['name']}_{post_mode}",
                    "oof_m": res[om_key],
                    "dev_m": res[dm_key],
                    "params": res["best_params"],
                    "dev_probs": res[pr_key],
                }
    print(
        f"\n[OOF-SELECTED GLOBAL WINNER] {best_global['variant']} | "
        f"OOF MACRO-4={best_global['oof_m']['macro4']['weighted_f1']:.4f} | "
        f"DEV MACRO-4={best_global['dev_m']['macro4']['weighted_f1']:.4f}",
        flush=True,
    )

    # 6. Build final 4-track CodaBench ZIP (Track 1 = verified M20-Diverse 0.859016; Tracks 2-4 = OOF-selected ML-M20)
    zip_path = SUB_DIR / "G15_All4Tracks_M20_Dev.zip"
    final_scores = {}
    t1_src = M19_M20_DIR / "outputs" / "dev_submission_m20_diverse.csv"
    wf1s, softs, hards = [], [], []

    with zipfile.ZipFile(zip_path, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for t in (1, 2, 3, 4):
            tmpl = pd.read_csv(DATA_DEV_DIR / f"dico_nli_dev_track{t}_submission_template.csv", dtype=str, keep_default_na=False)
            if t == 1:
                df_t = pd.read_csv(t1_src, dtype=str, keep_default_na=False)
            else:
                mask = dv_tracks == t
                sub_df = dev_all.loc[mask].reset_index(drop=True)
                preds_t = [LABELS[i] for i in np.argmax(selected_per_track[t]["dev_probs"][mask], axis=1)]
                pred_map = dict(zip(sub_df["instance_id"], preds_t))
                df_t = tmpl[["instance_id"]].copy()
                df_t["label"] = df_t["instance_id"].map(pred_map)

            assert list(df_t.columns) == ["instance_id", "label"]
            assert df_t["instance_id"].tolist() == tmpl["instance_id"].tolist()
            assert not df_t["instance_id"].duplicated().any()
            assert set(df_t["label"]).issubset(set(LABELS))

            out_csv = SUB_DIR / f"track{t}_predictions.csv"
            csv_bytes = df_t.to_csv(index=False, lineterminator="\n").encode("utf-8")
            out_csv.write_bytes(csv_bytes)
            zf.writestr(f"track{t}_predictions.csv", csv_bytes)

            rep = score_files(str(DATA_DEV_DIR / f"dico_nli_dev_track{t}_reference.csv"), str(out_csv), write_outputs=False).to_dict()
            final_scores[f"track{t}"] = {k: float(v) for k, v in rep.items() if isinstance(v, (int, float, np.floating))}
            wf1s.append(final_scores[f"track{t}"]["weighted_f1"])
            softs.append(final_scores[f"track{t}"]["soft_cons"])
            hards.append(final_scores[f"track{t}"]["hard_cons"])

    final_scores["macro4"] = {
        "weighted_f1": float(np.mean(wf1s)),
        "soft_cons": float(np.mean(softs)),
        "hard_cons": float(np.mean(hards)),
    }

    # Verify ZIP root members
    with zipfile.ZipFile(zip_path, mode="r") as zf:
        assert zf.namelist() == [f"track{t}_predictions.csv" for t in (1, 2, 3, 4)]

    # Append final package row
    final_row = {
        "variant": "FINAL_4TRACK_M20_PACKAGE",
        "oof_macro4_wf1": float(np.mean([0.8349] + [selected_per_track[t]["oof_metrics"]["weighted_f1"] for t in (2, 3, 4)])),
        "oof_macro4_soft": np.nan,
        "oof_macro4_hard": np.nan,
        "oof_macro4_ll": np.nan,
        "dev_macro4_wf1": final_scores["macro4"]["weighted_f1"],
        "dev_macro4_soft": final_scores["macro4"]["soft_cons"],
        "dev_macro4_hard": final_scores["macro4"]["hard_cons"],
        "dev_macro4_ll": np.nan,
    }
    for t in (1, 2, 3, 4):
        final_row[f"dev_t{t}_wf1"] = final_scores[f"track{t}"]["weighted_f1"]
        final_row[f"dev_t{t}_soft"] = final_scores[f"track{t}"]["soft_cons"]
        final_row[f"dev_t{t}_hard"] = final_scores[f"track{t}"]["hard_cons"]
    summary_rows.append(final_row)

    rows_df = pd.DataFrame(summary_rows)
    rows_df.to_csv(OUT_DIR / "m20_multilingual_oof_and_dev_summary.csv", index=False)

    # Save metrics JSON (strip numpy arrays)
    clean_selected = {
        f"track{t}": {k: v for k, v in selected_per_track[t].items() if k != "dev_probs"}
        for t in (2, 3, 4)
    }
    metrics_payload = {
        "selected_e5_xgb_representation": best_e5_name,
        "temperatures_oof_full": {"mdeberta_v3_xnli": t_md, "xlmr_large_xnli": t_xl},
        "temperatures_oof_per_fold": {"mdeberta_v3_xnli": t_md_folds, "xlmr_large_xnli": t_xl_folds},
        "oof_selected_per_track": clean_selected,
        "oof_selected_global": {k: v for k, v in best_global.items() if k != "dev_probs"},
        "final_4track_m20_package": final_scores,
    }
    (OUT_DIR / "m20_multilingual_metrics.json").write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    # Write description_all4tracks_m20.txt
    desc = f"""Team / System: G15 — All-4-Track M20 Heterogeneous Stacking Ensemble
Tracks: Track 1 (English), Track 2 (Spanish), Track 3 (Basque), Track 4 (Mixed Multilingual)

1. System Overview
All four tracks use two-level M20 heterogeneous stacking ensembles trained strictly on 5-fold pair-aware Out-of-Fold (OOF) probability features grouped by pair_id (StratifiedGroupKFold, seed=42; zero train/val pair leakage and zero Official Dev tuning):
- Track 1 (English): M20-Diverse (M15 + M16 + M18 DeBERTa-v3-NLI + M10 all-MiniLM-L6-v2/XGBoost -> L2 Logistic Regression, C=0.05).
- Tracks 2, 3, 4 (Spanish, Basque, Mixed Cross-Language): Joint multilingual Level-1 base models:
  (1) MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7 (CE + masked JSD cw=0.10 + bidirectional fusion RW=0.50; OOF Temp T={t_md:.2f})
  (2) joeddav/xlm-roberta-large-xnli (CE + masked JSD cw=0.10 + bidirectional fusion RW=0.50; OOF Temp T={t_xl:.2f})
  (3) intfloat/multilingual-e5-base (frozen "query: "-prefixed embeddings [u,v,u-v,|u-v|,u*v], 3,840 dims) + XGBoost ({best_e5_name})
  Level-2 Multinomial L2 Logistic Regression winners selected strictly by 5-fold OOF CV:
  - Track 2: {selected_per_track[2]['variant']}
  - Track 3: {selected_per_track[3]['variant']}
  - Track 4: {selected_per_track[4]['variant']}

2. Independent Instance Prediction Compliance
Every prediction relies solely on the single instance's (text1, text2) pair (plus self-swapped (text2, text1) for bidirectional fusion) without using instance_id, pair_id, reverse_pair_id, row order, or cross-instance information.

3. Official Dev Verification (via official evaluation_functions)
- Track 1 (EN): W-F1 = {final_scores['track1']['weighted_f1']:.4f}, SoftCons = {final_scores['track1']['soft_cons']:.4f}, HardCons = {final_scores['track1']['hard_cons']:.4f}
- Track 2 (ES): W-F1 = {final_scores['track2']['weighted_f1']:.4f}, SoftCons = {final_scores['track2']['soft_cons']:.4f}, HardCons = {final_scores['track2']['hard_cons']:.4f}
- Track 3 (EU): W-F1 = {final_scores['track3']['weighted_f1']:.4f}, SoftCons = {final_scores['track3']['soft_cons']:.4f}, HardCons = {final_scores['track3']['hard_cons']:.4f}
- Track 4 (MX): W-F1 = {final_scores['track4']['weighted_f1']:.4f}, SoftCons = {final_scores['track4']['soft_cons']:.4f}, HardCons = {final_scores['track4']['hard_cons']:.4f}
- Macro-4 Avg:  W-F1 = {final_scores['macro4']['weighted_f1']:.4f}, SoftCons = {final_scores['macro4']['soft_cons']:.4f}, HardCons = {final_scores['macro4']['hard_cons']:.4f}
"""
    (SUB_DIR / "description_all4tracks_m20.txt").write_text(desc.strip() + "\n", encoding="utf-8")

    # Comparison figure vs previous ML-M19
    m19_metrics = json.loads((OUT_DIR / "multilingual_4track_metrics.json").read_text(encoding="utf-8"))
    plot_comparison(rows_df, m19_metrics, OUT_DIR / "08_m19_vs_m20_multilingual_tracks.png")

    print("\n=== FINAL ALL-4-TRACK M20 CODABENCH ZIP VERIFIED ===")
    print(f"  ZIP: {zip_path} ({zip_path.stat().st_size:,} bytes)")
    print(f"  T1: W-F1={final_scores['track1']['weighted_f1']:.6f}, Soft={final_scores['track1']['soft_cons']:.6f}, Hard={final_scores['track1']['hard_cons']:.6f}")
    print(f"  T2: W-F1={final_scores['track2']['weighted_f1']:.6f}, Soft={final_scores['track2']['soft_cons']:.6f}, Hard={final_scores['track2']['hard_cons']:.6f}")
    print(f"  T3: W-F1={final_scores['track3']['weighted_f1']:.6f}, Soft={final_scores['track3']['soft_cons']:.6f}, Hard={final_scores['track3']['hard_cons']:.6f}")
    print(f"  T4: W-F1={final_scores['track4']['weighted_f1']:.6f}, Soft={final_scores['track4']['soft_cons']:.6f}, Hard={final_scores['track4']['hard_cons']:.6f}")
    print(f"  MACRO-4: W-F1={final_scores['macro4']['weighted_f1']:.6f}, Soft={final_scores['macro4']['soft_cons']:.6f}, Hard={final_scores['macro4']['hard_cons']:.6f}")


if __name__ == "__main__":
    main()
