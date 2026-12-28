"""
Step 3: Run M19 Phase 2 (OOF Weight Search + Temperature Scaling + Forward/Bi Ablation)
and M20 Stacking + Logistic Regression (Core, Diverse, Extended, Calibrated, Forward/Bi)
with strict zero-leakage evaluation.

All weights, temperatures T, and Level-2 Logistic Regression hyperparameters (C, class_weight)
are selected EXCLUSIVELY on 5-fold pair-aware OOF, then applied once to Official Dev.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, log_loss

from common_utils import (
    BASE_INPUTS_DIR,
    LABELS,
    LABEL_TO_ID,
    N_SPLITS,
    OOF_DIR,
    OUT_DIR,
    SEED,
    SHORT_LABELS,
    apply_temperature,
    build_pair_aware_folds,
    fit_temperature,
    full_evaluation,
    fuse_bidirectional,
    read_dataset,
    softmax_np,
)

TABLES_DIR = OUT_DIR / "tables"
FIGURES_DIR = OUT_DIR / "figures"
BG_COLOR = "#F8F5EE"
DPI = 220


def ensure_dirs() -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def simplex_grid_3(step: float = 0.05) -> List[Tuple[float, float, float]]:
    n = int(round(1.0 / step))
    weights = []
    for i in range(n + 1):
        for j in range(n + 1 - i):
            k = n - i - j
            weights.append((i / n, j / n, k / n))
    return weights


def search_m19_weights_oof(
    p15: np.ndarray,
    p16: np.ndarray,
    p18: np.ndarray,
    y_ids: np.ndarray,
    y_str: List[str],
    ids: List[str],
    train_ref: pd.DataFrame,
    fold_ids: np.ndarray,
    step: float = 0.05,
) -> Dict:
    grid = simplex_grid_3(step)
    best_wf1_key = None
    best_wf1_w = None
    best_ll_val = float("inf")
    best_ll_w = None

    for w15, w16, w18 in grid:
        p = w15 * p15 + w16 * p16 + w18 * p18
        pred_ids = np.argmax(p, axis=1)
        wf1 = float(f1_score(y_ids, pred_ids, average="weighted", zero_division=0))
        ll = float(log_loss(y_ids, np.clip(p, 1e-12, 1.0)))
        if ll < best_ll_val:
            best_ll_val = ll
            best_ll_w = (w15, w16, w18)
        key = (round(wf1, 6), -ll)
        if best_wf1_key is None or key > best_wf1_key:
            best_wf1_key = key
            best_wf1_w = (w15, w16, w18)

    # Fold-level weight stability (nested 5-fold check: tune on 4 folds, eval on held-out fold)
    nested_wf1_probs = np.zeros_like(p15)
    nested_ll_probs = np.zeros_like(p15)
    fold_w_wf1, fold_w_ll = [], []
    for f in range(N_SPLITS):
        tr = fold_ids != f
        va = fold_ids == f
        bw_k, bw_w = None, None
        bl_v, bl_w = float("inf"), None
        for w15, w16, w18 in grid:
            p_tr = w15 * p15[tr] + w16 * p16[tr] + w18 * p18[tr]
            wf1 = float(f1_score(y_ids[tr], np.argmax(p_tr, 1), average="weighted", zero_division=0))
            ll = float(log_loss(y_ids[tr], np.clip(p_tr, 1e-12, 1.0)))
            if ll < bl_v:
                bl_v, bl_w = ll, (w15, w16, w18)
            k = (round(wf1, 6), -ll)
            if bw_k is None or k > bw_k:
                bw_k, bw_w = k, (w15, w16, w18)
        fold_w_wf1.append(bw_w)
        fold_w_ll.append(bl_w)
        nested_wf1_probs[va] = bw_w[0] * p15[va] + bw_w[1] * p16[va] + bw_w[2] * p18[va]
        nested_ll_probs[va] = bl_w[0] * p15[va] + bl_w[1] * p16[va] + bl_w[2] * p18[va]

    return {
        "best_wf1_weights": best_wf1_w,
        "best_ll_weights": best_ll_w,
        "fold_wf1_weights": fold_w_wf1,
        "fold_ll_weights": fold_w_ll,
        "nested_oof_wf1_probs": nested_wf1_probs,
        "nested_oof_ll_probs": nested_ll_probs,
    }


def evaluate_stacking_variant(
    name: str,
    desc: str,
    X_oof: np.ndarray,
    X_dev: np.ndarray,
    feature_names: List[str],
    y_tr_ids: np.ndarray,
    y_tr_str: List[str],
    tr_ids: List[str],
    train_ref: pd.DataFrame,
    y_dv_str: List[str],
    dv_ids: List[str],
    dev_ref: pd.DataFrame,
    fold_ids: np.ndarray,
    m15_oof_preds: List[str],
    m15_dev_preds: List[str],
) -> Tuple[Dict, List[Dict], np.ndarray, np.ndarray, LogisticRegression]:
    """Select (C, class_weight) strictly via pair-aware 5-fold CV on OOF, then refit on full OOF."""
    C_grid = [0.01, 0.05, 0.1, 0.3, 1.0, 3.0, 10.0]
    cw_grid = [None, "balanced"]

    grid_rows = []
    best_key = None
    best_cfg = None
    best_oof_probs = None

    for C in C_grid:
        for cw in cw_grid:
            cv_probs = np.zeros((len(y_tr_ids), len(LABELS)), dtype=np.float64)
            fold_wf1s = []
            for f in range(N_SPLITS):
                tr = fold_ids != f
                va = fold_ids == f
                clf = LogisticRegression(
                    C=C,
                    class_weight=cw,
                    solver="lbfgs",
                    max_iter=2000,
                    random_state=SEED,
                )
                clf.fit(X_oof[tr], y_tr_ids[tr])
                p_va = clf.predict_proba(X_oof[va])
                cv_probs[va] = p_va
                fold_wf1s.append(
                    float(f1_score(y_tr_ids[va], np.argmax(p_va, 1), average="weighted", zero_division=0))
                )

            oof_m, _, _, _ = full_evaluation(y_tr_str, cv_probs, tr_ids, train_ref, m15_oof_preds)
            row = {
                "variant": name,
                "C": C,
                "class_weight": "none" if cw is None else cw,
                "oof_cv_accuracy": oof_m["accuracy"],
                "oof_cv_weighted_f1": oof_m["weighted_f1"],
                "oof_cv_wf1_fold_mean": float(np.mean(fold_wf1s)),
                "oof_cv_wf1_fold_std": float(np.std(fold_wf1s)),
                "oof_cv_macro_f1": oof_m["macro_f1"],
                "oof_cv_soft_cons": oof_m["soft_cons"],
                "oof_cv_hard_cons": oof_m["hard_cons"],
                "oof_cv_log_loss": oof_m["log_loss"],
                "oof_cv_ece_15": oof_m["ece_15"],
            }
            grid_rows.append(row)
            key = (round(oof_m["weighted_f1"], 6), round(oof_m["hard_cons"], 6), -oof_m["log_loss"])
            if best_key is None or key > best_key:
                best_key = key
                best_cfg = {"C": C, "class_weight": cw}
                best_oof_probs = cv_probs

    # Fit final Level-2 LR on full 3,042 OOF matrix with OOF-selected config
    final_lr = LogisticRegression(
        C=best_cfg["C"],
        class_weight=best_cfg["class_weight"],
        solver="lbfgs",
        max_iter=2000,
        random_state=SEED,
    )
    final_lr.fit(X_oof, y_tr_ids)
    dev_probs = final_lr.predict_proba(X_dev)

    # Multi-seed stability check (5 seeds) on Level-2 LR
    seed_wf1s = []
    for sd in (42, 100, 2024, 2025, 2026):
        lr_s = LogisticRegression(
            C=best_cfg["C"],
            class_weight=best_cfg["class_weight"],
            solver="lbfgs",
            max_iter=2000,
            random_state=sd,
        )
        lr_s.fit(X_oof, y_tr_ids)
        p_s = lr_s.predict_proba(X_dev)
        seed_wf1s.append(float(f1_score([LABEL_TO_ID[x] for x in y_dv_str], np.argmax(p_s, 1), average="weighted")))

    oof_metrics, _, _, _ = full_evaluation(y_tr_str, best_oof_probs, tr_ids, train_ref, m15_oof_preds)
    dev_metrics, dev_pc, dev_dir, dev_cm = full_evaluation(y_dv_str, dev_probs, dv_ids, dev_ref, m15_dev_preds)

    # Per-fold OOF std for the selected config
    sel_row = next(
        r
        for r in grid_rows
        if r["C"] == best_cfg["C"]
        and r["class_weight"] == ("none" if best_cfg["class_weight"] is None else best_cfg["class_weight"])
    )

    summary = {
        "experiment": name,
        "description": desc,
        "num_features": X_oof.shape[1],
        "selected_C": best_cfg["C"],
        "selected_class_weight": "none" if best_cfg["class_weight"] is None else best_cfg["class_weight"],
        "oof_cv_wf1": oof_metrics["weighted_f1"],
        "oof_cv_wf1_fold_std": sel_row["oof_cv_wf1_fold_std"],
        "oof_cv_soft_cons": oof_metrics["soft_cons"],
        "oof_cv_hard_cons": oof_metrics["hard_cons"],
        "oof_cv_log_loss": oof_metrics["log_loss"],
        "dev_5seed_wf1_std": float(np.std(seed_wf1s)),
        **dev_metrics,
        "dev_per_class": dev_pc,
        "dev_dir_detail": dev_dir,
        "dev_cm": dev_cm,
    }
    return summary, grid_rows, best_oof_probs, dev_probs, final_lr


def plot_all_figures(
    final_df: pd.DataFrame,
    temp_df: pd.DataFrame,
    lr_coef_df: pd.DataFrame,
    cms: Dict[str, np.ndarray],
) -> None:
    plt.rcParams["axes.facecolor"] = BG_COLOR
    plt.rcParams["figure.facecolor"] = BG_COLOR

    # 1. Unified Leaderboard (M15, M16, M18, key M19, key M20)
    keep = [
        "M19-A (M15)",
        "Ref-M16",
        "Ref-M18",
        "M19-C (M15+M18 Eq)",
        "M19-D (Core Eq)",
        "M19-E-WF1 (OOF Opt)",
        "M19-F-Equal (TempCal)",
        "M19-F-OOF (TempCal)",
        "M20-Core",
        "M20-Diverse",
        "M20-Extended",
        "M20-Core-Cal",
        "M20-Diverse-Cal",
    ]
    sub = final_df[final_df["experiment"].isin(keep)].copy()
    x = np.arange(len(sub))
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.5), dpi=DPI)
    w = 0.26

    ax = axes[0]
    ax.bar(x - w, sub["weighted_f1"], w, label="Weighted F1", color="#2B5B84")
    ax.bar(x, sub["soft_cons"], w, label="SoftCons", color="#4E9A6F")
    ax.bar(x + w, sub["hard_cons"], w, label="HardCons", color="#D9822B")
    ax.set_xticks(x)
    ax.set_xticklabels(sub["experiment"], rotation=35, ha="right", fontsize=8)
    ax.set_ylim(0.80, 0.92)
    ax.set_ylabel("Official Dev Score")
    ax.set_title("M15–M20 Unified Comparison: F1 & Directional Consistency")
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    ax.legend(frameon=True, facecolor="white", fontsize=8.5)

    ax2 = axes[1]
    cols_ll = [
        "#7A8B99" if n.startswith(("M19-A", "Ref-")) else ("#B84A39" if n.startswith("M19-") else "#5B4B8A")
        for n in sub["experiment"]
    ]
    bars = ax2.bar(x, sub["log_loss"], width=0.58, color=cols_ll)
    ax2.set_xticks(x)
    ax2.set_xticklabels(sub["experiment"], rotation=35, ha="right", fontsize=8)
    ax2.set_ylabel("Official Dev Log Loss (Lower is Better)")
    ax2.set_title("M15–M20 Probability Quality (Log Loss)")
    ax2.grid(axis="y", linestyle="--", alpha=0.45)
    for b, v in zip(bars, sub["log_loss"]):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=7.2)
    ax2.set_ylim(0, max(sub["log_loss"]) * 1.15)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "01_m19_m20_unified_comparison.png", dpi=DPI, facecolor=BG_COLOR)
    plt.close(fig)

    # 2. Temperature Scaling before vs after (OOF & Dev Log Loss / ECE)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=DPI)
    xm = np.arange(len(temp_df))
    w = 0.34
    axes[0].bar(xm - w / 2, temp_df["dev_log_loss_raw"], w, label="Raw", color="#C96F53")
    axes[0].bar(xm + w / 2, temp_df["dev_log_loss_cal"], w, label="Temp-Scaled (OOF T)", color="#3D8B5E")
    axes[0].set_xticks(xm)
    axes[0].set_xticklabels([f"{m}\n(T={t:.2f})" for m, t in zip(temp_df["model"], temp_df["temperature_oof"])])
    axes[0].set_ylabel("Official Dev Log Loss")
    axes[0].set_title("Temperature Scaling Impact on Log Loss")
    axes[0].grid(axis="y", linestyle="--", alpha=0.45)
    axes[0].legend(frameon=True, facecolor="white")

    axes[1].bar(xm - w / 2, temp_df["dev_ece_raw"], w, label="Raw", color="#C96F53")
    axes[1].bar(xm + w / 2, temp_df["dev_ece_cal"], w, label="Temp-Scaled (OOF T)", color="#3D8B5E")
    axes[1].set_xticks(xm)
    axes[1].set_xticklabels([f"{m}\n(T={t:.2f})" for m, t in zip(temp_df["model"], temp_df["temperature_oof"])])
    axes[1].set_ylabel("Official Dev ECE (15-bin)")
    axes[1].set_title("Temperature Scaling Impact on Calibration (ECE)")
    axes[1].grid(axis="y", linestyle="--", alpha=0.45)
    axes[1].legend(frameon=True, facecolor="white")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "02_temperature_scaling_impact.png", dpi=DPI, facecolor=BG_COLOR)
    plt.close(fig)

    # 3. M20-Diverse LR Coefficient Heatmap
    div_coef = lr_coef_df[lr_coef_df["variant"] == "M20-Diverse"].copy()
    if not div_coef.empty:
        piv = div_coef.pivot(index="target_class", columns="feature", values="coefficient").loc[LABELS]
        fig, ax = plt.subplots(figsize=(12.5, 4.4), dpi=DPI)
        vmax = float(np.max(np.abs(piv.values)))
        im = ax.imshow(piv.values, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
        ax.set_yticks(range(4))
        ax.set_yticklabels(SHORT_LABELS)
        ax.set_xticks(range(piv.shape[1]))
        ax.set_xticklabels(piv.columns, rotation=40, ha="right", fontsize=8)
        ax.set_title("M20-Diverse Level-2 Logistic Regression Coefficients (OOF Trained)")
        for r in range(piv.shape[0]):
            for c in range(piv.shape[1]):
                val = piv.values[r, c]
                ax.text(c, r, f"{val:.2f}", ha="center", va="center", fontsize=7.2,
                        color="white" if abs(val) > vmax * 0.55 else "black")
        fig.colorbar(im, ax=ax, fraction=0.02, pad=0.02)
        fig.tight_layout()
        fig.savefig(FIGURES_DIR / "03_m20_diverse_lr_coefficients.png", dpi=DPI, facecolor=BG_COLOR)
        plt.close(fig)

    # 4. Confusion matrices of top systems
    cm_keys = [k for k in ["M19-A (M15)", "M19-F-Equal (TempCal)", "M20-Core", "M20-Diverse"] if k in cms]
    fig, axes = plt.subplots(1, len(cm_keys), figsize=(4.2 * len(cm_keys), 4.0), dpi=DPI)
    if len(cm_keys) == 1:
        axes = [axes]
    for ax, k in zip(axes, cm_keys):
        mat = cms[k]
        ax.imshow(mat, cmap="Blues")
        ax.set_xticks(range(4))
        ax.set_yticks(range(4))
        ax.set_xticklabels(SHORT_LABELS)
        ax.set_yticklabels(SHORT_LABELS)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Gold")
        ax.set_title(k, fontsize=9.5)
        th = mat.max() / 2.0
        for r in range(4):
            for c in range(4):
                ax.text(c, r, str(mat[r, c]), ha="center", va="center",
                        color="white" if mat[r, c] > th else "black", fontsize=9, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "04_m19_m20_confusion_matrices.png", dpi=DPI, facecolor=BG_COLOR)
    plt.close(fig)


def main() -> None:
    ensure_dirs()
    train_df = read_dataset("train", "participant_labeled")
    train_ref = read_dataset("train", "reference")
    dev_df = read_dataset("dev", "participant_labeled")
    dev_ref = read_dataset("dev", "reference")
    dev_tmpl = read_dataset("dev", "submission_template")

    fold_ids = build_pair_aware_folds(train_df)
    tr_ids = train_df["instance_id"].tolist()
    y_tr_str = train_df["label"].tolist()
    y_tr_ids = np.array([LABEL_TO_ID[x] for x in y_tr_str], dtype=np.int64)

    dv_ids = dev_df["instance_id"].tolist()
    y_dv_str = dev_df["label"].tolist()

    # Load all OOF & Dev arrays
    dev_npz = np.load(OOF_DIR / "dev_logits_m15_m16_m18.npz", allow_pickle=True)
    oof_1516 = np.load(OOF_DIR / "oof_m15_m16.npz")
    oof_18 = np.load(OOF_DIR / "oof_m18.npz")
    oof_10 = np.load(OOF_DIR / "oof_m10.npz")
    oof_06 = np.load(OOF_DIR / "oof_m06_calibrated.npz")

    # Base raw probabilities (official inference modes: M15=fwd, M16=bi, M18=bi, M10=prob, M06=cal_prob)
    oof_p15_fwd = oof_1516["m15_fwd_probs"]
    oof_p15_bi = oof_1516["m15_bi_probs"]
    oof_p16_fwd = oof_1516["m16_fwd_probs"]
    oof_p16_bi = oof_1516["m16_bi_probs"]
    oof_p18_fwd = oof_18["m18_fwd_probs"]
    oof_p18_bi = oof_18["m18_bi_probs"]
    oof_p10 = oof_10["oof_probs"]
    oof_p06 = oof_06["oof_cal_probs"]

    dev_p15_fwd = dev_npz["m15_fwd_probs"]
    dev_p15_bi = dev_npz["m15_bi_probs"]
    dev_p16_fwd = dev_npz["m16_fwd_probs"]
    dev_p16_bi = dev_npz["m16_bi_probs"]
    dev_p18_fwd = dev_npz["m18_fwd_probs"]
    dev_p18_bi = dev_npz["m18_bi_probs"]
    dev_p10 = oof_10["dev_probs"]
    dev_p06 = oof_06["dev_cal_probs"]

    m15_oof_preds = [LABELS[i] for i in np.argmax(oof_p15_fwd, axis=1)]
    m15_dev_preds = [LABELS[i] for i in np.argmax(dev_p15_fwd, axis=1)]

    # 1. Base models OOF vs Dev summary
    base_rows = []
    for tag, p_oof, p_dev in [
        ("M15", oof_p15_fwd, dev_p15_fwd),
        ("M16", oof_p16_bi, dev_p16_bi),
        ("M18", oof_p18_bi, dev_p18_bi),
        ("M10", oof_p10, dev_p10),
        ("M06_cal", oof_p06, dev_p06),
    ]:
        om, _, _, _ = full_evaluation(y_tr_str, p_oof, tr_ids, train_ref, m15_oof_preds)
        dm, _, _, _ = full_evaluation(y_dv_str, p_dev, dv_ids, dev_ref, m15_dev_preds)
        base_rows.append(
            {
                "model": tag,
                "oof_accuracy": om["accuracy"],
                "oof_weighted_f1": om["weighted_f1"],
                "oof_macro_f1": om["macro_f1"],
                "oof_soft_cons": om["soft_cons"],
                "oof_hard_cons": om["hard_cons"],
                "oof_log_loss": om["log_loss"],
                "oof_ece_15": om["ece_15"],
                "dev_accuracy": dm["accuracy"],
                "dev_weighted_f1": dm["weighted_f1"],
                "dev_macro_f1": dm["macro_f1"],
                "dev_soft_cons": dm["soft_cons"],
                "dev_hard_cons": dm["hard_cons"],
                "dev_log_loss": dm["log_loss"],
                "dev_ece_15": dm["ece_15"],
            }
        )
    base_df = pd.DataFrame(base_rows)
    base_df.to_csv(TABLES_DIR / "base_models_oof_vs_dev.csv", index=False)

    # 2. Temperature Scaling (fit strictly on OOF forward logits!)
    t15 = fit_temperature(oof_1516["m15_fwd_logits"], y_tr_ids)
    t16 = fit_temperature(oof_1516["m16_fwd_logits"], y_tr_ids)
    t18 = fit_temperature(oof_18["m18_fwd_logits"], y_tr_ids)

    oof_p15_cal = apply_temperature(oof_1516["m15_fwd_logits"], t15)
    oof_p15_bi_cal = fuse_bidirectional(
        oof_p15_cal, apply_temperature(oof_1516["m15_rev_logits"], t15), 0.5
    )
    oof_p16_cal = fuse_bidirectional(
        apply_temperature(oof_1516["m16_fwd_logits"], t16),
        apply_temperature(oof_1516["m16_rev_logits"], t16),
        0.5,
    )
    oof_p18_cal = fuse_bidirectional(
        apply_temperature(oof_18["m18_fwd_logits"], t18),
        apply_temperature(oof_18["m18_rev_logits"], t18),
        0.5,
    )

    dev_p15_cal = apply_temperature(dev_npz["m15_fwd_logits"], t15)
    dev_p15_bi_cal = fuse_bidirectional(
        dev_p15_cal, apply_temperature(dev_npz["m15_rev_logits"], t15), 0.5
    )
    dev_p16_cal = fuse_bidirectional(
        apply_temperature(dev_npz["m16_fwd_logits"], t16),
        apply_temperature(dev_npz["m16_rev_logits"], t16),
        0.5,
    )
    dev_p18_cal = fuse_bidirectional(
        apply_temperature(dev_npz["m18_fwd_logits"], t18),
        apply_temperature(dev_npz["m18_rev_logits"], t18),
        0.5,
    )

    temp_rows = []
    for tag, t_val, po_raw, po_cal, pd_raw, pd_cal in [
        ("M15", t15, oof_p15_fwd, oof_p15_cal, dev_p15_fwd, dev_p15_cal),
        ("M16", t16, oof_p16_bi, oof_p16_cal, dev_p16_bi, dev_p16_cal),
        ("M18", t18, oof_p18_bi, oof_p18_cal, dev_p18_bi, dev_p18_cal),
    ]:
        om_r, _, _, _ = full_evaluation(y_tr_str, po_raw, tr_ids, train_ref)
        om_c, _, _, _ = full_evaluation(y_tr_str, po_cal, tr_ids, train_ref)
        dm_r, _, _, _ = full_evaluation(y_dv_str, pd_raw, dv_ids, dev_ref)
        dm_c, _, _, _ = full_evaluation(y_dv_str, pd_cal, dv_ids, dev_ref)
        temp_rows.append(
            {
                "model": tag,
                "temperature_oof": t_val,
                "oof_log_loss_raw": om_r["log_loss"],
                "oof_log_loss_cal": om_c["log_loss"],
                "oof_ece_raw": om_r["ece_15"],
                "oof_ece_cal": om_c["ece_15"],
                "dev_log_loss_raw": dm_r["log_loss"],
                "dev_log_loss_cal": dm_c["log_loss"],
                "dev_ece_raw": dm_r["ece_15"],
                "dev_ece_cal": dm_c["ece_15"],
                "dev_wf1_raw": dm_r["weighted_f1"],
                "dev_wf1_cal": dm_c["weighted_f1"],
            }
        )
    temp_df = pd.DataFrame(temp_rows)
    temp_df.to_csv(TABLES_DIR / "temperature_scaling_summary.csv", index=False)

    # 3. M19 Phase 2 (Raw + OOF Weight Search + Temperature Scaling + Forward/Bi)
    oof_search_raw = search_m19_weights_oof(
        oof_p15_fwd, oof_p16_bi, oof_p18_bi, y_tr_ids, y_tr_str, tr_ids, train_ref, fold_ids
    )
    oof_search_cal = search_m19_weights_oof(
        oof_p15_cal, oof_p16_cal, oof_p18_cal, y_tr_ids, y_tr_str, tr_ids, train_ref, fold_ids
    )

    w_raw_wf1 = oof_search_raw["best_wf1_weights"]
    w_raw_ll = oof_search_raw["best_ll_weights"]
    w_cal_wf1 = oof_search_cal["best_wf1_weights"]
    w_cal_ll = oof_search_cal["best_ll_weights"]

    m19_specs = [
        ("M19-A (M15)", "M15 single baseline", (1.0, 0.0, 0.0), oof_p15_fwd, dev_p15_fwd),
        ("Ref-M16", "M16 single reference", (0.0, 1.0, 0.0), oof_p16_bi, dev_p16_bi),
        ("Ref-M18", "M18 single reference", (0.0, 0.0, 1.0), oof_p18_bi, dev_p18_bi),
        ("M19-B (M15+M16 Eq)", "M15+M16 equal", (0.5, 0.5, 0.0), 0.5 * oof_p15_fwd + 0.5 * oof_p16_bi, 0.5 * dev_p15_fwd + 0.5 * dev_p16_bi),
        ("M19-C (M15+M18 Eq)", "M15+M18 equal", (0.5, 0.0, 0.5), 0.5 * oof_p15_fwd + 0.5 * oof_p18_bi, 0.5 * dev_p15_fwd + 0.5 * dev_p18_bi),
        ("M19-D (Core Eq)", "M15+M16+M18 equal (1/3)", (1/3, 1/3, 1/3), (oof_p15_fwd + oof_p16_bi + oof_p18_bi) / 3.0, (dev_p15_fwd + dev_p16_bi + dev_p18_bi) / 3.0),
        ("M19-2 (0.50/0.25/0.25)", "M15-heavy preset", (0.5, 0.25, 0.25), 0.5 * oof_p15_fwd + 0.25 * oof_p16_bi + 0.25 * oof_p18_bi, 0.5 * dev_p15_fwd + 0.25 * dev_p16_bi + 0.25 * dev_p18_bi),
        ("M19-E-WF1 (OOF Opt)", f"OOF WF1-opt weights {tuple(round(x,2) for x in w_raw_wf1)}", w_raw_wf1, oof_search_raw["nested_oof_wf1_probs"], w_raw_wf1[0] * dev_p15_fwd + w_raw_wf1[1] * dev_p16_bi + w_raw_wf1[2] * dev_p18_bi),
        ("M19-E-LL (OOF Opt)", f"OOF LL-opt weights {tuple(round(x,2) for x in w_raw_ll)}", w_raw_ll, oof_search_raw["nested_oof_ll_probs"], w_raw_ll[0] * dev_p15_fwd + w_raw_ll[1] * dev_p16_bi + w_raw_ll[2] * dev_p18_bi),
        ("M19-F-Equal (TempCal)", "Temp-scaled Core equal (1/3)", (1/3, 1/3, 1/3), (oof_p15_cal + oof_p16_cal + oof_p18_cal) / 3.0, (dev_p15_cal + dev_p16_cal + dev_p18_cal) / 3.0),
        ("M19-F-M15M18 (TempCal)", "Temp-scaled M15+M18 equal (0.5/0.5)", (0.5, 0.0, 0.5), 0.5 * oof_p15_cal + 0.5 * oof_p18_cal, 0.5 * dev_p15_cal + 0.5 * dev_p18_cal),
        ("M19-F-OOF (TempCal)", f"Temp-scaled OOF WF1-opt {tuple(round(x,2) for x in w_cal_wf1)}", w_cal_wf1, oof_search_cal["nested_oof_wf1_probs"], w_cal_wf1[0] * dev_p15_cal + w_cal_wf1[1] * dev_p16_cal + w_cal_wf1[2] * dev_p18_cal),
        ("M19-F-OOF-LL (TempCal)", f"Temp-scaled OOF LL-opt {tuple(round(x,2) for x in w_cal_ll)}", w_cal_ll, oof_search_cal["nested_oof_ll_probs"], w_cal_ll[0] * dev_p15_cal + w_cal_ll[1] * dev_p16_cal + w_cal_ll[2] * dev_p18_cal),
        ("M19-G-Fwd (Equal)", "Forward-only equal (M15+M16_f+M18_f)", (1/3, 1/3, 1/3), (oof_p15_fwd + oof_p16_fwd + oof_p18_fwd) / 3.0, (dev_p15_fwd + dev_p16_fwd + dev_p18_fwd) / 3.0),
        ("M19-G-AllBi (Equal)", "All-bidirectional equal (M15_bi+M16_bi+M18_bi)", (1/3, 1/3, 1/3), (oof_p15_bi + oof_p16_bi + oof_p18_bi) / 3.0, (dev_p15_bi + dev_p16_bi + dev_p18_bi) / 3.0),
        ("M19-G-AllBi-Cal (Equal)", "Temp-scaled All-bi equal", (1/3, 1/3, 1/3), (oof_p15_bi_cal + oof_p16_cal + oof_p18_cal) / 3.0, (dev_p15_bi_cal + dev_p16_cal + dev_p18_cal) / 3.0),
    ]

    m19_rows = []
    cms = {}
    dev_probs_store = {}
    for name, desc, w, p_oof, p_dev in m19_specs:
        om, _, _, _ = full_evaluation(y_tr_str, p_oof, tr_ids, train_ref, m15_oof_preds)
        dm, _, _, cm = full_evaluation(y_dv_str, p_dev, dv_ids, dev_ref, m15_dev_preds)
        cms[name] = cm
        dev_probs_store[name] = p_dev
        m19_rows.append(
            {
                "experiment": name,
                "family": "M19",
                "description": desc,
                "weights": f"{w[0]:.2f}/{w[1]:.2f}/{w[2]:.2f}",
                "oof_wf1": om["weighted_f1"],
                "oof_soft_cons": om["soft_cons"],
                "oof_hard_cons": om["hard_cons"],
                "oof_log_loss": om["log_loss"],
                **dm,
            }
        )
    m19_df = pd.DataFrame(m19_rows)
    m19_df.to_csv(TABLES_DIR / "m19_phase2_summary.csv", index=False)

    # 4. M20 Stacking + Logistic Regression
    def make_fnames(models_list: List[str]) -> List[str]:
        return [f"{m}_{s}" for m in models_list for s in SHORT_LABELS]

    m20_specs = [
        ("M20-Core", "Stacking LR: M15 + M16 + M18 (12 feat)", np.hstack([oof_p15_fwd, oof_p16_bi, oof_p18_bi]), np.hstack([dev_p15_fwd, dev_p16_bi, dev_p18_bi]), make_fnames(["M15", "M16", "M18"])),
        ("M20-Diverse", "Stacking LR: Core + M10 (16 feat)", np.hstack([oof_p15_fwd, oof_p16_bi, oof_p18_bi, oof_p10]), np.hstack([dev_p15_fwd, dev_p16_bi, dev_p18_bi, dev_p10]), make_fnames(["M15", "M16", "M18", "M10"])),
        ("M20-Extended", "Stacking LR: Core + M10 + M06_cal (20 feat)", np.hstack([oof_p15_fwd, oof_p16_bi, oof_p18_bi, oof_p10, oof_p06]), np.hstack([dev_p15_fwd, dev_p16_bi, dev_p18_bi, dev_p10, dev_p06]), make_fnames(["M15", "M16", "M18", "M10", "M06"])),
        ("M20-Core-Cal", "Stacking LR: Temp-scaled Core (12 feat)", np.hstack([oof_p15_cal, oof_p16_cal, oof_p18_cal]), np.hstack([dev_p15_cal, dev_p16_cal, dev_p18_cal]), make_fnames(["M15c", "M16c", "M18c"])),
        ("M20-Diverse-Cal", "Stacking LR: Temp-scaled Core + M10 (16 feat)", np.hstack([oof_p15_cal, oof_p16_cal, oof_p18_cal, oof_p10]), np.hstack([dev_p15_cal, dev_p16_cal, dev_p18_cal, dev_p10]), make_fnames(["M15c", "M16c", "M18c", "M10"])),
        ("M20-Extended-Cal", "Stacking LR: Temp-scaled Core + M10 + M06_cal (20 feat)", np.hstack([oof_p15_cal, oof_p16_cal, oof_p18_cal, oof_p10, oof_p06]), np.hstack([dev_p15_cal, dev_p16_cal, dev_p18_cal, dev_p10, dev_p06]), make_fnames(["M15c", "M16c", "M18c", "M10", "M06"])),
        ("M20-Core-Fwd", "Stacking LR: Forward-only M15+M16_f+M18_f (12 feat)", np.hstack([oof_p15_fwd, oof_p16_fwd, oof_p18_fwd]), np.hstack([dev_p15_fwd, dev_p16_fwd, dev_p18_fwd]), make_fnames(["M15f", "M16f", "M18f"])),
        ("M20-Core-AllBi", "Stacking LR: All-bi M15_bi+M16_bi+M18_bi (12 feat)", np.hstack([oof_p15_bi, oof_p16_bi, oof_p18_bi]), np.hstack([dev_p15_bi, dev_p16_bi, dev_p18_bi]), make_fnames(["M15b", "M16b", "M18b"])),
    ]

    m20_rows = []
    all_grid_rows = []
    coef_rows = []
    m20_per_class_frames = []

    for name, desc, X_oof, X_dev, fnames in m20_specs:
        res, g_rows, oof_p, dev_p, lr_model = evaluate_stacking_variant(
            name, desc, X_oof, X_dev, fnames,
            y_tr_ids, y_tr_str, tr_ids, train_ref,
            y_dv_str, dv_ids, dev_ref,
            fold_ids, m15_oof_preds, m15_dev_preds,
        )
        all_grid_rows.extend(g_rows)
        cms[name] = res.pop("dev_cm")
        pc_df = res.pop("dev_per_class")
        pc_df.insert(0, "experiment", name)
        m20_per_class_frames.append(pc_df)
        dir_df = res.pop("dev_dir_detail")
        dev_probs_store[name] = dev_p

        # Save coefficients
        for ci, target_cls in enumerate(LABELS):
            for fi, fname in enumerate(fnames):
                coef_rows.append(
                    {
                        "variant": name,
                        "target_class": target_cls,
                        "feature": fname,
                        "coefficient": float(lr_model.coef_[ci, fi]),
                    }
                )

        # Save detailed dev predictions & submission for Core / Diverse / Extended / Diverse-Cal
        if name in ("M20-Core", "M20-Diverse", "M20-Extended", "M20-Core-Cal", "M20-Diverse-Cal"):
            slug = name.lower().replace("-", "_")
            preds = [LABELS[i] for i in np.argmax(dev_p, axis=1)]
            pdf = pd.DataFrame(
                {
                    "instance_id": dev_df["instance_id"],
                    "text1": dev_df["text1"],
                    "text2": dev_df["text2"],
                    "label": dev_df["label"],
                    "prediction": preds,
                    "m15_prediction": m15_dev_preds,
                    "changed_vs_m15": [p != m for p, m in zip(preds, m15_dev_preds)],
                    "correct": [p == y for p, y in zip(preds, y_dv_str)],
                }
            )
            for idx, lbl in enumerate(LABELS):
                pdf[f"prob_{lbl}"] = dev_p[:, idx]
            pdf.to_csv(TABLES_DIR / f"{slug}_dev_predictions.csv", index=False)
            dir_df.to_csv(TABLES_DIR / f"{slug}_dev_consistency.csv", index=False)
            pred_map = dict(zip(dv_ids, preds))
            sub = dev_tmpl[["instance_id"]].copy()
            sub["label"] = sub["instance_id"].map(pred_map)
            sub.to_csv(OUT_DIR / f"dev_submission_{slug}.csv", index=False)

        row_clean = {"family": "M20", **res}
        m20_rows.append(row_clean)

    m20_df = pd.DataFrame(m20_rows)
    grid_df = pd.DataFrame(all_grid_rows)
    coef_df = pd.DataFrame(coef_rows)
    m20_pc_df = pd.concat(m20_per_class_frames, ignore_index=True)

    m20_df.to_csv(TABLES_DIR / "m20_stacking_summary.csv", index=False)
    grid_df.to_csv(TABLES_DIR / "m20_hyperparam_oof_search.csv", index=False)
    coef_df.to_csv(TABLES_DIR / "m20_lr_coefficients.csv", index=False)
    m20_pc_df.to_csv(TABLES_DIR / "m20_per_class_metrics.csv", index=False)

    # Save best M19 Phase 2 submissions too
    for slug, exp_key in [("m19_e_wf1", "M19-E-WF1 (OOF Opt)"), ("m19_f_equal", "M19-F-Equal (TempCal)"), ("m19_f_oof", "M19-F-OOF (TempCal)")]:
        p_dev = dev_probs_store[exp_key]
        preds = [LABELS[i] for i in np.argmax(p_dev, axis=1)]
        sub = dev_tmpl[["instance_id"]].copy()
        sub["label"] = sub["instance_id"].map(dict(zip(dv_ids, preds)))
        sub.to_csv(OUT_DIR / f"dev_submission_{slug}.csv", index=False)

    # 5. Unified comparison table
    common_cols = [
        "experiment", "family", "description", "accuracy", "weighted_f1", "macro_f1",
        "soft_cons", "hard_cons", "consistent_but_wrong_pairs", "log_loss", "brier_score",
        "ece_15", "eq_recall", "no_recall", "fixed_vs_m15", "regressed_vs_m15", "net_gain_vs_m15",
    ]
    final_df = pd.concat([m19_df[common_cols], m20_df[common_cols]], ignore_index=True)
    m15_base_wf1 = float(m19_df.loc[m19_df["experiment"] == "M19-A (M15)", "weighted_f1"].iloc[0])
    m15_base_ll = float(m19_df.loc[m19_df["experiment"] == "M19-A (M15)", "log_loss"].iloc[0])
    final_df["delta_wf1_vs_m15"] = final_df["weighted_f1"] - m15_base_wf1
    final_df["delta_ll_vs_m15"] = final_df["log_loss"] - m15_base_ll
    final_df.to_csv(TABLES_DIR / "all_m19_m20_final_comparison.csv", index=False)

    # Save full metrics.json
    payload = {
        "temperatures_oof": {"M15": t15, "M16": t16, "M18": t18},
        "oof_m19_weight_search_raw": {
            "best_wf1_weights": w_raw_wf1,
            "best_ll_weights": w_raw_ll,
            "fold_wf1_weights": oof_search_raw["fold_wf1_weights"],
            "fold_ll_weights": oof_search_raw["fold_ll_weights"],
        },
        "oof_m19_weight_search_calibrated": {
            "best_wf1_weights": w_cal_wf1,
            "best_ll_weights": w_cal_ll,
            "fold_wf1_weights": oof_search_cal["fold_wf1_weights"],
            "fold_ll_weights": oof_search_cal["fold_ll_weights"],
        },
        "base_models_oof_vs_dev": base_rows,
        "temperature_scaling": temp_rows,
        "m19_experiments": m19_rows,
        "m20_experiments": m20_rows,
    }
    (OUT_DIR / "metrics.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # Figures
    plot_all_figures(final_df, temp_df, coef_df, cms)

    # Print readable tables
    pd.set_option("display.max_columns", 25)
    pd.set_option("display.width", 200)
    print("\n=== BASE MODELS: 5-FOLD OOF vs OFFICIAL DEV ===")
    print(base_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print("\n=== TEMPERATURE SCALING (FIT STRICTLY ON OOF) ===")
    print(temp_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print("\n=== M19 PHASE 2 SUMMARY (OFFICIAL DEV) ===")
    print(
        m19_df[
            ["experiment", "weights", "oof_wf1", "accuracy", "weighted_f1", "macro_f1", "soft_cons", "hard_cons", "consistent_but_wrong_pairs", "log_loss", "ece_15", "fixed_vs_m15", "regressed_vs_m15"]
        ].to_string(index=False, float_format=lambda x: f"{x:.4f}")
    )

    print("\n=== M20 STACKING + LR SUMMARY (OFFICIAL DEV) ===")
    print(
        m20_df[
            ["experiment", "selected_C", "selected_class_weight", "oof_cv_wf1", "oof_cv_wf1_fold_std", "accuracy", "weighted_f1", "macro_f1", "soft_cons", "hard_cons", "consistent_but_wrong_pairs", "log_loss", "ece_15", "fixed_vs_m15", "regressed_vs_m15"]
        ].to_string(index=False, float_format=lambda x: f"{x:.4f}")
    )


if __name__ == "__main__":
    main()
