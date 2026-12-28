"""Step 2: English Track 1 M19+ and M20+ Cumulative Zero-Leakage Ablation Suite.

Part A: Strictly same English base checkpoints (M15, M16, M18, M10, M06) for a
        100% apples-to-apples methodological comparison against CP3-1.
Part B: Cross-backbone extension reusing G15's own Track 1 XLM-R-large-XNLI
        and mDeBERTa-v3-XNLI checkpoints.

Strict zero-leakage guarantee:
  Every temperature, weight vector, regularization C, classifier config, and
  class threshold tau is selected EXCLUSIVELY on 5-fold pair-aware OOF CV.
  Official Dev labels are never touched during training or selection.
"""

from __future__ import annotations

import json
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, log_loss
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from core_utils import (
    CACHE_DIR,
    EN_DIR,
    LABELS,
    LABEL_TO_ID,
    ML_DIR,
    N_SPLITS,
    REV_PERM,
    SEED,
    SHORT_LABELS,
    SUB_DIR,
    TABLES_DIR,
    align_reversed,
    build_en_pair_aware_folds,
    centered_log_probs,
    ensure_dirs,
    evaluate_probs,
    fuse_bidirectional,
    jsd_divergence,
    nested_temperature_scale,
    normalize_probs,
    read_en_dataset,
    reversible_dir_jsd,
    save_verified_submission,
    softmax_np,
    uncertainty_features,
)


def nested_linear_pool_3(
    p1: np.ndarray, p2: np.ndarray, p3: np.ndarray,
    d1: np.ndarray, d2: np.ndarray, d3: np.ndarray,
    y_ids: np.ndarray, fold_ids: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, Tuple[float, float, float]]:
    grid = []
    for i in range(21):
        for j in range(21 - i):
            k = 20 - i - j
            if k / 20.0 <= 0.50:
                grid.append((i / 20.0, j / 20.0, k / 20.0))

    oof_p = np.zeros_like(p1)
    for f in range(N_SPLITS):
        tr, va = fold_ids != f, fold_ids == f
        bk, bw = None, None
        for w1, w2, w3 in grid:
            pt = w1 * p1[tr] + w2 * p2[tr] + w3 * p3[tr]
            wf1 = f1_score(y_ids[tr], np.argmax(pt, 1), average="weighted", zero_division=0)
            ll = log_loss(y_ids[tr], normalize_probs(pt), labels=[0, 1, 2, 3])
            key = (round(float(wf1), 6), -float(ll))
            if bk is None or key > bk:
                bk, bw = key, (w1, w2, w3)
        oof_p[va] = bw[0] * p1[va] + bw[1] * p2[va] + bw[2] * p3[va]

    # Full OOF weights for Dev
    bk, bw_full = None, None
    for w1, w2, w3 in grid:
        pt = w1 * p1 + w2 * p2 + w3 * p3
        wf1 = f1_score(y_ids, np.argmax(pt, 1), average="weighted", zero_division=0)
        ll = log_loss(y_ids, normalize_probs(pt), labels=[0, 1, 2, 3])
        key = (round(float(wf1), 6), -float(ll))
        if bk is None or key > bk:
            bk, bw_full = key, (w1, w2, w3)
    dev_p = bw_full[0] * d1 + bw_full[1] * d2 + bw_full[2] * d3
    return oof_p, dev_p, bw_full


def nested_log_pool(
    oof_list: List[np.ndarray],
    dev_list: List[np.ndarray],
    y_ids: np.ndarray,
    fold_ids: np.ndarray,
    eps: float = 1e-5,
) -> Tuple[np.ndarray, np.ndarray, List[float]]:
    """Nested OOF log-linear pooling (Product of Experts) via L2-regularized simplex weights."""
    from scipy.optimize import minimize

    m = len(oof_list)
    zo = [centered_log_probs(p, eps=eps) for p in oof_list]
    zd = [centered_log_probs(p, eps=eps) for p in dev_list]

    def fit_w(tr_mask: np.ndarray) -> np.ndarray:
        def obj(w: np.ndarray) -> float:
            z = sum(w[i] * zo[i][tr_mask] for i in range(m))
            p = softmax_np(z)
            return float(log_loss(y_ids[tr_mask], p, labels=[0, 1, 2, 3]))

        res = minimize(
            obj,
            x0=np.full(m, 1.0 / m),
            method="SLSQP",
            bounds=[(0.0, 1.0)] * m,
            constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
        )
        w = np.clip(res.x, 0.0, 1.0)
        return w / w.sum()

    # For 3-model case also check WF1-oriented discrete simplex vs NLL-optimal weights
    oof_p = np.zeros_like(oof_list[0])
    if m == 3:
        grid = []
        for i in range(21):
            for j in range(21 - i):
                k = 20 - i - j
                if k / 20.0 <= 0.50:
                    grid.append((i / 20.0, j / 20.0, k / 20.0))
        for f in range(N_SPLITS):
            tr, va = fold_ids != f, fold_ids == f
            bk, bw = None, None
            for w1, w2, w3 in grid:
                pt = softmax_np(w1 * zo[0][tr] + w2 * zo[1][tr] + w3 * zo[2][tr])
                wf1 = f1_score(y_ids[tr], np.argmax(pt, 1), average="weighted", zero_division=0)
                ll = log_loss(y_ids[tr], pt, labels=[0, 1, 2, 3])
                key = (round(float(wf1), 6), -float(ll))
                if bk is None or key > bk:
                    bk, bw = key, (w1, w2, w3)
            oof_p[va] = softmax_np(bw[0] * zo[0][va] + bw[1] * zo[1][va] + bw[2] * zo[2][va])
        bk, bw_full = None, None
        for w1, w2, w3 in grid:
            pt = softmax_np(w1 * zo[0] + w2 * zo[1] + w3 * zo[2])
            wf1 = f1_score(y_ids, np.argmax(pt, 1), average="weighted", zero_division=0)
            ll = log_loss(y_ids, pt, labels=[0, 1, 2, 3])
            key = (round(float(wf1), 6), -float(ll))
            if bk is None or key > bk:
                bk, bw_full = key, (w1, w2, w3)
        dev_p = softmax_np(bw_full[0] * zd[0] + bw_full[1] * zd[1] + bw_full[2] * zd[2])
        return oof_p, dev_p, list(bw_full)

    for f in range(N_SPLITS):
        tr, va = fold_ids != f, fold_ids == f
        wf = fit_w(tr)
        oof_p[va] = softmax_np(sum(wf[i] * zo[i][va] for i in range(m)))
    w_full = fit_w(np.ones(len(y_ids), dtype=bool))
    dev_p = softmax_np(sum(w_full[i] * zd[i] for i in range(m)))
    return oof_p, dev_p, [float(x) for x in w_full]


def nested_sym_prior_tau(
    oof_p: np.ndarray,
    dev_p: np.ndarray,
    y_ids: np.ndarray,
    fold_ids: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, Tuple[float, float]]:
    """Nested OOF symmetry-tied class multipliers tau = [1.0, tau_eq, 1.0, tau_no]."""
    eq_grid = np.linspace(0.80, 1.35, 23)
    no_grid = np.linspace(0.70, 1.25, 23)

    def fit_tau(p: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
        bk, bt = None, (1.0, 1.0)
        for teq in eq_grid:
            for tno in no_grid:
                tau = np.array([1.0, teq, 1.0, tno])
                wf1 = f1_score(y, np.argmax(p * tau, 1), average="weighted", zero_division=0)
                key = (round(float(wf1), 6), -abs(teq - 1.0) - abs(tno - 1.0))
                if bk is None or key > bk:
                    bk, bt = key, (float(teq), float(tno))
        return bt

    oof_adj = np.zeros_like(oof_p)
    for f in range(N_SPLITS):
        tr, va = fold_ids != f, fold_ids == f
        teq, tno = fit_tau(oof_p[tr], y_ids[tr])
        tau = np.array([1.0, teq, 1.0, tno])
        oof_adj[va] = normalize_probs(oof_p[va] * tau)

    teq_full, tno_full = fit_tau(oof_p, y_ids)
    dev_adj = normalize_probs(dev_p * np.array([1.0, teq_full, 1.0, tno_full]))
    return oof_adj, dev_adj, (teq_full, tno_full)


def eval_cv_lr(
    X_oof_f: np.ndarray,
    X_dev_f: np.ndarray,
    y_ids: np.ndarray,
    y_str: List[str],
    tr_ids: List[str],
    train_ref: pd.DataFrame,
    fold_ids: np.ndarray,
    X_oof_r: np.ndarray | None = None,
    X_dev_r: np.ndarray | None = None,
    sym_aug: bool = False,
    post_bi: bool = False,
    C_grid: List[float] | None = None,
    standardize: bool = False,
) -> Tuple[np.ndarray, np.ndarray, float, LogisticRegression, float]:
    """Select C strictly via 5-fold pair-aware OOF CV, then refit on full OOF."""
    if C_grid is None:
        C_grid = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 3.0, 10.0]

    best_key = None
    best_C = None
    best_oof = None
    best_fold_std = 0.0

    for C in C_grid:
        cv_p = np.zeros((len(y_ids), 4), dtype=np.float64)
        fold_wf1s = []
        for f in range(N_SPLITS):
            tr, va = fold_ids != f, fold_ids == f
            if sym_aug and X_oof_r is not None:
                X_tr = np.vstack([X_oof_f[tr], X_oof_r[tr]])
                y_tr = np.concatenate([y_ids[tr], np.array([REV_PERM[y] for y in y_ids[tr]])])
            else:
                X_tr, y_tr = X_oof_f[tr], y_ids[tr]

            if standardize:
                sc = StandardScaler()
                X_tr_s = sc.fit_transform(X_tr)
                X_vaf_s = sc.transform(X_oof_f[va])
                X_var_s = sc.transform(X_oof_r[va]) if X_oof_r is not None else None
            else:
                X_tr_s, X_vaf_s, X_var_s = X_tr, X_oof_f[va], (X_oof_r[va] if X_oof_r is not None else None)

            clf = LogisticRegression(C=C, solver="lbfgs", max_iter=2000, random_state=SEED)
            clf.fit(X_tr_s, y_tr)
            pf = clf.predict_proba(X_vaf_s)
            if post_bi and X_var_s is not None:
                pr = clf.predict_proba(X_var_s)
                cv_p[va] = fuse_bidirectional(pf, pr, 0.5)
            else:
                cv_p[va] = pf
            fold_wf1s.append(float(f1_score(y_ids[va], np.argmax(cv_p[va], 1), average="weighted", zero_division=0)))

        m = evaluate_probs(y_str, cv_p, tr_ids, train_ref)
        key = (round(m["weighted_f1"], 6), round(m["hard_cons"], 6), -m["log_loss"])
        if best_key is None or key > best_key:
            best_key = key
            best_C = C
            best_oof = cv_p
            best_fold_std = float(np.std(fold_wf1s))

    # Refit on full 3,042 OOF rows with OOF-selected C
    if sym_aug and X_oof_r is not None:
        X_full = np.vstack([X_oof_f, X_oof_r])
        y_full = np.concatenate([y_ids, np.array([REV_PERM[y] for y in y_ids])])
    else:
        X_full, y_full = X_oof_f, y_ids

    if standardize:
        sc = StandardScaler()
        X_full_s = sc.fit_transform(X_full)
        X_df_s = sc.transform(X_dev_f)
        X_dr_s = sc.transform(X_dev_r) if X_dev_r is not None else None
    else:
        X_full_s, X_df_s, X_dr_s = X_full, X_dev_f, X_dev_r

    clf_full = LogisticRegression(C=best_C, solver="lbfgs", max_iter=2000, random_state=SEED)
    clf_full.fit(X_full_s, y_full)
    dev_f = clf_full.predict_proba(X_df_s)
    if post_bi and X_dr_s is not None:
        dev_r = clf_full.predict_proba(X_dr_s)
        dev_p = fuse_bidirectional(dev_f, dev_r, 0.5)
    else:
        dev_p = dev_f

    return best_oof, dev_p, float(best_C), clf_full, best_fold_std


def eval_cv_mlp(
    X_oof_f: np.ndarray, X_oof_r: np.ndarray,
    X_dev_f: np.ndarray, X_dev_r: np.ndarray,
    y_ids: np.ndarray, y_str: List[str], tr_ids: List[str],
    train_ref: pd.DataFrame, fold_ids: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, Dict]:
    best_key, best_cfg, best_oof = None, None, None
    for hidden, alpha in [((16,), 0.5), ((24,), 1.0), ((32,), 2.0)]:
        cv_p = np.zeros((len(y_ids), 4), dtype=np.float64)
        for f in range(N_SPLITS):
            tr, va = fold_ids != f, fold_ids == f
            X_tr = np.vstack([X_oof_f[tr], X_oof_r[tr]])
            y_tr = np.concatenate([y_ids[tr], np.array([REV_PERM[y] for y in y_ids[tr]])])
            sc = StandardScaler()
            X_tr_s = sc.fit_transform(X_tr)
            X_vaf_s = sc.transform(X_oof_f[va])
            X_var_s = sc.transform(X_oof_r[va])
            # Average 3 seeds for stability
            p_acc = np.zeros((int(va.sum()), 4), dtype=np.float64)
            for sd in (42, 100, 2024):
                mlp = MLPClassifier(hidden_layer_sizes=hidden, alpha=alpha, max_iter=600, early_stopping=False, random_state=sd)
                mlp.fit(X_tr_s, y_tr)
                p_acc += fuse_bidirectional(mlp.predict_proba(X_vaf_s), mlp.predict_proba(X_var_s), 0.5) / 3.0
            cv_p[va] = p_acc
        m = evaluate_probs(y_str, cv_p, tr_ids, train_ref)
        key = (round(m["weighted_f1"], 6), round(m["hard_cons"], 6), -m["log_loss"])
        if best_key is None or key > best_key:
            best_key, best_cfg, best_oof = key, {"hidden": hidden, "alpha": alpha}, cv_p

    X_full = np.vstack([X_oof_f, X_oof_r])
    y_full = np.concatenate([y_ids, np.array([REV_PERM[y] for y in y_ids])])
    sc = StandardScaler()
    X_full_s = sc.fit_transform(X_full)
    X_df_s, X_dr_s = sc.transform(X_dev_f), sc.transform(X_dev_r)
    dev_p = np.zeros((len(X_dev_f), 4), dtype=np.float64)
    for sd in (42, 100, 2024):
        mlp = MLPClassifier(hidden_layer_sizes=best_cfg["hidden"], alpha=best_cfg["alpha"], max_iter=600, early_stopping=False, random_state=sd)
        mlp.fit(X_full_s, y_full)
        dev_p += fuse_bidirectional(mlp.predict_proba(X_df_s), mlp.predict_proba(X_dr_s), 0.5) / 3.0
    return best_oof, dev_p, best_cfg


def eval_cv_xgb_meta(
    X_oof_f: np.ndarray, X_oof_r: np.ndarray,
    X_dev_f: np.ndarray, X_dev_r: np.ndarray,
    y_ids: np.ndarray, y_str: List[str], tr_ids: List[str],
    train_ref: pd.DataFrame, fold_ids: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, Dict]:
    best_key, best_cfg, best_oof = None, None, None
    for n_est, reg in [(60, 5.0), (100, 10.0), (150, 15.0)]:
        cv_p = np.zeros((len(y_ids), 4), dtype=np.float64)
        for f in range(N_SPLITS):
            tr, va = fold_ids != f, fold_ids == f
            X_tr = np.vstack([X_oof_f[tr], X_oof_r[tr]])
            y_tr = np.concatenate([y_ids[tr], np.array([REV_PERM[y] for y in y_ids[tr]])])
            clf = XGBClassifier(
                objective="multi:softprob", num_class=4, eval_metric="mlogloss",
                n_estimators=n_est, max_depth=2, learning_rate=0.05, reg_lambda=reg,
                min_child_weight=15, subsample=0.8, colsample_bytree=0.8,
                tree_method="hist", n_jobs=4, random_state=SEED, verbosity=0,
            )
            clf.fit(X_tr, y_tr)
            cv_p[va] = fuse_bidirectional(clf.predict_proba(X_oof_f[va]), clf.predict_proba(X_oof_r[va]), 0.5)
        m = evaluate_probs(y_str, cv_p, tr_ids, train_ref)
        key = (round(m["weighted_f1"], 6), round(m["hard_cons"], 6), -m["log_loss"])
        if best_key is None or key > best_key:
            best_key, best_cfg, best_oof = key, {"n_estimators": n_est, "reg_lambda": reg}, cv_p

    X_full = np.vstack([X_oof_f, X_oof_r])
    y_full = np.concatenate([y_ids, np.array([REV_PERM[y] for y in y_ids])])
    clf_f = XGBClassifier(
        objective="multi:softprob", num_class=4, eval_metric="mlogloss",
        n_estimators=best_cfg["n_estimators"], max_depth=2, learning_rate=0.05, reg_lambda=best_cfg["reg_lambda"],
        min_child_weight=15, subsample=0.8, colsample_bytree=0.8,
        tree_method="hist", n_jobs=4, random_state=SEED, verbosity=0,
    )
    clf_f.fit(X_full, y_full)
    dev_p = fuse_bidirectional(clf_f.predict_proba(X_dev_f), clf_f.predict_proba(X_dev_r), 0.5)
    return best_oof, dev_p, best_cfg


def build_gated_meta_features(
    p15f: np.ndarray, p15r: np.ndarray, p15b: np.ndarray,
    p18f: np.ndarray, p18r: np.ndarray, p18b: np.ndarray,
    p10b: np.ndarray,
    sbert_cos: np.ndarray | None = None,
    extra_bi_models: List[np.ndarray] | None = None,
    extra_names: List[str] | None = None,
    p06b: np.ndarray | None = None,
) -> Tuple[np.ndarray, List[str]]:
    p15r_al = align_reversed(p15r)
    p18r_al = align_reversed(p18r)

    blocks = [
        centered_log_probs(p15b),
        centered_log_probs(p18b),
        centered_log_probs(p10b),
        centered_log_probs(p15f) - centered_log_probs(p15r_al),
        centered_log_probs(p18f) - centered_log_probs(p18r_al),
        uncertainty_features(p15b),
        uncertainty_features(p18b),
        uncertainty_features(p10b),
        reversible_dir_jsd(p15f, p15r),
        reversible_dir_jsd(p18f, p18r),
        jsd_divergence(p15b, p18b),
        jsd_divergence(0.5 * (p15b + p18b), p10b),
    ]
    names = (
        [f"lp_M15b_{s}" for s in SHORT_LABELS]
        + [f"lp_M18b_{s}" for s in SHORT_LABELS]
        + [f"lp_M10b_{s}" for s in SHORT_LABELS]
        + [f"dl_M15_{s}" for s in SHORT_LABELS]
        + [f"dl_M18_{s}" for s in SHORT_LABELS]
        + ["H_M15b", "M_M15b", "H_M18b", "M_M18b", "H_M10b", "M_M10b"]
        + ["dirJSD_M15", "dirJSD_M18", "xJSD_15_18", "xJSD_DeB_10"]
    )
    if sbert_cos is not None:
        blocks.append(sbert_cos)
        names.append("sbert_cos")
    if p06b is not None:
        blocks.append(centered_log_probs(p06b))
        blocks.append(uncertainty_features(p06b))
        blocks.append(jsd_divergence(0.5 * (p15b + p18b), p06b))
        names += [f"lp_M06b_{s}" for s in SHORT_LABELS] + ["H_M06b", "M_M06b", "xJSD_DeB_06"]
    if extra_bi_models is not None and extra_names is not None:
        for bm, bname in zip(extra_bi_models, extra_names):
            blocks.append(centered_log_probs(bm))
            blocks.append(uncertainty_features(bm))
            names += [f"lp_{bname}_{s}" for s in SHORT_LABELS] + [f"H_{bname}", f"M_{bname}"]
        blocks.append(jsd_divergence(0.5 * (p15b + p18b), extra_bi_models[0]))
        names.append(f"xJSD_DeB_{extra_names[0]}")
    return np.hstack(blocks), names


def main() -> None:
    ensure_dirs()
    train_df = read_en_dataset("train", "participant_labeled")
    train_ref = read_en_dataset("train", "reference")
    dev_df = read_en_dataset("dev", "participant_labeled")
    dev_ref = read_en_dataset("dev", "reference")

    en_ref_csv = EN_DIR / "data" / "dico_nli_dev_track1_reference.csv"
    en_tmpl_csv = EN_DIR / "data" / "dico_nli_dev_track1_submission_template.csv"
    tmp_pred_csv = CACHE_DIR / "_tmp_en_pred.csv"

    fold_ids = build_en_pair_aware_folds(train_df)
    tr_ids = train_df["instance_id"].tolist()
    y_tr_str = train_df["label"].tolist()
    y_tr_ids = np.array([LABEL_TO_ID[x] for x in y_tr_str], dtype=np.int64)

    dv_ids = dev_df["instance_id"].tolist()
    y_dv_str = dev_df["label"].tolist()

    # Load verified caches
    dev_npz = np.load(EN_DIR / "cache_oof" / "dev_logits_m15_m16_m18.npz", allow_pickle=True)
    oof_1516 = np.load(EN_DIR / "cache_oof" / "oof_m15_m16.npz")
    oof_18 = np.load(EN_DIR / "cache_oof" / "oof_m18.npz")
    oof_10_orig = np.load(EN_DIR / "cache_oof" / "oof_m10.npz")
    m10_bi_npz = np.load(CACHE_DIR / "oof_m10_bi.npz")
    m06_bi_npz = np.load(CACHE_DIR / "oof_m06_bi.npz")
    xb_npz = np.load(CACHE_DIR / "en_cross_backbone_oof_dev.npz")

    # Leak-free nested temperature scaling for DeBERTa M15, M16, M18 and Cross-Backbone XLMR, mDeB
    p15f_c, p15r_c, d15f_c, d15r_c, t15, _ = nested_temperature_scale(
        oof_1516["m15_fwd_logits"], oof_1516["m15_rev_logits"],
        dev_npz["m15_fwd_logits"], dev_npz["m15_rev_logits"], y_tr_ids, fold_ids
    )
    p16f_c, p16r_c, d16f_c, d16r_c, t16, _ = nested_temperature_scale(
        oof_1516["m16_fwd_logits"], oof_1516["m16_rev_logits"],
        dev_npz["m16_fwd_logits"], dev_npz["m16_rev_logits"], y_tr_ids, fold_ids
    )
    p18f_c, p18r_c, d18f_c, d18r_c, t18, _ = nested_temperature_scale(
        oof_18["m18_fwd_logits"], oof_18["m18_rev_logits"],
        dev_npz["m18_fwd_logits"], dev_npz["m18_rev_logits"], y_tr_ids, fold_ids
    )
    pxlf_c, pxlr_c, dxlf_c, dxlr_c, txl, _ = nested_temperature_scale(
        xb_npz["xl_oof_fwd_logits"], xb_npz["xl_oof_rev_logits"],
        xb_npz["xl_dev_fwd_logits"], xb_npz["xl_dev_rev_logits"], y_tr_ids, fold_ids
    )
    pmdf_c, pmdr_c, dmdf_c, dmdr_c, tmd, _ = nested_temperature_scale(
        xb_npz["md_oof_fwd_logits"], xb_npz["md_oof_rev_logits"],
        xb_npz["md_dev_fwd_logits"], xb_npz["md_dev_rev_logits"], y_tr_ids, fold_ids
    )
    print(f"[Step 2] OOF Temperatures: M15={t15:.3f}, M16={t16:.3f}, M18={t18:.3f}, XLMR={txl:.3f}, mDeB={tmd:.3f}", flush=True)

    p15b_c, p15b_c_sw = fuse_bidirectional(p15f_c, p15r_c, 0.5), fuse_bidirectional(p15r_c, p15f_c, 0.5)
    d15b_c, d15b_c_sw = fuse_bidirectional(d15f_c, d15r_c, 0.5), fuse_bidirectional(d15r_c, d15f_c, 0.5)
    p16b_c, p16b_c_sw = fuse_bidirectional(p16f_c, p16r_c, 0.5), fuse_bidirectional(p16r_c, p16f_c, 0.5)
    d16b_c, d16b_c_sw = fuse_bidirectional(d16f_c, d16r_c, 0.5), fuse_bidirectional(d16r_c, d16f_c, 0.5)
    p18b_c, p18b_c_sw = fuse_bidirectional(p18f_c, p18r_c, 0.5), fuse_bidirectional(p18r_c, p18f_c, 0.5)
    d18b_c, d18b_c_sw = fuse_bidirectional(d18f_c, d18r_c, 0.5), fuse_bidirectional(d18r_c, d18f_c, 0.5)
    pxlb_c, pxlb_c_sw = fuse_bidirectional(pxlf_c, pxlr_c, 0.5), fuse_bidirectional(pxlr_c, pxlf_c, 0.5)
    dxlb_c, dxlb_c_sw = fuse_bidirectional(dxlf_c, dxlr_c, 0.5), fuse_bidirectional(dxlr_c, dxlf_c, 0.5)
    pmdb_c, pmdb_c_sw = fuse_bidirectional(pmdf_c, pmdr_c, 0.5), fuse_bidirectional(pmdr_c, pmdf_c, 0.5)
    dmdb_c, dmdb_c_sw = fuse_bidirectional(dmdf_c, dmdr_c, 0.5), fuse_bidirectional(dmdr_c, dmdf_c, 0.5)

    p10b, p10b_sw = m10_bi_npz["oof_bi"], m10_bi_npz["oof_bi_sw"]
    d10b, d10b_sw = m10_bi_npz["dev_bi"], m10_bi_npz["dev_bi_sw"]
    p06b, p06b_sw = m06_bi_npz["oof_bi"], m06_bi_npz["oof_bi_sw"]
    d06b, d06b_sw = m06_bi_npz["dev_bi"], m06_bi_npz["dev_bi_sw"]
    cos_oof, cos_dev = m10_bi_npz["sbert_cos_oof"], m10_bi_npz["sbert_cos_dev"]

    m15_oof_preds = [LABELS[i] for i in np.argmax(oof_1516["m15_fwd_probs"], axis=1)]
    m15_dev_preds = [LABELS[i] for i in np.argmax(dev_npz["m15_fwd_probs"], axis=1)]

    rows: List[Dict] = []
    stored_probs: Dict[str, np.ndarray] = {}

    def record(name: str, group: str, desc: str, oof_p: np.ndarray, dev_p: np.ndarray, extra: Dict | None = None):
        om = evaluate_probs(y_tr_str, oof_p, tr_ids, train_ref, m15_oof_preds)
        dm = evaluate_probs(
            y_dv_str, dev_p, dv_ids, dev_ref, m15_dev_preds,
            official_ref_csv=en_ref_csv, tmp_pred_csv=tmp_pred_csv, template_csv=en_tmpl_csv,
        )
        stored_probs[f"{name}__oof"] = oof_p
        stored_probs[f"{name}__dev"] = dev_p
        r = {
            "experiment": name,
            "group": group,
            "description": desc,
            "oof_wf1": om["weighted_f1"],
            "oof_soft": om["soft_cons"],
            "oof_hard": om["hard_cons"],
            "oof_ll": om["log_loss"],
            "dev_wf1": dm["weighted_f1"],
            "dev_acc": dm["accuracy"],
            "dev_macro_f1": dm["macro_f1"],
            "dev_soft": dm["soft_cons"],
            "dev_hard": dm["hard_cons"],
            "dev_ll": dm["log_loss"],
            "dev_ece": dm["ece_15"],
            "dev_eq_rec": dm["eq_recall"],
            "dev_no_rec": dm["no_recall"],
            "dev_no_prec": dm["no_precision"],
            "fixed_vs_m15": dm["fixed_vs_m15"],
            "regressed_vs_m15": dm["regressed_vs_m15"],
            "net_vs_m15": dm["net_gain_vs_m15"],
            "params": json.dumps(extra) if extra else "",
        }
        rows.append(r)
        print(
            f"  {name:34s} | OOF WF1={om['weighted_f1']:.4f} Hard={om['hard_cons']:.4f} LL={om['log_loss']:.4f} "
            f"| DEV WF1={dm['weighted_f1']:.4f} Soft={dm['soft_cons']:.4f} Hard={dm['hard_cons']:.4f} LL={dm['log_loss']:.4f} (+{dm['fixed_vs_m15']}/-{dm['regressed_vs_m15']})",
            flush=True,
        )

    # ============================================================
    # BASELINES (Reproduced & verified against CP3-1)
    # ============================================================
    print("\n=== BASELINES (REPRODUCTION CHECK) ===", flush=True)
    record("B0_M15_Single", "Baseline", "Single DeBERTa-v3-NLI forward", oof_1516["m15_fwd_probs"], dev_npz["m15_fwd_probs"])
    record(
        "B1_M19C_Equal", "Baseline", "0.5*M15 + 0.5*M18 raw prob avg",
        0.5 * oof_1516["m15_fwd_probs"] + 0.5 * oof_18["m18_bi_probs"],
        0.5 * dev_npz["m15_fwd_probs"] + 0.5 * dev_npz["m18_bi_probs"],
    )

    # Reproduce exact M20-Core, M20-Diverse, M20-Diverse-Cal (using saved CP3-1 selected C values)
    X_core_o = np.hstack([oof_1516["m15_fwd_probs"], oof_1516["m16_bi_probs"], oof_18["m18_bi_probs"]])
    X_core_d = np.hstack([dev_npz["m15_fwd_probs"], dev_npz["m16_bi_probs"], dev_npz["m18_bi_probs"]])
    o_b2, d_b2, c_b2, _, _ = eval_cv_lr(X_core_o, X_core_d, y_tr_ids, y_tr_str, tr_ids, train_ref, fold_ids, C_grid=[0.1])
    record("B2_M20_Core", "Baseline", "CP3-1 M20-Core raw prob LR (C=0.1)", o_b2, d_b2, {"C": c_b2})

    X_div_o = np.hstack([X_core_o, oof_10_orig["oof_probs"]])
    X_div_d = np.hstack([X_core_d, oof_10_orig["dev_probs"]])
    o_b3, d_b3, c_b3, _, _ = eval_cv_lr(X_div_o, X_div_d, y_tr_ids, y_tr_str, tr_ids, train_ref, fold_ids, C_grid=[0.05])
    record("B3_M20_Diverse", "Baseline", "CP3-1 M20-Diverse raw prob LR (C=0.05)", o_b3, d_b3, {"C": c_b3})

    X_divc_o = np.hstack([p15f_c, p16b_c, p18b_c, oof_10_orig["oof_probs"]])
    X_divc_d = np.hstack([d15f_c, d16b_c, d18b_c, oof_10_orig["dev_probs"]])
    o_b4, d_b4, c_b4, clf_b4, _ = eval_cv_lr(X_divc_o, X_divc_d, y_tr_ids, y_tr_str, tr_ids, train_ref, fold_ids, C_grid=[3.0])
    record("B4_M20_Diverse_Cal", "Baseline", "CP3-1 M20-Diverse-Cal prob LR (C=3.0)", o_b4, d_b4, {"C": c_b4})

    # Assert exact baseline reproduction against CP3-1
    assert abs(rows[0]["dev_wf1"] - 0.8481224885) < 1e-4, f"M15 mismatch: {rows[0]['dev_wf1']}"
    assert abs(rows[1]["dev_wf1"] - 0.8505584738) < 1e-4, f"M19-C mismatch: {rows[1]['dev_wf1']}"
    assert abs(rows[2]["dev_wf1"] - 0.8404749514) < 1e-4, f"M20-Core mismatch: {rows[2]['dev_wf1']}"
    assert abs(rows[3]["dev_wf1"] - 0.8590164592) < 1e-4, f"M20-Diverse mismatch: {rows[3]['dev_wf1']}"
    print("  [CHECK] All CP3-1 baselines reproduced to < 1e-4!", flush=True)

    # Save B4 coefficients for symmetry comparison plot
    b4_fnames = [f"{m}_{s}" for m in ["M15c", "M16c", "M18c", "M10"] for s in SHORT_LABELS]
    pd.DataFrame(
        [{"target_class": LABELS[ci], "feature": b4_fnames[fi], "coef": float(clf_b4.coef_[ci, fi])}
         for ci in range(4) for fi in range(len(b4_fnames))]
    ).to_csv(TABLES_DIR / "cp3_1_m20_diverse_cal_coef.csv", index=False)

    # ============================================================
    # PART A: M19+ IMPROVEMENTS (Pure English Base Models)
    # ============================================================
    print("\n=== PART A: M19+ IMPROVEMENTS (PURE ENGLISH BASE MODELS) ===", flush=True)
    o_m19_lin, d_m19_lin, w_lin = nested_linear_pool_3(p15b_c, p18b_c, p10b, d15b_c, d18b_c, d10b, y_tr_ids, fold_ids)
    record("M19p_1_BiCal_LinearPool", "M19+_PureEN", "Nested linear pool M15b_c+M18b_c+M10b", o_m19_lin, d_m19_lin, {"w": w_lin})

    o_m19_log, d_m19_log, w_log = nested_log_pool([p15b_c, p18b_c, p10b], [d15b_c, d18b_c, d10b], y_tr_ids, fold_ids)
    record("M19p_2_LogLinearPool", "M19+_PureEN", "Log-linear pool (PoE) M15b_c+M18b_c+M10b", o_m19_log, d_m19_log, {"w": w_log})

    o_m19_log4, d_m19_log4, w_log4 = nested_log_pool([p15b_c, p18b_c, p10b, p06b], [d15b_c, d18b_c, d10b, d06b], y_tr_ids, fold_ids)
    record("M19p_2b_LogPool_with_M06b", "M19+_PureEN", "Log-linear pool M15b_c+M18b_c+M10b+M06b", o_m19_log4, d_m19_log4, {"w": w_log4})

    o_m19_tau, d_m19_tau, tau_en = nested_sym_prior_tau(o_m19_log, d_m19_log, y_tr_ids, fold_ids)
    record("M19p_3_LogPool_SymTau", "M19+_PureEN", "Log-linear pool + symmetry-tied tau", o_m19_tau, d_m19_tau, {"w": w_log, "tau_eq_no": tau_en})

    # ============================================================
    # PART A: M20+ CUMULATIVE ABLATIONS (Pure English Base Models)
    # ============================================================
    print("\n=== PART A: M20+ CUMULATIVE ABLATION LADDER (PURE ENGLISH) ===", flush=True)

    # Step A: De-collinearized calibrated bi + M10-Bi (raw probabilities)
    Xa_o = np.hstack([p15b_c, p18b_c, p10b])
    Xa_d = np.hstack([d15b_c, d18b_c, d10b])
    o_sa, d_sa, c_sa, _, _ = eval_cv_lr(Xa_o, Xa_d, y_tr_ids, y_tr_str, tr_ids, train_ref, fold_ids)
    record("M20p_A_Decoll_M10Bi_Prob", "M20+_PureEN", "De-collinearized M15b_c+M18b_c+M10b (prob)", o_sa, d_sa, {"C": c_sa})

    # Step A-alt (keep M16 for ablation clarity)
    Xaa_o = np.hstack([p15b_c, p16b_c, p18b_c, p10b])
    Xaa_d = np.hstack([d15b_c, d16b_c, d18b_c, d10b])
    o_saa, d_saa, c_saa, _, _ = eval_cv_lr(Xaa_o, Xaa_d, y_tr_ids, y_tr_str, tr_ids, train_ref, fold_ids)
    record("M20p_A2_WithM16_M10Bi_Prob", "M20+_PureEN", "M15b_c+M16b_c+M18b_c+M10b (prob)", o_saa, d_saa, {"C": c_saa})

    # Step B: Centered Logit Space (fixes probability-space distortion!)
    Xb_o = np.hstack([centered_log_probs(p15b_c), centered_log_probs(p18b_c), centered_log_probs(p10b)])
    Xb_d = np.hstack([centered_log_probs(d15b_c), centered_log_probs(d18b_c), centered_log_probs(d10b)])
    o_sb, d_sb, c_sb, _, _ = eval_cv_lr(Xb_o, Xb_d, y_tr_ids, y_tr_str, tr_ids, train_ref, fold_ids)
    record("M20p_B_CenteredLogits", "M20+_PureEN", "Step A + centered log-probabilities", o_sb, d_sb, {"C": c_sb})

    # Step C: Equivariant Swap-Augmentation + Post-Bi Fusion
    Xc_or = np.hstack([centered_log_probs(p15b_c_sw), centered_log_probs(p18b_c_sw), centered_log_probs(p10b_sw)])
    Xc_dr = np.hstack([centered_log_probs(d15b_c_sw), centered_log_probs(d18b_c_sw), centered_log_probs(d10b_sw)])
    o_sc, d_sc, c_sc, clf_sc, _ = eval_cv_lr(
        Xb_o, Xb_d, y_tr_ids, y_tr_str, tr_ids, train_ref, fold_ids,
        X_oof_r=Xc_or, X_dev_r=Xc_dr, sym_aug=True, post_bi=True,
    )
    record("M20p_C_EquivLogits", "M20+_PureEN", "Step B + swap-aug + post-bi fusion", o_sc, d_sc, {"C": c_sc})

    # Export Equivariant LR coefficients for symmetry heatmap!
    sc_fnames = [f"{m}_{s}" for m in ["lp_M15b", "lp_M18b", "lp_M10b"] for s in SHORT_LABELS]
    pd.DataFrame(
        [{"target_class": LABELS[ci], "feature": sc_fnames[fi], "coef": float(clf_sc.coef_[ci, fi])}
         for ci in range(4) for fi in range(len(sc_fnames))]
    ).to_csv(TABLES_DIR / "m20plus_equiv_logits_coef.csv", index=False)

    # Step D: Full Equivariant Logit-Gated Features (Pure English)
    Xd_of, d_names = build_gated_meta_features(p15f_c, p15r_c, p15b_c, p18f_c, p18r_c, p18b_c, p10b, sbert_cos=cos_oof)
    Xd_or, _ = build_gated_meta_features(p15r_c, p15f_c, p15b_c_sw, p18r_c, p18f_c, p18b_c_sw, p10b_sw, sbert_cos=cos_oof)
    Xd_df, _ = build_gated_meta_features(d15f_c, d15r_c, d15b_c, d18f_c, d18r_c, d18b_c, d10b, sbert_cos=cos_dev)
    Xd_dr, _ = build_gated_meta_features(d15r_c, d15f_c, d15b_c_sw, d18r_c, d18f_c, d18b_c_sw, d10b_sw, sbert_cos=cos_dev)

    o_sd, d_sd, c_sd, clf_sd, sd_std = eval_cv_lr(
        Xd_of, Xd_df, y_tr_ids, y_tr_str, tr_ids, train_ref, fold_ids,
        X_oof_r=Xd_or, X_dev_r=Xd_dr, sym_aug=True, post_bi=True,
    )
    record("M20p_D_EquivLogitGate_LR", "M20+_PureEN", "Step C + entropy/margin/JSD/cos (LR)", o_sd, d_sd, {"C": c_sd, "fold_std": round(sd_std, 4), "n_feat": len(d_names)})

    # Step D + M06-Bi (Extended Pure EN)
    Xe_of, e_names = build_gated_meta_features(p15f_c, p15r_c, p15b_c, p18f_c, p18r_c, p18b_c, p10b, sbert_cos=cos_oof, p06b=p06b)
    Xe_or, _ = build_gated_meta_features(p15r_c, p15f_c, p15b_c_sw, p18r_c, p18f_c, p18b_c_sw, p10b_sw, sbert_cos=cos_oof, p06b=p06b_sw)
    Xe_df, _ = build_gated_meta_features(d15f_c, d15r_c, d15b_c, d18f_c, d18r_c, d18b_c, d10b, sbert_cos=cos_dev, p06b=d06b)
    Xe_dr, _ = build_gated_meta_features(d15r_c, d15f_c, d15b_c_sw, d18r_c, d18f_c, d18b_c_sw, d10b_sw, sbert_cos=cos_dev, p06b=d06b_sw)
    o_se, d_se, c_se, _, _ = eval_cv_lr(
        Xe_of, Xe_df, y_tr_ids, y_tr_str, tr_ids, train_ref, fold_ids,
        X_oof_r=Xe_or, X_dev_r=Xe_dr, sym_aug=True, post_bi=True,
    )
    record("M20p_D_ExtM06_LR", "M20+_PureEN", "Step D + M06-Bi (LR)", o_se, d_se, {"C": c_se, "n_feat": len(e_names)})

    # Alternative Level-2 non-linear learners on Step D features
    o_mlp, d_mlp, cfg_mlp = eval_cv_mlp(Xd_of, Xd_or, Xd_df, Xd_dr, y_tr_ids, y_tr_str, tr_ids, train_ref, fold_ids)
    record("M20p_D_EquivLogitGate_MLP", "M20+_PureEN", "Step D features (3-seed MLP)", o_mlp, d_mlp, cfg_mlp)

    o_xgb, d_xgb, cfg_xgb = eval_cv_xgb_meta(Xd_of, Xd_or, Xd_df, Xd_dr, y_tr_ids, y_tr_str, tr_ids, train_ref, fold_ids)
    record("M20p_D_EquivLogitGate_XGBd2", "M20+_PureEN", "Step D features (shallow XGB d=2)", o_xgb, d_xgb, cfg_xgb)

    # ============================================================
    # PART B: CROSS-BACKBONE EXTENSION (Adding G15 XLMR & mDeBERTa Track 1)
    # ============================================================
    print("\n=== PART B: CROSS-BACKBONE EXTENSION (M15+M18+XLMR+mDeB+M10b) ===", flush=True)
    o_xb19, d_xb19, w_xb19 = nested_log_pool(
        [p15b_c, p18b_c, pxlb_c, pmdb_c, p10b],
        [d15b_c, d18b_c, dxlb_c, dmdb_c, d10b],
        y_tr_ids, fold_ids,
    )
    record("M19p_XB_LogPool", "CrossBackbone", "LogPool M15+M18+XLMR+mDeB+M10b", o_xb19, d_xb19, {"w": [round(x, 3) for x in w_xb19]})

    o_xb19t, d_xb19t, tau_xb = nested_sym_prior_tau(o_xb19, d_xb19, y_tr_ids, fold_ids)
    record("M19p_XB_LogPool_SymTau", "CrossBackbone", "XB LogPool + symmetry-tied tau", o_xb19t, d_xb19t, {"tau_eq_no": tau_xb})

    Xxb_of, xb_names = build_gated_meta_features(
        p15f_c, p15r_c, p15b_c, p18f_c, p18r_c, p18b_c, p10b, sbert_cos=cos_oof,
        extra_bi_models=[pxlb_c, pmdb_c], extra_names=["XLMR", "mDeB"],
    )
    Xxb_or, _ = build_gated_meta_features(
        p15r_c, p15f_c, p15b_c_sw, p18r_c, p18f_c, p18b_c_sw, p10b_sw, sbert_cos=cos_oof,
        extra_bi_models=[pxlb_c_sw, pmdb_c_sw], extra_names=["XLMR", "mDeB"],
    )
    Xxb_df, _ = build_gated_meta_features(
        d15f_c, d15r_c, d15b_c, d18f_c, d18r_c, d18b_c, d10b, sbert_cos=cos_dev,
        extra_bi_models=[dxlb_c, dmdb_c], extra_names=["XLMR", "mDeB"],
    )
    Xxb_dr, _ = build_gated_meta_features(
        d15r_c, d15f_c, d15b_c_sw, d18r_c, d18f_c, d18b_c_sw, d10b_sw, sbert_cos=cos_dev,
        extra_bi_models=[dxlb_c_sw, dmdb_c_sw], extra_names=["XLMR", "mDeB"],
    )
    o_xb20, d_xb20, c_xb20, _, xb_std = eval_cv_lr(
        Xxb_of, Xxb_df, y_tr_ids, y_tr_str, tr_ids, train_ref, fold_ids,
        X_oof_r=Xxb_or, X_dev_r=Xxb_dr, sym_aug=True, post_bi=True,
    )
    record("M20p_XB_EquivLogitGate_LR", "CrossBackbone", "XB Equiv Logit-Gated LR", o_xb20, d_xb20, {"C": c_xb20, "fold_std": round(xb_std, 4), "n_feat": len(xb_names)})

    Xxb6_of, xb6_names = build_gated_meta_features(
        p15f_c, p15r_c, p15b_c, p18f_c, p18r_c, p18b_c, p10b, sbert_cos=cos_oof,
        extra_bi_models=[pxlb_c, pmdb_c], extra_names=["XLMR", "mDeB"], p06b=p06b,
    )
    Xxb6_or, _ = build_gated_meta_features(
        p15r_c, p15f_c, p15b_c_sw, p18r_c, p18f_c, p18b_c_sw, p10b_sw, sbert_cos=cos_oof,
        extra_bi_models=[pxlb_c_sw, pmdb_c_sw], extra_names=["XLMR", "mDeB"], p06b=p06b_sw,
    )
    Xxb6_df, _ = build_gated_meta_features(
        d15f_c, d15r_c, d15b_c, d18f_c, d18r_c, d18b_c, d10b, sbert_cos=cos_dev,
        extra_bi_models=[dxlb_c, dmdb_c], extra_names=["XLMR", "mDeB"], p06b=d06b,
    )
    Xxb6_dr, _ = build_gated_meta_features(
        d15r_c, d15f_c, d15b_c_sw, d18r_c, d18f_c, d18b_c_sw, d10b_sw, sbert_cos=cos_dev,
        extra_bi_models=[dxlb_c_sw, dmdb_c_sw], extra_names=["XLMR", "mDeB"], p06b=d06b_sw,
    )
    o_xb20_6, d_xb20_6, c_xb20_6, _, _ = eval_cv_lr(
        Xxb6_of, Xxb6_df, y_tr_ids, y_tr_str, tr_ids, train_ref, fold_ids,
        X_oof_r=Xxb6_or, X_dev_r=Xxb6_dr, sym_aug=True, post_bi=True,
    )
    record("M20p_XB_ExtM06_LR", "CrossBackbone", "XB Equiv Logit-Gated + M06-Bi LR", o_xb20_6, d_xb20_6, {"C": c_xb20_6, "n_feat": len(xb6_names)})

    o_xb_mlp, d_xb_mlp, cfg_xb_mlp = eval_cv_mlp(Xxb_of, Xxb_or, Xxb_df, Xxb_dr, y_tr_ids, y_tr_str, tr_ids, train_ref, fold_ids)
    record("M20p_XB_EquivLogitGate_MLP", "CrossBackbone", "XB Equiv Logit-Gated 3-seed MLP", o_xb_mlp, d_xb_mlp, cfg_xb_mlp)

    # Save full table & probability cache
    df = pd.DataFrame(rows)
    df.to_csv(TABLES_DIR / "english_m19_m20_plus_ablations.csv", index=False)
    np.savez_compressed(CACHE_DIR / "en_ablations_probs.npz", **stored_probs)

    # Strictly select winners EXCLUSIVELY by nested 5-fold OOF WF1!
    pure_en_candidates = df[df["group"] == "M20+_PureEN"].sort_values(["oof_wf1", "oof_hard", "oof_ll"], ascending=[False, False, True])
    pure_en_win = pure_en_candidates.iloc[0]["experiment"]

    xb_candidates = df[df["group"] == "CrossBackbone"].sort_values(["oof_wf1", "oof_hard", "oof_ll"], ascending=[False, False, True])
    xb_win = xb_candidates.iloc[0]["experiment"]

    pure_m19_candidates = df[df["group"] == "M19+_PureEN"].sort_values(["oof_wf1", "oof_hard", "oof_ll"], ascending=[False, False, True])
    pure_m19_win = pure_m19_candidates.iloc[0]["experiment"]

    # Export official verified submission CSVs for OOF-selected winners
    s_pure = save_verified_submission(dv_ids, stored_probs[f"{pure_en_win}__dev"], en_tmpl_csv, SUB_DIR / "Track1_EN_M20Plus_PureEN_Dev.csv", en_ref_csv)
    s_xb = save_verified_submission(dv_ids, stored_probs[f"{xb_win}__dev"], en_tmpl_csv, SUB_DIR / "Track1_EN_M20Plus_CrossBackbone_Dev.csv", en_ref_csv)

    meta = {
        "oof_selected_m19plus_pure_en": pure_m19_win,
        "oof_selected_m20plus_pure_en": pure_en_win,
        "oof_selected_m20plus_cross_backbone": xb_win,
        "official_dev_scores": {
            "pure_en_winner": s_pure,
            "cross_backbone_winner": s_xb,
        },
        "temperatures_oof": {"M15": t15, "M16": t16, "M18": t18, "XLMR": txl, "mDeB": tmd},
    }
    (TABLES_DIR / "english_oof_selection.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print("\n=== STRICT OOF-SELECTED WINNERS (TRACK 1 ENGLISH) ===")
    print(f"  M19+ PureEN Winner     : {pure_m19_win}")
    print(f"  M20+ PureEN Winner     : {pure_en_win} -> Official Dev W-F1={s_pure['weighted_f1']:.6f}, Soft={s_pure['soft_cons']:.6f}, Hard={s_pure['hard_cons']:.6f}")
    print(f"  M20+ CrossBackbone Win : {xb_win} -> Official Dev W-F1={s_xb['weighted_f1']:.6f}, Soft={s_xb['soft_cons']:.6f}, Hard={s_xb['hard_cons']:.6f}")


if __name__ == "__main__":
    main()
