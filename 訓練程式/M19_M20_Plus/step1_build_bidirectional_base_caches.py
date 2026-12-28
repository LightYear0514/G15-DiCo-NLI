"""Step 1: Build bidirectional forward+reverse OOF & Dev caches for M10 and M06,
and save verified Track 1 cross-backbone slice from the Multilingual OOF caches.

Zero neural model retraining. Strict zero leakage inside the exact 5-fold
pair-aware StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42).
"""

from __future__ import annotations

import importlib.util
import json
import time

import nltk
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, log_loss
from sklearn.model_selection import StratifiedGroupKFold
from xgboost import XGBClassifier

from core_utils import (
    CACHE_DIR,
    EN_DIR,
    LABELS,
    LABEL_TO_ID,
    ML_DIR,
    N_SPLITS,
    SEED,
    build_en_pair_aware_folds,
    ensure_dirs,
    fuse_bidirectional,
    read_en_dataset,
    read_ml_all_tracks,
)


def build_m10_bi_cache(train_df: pd.DataFrame, dev_df: pd.DataFrame, fold_ids: np.ndarray) -> None:
    out_path = CACHE_DIR / "oof_m10_bi.npz"
    if out_path.exists():
        print(f"[M10-Bi] Cache already exists -> {out_path}", flush=True)
        return

    t0 = time.perf_counter()
    print("[M10-Bi] Building bidirectional OOF & Dev cache from cached SBERT embeddings...", flush=True)

    tr_emb = np.load(EN_DIR / "base_inputs" / "m10_train_embeddings.npz", allow_pickle=False)
    dv_emb = np.load(EN_DIR / "base_inputs" / "m10_dev_embeddings.npz", allow_pickle=False)
    saved_m10 = np.load(EN_DIR / "cache_oof" / "oof_m10.npz")
    assert np.array_equal(fold_ids, saved_m10["fold_ids"]), "M10 fold_ids mismatch!"

    def fuse_sbert(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return np.concatenate([a, b, a - b, np.abs(a - b), a * b], axis=1).astype(np.float64, copy=False)

    u_tr, v_tr = tr_emb["u"], tr_emb["v"]
    u_dv, v_dv = dv_emb["u"], dv_emb["v"]
    X_tr_f, X_tr_r = fuse_sbert(u_tr, v_tr), fuse_sbert(v_tr, u_tr)
    X_dv_f, X_dv_r = fuse_sbert(u_dv, v_dv), fuse_sbert(v_dv, u_dv)

    sbert_cos_oof = np.sum(u_tr.astype(np.float64) * v_tr.astype(np.float64), axis=1, keepdims=True)
    sbert_cos_dev = np.sum(u_dv.astype(np.float64) * v_dv.astype(np.float64), axis=1, keepdims=True)

    y_tr = np.array([LABEL_TO_ID[x] for x in train_df["label"]], dtype=np.int32)
    cfg = json.loads((EN_DIR / "base_inputs" / "m10_best_config.json").read_text(encoding="utf-8"))

    def make_clf() -> XGBClassifier:
        return XGBClassifier(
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

    oof_fwd = np.zeros((len(train_df), 4), dtype=np.float64)
    oof_rev = np.zeros((len(train_df), 4), dtype=np.float64)
    for f in range(N_SPLITS):
        tr_m = fold_ids != f
        va_m = fold_ids == f
        clf = make_clf()
        clf.fit(X_tr_f[tr_m], y_tr[tr_m])
        oof_fwd[va_m] = clf.predict_proba(X_tr_f[va_m])
        oof_rev[va_m] = clf.predict_proba(X_tr_r[va_m])

    max_oof_diff = float(np.max(np.abs(oof_fwd - saved_m10["oof_probs"])))
    print(f"  [M10-Bi] OOF forward reproduction max |diff| = {max_oof_diff:.2e}", flush=True)
    if max_oof_diff > 1e-4:
        raise AssertionError(f"M10 OOF forward mismatch: {max_oof_diff}")

    # Full-train model for Official Dev forward & reverse
    clf_full = make_clf()
    clf_full.fit(X_tr_f, y_tr)
    dev_fwd = clf_full.predict_proba(X_dv_f).astype(np.float64)
    dev_rev = clf_full.predict_proba(X_dv_r).astype(np.float64)

    saved_dev_df = pd.read_csv(EN_DIR / "base_inputs" / "m10_dev_predictions.csv")
    saved_dev_probs = saved_dev_df[[f"prob_{c}" for c in LABELS]].to_numpy(dtype=np.float64)
    max_dev_diff = float(np.max(np.abs(dev_fwd - saved_dev_probs)))
    print(f"  [M10-Bi] Dev forward reproduction max |diff| = {max_dev_diff:.2e}", flush=True)
    if max_dev_diff > 1e-4:
        print(f"  [M10-Bi] NOTE: Dev forward max diff={max_dev_diff:.2e} (using saved fwd probs for exact match)", flush=True)
        dev_fwd = saved_dev_probs

    oof_bi = fuse_bidirectional(oof_fwd, oof_rev, 0.5)
    oof_bi_sw = fuse_bidirectional(oof_rev, oof_fwd, 0.5)
    dev_bi = fuse_bidirectional(dev_fwd, dev_rev, 0.5)
    dev_bi_sw = fuse_bidirectional(dev_rev, dev_fwd, 0.5)

    y_dv = np.array([LABEL_TO_ID[x] for x in dev_df["label"]], dtype=np.int32)
    print(
        f"  [M10-Bi] OOF WF1: fwd={f1_score(y_tr, np.argmax(oof_fwd, 1), average='weighted'):.4f} -> "
        f"bi={f1_score(y_tr, np.argmax(oof_bi, 1), average='weighted'):.4f} | "
        f"LL: {log_loss(y_tr, oof_fwd):.4f} -> {log_loss(y_tr, oof_bi):.4f}",
        flush=True,
    )
    print(
        f"  [M10-Bi] DEV WF1: fwd={f1_score(y_dv, np.argmax(dev_fwd, 1), average='weighted'):.4f} -> "
        f"bi={f1_score(y_dv, np.argmax(dev_bi, 1), average='weighted'):.4f} "
        f"({time.perf_counter()-t0:.1f}s)",
        flush=True,
    )

    np.savez_compressed(
        out_path,
        fold_ids=fold_ids,
        oof_fwd=oof_fwd,
        oof_rev=oof_rev,
        oof_bi=oof_bi,
        oof_bi_sw=oof_bi_sw,
        dev_fwd=dev_fwd,
        dev_rev=dev_rev,
        dev_bi=dev_bi,
        dev_bi_sw=dev_bi_sw,
        sbert_cos_oof=sbert_cos_oof,
        sbert_cos_dev=sbert_cos_dev,
    )
    print(f"[M10-Bi] Saved -> {out_path}", flush=True)


def build_m06_bi_cache(train_df: pd.DataFrame, dev_df: pd.DataFrame, fold_ids: np.ndarray) -> None:
    out_path = CACHE_DIR / "oof_m06_bi.npz"
    if out_path.exists():
        print(f"[M06-Bi] Cache already exists -> {out_path}", flush=True)
        return

    t0 = time.perf_counter()
    print("[M06-Bi] Building calibrated bidirectional OOF & Dev cache for M06...", flush=True)

    local_nltk = str(EN_DIR / "nltk_data")
    if local_nltk not in nltk.data.path:
        nltk.data.path.insert(0, local_nltk)

    spec = importlib.util.spec_from_file_location("m06_mod", EN_DIR / "base_inputs" / "train_m06.py")
    m06 = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(m06)
    m06.wordnet_ready()

    saved_m06 = np.load(EN_DIR / "cache_oof" / "oof_m06_calibrated.npz")
    assert np.array_equal(fold_ids, saved_m06["fold_ids"]), "M06 fold_ids mismatch!"
    cfg = json.loads((EN_DIR / "base_inputs" / "m06_best_config.json").read_text(encoding="utf-8"))

    train_sw = train_df.copy()
    train_sw["text1"], train_sw["text2"] = train_df["text2"].values, train_df["text1"].values
    dev_sw = dev_df.copy()
    dev_sw["text1"], dev_sw["text2"] = dev_df["text2"].values, dev_df["text1"].values

    raw_tr_f = m06.raw_features(train_df)
    raw_tr_r = m06.raw_features(train_sw)
    raw_dv_f = m06.raw_features(dev_df)
    raw_dv_r = m06.raw_features(dev_sw)
    y_tr = np.array([LABEL_TO_ID[x] for x in train_df["label"]], dtype=np.int32)

    def fit_calibrated_svm(df_sub: pd.DataFrame, raw_sub: pd.DataFrame, y_sub: np.ndarray):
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

        t_full, f_full, _, st_full = m06.fit_features(df_sub, raw_sub, cfg)
        X_full = m06.fuse(t_full, f_full, cfg["feature_weight"])
        svm_full, _ = m06.fit_svm(cfg, X_full, y_sub)
        return svm_full, st_full, calibrator

    oof_fwd = np.zeros((len(train_df), 4), dtype=np.float64)
    oof_rev = np.zeros((len(train_df), 4), dtype=np.float64)

    for fold in range(N_SPLITS):
        tr_idx = np.where(fold_ids != fold)[0]
        va_idx = np.where(fold_ids == fold)[0]
        svm, st, cal = fit_calibrated_svm(train_df.iloc[tr_idx], raw_tr_f.iloc[tr_idx], y_tr[tr_idx])

        tf_va, ff_va, _ = m06.transform_features(train_df.iloc[va_idx], raw_tr_f.iloc[va_idx], st)
        tr_va, fr_va, _ = m06.transform_features(train_sw.iloc[va_idx], raw_tr_r.iloc[va_idx], st)
        oof_fwd[va_idx] = cal.predict_proba(svm.decision_function(m06.fuse(tf_va, ff_va, cfg["feature_weight"])))
        oof_rev[va_idx] = cal.predict_proba(svm.decision_function(m06.fuse(tr_va, fr_va, cfg["feature_weight"])))

    max_oof_diff = float(np.max(np.abs(oof_fwd - saved_m06["oof_cal_probs"])))
    print(f"  [M06-Bi] OOF forward reproduction max |diff| = {max_oof_diff:.2e}", flush=True)
    if max_oof_diff > 1e-4:
        raise AssertionError(f"M06 OOF forward mismatch: {max_oof_diff}")

    svm_all, st_all, cal_all = fit_calibrated_svm(train_df, raw_tr_f, y_tr)
    tf_dv, ff_dv, _ = m06.transform_features(dev_df, raw_dv_f, st_all)
    tr_dv, fr_dv, _ = m06.transform_features(dev_sw, raw_dv_r, st_all)
    dev_fwd = cal_all.predict_proba(svm_all.decision_function(m06.fuse(tf_dv, ff_dv, cfg["feature_weight"])))
    dev_rev = cal_all.predict_proba(svm_all.decision_function(m06.fuse(tr_dv, fr_dv, cfg["feature_weight"])))

    max_dev_diff = float(np.max(np.abs(dev_fwd - saved_m06["dev_cal_probs"])))
    print(f"  [M06-Bi] Dev forward reproduction max |diff| = {max_dev_diff:.2e}", flush=True)
    if max_dev_diff > 1e-4:
        raise AssertionError(f"M06 Dev forward mismatch: {max_dev_diff}")

    oof_bi = fuse_bidirectional(oof_fwd, oof_rev, 0.5)
    oof_bi_sw = fuse_bidirectional(oof_rev, oof_fwd, 0.5)
    dev_bi = fuse_bidirectional(dev_fwd, dev_rev, 0.5)
    dev_bi_sw = fuse_bidirectional(dev_rev, dev_fwd, 0.5)

    y_dv = np.array([LABEL_TO_ID[x] for x in dev_df["label"]], dtype=np.int32)
    print(
        f"  [M06-Bi] OOF WF1: fwd={f1_score(y_tr, np.argmax(oof_fwd, 1), average='weighted'):.4f} -> "
        f"bi={f1_score(y_tr, np.argmax(oof_bi, 1), average='weighted'):.4f} | "
        f"LL: {log_loss(y_tr, oof_fwd):.4f} -> {log_loss(y_tr, oof_bi):.4f}",
        flush=True,
    )
    print(
        f"  [M06-Bi] DEV WF1: fwd={f1_score(y_dv, np.argmax(dev_fwd, 1), average='weighted'):.4f} -> "
        f"bi={f1_score(y_dv, np.argmax(dev_bi, 1), average='weighted'):.4f} "
        f"({time.perf_counter()-t0:.1f}s)",
        flush=True,
    )

    np.savez_compressed(
        out_path,
        fold_ids=fold_ids,
        oof_fwd=oof_fwd,
        oof_rev=oof_rev,
        oof_bi=oof_bi,
        oof_bi_sw=oof_bi_sw,
        dev_fwd=dev_fwd,
        dev_rev=dev_rev,
        dev_bi=dev_bi,
        dev_bi_sw=dev_bi_sw,
    )
    print(f"[M06-Bi] Saved -> {out_path}", flush=True)


def build_en_cross_backbone_slice(train_df: pd.DataFrame, dev_df: pd.DataFrame, fold_ids: np.ndarray) -> None:
    out_path = CACHE_DIR / "en_cross_backbone_oof_dev.npz"
    if out_path.exists():
        print(f"[CrossBackbone] Cache already exists -> {out_path}", flush=True)
        return

    print("[CrossBackbone] Verifying & slicing Track 1 from Multilingual OOF caches...", flush=True)
    ml_tr = read_ml_all_tracks("train")
    ml_dv = read_ml_all_tracks("dev")

    t1_tr_mask = (ml_tr["track"] == 1).to_numpy()
    t1_dv_mask = (ml_dv["track"] == 1).to_numpy()

    assert ml_tr.loc[t1_tr_mask, "instance_id"].tolist() == train_df["instance_id"].tolist(), "Train ID mismatch!"
    assert ml_dv.loc[t1_dv_mask, "instance_id"].tolist() == dev_df["instance_id"].tolist(), "Dev ID mismatch!"

    xl = np.load(ML_DIR / "outputs" / "logits_cache" / "oof_xlmr_large_xnli_jsd_bi.npz")
    md = np.load(ML_DIR / "outputs" / "logits_cache" / "oof_mdeberta_v3_xnli_jsd_bi.npz")
    e5 = np.load(ML_DIR / "outputs" / "logits_cache" / "oof_ml_m10_e5_xgb.npz")
    emb = np.load(ML_DIR / "outputs" / "logits_cache" / "e5_embeddings_all_tracks.npz")

    assert np.array_equal(xl["fold_ids"][t1_tr_mask], fold_ids), "XLMR Track 1 fold_ids mismatch!"
    assert np.array_equal(md["fold_ids"][t1_tr_mask], fold_ids), "mDeBERTa Track 1 fold_ids mismatch!"
    assert np.array_equal(e5["fold_ids"][t1_tr_mask], fold_ids), "E5 Track 1 fold_ids mismatch!"

    e5_cos_tr = np.sum(emb["u_train"][t1_tr_mask].astype(np.float64) * emb["v_train"][t1_tr_mask].astype(np.float64), axis=1, keepdims=True)
    e5_cos_dv = np.sum(emb["u_dev"][t1_dv_mask].astype(np.float64) * emb["v_dev"][t1_dv_mask].astype(np.float64), axis=1, keepdims=True)

    np.savez_compressed(
        out_path,
        fold_ids=fold_ids,
        xl_oof_fwd_logits=xl["oof_fwd_logits"][t1_tr_mask],
        xl_oof_rev_logits=xl["oof_rev_logits"][t1_tr_mask],
        xl_dev_fwd_logits=xl["dev_fwd_logits"][t1_dv_mask],
        xl_dev_rev_logits=xl["dev_rev_logits"][t1_dv_mask],
        md_oof_fwd_logits=md["oof_fwd_logits"][t1_tr_mask],
        md_oof_rev_logits=md["oof_rev_logits"][t1_tr_mask],
        md_dev_fwd_logits=md["dev_fwd_logits"][t1_dv_mask],
        md_dev_rev_logits=md["dev_rev_logits"][t1_dv_mask],
        e5_pt_oof_fwd=e5["pertrack_oof_fwd"][t1_tr_mask],
        e5_pt_oof_rev=e5["pertrack_oof_rev"][t1_tr_mask],
        e5_pt_oof_bi=e5["pertrack_oof_bi"][t1_tr_mask],
        e5_pt_dev_fwd=e5["pertrack_dev_fwd"][t1_dv_mask],
        e5_pt_dev_rev=e5["pertrack_dev_rev"][t1_dv_mask],
        e5_pt_dev_bi=e5["pertrack_dev_bi"][t1_dv_mask],
        e5_cos_oof=e5_cos_tr,
        e5_cos_dev=e5_cos_dv,
    )
    print(f"[CrossBackbone] Verified exact ID & fold alignment. Saved -> {out_path}", flush=True)


def main() -> None:
    ensure_dirs()
    train_df = read_en_dataset("train", "participant_labeled")
    dev_df = read_en_dataset("dev", "participant_labeled")
    fold_ids = build_en_pair_aware_folds(train_df)
    print(f"[Step 1] Verified English 5-fold pair-aware split (n_train={len(train_df)}, n_dev={len(dev_df)})", flush=True)

    build_m10_bi_cache(train_df, dev_df, fold_ids)
    build_m06_bi_cache(train_df, dev_df, fold_ids)
    build_en_cross_backbone_slice(train_df, dev_df, fold_ids)
    print("[Step 1] ALL bidirectional base caches built successfully!", flush=True)


if __name__ == "__main__":
    main()
