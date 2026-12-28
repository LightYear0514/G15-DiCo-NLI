"""Step 3: Multilingual All-4-Track M19+ & M20+ Pipeline (Fixing the M19 vs M20 Reversal).

Fixes diagnosed in G15 CP3-1:
  1. Adds a fast language-agnostic Morphological/Lexical base model (`ML-Lexical-Bi`)
     using char n-gram TF-IDF cosine, asymmetric word/char-3gram containment, length
     ratios, digit mismatch, and cached E5 cosine across all 4 tracks.
  2. Removes `class_weight="balanced"` prior distortion in Level-2 LogisticRegression
     (which previously inflated Basque Track 3 LogLoss from 0.592 -> 0.743 and dropped F1 by -1.17%).
  3. Compares three clean strategies strictly on 5-fold pair-aware OOF CV:
     - ML-M19+ (Symmetric tie-breaker pool: mDeBERTa_bi + XLMR_bi + tiny E5/Lexical tie-breaker)
     - ML-M20+ (In-dist dual/logit-gated stacking + conditional reversible post-bi fusion, NO OOD NO-swap)
     - ML-M20+-Shrinkage (Per-track convex shrinkage bridging ML-M19+ and ML-M20+, alpha_t chosen strictly on OOF)
  4. Produces TWO verified 4-track CodaBench ZIP packages:
     - All4Tracks_M20Plus_PureEN_T1_Dev.zip (Track 1 = OOF-selected Pure-EN M20+ winner)
     - All4Tracks_M20Plus_Best_Dev.zip (Track 1 = OOF-selected Cross-Backbone M20+ winner)
"""

from __future__ import annotations

import json
import re
import time
import zipfile
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, log_loss
from xgboost import XGBClassifier

from core_utils import (
    CACHE_DIR,
    LABELS,
    LABEL_TO_ID,
    ML_DIR,
    N_SPLITS,
    REV_PERM,
    SEED,
    SUB_DIR,
    TABLES_DIR,
    align_reversed,
    ensure_dirs,
    evaluate_directional,
    fuse_bidirectional,
    jsd_divergence,
    nested_temperature_scale,
    normalize_probs,
    read_ml_all_tracks,
    read_ml_refs,
    reversible_dir_jsd,
    score_files,
    smoothed_log_probs,
    uncertainty_features,
)

DIGIT_RE = re.compile(r"\d+(?:[.,]\d+)?")


def lexical_pair_features(a: str, b: str) -> List[float]:
    al, bl = a.lower().strip(), b.lower().strip()
    wa, wb = al.split(), bl.split()
    sa, sb = set(wa), set(wb)
    wi = len(sa & sb)
    wu = len(sa | sb)

    def char_ngrams(s: str, n: int = 3) -> set:
        s_pad = f" {s} "
        return {s_pad[i : i + n] for i in range(max(0, len(s_pad) - n + 1))}

    ca3, cb3 = char_ngrams(al, 3), char_ngrams(bl, 3)
    ci3, cu3 = len(ca3 & cb3), len(ca3 | cb3)

    ca2, cb2 = char_ngrams(al, 2), char_ngrams(bl, 2)
    ci2, cu2 = len(ca2 & cb2), len(ca2 | cb2)

    na, nb = set(DIGIT_RE.findall(al)), set(DIGIT_RE.findall(bl))
    la, lb = len(al), len(bl)
    nwa, nwb = len(wa), len(wb)

    return [
        float(nwa), float(nwb), float(nwa - nwb), float(abs(nwa - nwb)),
        nwa / max(1.0, float(nwb)), nwb / max(1.0, float(nwa)),
        float(la), float(lb), float(la - lb), float(abs(la - lb)),
        la / max(1.0, float(lb)), lb / max(1.0, float(la)),
        wi / max(1.0, float(wu)),
        wi / max(1.0, float(len(sa))), wi / max(1.0, float(len(sb))),
        ci3 / max(1.0, float(cu3)),
        ci3 / max(1.0, float(len(ca3))), ci3 / max(1.0, float(len(cb3))),
        ci2 / max(1.0, float(cu2)),
        ci2 / max(1.0, float(len(ca2))), ci2 / max(1.0, float(len(cb2))),
        float(al == bl and bool(al)),
        float(al in bl and bool(al)), float(bl in al and bool(bl)),
        float(len(na)), float(len(nb)), float(na != nb),
        float(len(sa - sb)), float(len(sb - sa)),
    ]


def build_ml_lexical_bi_cache(
    train_all: pd.DataFrame,
    dev_all: pd.DataFrame,
    fold_ids: np.ndarray,
    e5_cos_tr: np.ndarray,
    e5_cos_dv: np.ndarray,
) -> Dict[str, np.ndarray]:
    out_path = CACHE_DIR / "oof_ml_lexical_bi.npz"
    if out_path.exists():
        print(f"[ML-Lexical-Bi] Loading cached -> {out_path}", flush=True)
        d = np.load(out_path)
        return {k: d[k] for k in d.files}

    t0 = time.perf_counter()
    print("[ML-Lexical-Bi] Computing language-agnostic morphological/lexical features across all 4 tracks...", flush=True)

    tr_lex_f = np.array([lexical_pair_features(a, b) for a, b in zip(train_all["text1"], train_all["text2"])], dtype=np.float32)
    tr_lex_r = np.array([lexical_pair_features(b, a) for a, b in zip(train_all["text1"], train_all["text2"])], dtype=np.float32)
    dv_lex_f = np.array([lexical_pair_features(a, b) for a, b in zip(dev_all["text1"], dev_all["text2"])], dtype=np.float32)
    dv_lex_r = np.array([lexical_pair_features(b, a) for a, b in zip(dev_all["text1"], dev_all["text2"])], dtype=np.float32)

    y_tr = np.array([LABEL_TO_ID[x] for x in train_all["label"]], dtype=np.int32)
    tr_tracks = train_all["track"].to_numpy(dtype=np.int32)
    dv_tracks = dev_all["track"].to_numpy(dtype=np.int32)

    def char_cosine(tr_df: pd.DataFrame, eval_df: pd.DataFrame) -> np.ndarray:
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True, norm="l2")
        vec.fit(pd.concat([tr_df["text1"], tr_df["text2"]], ignore_index=True))
        a = vec.transform(eval_df["text1"])
        b = vec.transform(eval_df["text2"])
        return np.asarray(a.multiply(b).sum(axis=1), dtype=np.float32).reshape(-1, 1)

    oof_fwd = np.zeros((len(train_all), 4), dtype=np.float64)
    oof_rev = np.zeros((len(train_all), 4), dtype=np.float64)

    for f in range(N_SPLITS):
        tr_m, va_m = fold_ids != f, fold_ids == f
        # Fit char TF-IDF strictly inside outer training fold!
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True, norm="l2")
        vec.fit(pd.concat([train_all.loc[tr_m, "text1"], train_all.loc[tr_m, "text2"]], ignore_index=True))

        def cos_for(df_sub: pd.DataFrame) -> np.ndarray:
            a = vec.transform(df_sub["text1"])
            b = vec.transform(df_sub["text2"])
            return np.asarray(a.multiply(b).sum(axis=1), dtype=np.float32).reshape(-1, 1)

        cos_tr = cos_for(train_all.loc[tr_m])
        cos_va = cos_for(train_all.loc[va_m])

        X_tr = np.hstack([tr_lex_f[tr_m], cos_tr, e5_cos_tr[tr_m], tr_tracks[tr_m, None]])
        X_va_f = np.hstack([tr_lex_f[va_m], cos_va, e5_cos_tr[va_m], tr_tracks[va_m, None]])
        X_va_r = np.hstack([tr_lex_r[va_m], cos_va, e5_cos_tr[va_m], tr_tracks[va_m, None]])

        clf = XGBClassifier(
            objective="multi:softprob", num_class=4, eval_metric="mlogloss",
            n_estimators=250, max_depth=4, learning_rate=0.08, reg_lambda=2.0,
            subsample=0.8, colsample_bytree=0.8, tree_method="hist",
            n_jobs=8, random_state=SEED, verbosity=0,
        )
        clf.fit(X_tr, y_tr[tr_m])
        oof_fwd[va_m] = clf.predict_proba(X_va_f)
        oof_rev[va_m] = clf.predict_proba(X_va_r)

    # Full-train refit for Official Dev
    vec_full = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True, norm="l2")
    vec_full.fit(pd.concat([train_all["text1"], train_all["text2"]], ignore_index=True))
    cos_tr_all = np.asarray(vec_full.transform(train_all["text1"]).multiply(vec_full.transform(train_all["text2"])).sum(axis=1), dtype=np.float32).reshape(-1, 1)
    cos_dv_all = np.asarray(vec_full.transform(dev_all["text1"]).multiply(vec_full.transform(dev_all["text2"])).sum(axis=1), dtype=np.float32).reshape(-1, 1)

    clf_full = XGBClassifier(
        objective="multi:softprob", num_class=4, eval_metric="mlogloss",
        n_estimators=250, max_depth=4, learning_rate=0.08, reg_lambda=2.0,
        subsample=0.8, colsample_bytree=0.8, tree_method="hist",
        n_jobs=8, random_state=SEED, verbosity=0,
    )
    clf_full.fit(np.hstack([tr_lex_f, cos_tr_all, e5_cos_tr, tr_tracks[:, None]]), y_tr)
    dev_fwd = clf_full.predict_proba(np.hstack([dv_lex_f, cos_dv_all, e5_cos_dv, dv_tracks[:, None]])).astype(np.float64)
    dev_rev = clf_full.predict_proba(np.hstack([dv_lex_r, cos_dv_all, e5_cos_dv, dv_tracks[:, None]])).astype(np.float64)

    oof_bi = fuse_bidirectional(oof_fwd, oof_rev, 0.5)
    oof_bi_sw = fuse_bidirectional(oof_rev, oof_fwd, 0.5)
    dev_bi = fuse_bidirectional(dev_fwd, dev_rev, 0.5)
    dev_bi_sw = fuse_bidirectional(dev_rev, dev_fwd, 0.5)

    per_t = {t: f1_score(y_tr[tr_tracks == t], np.argmax(oof_bi[tr_tracks == t], 1), average="weighted") for t in (1, 2, 3, 4)}
    print(
        f"[ML-Lexical-Bi] Built in {time.perf_counter()-t0:.1f}s | OOF MACRO-4={np.mean(list(per_t.values())):.4f} "
        f"(T1={per_t[1]:.4f}, T2={per_t[2]:.4f}, T3={per_t[3]:.4f}, T4={per_t[4]:.4f})",
        flush=True,
    )
    data = dict(
        fold_ids=fold_ids,
        oof_fwd=oof_fwd, oof_rev=oof_rev, oof_bi=oof_bi, oof_bi_sw=oof_bi_sw,
        dev_fwd=dev_fwd, dev_rev=dev_rev, dev_bi=dev_bi, dev_bi_sw=dev_bi_sw,
        char_cos_oof=cos_tr_all.astype(np.float64), char_cos_dev=cos_dv_all.astype(np.float64),
    )
    np.savez_compressed(out_path, **data)
    return data


def eval_ml_probs(
    df: pd.DataFrame,
    refs: Dict[int, pd.DataFrame],
    probs: np.ndarray,
    official: bool = False,
    prefix: str = "tmp",
) -> Dict[str, Dict[str, float]]:
    y_all = np.array([LABEL_TO_ID[x] for x in df["label"]], dtype=np.int64)
    tracks = df["track"].to_numpy(dtype=np.int32)
    out: Dict[str, Dict[str, float]] = {}
    wf1s, softs, hards, lls = [], [], [], []
    tmp_dir = CACHE_DIR / "_tmp_ml_preds"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    for t in (1, 2, 3, 4):
        m = tracks == t
        sub_df = df.loc[m].reset_index(drop=True)
        pt = normalize_probs(probs[m])
        pred_ids = np.argmax(pt, axis=1)
        yt = y_all[m]
        ll = float(log_loss(yt, pt, labels=[0, 1, 2, 3]))
        acc = float(accuracy_score(yt, pred_ids))
        if official:
            tmpl = pd.read_csv(ML_DIR / "final_data" / "dev" / f"dico_nli_dev_track{t}_submission_template.csv", dtype=str, keep_default_na=False)
            pmap = dict(zip(sub_df["instance_id"].tolist(), [LABELS[i] for i in pred_ids]))
            out_df = tmpl[["instance_id"]].copy()
            out_df["label"] = out_df["instance_id"].map(pmap)
            p_csv = tmp_dir / f"{prefix}_t{t}.csv"
            out_df.to_csv(p_csv, index=False, lineterminator="\n")
            rep = score_files(str(ML_DIR / "final_data" / "dev" / f"dico_nli_dev_track{t}_reference.csv"), str(p_csv), write_outputs=False).to_dict()
            wf1, sf, hd = float(rep["weighted_f1"]), float(rep["soft_cons"]), float(rep["hard_cons"])
        else:
            wf1 = float(f1_score(yt, pred_ids, average="weighted", zero_division=0))
            dm = evaluate_directional(refs[t], sub_df["instance_id"].tolist(), [LABELS[i] for i in pred_ids])
            sf, hd = float(dm["soft_cons"]), float(dm["hard_cons"])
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


def build_ml_meta_features(
    mdf: np.ndarray, mdr: np.ndarray, mdb: np.ndarray,
    xlf: np.ndarray, xlr: np.ndarray, xlb: np.ndarray,
    e5b: np.ndarray, lexb: np.ndarray,
    e5_cos: np.ndarray, char_cos: np.ndarray,
) -> np.ndarray:
    mdr_al = align_reversed(mdr)
    xlr_al = align_reversed(xlr)
    return np.hstack([
        mdb, xlb, e5b, lexb,
        smoothed_log_probs(mdb, 0.02),
        smoothed_log_probs(xlb, 0.02),
        smoothed_log_probs(e5b, 0.05),
        smoothed_log_probs(lexb, 0.05),
        uncertainty_features(mdb),
        uncertainty_features(xlb),
        reversible_dir_jsd(mdf, mdr),
        reversible_dir_jsd(xlf, xlr),
        jsd_divergence(mdb, xlb),
        jsd_divergence(0.5 * (mdb + xlb), e5b),
        jsd_divergence(0.5 * (mdb + xlb), lexb),
        e5_cos,
        char_cos,
    ])


def main() -> None:
    ensure_dirs()
    train_all = read_ml_all_tracks("train")
    dev_all = read_ml_all_tracks("dev")
    train_refs = read_ml_refs("train")
    dev_refs = read_ml_refs("dev")

    y_tr = np.array([LABEL_TO_ID[x] for x in train_all["label"]], dtype=np.int64)
    tr_tracks = train_all["track"].to_numpy(dtype=np.int32)
    dv_tracks = dev_all["track"].to_numpy(dtype=np.int32)

    md = np.load(ML_DIR / "outputs" / "logits_cache" / "oof_mdeberta_v3_xnli_jsd_bi.npz")
    xl = np.load(ML_DIR / "outputs" / "logits_cache" / "oof_xlmr_large_xnli_jsd_bi.npz")
    e5 = np.load(ML_DIR / "outputs" / "logits_cache" / "oof_ml_m10_e5_xgb.npz")
    emb = np.load(ML_DIR / "outputs" / "logits_cache" / "e5_embeddings_all_tracks.npz")
    fold_ids = md["fold_ids"]
    assert np.array_equal(fold_ids, xl["fold_ids"]) and np.array_equal(fold_ids, e5["fold_ids"])

    e5_cos_tr = np.sum(emb["u_train"].astype(np.float64) * emb["v_train"].astype(np.float64), axis=1, keepdims=True)
    e5_cos_dv = np.sum(emb["u_dev"].astype(np.float64) * emb["v_dev"].astype(np.float64), axis=1, keepdims=True)

    # 1. Language-agnostic lexical base model
    lex = build_ml_lexical_bi_cache(train_all, dev_all, fold_ids, e5_cos_tr.astype(np.float32), e5_cos_dv.astype(np.float32))

    # 2. Nested temperature-scaled Transformers (zero leakage)
    md_f, md_r, md_df, md_dr, t_md, _ = nested_temperature_scale(
        md["oof_fwd_logits"], md["oof_rev_logits"], md["dev_fwd_logits"], md["dev_rev_logits"], y_tr, fold_ids
    )
    xl_f, xl_r, xl_df, xl_dr, t_xl, _ = nested_temperature_scale(
        xl["oof_fwd_logits"], xl["oof_rev_logits"], xl["dev_fwd_logits"], xl["dev_rev_logits"], y_tr, fold_ids
    )
    print(f"[Step 3] OOF Temperatures: mDeBERTa-v3-XNLI={t_md:.3f}, XLM-R-large-XNLI={t_xl:.3f}", flush=True)

    md_bi, md_bi_sw = fuse_bidirectional(md_f, md_r, 0.5), fuse_bidirectional(md_r, md_f, 0.5)
    md_db, md_db_sw = fuse_bidirectional(md_df, md_dr, 0.5), fuse_bidirectional(md_dr, md_df, 0.5)
    xl_bi, xl_bi_sw = fuse_bidirectional(xl_f, xl_r, 0.5), fuse_bidirectional(xl_r, xl_f, 0.5)
    xl_db, xl_db_sw = fuse_bidirectional(xl_df, xl_dr, 0.5), fuse_bidirectional(xl_dr, xl_df, 0.5)

    e5_oof, e5_oof_sw = e5["pertrack_oof_bi"], fuse_bidirectional(e5["pertrack_oof_rev"], e5["pertrack_oof_fwd"], 0.5)
    e5_dev, e5_dev_sw = e5["pertrack_dev_bi"], fuse_bidirectional(e5["pertrack_dev_rev"], e5["pertrack_dev_fwd"], 0.5)
    lex_oof, lex_oof_sw = lex["oof_bi"], lex["oof_bi_sw"]
    lex_dev, lex_dev_sw = lex["dev_bi"], lex["dev_bi_sw"]

    # 3. Candidate ML Strategies (STRICT zero-leakage 5-fold OOF selection)
    rows = []

    def log_ml(name: str, oof_p: np.ndarray, dev_p: np.ndarray, extra: str = ""):
        om = eval_ml_probs(train_all, train_refs, oof_p, official=False)
        dm = eval_ml_probs(dev_all, dev_refs, dev_p, official=True, prefix=name)
        r = {
            "variant": name,
            "oof_m4_wf1": om["macro4"]["weighted_f1"],
            "oof_m4_soft": om["macro4"]["soft_cons"],
            "oof_m4_hard": om["macro4"]["hard_cons"],
            "oof_m4_ll": om["macro4"]["log_loss"],
            "dev_m4_wf1": dm["macro4"]["weighted_f1"],
            "dev_m4_soft": dm["macro4"]["soft_cons"],
            "dev_m4_hard": dm["macro4"]["hard_cons"],
            "dev_m4_ll": dm["macro4"]["log_loss"],
            "notes": extra,
        }
        for t in (1, 2, 3, 4):
            r[f"oof_t{t}_wf1"] = om[f"track{t}"]["weighted_f1"]
            r[f"oof_t{t}_hard"] = om[f"track{t}"]["hard_cons"]
            r[f"dev_t{t}_wf1"] = dm[f"track{t}"]["weighted_f1"]
            r[f"dev_t{t}_soft"] = dm[f"track{t}"]["soft_cons"]
            r[f"dev_t{t}_hard"] = dm[f"track{t}"]["hard_cons"]
        rows.append(r)
        print(
            f"  {name:34s} | OOF M4={r['oof_m4_wf1']:.4f} (T2={r['oof_t2_wf1']:.4f} T3={r['oof_t3_wf1']:.4f} T4={r['oof_t4_wf1']:.4f}) Hard={r['oof_m4_hard']:.4f} LL={r['oof_m4_ll']:.4f} "
            f"| DEV M4={r['dev_m4_wf1']:.4f} (T2={r['dev_t2_wf1']:.4f} T3={r['dev_t3_wf1']:.4f} T4={r['dev_t4_wf1']:.4f}) Hard={r['dev_m4_hard']:.4f}",
            flush=True,
        )
        return om, dm

    print("\n=== MULTILINGUAL BASE & M19+ / M20+ STRATEGIES (ALL 4 TRACKS) ===", flush=True)
    # Base ML-Lexical-Bi
    log_ml("BASE_ML_Lexical_Bi", lex_oof, lex_dev)

    # Strategy 1: ML-M19-Equal (exact 0.50/0.50 tie-break baseline)
    m19_oof = 0.5 * md_bi + 0.5 * xl_bi
    m19_dev = 0.5 * md_db + 0.5 * xl_db
    log_ml("ML_M19_Equal_5FoldCal", m19_oof, m19_dev)

    # Strategy 2: ML-M19+ TieBreak Pool (symmetric tie-breaker weight w for E5_bi + Lexical_bi tuned per track on nested OOF)
    w_grid = [0.0, 0.02, 0.04, 0.06, 0.08, 0.10, 0.15]
    m19p_oof = np.zeros_like(m19_oof)
    m19p_dev = np.zeros_like(m19_dev)
    w_sel_per_track = {}
    for t in (1, 2, 3, 4):
        tm_tr = tr_tracks == t
        tm_dv = dv_tracks == t
        for f in range(N_SPLITS):
            tr_m = tm_tr & (fold_ids != f)
            va_m = tm_tr & (fold_ids == f)
            bk, bw = None, 0.0
            for w in w_grid:
                pt = (1.0 - w) * m19_oof[tr_m] + (0.5 * w) * e5_oof[tr_m] + (0.5 * w) * lex_oof[tr_m]
                wf1 = f1_score(y_tr[tr_m], np.argmax(pt, 1), average="weighted", zero_division=0)
                ll = log_loss(y_tr[tr_m], normalize_probs(pt), labels=[0, 1, 2, 3])
                key = (round(float(wf1), 6), -float(ll))
                if bk is None or key > bk:
                    bk, bw = key, w
            m19p_oof[va_m] = (1.0 - bw) * m19_oof[va_m] + (0.5 * bw) * e5_oof[va_m] + (0.5 * bw) * lex_oof[va_m]
        # Full OOF selection for Dev
        bk, bw_full = None, 0.0
        for w in w_grid:
            pt = (1.0 - w) * m19_oof[tm_tr] + (0.5 * w) * e5_oof[tm_tr] + (0.5 * w) * lex_oof[tm_tr]
            wf1 = f1_score(y_tr[tm_tr], np.argmax(pt, 1), average="weighted", zero_division=0)
            ll = log_loss(y_tr[tm_tr], normalize_probs(pt), labels=[0, 1, 2, 3])
            key = (round(float(wf1), 6), -float(ll))
            if bk is None or key > bk:
                bk, bw_full = key, w
        w_sel_per_track[t] = bw_full
        m19p_dev[tm_dv] = (1.0 - bw_full) * m19_dev[tm_dv] + (0.5 * bw_full) * e5_dev[tm_dv] + (0.5 * bw_full) * lex_dev[tm_dv]
    log_ml("ML_M19p_TieBreakPool", m19p_oof, m19p_dev, extra=f"w_per_track={w_sel_per_track}")

    # Strategy 3: ML-M20+ In-Distribution Dual/Logit-Gated Stacking (class_weight=None, NO OOD NO-swap) + post-bi
    Xf = build_ml_meta_features(md_f, md_r, md_bi, xl_f, xl_r, xl_bi, e5_oof, lex_oof, e5_cos_tr, lex["char_cos_oof"])
    Xr = build_ml_meta_features(md_r, md_f, md_bi_sw, xl_r, xl_f, xl_bi_sw, e5_oof_sw, lex_oof_sw, e5_cos_tr, lex["char_cos_oof"])
    Xdf = build_ml_meta_features(md_df, md_dr, md_db, xl_df, xl_dr, xl_db, e5_dev, lex_dev, e5_cos_dv, lex["char_cos_dev"])
    Xdr = build_ml_meta_features(md_dr, md_df, md_db_sw, xl_dr, xl_df, xl_db_sw, e5_dev_sw, lex_dev_sw, e5_cos_dv, lex["char_cos_dev"])

    # Tune Joint C strictly on OOF Macro-4 WF1 (NO class_weight='balanced'!)
    best_c_key, best_C, m20p_oof = None, 0.1, None
    for C in [0.01, 0.03, 0.05, 0.1, 0.3, 1.0]:
        cv_p = np.zeros_like(m19_oof)
        for f in range(N_SPLITS):
            tr, va = fold_ids != f, fold_ids == f
            clf = LogisticRegression(C=C, solver="lbfgs", max_iter=2000, random_state=SEED)
            clf.fit(Xf[tr], y_tr[tr])
            cv_p[va] = fuse_bidirectional(clf.predict_proba(Xf[va]), clf.predict_proba(Xr[va]), 0.5)
        om = eval_ml_probs(train_all, train_refs, cv_p, official=False)
        key = (round(om["macro4"]["weighted_f1"], 6), round(om["macro4"]["hard_cons"], 6), -om["macro4"]["log_loss"])
        if best_c_key is None or key > best_c_key:
            best_c_key, best_C, m20p_oof = key, C, cv_p

    clf_ml_full = LogisticRegression(C=best_C, solver="lbfgs", max_iter=2000, random_state=SEED)
    clf_ml_full.fit(Xf, y_tr)
    m20p_dev = fuse_bidirectional(clf_ml_full.predict_proba(Xdf), clf_ml_full.predict_proba(Xdr), 0.5)
    log_ml("ML_M20p_InDist_DualGate_PostBi", m20p_oof, m20p_dev, extra=f"C={best_C}")

    # Strategy 4: ML-M20+ Equivariant Swap-Aug (for direct comparison against In-Dist!)
    best_ce_key, best_Ce, m20e_oof = None, 0.1, None
    for C in [0.02, 0.05, 0.1, 0.3]:
        cv_p = np.zeros_like(m19_oof)
        for f in range(N_SPLITS):
            tr, va = fold_ids != f, fold_ids == f
            X_aug = np.vstack([Xf[tr], Xr[tr]])
            y_aug = np.concatenate([y_tr[tr], np.array([REV_PERM[y] for y in y_tr[tr]])])
            clf = LogisticRegression(C=C, solver="lbfgs", max_iter=2000, random_state=SEED)
            clf.fit(X_aug, y_aug)
            cv_p[va] = fuse_bidirectional(clf.predict_proba(Xf[va]), clf.predict_proba(Xr[va]), 0.5)
        om = eval_ml_probs(train_all, train_refs, cv_p, official=False)
        key = (round(om["macro4"]["weighted_f1"], 6), round(om["macro4"]["hard_cons"], 6), -om["macro4"]["log_loss"])
        if best_ce_key is None or key > best_ce_key:
            best_ce_key, best_Ce, m20e_oof = key, C, cv_p
    X_aug_full = np.vstack([Xf, Xr])
    y_aug_full = np.concatenate([y_tr, np.array([REV_PERM[y] for y in y_tr])])
    clf_mle = LogisticRegression(C=best_Ce, solver="lbfgs", max_iter=2000, random_state=SEED)
    clf_mle.fit(X_aug_full, y_aug_full)
    m20e_dev = fuse_bidirectional(clf_mle.predict_proba(Xdf), clf_mle.predict_proba(Xdr), 0.5)
    log_ml("ML_M20p_EquivSwapAug_PostBi", m20e_oof, m20e_dev, extra=f"C={best_Ce}")

    # Strategy 5: Shrinkage Stacking (Bridging ML-M19+ and ML-M20+ per track strictly on nested OOF!)
    # Use whichever M20+ meta-learner has higher OOF Macro-4 WF1
    meta_choice = "InDist" if eval_ml_probs(train_all, train_refs, m20p_oof)["macro4"]["weighted_f1"] >= eval_ml_probs(train_all, train_refs, m20e_oof)["macro4"]["weighted_f1"] else "EquivSwapAug"
    meta_oof = m20p_oof if meta_choice == "InDist" else m20e_oof
    meta_dev = m20p_dev if meta_choice == "InDist" else m20e_dev

    # Pick stronger prior strictly on OOF Macro-4 WF1
    prior_choice = "M19p" if eval_ml_probs(train_all, train_refs, m19p_oof)["macro4"]["weighted_f1"] >= eval_ml_probs(train_all, train_refs, m19_oof)["macro4"]["weighted_f1"] else "M19_Equal"
    prior_oof = m19p_oof if prior_choice == "M19p" else m19_oof
    prior_dev = m19p_dev if prior_choice == "M19p" else m19_dev

    alpha_grid = [0.0, 0.15, 0.30, 0.50, 0.70, 0.85, 1.0]
    shr_oof = np.zeros_like(m19_oof)
    shr_dev = np.zeros_like(m19_dev)
    alphas_per_track = {}
    for t in (1, 2, 3, 4):
        tm_tr, tm_dv = tr_tracks == t, dv_tracks == t
        for f in range(N_SPLITS):
            tr_m, va_m = tm_tr & (fold_ids != f), tm_tr & (fold_ids == f)
            bk, ba = None, 0.0
            for a in alpha_grid:
                pt = (1.0 - a) * prior_oof[tr_m] + a * meta_oof[tr_m]
                wf1 = f1_score(y_tr[tr_m], np.argmax(pt, 1), average="weighted", zero_division=0)
                ll = log_loss(y_tr[tr_m], normalize_probs(pt), labels=[0, 1, 2, 3])
                # Slight tie-break favoring higher alpha only if WF1 ties or improves
                key = (round(float(wf1), 6), -float(ll))
                if bk is None or key > bk:
                    bk, ba = key, a
            shr_oof[va_m] = (1.0 - ba) * prior_oof[va_m] + ba * meta_oof[va_m]
        bk, ba_full = None, 0.0
        for a in alpha_grid:
            pt = (1.0 - a) * prior_oof[tm_tr] + a * meta_oof[tm_tr]
            wf1 = f1_score(y_tr[tm_tr], np.argmax(pt, 1), average="weighted", zero_division=0)
            ll = log_loss(y_tr[tm_tr], normalize_probs(pt), labels=[0, 1, 2, 3])
            key = (round(float(wf1), 6), -float(ll))
            if bk is None or key > bk:
                bk, ba_full = key, a
        alphas_per_track[t] = ba_full
        shr_dev[tm_dv] = (1.0 - ba_full) * prior_dev[tm_dv] + ba_full * meta_dev[tm_dv]

    log_ml(
        "ML_M20p_ShrinkageStacking", shr_oof, shr_dev,
        extra=f"prior={prior_choice},meta={meta_choice},alpha={alphas_per_track}",
    )

    # Also test Shrinkage maximizing (WF1 + 0.25 * HardCons) on OOF for joint metric robustness
    shr_jc_oof = np.zeros_like(m19_oof)
    shr_jc_dev = np.zeros_like(m19_dev)
    alphas_jc = {}
    for t in (1, 2, 3, 4):
        tm_tr, tm_dv = tr_tracks == t, dv_tracks == t
        sub_tr_all = train_all.loc[tm_tr].reset_index(drop=True)
        for f in range(N_SPLITS):
            tr_m, va_m = tm_tr & (fold_ids != f), tm_tr & (fold_ids == f)
            sub_tr = train_all.loc[tr_m].reset_index(drop=True)
            bk, ba = None, 0.0
            for a in alpha_grid:
                pt = (1.0 - a) * prior_oof[tr_m] + a * meta_oof[tr_m]
                pids = np.argmax(pt, 1)
                wf1 = float(f1_score(y_tr[tr_m], pids, average="weighted", zero_division=0))
                hc = float(evaluate_directional(train_refs[t], sub_tr["instance_id"].tolist(), [LABELS[i] for i in pids])["hard_cons"])
                obj = wf1 + 0.25 * hc
                if bk is None or obj > bk:
                    bk, ba = obj, a
            shr_jc_oof[va_m] = (1.0 - ba) * prior_oof[va_m] + ba * meta_oof[va_m]
        bk, ba_full = None, 0.0
        for a in alpha_grid:
            pt = (1.0 - a) * prior_oof[tm_tr] + a * meta_oof[tm_tr]
            pids = np.argmax(pt, 1)
            wf1 = float(f1_score(y_tr[tm_tr], pids, average="weighted", zero_division=0))
            hc = float(evaluate_directional(train_refs[t], sub_tr_all["instance_id"].tolist(), [LABELS[i] for i in pids])["hard_cons"])
            obj = wf1 + 0.25 * hc
            if bk is None or obj > bk:
                bk, ba_full = obj, a
        alphas_jc[t] = ba_full
        shr_jc_dev[tm_dv] = (1.0 - ba_full) * prior_dev[tm_dv] + ba_full * meta_dev[tm_dv]

    log_ml(
        "ML_M20p_Shrinkage_JointWF1Hard", shr_jc_oof, shr_jc_dev,
        extra=f"prior={prior_choice},meta={meta_choice},alpha={alphas_jc}",
    )

    # Save ML table & cache
    df_ml = pd.DataFrame(rows)
    df_ml.to_csv(TABLES_DIR / "multilingual_m19_m20_plus_summary.csv", index=False)

    # Pick final Tracks 2-4 strategy STRICTLY by OOF Macro-4 WF1 (tie-break: HardCons, lower LL)
    cand_df = df_ml[df_ml["variant"] != "BASE_ML_Lexical_Bi"].sort_values(
        ["oof_m4_wf1", "oof_m4_hard", "oof_m4_ll"], ascending=[False, False, True]
    )
    ml_winner_name = cand_df.iloc[0]["variant"]
    prob_map = {
        "ML_M19_Equal_5FoldCal": m19_dev,
        "ML_M19p_TieBreakPool": m19p_dev,
        "ML_M20p_InDist_DualGate_PostBi": m20p_dev,
        "ML_M20p_EquivSwapAug_PostBi": m20e_dev,
        "ML_M20p_ShrinkageStacking": shr_dev,
        "ML_M20p_Shrinkage_JointWF1Hard": shr_jc_dev,
    }
    win_ml_dev = prob_map[ml_winner_name]

    # Also build balanced Shrinkage-50/50 package for ablation reporting
    np.savez_compressed(
        CACHE_DIR / "ml_strategies_dev_probs.npz",
        m19_dev=m19_dev, m19p_dev=m19p_dev, m20p_dev=m20p_dev,
        m20e_dev=m20e_dev, shr_dev=shr_dev, shr_jc_dev=shr_jc_dev,
        win_ml_dev=win_ml_dev,
    )

    # Package TWO verified 4-track CodaBench ZIPs combining Track 1 winners from Step 2 with Tracks 2-4 winner!
    en_sel = json.loads((TABLES_DIR / "english_oof_selection.json").read_text(encoding="utf-8"))
    t1_pure_csv = SUB_DIR / "Track1_EN_M20Plus_PureEN_Dev.csv"
    t1_xb_csv = SUB_DIR / "Track1_EN_M20Plus_CrossBackbone_Dev.csv"

    def package_4track_zip(zip_name: str, t1_csv: Path, tracks234_probs: np.ndarray) -> Dict:
        zip_path = SUB_DIR / zip_name
        scores = {}
        wf1s, softs, hards = [], [], []
        tmp_dir = CACHE_DIR / "_tmp_zip_verify"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
            for t in (1, 2, 3, 4):
                tmpl = pd.read_csv(ML_DIR / "final_data" / "dev" / f"dico_nli_dev_track{t}_submission_template.csv", dtype=str, keep_default_na=False)
                if t == 1:
                    df_t = pd.read_csv(t1_csv, dtype=str, keep_default_na=False)
                else:
                    m = dv_tracks == t
                    sub_df = dev_all.loc[m].reset_index(drop=True)
                    preds_t = [LABELS[int(i)] for i in np.argmax(normalize_probs(tracks234_probs[m]), axis=1)]
                    pmap = dict(zip(sub_df["instance_id"].tolist(), preds_t))
                    df_t = tmpl[["instance_id"]].copy()
                    df_t["label"] = df_t["instance_id"].map(pmap)

                assert list(df_t.columns) == ["instance_id", "label"]
                assert df_t["instance_id"].tolist() == tmpl["instance_id"].tolist()
                assert not df_t["instance_id"].duplicated().any()
                assert set(df_t["label"]).issubset(set(LABELS))

                csv_bytes = df_t.to_csv(index=False, lineterminator="\n").encode("utf-8")
                zf.writestr(f"track{t}_predictions.csv", csv_bytes)
                p_ver = tmp_dir / f"{zip_name}_t{t}.csv"
                p_ver.write_bytes(csv_bytes)
                rep = score_files(str(ML_DIR / "final_data" / "dev" / f"dico_nli_dev_track{t}_reference.csv"), str(p_ver), write_outputs=False).to_dict()
                scores[f"track{t}"] = {k: float(v) for k, v in rep.items() if isinstance(v, (int, float, np.floating))}
                wf1s.append(scores[f"track{t}"]["weighted_f1"])
                softs.append(scores[f"track{t}"]["soft_cons"])
                hards.append(scores[f"track{t}"]["hard_cons"])
        scores["macro4"] = {
            "weighted_f1": float(np.mean(wf1s)),
            "soft_cons": float(np.mean(softs)),
            "hard_cons": float(np.mean(hards)),
        }
        with zipfile.ZipFile(zip_path, mode="r") as zf:
            assert zf.namelist() == [f"track{t}_predictions.csv" for t in (1, 2, 3, 4)]
        return scores

    pkg_pure = package_4track_zip("All4Tracks_M20Plus_PureEN_T1_Dev.zip", t1_pure_csv, win_ml_dev)
    pkg_best = package_4track_zip("All4Tracks_M20Plus_Best_Dev.zip", t1_xb_csv, win_ml_dev)
    # Also package Shrinkage_JointWF1Hard as alternative robust option
    pkg_shr_jc = package_4track_zip("All4Tracks_M20Plus_JointWF1Hard_Dev.zip", t1_xb_csv, shr_jc_dev)

    summary = {
        "oof_selected_ml_tracks234_winner": ml_winner_name,
        "m19p_tiebreak_w_per_track": {str(k): v for k, v in w_sel_per_track.items()},
        "shrinkage_prior": prior_choice,
        "shrinkage_meta": meta_choice,
        "shrinkage_alphas_wf1": {str(k): v for k, v in alphas_per_track.items()},
        "shrinkage_alphas_joint": {str(k): v for k, v in alphas_jc.items()},
        "english_winners": en_sel,
        "packages": {
            "All4Tracks_M20Plus_PureEN_T1_Dev": pkg_pure,
            "All4Tracks_M20Plus_Best_Dev": pkg_best,
            "All4Tracks_M20Plus_JointWF1Hard_Dev": pkg_shr_jc,
        },
    }
    (TABLES_DIR / "multilingual_packages_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== FINAL VERIFIED 4-TRACK PACKAGES (OFFICIAL SCORER) ===")
    print(f"  OOF-Selected Tracks 2-4 Strategy: {ml_winner_name}")
    for pkg_name, sc in summary["packages"].items():
        print(
            f"  {pkg_name:36s} | ALL-4={sc['macro4']['weighted_f1']:.4f} "
            f"(EN={sc['track1']['weighted_f1']:.4f}, ES={sc['track2']['weighted_f1']:.4f}, EU={sc['track3']['weighted_f1']:.4f}, MX={sc['track4']['weighted_f1']:.4f}) "
            f"| Soft={sc['macro4']['soft_cons']:.4f} | Hard={sc['macro4']['hard_cons']:.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
