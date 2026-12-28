"""
M19 — Weighted Soft Voting (Phase 1: Fixed-Weight & Forward/Bidirectional Ablations)
DiCo-NLI English Track 1 (Official Dev = 660 rows, 277 reversible pairs).

Strict zero-leakage policy:
- Phase 1 evaluates ONLY pre-specified fixed weights (single-model baselines, equal weights,
  and M15-heavy starting preset 0.50/0.25/0.25) plus Forward-only vs Bidirectional ablations.
- No grid search or parameter tuning is performed on Official Dev labels.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
)

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
INPUT_DIR = ROOT / "inputs"
OUT_DIR = ROOT / "outputs"
TABLES_DIR = OUT_DIR / "tables"
FIGURES_DIR = OUT_DIR / "figures"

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

BG_COLOR = "#F8F5EE"
DPI = 220


def ensure_dirs() -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def extract_probs(df: pd.DataFrame, prefix: str = "prob_") -> np.ndarray:
    cols = [f"{prefix}{lbl}" for lbl in LABELS]
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing probability columns: {missing}")
    probs = df[cols].to_numpy(dtype=np.float64)
    if probs.ndim != 2 or probs.shape[1] != len(LABELS):
        raise ValueError(f"Unexpected probability shape: {probs.shape}")
    if not np.isfinite(probs).all() or (probs < 0).any():
        raise ValueError("Probabilities contain non-finite or negative values")
    if not np.allclose(probs.sum(axis=1), 1.0, atol=1e-5):
        raise ValueError("Probability rows do not sum to 1")
    return probs


def load_inputs() -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, pd.DataFrame]]:
    ref = pd.read_csv(DATA_DIR / "dico_nli_dev_track1_reference.csv")
    tmpl = pd.read_csv(DATA_DIR / "dico_nli_dev_track1_submission_template.csv")
    dfs = {
        "m15": pd.read_csv(INPUT_DIR / "m15_dev_predictions.csv"),
        "m16": pd.read_csv(INPUT_DIR / "m16_dev_predictions.csv"),
        "m18": pd.read_csv(INPUT_DIR / "m18_dev_predictions.csv"),
    }
    base_ids = dfs["m15"]["instance_id"].tolist()
    base_labels = dfs["m15"]["label"].tolist()
    for name, df in dfs.items():
        if df["instance_id"].tolist() != base_ids:
            raise ValueError(f"instance_id mismatch in {name}")
        if df["label"].tolist() != base_labels:
            raise ValueError(f"gold label mismatch in {name}")
    if ref["instance_id"].tolist() != base_ids:
        # Align reference check by instance_id index if order differs
        ref_aligned = ref.set_index("instance_id").loc[base_ids].reset_index()
        if ref_aligned["label"].tolist() != base_labels:
            raise ValueError("Reference gold labels do not match dev_predictions")
    else:
        if ref["label"].tolist() != base_labels:
            raise ValueError("Reference gold labels do not match dev_predictions")
    if set(tmpl["instance_id"].tolist()) != set(base_ids):
        raise ValueError("Submission template instance_id set mismatch")
    return ref, tmpl, dfs


def compute_brier_score(y_true: List[str], probs: np.ndarray) -> float:
    y_idx = np.array([LABEL_TO_ID[lbl] for lbl in y_true], dtype=np.int64)
    one_hot = np.zeros_like(probs, dtype=np.float64)
    one_hot[np.arange(len(y_idx)), y_idx] = 1.0
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))


def compute_ece(y_true: List[str], probs: np.ndarray, n_bins: int = 15) -> float:
    y_idx = np.array([LABEL_TO_ID[lbl] for lbl in y_true], dtype=np.int64)
    pred_idx = np.argmax(probs, axis=1)
    confidences = np.max(probs, axis=1)
    accuracies = (pred_idx == y_idx).astype(np.float64)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_idx)
    for b in range(n_bins):
        lo, hi = bin_edges[b], bin_edges[b + 1]
        if b == 0:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences > lo) & (confidences <= hi)
        count = int(mask.sum())
        if count > 0:
            ece += (count / n) * abs(float(accuracies[mask].mean()) - float(confidences[mask].mean()))
    return float(ece)


def evaluate_directional(
    reference: pd.DataFrame, ids: List[str], preds: List[str]
) -> Tuple[Dict[str, float | int], pd.DataFrame]:
    """Exact match to train_m18.py directional() scoring logic."""
    if len(ids) != len(preds) or len(set(ids)) != len(ids):
        raise ValueError("Invalid instance_id length or duplicates")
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
        pair_key = frozenset((i, j))
        if pair_key in seen:
            continue
        seen.add(pair_key)
        a, b = pred_map[i], pred_map[j]
        soft = int(a in REV and REV[a] == b)
        hard = int(a == row.label and b == gold.loc[j, "label"])
        rows.append(
            {
                "instance_id": i,
                "reverse_pair_id": j,
                "gold": row.label,
                "prediction": a,
                "reverse_prediction": b,
                "soft": soft,
                "hard": hard,
            }
        )
    detail = pd.DataFrame(rows)
    n_pairs = len(detail)
    soft_ok = int(detail["soft"].sum())
    hard_ok = int(detail["hard"].sum())
    soft_only_wrong = int(((detail["soft"] == 1) & (detail["hard"] == 0)).sum())
    inconsistent = int((detail["soft"] == 0).sum())
    summary = {
        "soft_cons": float(detail["soft"].mean()),
        "hard_cons": float(detail["hard"].mean()),
        "reversible_pairs": n_pairs,
        "soft_pass_pairs": soft_ok,
        "hard_pass_pairs": hard_ok,
        "consistent_but_wrong_pairs": soft_only_wrong,
        "inconsistent_pairs": inconsistent,
    }
    return summary, detail


def evaluate_variant(
    name: str,
    description: str,
    weights: Tuple[float, float, float],
    mode: str,
    probs: np.ndarray,
    ids: List[str],
    y_true: List[str],
    reference: pd.DataFrame,
    m15_preds: List[str],
) -> Tuple[Dict, pd.DataFrame, pd.DataFrame, np.ndarray]:
    t0 = time.perf_counter()
    pred_idx = np.argmax(probs, axis=1)
    preds = [LABELS[i] for i in pred_idx]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    acc = float(accuracy_score(y_true, preds))
    wf1 = float(f1_score(y_true, preds, average="weighted", zero_division=0))
    mf1 = float(f1_score(y_true, preds, average="macro", zero_division=0))
    ll = float(log_loss(y_true, probs, labels=LABELS))
    brier = compute_brier_score(y_true, probs)
    ece = compute_ece(y_true, probs, n_bins=15)

    dir_summary, dir_detail = evaluate_directional(reference, ids, preds)
    cm = confusion_matrix(y_true, preds, labels=LABELS)
    cls_rep = classification_report(
        y_true, preds, labels=LABELS, output_dict=True, zero_division=0
    )

    # Compare per-sample flips against M15
    changed = 0
    fixed = 0
    regressed = 0
    wrong_to_wrong = 0
    for y, p_new, p_m15 in zip(y_true, preds, m15_preds):
        if p_new != p_m15:
            changed += 1
            if p_m15 != y and p_new == y:
                fixed += 1
            elif p_m15 == y and p_new != y:
                regressed += 1
            else:
                wrong_to_wrong += 1

    per_class_rows = []
    for lbl in LABELS:
        per_class_rows.append(
            {
                "experiment": name,
                "label": lbl,
                "precision": float(cls_rep[lbl]["precision"]),
                "recall": float(cls_rep[lbl]["recall"]),
                "f1": float(cls_rep[lbl]["f1-score"]),
                "support": int(cls_rep[lbl]["support"]),
            }
        )

    result = {
        "experiment": name,
        "description": description,
        "mode": mode,
        "w_m15": float(weights[0]),
        "w_m16": float(weights[1]),
        "w_m18": float(weights[2]),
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
        "changed_vs_m15": changed,
        "fixed_vs_m15": fixed,
        "regressed_vs_m15": regressed,
        "wrong_to_wrong_vs_m15": wrong_to_wrong,
        "net_gain_vs_m15": fixed - regressed,
        "decode_ms": elapsed_ms,
        "preds": preds,
        "probs": probs,
    }
    return result, pd.DataFrame(per_class_rows), dir_detail, cm


def verify_against_saved_metrics(results_by_name: Dict[str, Dict]) -> Dict[str, float]:
    """Cross-check recomputed M15/M16/M18 metrics against original saved metrics.json."""
    max_diffs = {}
    mapping = [
        ("M19-A", "m15_metrics.json"),
        ("Ref-M16", "m16_metrics.json"),
        ("Ref-M18", "m18_metrics.json"),
    ]
    keys = ["accuracy", "weighted_f1", "macro_f1", "log_loss", "soft_cons", "hard_cons"]
    for exp_name, json_name in mapping:
        saved = json.loads((INPUT_DIR / json_name).read_text(encoding="utf-8"))["official_dev"]
        recomp = results_by_name[exp_name]
        diffs = {k: abs(float(saved[k]) - float(recomp[k])) for k in keys}
        max_diff = max(diffs.values())
        max_diffs[exp_name] = max_diff
        if max_diff > 1e-6:
            raise AssertionError(
                f"Metric mismatch for {exp_name} vs {json_name}: {diffs}"
            )
    return max_diffs


def compute_oracle_analysis(
    ids: List[str],
    y_true: List[str],
    p15: List[str],
    p16: List[str],
    p18: List[str],
) -> Tuple[Dict, pd.DataFrame]:
    n = len(y_true)
    c15 = np.array([a == y for a, y in zip(p15, y_true)], dtype=bool)
    c16 = np.array([a == y for a, y in zip(p16, y_true)], dtype=bool)
    c18 = np.array([a == y for a, y in zip(p18, y_true)], dtype=bool)

    any_correct = c15 | c16 | c18
    all_correct = c15 & c16 & c18
    all_wrong = (~c15) & (~c16) & (~c18)

    summary = {
        "total_dev_samples": n,
        "m15_correct": int(c15.sum()),
        "m16_correct": int(c16.sum()),
        "m18_correct": int(c18.sum()),
        "oracle_any_of_3_correct": int(any_correct.sum()),
        "oracle_any_of_3_accuracy": float(any_correct.mean()),
        "oracle_headroom_over_m15": int(any_correct.sum() - c15.sum()),
        "all_3_correct": int(all_correct.sum()),
        "all_3_wrong": int(all_wrong.sum()),
        "only_m15_correct": int((c15 & ~c16 & ~c18).sum()),
        "only_m16_correct": int((~c15 & c16 & ~c18).sum()),
        "only_m18_correct": int((~c15 & ~c16 & c18).sum()),
        "m16_or_m18_correct_when_m15_wrong": int((~c15 & (c16 | c18)).sum()),
        "m16_and_m18_both_correct_when_m15_wrong": int((~c15 & c16 & c18).sum()),
        "disagreement_m15_m16": int(sum(a != b for a, b in zip(p15, p16))),
        "disagreement_m15_m18": int(sum(a != b for a, b in zip(p15, p18))),
        "disagreement_m16_m18": int(sum(a != b for a, b in zip(p16, p18))),
        "all_3_agree": int(sum(a == b == c for a, b, c in zip(p15, p16, p18))),
    }
    rows = [{"metric": k, "value": v} for k, v in summary.items()]
    return summary, pd.DataFrame(rows)


def save_variant_artifacts(
    tag: str,
    res: Dict,
    dir_detail: pd.DataFrame,
    cm: np.ndarray,
    base_df: pd.DataFrame,
    tmpl: pd.DataFrame,
    m15_preds: List[str],
) -> None:
    pred_df = pd.DataFrame(
        {
            "instance_id": base_df["instance_id"],
            "text1": base_df["text1"],
            "text2": base_df["text2"],
            "label": base_df["label"],
            "prediction": res["preds"],
            "m15_prediction": m15_preds,
            "changed_vs_m15": [p != m for p, m in zip(res["preds"], m15_preds)],
            "correct": [p == y for p, y in zip(res["preds"], base_df["label"])],
        }
    )
    for idx, lbl in enumerate(LABELS):
        pred_df[f"prob_{lbl}"] = res["probs"][:, idx]

    pred_df.to_csv(TABLES_DIR / f"{tag}_dev_predictions.csv", index=False)
    dir_detail.to_csv(TABLES_DIR / f"{tag}_dev_consistency.csv", index=False)
    pred_df[~pred_df["correct"]].to_csv(TABLES_DIR / f"{tag}_dev_errors.csv", index=False)

    changed_df = pred_df[pred_df["changed_vs_m15"]].copy()
    changed_df["change_type"] = [
        "fixed"
        if (m != y and p == y)
        else ("regressed" if (m == y and p != y) else "wrong_to_wrong")
        for y, p, m in zip(
            changed_df["label"], changed_df["prediction"], changed_df["m15_prediction"]
        )
    ]
    changed_df.to_csv(TABLES_DIR / f"{tag}_changed_vs_m15.csv", index=False)

    cm_df = pd.DataFrame(cm, index=LABELS, columns=LABELS)
    cm_df.index.name = "gold_label"
    cm_df.to_csv(TABLES_DIR / f"{tag}_confusion_matrix.csv")

    # Submission aligned to official template row order
    pred_lookup = dict(zip(pred_df["instance_id"], pred_df["prediction"]))
    sub = tmpl[["instance_id"]].copy()
    sub["label"] = sub["instance_id"].map(pred_lookup)
    if sub["label"].isna().any():
        raise ValueError(f"Missing predictions in submission for {tag}")
    sub.to_csv(OUT_DIR / f"dev_submission_{tag}.csv", index=False)


def plot_figures(
    summary_df: pd.DataFrame,
    per_class_df: pd.DataFrame,
    cms: Dict[str, np.ndarray],
) -> None:
    plt.rcParams["axes.facecolor"] = BG_COLOR
    plt.rcParams["figure.facecolor"] = BG_COLOR

    # 1. Core metrics comparison
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=DPI)
    exps = summary_df["experiment"].tolist()
    x = np.arange(len(exps))
    width = 0.25

    ax = axes[0]
    ax.bar(x - width, summary_df["weighted_f1"], width, label="Weighted F1", color="#2B5B84")
    ax.bar(x, summary_df["soft_cons"], width, label="SoftCons", color="#4E9A6F")
    ax.bar(x + width, summary_df["hard_cons"], width, label="HardCons", color="#D9822B")
    ax.set_xticks(x)
    ax.set_xticklabels(exps, rotation=32, ha="right", fontsize=8.5)
    ax.set_ylim(0.80, 0.92)
    ax.set_ylabel("Score")
    ax.set_title("M19 Phase 1: F1 & Directional Consistency (Official Dev)")
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    ax.legend(frameon=True, facecolor="white", fontsize=8.5)

    ax2 = axes[1]
    colors_ll = ["#7A8B99" if e.startswith("Ref-") or e == "M19-A" else "#B84A39" for e in exps]
    bars = ax2.bar(x, summary_df["log_loss"], width=0.55, color=colors_ll)
    ax2.set_xticks(x)
    ax2.set_xticklabels(exps, rotation=32, ha="right", fontsize=8.5)
    ax2.set_ylabel("Log Loss (Lower is Better)")
    ax2.set_title("M19 Phase 1: Probability Quality (Log Loss)")
    ax2.grid(axis="y", linestyle="--", alpha=0.45)
    for bar, val in zip(bars, summary_df["log_loss"]):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.015,
            f"{val:.4f}",
            ha="center",
            va="bottom",
            fontsize=7.5,
        )
    ax2.set_ylim(0, max(summary_df["log_loss"]) * 1.15)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "01_m19_phase1_comparison.png", dpi=DPI, facecolor=BG_COLOR)
    plt.close(fig)

    # 2. Delta vs M15 & Fixed vs Regressed flips
    ens_df = summary_df[summary_df["experiment"].str.startswith("M19-") & (summary_df["experiment"] != "M19-A")]
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.8), dpi=DPI)
    e_names = ens_df["experiment"].tolist()
    xe = np.arange(len(e_names))
    w = 0.25

    ax = axes[0]
    ax.axhline(0, color="#333333", linewidth=1)
    ax.bar(xe - w, ens_df["delta_weighted_f1"] * 100, w, label="Δ Weighted F1 (pp)", color="#2B5B84")
    ax.bar(xe, ens_df["delta_soft_cons"] * 100, w, label="Δ SoftCons (pp)", color="#4E9A6F")
    ax.bar(xe + w, ens_df["delta_hard_cons"] * 100, w, label="Δ HardCons (pp)", color="#D9822B")
    ax.set_xticks(xe)
    ax.set_xticklabels(e_names, rotation=28, ha="right", fontsize=8.5)
    ax.set_ylabel("Change vs M15 (percentage points)")
    ax.set_title("Delta vs M15 Baseline (Official Dev)")
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    ax.legend(frameon=True, facecolor="white", fontsize=8.5)

    ax2 = axes[1]
    ax2.bar(xe - 0.18, ens_df["fixed_vs_m15"], 0.36, label="Fixed (Wrong→Right)", color="#3D8B5E")
    ax2.bar(xe + 0.18, ens_df["regressed_vs_m15"], 0.36, label="Regressed (Right→Wrong)", color="#C94A38")
    for idx, (fx, rg) in enumerate(zip(ens_df["fixed_vs_m15"], ens_df["regressed_vs_m15"])):
        ax2.text(idx - 0.18, fx + 0.15, str(fx), ha="center", va="bottom", fontsize=8.5)
        ax2.text(idx + 0.18, rg + 0.15, str(rg), ha="center", va="bottom", fontsize=8.5)
    ax2.set_xticks(xe)
    ax2.set_xticklabels(e_names, rotation=28, ha="right", fontsize=8.5)
    ax2.set_ylabel("Sample Count (out of 660)")
    ax2.set_title("Prediction Flips vs M15: Fixed vs Regressed")
    ax2.grid(axis="y", linestyle="--", alpha=0.45)
    ax2.legend(frameon=True, facecolor="white", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "02_m19_delta_and_flips_vs_m15.png", dpi=DPI, facecolor=BG_COLOR)
    plt.close(fig)

    # 3. Confusion matrices (M15 vs M19-D vs M19-2)
    cm_targets = [("M19-A", "M15 Baseline"), ("M19-D", "M19-D (Equal 1/3)"), ("M19-2", "M19-2 (0.50/0.25/0.25)")]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3), dpi=DPI)
    for ax, (key, title) in zip(axes, cm_targets):
        mat = cms[key]
        im = ax.imshow(mat, cmap="Blues")
        ax.set_xticks(range(4))
        ax.set_yticks(range(4))
        ax.set_xticklabels(SHORT_LABELS)
        ax.set_yticklabels(SHORT_LABELS)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Gold")
        ax.set_title(title)
        thresh = mat.max() / 2.0
        for r in range(4):
            for c in range(4):
                ax.text(
                    c,
                    r,
                    str(mat[r, c]),
                    ha="center",
                    va="center",
                    color="white" if mat[r, c] > thresh else "black",
                    fontsize=9.5,
                    fontweight="bold",
                )
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "03_confusion_matrices.png", dpi=DPI, facecolor=BG_COLOR)
    plt.close(fig)

    # 4. Per-class Recall comparison
    selected = ["M19-A", "Ref-M16", "Ref-M18", "M19-D", "M19-2"]
    sub = per_class_df[per_class_df["experiment"].isin(selected)]
    fig, ax = plt.subplots(figsize=(10.2, 4.8), dpi=DPI)
    xc = np.arange(len(LABELS))
    w = 0.15
    palette = ["#2B5B84", "#6C8EAD", "#D9822B", "#3D8B5E", "#8B4A9E"]
    for i, (exp, col) in enumerate(zip(selected, palette)):
        vals = [
            float(sub[(sub["experiment"] == exp) & (sub["label"] == lbl)]["recall"].iloc[0])
            for lbl in LABELS
        ]
        ax.bar(xc + (i - 2) * w, vals, w, label=exp, color=col)
    ax.set_xticks(xc)
    ax.set_xticklabels(LABELS, fontsize=8.5)
    ax.set_ylim(0.55, 1.0)
    ax.set_ylabel("Recall")
    ax.set_title("Per-Class Recall Comparison (Official Dev)")
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    ax.legend(frameon=True, facecolor="white", ncol=5, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "04_per_class_recall_f1.png", dpi=DPI, facecolor=BG_COLOR)
    plt.close(fig)


def main() -> None:
    ensure_dirs()
    reference, tmpl, dfs = load_inputs()
    ids = dfs["m15"]["instance_id"].tolist()
    y_true = dfs["m15"]["label"].tolist()

    p15 = extract_probs(dfs["m15"], "prob_")
    p16_bi = extract_probs(dfs["m16"], "prob_")
    p18_bi = extract_probs(dfs["m18"], "prob_")
    p16_fwd = extract_probs(dfs["m16"], "forward_prob_")
    p18_fwd = extract_probs(dfs["m18"], "forward_prob_")

    m15_preds = [LABELS[i] for i in np.argmax(p15, axis=1)]

    experiments = [
        ("M19-A", "M15 single-model baseline (forward)", (1.0, 0.0, 0.0), "single_baseline", p15),
        ("Ref-M16", "M16 single-model reference (bidirectional RW=0.50)", (0.0, 1.0, 0.0), "single_reference", p16_bi),
        ("Ref-M18", "M18 single-model reference (JSD + bidirectional RW=0.50)", (0.0, 0.0, 1.0), "single_reference", p18_bi),
        ("M19-B", "M15 + M16 equal Soft Voting (0.50 / 0.50)", (0.5, 0.5, 0.0), "bidirectional", 0.5 * p15 + 0.5 * p16_bi),
        ("M19-C", "M15 + M18 equal Soft Voting (0.50 / 0.50)", (0.5, 0.0, 0.5), "bidirectional", 0.5 * p15 + 0.5 * p18_bi),
        ("M19-D", "M15 + M16 + M18 equal Soft Voting (1/3, 1/3, 1/3) [M19-1]", (1 / 3, 1 / 3, 1 / 3), "bidirectional", (p15 + p16_bi + p18_bi) / 3.0),
        ("M19-2", "M15-heavy preset Soft Voting (0.50 / 0.25 / 0.25)", (0.50, 0.25, 0.25), "bidirectional", 0.50 * p15 + 0.25 * p16_bi + 0.25 * p18_bi),
        ("M19-G-Fwd-Equal", "Forward-only equal Soft Voting (M15 + M16_fwd + M18_fwd)", (1 / 3, 1 / 3, 1 / 3), "forward_only", (p15 + p16_fwd + p18_fwd) / 3.0),
        ("M19-G-Fwd-Heavy", "Forward-only M15-heavy Soft Voting (0.50 / 0.25 / 0.25)", (0.50, 0.25, 0.25), "forward_only", 0.50 * p15 + 0.25 * p16_fwd + 0.25 * p18_fwd),
    ]

    results = []
    results_by_name = {}
    per_class_frames = []
    dir_details = {}
    cms = {}

    for name, desc, w, mode, prob in experiments:
        res, pc_df, d_detail, cm = evaluate_variant(
            name, desc, w, mode, prob, ids, y_true, reference, m15_preds
        )
        results.append(res)
        results_by_name[name] = res
        per_class_frames.append(pc_df)
        dir_details[name] = d_detail
        cms[name] = cm

    # Verify exact reproduction of saved M15, M16, M18 official_dev metrics
    max_diffs = verify_against_saved_metrics(results_by_name)

    # Add delta columns vs M19-A (M15)
    base_res = results_by_name["M19-A"]
    summary_rows = []
    for r in results:
        row = {k: v for k, v in r.items() if k not in ("preds", "probs")}
        row["delta_accuracy"] = row["accuracy"] - base_res["accuracy"]
        row["delta_weighted_f1"] = row["weighted_f1"] - base_res["weighted_f1"]
        row["delta_macro_f1"] = row["macro_f1"] - base_res["macro_f1"]
        row["delta_soft_cons"] = row["soft_cons"] - base_res["soft_cons"]
        row["delta_hard_cons"] = row["hard_cons"] - base_res["hard_cons"]
        row["delta_log_loss"] = row["log_loss"] - base_res["log_loss"]
        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows)
    per_class_df = pd.concat(per_class_frames, ignore_index=True)

    # Oracle complementarity across M15, M16, M18
    oracle_summary, oracle_df = compute_oracle_analysis(
        ids,
        y_true,
        results_by_name["M19-A"]["preds"],
        results_by_name["Ref-M16"]["preds"],
        results_by_name["Ref-M18"]["preds"],
    )

    # Save tables
    summary_df.to_csv(TABLES_DIR / "m19_phase1_summary.csv", index=False)
    per_class_df.to_csv(TABLES_DIR / "per_class_metrics.csv", index=False)
    oracle_df.to_csv(TABLES_DIR / "oracle_complementarity.csv", index=False)

    # Save detailed prediction, consistency, error, flip & submission artifacts for key ensembles
    for tag, exp_key in [
        ("m19_b", "M19-B"),
        ("m19_c", "M19-C"),
        ("m19_d", "M19-D"),
        ("m19_2", "M19-2"),
        ("m19_g_fwd_equal", "M19-G-Fwd-Equal"),
        ("m19_g_fwd_heavy", "M19-G-Fwd-Heavy"),
    ]:
        save_variant_artifacts(
            tag,
            results_by_name[exp_key],
            dir_details[exp_key],
            cms[exp_key],
            dfs["m15"],
            tmpl,
            m15_preds,
        )

    # Save metrics.json
    payload = {
        "model": "M19_Weighted_Soft_Voting_Phase1",
        "phase": "Phase 1 (Fixed-Weight & Forward/Bidirectional Ablations; Zero Dev Tuning)",
        "base_models": ["M15_DeBERTa_v3_NLI", "M16_DeBERTa_NLI_Bidirectional", "M18_DeBERTa_NLI_Bidirectional_Consistency"],
        "labels": LABELS,
        "baseline_reproduction_max_abs_diff": max_diffs,
        "oracle_complementarity_dev": oracle_summary,
        "experiments": summary_rows,
    }
    (OUT_DIR / "metrics.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Plot charts
    plot_figures(summary_df, per_class_df, cms)

    # Print concise summary table
    cols = [
        "experiment",
        "accuracy",
        "weighted_f1",
        "macro_f1",
        "soft_cons",
        "hard_cons",
        "consistent_but_wrong_pairs",
        "log_loss",
        "ece_15",
        "fixed_vs_m15",
        "regressed_vs_m15",
    ]
    print("\n=== BASELINE REPRODUCTION CHECK (max abs diff vs saved metrics.json) ===")
    for k, v in max_diffs.items():
        print(f"  {k}: {v:.2e}")

    print("\n=== ORACLE COMPLEMENTARITY (M15, M16, M18 on Official Dev n=660) ===")
    for k, v in oracle_summary.items():
        print(f"  {k}: {v}")

    print("\n=== M19 PHASE 1 OFFICIAL DEV RESULTS ===")
    pd.set_option("display.max_columns", 20)
    pd.set_option("display.width", 180)
    print(summary_df[cols].to_string(index=False, float_format=lambda x: f"{x:.6f}"))


if __name__ == "__main__":
    main()
