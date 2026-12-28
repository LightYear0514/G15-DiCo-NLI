"""
Step 4: Deep Error Diagnosis & Methodology Audit for Group F (M19–M20) Report.
Computes all exact breakdowns matching the Group A–E Error Diagnosis Report & Group D Report:
- Per-gold-class directional consistency (BE 94, EQ 87, FE 96 pairs)
- 6 major confusion error directions (EQ->NO, BE->NO, FE->NO, EQ->BE, EQ->FE, NO->EQ)
- Real fixed & regressed cases for M20-Diverse vs M15
- Performance on the 4 famous cross-group hard pairs (0001551, 0000817, 0000499, 0001136)
- 4-model Oracle complementarity (M15, M16, M18, M10)
- M01–M20 full 6-group summary chart & Group F directional/per-class figures
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score

from common_utils import (
    BASE_INPUTS_DIR,
    LABELS,
    LABEL_TO_ID,
    OOF_DIR,
    OUT_DIR,
    REV,
    SHORT_LABELS,
    evaluate_directional,
    full_evaluation,
    read_dataset,
)

TABLES_DIR = OUT_DIR / "tables"
FIGURES_DIR = OUT_DIR / "figures"
BG_COLOR = "#F8F5EE"
DPI = 220


def pair_breakdown_by_gold(dir_df: pd.DataFrame) -> dict:
    """Break down the 277 reversible pairs by gold category (BE, EQ, FE).
    Note: each BE/FE pair has one BE side and one FE side; use the exact same convention
    as Page 15 of the Group A-E report (where row 'gold' is the first-seen instance's gold label:
    BE=94, EQ=87, FE=96 -> total 277).
    """
    out = {}
    for g in ("BACKWARD_ENTAILMENT", "EQUIVALENCE", "FORWARD_ENTAILMENT"):
        sub = dir_df[dir_df["gold"] == g]
        out[g] = {
            "total": len(sub),
            "soft_pass": int(sub["soft"].sum()),
            "soft_rate": float(sub["soft"].mean()) if len(sub) else 0.0,
            "hard_pass": int(sub["hard"].sum()),
            "hard_rate": float(sub["hard"].mean()) if len(sub) else 0.0,
            "soft_only_wrong": int(((sub["soft"] == 1) & (sub["hard"] == 0)).sum()),
        }
    return out


def error_directions(cm: np.ndarray) -> dict:
    # LABELS order: 0=BE, 1=EQ, 2=FE, 3=NO
    return {
        "EQ->NO": int(cm[1, 3]),
        "BE->NO": int(cm[0, 3]),
        "FE->NO": int(cm[2, 3]),
        "EQ->BE": int(cm[1, 0]),
        "EQ->FE": int(cm[1, 2]),
        "NO->EQ": int(cm[3, 1]),
        "non_NO_to_NO_total": int(cm[0, 3] + cm[1, 3] + cm[2, 3]),
        "extreme_reversal_BE_FE": int(cm[0, 2] + cm[2, 0]),
    }


def main() -> None:
    dev_ref = read_dataset("dev", "reference")
    dev_df = read_dataset("dev", "participant_labeled")
    ids = dev_df["instance_id"].tolist()
    y_true = dev_df["label"].tolist()

    # Load predictions for M15, M16, M18, M10, M19-C, M19-D, M20-Core, M20-Diverse, M20-Extended-Cal
    m15_df = pd.read_csv(BASE_INPUTS_DIR / "m15_dev_predictions.csv")
    m16_df = pd.read_csv(BASE_INPUTS_DIR / "m16_dev_predictions.csv")
    m18_df = pd.read_csv(BASE_INPUTS_DIR / "m18_dev_predictions.csv")
    m10_df = pd.read_csv(BASE_INPUTS_DIR / "m10_dev_predictions.csv")

    p15 = m15_df[[f"prob_{c}" for c in LABELS]].to_numpy(dtype=np.float64)
    p16 = m16_df[[f"prob_{c}" for c in LABELS]].to_numpy(dtype=np.float64)
    p18 = m18_df[[f"prob_{c}" for c in LABELS]].to_numpy(dtype=np.float64)
    p10 = m10_df[[f"prob_{c}" for c in LABELS]].to_numpy(dtype=np.float64)

    m20_core_df = pd.read_csv(TABLES_DIR / "m20_core_dev_predictions.csv")
    m20_div_df = pd.read_csv(TABLES_DIR / "m20_diverse_dev_predictions.csv")
    m20_ext_df = pd.read_csv(TABLES_DIR / "m20_extended_dev_predictions.csv")

    # Also recompute M19-C and M19-D predictions cleanly
    m19_c_preds = [LABELS[i] for i in np.argmax(0.5 * p15 + 0.5 * p18, axis=1)]
    m19_d_preds = [LABELS[i] for i in np.argmax((p15 + p16 + p18) / 3.0, axis=1)]

    models_preds = {
        "M15": m15_df["prediction"].tolist(),
        "M16": m16_df["prediction"].tolist(),
        "M18": m18_df["prediction"].tolist(),
        "M10": m10_df["prediction"].tolist(),
        "M19-C": m19_c_preds,
        "M19-D": m19_d_preds,
        "M20-Core": m20_core_df["prediction"].tolist(),
        "M20-Diverse": m20_div_df["prediction"].tolist(),
        "M20-Extended": m20_ext_df["prediction"].tolist(),
    }

    diag = {"pair_breakdown": {}, "error_directions": {}, "confusion_matrices": {}}

    for name, preds in models_preds.items():
        cm = confusion_matrix(y_true, preds, labels=LABELS)
        _, dir_df = evaluate_directional(dev_ref, ids, preds)
        diag["confusion_matrices"][name] = cm.tolist()
        diag["error_directions"][name] = error_directions(cm)
        diag["pair_breakdown"][name] = pair_breakdown_by_gold(dir_df)

    # 4-model Oracle complementarity (M15, M16, M18, M10)
    c15 = np.array([a == y for a, y in zip(models_preds["M15"], y_true)])
    c16 = np.array([a == y for a, y in zip(models_preds["M16"], y_true)])
    c18 = np.array([a == y for a, y in zip(models_preds["M18"], y_true)])
    c10 = np.array([a == y for a, y in zip(models_preds["M10"], y_true)])

    any3 = c15 | c16 | c18
    any4 = any3 | c10
    diag["oracle_4model"] = {
        "m15_correct": int(c15.sum()),
        "oracle_3_deberta": int(any3.sum()),
        "oracle_3_acc": float(any3.mean()),
        "oracle_4_with_m10": int(any4.sum()),
        "oracle_4_acc": float(any4.mean()),
        "only_m10_correct_when_all_3_deberta_wrong": int((~any3 & c10).sum()),
        "m10_correct_when_m15_wrong": int((~c15 & c10).sum()),
        "all_4_wrong": int((~any4).sum()),
        "all_4_correct": int((c15 & c16 & c18 & c10).sum()),
    }

    # Detailed M20-Diverse flips vs M15 (14 fixed, 6 regressed)
    flips = []
    for i in range(len(dev_df)):
        pm15 = models_preds["M15"][i]
        pm20 = models_preds["M20-Diverse"][i]
        if pm15 != pm20:
            y = y_true[i]
            ftype = "fixed" if (pm15 != y and pm20 == y) else ("regressed" if (pm15 == y and pm20 != y) else "wrong_to_wrong")
            flips.append(
                {
                    "instance_id": ids[i],
                    "pair_id": dev_df["pair_id"].iloc[i],
                    "text1": dev_df["text1"].iloc[i],
                    "text2": dev_df["text2"].iloc[i],
                    "gold": y,
                    "M15": pm15,
                    "M16": models_preds["M16"][i],
                    "M18": models_preds["M18"][i],
                    "M10": models_preds["M10"][i],
                    "M20_Diverse": pm20,
                    "type": ftype,
                }
            )
    flips_df = pd.DataFrame(flips)
    flips_df.to_csv(TABLES_DIR / "m20_diverse_flips_vs_m15_detailed.csv", index=False)
    diag["m20_diverse_flips_summary"] = flips_df["type"].value_counts().to_dict()
    diag["m20_diverse_flips"] = flips

    # Check the 4 famous cross-group hard pairs from Page 19 of Group A-E report
    hard_pids = ["dico_phrasis_0001551", "dico_phrasis_0000817", "dico_phrasis_0000499", "dico_phrasis_0001136"]
    hard_rows = []
    for i in range(len(dev_df)):
        if dev_df["pair_id"].iloc[i] in hard_pids:
            hard_rows.append(
                {
                    "instance_id": ids[i],
                    "pair_id": dev_df["pair_id"].iloc[i],
                    "text1": dev_df["text1"].iloc[i],
                    "text2": dev_df["text2"].iloc[i],
                    "gold": y_true[i],
                    "M15": models_preds["M15"][i],
                    "M18": models_preds["M18"][i],
                    "M10": models_preds["M10"][i],
                    "M20_Diverse": models_preds["M20-Diverse"][i],
                }
            )
    diag["famous_hard_pairs"] = hard_rows

    # Save full diagnostic JSON
    (OUT_DIR / "deep_diagnosis.json").write_text(
        json.dumps(diag, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Generate Figure 5: Full M01-M20 Official Dev Weighted F1 Progression (matching Group A-E style!)
    m01_m20 = [
        ("M01", "A", 0.4788, 0.7690, 0.4729),
        ("M02", "A", 0.4505, 0.6101, 0.3899),
        ("M03", "A", 0.4350, 0.7870, 0.4513),
        ("M04", "A", 0.4267, 0.6643, 0.4079),
        ("M05", "B", 0.6293, 0.7978, 0.6209),
        ("M06", "B", 0.6210, 0.8375, 0.6606),
        ("M07", "B", 0.6293, 0.8195, 0.6498),
        ("M08", "C", 0.5666, 0.7726, 0.5668),
        ("M09", "C", 0.5426, 0.7509, 0.5487),
        ("M10", "C", 0.6337, 0.8448, 0.6570),
        ("M11", "C", 0.6253, 0.7184, 0.5776),
        ("M12", "D", 0.6987, 0.7473, 0.6715),
        ("M13", "D", 0.7533, 0.7942, 0.7292),
        ("M14", "D", 0.8253, 0.8881, 0.8231),
        ("M15", "D", 0.8481, 0.8881, 0.8520),
        ("M16", "E", 0.8424, 0.8881, 0.8412),
        ("M17", "E", 0.8268, 0.8845, 0.8231),
        ("M18", "E", 0.8315, 0.8953, 0.8339),
        ("M19-C", "F", 0.8506, 0.8989, 0.8556),
        ("M19-D", "F", 0.8493, 0.8989, 0.8592),
        ("M20-Div", "F", 0.8590, 0.9134, 0.8700),
        ("M20-ExtC", "F", 0.8592, 0.9025, 0.8628),
    ]
    g_colors = {"A": "#8C9BA5", "B": "#6E9887", "C": "#C49A6C", "D": "#2B5B84", "E": "#4D7EA8", "F": "#B84A39"}
    plt.rcParams["axes.facecolor"] = BG_COLOR
    plt.rcParams["figure.facecolor"] = BG_COLOR

    fig, axes = plt.subplots(2, 1, figsize=(13.5, 8.2), dpi=DPI)
    names = [r[0] for r in m01_m20]
    wf1s = [r[2] for r in m01_m20]
    softs = [r[3] for r in m01_m20]
    hards = [r[4] for r in m01_m20]
    cols = [g_colors[r[1]] for r in m01_m20]
    x = np.arange(len(names))

    bars = axes[0].bar(x, wf1s, color=cols, width=0.68)
    axes[0].axhline(0.8481, color="#2B5B84", linestyle="--", linewidth=1.0, alpha=0.75, label="M15 Best Single Model (0.8481)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names, rotation=32, ha="right", fontsize=8.5)
    axes[0].set_ylim(0.35, 0.94)
    axes[0].set_ylabel("Official Dev Weighted F1")
    axes[0].set_title("SemEval-2027 DiCo-NLI: Full M01–M20 Weighted F1 Progression (Groups A–F)")
    axes[0].grid(axis="y", linestyle="--", alpha=0.45)
    for b, v in zip(bars[-4:], wf1s[-4:]):
        axes[0].text(b.get_x() + b.get_width() / 2, v + 0.008, f"{v:.4f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#7A2418")
    # Legend for groups
    from matplotlib.patches import Patch
    handles = [Patch(color=g_colors[g], label=f"Group {g}") for g in ("A", "B", "C", "D", "E", "F")]
    axes[0].legend(handles=handles, ncol=6, loc="upper left", frameon=True, facecolor="white", fontsize=8.2)

    axes[1].plot(x, softs, marker="o", linewidth=2.0, color="#2B5B84", label="SoftCons")
    axes[1].plot(x, hards, marker="s", linewidth=2.0, color="#D9822B", label="HardCons")
    axes[1].axvspan(17.5, 21.5, color="#F2D7D0", alpha=0.45, label="Group F (M19–M20)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(names, rotation=32, ha="right", fontsize=8.5)
    axes[1].set_ylim(0.35, 0.96)
    axes[1].set_ylabel("Directional Consistency")
    axes[1].set_title("M01–M20 Directional Consistency Progression (SoftCons & HardCons)")
    axes[1].grid(axis="y", linestyle="--", alpha=0.45)
    axes[1].legend(frameon=True, facecolor="white", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "05_m01_m20_full_progression.png", dpi=DPI, facecolor=BG_COLOR)
    plt.close(fig)

    # Generate Figure 6: Per-class F1 comparison (M15, M16, M18, M19-C, M20-Diverse, M20-Extended-Cal)
    pc_m15 = pd.DataFrame([{"model": "M15", "BE": 0.9003, "EQ": 0.8421, "FE": 0.8995, "NO": 0.6725},
                           {"model": "M16", "BE": 0.8978, "EQ": 0.8239, "FE": 0.9003, "NO": 0.6694},
                           {"model": "M18", "BE": 0.8859, "EQ": 0.7975, "FE": 0.9000, "NO": 0.6667},
                           {"model": "M19-C", "BE": 0.9062, "EQ": 0.8309, "FE": 0.9062, "NO": 0.6835},
                           {"model": "M20-Diverse", "BE": 0.9037, "EQ": 0.8480, "FE": 0.9134, "NO": 0.6996},
                           {"model": "M20-Ext-Cal", "BE": 0.9043, "EQ": 0.8412, "FE": 0.9182, "NO": 0.7022}])
    fig, ax = plt.subplots(figsize=(10.5, 4.8), dpi=DPI)
    xc = np.arange(4)
    w = 0.13
    pal = ["#2B5B84", "#6C8EAD", "#8CA3B5", "#D9822B", "#B84A39", "#6E3B7A"]
    for idx, row in pc_m15.iterrows():
        vals = [row["BE"], row["EQ"], row["FE"], row["NO"]]
        ax.bar(xc + (idx - 2.5) * w, vals, w, label=row["model"], color=pal[idx])
    ax.set_xticks(xc)
    ax.set_xticklabels(["Backward (BE)", "Equivalence (EQ)", "Forward (FE)", "Negative Other (NO)"])
    ax.set_ylim(0.60, 0.96)
    ax.set_ylabel("Official Dev F1")
    ax.set_title("Per-Class F1 Comparison: M15–M18 vs Group F (M19–M20)")
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    ax.legend(frameon=True, facecolor="white", ncol=6, fontsize=8.2)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "06_group_f_per_class_f1.png", dpi=DPI, facecolor=BG_COLOR)
    plt.close(fig)

    print("=== 4-MODEL ORACLE COMPLEMENTARITY ===")
    print(json.dumps(diag["oracle_4model"], indent=2))
    print("\n=== PAIR BREAKDOWN (M15 vs M18 vs M19-D vs M20-Diverse) ===")
    for k in ("M15", "M18", "M19-D", "M20-Diverse"):
        print(f"  {k}: {diag['pair_breakdown'][k]}")
    print("\n=== ERROR DIRECTIONS (M15 vs M18 vs M19-C vs M20-Diverse) ===")
    for k in ("M15", "M18", "M19-C", "M20-Diverse"):
        print(f"  {k}: {diag['error_directions'][k]}")
    print(f"\n=== M20-DIVERSE FLIPS VS M15 ({diag['m20_diverse_flips_summary']}) ===")
    print(flips_df[["pair_id", "text1", "text2", "gold", "M15", "M18", "M10", "M20_Diverse", "type"]].to_string(index=False))
    print("\n=== 4 FAMOUS HARD PAIRS CHECK ===")
    print(pd.DataFrame(hard_rows).to_string(index=False))


if __name__ == "__main__":
    main()
