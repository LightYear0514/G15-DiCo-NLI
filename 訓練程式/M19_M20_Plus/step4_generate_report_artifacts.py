"""Step 4: Generate diagnostic figures and verified summary report artifacts.

Produces:
  1. outputs/figures/01_english_ablation_ladder.png
  2. outputs/figures/02_symmetry_coefficients_before_vs_after.png
  3. outputs/figures/03_multilingual_all4_m19_vs_m20_vs_m20plus.png
  4. outputs/tables/summary_metrics.json
"""

from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from core_utils import (
    FIGURES_DIR,
    LABELS,
    ML_DIR,
    SHORT_LABELS,
    TABLES_DIR,
    ensure_dirs,
)

BG_COLOR = "#F8F5EE"
DPI = 220


def plot_english_ablation_ladder(en_df: pd.DataFrame) -> None:
    plt.rcParams["axes.facecolor"] = BG_COLOR
    plt.rcParams["figure.facecolor"] = BG_COLOR

    keep_order = [
        ("B0_M15_Single", "M15\nSingle"),
        ("B1_M19C_Equal", "M19-C\nEq"),
        ("M19p_2_LogLinearPool", "M19+\nLogPool"),
        ("M19p_3_LogPool_SymTau", "M19+\n+SymTau"),
        ("B2_M20_Core", "M20\nCore"),
        ("B3_M20_Diverse", "M20\nDiverse"),
        ("B4_M20_Diverse_Cal", "M20\nDiv-Cal"),
        ("M20p_A_Decoll_M10Bi_Prob", "M20+ A\nDecoll"),
        ("M20p_B_CenteredLogits", "M20+ B\nLogits"),
        ("M20p_C_EquivLogits", "M20+ C\nEquiv"),
        ("M20p_D_EquivLogitGate_LR", "M20+ D\nGate-LR"),
        ("M20p_D_ExtM06_LR", "M20+ D+\n+M06b"),
        ("M20p_D_EquivLogitGate_MLP", "M20+ D\nGate-MLP"),
        ("M19p_XB_LogPool", "M19+ XB\nLogPool"),
        ("M20p_XB_EquivLogitGate_LR", "M20+ XB\nGate-LR"),
    ]
    sub = []
    short_names = []
    for key, lbl in keep_order:
        hit = en_df[en_df["experiment"] == key]
        if not hit.empty:
            sub.append(hit.iloc[0])
            short_names.append(lbl)
    sdf = pd.DataFrame(sub).reset_index(drop=True)
    x = np.arange(len(sdf))

    fig, axes = plt.subplots(2, 1, figsize=(15.5, 8.6), dpi=DPI)

    # Top panel: Weighted F1 (OOF vs Official Dev)
    w = 0.36
    b1 = axes[0].bar(x - w / 2, sdf["oof_wf1"], w, label="5-Fold Pair-Aware OOF W-F1", color="#5B7C99")
    b2 = axes[0].bar(x + w / 2, sdf["dev_wf1"], w, label="Official Dev W-F1", color="#B84A39")
    axes[0].axhline(0.859016, color="#7A2418", linestyle="--", linewidth=1.0, alpha=0.7, label="CP3-1 Best (M20-Diverse = 0.8590)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(short_names, fontsize=8.0)
    axes[0].set_ylim(0.820, 0.885)
    axes[0].set_ylabel("Weighted F1")
    axes[0].set_title("Track 1 English: Cumulative M19+ & M20+ Ablation Ladder (Zero-Leakage OOF Selection)")
    axes[0].grid(axis="y", linestyle="--", alpha=0.45)
    axes[0].legend(frameon=True, facecolor="white", fontsize=8.5, loc="upper left")
    for b, v in zip(b2, sdf["dev_wf1"]):
        axes[0].text(b.get_x() + b.get_width() / 2, v + 0.0012, f"{v:.3f}", ha="center", va="bottom", fontsize=6.8, rotation=90, color="#5C1A12")

    # Bottom panel: HardCons & LogLoss
    ax_hc = axes[1]
    ax_hc.plot(x, sdf["oof_hard"], "o--", color="#4E9A6F", linewidth=1.8, label="OOF HardCons")
    ax_hc.plot(x, sdf["dev_hard"], "s-", color="#2E7D32", linewidth=2.2, label="Dev HardCons")
    ax_hc.set_xticks(x)
    ax_hc.set_xticklabels(short_names, fontsize=8.0)
    ax_hc.set_ylim(0.820, 0.905)
    ax_hc.set_ylabel("HardCons (Bidirectional Correctness)", color="#2E7D32")
    ax_hc.tick_params(axis="y", labelcolor="#2E7D32")
    ax_hc.grid(axis="y", linestyle="--", alpha=0.45)

    ax_ll = ax_hc.twinx()
    ax_ll.plot(x, sdf["oof_ll"], "o--", color="#D9822B", linewidth=1.6, alpha=0.85, label="OOF LogLoss")
    ax_ll.plot(x, sdf["dev_ll"], "^-", color="#A65E18", linewidth=2.0, label="Dev LogLoss")
    ax_ll.set_ylabel("Log Loss (Lower is Better)", color="#A65E18")
    ax_ll.tick_params(axis="y", labelcolor="#A65E18")

    # Combined legend
    lines1, labels1 = ax_hc.get_legend_handles_labels()
    lines2, labels2 = ax_ll.get_legend_handles_labels()
    ax_hc.legend(lines1 + lines2, labels1 + labels2, frameon=True, facecolor="white", ncol=4, loc="upper left", fontsize=8.3)
    ax_hc.set_title("Bidirectional HardCons & Probability Calibration (Log Loss) Progression")

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "01_english_ablation_ladder.png", dpi=DPI, facecolor=BG_COLOR)
    plt.close(fig)


def plot_symmetry_coefficients() -> None:
    plt.rcParams["axes.facecolor"] = BG_COLOR
    plt.rcParams["figure.facecolor"] = BG_COLOR

    b4 = pd.read_csv(TABLES_DIR / "cp3_1_m20_diverse_cal_coef.csv")
    sc = pd.read_csv(TABLES_DIR / "m20plus_equiv_logits_coef.csv")

    p_b4 = b4.pivot(index="target_class", columns="feature", values="coef").loc[LABELS]
    p_sc = sc.pivot(index="target_class", columns="feature", values="coef").loc[LABELS]

    fig, axes = plt.subplots(2, 1, figsize=(13.0, 7.6), dpi=DPI)
    for ax, piv, title in [
        (axes[0], p_b4, "BEFORE — CP3-1 M20-Diverse-Cal (Raw Calibrated Prob LR, C=3.0): Strongly Asymmetric Weights (e.g. M15c_BE vs M15c_FE on NO)"),
        (axes[1], p_sc, "AFTER — M20+ Step C Equivariant Centered-Logit LR (Swap-Augmented + Post-Bi): Exact Directional Symmetry (W_BE ≈ S^T W_FE)"),
    ]:
        vmax = float(np.max(np.abs(piv.values)))
        im = ax.imshow(piv.values, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
        ax.set_yticks(range(4))
        ax.set_yticklabels(SHORT_LABELS, fontweight="bold")
        ax.set_xticks(range(piv.shape[1]))
        ax.set_xticklabels(piv.columns, rotation=32, ha="right", fontsize=8.5)
        ax.set_title(title, fontsize=10.2, fontweight="bold")
        for r in range(piv.shape[0]):
            for c in range(piv.shape[1]):
                val = piv.values[r, c]
                ax.text(c, r, f"{val:.2f}", ha="center", va="center", fontsize=7.6,
                        color="white" if abs(val) > vmax * 0.55 else "black")
        fig.colorbar(im, ax=ax, fraction=0.018, pad=0.015)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "02_symmetry_coefficients_before_vs_after.png", dpi=DPI, facecolor=BG_COLOR)
    plt.close(fig)


def plot_multilingual_comparison() -> None:
    plt.rcParams["axes.facecolor"] = BG_COLOR
    plt.rcParams["figure.facecolor"] = BG_COLOR

    cp3_m19 = json.loads((ML_DIR / "outputs" / "multilingual_4track_metrics.json").read_text(encoding="utf-8"))["final_4track_package"]
    cp3_m20 = json.loads((ML_DIR / "outputs" / "m20_multilingual_metrics.json").read_text(encoding="utf-8"))["final_4track_m20_package"]
    ml_plus = json.loads((TABLES_DIR / "multilingual_packages_summary.json").read_text(encoding="utf-8"))["packages"]

    pkg_pure = ml_plus["All4Tracks_M20Plus_PureEN_T1_Dev"]
    pkg_best = ml_plus["All4Tracks_M20Plus_Best_Dev"]

    labels = ["Track 1 (EN)", "Track 2 (ES)", "Track 3 (EU)", "Track 4 (MX)", "ALL-4 Avg"]
    keys = ["track1", "track2", "track3", "track4", "macro4"]
    x = np.arange(len(labels))
    w = 0.20

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=DPI)
    for ax, metric, title, ylim in [
        (axes[0], "weighted_f1", "Official Dev Weighted F1", (0.74, 0.90)),
        (axes[1], "soft_cons", "Official Dev SoftCons", (0.83, 0.95)),
        (axes[2], "hard_cons", "Official Dev HardCons", (0.76, 0.91)),
    ]:
        s1 = [cp3_m19[k][metric] for k in keys]
        s2 = [cp3_m20[k][metric] for k in keys]
        s3 = [pkg_pure[k][metric] for k in keys]
        s4 = [pkg_best[k][metric] for k in keys]

        b1 = ax.bar(x - 1.5 * w, s1, w, label="CP3-1 M19 Hybrid", color="#6C8EAD")
        b2 = ax.bar(x - 0.5 * w, s2, w, label="CP3-1 M20 (balanced)", color="#C96F53")
        b3 = ax.bar(x + 0.5 * w, s3, w, label="M20+ (PureEN T1)", color="#4E9A6F")
        b4 = ax.bar(x + 1.5 * w, s4, w, label="M20+ (XB Best)", color="#7A2418")

        for b, v in zip(b3, s3):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.0025, f"{v:.3f}", ha="center", va="bottom", fontsize=6.4, rotation=90, fontweight="bold", color="#1E5631")
        for b, v in zip(b4, s4):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.0025, f"{v:.3f}", ha="center", va="bottom", fontsize=6.4, rotation=90, fontweight="bold", color="#5C1A12")

        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=8.5)
        ax.set_ylim(*ylim)
        ax.set_title(title, fontweight="bold")
        ax.grid(axis="y", linestyle="--", alpha=0.45)
        if ax is axes[0]:
            ax.legend(frameon=True, facecolor="white", fontsize=7.6, loc="upper right")

    fig.suptitle("All 4 Tracks Comparison: CP3-1 M19 vs CP3-1 M20 vs Zero-Leakage M20+", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(FIGURES_DIR / "03_multilingual_all4_m19_vs_m20_vs_m20plus.png", dpi=DPI, facecolor=BG_COLOR)
    plt.close(fig)


def main() -> None:
    ensure_dirs()
    en_df = pd.read_csv(TABLES_DIR / "english_m19_m20_plus_ablations.csv")
    ml_df = pd.read_csv(TABLES_DIR / "multilingual_m19_m20_plus_summary.csv")
    en_sel = json.loads((TABLES_DIR / "english_oof_selection.json").read_text(encoding="utf-8"))
    ml_sel = json.loads((TABLES_DIR / "multilingual_packages_summary.json").read_text(encoding="utf-8"))

    plot_english_ablation_ladder(en_df)
    plot_symmetry_coefficients()
    plot_multilingual_comparison()

    # Check exact symmetry norm of M20+ Step C vs CP3-1 B4
    b4 = pd.read_csv(TABLES_DIR / "cp3_1_m20_diverse_cal_coef.csv").pivot(index="target_class", columns="feature", values="coef").loc[LABELS].values
    sc = pd.read_csv(TABLES_DIR / "m20plus_equiv_logits_coef.csv").pivot(index="target_class", columns="feature", values="coef").loc[LABELS].values

    def sym_error(W: np.ndarray) -> float:
        # Swap target rows BE(0)<->FE(2) and within each 4-col block swap BE(0)<->FE(2)
        n_blocks = W.shape[1] // 4
        col_perm = []
        for b in range(n_blocks):
            col_perm += [4 * b + 2, 4 * b + 1, 4 * b + 0, 4 * b + 3]
        W_sw = W[[2, 1, 0, 3], :][:, col_perm]
        return float(np.linalg.norm(W - W_sw) / max(1e-12, np.linalg.norm(W)))

    summary = {
        "coefficient_symmetry_relative_error": {
            "CP3_1_M20_Diverse_Cal": sym_error(b4),
            "M20plus_StepC_EquivLogits": sym_error(sc),
        },
        "english_selection": en_sel,
        "multilingual_selection": ml_sel,
        "english_rows": en_df.to_dict(orient="records"),
        "multilingual_rows": ml_df.to_dict(orient="records"),
    }
    (TABLES_DIR / "summary_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("=== STEP 4 COMPLETE ===")
    print(f"  Symmetry relative error ||W - S*W*S|| / ||W||:")
    print(f"    CP3-1 M20-Diverse-Cal      : {summary['coefficient_symmetry_relative_error']['CP3_1_M20_Diverse_Cal']:.4f}")
    print(f"    M20+ Step C Equiv-Logits   : {summary['coefficient_symmetry_relative_error']['M20plus_StepC_EquivLogits']:.6f}")
    print(f"  Saved 3 figures to {FIGURES_DIR}")
    print(f"  Saved summary_metrics.json to {TABLES_DIR}")


if __name__ == "__main__":
    main()
