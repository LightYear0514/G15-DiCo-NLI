"""
Generate SemEval2027_DiCoNLI_GroupF_M19_M20_總結與錯誤診斷報告.docx
Matching the visual design, typography, section numbering, and scientific rigor of:
- SemEval-2027 Task 2 | DiCo-NLI | Group A/B/C/D/E 完整錯誤診斷與跨組別比較報告
- SemEval-2027 Task 2 | DiCo-NLI | Group D : Transformer Fine-tuning 統一實驗分析與階段性總結
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor

from common_utils import OUT_DIR

TABLES_DIR = OUT_DIR / "tables"
FIGURES_DIR = OUT_DIR / "figures"
DOCX_PATH = OUT_DIR / "SemEval2027_DiCoNLI_GroupF_M19_M20_總結與錯誤診斷報告.docx"

NAVY = RGBColor(0x1B, 0x36, 0x5D)
STEEL = RGBColor(0x2B, 0x5B, 0x84)
MUTED = RGBColor(0x5A, 0x67, 0x72)
DARK = RGBColor(0x22, 0x22, 0x22)
FONT_ZH = "Microsoft JhengHei"


def set_cell_shading(cell, fill_hex: str) -> None:
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def set_cell_margins(cell, top=60, bottom=60, left=90, right=90) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for m, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{m}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def set_table_borders(table, border_color="B8C4D0") -> None:
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'  <w:top w:val="single" w:sz="6" w:space="0" w:color="1B365D"/>'
        f'  <w:bottom w:val="single" w:sz="6" w:space="0" w:color="1B365D"/>'
        f'  <w:insideH w:val="single" w:sz="4" w:space="0" w:color="{border_color}"/>'
        f'  <w:left w:val="none"/><w:right w:val="none"/><w:insideV w:val="single" w:sz="4" w:space="0" w:color="DCE3EA"/>'
        f"</w:tblBorders>"
    )
    tblPr.append(borders)


def style_run(run, size=10.5, bold=False, color=DARK, font=FONT_ZH) -> None:
    run.font.name = font
    run._element.rPr.rFonts.set(qn("w:eastAsia"), font)
    run.font.size = Pt(size)
    run.bold = bold
    run.font.color.rgb = color


def add_h1(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(14)
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    style_run(r, size=14.5, bold=True, color=NAVY)


def add_h2(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    style_run(r, size=11.5, bold=True, color=STEEL)


def add_body(doc: Document, text: str, bold_prefix: str | None = None, space_after: float = 5) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.2
    if bold_prefix:
        rb = p.add_run(bold_prefix)
        style_run(rb, size=10.0, bold=True, color=DARK)
    r = p.add_run(text)
    style_run(r, size=10.0, bold=False, color=DARK)


def add_bullet(doc: Document, text: str, bold_prefix: str | None = None) -> None:
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.line_spacing = 1.18
    if bold_prefix:
        rb = p.add_run(bold_prefix)
        style_run(rb, size=9.8, bold=True, color=DARK)
    r = p.add_run(text)
    style_run(r, size=9.8, bold=False, color=DARK)


def add_styled_table(doc: Document, headers: list[str], rows: list[list[str]], font_size: float = 8.8) -> None:
    tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_borders(tbl)

    # Header row
    hdr_cells = tbl.rows[0].cells
    for idx, h in enumerate(headers):
        set_cell_shading(hdr_cells[idx], "1B365D")
        set_cell_margins(hdr_cells[idx], top=70, bottom=70, left=70, right=70)
        p = hdr_cells[idx].paragraphs[0]
        p.paragraph_format.space_after = Pt(0)
        r = p.add_run(h)
        style_run(r, size=font_size, bold=True, color=RGBColor(0xFF, 0xFF, 0xFF))

    # Data rows
    for r_idx, row in enumerate(rows):
        cells = tbl.rows[r_idx + 1].cells
        bg = "F4F7FA" if r_idx % 2 == 1 else "FFFFFF"
        is_highlight = any(tag in str(row[0]) for tag in ("M20-Diverse", "M20-Extended-Cal", "M19-C"))
        if is_highlight:
            bg = "EBF3FB"
        for c_idx, val in enumerate(row):
            set_cell_shading(cells[c_idx], bg)
            set_cell_margins(cells[c_idx], top=50, bottom=50, left=70, right=70)
            p = cells[c_idx].paragraphs[0]
            p.paragraph_format.space_after = Pt(0)
            r = p.add_run(str(val))
            style_run(r, size=font_size, bold=(c_idx == 0 and is_highlight), color=DARK)

    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_after = Pt(4)


def add_figure(doc: Document, img_path: Path, caption: str, width_in: float = 6.3) -> None:
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(4)
    p_img.paragraph_format.space_after = Pt(2)
    p_img.paragraph_format.keep_with_next = True
    p_img.add_run().add_picture(str(img_path), width=Inches(width_in))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_after = Pt(8)
    rc = p_cap.add_run(caption)
    style_run(rc, size=9.0, bold=False, color=MUTED)


def main() -> None:
    metrics = json.loads((OUT_DIR / "metrics.json").read_text(encoding="utf-8"))
    diag = json.loads((OUT_DIR / "deep_diagnosis.json").read_text(encoding="utf-8"))
    m19_df = pd.read_csv(TABLES_DIR / "m19_phase2_summary.csv")
    m20_df = pd.read_csv(TABLES_DIR / "m20_stacking_summary.csv")
    temp_df = pd.read_csv(TABLES_DIR / "temperature_scaling_summary.csv")
    base_df = pd.read_csv(TABLES_DIR / "base_models_oof_vs_dev.csv")
    flips_df = pd.read_csv(TABLES_DIR / "m20_diverse_flips_vs_m15_detailed.csv")

    doc = Document()

    # Page margins
    for sec in doc.sections:
        sec.top_margin = Inches(0.8)
        sec.bottom_margin = Inches(0.8)
        sec.left_margin = Inches(0.8)
        sec.right_margin = Inches(0.8)
        sec.different_first_page_header_footer = True

        # Header & Footer on subsequent pages
        hp = sec.header.paragraphs[0]
        hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        hr = hp.add_run("SemEval-2027 Task 2 | DiCo-NLI | Group F (M19–M20) 總結與錯誤診斷")
        style_run(hr, size=8.5, color=MUTED)

        fp = sec.footer.paragraphs[0]
        fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        fr = fp.add_run("Group A–F 完整實驗比較與錯誤診斷 | Official Development 660 筆 | 277 組可逆配對")
        style_run(fr, size=8.5, color=MUTED)

    # ================= COVER PAGE =================
    for _ in range(4):
        doc.add_paragraph()

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    style_run(p.add_run("SemEval-2027 Task 2"), size=18, bold=True, color=STEEL)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(4)
    style_run(p.add_run("DiCo-NLI"), size=30, bold=True, color=NAVY)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(8)
    style_run(p.add_run("Group F：Ensemble Learning（M19–M20）"), size=16, bold=True, color=STEEL)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    style_run(p.add_run("統一實驗分析、訓練正確性稽核與完整錯誤診斷報告"), size=19, bold=True, color=DARK)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(14)
    style_run(p.add_run("M19 Weighted Soft Voting ｜ M20 Stacking + Logistic Regression ｜ M01–M20 六大組別全覽"), size=10.5, color=MUTED)

    for _ in range(3):
        doc.add_paragraph()

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    style_run(p.add_run("Training：3,042 筆（5-Fold Pair-Aware OOF）｜ Official Development：660 筆 ｜ Reversible Pairs：277 組"), size=10.5, color=DARK)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    style_run(p.add_run("資料與實測版本：2026-12-20（RTX 5070 Ti CUDA 12.8 零洩漏 OOF 實測完成）"), size=9.5, color=STEEL)

    doc.add_page_break()

    # ================= EXECUTIVE SUMMARY =================
    add_h1(doc, "摘要與主要結論")
    add_body(
        doc,
        "本報告接續 Group A–E（M01–M18）之完整錯誤診斷與 Group D 總結報告，正式完成 Group F 集成學習實驗：M19（Weighted Soft Voting，含等權、OOF 權重搜尋、Temperature Scaling 與雙向推論消融）及 M20（Stacking + Multinomial Logistic Regression，含 Core、Diverse、Extended 與校準版）。所有權重、溫度參數 T 與第二層超參數皆嚴格在 5-fold Pair-aware Out-of-Fold（OOF）內部決定，Official Development（660 筆）僅用於最終評估，確保零資料洩漏。"
    )

    add_styled_table(
        doc,
        ["重點指標", "最佳模型（Group F）", "實測數值", "對照最強單模型 M15 變化"],
        [
            ["最佳 Accuracy", "M20-Diverse / M20-Extended-Cal", "85.76% (566/660)", "+1.21 pp（淨修正 +8 筆）"],
            ["最佳 Weighted F1", "M20-Extended-Cal / M20-Diverse", "0.8592 / 0.8590", "+1.11 pp / +1.09 pp"],
            ["最佳 Macro F1", "M20-Extended-Cal / M20-Diverse", "0.8415 / 0.8412", "+1.29 pp / +1.26 pp"],
            ["最佳 SoftCons", "M20-Diverse（M20-Core-Cal）", "91.34% (253/277)（92.06%）", "+2.53 pp（超越 M18 單模型 89.53%）"],
            ["最佳 HardCons", "M20-Diverse", "87.00% (241/277)", "+1.81 pp（全場最高）"],
            ["最低 Official Dev Log Loss", "M20-Diverse-Cal / M20-Extended-Cal", "0.4690 / 0.4714", "-0.7652 / -0.7628（降幅 > 61%）"],
            ["最低校準誤差 ECE (15-bin)", "M20-Diverse-Cal（M20-Diverse）", "0.0303（0.0423）", "-0.1187（-79.7%）"],
        ],
        font_size=8.8,
    )

    add_h2(doc, "核心研究發現")
    add_bullet(doc, "在未對 Dev 調參的前提下，M19-C（M15+M18 等權）即在六項指標全面超越 M15（W-F1 0.8506、SoftCons 89.89%、HardCons 85.56%）；M19-D（三模型等權）將 HardCons 推至 85.92% 且 Log Loss 破 1.0（0.9827）。", "M19 固定等權即證實互補：")
    add_bullet(doc, "只疊三個同源 DeBERTa 的 M20-Core 在 Dev 上 W-F1 反降至 0.8405；加入異質架構 M10（Sentence-BERT + XGBoost）形成 M20-Diverse 後，W-F1 躍升至 0.8590、HardCons 躍升至 87.00%、SoftCons 達 91.34%，四個類別全面超越 M15（無任何類別退化）。", "異質模型互補是 M20 突破關鍵：")
    add_bullet(doc, "M15+M16+M18 三模型 Oracle 上限為 578/660（87.58%），納入 M10 後跳升至 611/660（92.58%），其中有 33 筆是三個 DeBERTa 全錯而僅 M10 答對；M20-Diverse 實例中確實成功借力 M10 救回三模型皆錯樣本。", "Oracle 互補分析驗證：")
    add_bullet(doc, "M20-Diverse 將長期困擾 Group B–E 的非 NO 誤判為 NO 總數從 M15 的 46 筆、M18 的 52 筆壓低至 39 筆，使最弱類別 NEGATIVE_OTHER F1 從 0.6725 升至 0.6996（M20-Extended-Cal 更突破至 0.7022）。", "成功緩解 EQ / NO 邊界瓶頸：")
    add_bullet(doc, "於 OOF logits 擬合溫度（T15=3.43, T16=3.30, T18=3.22）將三個 DeBERTa 的 Dev Log Loss 從 ~1.21–1.23 大幅壓低至 0.53–0.55，並促成 M20-Extended-Cal 拿下全場最高 5-fold OOF（0.8383）與最高 Dev W-F1（0.8592）。", "Temperature Scaling 顯著修正過度自信：")

    # ================= SECTION 1: METHODOLOGY AUDIT =================
    add_h1(doc, "一、訓練方式正確性稽核與資料完整性")
    add_body(
        doc,
        "依據《Group A–E 完整錯誤診斷與跨組別比較報告》第 4、6、17、20–21 頁及《Group D 統一總結報告》第 2、6–7 頁訂定之實驗規範，以下逐項核對本次 Group F（M19–M20）訓練流程之正確性："
    )

    add_styled_table(
        doc,
        ["規範檢核項目", "原報告要求標準", "本次 M19/M20 實作與驗證結果", "狀態"],
        [
            ["資料切分與對齊", "Train 3,042 / Dev 660 / 277 配對；相同 pair_id 分組與 internal_split", "StratifiedGroupKFold(5, seed=42) 依 pair_id 分組；程式斷言驗證 Fold 0 == internal_split.csv (2,433/609) 且跨折 pair_id 交集為 0", "完全符合"],
            ["基礎模型與排除原則", "核心採 M15+M16+M18；排除被嚴格支配的 M17；M10 作異質擴充、M06 須先校準", "排除 M17；核心固定 M15/M16/M18；M10 複用凍結 SBERT 快取；M06 每折內以 3-fold pair-aware Platt calibration 轉合法機率", "完全符合"],
            ["Official Dev 零洩漏", "絕不拿 Dev 標籤搜尋權重、溫度或 LR 超參數；僅最終評估一次", "M19 權重、溫度 T、M20 的 C 與 class_weight 全部僅於 5-fold OOF 決定；Official Dev 僅做最終評估", "完全符合"],
            ["Dev 基準重現驗證", "Dev 預測與原 Group D/E 報告逐筆一致", "載入原 M15/M16/M18 checkpoint 抽取 logits，argmax 與原 dev_predictions.csv 100.00% 一致（max prob 誤差 ≤ 1.31e-5）；評分與原 metrics.json 誤差 ≤ 1.38e-14", "完全符合"],
            ["獨立實例推論合規", "推論僅用單筆 (text1, text2)，禁止跨筆查表或使用 reverse_pair_id", "M16/M18 雙向推論僅對單筆自身交換 (text2, text1)；M20 僅吃單筆機率向量，完全合規", "完全符合"],
            ["技術差異揭露（精度）", "誠實揭露訓練環境或設定差異", "5-fold OOF DeBERTa 於 RTX 5070 Ti 啟用 BF16 autocast（原單折為 FP32），Fold 0 OOF 分數略低約 1.5–2.2 pp，但 Dev 仍採原版 FP32 checkpoint；M10 Fold 0 為 0.637345 完全吻合原報告", "已透明揭露"],
            ["多隨機種子與穩定度", "建議報告多 seed 或跨折標準差", "已報告 5-fold OOF 跨折標準差（M20-Diverse std=0.0033）與第二層 LR 5-seed 標準差（0.0000）；基礎 DeBERTa OOF 維持單一種子 seed=42（列為限制）", "部分達成／已註明"],
        ],
        font_size=8.3,
    )

    # ================= SECTION 2: OFFICIAL DEV RESULTS =================
    add_h1(doc, "二、Official Development 正式成績：M19–M20 與 M01–M20 全覽")
    add_body(
        doc,
        "下表彙整 Group F（M19 Phase 2 與 M20 Stacking）全變體在 660 筆 Official Development 與 277 組可逆配對上的完整成績，並與最強單模型 M15 及 Group E 基礎模型並列比較。"
    )

    dev_rows = []
    for _, r in m19_df.iterrows():
        if r["experiment"] in (
            "M19-A (M15)", "Ref-M16", "Ref-M18", "M19-B (M15+M16 Eq)", "M19-C (M15+M18 Eq)",
            "M19-D (Core Eq)", "M19-2 (0.50/0.25/0.25)", "M19-E-WF1 (OOF Opt)",
            "M19-F-Equal (TempCal)", "M19-G-Fwd (Equal)", "M19-G-AllBi-Cal (Equal)"
        ):
            dev_rows.append([
                r["experiment"], r["weights"],
                f"{r['accuracy']*100:.2f}%", f"{r['weighted_f1']:.4f}", f"{r['macro_f1']:.4f}",
                f"{r['soft_cons']*100:.2f}%", f"{r['hard_cons']*100:.2f}%",
                str(int(r["consistent_but_wrong_pairs"])), f"{r['log_loss']:.4f}", f"{r['ece_15']:.4f}",
                f"{int(r['fixed_vs_m15'])}/{int(r['regressed_vs_m15'])}"
            ])
    for _, r in m20_df.iterrows():
        dev_rows.append([
            r["experiment"], f"C={r['selected_C']:g}",
            f"{r['accuracy']*100:.2f}%", f"{r['weighted_f1']:.4f}", f"{r['macro_f1']:.4f}",
            f"{r['soft_cons']*100:.2f}%", f"{r['hard_cons']*100:.2f}%",
            str(int(r["consistent_but_wrong_pairs"])), f"{r['log_loss']:.4f}", f"{r['ece_15']:.4f}",
            f"{int(r['fixed_vs_m15'])}/{int(r['regressed_vs_m15'])}"
        ])

    add_styled_table(
        doc,
        ["模型 / 實驗", "設定 / 參數", "Acc", "W-F1", "M-F1", "SoftCons", "HardCons", "S=1,H=0", "LogLoss", "ECE", "修/退"],
        dev_rows,
        font_size=7.9,
    )

    add_figure(
        doc,
        FIGURES_DIR / "01_m19_m20_unified_comparison.png",
        "圖 1：M15–M20 在 Official Development 上的 Weighted F1、方向一致性與 Log Loss 比較。",
        width_in=6.5,
    )

    add_h2(doc, "Group A–F 六大組別跨組總覽（M01–M20）")
    add_styled_table(
        doc,
        ["組別", "模型範圍", "核心方法", "組內最佳模型", "最佳 Acc", "最佳 W-F1", "最佳 SoftCons", "最佳 HardCons"],
        [
            ["Group A", "M01–M04", "傳統 TF-IDF + 線性 / 樹分類器", "M01 (LR)", "48.18%", "0.4788", "78.70% (M03)", "47.29%"],
            ["Group B", "M05–M07", "TF-IDF + 39 項人工特徵", "M07 / M05", "63.18%", "0.6293", "83.75% (M06)", "66.06% (M06)"],
            ["Group C", "M08–M11", "Sentence-BERT 語意向量 + 分類器", "M10 (XGB)", "65.00%", "0.6337", "84.48%", "65.70%"],
            ["Group D", "M12–M15", "Transformer 微調 + NLI 遷移學習", "M15 (DeBERTa-NLI)", "84.55%", "0.8481", "88.81%", "85.20%"],
            ["Group E", "M16–M18", "雙向推論 + JSD 方向一致性損失", "M16 / M18", "83.79%", "0.8424", "89.53% (M18)", "84.12% (M16)"],
            ["Group F", "M19–M20", "Soft Voting + OOF Stacking (LR)", "M20-Diverse / Ext-Cal", "85.76%", "0.8592", "91.34% (M20-Div)", "87.00% (M20-Div)"],
        ],
        font_size=8.4,
    )

    add_figure(
        doc,
        FIGURES_DIR / "05_m01_m20_full_progression.png",
        "圖 2：SemEval-2027 DiCo-NLI 全研究路線（Group A–F，M01–M20）Weighted F1 與方向一致性階段性進展。",
        width_in=6.4,
    )

    # ================= SECTION 3: OOF & TEMPERATURE SCALING =================
    add_h1(doc, "三、基礎模型 5-Fold OOF 表現與 Temperature Scaling 校準分析")
    add_body(
        doc,
        "相較先前僅有單折（2,433/609）驗證結果，本次建立完整的 5-fold Pair-aware OOF（涵蓋全部 3,042 筆訓練樣本），揭示一個重要現象：在 3,042 筆 5-fold OOF 上，M18（W-F1 0.8316、HardCons 83.62%、Log Loss 1.1859）其實優於 M15（W-F1 0.8246、HardCons 82.14%、Log Loss 1.3747），顯示 M15 在單一 660 筆 Official Dev 上的領先存在部分資料切分波動，也解釋了為何 OOF 權重搜尋（M19-E）會將較高權重分配給 M18。"
    )

    b_rows = []
    for _, r in base_df.iterrows():
        b_rows.append([
            r["model"],
            f"{r['oof_weighted_f1']:.4f}", f"{r['oof_soft_cons']*100:.2f}%", f"{r['oof_hard_cons']*100:.2f}%",
            f"{r['oof_log_loss']:.4f}", f"{r['dev_weighted_f1']:.4f}", f"{r['dev_soft_cons']*100:.2f}%",
            f"{r['dev_hard_cons']*100:.2f}%", f"{r['dev_log_loss']:.4f}",
        ])
    add_styled_table(
        doc,
        ["基礎模型", "OOF W-F1", "OOF Soft", "OOF Hard", "OOF LogLoss", "Dev W-F1", "Dev Soft", "Dev Hard", "Dev LogLoss"],
        b_rows,
        font_size=8.4,
    )

    t_rows = []
    for _, r in temp_df.iterrows():
        t_rows.append([
            r["model"], f"{r['temperature_oof']:.4f}",
            f"{r['oof_log_loss_raw']:.4f} → {r['oof_log_loss_cal']:.4f}",
            f"{r['dev_log_loss_raw']:.4f} → {r['dev_log_loss_cal']:.4f}",
            f"{r['dev_ece_raw']:.4f} → {r['dev_ece_cal']:.4f}",
            f"{r['dev_wf1_raw']:.4f} → {r['dev_wf1_cal']:.4f}",
        ])
    add_styled_table(
        doc,
        ["模型", "OOF 擬合溫度 T", "OOF Log Loss (前→後)", "Dev Log Loss (前→後)", "Dev ECE (前→後)", "Dev W-F1 (前→後)"],
        t_rows,
        font_size=8.4,
    )

    add_figure(
        doc,
        FIGURES_DIR / "02_temperature_scaling_impact.png",
        "圖 3：僅於 OOF logits 擬合 Temperature Scaling 後，對 Official Dev Log Loss 與 ECE 的大幅改善效果。",
        width_in=6.0,
    )

    # ================= SECTION 4: PER-CLASS ANALYSIS =================
    add_h1(doc, "四、四分類能力分析：全面突破 EQ 與 NO 瓶頸")
    add_body(
        doc,
        "Group B–E 報告一致指出「Equivalence（EQ）與 Negative Other（NO）是拉開差距與限制整體成績的兩大瓶頸」，且 Group E 的 JSD 訓練曾使 EQ Recall 從 82.76% 滑落至 74.71%。本次 Group F 的異質集成 M20-Diverse 成功扭轉此現象，在四個類別上全數超越 M15："
    )

    add_styled_table(
        doc,
        ["類別 (Support)", "M15 P / R / F1", "M18 P / R / F1", "M19-C P / R / F1", "M20-Diverse P / R / F1", "M20-Ext-Cal P / R / F1"],
        [
            ["BE (190)", "0.9227 / 0.8789 / 0.9003", "0.8930 / 0.8789 / 0.8859", "0.9235 / 0.8895 / 0.9062", "0.9185 / 0.8895 / 0.9037", "0.9140 / 0.8947 / 0.9043"],
            ["EQ (174)", "0.8571 / 0.8276 / 0.8421", "0.8553 / 0.7471 / 0.7975", "0.8589 / 0.8046 / 0.8309", "0.8631 / 0.8333 / 0.8480", "0.8614 / 0.8218 / 0.8412"],
            ["FE (190)", "0.9043 / 0.8947 / 0.8995", "0.9000 / 0.9000 / 0.9000", "0.9235 / 0.8895 / 0.9062", "0.9110 / 0.9158 / 0.9134", "0.9206 / 0.9158 / 0.9182"],
            ["NO (106)", "0.6260 / 0.7264 / 0.6725", "0.6031 / 0.7453 / 0.6667", "0.6183 / 0.7642 / 0.6835", "0.6667 / 0.7358 / 0.6996", "0.6639 / 0.7453 / 0.7022"],
        ],
        font_size=8.0,
    )

    add_figure(
        doc,
        FIGURES_DIR / "06_group_f_per_class_f1.png",
        "圖 4：M15–M18 與 Group F（M19–M20）在四個分類類別上的 F1 比較；M20-Diverse 在四類皆超越 M15。",
        width_in=6.1,
    )

    # ================= SECTION 5: CONFUSION MATRIX & ERROR DIRECTIONS =================
    add_h1(doc, "五、混淆矩陣與主要錯誤方向診斷")
    ed = diag["error_directions"]
    add_styled_table(
        doc,
        ["主要錯誤方向", "M15", "M16", "M18", "M19-C", "M20-Diverse", "診斷重點"],
        [
            ["EQ → NO", str(ed["M15"]["EQ->NO"]), str(ed["M16"]["EQ->NO"]), str(ed["M18"]["EQ->NO"]), str(ed["M19-C"]["EQ->NO"]), str(ed["M20-Diverse"]["EQ->NO"]), "M20-Diverse 較 M18 減少 8 筆等價誤判為非蘊含"],
            ["BE → NO", str(ed["M15"]["BE->NO"]), str(ed["M16"]["BE->NO"]), str(ed["M18"]["BE->NO"]), str(ed["M19-C"]["BE->NO"]), str(ed["M20-Diverse"]["BE->NO"]), "反向蘊含保守誤判小幅減少"],
            ["FE → NO", str(ed["M15"]["FE->NO"]), str(ed["M16"]["FE->NO"]), str(ed["M18"]["FE->NO"]), str(ed["M19-C"]["FE->NO"]), str(ed["M20-Diverse"]["FE->NO"]), "較 M15 減少 4 筆，貢獻 FE Recall 升至 91.58%"],
            ["非 NO → NO 合計", str(ed["M15"]["non_NO_to_NO_total"]), str(ed["M16"]["non_NO_to_NO_total"]), str(ed["M18"]["non_NO_to_NO_total"]), str(ed["M19-C"]["non_NO_to_NO_total"]), str(ed["M20-Diverse"]["non_NO_to_NO_total"]), "核心突破：較 M15 減 7 筆、較 M18 減 13 筆，推升 NO Precision +4.07 pp"],
            ["EQ → BE / FE", f"{ed['M15']['EQ->BE']} / {ed['M15']['EQ->FE']}", f"{ed['M16']['EQ->BE']} / {ed['M16']['EQ->FE']}", f"{ed['M18']['EQ->BE']} / {ed['M18']['EQ->FE']}", f"{ed['M19-C']['EQ->BE']} / {ed['M19-C']['EQ->FE']}", f"{ed['M20-Diverse']['EQ->BE']} / {ed['M20-Diverse']['EQ->FE']}", "完全收復 M18 的 EQ 退化問題（22 → 15 筆）"],
            ["NO → EQ", str(ed["M15"]["NO->EQ"]), str(ed["M16"]["NO->EQ"]), str(ed["M18"]["NO->EQ"]), str(ed["M19-C"]["NO->EQ"]), str(ed["M20-Diverse"]["NO->EQ"]), "近義但非等價之過度接受仍維持 13 筆"],
            ["極端反轉 (BE↔FE)", str(ed["M15"]["extreme_reversal_BE_FE"]), str(ed["M16"]["extreme_reversal_BE_FE"]), str(ed["M18"]["extreme_reversal_BE_FE"]), str(ed["M19-C"]["extreme_reversal_BE_FE"]), str(ed["M20-Diverse"]["extreme_reversal_BE_FE"]), "皆僅 2 筆（均為跨組共同難題 pair 0001551）"],
        ],
        font_size=8.2,
    )

    add_figure(
        doc,
        FIGURES_DIR / "04_m19_m20_confusion_matrices.png",
        "圖 5：M15 基準、M19-F-Equal、M20-Core 與 M20-Diverse 之 Official Dev 混淆矩陣對照。",
        width_in=6.5,
    )

    # ================= SECTION 6: REPRESENTATIVE CASES =================
    add_h1(doc, "六、代表性修正／退化案例與跨組共同難題追蹤")
    add_body(
        doc,
        "在 660 筆 Official Dev 中，M20-Diverse 相較 M15 共改變 21 筆預測，其中 14 筆由錯改對（修正）、6 筆由對改錯（退化）、1 筆錯改錯，淨增 +8 筆正確樣本。下表列舉最具診斷價值的修正與退化案例："
    )

    case_rows = [
        ["0001562", "in collapsed Japan tunnel → from Japan tunnel", "FE", "NO", "NO", "FE", "FE", "修正（關鍵證據：M15/M18 皆錯，僅異質模型 M10 答對並成功拉正）"],
        ["0000514 (雙向)", "from a bird feeder ↔ from the feeder", "FE / BE", "NO / NO", "FE / BE", "FE / BE", "FE / BE", "修正（整組可逆配對雙邊同時由錯改對，直接增加 HardCons）"],
        ["0000711 (雙向)", "of bribing ↔ to pay off", "EQ / EQ", "NO / NO", "EQ / EQ", "NO / NO", "EQ / EQ", "修正（借力 M18 雙向一致訊號救回整組動詞改寫等價配對）"],
        ["0000954 (雙向)", "Martial Arts Schools ↔ martial arts clubs", "EQ / EQ", "NO / NO", "EQ / EQ", "FE / BE", "EQ / EQ", "修正（整組名詞改寫等價配對雙邊救回）"],
        ["0000875", "fall sick → ill", "EQ", "FE", "EQ", "FE", "EQ", "修正（將原 Group E 報告代表性難例由單向蘊含改回等價）"],
        ["0002712", "Israeli forces → security forces", "NO", "FE", "NO", "NO", "NO", "修正（M18 與 M10 共同抑制過度蘊含，救回 NO）"],
        ["0000948", "over police crackdown → over police violence", "EQ", "EQ", "FE", "EQ", "FE", "退化（被 M18 強信心單向推論拉偏）"],
        ["0001243 (雙向)", "of grassy field ↔ in a field of green grass", "EQ / EQ", "EQ / EQ", "BE / FE", "EQ / FE", "BE / FE", "退化（語意空間描述等價退化為雙向蘊含）"],
        ["0001590", "for seventh term → for another term", "FE", "FE", "FE", "NO", "NO", "退化（M10 的 NO 訊號過度影響單一序數蘊含邊界）"],
    ]
    add_styled_table(
        doc,
        ["Pair ID", "短語對", "Gold", "M15", "M18", "M10", "M20-Div", "診斷"],
        case_rows,
        font_size=7.7,
    )

    add_body(
        doc,
        "追蹤 Group A–E 報告第 19 頁列出之 4 組跨 11 模型共同錯誤案例（0001551 Saudis↔Saudi Women、0000817 on rocks next to water↔on a rocky seashore、0000499 cow-schemed dome↔furry enclosure、0001136 on the street↔along a city path）：M20-Diverse 在此 4 組（共 8 筆）上依然全部未命中，再次佐證這批樣本屬於資料集標註定義與細微語意邊界難題（例如 0001551 全部 20 個模型均認為 Saudi Women 蘊含 Saudis，與 Gold 方向恰好相反），無法單靠模型集成解決。",
        bold_prefix="跨組共同難題追蹤：",
    )

    # ================= SECTION 7: DIRECTIONAL CONSISTENCY =================
    add_h1(doc, "七、方向一致性分析：SoftCons、HardCons 與類別拆解")
    pb = diag["pair_breakdown"]
    add_body(
        doc,
        "Group E 報告曾指出「M18 雖取得最高 SoftCons (89.53%)，但 EQ 配對的 HardCons 反而跌至 73.56%，一致但錯配對高達 17 組」。下表依 Gold 配對類別（BE 94 組、EQ 87 組、FE 96 組，共 277 組）拆解 M15、M18、M19-D 與 M20-Diverse 的表現："
    )

    def fmt_pb(m: str, g: str) -> tuple[str, str]:
        d = pb[m][g]
        return f"{d['soft_pass']}/{d['total']} ({d['soft_rate']*100:.2f}%)", f"{d['hard_pass']}/{d['total']} ({d['hard_rate']*100:.2f}%)"

    pb_rows = []
    for g_key, g_label in [("BACKWARD_ENTAILMENT", "BE pairs (94)"), ("EQUIVALENCE", "EQ pairs (87)"), ("FORWARD_ENTAILMENT", "FE pairs (96)")]:
        row = [g_label]
        for m in ("M15", "M18", "M19-D", "M20-Diverse"):
            s, h = fmt_pb(m, g_key)
            row.extend([s, h])
        pb_rows.append(row)

    pb_rows.append([
        "總計 (277) / S=1,H=0",
        "246 (88.81%)", "236 (85.20%) / 10",
        "248 (89.53%)", "231 (83.39%) / 17",
        "249 (89.89%)", "238 (85.92%) / 11",
        "253 (91.34%)", "241 (87.00%) / 12",
    ])

    add_styled_table(
        doc,
        ["配對 Gold", "M15 Soft", "M15 Hard", "M18 Soft", "M18 Hard", "M19-D Soft", "M19-D Hard", "M20-Div Soft", "M20-Div Hard"],
        pb_rows,
        font_size=7.5,
    )
    add_body(
        doc,
        "關鍵突破：M20-Diverse 在 BE、EQ、FE 三類配對上的 SoftCons 與 HardCons 全部大於或等於 M15，徹底解決了 Group E 單純追求 SoftCons 導致 EQ HardCons 大跌的取捨問題（EQ HardCons 由 M18 的 73.56% 大幅拉升回 82.76%，超越 M15 的 80.46%）。"
    )

    # ================= SECTION 8: ORACLE & LR COEFFICIENTS =================
    add_h1(doc, "八、模型互補性（Oracle 上限）與第二層 LR 係數解讀")
    o4 = diag["oracle_4model"]
    add_styled_table(
        doc,
        ["互補性指標（Official Dev n=660）", "筆數", "比例", "研究意義"],
        [
            ["M15 單模型正確", str(o4["m15_correct"]), f"{o4['m15_correct']/660*100:.2f}%", "最強單一基準"],
            ["三模型（M15+M16+M18）Oracle 上限", str(o4["oracle_3_deberta"]), f"{o4['oracle_3_acc']*100:.2f}%", "同源 DeBERTa 互補空間 +20 筆（主要來自 M18 獨對 16 筆）"],
            ["四模型（+M10）Oracle 上限", str(o4["oracle_4_with_m10"]), f"{o4['oracle_4_acc']*100:.2f}%", "納入異質 SBERT+XGBoost 後上限再大增 +33 筆"],
            ["僅 M10 答對（三 DeBERTa 全錯）", str(o4["only_m10_correct_when_all_3_deberta_wrong"]), f"{o4['only_m10_correct_when_all_3_deberta_wrong']/660*100:.2f}%", "直接量化異質語意向量模型的獨特誤差結構"],
            ["四模型全部答錯", str(o4["all_4_wrong"]), f"{o4['all_4_wrong']/660*100:.2f}%", "較三 DeBERTa 全錯 82 筆大幅降至 49 筆"],
        ],
        font_size=8.4,
    )

    add_figure(
        doc,
        FIGURES_DIR / "03_m20_diverse_lr_coefficients.png",
        "圖 6：M20-Diverse 第二層 Multinomial Logistic Regression（C=0.05，OOF 訓練）學習到之 4×16 類別權重係數熱力圖。",
        width_in=6.5,
    )
    add_body(
        doc,
        "由係數熱力圖可見，第二層 LR 並非單純平均三個 DeBERTa：在四個目標類別上，對角線（各模型同類機率）皆學出穩定正權重，且對 M10 賦予實質正向權重（特別是在輔助區分 NO 與單向蘊含邊界時），搭配強 L2 正則（C=0.05）有效避免小資料集過擬合。"
    )

    # ================= SECTION 9: HYPERPARAM & STABILITY =================
    add_h1(doc, "九、OOF 超參數搜尋與穩定度分析")
    add_body(
        doc,
        "針對所有 M20 變體，我們在 5-fold Pair-aware OOF 上系統性搜尋 C ∈ {0.01, 0.05, 0.1, 0.3, 1.0, 3.0, 10.0} 與 class_weight ∈ {None, balanced}（共 14 組 × 8 變體 = 112 組巢狀 5 折交叉驗證）。結果顯示："
    )
    add_bullet(doc, "所有 8 個 M20 變體在 OOF 上一致選擇 class_weight=None；加入 balanced 反而提高 NO 誤報率並降低整體 Weighted F1。", "類別權重結論：")
    add_bullet(doc, "未經溫度校準的原始機率過於尖銳，OOF 自動選出強正則（C=0.05 或 0.1）以壓抑極端機率；經 Temperature Scaling 後機率分布平緩，OOF 才允許較大 C（M20-Diverse-Cal 選 C=3.0），但加入 20 維特徵（M20-Extended-Cal）時仍自動收斂回強正則 C=0.05。", "正則強度與機率校準交互作用：")
    add_bullet(doc, "M20-Diverse 在 5 個 OOF fold 間的 Weighted F1 標準差僅 0.0033（全場最穩），且第二層 LR 跨 5 組 random seeds（42, 100, 2024, 2025, 2026）標準差為 0.0000（凸優化完全收斂一致）。", "跨折與多種子穩定度：")

    # ================= SECTION 10 & 11: FINAL DECISION & LIMITATIONS =================
    add_h1(doc, "十、最終研究判斷與競賽部署建議")
    add_bullet(doc, "M20-Diverse（M15 + M16 + M18 + M10 + OOF L2 Logistic Regression, C=0.05）在 Official Dev 上取得最佳綜合表現：Weighted F1 0.8590（+1.09 pp）、Macro F1 0.8412（+1.26 pp）、SoftCons 91.34%（+2.53 pp）、HardCons 87.00%（+1.81 pp）、Log Loss 0.4845（-60.7%），且 5 折 OOF 變異最小（std=0.0033）、管線最簡潔（不依賴 WordNet 與額外 SVM 校準），建議作為正式提交主模型。", "正式競賽推薦主模型（M20-Diverse）：")
    add_bullet(doc, "M20-Extended-Cal（Temp-Scaled Core + M10 + 校準 M06, C=0.05）在 5-fold OOF（0.8383）與 Official Dev Weighted F1（0.8592）、Macro F1（0.8415）與 NO F1（0.7022）皆創全場最高，適合在正式報告中作為完整異質擴充＋機率校準的消融高峰對照。", "最高分消融對照（M20-Extended-Cal）：")
    add_bullet(doc, "若需最簡潔、零第二層訓練成本的集成基準，M19-C（M15+M18 等權，W-F1 0.8506）與 M19-D（三模型等權，HardCons 85.92%、Log Loss 0.9827）皆已穩定優於最強單模型 M15。", "輕量級集成基準（M19-C / M19-D）：")

    add_h1(doc, "十一、資料限制、技術差異揭露與解讀注意事項")
    add_bullet(doc, "本次 5-fold OOF DeBERTa 訓練於 RTX 5070 Ti 啟用 BF16 autocast（原單折報告為 FP32），造成 Fold 0 OOF 分數與原單折記錄相差約 1.5–2.2 pp；但 Official Dev 評估完全使用原始凍結的 FP32 checkpoint（100% 吻合原報告），且所有超參數仍嚴格由 OOF 零洩漏選出。", "精度差異透明揭露：")
    add_bullet(doc, "目前基礎 DeBERTa 5-fold OOF 使用單一隨機種子（seed=42）；第二層 LR 雖已驗證 5-seed 完全一致且 5 折標準差僅 0.0033，但若時間允許仍建議補跑多組 seed 的基礎模型 OOF 進一步驗證。", "基礎模型單一種子限制：")
    add_bullet(doc, "Official Development（660 筆）已在 M01–M18 開發過程中被多次檢視，雖本次 M19/M20 嚴格不在 Dev 上調參，但最終泛化能力仍須以 2027 年 1 月官方釋出的隱藏測試集（Official Test Set）為準。", "Official Dev 非最終隱藏測試集：")
    add_bullet(doc, "外部預訓練來源（MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli 含 MultiNLI/FEVER-NLI/ANLI，以及 all-MiniLM-L6-v2）皆須於 CodaBench 提交之 description.txt 與正式論文中完整揭露。", "外部預訓練資源揭露：")

    # ================= APPENDIX =================
    add_h1(doc, "附錄 A：本次整合與產出檔案清單")
    add_styled_table(
        doc,
        ["檔案名稱", "所在路徑", "用途"],
        [
            ["step1_extract_dev_logits.py", "M19_M20_Ensemble/", "自凍結 M15/M16/M18 checkpoint 抽取並驗證 Official Dev 正反向 logits"],
            ["step2_generate_oof.py", "M19_M20_Ensemble/", "建立統一 5-fold Pair-aware OOF（M10、校準 M06、M15/M16、M18）"],
            ["step3_run_m19_phase2_and_m20.py", "M19_M20_Ensemble/", "執行 M19 Phase 2、Temperature Scaling 與 M20 全變體 OOF 選模與評估"],
            ["step4_deep_error_diagnosis.py", "M19_M20_Ensemble/", "深度錯誤診斷、配對類別拆解、4 模型 Oracle 分析與 M01–M20 進展圖"],
            ["all_m19_m20_final_comparison.csv", "outputs/tables/", "M15–M20 全部 24 組實驗統一指標對照表"],
            ["m20_diverse_flips_vs_m15_detailed.csv", "outputs/tables/", "M20-Diverse 相較 M15 之 21 筆逐筆修正／退化明細"],
            ["G15_M20_Diverse_Dev_Track1.zip", "outputs/codabench_submission/", "可直接上傳 CodaBench Development Phase 的驗證通過 ZIP"],
            ["description.txt", "outputs/codabench_submission/", "符合 SemEval 規則揭露之英文系統說明檔"],
        ],
        font_size=8.2,
    )

    doc.save(str(DOCX_PATH))
    print(f"Successfully built DOCX report -> {DOCX_PATH} ({DOCX_PATH.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
