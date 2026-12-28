# M19 — Weighted Soft Voting (Phase 1)

DiCo-NLI English Track 1 集成實驗 Phase 1：整合凍結的 **M15**、**M16**、**M18** 基礎模型預測機率，執行預設固定權重與 Forward-only vs Bidirectional 消融實驗（**不在 Official Dev 上搜尋權重，避免資料洩漏**）。

## 目錄結構
- `data/`：共用訓練/開發集與 `internal_split.csv`
- `inputs/`：自 M15、M16、M18 抽出的 `dev_predictions.csv`、`best_config.json`、`metrics.json`、`experiment.json`
- `run_m19_phase1.py`：Phase 1 評估、消融、Oracle 互補性分析與出圖主程式
- `outputs/`：
  - `metrics.json`：完整量化指標與基準重現驗證
  - `dev_submission_*.csv`：對齊官方提交模板的預測檔
  - `tables/`：彙總表、各類別 Precision/Recall/F1、逐筆修正/退化清單、一致性配對明細、混淆矩陣、Oracle 互補分析
  - `figures/`：220 DPI 米色背景比較圖

## 執行方式
```powershell
python .\run_m19_phase1.py
```

## Phase 2 擴充預留
後續完成 Pair-aware K-fold OOF 與 raw logits 產生後，再進行：
- **M19-E（M19-3）**：僅使用 OOF 搜尋受限權重
- **M19-F（M19-4）**：於 OOF logits 擬合 Temperature Scaling 後套用至 Official Dev
