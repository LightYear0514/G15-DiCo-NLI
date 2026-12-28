# M15 — DeBERTa-v3-NLI Transfer Learning
DiCo-NLI English Track 1；Group D Transformer Fine-tuning；主要比較 M14 基礎 DeBERTa-v3 與 NLI 領域遷移學習。
使用 MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli，固定 Hugging Face revision 6f5cf0a2b59cabb106aca4c287eed12e357e90eb。
外部來源 checkpoint 已在 MultiNLI、FEVER-NLI、ANLI 上訓練。保留 encoder 與 pooler，移除三類 NLI classifier，重新初始化四類 DiCo-NLI classifier，再完整微調。三類舊標籤不直接映射四類新標籤。實驗報告須揭露外部 NLI 訓練資料來源；競賽外部資源規則另行確認。
共同編碼 [CLS] text1 [SEP] text2 [SEP]，保留順序，四類分類 head；完整微調全部 DeBERTa-v3 權重，而非 SBERT 凍結向量。僅使用 text1 / text2，不使用 pair_id、reference、instance_id 作為模型特徵。不需付費 API。

## Windows VS Code
解壓至 SemEval2 其他模型同層，在 SemEval2 根目錄執行：
```powershell
.\.venv\Scripts\python.exe -m pip install -r .\M15_DeBERTa_v3_NLI\requirements.txt
.\.venv\Scripts\python.exe .\M15_DeBERTa_v3_NLI\train_m15.py
```
第一次需網路下載 NLI checkpoint 的 safetensors 權重（約 369 MB），之後使用 Hugging Face 本地 cache；不共用 M08–M11 的 SBERT embedding cache。建議有 CUDA 的 GPU。預設 auto；可用 --device cpu --threads 4。若 GPU 記憶體不足，可用 --batch-sizes 4 8，但正式比較時需註明改變搜尋設定。模型微調較既有 SBERT 分類器耗資源，純 CPU 可能很慢。
來源與輸出皆為 safetensors。套件沿用 M14 的 PyTorch >=2.6，以保持共同環境。Tokenizer 使用 SentencePiece（use_fast=False）避免額外 fast tokenizer 轉換依賴。
若 --device auto 只能用 CPU，請先確認你的 PyTorch 安裝支援 CUDA。
本地流程試跑（非正式分數）：--epochs 1 --batch-sizes 8。仍搜尋三種學習率。

## Parameter search
學習率 2e-5 / 3e-5 / 5e-5 × batch_size 8 / 16 = 6 組。基準 lr=2e-5, batch=16 先跑；不重複計入網格。每組 8 epochs，共 48 epochs（不含最後重訓）。每組重新初始化同一預訓練模型及分類頭；AdamW、weight_decay=0.01（bias / LayerNorm 不衰減）、warmup=10%、linear schedule、gradient clipping=1、max_length=128，動態 padding，FP32，seed=42。
同 M01–M14 的 StratifiedGroupKFold seed=42 單折，內部訓練 2433、驗證 609、官方 dev 660。每 epoch 完整評估 loss、Accuracy、Weighted/Macro F1、一致性。連續 2 epochs 驗證 log loss 比先前最低值高 0.01 且訓練 loss 更低，標記過擬合警訊（啟發式，可能未出現）；不提前停止搜尋。依 validation Weighted F1、HardCons、SoftCons、較低 loss、較短 epoch 選最佳。重新載入預訓練模型，用完整官方 train 重訓最佳 epoch；LR schedule 保留完整搜尋 epoch 的 horizon，以相同相對訓練進度停止。官方 dev 僅在模型選定後推論及評估。SoftCons/HardCons 為本地評分，尚未核對官方 scorer。

## Outputs
outputs/figures：米色背景 14 張圖（基準與最佳組 loss/F1/Accuracy/Consistency/Gap，各 5 張，另參數排名、混淆矩陣、最終指標、類別表現）。
outputs/tables：每 trial 訓練紀錄、完整網格排名、各類分數、預測資訊、錯誤分析、配對一致性。
outputs/models/m15_deberta_v3_nli：完整微調 DeBERTa-v3 safetensors、tokenizer、config、experiment.json。
outputs/metrics.json、best_config.json、dev_submission.csv。
推論（模型訓練完成後，在模型資料夾內執行）：
```powershell
python train_m15.py --predict data/test.csv --output outputs/test_submission.csv --device cpu
```
注意：只完成靜態語法、參數網格、實際資料切分及合成過擬合邏輯檢查；未下載 DeBERTa-v3-NLI、未執行訓練或完整推論。
