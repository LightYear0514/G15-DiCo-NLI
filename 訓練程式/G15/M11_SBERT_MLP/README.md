# M11 — Sentence-BERT + MLP
DiCo-NLI 英文 Track 1。沿用 M08–M10 固定相同的凍結 all-MiniLM-L6-v2 revision（c9745ed1d9f207416be6d2e6f8de32d1f16199bf）。384 維 u/v 特徵融合 [u,v,u-v,abs(u-v),u*v] → 1920 維。MLP 使用 Linear、ReLU、Dropout、四類 logits；訓練 CrossEntropyLoss + AdamW，以 softmax 轉成機率。Encoder 不微調、不需要付費 API。

## VS Code PowerShell
解壓至與 M08–M10 同層資料夾，在 SemEval2 根目錄執行：
```powershell
.\.venv\Scripts\python.exe -m pip install -r .\M11_SBERT_MLP\requirements.txt
.\.venv\Scripts\python.exe .\M11_SBERT_MLP\train_m11.py
```
預設 --device auto，有 CUDA 使用 GPU，否則 CPU；可指定 --device cpu --threads 4。
--batch-size 為 SBERT 編碼 batch，MLP 訓練 batch 固定 64。第一次沒有快取或已下載的 encoder 須連網下載 Hugging Face 權重。

## Parameter search
12 組：隱藏層 (128,), (256,128), (512,256) × lr 0.0003 / 0.001 × dropout 0.1 / 0.3；AdamW weight_decay 0.0001 固定，seed=42。
基準 (256,128), lr=0.001, dropout=0.3 先完整跑 80 epochs，包含於 12 組，不重複。每組皆完整跑 80 epochs，不提前停止，逐輪評估 loss/Accuracy/F1/SoftCons/HardCons。連續 5 epochs 驗證 log loss 高於之前最低值 0.01 且訓練 loss 更低，標記過擬合警訊起點（啟發式）。
同樣固定 StratifiedGroupKFold 單折內部 train/validation，依驗證 Weighted F1、HardCons、SoftCons、較低 loss、較短 epoch 順序選最佳。以最佳設定及 epoch 重訓完整官方 train，之後才編碼與評估 official dev。SoftCons/HardCons 為本地評分，尚未用官方 scorer 核對。
--epochs 10 可作本地流程測試；正式使用預設 80，12 組共 960 epochs（未計最後重訓）。

## Cache
先查本模型，再查 M08、M09、M10 同層 outputs/cache；文字、順序、encoder revision、雜湊、向量 shape、dtype 及有限數值一致才複用，複製至自己的 outputs/cache。--no-cache 禁用讀寫快取。

## Outputs
outputs/figures 米色圖、outputs/tables 參數與每輪紀錄、混淆矩陣、錯誤分析、outputs/models/m11_sbert_mlp.pt (state_dict + 模型設定)、metrics.json、best_config.json、dev_submission.csv。
推論：在模型資料夾內：
```powershell
python train_m11.py --predict data/test.csv --output outputs/test_submission.csv --device cpu
```
本次只進行靜態語法、網格、向量與過擬合邏輯檢查；未執行實際神經網路訓練或模型下載。
