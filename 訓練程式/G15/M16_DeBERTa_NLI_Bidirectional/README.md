# M16 — DeBERTa-v3-NLI + Bidirectional NLI
DiCo-NLI English Track 1，Group E Directional Consistency Improvement。對照 M15：保持相同 NLI checkpoint、三類轉四類 head、訓練資料、CrossEntropy loss 和超參數搜尋；只改變推論階段。M17 才加入額外 consistency loss，M18 將結合兩者。

## 雙向機率融合
每個文字對 (A,B) 使用同一分類器推論兩次：(A,B) 的 p 與 (B,A) 的 q，不依賴任何 reference、reverse_pair_id、pair_id 或答案來判定該筆是否融合。
交換順序後，Equivalence 對應自身、Forward 對應 Backward、Backward 對應 Forward。
NEGATIVE_OTHER 在目前提供的 reference 中沒有可逆配對（train 478、dev 106），因此不宣稱它必然對稱，保留原始 p(NEGATIVE_OTHER)。令 S=sum p(三個可逆類別)，R=sum q(三個可逆類別)，對三個可逆類別 c：
p_final(c) = (1-w)*p(c) + w*S*q(reverse(c))/R
R=0 時退回原始 p；w=0 為單向；不保證硬一致性或正確率一定提升。
每個 epoch 對同一 checkpoint 計算 p 與 q，重複利用機率搜尋 w=0.5、0.25、0.1，不重複梯度訓練。
同一模型最終單向與雙向的結果與變更預測都另存，便於獨立觀察融合方法。

## Windows VS Code
將解壓後的資料夾放在 SemEval2 根目錄（其他模型同層）：
```powershell
.\.venv\Scripts\python.exe -m pip install -r .\M16_DeBERTa_NLI_Bidirectional\requirements.txt
.\.venv\Scripts\python.exe .\M16_DeBERTa_NLI_Bidirectional\train_m16.py
```
沿用 M15 的 MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli，固定 revision 6f5cf0a2b59cabb106aca4c287eed12e357e90eb，來源預先使用 MultiNLI、FEVER-NLI、ANLI；報告須揭露外部資料並確認競賽規則。第一次下載約 369MB safetensors；HF cache 可重用，但不依賴已訓練的 M15 權重。
預設 --device auto；GPU 記憶體不足可調 --batch-sizes 4 8 並記錄改變，CPU 可指定 --device cpu --threads 4。雙向推論計算量比單向多，建議 GPU。

## Parameter search
學習率 2e-5 / 3e-5 / 5e-5 × batch_size 8 / 16 = 6 組訓練設定；每組 8 epochs，共 48 訓練 epochs（最後重訓不計）。反向權重 0.5 / 0.25 / 0.1 共 18 組訓練+推論配置，復用每 epoch 的機率而非訓練 18 次。基準 lr=2e-5, batch=16, w=0.5；固定 AdamW，weight_decay=0.01（bias / LayerNorm 不衰減）、warmup=10%、LR 線性衰減、gradient clipping=1、max_length=128、seed=42。
相同分組切分：2433 internal train、609 internal val、660 official dev。每 epoch 觀察融合後 log loss / weighted F1 / accuracy / consistency。連續 2 epochs 驗證 loss 超過先前最低點 0.01 且訓練 loss 更低則標記（啟發式），不提早停止；依內部 validation weighted F1、HardCons、SoftCons、較低 loss、較短 epoch 選最佳。最後重訓完整官方 train 至最佳 epoch，再使用選好的 w 評估 official dev。官方 dev 不參與參數搜尋。SoftCons/HardCons 為本地評分，未核對官方 scorer。

## Outputs
outputs/figures：米色 #F5EFE2 共 15 張圖，其中 07_directional_ablation.png 比較同一模型正向與雙向。
outputs/tables：18 組搜尋排行、每 epoch 紀錄、directional_ablation.csv、錯誤分析、每筆正向/反向/融合機率及預測變更。
outputs/models/m16_deberta_nli_bidirectional：完整模型 weights、tokenizer、experiment.json（包含最佳 reverse_weight 及融合方法）。
outputs/metrics.json、best_config.json、dev_submission.csv 等。
模型訓練完畢後，可在資料夾內執行：
```powershell
python train_m16.py --predict data/test.csv --output outputs/test_submission.csv --device cpu
```
只進行靜態語法、資料切分、合成機率映射及融合邏輯測試；未下載模型或實際訓練。
