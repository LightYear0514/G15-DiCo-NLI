# M17 — DeBERTa-v3-NLI + Consistency Loss
DiCo-NLI English Track 1，Group E Directional Consistency Improvement。M15 基準；M16 僅推論融合；M17 僅於訓練加入方向一致性損失，推論仍為單向；M18 結合兩法。
沿用 M15 的 MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli，固定 revision 6f5cf0a2b59cabb106aca4c287eed12e357e90eb，保留 NLI encoder 與 pooler，替換為 DiCo 四分類 head。外部來源使用 MultiNLI、FEVER-NLI、ANLI，正式報告應揭露來源並確認競賽規則。

## Consistency loss
原始標註樣本使用 CE。對 gold 為 Equivalence、Forward 或 Backward 的訓練樣本，交換 text1/text2，使用相同模型計算反向 logits；沒有新增反向 CE 監督樣本，不依賴 reference/reverse_pair_id 尋找或推論。
反向機率類別 perm：Forward <-> Backward；Equivalence 保持；NEGATIVE_OTHER 座標保留（僅表示這些可逆樣本的誤分類機率）。gold 為 NEGATIVE_OTHER 的樣本只有 CE，沒有 reverse JSD。
P = softmax(original logits)，Q = softmax(aligned swapped logits)，M = (P+Q)/2。
JSD(P,Q) = 0.5*KL(P||M) + 0.5*KL(Q||M)，KL 使用自然對數。
L = mean(CE) + lambda*sum(JSD of reversible rows)/original_batch_size。
JSD 使用 log_softmax/logaddexp 計算以提高數值穩定性，正反兩分支都保有梯度；全負樣本 batch 的 JSD 貢獻為 0。
lambda=0 時跳過 consistency forward（也不量測 JSD）。預設 lambda=0.1 / 0.5 / 1.0，不含 0 的基準已由 M15 提供。最終推論不交換或融合，與 M15 同樣分類流程。

## Windows VS Code
解壓至 SemEval2 根目錄（其他模型同層）：
```powershell
.\.venv\Scripts\python.exe -m pip install -r .\M17_DeBERTa_NLI_ConsistencyLoss\requirements.txt
.\.venv\Scripts\python.exe .\M17_DeBERTa_NLI_ConsistencyLoss\train_m17.py
```
第一次取得 NLI safetensors 約 369 MB；可沿用 HF cache 不須先跑 M15 或 M16。PyTorch >=2.6、SentencePiece；預設 auto，建議 CUDA GPU。若顯存不足可用 --batch-sizes 4 8；正式比較須註明變更。
快速流程測試非正式實驗：--epochs 1 --batch-sizes 8 --consistency-weights 0.5。

## Parameter search
lr 2e-5 / 3e-5 / 5e-5 × batch_size 8 / 16 × lambda 0.1 / 0.5 / 1.0 = 18 組，每組 8 epochs（144 個搜尋訓練 epochs，另有最後重訓）。先跑 lr=2e-5, batch=16, lambda=0.5 基準組，包含於網格，不重複。
其餘沿用 M15：AdamW、weight_decay 0.01（bias/LayerNorm 除外）、warmup 10%、linear LR、clip=1、max length=128、seed=42、FP32。每 trial 重新初始化同一 NLI checkpoint + 四分類 head。
相同內部 train 2433、val 609、官方 dev 660。每 epoch 評估原始方向的 log loss、weighted F1、Accuracy、SoftCons/HardCons；訓練額外記錄 CE、未加權 JSD、加權 JSD、總 objective。過擬合警訊：連續 2 epoch 驗證 log loss 高於之前最低點 0.01 且 train log loss 下降；不提前停止。選最佳 validation Weighted F1，次序 HardCons、SoftCons、較低 loss、較短 epoch。最佳設定完整重訓官方 train；官方 dev 不參與參數選擇。SoftCons/HardCons 為本地評分，未核對官方 scorer。
注意：搜尋比較可能比 M15 慢得多，因原始可逆樣本的反向分支也要反向傳播；減少 batch/權重候選為非完整搜尋。

## Outputs
outputs/figures：16 張米色背景 #F5EFE2 圖表，在 M15 的 14 張之外增加基準與最佳組的 loss_components，展示 CE、weighted JSD 及 total objective。
outputs/tables：18 組參數排行、每 epoch 資料、final_refit_loss_history.csv、預測機率、分類報告、錯誤分析。
outputs/models/m17_deberta_nli_consistency：完整 safetensors、tokenizer、experiment.json，保存 lambda 和訓練設定；best_config.json、metrics.json、dev_submission.csv。
推論（訓練完成後在模型資料夾內執行）：
```powershell
python train_m17.py --predict data/test.csv --output outputs/test_submission.csv --device cpu
```
本次僅進行靜態語法、資料切分、模擬 batch mask 及合成機率 JSD 數值檢查，未下載模型、未執行實際訓練或驗證 PyTorch 反向傳播。
