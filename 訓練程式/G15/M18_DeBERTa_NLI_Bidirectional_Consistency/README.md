# M18 — DeBERTa-v3-NLI + Bidirectional NLI + Consistency Loss
DiCo-NLI English Track 1，Group E 完整改良模型。M15 基準、M16 推論融合、M17 訓練一致性、M18 結合 M16 與 M17。
沿用 MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli 固定 revision 6f5cf0a2b59cabb106aca4c287eed12e357e90eb，保留 NLI encoder/pooler，替換成四分類 head。外部來源使用 MultiNLI、FEVER-NLI、ANLI，須在正式報告揭露及確認競賽規則。

## Training (與 M17 相同)
原始訓練樣本使用 CE。只對 gold 為 Equivalence、Forward 或 Backward 的訓練樣本交換文字，使用相同模型取得反向 logits。Forward <-> Backward，Equivalence 不變；NEGATIVE_OTHER 在可逆樣本中只是錯分機率座標，gold 為 NEGATIVE_OTHER 的樣本不計反向 JSD。
P=softmax(original logits)，Q=softmax(aligned reversed logits)，M=(P+Q)/2。
JSD(P,Q)=0.5*KL(P||M)+0.5*KL(Q||M)。
L=mean(CE)+lambda*sum(JSD of reversible rows)/original_batch_size。
兩分支都有梯度，log_softmax/logaddexp 計算；全負樣本 batch 一致性項為 0。不使用 reference 或 reverse_pair_id 作為模型輸入或反向查找；直接交換 text1/text2。lambda=0 跳過一致性計算。

## Inference (與 M16 相同)
每個樣本正反兩方向皆推論，無須知道標籤、pair_id 或 reverse_pair_id。三個可逆類別對齊，令 S=sum p(可逆三類)，R=sum q(可逆三類)，則
p_final(c)=(1-w)*p(c)+w*S*q(reverse(c))/R
R=0 退回 p；NEGATIVE_OTHER 保留原始機率。機率總和仍為 1，不強制負樣本對稱，不保證一致性或 F1 一定提升。

## VS Code / PowerShell
解壓到 SemEval2 根目錄（其他模型同層）：
```powershell
.\.venv\Scripts\python.exe -m pip install -r .\M18_DeBERTa_NLI_Bidirectional_Consistency\requirements.txt
.\.venv\Scripts\python.exe .\M18_DeBERTa_NLI_Bidirectional_Consistency\train_m18.py
```
首次下載約 369 MB NLI safetensors；沿用本地 Hugging Face cache，不依賴已訓練的 M15–M17 模型。預設 --device auto；建議 CUDA GPU。顯存不足時可指定 --batch-sizes 4 8（非原完整網格），或 --device cpu --threads 4（可能非常慢）。本地流程測試：--epochs 1 --batch-sizes 8 --consistency-weights 0.5 --reverse-weights 0.5（非正式分數）。

## Search and evaluation
lr 2e-5 / 3e-5 / 5e-5 × batch size 8 / 16 × lambda 0.1 / 0.5 / 1.0 = 18 個訓練配置。每組 8 epochs，總 144 訓練 epochs（未計最後重訓）。每 epoch 正向與反向各推論一次，重用這些機率測試 w=0.5 / 0.25 / 0.1，所以完整 54 配置，無須訓練 54 次。基準 lr=2e-5, batch=16, lambda=0.5, w=0.5 包含在網格內。
與 M15–M17 同固定 seed=42、AdamW、weight decay 0.01（bias/LayerNorm 除外）、warmup 10%、linear LR、gradient clip=1、max_length=128、FP32。
相同資料切分：2433 internal train、609 internal validation、660 official dev，無 pair_id 重疊。
每 epoch 記錄訓練 CE、JSD、weighted JSD、total objective 及融合後 train/val log loss、F1、Accuracy、SoftCons/HardCons。連續 2 epochs 驗證 log loss 高於先前最低點 0.01 且訓練 log loss 更低，標記過擬合（啟發式），不提前停止；依 validation Weighted F1、HardCons、SoftCons、較低 loss、較短 epoch 選最佳配置及 epoch。最佳設定重訓完整官方 train，再使用已選 w 評估官方 dev，其不參與參數搜尋。本地 SoftCons/HardCons 未與官方 scorer 核對。
同一最後模型另外輸出單向成績以隔離雙向融合效應；M15–M18 各自調參，若需嚴格同超參數消融，另外固定共同超參數。

## Outputs
outputs/figures：17 張米色 #F5EFE2 圖，包括原14張、2張 loss_components、1張 directional_ablation。
outputs/tables：54 組完整配置、逐 epoch 訓練指標、final_refit_loss_history.csv、directional_ablation.csv、正向/反向/融合機率及預測變更。
outputs/models/m18_deberta_nli_bidirectional_consistency：模型 weights、tokenizer、experiment.json（含 lambda、reverse_weight、fusion_method）；metrics.json、best_config.json、dev_submission.csv。
模型訓練完成後：
```powershell
python train_m18.py --predict data/test.csv --output outputs/test_submission.csv --device cpu
```
本次只完成靜態語法、資料分組、訓練/融合核心函式一致性及模擬搜尋流程測試，未下載模型、未實際訓練或測試 PyTorch 反向傳播。
