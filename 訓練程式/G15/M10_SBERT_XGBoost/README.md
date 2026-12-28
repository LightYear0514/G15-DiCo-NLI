# M10 – Sentence-BERT + XGBoost
DiCo-NLI 英文 Track 1。沿用 M08/M09 固定相同的 all-MiniLM-L6-v2 revision（c9745ed1d9f207416be6d2e6f8de32d1f16199bf），384 維向量，融合 [u,v,u-v,abs(u-v),u*v] 成 1920 維。Encoder 冷凍，不微調、不使用付費 API。
與 M08/M09 比較分類器，與 M04 比較文字特徵。
## VS Code PowerShell
從 SemEval2 上層執行：
```powershell
.\.venv\Scripts\python.exe -m pip install -r .\M10_SBERT_XGBoost\requirements.txt
.\.venv\Scripts\python.exe .\M10_SBERT_XGBoost\train_m10.py
```
已經安裝 XGBoost 與 sentence-transformers 者可直接執行最後一行。
Encoder 預設 auto（CUDA 可用時使用 CUDA，否則 CPU），可用 --device cpu 或 --batch-size 32。XGBoost 固定 CPU hist，--threads 控制 CPU threads。快取不足時首次需要 Hugging Face 網路下載。
## Embedding cache
本模型先驗證自己的 outputs/cache，再檢查同層 M08 與 M09 的 outputs/cache 中相同 split 的 embeddings；只有文字、順序、模型 revision、hash、維度、dtype、有限數值皆一致才復用，並複製到 M10 內。--no-cache 禁用快取。官方 dev 僅於參數及輪數確定後使用 cache 或編碼。
## 搜尋
3 max_depth × 2 learning_rate × 2 reg_lambda = 12 組，與 M04/M07 核心樹參數一致，純 SBERT 無 TF-IDF 參數。每組完整 300 rounds、關閉 early stopping，第 1 組探查含在總網格。每輪 log loss，第 1、每 10、最後一輪評估 F1/Accuracy/SoftCons/HardCons；選內部驗證 F1，同分依 HardCons、SoftCons、較低 loss、較短輪數。固定同一單折分組切分 seed=42；官方 dev 不參與模型選擇。最佳參數與輪數重訓官方 train。
可用 --rounds 100 快速檢查，正式實驗建議 300。--threads 4 為預設 CPU threads。
## 輸出
outputs/ 米色 PNG、完整參數搜尋及輪數紀錄、最佳參數、模型、預測、錯誤分析、提交檔。embedding_block_gain.csv 表示五個向量區塊的 total_gain 和占比，不代表因果影響。m10_sbert_xgboost.joblib 包含分類器與 encoder revision/標籤映射/融合方式。Encoder 權重可從 HF 本地 cache 讀取。不使用 PhrasIS，SoftCons/HardCons 為本地評分尚未官方核對。
正式測試：
```powershell
python train_m10.py --predict data/test.csv --output outputs/test_submission.csv --device cpu
```
只完成靜態語法、網格、M09 向量一致性與合成向量檢查；未下載模型或代跑訓練。
