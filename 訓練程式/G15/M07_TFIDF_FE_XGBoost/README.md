# M07 – TF-IDF + Feature Engineering + XGBoost
DiCo-NLI 英文 Track 1。與 M04 比較特徵工程的效果、與 M05/M06 比較分類器差異。39 個人工特徵計算方法相同（38 個逐對特徵 + 1 個共用 TF-IDF cosine）。決策樹直接使用人工特徵原值，不額外搜尋 scaler 與特徵權重。保留 CSR 人工特徵明確零值，避免把「0 個否定詞」等資訊視為缺失。
## VS Code 操作
從 SemEval2 上層 PowerShell 執行：
```powershell
.\.venv\Scripts\python.exe -m pip install -r .\M07_TFIDF_FE_XGBoost\requirements.txt
.\.venv\Scripts\python.exe -m nltk.downloader wordnet
.\.venv\Scripts\python.exe .\M07_TFIDF_FE_XGBoost\train_m07.py
```
已完成 M04、M05 的套件安裝與 WordNet 下載者，直接執行最後一行即可。
### 搜尋與評估
使用對照 M04 的 48 組參數網格：ngram 2 × min_df 2 × depth 3 × LR 2 × reg_lambda 2；每組完整 300 boosting rounds、不使用 early stopping。第 1 組探查包含在網格（M04 最佳參數），無重複。每輪記錄 log loss，第 1、每 10、最後一輪記錄 F1/Accuracy/SoftCons/HardCons；以內部驗證 F1 優先，同分依 HardCons、SoftCons、較低 loss、較短輪數。過擬合警訊與 M04 相同，不強制停止。
同一分組切分 seed=42，官方 dev 不參與參數搜尋。WordNet 外部英語詞彙庫不使用 PhrasIS 或 LLM，詞彙關係只是訊號。TF-IDF 詞彙表、cosine 共用詞彙表只能 fit 內部 train，最終以全部 train 重訓。ID 僅用於分組/評估。
輸出包含米色 PNG、超參數/輪數、原始人工特徵、人工特徵 gain 分析、模型 m07_feature_xgboost.joblib（字典）、錯誤分析與提交檔。gain 是平均分裂增益，並不代表因果解釋。SoftCons/HardCons 為本地評分，未經官方 scorer 核對。
可用 --threads 2 或 --rounds 100 快速檢查（縮短輪數會改變正式搜尋範圍）。正式實驗建議 300 rounds。
```powershell
python train_m07.py --predict data/test.csv --output outputs/test_submission.csv
```
只做靜態檢查與合成矩陣 CSR 檢查，未執行模型訓練。再次執行更新同名 outputs。
