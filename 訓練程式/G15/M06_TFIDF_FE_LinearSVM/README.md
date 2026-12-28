# M06 – TF-IDF + Feature Engineering + Linear SVM
DiCo-NLI 英文 Track 1，CPU 即可。與 M02 比較人工特徵工程效果，39 個人工特徵與 M05 完全相同（38 個逐對特徵、1 個共用 TF-IDF cosine）。需要本地 WordNet。
從 SemEval2 上層 VS Code PowerShell 執行：
```powershell
.\.venv\Scripts\python.exe -m pip install -r .\M06_TFIDF_FE_LinearSVM\requirements.txt
.\.venv\Scripts\python.exe -m nltk.downloader wordnet
.\.venv\Scripts\python.exe .\M06_TFIDF_FE_LinearSVM\train_m06.py
```
若 M05 已安裝 NLTK 並下載 WordNet，直接執行最後一行即可。
### 實驗規劃
2 ngram × 2 min_df × 6 C × 2 class_weight × 2 feature_weight = 96 組。首先用 M02 最佳特徵設定、FE weight=0.25 做 6 個 C 的探查，這 6 組納入總網格；無重複。LinearSVC 使用 L2、squared hinge loss、dual=auto、tol=1e-4；上限 20000，未收斂自動以 100000 重試，仍未收斂者不選為最佳。不存在逐 Epoch Early Stopping。
相同 M01–M05 單折 StratifiedGroupKFold seed=42（並非五折平均）。選擇內部 validation Weighted F1，並列 HardCons、SoftCons、較小 C；最後重新 fit 完整 train。官方 dev 不參與模型選擇。WordNet 詞義關係僅視為語意線索，不等價於確定邏輯蘊含。
特徵的標準化與共用 TF-IDF cosine 矩陣只在內部 train 擬合；人工特徵按 feature_weight/sqrt(feature_count) 縮放後與稀疏 TF-IDF 拼接。pair_id 只用於切分及評估。未使用 PhrasIS 或 LLM。
### 輸出
outputs/：完整搜尋、C 曲線、混淆矩陣、分類與一致性指標、原始人工特徵與係數、競賽提交檔、模型字典 m06_feature_svm.joblib。圖表米色，220 DPI。
LinearSVC 輸出 decision margin 而不是機率，日後若使用 soft voting 必須做校準。SoftCons/HardCons 為本地評分，未用官方 scorer 交叉驗證。
正式測試：
```powershell
python train_m06.py --predict data/test.csv --output outputs/test_submission.csv
```
只做靜態檢查，未代跑訓練。再次執行會更新同名 outputs。
