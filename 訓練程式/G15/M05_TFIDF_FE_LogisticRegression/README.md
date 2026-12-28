# M05 – TF-IDF + Feature Engineering + Logistic Regression (SGDClassifier)
只做 DiCo-NLI 英文 Track 1。延續 M01 SGD 版本的 log_loss、分組切分 seed=42、80 epochs、以內部 validation Weighted F1 選擇最佳參數與 epoch、再用完整官方訓練集重訓。96 組去重後每組完整跑 80 epochs，第一組 probe 也算在內；不使用 early stopping。
在 SemEval2 上層 VS Code PowerShell：
```powershell
.\.venv\Scripts\python.exe -m pip install -r .\M05_TFIDF_FE_LogisticRegression\requirements.txt
.\.venv\Scripts\python.exe -m nltk.downloader wordnet
.\.venv\Scripts\python.exe .\M05_TFIDF_FE_LogisticRegression\train_m05.py
```
WordNet 是英文詞彙知識庫；需在本地先下載。沒有 WordNet 會清楚報錯，不會靜默省略。沒有使用 LLM，也不使用 PhrasIS。WordNet 義項關係只是一種啟發式訊號，不保證整個短語的邏輯蘊含。
## Feature Engineering
38 個逐對人工特徵 + 1 個共用 TF-IDF cosine（程式印出實際數量）。包含長度/方向差、Jaccard/Dice、涵蓋率、字元序列、否定詞、量詞、數字及 WordNet 同義/上下位/反義訊號。
每組 TF-IDF、共用 cosine vectorizer、StandardScaler 僅在內部 train fit；官方 dev 只於最後轉換和評估。標準化特徵乘 feature_weight/sqrt(feature_count) 之後與稀疏 TF-IDF 合併。CSV 的 pair_id 只在分組與評估使用，不進入模型。
## 輸出
outputs/ 包含 96 組網格與逐 epoch 紀錄、probe 曲線、最佳參數與曲線、混淆矩陣、final_metrics、方向一致性、預測/錯誤及 official format dev_submission.csv。人工特徵與係數絕對值另外輸出供檢查，係數強度不代表因果重要性。圖片米色背景 220 DPI。模型 m05_feature_lr.joblib 保存 vectorizers、scaler、classifier、設定及人工特徵欄名。
SoftCons/HardCons 為本地評分，未與官方 scorer 核對。再次執行更新同名結果。
正式測試：
```powershell
python train_m05.py --predict data/test.csv --output outputs/test_submission.csv
```
本專案只做靜態語法與網格檢查，不代跑訓練。
