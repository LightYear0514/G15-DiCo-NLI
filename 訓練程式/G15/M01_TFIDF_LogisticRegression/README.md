# M01 – TF-IDF + Logistic Regression
SemEval-2027 Task 2 DiCo-NLI · Track 1 (English)

## VS Code 執行
在 VS Code 開啟本資料夾（M01_TFIDF_LogisticRegression），於終端機執行。
建議 Python 3.11（或與 requirements.txt 相容的其他 Python 3 版本）。

Windows：
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe train.py
```
Linux / macOS：
```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python train.py
```

資料已置於 data/；不需要下載語言模型、GPU 或 API。再次執行會更新 outputs/ 內的檔案。
如果已有相容套件，可直接執行 python train.py。

## 實驗方法
- 僅使用 text1、text2 當作輸入；分開 TF-IDF 向量化以保留順序。
- Word unigram + bigram，保留所有停用詞；TF-IDF 僅於 train 上 fit。
- Logistic Regression（lbfgs，C=1.0，max_iter=2000，seed=42），四類機率預測。
- 本次未使用開發集調整超參數、未加入人工特徵，維持 M01 baseline 定義。
- 識別碼只用於切分稽核、結果聯結、提交和一致性評估，絕不當作預測特徵。
- SoftCons 與 HardCons 為依照官方公開定義的本地實作，排除 NEGATIVE_OTHER gold，逐可逆配對計算一次；未使用官方 scorer 核對。
- 官方原始碼及 scorer： https://github.com/ilopezgazpio/SemEval-2027-Task-2-DiCo-NLI
- 官方 scorer 取得後，可在其 repo 根目錄使用 python -m evaluation_functions --gold <本資料夾>/data/dico_nli_dev_track1_reference.csv --predictions <本資料夾>/outputs/dev_submission.csv --output-dir <本資料夾>/outputs/official_scores。

## 產出
- outputs/models/m01_model.joblib：已訓練的完整 Pipeline（TF-IDF 與 LR）。
- outputs/metrics.json：訓練與開發集指標及執行時間。
- outputs/dev_submission.csv：官方格式兩欄 instance_id,label。
- outputs/tables/：各分數及分類報表、混淆矩陣、錯誤樣本、預測機率、雙向配對評估。
- outputs/figures/：五張米色背景 PNG（220 dpi）。

## 正式測試資料釋出後
CSV 至少需要 instance_id、text1、text2 欄位，模型完成訓練後執行：
```bash
python train.py --predict data/test.csv --output outputs/test_submission.csv
```
此命令只根據每筆文字自身預測，不要求標籤或反向 ID。

## 本次實測
Train Accuracy 96.15%；Dev Accuracy 49.09%；Dev Weighted F1 47.86%；Dev Macro F1 44.95%；Dev SoftCons 86.28%；Dev HardCons 51.99%。
Train 和 Dev 的差距顯示過擬合風險；不應把一致性高直接解讀成分類能力高。後續模型可用相同開發集比較。
