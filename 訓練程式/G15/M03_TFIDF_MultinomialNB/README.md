# M03 – TF-IDF + Multinomial Naive Bayes
英文 Track 1；Python 3.11；CPU 即可。資料已在 data/。
在 SemEval2 上層 VS Code 終端執行：
```powershell
.\.venv\Scripts\python.exe .\M03_TFIDF_MultinomialNB\train_m03.py
```
若使用單獨資料夾且尚未建立環境：
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe train_m03.py
```
### 實驗
96 組包含初始 8 組 alpha 掃描，去重後依序執行。MNB 直接估計條件機率與先驗，不使用 SGD、Epoch、Early Stopping 或求解器迭代。alpha 控制平滑（避免零機率）；fit_prior=True 估計類別先驗，False 使用均等先驗，並非 balanced class weight。
與 M01/M02 相同的單折 StratifiedGroupKFold(seed=42) 內部驗證切分；不是五折平均。以 validation Weighted F1 為主，同分再比較 HardCons、SoftCons、較大 alpha。官方 dev 不參與參數搜尋。只用 text1/text2 訓練，識別碼僅用於切分與評估。依 alpha 曲線及 F1 gap、Log Loss 診斷過擬合風險，不將 alpha 當成時間或 epoch。
最佳參數重 fit 全部官方 train，最後評估 official dev。SoftCons/HardCons 為本地准則，未與官方 scorer 核對。MNB 的 predict_proba 是模型後驗機率，不保證校準良好。
所有結果在 outputs/，含米色背景 PNG、最佳參數及提交檔。再次執行會改寫同名結果。
正式測試資料釋出後：
```powershell
python train_m03.py --predict data/test.csv --output outputs/test_submission.csv
```
本專案僅做原始碼語法與靜態檢查，未實際訓練、評分或生成模型。
