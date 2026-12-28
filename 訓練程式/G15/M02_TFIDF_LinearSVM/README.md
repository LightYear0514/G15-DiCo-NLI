# M02 – TF-IDF + Linear SVM

不需要 GPU 或 API。Python 3.11 建議。資料已在 data/。
在 VS Code 開啟本資料夾，或從上層 SemEval2 執行：

```powershell
.\.venv\Scripts\python.exe .\M02_TFIDF_LinearSVM\train_m02.py
```

若單獨開啟本資料夾且尚無環境：
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe train_m02.py
```

96 組包含 8 組初始 C 掃描，無重複；每組皆求解至收斂或迭代上限，未收斂者重新以較高上限嘗試。仍未收斂者保留紀錄，但不選為最佳模型。以內部 validation Weighted F1 為主，同分比較 HardCons、SoftCons、較小 C。以 C 曲線與 Train–Validation F1 gap 分析過擬合風險，不能宣稱某個固定 epoch 過擬合。

資料切分沿用 M01：StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42) 的第一折為內部驗證集；其餘訓練，並非五折平均。官方 dev 不參與訓練或參數搜尋。ID 與反向配對資訊只用於資料切分和評估。

所有結果存到 outputs/，圖片米色背景。再次跑會更新同名檔案。
SoftCons/HardCons 依公開規則本地評估，尚未使用官方 scorer 交叉驗證。
LinearSVC 輸出 margin，並非機率。未來 soft voting 若使用 LinearSVC，需要另做機率校準，不能直接將 margin 當作機率。

正式測試 CSV 只需要 instance_id、text1、text2：
```powershell
python train_m02.py --predict data/test.csv --output outputs/test_submission.csv
```

本專案僅進行原始碼語法檢查，沒有執行訓練、產生分數或模型。
