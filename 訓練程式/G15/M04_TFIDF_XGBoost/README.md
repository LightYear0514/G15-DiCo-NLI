# M04 – TF-IDF + XGBoost
Track 1 English，CPU hist；Python 3.11。資料已包含在 data/。
從 SemEval2 上層 VS Code PowerShell 執行：
```powershell
.\.venv\Scripts\python.exe -m pip install -r .\M04_TFIDF_XGBoost\requirements.txt
.\.venv\Scripts\python.exe .\M04_TFIDF_XGBoost\train_m04.py
```
首次訓練預設 48 組，每組完整 300 boosting rounds，使用 4 CPU threads。
若電腦較慢，可用 --threads 2 或 --rounds 100 先測試；正式實驗建議保留 300（縮短輪數會改變搜尋範圍）。程式不會使用 early stopping。多分類 gbtree 通常每輪四棵樹。
### 實驗方法
沿用 M01–M03 的單折 StratifiedGroupKFold (seed=42) 內部 train/validation，並非五折平均。官方 dev 只在最後評估。分開 fit TF-IDF text1/text2，ID 只用於分組及評估，不作為特徵。
先觀察 BASE 模型，然後搜尋其餘唯一參數組合。每組完整 fit 300 輪，記錄每輪 multiclass log loss；F1/Accuracy 在第 1、每 10 輪及最後一輪使用已訓練模型的前 r 輪計算，避免逐輪重訓。選擇最佳內部驗證 F1 檢查點，F1 同分時依 HardCons、SoftCons、較低 loss、較短輪數排序。過擬合警訊為驗證 loss 高於先前最低值 0.01 且 training loss 降低，連續五輪。警訊不代表強制停止或最佳輪數。
最佳參數及 round 重訓完整官方 train，再輸出 official dev 評估。SoftCons/HardCons 為本地公開定義實作，未與官方 scorer 核對。XGBoost softprob 為模型預測機率，非經校準保證。
outputs/ 產生米色圖、全部參數/輪數紀錄、錯誤分析、提交檔等。m04_xgboost.joblib 是含 vectorizer、classifier、labels、config 與 best_round 的字典，供未來集成。
正式測試資料：
```powershell
python train_m04.py --predict data/test.csv --output outputs/test_submission.csv
```
本專案只作原始碼語法與靜態檢查，尚未執行訓練。再次執行會更新同名 outputs。
