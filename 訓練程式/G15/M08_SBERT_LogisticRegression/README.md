# M08 – Sentence-BERT + Logistic Regression (SGDClassifier)
DiCo-NLI Track 1 English。固定 sentence-transformers/all-MiniLM-L6-v2 的 revision c9745ed1d9f207416be6d2e6f8de32d1f16199bf，模型為英文 384 維句向量模型，首次執行須從 Hugging Face 下載，後續使用本地快取，不使用付費 API 或 LLM。
## VS Code PowerShell
從 SemEval2 上層執行：
```powershell
.\.venv\Scripts\python.exe -m pip install -r .\M08_SBERT_LogisticRegression\requirements.txt
.\.venv\Scripts\python.exe .\M08_SBERT_LogisticRegression\train_m08.py
```
預設 auto（PyTorch 偵測可用 CUDA 則用 CUDA，否則 CPU），可加 --device cpu 或 --device cuda，也可設定 --batch-size 32。CUDA 需已安裝相容的 PyTorch。Encoder 凍結，只訓練 CPU SGDClassifier。
## 方法
兩段文字分別以共享 encoder 取得 L2 正規化 384 維向量 u、v，拼接 [u,v,u-v,abs(u-v),u*v]（逐元素乘法）為 1920 維。沒有 TF-IDF 或 WordNet 人工特徵。方向差保留順序。固定分組切分 seed=42，官方 train 一次編碼並儲存 embedding cache（凍結 encoder 不做任何 fit）；內部 train/validation 依切分使用，正式 dev 僅於參數確定後編碼。instance_id/pair_id 只作切分與評估，不作模型特徵。快取以模型 revision、原文及順序雜湊驗證，可用 --no-cache 重新編碼。
4 alpha × 3 eta0 × 2 class_weight = 24 個組合，全部 80 epochs，不使用 early stopping，第一組 probe 含在網格。以 validation Weighted F1（同分較低 loss）選擇最佳參數與 epoch，重訓完整 train。方向一致性與前面組別相同本地評分，尚未官方 scorer 交叉核對。
## 產出
outputs/ 內有 figures 米色圖表、tables 逐 epoch 記錄與參數排名、train/dev consistency、分類報告和錯誤樣本、dev_submission.csv、models/m08_sbert_lr.joblib（分類器與 encoder 版本/特徵設定）、cache/train_embeddings.npz 與 dev_embeddings.npz（不含標籤）。後續 M09–M11 可以使用相同模型、資料順序與規格的 embeddings，避免重新下載/編碼。
分類器的向量區塊平均絕對係數只是模型參數大小，不等於因果影響。
正式測試：
```powershell
python train_m08.py --predict data/test.csv --output outputs/test_submission.csv --device cpu
```
本專案只進行程式語法、參數網格及合成向量方向檢查，未下載模型、未代跑訓練。每次執行會更新同名 outputs。
