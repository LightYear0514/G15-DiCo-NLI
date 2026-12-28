# M09 – Sentence-BERT + Linear SVM
DiCo-NLI 英文 Track 1。本模型與 M08 固定相同的 all-MiniLM-L6-v2 revision（c9745ed1d9f207416be6d2e6f8de32d1f16199bf），384 維向量，融合 [u,v,u-v,abs(u-v),u*v] 成 1920 維。Encoder 冷凍，不微調、不使用付費 API。與 M08 比較分類器、與 M02 比較文字特徵。
## VS Code 執行
從 SemEval2 上層 PowerShell：
```powershell
.\.venv\Scripts\python.exe -m pip install -r .\M09_SBERT_LinearSVM\requirements.txt
.\.venv\Scripts\python.exe .\M09_SBERT_LinearSVM\train_m09.py
```
M08 已裝 sentence-transformers 可直接執行最後一行。預設 auto 選擇 CUDA（可用時）或 CPU；可用 --device cpu 或 --batch-size 32。第一次缺少模型/快取需網路下載。
## Cache
自動檢查本模型 outputs/cache 的 train_embeddings.npz 和 dev_embeddings.npz，再檢查同層 M08_SBERT_LogisticRegression/outputs/cache；只有文字順序、模型 revision、signature、384 維與 dtype/有限數值一致時才復用，並複製到 M09 自己的 cache。若不符合則重新編碼。--no-cache 禁用讀取/寫入快取。official dev 僅於模型選定後編碼或讀取其 cache。
## 實驗
10 C × 2 class_weight = 20 個組合。初始 10 個 C 探查納入網格，不重複。LinearSVC L2 squared_hinge loss、dual=auto、tol=1e-4，求解上限 20000，未收斂重試 100000；仍未收斂排除選擇。無 Epoch / Early Stopping。依 C 曲線分析泛化差距。固定單折分組切分 seed=42，不是五折平均。以 validation Weighted F1 選擇，並列 HardCons、SoftCons、較小 C。最佳參數重訓全部官方 train；dev 不參與搜尋。ID 不作為模型輸入。
## 輸出
outputs/ 的 figures 為米色 220 DPI 圖表、tables 為搜尋與分類報告、預測與錯誤等。m09_sbert_svm.joblib 保存分類器及模型/特徵規格（Encoder 在 HF 本地 cache，可再下載）。Decision Margin 不是機率，日後 soft voting 需校準。嵌入區塊係數大小不代表因果重要性。SoftCons/HardCons 為本地評分，尚未使用官方 scorer 核對。
正式測試：
```powershell
python train_m09.py --predict data/test.csv --output outputs/test_submission.csv --device cpu
```
本專案只做語法、網格、M08 特徵一致性與合成向量檢查；未下載模型、未代跑訓練。
