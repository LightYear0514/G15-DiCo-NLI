# G15 DiCo-NLI 實驗版本與執行規格

本文對照 [Checkpoint 3-1 簡報](G15-Checkpoint-3-1.pdf)、各組訓練紀錄及後續實驗。[完整設定與分數 JSON](experiment-configs.json) 收錄 M01～M18 的選定參數、Colab 設定、M19/M20 各候選組合與 Plus 消融。JSON 的分數以 0～1 表示，表格換算為百分比。程式依原有設定執行，JSON 供比對。

- [實驗環境](#實驗環境)
- [資料與執行準備](#資料與執行準備)
- [英文基準與原始模型](#英文基準與原始模型)
- [固定設定重跑](#固定設定重跑)
- [英文集成](#英文集成)
- [多語言實驗](#多語言實驗)
- [後續改進](#後續改進)

## 實驗環境

| 實驗 | 硬體或裝置紀錄 | 軟體及套件版本 |
| --- | --- | --- |
| M01～M07 | CPU 可執行 | Python 3.11 為建議版本，依各模型的 requirements 安裝 |
| M08～M10 | CPU | PyTorch 2.15.0+cpu、sentence-transformers 6.3.0 |
| M11 | CPU | PyTorch 2.15.0+cpu、sentence-transformers 5.7.0 |
| M12～M18 原始版 | 設定使用 CUDA | PyTorch 2.14.1+cu126、Transformers 4.57.3 |
| Colab RoBERTa 與加權版 | Tesla T4 | PyTorch 2.14.1+cu130、Transformers 4.56.2、scikit-learn 1.6.1、pandas 2.2.3 |
| Colab D/E 固定設定 | NVIDIA A100-SXM4-80GB | PyTorch 2.14.1+cu130、Transformers 4.56.2、FP32 |
| Group F 英文五折 DeBERTa | RTX 5070 Ti | CUDA 12.8、BF16 autocast，開發集使用原始 FP32 權重 |
| Colab 多語言 | GPU，四軌訓練使用 BF16 | 安裝指定 Transformers 4.57.3、sentencepiece ≥0.2 且 <1、safetensors ≥0.4.3 |

表中實測套件版本來自各次輸出紀錄及 Group F 報告。Python 3.11 與 Colab 安裝條件依程式說明列出。原始紀錄未完整保存作業系統、CPU 型號、RAM、Python 修訂版、驅動程式及所有套件版本。PyTorch 的 `+cu126` 和 `+cu130` 是套件建置標記。

### 安裝需求

[各模型目錄](../訓練程式/G15/) 的 `requirements.txt` 共用 pandas 2.2.3、NumPy 2.3.5、scikit-learn 1.8.0、Matplotlib 3.10.8。M01～M11 加用 joblib 1.5.3。XGBoost 模型要求 `xgboost>=2.1,<4`。M05～M07 使用 `nltk>=3.9,<4` 與 WordNet 3.0。M12～M18 要求 Transformers 4.57.3、safetensors ≥0.4.3，DeBERTa 另需 SentencePiece。完整依賴見 JSON 各模型的 `requirements`。

M08～M10 的實測 sentence-transformers 6.3.0 超出原始需求 `>=3.4,<6`。若要比對舊結果，請用獨立環境核對實測版本與向量快取，並保留實際安裝紀錄。M11 的 5.7.0 符合原範圍。[集成依賴](../訓練程式/requirements-ensemble.txt) 引用 M15 與 M10 的需求，另加 nltk、scipy、python-docx。

## 資料與執行準備

在儲存庫根目錄執行以下 PowerShell 指令。先建立獨立環境，取得指定版本的官方資料與評分程式。若已有官方資料庫，從 checkout 開始即可。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
git clone https://github.com/ilopezgazpio/SemEval-2027-Task-2-DiCo-NLI.git ../dico-official
git -C ../dico-official checkout --detach 2c3e909bfa263a583976d30e2f3fcfc43fedff20
python prepare_inputs.py ../dico-official
```

英文 Train 有 3,042 筆，Dev 有 660 筆。以 `pair_id` 分組，將 Train 切為 2,433 筆內部訓練及 609 筆驗證。選定設定後用完整 Train 重訓。Dev 的 Weighted F1 按類別樣本數加權。SoftCons 與 HardCons 以 277 組可反轉配對計算，分別檢查方向相容及兩題皆正確。四軌分數為四個賽道指標的等權平均。

各程式用 `instance_id` 對齊預測。交換短語時須交換正向與反向類別，等價類別維持原位。CP2 與後續程式的類別編號不同，合併前應按標籤名稱對齊。預設種子為 42。

### 預訓練權重

| 模型 | Hugging Face | 權重 revision |
| --- | --- | --- |
| M08～M11 | [sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) | `c9745ed1d9f207416be6d2e6f8de32d1f16199bf` |
| M12 | [google-bert/bert-base-uncased](https://huggingface.co/google-bert/bert-base-uncased) | `86b5e0934494bd15c9632b12f734a8a67f723594` |
| M13 | [FacebookAI/roberta-base](https://huggingface.co/FacebookAI/roberta-base) | `e2da8e2f811d1448a5b465c236feacd80ffbac7b` |
| M14 | [microsoft/deberta-v3-base](https://huggingface.co/microsoft/deberta-v3-base) | `8ccc9b6f36199bec6961081d44eb72fb3f7353f3` |
| M15～M18 | [MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli](https://huggingface.co/MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli) | `6f5cf0a2b59cabb106aca4c287eed12e357e90eb` |
| Colab 多語言 | [MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7](https://huggingface.co/MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7) | `b5113eb38ab63efdd7f280f8c144ea8b13f978ce` |

## 英文基準與原始模型

資料檢查可先執行 [Track1_EDA](../Colab記事本/SemEval_DiCo_NLI_Track1_EDA_Colab.ipynb)。Colab 先用字元 2～4-gram 分別編碼兩段短語，依序串接後交給 Logistic Regression（max_iter 2000）。RoBERTa 以 AdamW 微調 3 輪，學習率 2e-5、batch 16、最長 96 tokens、weight decay 0.01、前 10% 步數暖身後線性衰減。加權版將「其他關係」的交叉熵權重設為 1.5，其餘類別為 1。

| Colab 入口 | Weighted F1 | SoftCons | HardCons |
| --- | --- | --- | --- |
| [Baseline](../Colab記事本/SemEval_DiCo_NLI_Baseline_Colab.ipynb) | 51.98% | 90.61% | 60.29% |
| [NLI_RoBERTa](../Colab記事本/SemEval_DiCo_NLI_RoBERTa_Colab.ipynb) | 72.28% | 81.59% | 72.92% |
| [Weighted_Loss](../Colab記事本/G15_RoBERTa_Weighted_Loss.ipynb) | 72.41% | 77.26% | 69.31% |

### M01～M18 原始訓練

表中的模型編號連到可執行的中文註解版。M01～M07 使用詞級 TF-IDF，B 組加入 39 個人工特徵，特徵權重 1.0。C 組使用 384 維 SBERT 向量組成 1,920 維配對特徵。LR 使用 SGD 訓練。輪數及樹數為內部驗證選出的重訓設定。

| 程式 | 方法 | 選定設定 | Dev Weighted F1 |
| --- | --- | --- | --- |
| [M01](../訓練程式/G15/M01_TFIDF_LogisticRegression/train_tuned_commented.py) | TF-IDF + LR | 詞組 1–1，min_df 2，α 5e-06，η₀ 0.1，輪數 70 | 47.88% |
| [M02](../訓練程式/G15/M02_TFIDF_LinearSVM/M02_commented_verified.py) | TF-IDF + Linear SVM | 詞組 1–2，min_df 2，C 3.0，balanced | 45.05% |
| [M03](../訓練程式/G15/M03_TFIDF_MultinomialNB/train_m03_commented.py) | TF-IDF + Multinomial NB | 詞組 1–2，min_df 1，α 0.3，fit_prior False | 43.50% |
| [M04](../訓練程式/G15/M04_TFIDF_XGBoost/train_m04_commented.py) | TF-IDF + XGBoost | 詞組 1–1，min_df 2，深度 6，lr 0.1，λ 1.0，樹數 200 | 42.67% |
| [M05](../訓練程式/G15/M05_TFIDF_FE_LogisticRegression/train_m05_commented.py) | 人工特徵 + LR | 詞組 1–1，min_df 2，α 0.0001，η₀ 0.1，輪數 7，balanced | 62.93% |
| [M06](../訓練程式/G15/M06_TFIDF_FE_LinearSVM/train_m06_commented.py) | 人工特徵 + SVM | 詞組 1–2，min_df 1，C 1.0，balanced | 62.10% |
| [M07](../訓練程式/G15/M07_TFIDF_FE_XGBoost/train_m07_commented.py) | 人工特徵 + XGBoost | 詞組 1–1，min_df 2，深度 4，lr 0.05，λ 5.0，樹數 240 | 62.93% |
| [M08](../訓練程式/G15/M08_SBERT_LogisticRegression/train_m08_commented.py) | SBERT + LR | α 1e-05，η₀ 0.1，輪數 79 | 56.66% |
| [M09](../訓練程式/G15/M09_SBERT_LinearSVM/train_m09_commented.py) | SBERT + SVM | C 3.0 | 54.26% |
| [M10](../訓練程式/G15/M10_SBERT_XGBoost/train_m10_commented.py) | SBERT + XGBoost | 深度 4，lr 0.1，λ 1.0，樹數 300 | 63.37% |
| [M11](../訓練程式/G15/M11_SBERT_MLP/train_m11_commented.py) | SBERT + MLP | lr 0.001，輪數 63，隱藏層 [512, 256]，dropout 0.1 | 62.53% |
| [M12](../訓練程式/G15/M12_BERT_Base/train_m12_commented.py) | BERT-base | lr 3e-05，batch 16，5 輪 | 69.87% |
| [M13](../訓練程式/G15/M13_RoBERTa_Base/train_m13_commented.py) | RoBERTa-base | lr 3e-05，batch 16，6 輪 | 75.33% |
| [M14](../訓練程式/G15/M14_DeBERTa_v3_Base/train_m14_commented.py) | DeBERTa-v3-base | lr 5e-05，batch 8，7 輪 | 82.53% |
| [M15](../訓練程式/G15/M15_DeBERTa_v3_NLI/train_m15_commented.py) | DeBERTa-v3-NLI | lr 5e-05，batch 8，7 輪 | 84.81% |
| [M16](../訓練程式/G15/M16_DeBERTa_NLI_Bidirectional/train_m16_commented.py) | M15 類型 + 雙向 | lr 5e-05，batch 8，6 輪 | 84.24% |
| [M17](../訓練程式/G15/M17_DeBERTa_NLI_ConsistencyLoss/train_m17_commented.py) | NLI + JSD | lr 3e-05，batch 8，6 輪 | 82.68% |
| [M18](../訓練程式/G15/M18_DeBERTa_NLI_Bidirectional_Consistency/train_m18_commented.py) | NLI + JSD + 雙向 | lr 3e-05，batch 8，6 輪 | 83.15% |

D/E 組最長 128 tokens，AdamW、weight decay 0.01、暖身比例 0.1、梯度裁剪 1.0。搜尋上限 8 輪。M17/M18 的損失為交叉熵加 0.1 × JSD，僅對可反轉類別計算一致性損失。M16/M18 的雙向推論保留原順序「其他關係」機率，將其餘三類分別正規化、對齊方向後，以 0.5 / 0.5 融合，再乘回剩餘機率。

以 M15 為例，先安裝對應依賴，再執行原始搜尋與重訓。其他模型可將下列路徑換成表中連結的程式和同一目錄的依賴檔。M05～M07 另需執行 `python -m nltk.downloader wordnet`。M01～M04 請依上表連結使用目前的檔名。

```powershell
python -m pip install -r 訓練程式/G15/M15_DeBERTa_v3_NLI/requirements.txt
python 訓練程式/G15/M15_DeBERTa_v3_NLI/train_m15_commented.py
```

## 固定設定重跑

在 Colab 選 GPU，從第一格開始執行 [D 組記事本](../Colab記事本/G15_GroupD_Fixed_LR5e-5_B16_E7_Colab.ipynb) 或 [E 組記事本](../Colab記事本/G15_GroupE_M15-M18_Fixed_LR5e-5_B16_E7_Colab.ipynb)。兩組均固定學習率 5e-5、batch 16、7 輪、FP32。先記錄每輪內部驗證 F1，再用完整 Train 跑滿 7 輪。請保留 `comparison.csv`、`settings.json` 與驗證曲線。重跑紀錄的 `save_models` 為 false。

| 組別 | 模型 | Weighted F1 | SoftCons | HardCons |
| --- | --- | --- | --- | --- |
| D 組 | M12 | 72.53% | 76.17% | 69.31% |
| D 組 | M13 | 75.65% | 82.31% | 74.73% |
| D 組 | M14 | 82.57% | 86.28% | 81.95% |
| D 組 | M15 | 84.77% | 88.09% | 83.75% |
| E 組 | M15 | 84.77% | 88.09% | 83.75% |
| E 組 | M16 | 84.62% | 89.89% | 84.48% |
| E 組 | M17 | 83.90% | 87.36% | 83.03% |
| E 組 | M18 | 84.36% | 89.17% | 84.48% |

E 組只訓練兩次。M15/M16 共用交叉熵權重，M17/M18 共用加入 JSD 的權重。兩組各自比較單向與雙向推論。JSON 的 `fixed_e.settings.conditions` 依序為 JSD 係數、反向機率權重。固定版 M15 的 84.77% 與原始版的 84.81% 分屬兩次實驗。

## 英文集成

Group F 使用原始版 M15、M16、M18，另用 M10、M06 補充特徵。先取得這五個模型的原始輸出，或以各模型程式重新訓練。若已有組員的輸出，將 `--models` 後方改成包含五個模型資料夾的路徑。請保留以下檔案。

- M15、M16、M18 的 `outputs/models/` 權重與 tokenizer、`metrics.json`、`tables/dev_predictions.csv`，以及 M15 的 `tables/internal_split.csv`。
- M10 的 `best_config.json`、`tables/dev_predictions.csv` 和 `cache/train_embeddings.npz`、`cache/dev_embeddings.npz`。
- M06 的 `best_config.json` 及模型目錄中的 `train_m06.py`。

```powershell
python -m pip install -r 訓練程式/requirements-ensemble.txt
python prepare_inputs.py ../dico-official --models 訓練程式/G15
python 訓練程式/Track1_M19_Phase1/run_m19_phase1.py
python 訓練程式/Track1_M19_M20_GroupF/download_pretrained.py
python 訓練程式/Track1_M19_M20_GroupF/step1_extract_dev_logits.py
python 訓練程式/Track1_M19_M20_GroupF/step2_generate_oof.py
python 訓練程式/Track1_M19_M20_GroupF/step3_run_m19_phase2_and_m20.py
python 訓練程式/Track1_M19_M20_GroupF/step4_deep_error_diagnosis.py
python 訓練程式/Track1_M19_M20_GroupF/package_codabench_dev.py
```

Phase 1 比較固定權重。Group F 的 step1 取出開發集 logits，step2 以 StratifiedGroupKFold 按 `pair_id` 分五折，讓每筆訓練樣本都由未見過它的模型產生折外預測（OOF）。五折訓練中，M15 和 M16 共用同一條訓練軌跡，分別取第 7 輪與第 6 輪。M18 訓練 6 輪。M06 用每折內的三折分組驗證做 Platt 校準。step3 用 OOF 選參數，step4 分析錯誤。保留 `cache_oof/` 與 `outputs/` 供後續使用。

### M19 機率平均

權重依序為 M15 單向、M16 雙向、M18 雙向。以 0.05 為間距搜尋總和為 1 的權重組合。下表列固定組合與單模型對照，完整的校準、單向及雙向變體見 JSON 的 `group_f.m19_phase2`。

| 版本 | M15、M16、M18 | 答對 / 660 | Weighted F1 | SoftCons | HardCons |
| --- | --- | --- | --- | --- | --- |
| M19-A | 1.0、0.0、0.0 | 558 | 84.81% | 88.81% | 85.20% |
| Ref-M16 | 0.0、1.0、0.0 | 553 | 84.24% | 88.81% | 84.12% |
| Ref-M18 | 0.0、0.0、1.0 | 547 | 83.15% | 89.53% | 83.39% |
| M19-B | 0.5、0.5、0.0 | 555 | 84.52% | 88.09% | 84.48% |
| M19-C | 0.5、0.0、0.5 | 559 | 85.06% | 89.89% | 85.56% |
| M19-D | 1/3、1/3、1/3 | 558 | 84.93% | 89.89% | 85.92% |
| M19-2 | 0.5、0.25、0.25 | 556 | 84.60% | 88.81% | 85.20% |

### M20 堆疊分類

每個基礎模型輸出四類機率。Core 串接 M15、M16、M18，Diverse 再加入 M10，Extended 另加校準過的 M06。第二層用 Logistic Regression，在 OOF 上比較 C ∈ {0.01, 0.05, 0.1, 0.3, 1, 3, 10} 及是否採用 balanced 類別權重。Cal 版先對三個核心模型做溫度校準。下列選定設定均未加類別權重。

| 版本 | 特徵數 | C | 答對 / 660 | Weighted F1 | SoftCons | HardCons |
| --- | --- | --- | --- | --- | --- | --- |
| M20-Core | 12 | 0.1 | 554 | 84.05% | 91.34% | 85.56% |
| M20-Diverse | 16 | 0.05 | 566 | 85.90% | 91.34% | 87.00% |
| M20-Extended | 20 | 0.3 | 558 | 84.69% | 90.97% | 85.56% |
| M20-Core-Cal | 12 | 10.0 | 556 | 84.34% | 92.06% | 85.92% |
| M20-Diverse-Cal | 16 | 3.0 | 560 | 84.99% | 90.97% | 85.92% |
| M20-Extended-Cal | 20 | 0.05 | 566 | 85.92% | 90.25% | 86.28% |
| M20-Core-Fwd | 12 | 0.3 | 552 | 83.71% | 91.34% | 85.20% |
| M20-Core-AllBi | 12 | 0.1 | 554 | 84.05% | 91.34% | 85.56% |

英文提交採用 M20-Diverse，CodaBench Development 編號 1134071。M20-Extended-Cal 的開發集 F1 為 85.92%，M20-Diverse 的 HardCons 為 87.00%。

## 多語言實驗

### Colab 單模型與四軌比較

[Track4_Retrain](../Colab記事本/G15_M15_Multilingual_Track4_Retrain_Colab.ipynb) 使用 Track 4 的 18,252 筆資料。內部切分為 14,604 / 3,648 筆，學習率 2e-5、batch 8、排程 3 輪，選第 2 輪重訓。[All4_Inference](../Colab記事本/G15_DiCo_All4_Inference_Colab.ipynb) 需先掛載含已訓練權重的 Drive。

[Multilingual_Joint](../Colab記事本/G15_All4_Multilingual_Joint_LR5e-5_B16_E7_Colab.ipynb) 與 [Multilingual_Separate](../Colab記事本/G15_All4_Multilingual_Separate_LR5e-5_B16_E7_Colab.ipynb) 均採 5e-5、batch 16、7 輪、最長 128 tokens、BF16。聯合版用 26,829 筆去重資料訓練一個模型。分開版各軌使用 2,992、2,971、2,972、17,894 筆，訓練四個模型。每個模型用同一份權重分別做單向和雙向推論，反向權重為 0.5。

| 實驗 | Weighted F1 單向 / 雙向 | SoftCons 單向 / 雙向 | HardCons 單向 / 雙向 |
| --- | --- | --- | --- |
| Track 4 | 74.35% / 74.46% | 84.48% / 86.94% | 75.09% / 76.29% |
| 四軌聯合 | 76.88% / 76.79% | 86.15% / 88.19% | 77.89% / 78.84% |
| 四軌分開 | 79.25% / 78.95% | 84.54% / 86.90% | 79.05% / 79.95% |

### Group F 多語言集成

這一組將四軌原始訓練資料串接為 27,378 筆，沿用英文內部驗證的 `pair_id`。兩個模型均使用交叉熵加 0.1 × JSD、雙向融合權重 0.5、最長 128 tokens。以 CUDA 執行時採 BF16 autocast。實際批次為每次批量乘梯度累積次數。

| 模型 | 學習率 | 批量 × 累積 | 排程 / 重訓輪數 |
| --- | --- | --- | --- |
| [mDeBERTa-v3](https://huggingface.co/MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7) | 3e-5 | 32 × 1 | 5 / 3 |
| [XLM-R-large](https://huggingface.co/joeddav/xlm-roberta-large-xnli) | 1.5e-5 | 16 × 2 | 4 / 4 |

先完成英文 M20-Diverse。Group F 的多語言下載程式未鎖定 Hugging Face revision，重跑時請記錄實際取得的版本。下載兩個多語言權重和 `intfloat/multilingual-e5-base`，再執行下列流程。以本機的 `outputs/logits_cache/` 保存折外預測及向量。

```powershell
python 訓練程式/Multilingual_4Tracks/download_multilingual_models.py
python 訓練程式/Multilingual_4Tracks/download_e5_model.py
python 訓練程式/Multilingual_4Tracks/train_multilingual_joint.py
python 訓練程式/Multilingual_4Tracks/step2_fuse_and_package_4tracks.py
python 訓練程式/Multilingual_4Tracks/step3_generate_multilingual_m10_oof.py
python 訓練程式/Multilingual_4Tracks/step4_generate_multilingual_transformer_oof.py
python 訓練程式/Multilingual_4Tracks/step5_run_multilingual_m20_stacking.py
```

M19 和 M20 的 Track 1 都使用英文 M20-Diverse。M19 在 Track 2～4 平均兩個多語言模型校準後的機率，各占 50%。M20 用五折 OOF 選擇堆疊設定。候選方案另以 E5 向量搭配 XGBoost（300 棵樹、深度 4、學習率 0.1）提供特徵。Track 2 和 4 分軌訓練，Track 3 用聯合分類器。三軌的 C 依序為 0.01、0.01、0.05。Track 2 和 3 使用 balanced 並在分類後做雙向融合。Track 4 直接輸出分類結果。

## 後續改進

Plus 實驗沿用英文及多語言快取。M19+ 的 LogPool + SymTau 使用雙向 M15、M18、M10，權重為 0.30、0.55、0.15。M20+ 的 D + M06 採用 38 個特徵及 C = 0.02。多語言 JointWF1Hard 以 M19 為基準，Track 2～4 的堆疊占比分別為 0.3、0.3、1.0。

```powershell
python 訓練程式/M19_M20_Plus/step1_build_bidirectional_base_caches.py
python 訓練程式/M19_M20_Plus/step2_english_m19_m20_plus_ablations.py
python 訓練程式/M19_M20_Plus/step3_multilingual_all4tracks_plus.py
python 訓練程式/M19_M20_Plus/step4_generate_report_artifacts.py
python 訓練程式/M19_M20_Plus/step5_package_for_teammates.py
```

| 英文後續實驗 | Weighted F1 | SoftCons | HardCons |
| --- | --- | --- | --- |
| M19p_3_LogPool_SymTau | 85.74% | 90.61% | 86.28% |
| M20p_D_EquivLogitGate_LR | 86.15% | 94.58% | 89.17% |
| M20p_D_ExtM06_LR | 86.48% | 94.22% | 88.81% |

### 四軌開發集結果

| 組合 | ALL-4 F1 | SoftCons | HardCons |
| --- | --- | --- | --- |
| M19 四軌組合 | 80.09% | 88.49% | 81.98% |
| M20 四軌組合 | 79.89% | 88.81% | 82.15% |
| All4Tracks_M20Plus_PureEN_T1_Dev | 80.29% | 90.46% | 83.32% |
| All4Tracks_M20Plus_Best_Dev | 80.18% | 90.19% | 83.14% |
| All4Tracks_M20Plus_JointWF1Hard_Dev | 80.18% | 90.19% | 83.14% |

M19 四軌提交的 CodaBench Development 編號為 1134325。Plus 成績取自本機開發集。完整分軌結果及消融參數見 JSON 的 `group_f.multilingual`、`group_f.multilingual_variants` 和 `plus`。

### 重跑核對

先核對資料版本、模型 revision、分組、標籤順序與選定輪數。若分數有差異，請保留 `python --version`、`python -m pip freeze`、GPU 資訊與各次設定檔，確認是否使用同一批權重和快取。執行前請另存舊的輸出，避免同名檔案被覆寫。
