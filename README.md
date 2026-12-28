# G15 DiCo-NLI

SemEval 2027 Task 2 短語推論與方向一致性。輸入有順序的兩段短語，預測正向蘊涵、反向蘊涵、語意等價或其他關係。以 Weighted F1 評估分類，SoftCons 檢查兩個方向是否相容，HardCons 要求兩題都答對。

## 實驗版本與執行規格

[實驗規格說明](docs/EXPERIMENTS.md) 列出硬體與套件版本、模型權重、資料切分、訓練參數及重跑順序。[完整設定與分數 JSON](docs/experiment-configs.json) 收錄各版本和消融結果。

## 程式位置

| 目錄 | 內容 |
|---|---|
| [Colab記事本](Colab記事本/) | 11 份獨立記事本，涵蓋資料分析、基準、RoBERTa、D/E 組固定參數、四軌訓練與推論。 |
| [G15](訓練程式/G15/) | M01～M18。各模型目錄包含程式、套件需求及實驗說明。 |
| [Track1_M19_Phase1](訓練程式/Track1_M19_Phase1/) | 英文 M19 固定權重比較。 |
| [Track1_M19_M20_GroupF](訓練程式/Track1_M19_M20_GroupF/) | 五折折外預測、M19 加權平均、M20 堆疊分類及錯誤分析。 |
| [Multilingual_4Tracks](訓練程式/Multilingual_4Tracks/) | 多語言模型、四賽道集成與提交。 |
| [M19_M20_Plus](訓練程式/M19_M20_Plus/) | CP3-1 後續改進，使用既有快取做英文與多語言消融。 |

## Colab

在 Google Colab 開啟所需的 ipynb，從第一個儲存格開始執行。微調模型時請使用 GPU。四軌各自訓練與聯合訓練有各自的記事本。推論記事本需要已有的訓練權重，請依記事本設定掛載 Drive。儲存庫中的記事本已清除執行輸出。

## 本機執行

以下指令在儲存庫根目錄執行。先取得官方資料及評分程式，使用本次實驗的資料版本。

```powershell
git clone https://github.com/ilopezgazpio/SemEval-2027-Task-2-DiCo-NLI.git ../dico-official
git -C ../dico-official checkout --detach 2c3e909bfa263a583976d30e2f3fcfc43fedff20
python prepare_inputs.py ../dico-official
```

每個模型目錄下的 README 有個別的執行設定。以 M15 為例，先安裝該模型的依賴，再執行中文註解版。

```powershell
python -m pip install -r 訓練程式/G15/M15_DeBERTa_v3_NLI/requirements.txt
python 訓練程式/G15/M15_DeBERTa_v3_NLI/train_m15_commented.py
```

## 集成實驗

使用原有的 M06、M10、M15、M16、M18 成果，或先執行對應模型的訓練程式。請使用同一批實驗的權重與預測，並保留各模型的 outputs 目錄。下列指令將本機的模型檔和快取放入集成程式所需位置。若已有組員提供的結果目錄，可將最後一個參數換成該目錄。

```powershell
python prepare_inputs.py ../dico-official --models 訓練程式/G15
python -m pip install -r 訓練程式/requirements-ensemble.txt
python 訓練程式/Track1_M19_Phase1/run_m19_phase1.py
python 訓練程式/Track1_M19_M20_GroupF/step1_extract_dev_logits.py
python 訓練程式/Track1_M19_M20_GroupF/step2_generate_oof.py
python 訓練程式/Track1_M19_M20_GroupF/step3_run_m19_phase2_and_m20.py
```

英文集成完成後，可用 step4 做逐題診斷，或執行 package_codabench_dev.py 打包預測。多語言目錄先下載模型，執行 train_multilingual_joint.py，再依 step2～step5 順序產生集成結果。M19_M20_Plus 需要前兩組的預測快取，依 step1～step5 順序執行。各目錄以程式檔位置為基準解析相對路徑。

本專案追蹤程式、記事本及說明文件。官方資料、權重、快取與產出保留在本機。
