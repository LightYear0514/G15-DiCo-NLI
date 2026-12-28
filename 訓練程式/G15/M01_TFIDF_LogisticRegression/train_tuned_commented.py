"""M01: TF-IDF + SGD Logistic Regression.
放在 M01_TFIDF_LogisticRegression/ 下，與原本 data/ 並列。
執行 python train_tuned.py；本腳本不需要 GPU。
"""
# 路徑操作工具，避免手動拼接不同作業系統的路徑。
from pathlib import Path
# 產生超參數的笛卡兒積（所有排列組合）。
from itertools import product
# 解析命令列參數，例如 --predict。
import argparse
# 讀寫 JSON 格式的設定與評估結果。
import json
# 計算實驗耗時。
import time

# 儲存及載入已訓練的模型。
import joblib
# 匯入繪圖套件。
import matplotlib
# 使用非互動式繪圖後端，直接輸出圖片，不需要視窗。
matplotlib.use("Agg")
# 匯入繪圖介面。
import matplotlib.pyplot as plt
# 建立自訂漸層色盤。
from matplotlib.colors import LinearSegmentedColormap
# NumPy：陣列、亂數及數值運算。
import numpy as np
# Pandas：讀取 CSV 與處理表格。
import pandas as pd
# 對不同文字欄位分別進行特徵轉換。
from sklearn.compose import ColumnTransformer
# 將文字轉換成 TF-IDF 稀疏向量。
from sklearn.feature_extraction.text import TfidfVectorizer
# 使用隨機梯度下降訓練線性分類器。
from sklearn.linear_model import SGDClassifier
# 匯入準確率、F1、對數損失、分類報告及混淆矩陣工具。
from sklearn.metrics import (
    accuracy_score, f1_score, log_loss, classification_report, confusion_matrix,
)
# 分層且分組的交叉驗證切分器。
from sklearn.model_selection import StratifiedGroupKFold
# 將文字向量化與分類器串成同一流程。
from sklearn.pipeline import Pipeline
# 計算類別平衡所需的樣本權重。
from sklearn.utils.class_weight import compute_sample_weight

# 取得目前 Python 檔案所在資料夾。
ROOT = Path(__file__).resolve().parent
# 原始資料存放位置。
DATA = ROOT / "data"
# 調參實驗的輸出根目錄。
OUT = ROOT / "outputs_tuned"
# 圖片輸出目錄。
FIG = OUT / "figures"
# CSV 表格輸出目錄。
TABLE = OUT / "tables"
# 模型檔案輸出目錄。
MODELS = OUT / "models"
# 固定亂數種子，提高實驗可重現性。
SEED = 42
# 每組最多訓練 80 輪。
MAX_EPOCHS = 80
# 啟用早停時，容許最佳結果後連續 12 輪未改善。
PATIENCE = 12
# 啟用早停時，至少先訓練 10 輪。
MIN_EPOCHS = 10
# 指定模型使用的兩個文字欄位。
TEXT = ["text1", "text2"]
# 將四種類別名稱排序，建立固定標籤順序。
LABELS = np.array(sorted(["EQUIVALENCE", "FORWARD_ENTAILMENT",
                          "BACKWARD_ENTAILMENT", "NEGATIVE_OTHER"]))
# 定義交換句子方向後的對應標籤；NEGATIVE_OTHER 不在此映射內。
REV = {"EQUIVALENCE": "EQUIVALENCE", "FORWARD_ENTAILMENT": "BACKWARD_ENTAILMENT",
       "BACKWARD_ENTAILMENT": "FORWARD_ENTAILMENT"}

# 米色圖表，與 M01 基準版本維持一致。
# 圖表背景色。
BG = "#F5EFE2"
# 定義曲線、長條與文字配色。
BLUE, GREEN, BROWN, INK = "#567787", "#658574", "#B78352", "#3D352C"
# 統一 Matplotlib 的全域繪圖樣式。
plt.rcParams.update({
    "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
    "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK,
    "ytick.color": INK, "axes.edgecolor": "#C9BDA9",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.titleweight": "bold", "font.size": 11,
})

# 72 組參數；每組再逐 epoch 評估。
# 超參數搜尋空間；實際為 128 次試驗（64 種不同設定），原有 72 組註解與程式不符。
GRID = {
    # unigram：只使用單一詞元；兩項完全相同，因此會重複試驗。
    "ngram_range": [(1, 1), (1, 1)],
    # 詞元至少出現在 2 或 3 份文件才保留。
    "min_df": [2, 3],
    # L2 正則化強度；越大通常代表懲罰越強。
    "alpha": [0.000005, 0.00001,0.00005, 0.0001],
    # 固定學習率候選值，控制每次更新幅度。
    "eta0": [0.05,0.075, 0.1, 0.15],
    # 不加權或依類別頻率平衡樣本權重。
    "class_weight": [None, "balanced"],
}
# 基準探測實驗使用 unigram 與 bigram，min_df 為 1；其他參數如下。
BASE = dict(ngram_range=(1, 2), min_df=1, alpha=1e-4,
            eta0=0.05, class_weight=None)


# 依資料切分及檔案種類載入 CSV。
def read_data(split, kind="participant_labeled"):
    # 同時接受官方原名以及下載後的 (1) 後綴。
    # 組合官方資料檔名。
    name = f"dico_nli_{split}_track1_{kind}"
    # 建立兩個可能的檔案路徑。
    candidates = [DATA / f"{name}.csv", DATA / f"{name}(1).csv"]
    # 取第一個存在的檔案；找不到時回傳 None。
    path = next((p for p in candidates if p.exists()), None)
    # 若兩個候選檔都不存在，立即報錯。
    if path is None:
        raise FileNotFoundError(f"請將 {name}.csv 放到 {DATA}")
    # 所有欄位以字串讀入，避免空字串被自動轉成 NaN。
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    # 檢查每筆樣本的識別碼是否唯一。
    if df.instance_id.duplicated().any():
        raise ValueError(f"重複 ID：{path}")
    # 回傳已讀取且通過 ID 檢查的表格。
    return df


# 建立指定超參數的文字向量化器。
def make_vectorizer(cfg):
    # A、B 分開編碼；不使用 ID、pair_id 或任何反向樣本資訊。
    # 內部函式：每次呼叫都建立獨立的 TF-IDF 物件。
    def tfidf():
        return TfidfVectorizer(
            # 英文轉小寫，並使用設定的 n-gram 範圍。
            lowercase=True, ngram_range=tuple(cfg["ngram_range"]),
            # 設定最低文件頻率、對數詞頻及 L2 向量正規化。
            min_df=cfg["min_df"], sublinear_tf=True, norm="l2",
            # 允許單字元詞元；使用 Unicode 單字字元匹配。
            token_pattern=r"(?u)\b\w+\b",
        )
    # 對 text1 與 text2 分開學習詞彙及 IDF，再合併特徵。
    return ColumnTransformer(
        [("premise", tfidf(), "text1"), ("hypothesis", tfidf(), "text2")],
        # 儘量保留稀疏矩陣以節省記憶體。
        sparse_threshold=1.0,
    )


# 建立 SGD 版本的 Logistic Regression 分類器。
def make_classifier(cfg):
    # SGDClassifier(log_loss) 是線性邏輯分類器，支援 partial_fit。
    # 平衡權重由 sample_weight 計算，避免 partial_fit 不支援 balanced 的限制。
    return SGDClassifier(
        # 使用 log loss 與 L2 正則化。
        loss="log_loss", penalty="l2", alpha=cfg["alpha"],
        # 採固定學習率 eta0。
        learning_rate="constant", eta0=cfg["eta0"],
        # 關閉內建洗牌，改由 step 控制；固定亂數種子。
        shuffle=False, random_state=SEED,
    )


# 根據設定決定各訓練樣本的權重。
def weights(y, cfg):
    # balanced 時讓少數類別獲得相對較高權重，否則全部為 1。
    return (compute_sample_weight("balanced", y)
            if cfg["class_weight"] == "balanced" else np.ones(len(y)))


# 執行一次增量訓練（單一 epoch）。
def step(model, X, y, w, rng):
    # 每個 epoch 隨機洗牌，一次遍歷全部訓練樣本。
    # 產生隨機排列的樣本索引。
    idx = rng.permutation(len(y))
    # 依排列更新模型，並傳入完整類別清單與對應樣本權重。
    model.partial_fit(X[idx], y[idx], classes=LABELS, sample_weight=w[idx])


# 計算指定資料集上的評估指標。
def scores(model, X, y):
    # 取得各類別預測機率，用於 log loss。
    prob = model.predict_proba(X)
    # 取得最終預測類別。
    pred = model.predict(X)
    return {
        # 對數損失：衡量預測機率與真實類別的差距，越低越好。
        "loss": float(log_loss(y, prob, labels=model.classes_)),
        # Accuracy：正確預測比例。
        "accuracy": float(accuracy_score(y, pred)),
        # Weighted F1：以各類別樣本數加權平均 F1。
        "weighted_f1": float(f1_score(y, pred, average="weighted", zero_division=0)),
    }


# 使用啟發式條件偵測可能過擬合，並非正式統計檢定。
def detect_overfit(history, delta=0.01, consecutive=5):
    """啟發式警訊：驗證 loss 比先前最低點高 delta，
    同時訓練 loss 低於該最低點時的訓練 loss，連續成立 5 輪。
    回傳第一輪警訊；若未觀察到則回傳 None。"""
    # 初始化最低驗證損失。
    best_loss = float("inf")
    # 記錄最低驗證損失當時的訓練損失。
    train_at_best = float("inf")
    # 計算連續符合過擬合條件的輪數。
    streak = 0
    # 依時間順序檢查每輪訓練紀錄。
    for row in history:
        # 若驗證損失創新低，更新參考基準並重設計數。
        if row["val_loss"] < best_loss:
            best_loss = row["val_loss"]
            train_at_best = row["train_loss"]
            streak = 0
        # 若驗證損失升高且訓練損失降低，累加警訊輪數。
        elif (row["val_loss"] > best_loss + delta
              and row["train_loss"] < train_at_best):
            streak += 1
            # 達到連續輪數門檻後，回傳警訊開始的 epoch。
            if streak >= consecutive:
                return row["epoch"] - consecutive + 1
        # 條件不連續時，重新計數。
        else:
            streak = 0
    # 未偵測到警訊則回傳 None。
    return None


# 執行一組參數的訓練與內部驗證；預設不啟用早停。
def run_trial(cfg, Xtr, Xval, ytr, yval, early_stop=False):
    # 每次試驗建立全新分類器，避免沿用前一組權重。
    model = make_classifier(cfg)
    # 建立固定種子的亂數產生器。
    rng = np.random.default_rng(SEED)
    # 取得訓練樣本權重。
    w = weights(ytr, cfg)
    # 保存各 epoch 的指標。
    history = []
    # 初始化最佳輪次紀錄。
    best = None
    # 依序執行第 1 至第 80 輪。
    for epoch in range(1, MAX_EPOCHS + 1):
        # 訓練一輪。
        step(model, Xtr, ytr, w, rng)
        # 分別評估訓練集與內部驗證集。
        a, b = scores(model, Xtr, ytr), scores(model, Xval, yval)
        # 為兩組指標加上 train_ 與 val_ 前綴。
        row = {"epoch": epoch, **{f"train_{k}": v for k, v in a.items()},
               **{f"val_{k}": v for k, v in b.items()}}
        # 保存本輪結果。
        history.append(row)

        # Weighted F1 優先；同分時選驗證 loss 較低的模型。
        # 以驗證 F1 最大為優先，同分時以 loss 最小為優先。
        key = (row["val_weighted_f1"], -row["val_loss"])
        # 若本輪優於先前最佳結果，就更新最佳紀錄。
        if best is None or key > best[0]:
            best = (key, row.copy())
        # 僅在 early_stop=True 且符合最少輪數及耐心值時停止。
        if early_stop and epoch >= MIN_EPOCHS and epoch - best[1]["epoch"] >= PATIENCE:
            break

    # 回傳完整歷史、最佳輪次指標及過擬合警訊輪次；不回傳最佳模型權重。
    return history, best[1], detect_overfit(history)


# 將圖表寫入圖片目錄。
def save_plot(fig, name):
    # 以 220 DPI 輸出並裁切多餘邊界。
    fig.savefig(FIG / name, dpi=220, bbox_inches="tight", facecolor=BG, pad_inches=.2)
    # 關閉圖表，釋放繪圖資源。
    plt.close(fig)


# 繪製訓練及內部驗證的學習曲線。
def plot_history(history, best_epoch, overfit_epoch, prefix):
    # 將每輪歷史轉成 DataFrame。
    df = pd.DataFrame(history)
    # 依序繪製 loss、Weighted F1 與 Accuracy。
    for metric, title in [("loss", "Log Loss"), ("weighted_f1", "Weighted F1"),
                          ("accuracy", "Accuracy")]:
        # 建立畫布與座標軸。
        fig, ax = plt.subplots(figsize=(9, 5))
        # 畫訓練曲線。
        ax.plot(df.epoch, df[f"train_{metric}"], color=BLUE, lw=2, label="Train")
        # 畫內部驗證曲線。
        ax.plot(df.epoch, df[f"val_{metric}"], color=BROWN, lw=2, label="Internal validation")
        # 以虛線標記所選最佳輪次。
        ax.axvline(best_epoch, color=GREEN, linestyle="--", label=f"Selected epoch {best_epoch}")
        # 若有過擬合警訊，以陰影標示後續區域。
        if overfit_epoch is not None:
            ax.axvspan(overfit_epoch, df.epoch.max(), color="#B78352", alpha=.12,
                       label=f"Overfit warning {overfit_epoch}")
        # 設定座標名稱與標題。
        ax.set(xlabel="Epoch", ylabel=title,
               title=f"M01 | {prefix.replace('_', ' ').title()} - {title}")
        # 加入淡色格線。
        ax.grid(alpha=.2)
        # 顯示曲線圖例。
        ax.legend(facecolor=BG)
        # 儲存當前指標的圖片。
        save_plot(fig, f"{prefix}_{metric}.png")


# 計算本地實作的方向一致性指標。
def paired_metrics(reference, prediction):
    # 僅用於最終評分，不讓反向配對 ID 介入預測。
    # 以樣本 ID 作為真實標籤表索引。
    gold = reference.set_index("instance_id")
    # 建立 ID 到預測標籤的映射。
    pred = prediction.set_index("instance_id")["label"]
    # 確保兩份資料的 ID 集合完全一致。
    if set(gold.index) != set(pred.index):
        raise ValueError("參考與預測 ID 不一致")
    # seen 用來避免同一反向配對重複計分；rows 存放結果。
    seen, rows = set(), []
    # 逐筆巡覽真實標籤。
    for i, row in gold.iterrows():
        # 跳過不在可逆映射內的類別。
        if row.label not in REV:
            continue
        # 取得反向樣本 ID。
        j = row.reverse_pair_id
        # 檢查反向樣本存在、不是自己且雙向 ID 互相對應。
        if j not in gold.index or j == i or gold.loc[j, "reverse_pair_id"] != i:
            raise ValueError(f"反向配對資料不完整：{i}")
        # 檢查真實反向標籤符合映射規則。
        if gold.loc[j, "label"] != REV[row.label]:
            raise ValueError(f"反向標籤不一致：{i}")
        # 使用無順序集合表示一組配對。
        key = frozenset([i, j])
        # 若已計算過同一配對則略過。
        if key in seen:
            continue
        # 將配對標記為已計算。
        seen.add(key)
        # Soft：只檢查兩個預測是否符合可逆關係，不要求預測正確。
        soft = int(pred[i] in REV and REV[pred[i]] == pred[j])
        # Hard：要求正反兩筆預測都符合真實標籤。
        hard = int(pred[i] == row.label and pred[j] == gold.loc[j, "label"])
        # 保存每組配對的兩項分數（0 或 1）。
        rows.append(dict(instance_id=i, reverse_pair_id=j, soft=soft, hard=hard))
    # 若無可評估配對則報錯，避免空集合平均。
    if not rows:
        raise ValueError("沒有可逆配對")
    # 將配對結果整理成表格。
    pairs = pd.DataFrame(rows)
    # 回傳兩種一致性的平均分數及逐配對結果。
    return float(pairs.soft.mean()), float(pairs.hard.mean()), pairs


# 主程式：資料檢查、調參、重新訓練及最終評估。
def main():
    # 逐一建立輸出目錄；已存在時不報錯。
    for folder in (OUT, FIG, TABLE, MODELS):
        folder.mkdir(parents=True, exist_ok=True)
    # 讀取官方訓練資料。
    train = read_data("train")
    # 讀取官方開發資料，後續才用於最終評估。
    dev = read_data("dev")
    # 對 train 與 dev 檢查標籤及配對識別碼。
    for df in (train, dev):
        # 檢查所有標籤是否在四分類清單內。
        if not df.label.isin(LABELS).all():
            raise ValueError("資料有未知標籤")
        # 檢查 pair_id 是否有空值。
        if not df.pair_id.astype(bool).all():
            raise ValueError("資料缺少 pair_id")
    # 確認官方 train/dev 不共享來源配對 ID。
    if set(train.pair_id) & set(dev.pair_id):
        raise ValueError("官方 train/dev 來源配對重疊")

    # 僅由官方 train 切一個約 80/20 的分組驗證集。
    # pair_id 只用於切分，避免原始與反向樣本流入不同集合。
    # 建立五折分組分層切分器；同一組 pair_id 不跨集合。
    split = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    # 只取第一折作為固定內部驗證集，並非完整五折交叉驗證。
    ti, vi = next(split.split(train[TEXT], train.label, groups=train.pair_id))
    # 依索引取得內部訓練集與驗證集。
    tr, val = train.iloc[ti].copy(), train.iloc[vi].copy()
    # 再次檢查兩集合沒有共用 pair_id。
    if set(tr.pair_id) & set(val.pair_id):
        raise ValueError("內部驗證切分有配對洩漏")
    # 將標籤轉為 NumPy 陣列。
    ytr, yval = tr.label.to_numpy(), val.label.to_numpy()
    # 確保內部訓練及驗證都包含四個類別。
    if set(ytr) != set(LABELS) or set(yval) != set(LABELS):
        raise ValueError("內部切分缺少某個類別")
    # 保存每筆樣本的切分歸屬，供重現實驗。
    pd.concat([tr[["instance_id"]].assign(split="train"),
               val[["instance_id"]].assign(split="validation")]).to_csv(
        TABLE / "internal_split.csv", index=False)
    # 顯示內部訓練、內部驗證及官方開發集筆數。
    print(f"Internal train={len(tr)}, internal validation={len(val)}, official dev={len(dev)}")

    # 同一組 TF-IDF 設定只 fit 一次；fit 僅使用內部 train。
    # 建立 TF-IDF 特徵矩陣快取，避免重複向量化。
    cache = {}
    # 依參數取得對應的訓練及驗證矩陣。
    def matrices(cfg):
        # 只有 ngram_range 與 min_df 影響此處向量化快取鍵。
        key = (tuple(cfg["ngram_range"]), cfg["min_df"])
        # 若尚未建立這組矩陣，才重新計算。
        if key not in cache:
            # 建立指定設定的向量化器。
            v = make_vectorizer(cfg)
            # 保留稀疏矩陣，全部用途僅限內部驗證。
            # 匯入 CSR 稀疏矩陣格式。
            from scipy.sparse import csr_matrix
            # 僅用內部訓練集 fit，驗證集只 transform，避免特徵洩漏。
            cache[key] = (csr_matrix(v.fit_transform(tr[TEXT])),
                          csr_matrix(v.transform(val[TEXT])))
        # 回傳快取的矩陣。
        return cache[key]

    # 先用預設參數完整跑 80 epochs，不提前停止，以便觀察過擬合。
    # 取得基準設定的文字特徵。
    Xtr, Xval = matrices(BASE)
    # 完整訓練基準 80 輪，不早停。
    probe, probe_best, probe_overfit = run_trial(BASE, Xtr, Xval, ytr, yval, early_stop=False)
    # 儲存基準每輪指標。
    pd.DataFrame(probe).to_csv(TABLE / "probe_history.csv", index=False)
    # 儲存基準參數、最佳輪次、F1 與過擬合警訊。
    (OUT / "probe_summary.json").write_text(json.dumps({
        "config": BASE, "best_epoch": probe_best["epoch"],
        "best_weighted_f1": probe_best["val_weighted_f1"],
        "overfit_warning_epoch": probe_overfit,
    }, indent=2), encoding="utf-8")
    # 產生基準學習曲線。
    plot_history(probe, probe_best["epoch"], probe_overfit, "01_probe")
    # 顯示基準最佳輪次與警訊輪次。
    print("Probe best epoch:", probe_best["epoch"], "| Overfit warning:", probe_overfit)

    # 72 組參數迴圈：逐組重新初始化模型，依自己的驗證結果早停。
    # 產生所有超參數組合；實際數量為 128，包含重複設定。
    combos = list(product(*GRID.values()))
    # 初始化每組摘要及全部 epoch 歷史。
    results, all_history = [], []
    # 開始計時。
    start = time.perf_counter()
    # 依序執行每組超參數試驗。
    for index, values in enumerate(combos, start=1):
        # 將參數名稱與數值組成字典。
        cfg = dict(zip(GRID.keys(), values))
        # 取得對應的 TF-IDF 矩陣。
        Xtr, Xval = matrices(cfg)
        # 執行試驗；原始呼叫未傳 early_stop=True，因此實際不早停。
        hist, best, overfit = run_trial(cfg, Xtr, Xval, ytr, yval)
        # 整理每組最佳輪次、指標及警訊等摘要。
        result = {"trial": index, **cfg, "best_epoch": best["epoch"],
                  "val_weighted_f1": best["val_weighted_f1"],
                  "val_accuracy": best["val_accuracy"], "val_loss": best["val_loss"],
                  "overfit_warning_epoch": overfit, "epochs_run": len(hist)}
        # 加入本組實驗摘要。
        results.append(result)
        # 加入本組每輪紀錄，並標示試驗編號。
        all_history.extend({"trial": index, **r} for r in hist)
        # 印出目前進度、最佳 F1、輪次與參數。
        print(f"[{index:02d}/{len(combos)}] F1={best['val_weighted_f1']:.4f}, "
              f"epoch={best['epoch']}, params={cfg}")
        # 每組完成即存檔，中斷時仍有已完成結果。
        # 每完成一組就寫出搜尋摘要。
        pd.DataFrame(results).to_csv(TABLE / "search_results.csv", index=False)
        # 每完成一組就寫出累積的逐輪歷史。
        pd.DataFrame(all_history).to_csv(TABLE / "all_epoch_history.csv", index=False)

    # 依 F1 由高至低排序，同分比較 loss，再比較試驗編號。
    ranked = sorted(results, key=lambda r: (-r["val_weighted_f1"], r["val_loss"], r["trial"]))
    # 取排名第一的試驗。
    winner = ranked[0]
    # 輸出排序後的完整結果。
    pd.DataFrame(ranked).to_csv(TABLE / "search_results_ranked.csv", index=False)
    # 從最佳試驗取出模型超參數。
    cfg = {k: winner[k] for k in GRID}
    # 取最佳訓練輪數。
    best_epoch = winner["best_epoch"]
    # 擷取最佳試驗的逐輪歷史。
    selected_history = [r for r in all_history if r["trial"] == winner["trial"]]
    # 繪製最佳試驗學習曲線。
    plot_history(selected_history, best_epoch, winner["overfit_warning_epoch"], "02_best_trial")
    # 儲存最佳參數、結果及搜尋耗時。
    (OUT / "best_config.json").write_text(json.dumps({
        **winner, "search_seconds": time.perf_counter() - start
    }, indent=2), encoding="utf-8")

    # 取前十名並反轉順序，方便水平長條圖排列。
    top = pd.DataFrame(ranked[:10]).iloc[::-1]
    # 建立畫布。
    fig, ax = plt.subplots(figsize=(9, 5))
    # 繪製各試驗的內部驗證 F1。
    bars = ax.barh([f"Trial {i}" for i in top.trial], top.val_weighted_f1, color=GREEN)
    # 標記四位小數分數。
    ax.bar_label(bars, fmt="%.4f", padding=4)
    # 設定橫軸範圍及標題。
    ax.set(xlim=(0, 1.12), xlabel="Internal validation Weighted F1",
           title="M01 | Top 10 Hyperparameter Trials")
    # 儲存前十名參數比較圖。
    save_plot(fig, "03_top10_parameters.png")

    # 用最佳參數 + 最佳 epochs，重新 fit 全部官方訓練資料。
    # 用最佳設定建立全新的向量化器。
    vectorizer = make_vectorizer(cfg)
    # 匯入 CSR 稀疏矩陣工具。
    from scipy.sparse import csr_matrix
    # 以全部官方訓練資料重新學習 TF-IDF 特徵。
    Xfull = csr_matrix(vectorizer.fit_transform(train[TEXT]))
    # 取得完整訓練集標籤。
    yfull = train.label.to_numpy()
    # 建立全新的最佳設定分類器。
    model = make_classifier(cfg)
    # 固定最終訓練的亂數種子。
    rng = np.random.default_rng(SEED)
    # 重新計算全訓練集樣本權重。
    w = weights(yfull, cfg)
    # 訓練至選定的最佳輪數。
    for epoch in range(1, best_epoch + 1):
        # 執行單輪增量訓練。
        step(model, Xfull, yfull, w, rng)
        # 顯示最終訓練進度。
        print(f"Final refit epoch {epoch}/{best_epoch}")
    # 將已訓練的向量化器與分類器組成 Pipeline。
    pipeline = Pipeline([("tfidf", vectorizer), ("classifier", model)])
    # 將完整模型儲存為 joblib 檔案。
    joblib.dump(pipeline, MODELS / "m01_tuned.joblib")

    # 官方 dev 到此才進行預測與評估，不參與參數搜尋。
    # 使用 Pipeline 預測官方 dev 的標籤。
    pred = pipeline.predict(dev[TEXT])
    # 取得官方 dev 的四類預測機率。
    prob = pipeline.predict_proba(dev[TEXT])
    # 建立含 ID 與預測標籤的提交表。
    prediction = pd.DataFrame({"instance_id": dev.instance_id, "label": pred})
    # 載入官方 dev 提交模板。
    template = read_data("dev", "submission_template")
    # 檢查模板與預測 ID 是否一致。
    if set(template.instance_id) != set(prediction.instance_id):
        raise ValueError("提交模板 ID 不一致")
    # 按模板順序合併結果，並要求一對一配對。
    prediction = template[["instance_id"]].merge(prediction, on="instance_id", validate="one_to_one")
    # 輸出開發集提交 CSV。
    prediction.to_csv(OUT / "dev_submission.csv", index=False)
    # 讀取包含反向配對資訊的參考資料。
    ref = read_data("dev", "reference")
    # 確認參考標籤依 ID 對齊後與 participant 標籤一致。
    if not np.array_equal(ref.set_index("instance_id").loc[dev.instance_id, "label"].to_numpy(),
                          dev.label.to_numpy()):
        raise ValueError("參考與 participant 標籤不一致")
    # 計算本地 SoftCons 與 HardCons。
    soft, hard, pairs = paired_metrics(ref, prediction)
    # 保存逐配對一致性結果。
    pairs.to_csv(TABLE / "dev_consistency.csv", index=False)

    # 取得官方 dev 的 loss、Accuracy 與 Weighted F1。
    dev_score = scores(model, csr_matrix(vectorizer.transform(dev[TEXT])), dev.label.to_numpy())
    # 追加 Macro F1、兩項一致性及可逆配對數。
    dev_score.update(macro_f1=float(f1_score(dev.label, pred, average="macro", zero_division=0)),
                     soft_cons=soft, hard_cons=hard, reversible_pairs=len(pairs))
    # 評估完整訓練集。
    train_score = scores(model, Xfull, yfull)
    # 組合最佳試驗、訓練與開發集結果，並標示一致性非官方評分器。
    summary = {"selected_trial": winner, "train": train_score, "official_dev": dev_score,
               "scoring_note": "SoftCons/HardCons: local implementation; not official scorer"}
    # 輸出 JSON 評估摘要。
    (OUT / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    # 輸出訓練及開發集指標比較表。
    pd.DataFrame({"train": train_score, "official_dev": dev_score}).to_csv(TABLE / "final_metrics.csv")
    # 取得各類別 Precision、Recall、F1 與 Support 等分類報告。
    report = pd.DataFrame(classification_report(dev.label, pred, labels=LABELS,
                    output_dict=True, zero_division=0)).T
    # 儲存分類報告 CSV。
    report.to_csv(TABLE / "classification_report.csv")
    # 複製原句、樣本 ID 與真實標籤。
    detail = dev[["instance_id", "text1", "text2", "label"]].copy()
    # 加入模型預測結果。
    detail["prediction"] = pred
    # 記錄預測是否正確。
    detail["correct"] = detail.label == detail.prediction
    # 按模型類別順序逐一寫入預測機率。
    for j, label in enumerate(pipeline.classes_):
        detail[f"prob_{label}"] = prob[:, j]
    # 輸出所有開發集預測明細。
    detail.to_csv(TABLE / "dev_predictions.csv", index=False)
    # 僅保留預測錯誤的樣本，供錯誤分析。
    detail.loc[~detail.correct].to_csv(TABLE / "dev_errors.csv", index=False)

    # 為混淆矩陣設定較短的類別顯示名稱。
    short = {"BACKWARD_ENTAILMENT":"Backward", "EQUIVALENCE":"Equivalence",
             "FORWARD_ENTAILMENT":"Forward", "NEGATIVE_OTHER":"Other"}
    # 計算混淆矩陣：列為真實類別，欄為預測類別。
    cm = confusion_matrix(dev.label, pred, labels=LABELS)
    # 將矩陣存成 CSV。
    pd.DataFrame(cm, index=LABELS, columns=LABELS).to_csv(TABLE / "confusion_matrix.csv")
    # 建立混淆矩陣畫布。
    fig, ax = plt.subplots(figsize=(7, 6))
    # 使用自訂漸層色盤顯示樣本數。
    im = ax.imshow(cm, cmap=LinearSegmentedColormap.from_list("beige", [BG, GREEN, "#243E45"]))
    # 逐列巡覽四種真實類別。
    for i in range(4):
        # 逐欄巡覽四種預測類別。
        for j in range(4):
            # 在格子內標示樣本數，依背景深淺選擇文字顏色。
            ax.text(j, i, str(cm[i,j]), ha="center", va="center",
                    color="white" if cm[i,j] > cm.max()*.55 else INK)
    # 設定橫軸預測類別名稱。
    ax.set_xticks(range(4), [short[x] for x in LABELS], rotation=20, ha="right")
    # 設定縱軸真實類別名稱。
    ax.set_yticks(range(4), [short[x] for x in LABELS])
    # 設定座標名稱與圖表標題。
    ax.set(xlabel="Predicted", ylabel="Gold", title="M01 | Official Development Confusion Matrix")
    # 加入顏色與數值對應的色條。
    fig.colorbar(im, ax=ax)
    # 儲存混淆矩陣圖。
    save_plot(fig, "04_confusion_matrix.png")

    # 指定最終分數圖要顯示的五項指標。
    keys = ["accuracy", "weighted_f1", "macro_f1", "soft_cons", "hard_cons"]
    # 建立畫布。
    fig, ax = plt.subplots(figsize=(9, 5))
    # 按指定順序取得各指標分數。
    vals = [dev_score[k] for k in keys]
    # 繪製五項指標的長條圖。
    bars = ax.bar(["Accuracy", "Weighted F1", "Macro F1", "SoftCons", "HardCons"],
                  vals, color=[BLUE,GREEN,BROWN,BLUE,GREEN])
    # 以百分比標示分數。
    ax.bar_label(bars, labels=[f"{v:.2%}" for v in vals], padding=4)
    # 設定縱軸範圍與圖表標題。
    ax.set(ylim=(0,1.14), ylabel="Score", title="M01 | Final Development Metrics")
    # 儲存最終指標比較圖。
    save_plot(fig, "05_final_metrics.png")
    # 在終端機印出完整評估摘要。
    print(json.dumps(summary, indent=2))
    # 顯示輸出資料夾路徑。
    print("Saved:", OUT)


# 推論模式：載入既有模型並產生指定 CSV 的預測結果。
def predict(input_path, output_path):
    # 以字串格式讀入測試資料。
    df = pd.read_csv(input_path, dtype=str, keep_default_na=False)
    # 檢查必要欄位是否存在，並確認 ID 不重複。
    if not {"instance_id", *TEXT}.issubset(df.columns) or df.instance_id.duplicated().any():
        raise ValueError("測試資料需要唯一 instance_id，以及 text1、text2")
    # 載入先前訓練保存的 Pipeline。
    pipeline = joblib.load(MODELS / "m01_tuned.joblib")
    # 建立輸出檔案的上層目錄。
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # 預測文字欄位並輸出 ID、label，不寫入 DataFrame 索引。
    pd.DataFrame({"instance_id": df.instance_id,
                  "label": pipeline.predict(df[TEXT])}).to_csv(output_path, index=False)


# 僅在直接執行本檔案時啟動命令列流程。
if __name__ == "__main__":
    # 建立命令列參數解析器。
    parser = argparse.ArgumentParser()
    # --predict 指定待預測 CSV 路徑。
    parser.add_argument("--predict", type=Path)
    # --output 指定預測輸出路徑，未指定時使用預設值。
    parser.add_argument("--output", type=Path, default=OUT / "test_submission.csv")
    # 解析使用者提供的命令列參數。
    args = parser.parse_args()
    # 若有指定 --predict，執行已訓練模型的推論模式。
    if args.predict:
        predict(args.predict, args.output)
    # 若未指定 --predict，執行完整訓練與調參流程。
    else:
        main()
