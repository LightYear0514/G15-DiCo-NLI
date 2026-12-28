"""M02 – TF-IDF + Linear SVM（DiCo-NLI Track 1 English）"""
# 匯入 Path，方便組合及操作檔案路徑。
from pathlib import Path
# 匯入 product，用來產生超參數的笛卡兒積。
from itertools import product
# 解析命令列參數。
import argparse
# 讀寫 JSON 格式的實驗設定與結果。
import json
# 測量模型訓練所花費的時間。
import time
# 捕捉模型求解器發出的警告。
import warnings

# 儲存及載入已訓練的模型。
import joblib
# 匯入繪圖套件。
import matplotlib
# 使用不需圖形介面的後端，直接輸出圖片。
matplotlib.use("Agg")
# 匯入繪圖操作介面。
import matplotlib.pyplot as plt
# 建立自訂漸層色盤。
from matplotlib.colors import LinearSegmentedColormap
# 提供陣列及數值運算。
import numpy as np
# 提供表格及 CSV 資料處理。
import pandas as pd
# 使用 CSR 稀疏矩陣節省文字特徵的儲存空間。
from scipy.sparse import csr_matrix
# 針對不同欄位分別執行特徵轉換。
from sklearn.compose import ColumnTransformer
# 將文字轉換為 TF-IDF 向量。
from sklearn.feature_extraction.text import TfidfVectorizer
# 匯入線性支援向量分類器。
from sklearn.svm import LinearSVC
# 辨識求解器未收斂的警告。
from sklearn.exceptions import ConvergenceWarning
# 依類別比例及群組進行資料切分。
from sklearn.model_selection import StratifiedGroupKFold
# 匯入分類評估指標與混淆矩陣工具。
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
# 將文字轉換器及分類器串接成完整流程。
from sklearn.pipeline import Pipeline

# 取得目前 Python 檔案所在的資料夾。
ROOT = Path(__file__).resolve().parent
# 指定資料來源資料夾。
DATA = ROOT / "data"
# 指定實驗輸出資料夾。
OUT = ROOT / "outputs"
# 指定圖表儲存位置。
FIG = OUT / "figures"
# 指定表格儲存位置。
TABLE = OUT / "tables"
# 指定模型儲存位置。
MODELS = OUT / "models"
# 固定亂數種子，提高實驗可重現性。
SEED = 42
# 指定模型使用的兩個文字欄位。
TEXT = ["text1", "text2"]
# 設定四種分類標籤並固定排序。
LABELS = sorted(["EQUIVALENCE", "FORWARD_ENTAILMENT", "BACKWARD_ENTAILMENT", "NEGATIVE_OTHER"])
# 設定圖表使用的簡短標籤。
SHORT = {"BACKWARD_ENTAILMENT":"Backward", "EQUIVALENCE":"Equivalence",
         "FORWARD_ENTAILMENT":"Forward", "NEGATIVE_OTHER":"Other"}
# 設定交換兩句文字後的可逆標籤對應關係。
REV = {"EQUIVALENCE":"EQUIVALENCE", "FORWARD_ENTAILMENT":"BACKWARD_ENTAILMENT",
       "BACKWARD_ENTAILMENT":"FORWARD_ENTAILMENT"}
# 設定圖表背景及各項配色。
BG, BLUE, GREEN, BROWN, INK = "#F5EFE2", "#567787", "#658574", "#B78352", "#3D352C"

# 2 × 3 × 8 × 2 = 96 個不同設定。
# 建立超參數搜尋範圍。
GRID = {
    # 比較單詞特徵與單詞加雙詞特徵。
    "ngram_range": [(1, 1), (1, 2)],
    # 設定詞彙至少出現於幾份文件才保留。
    "min_df": [1, 2, 3],
    # 設定錯分懲罰係數 C，數值越大通常正則化越弱。
    "C": [0.01, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0],
    # 比較不調整類別權重與自動平衡權重。
    "class_weight": [None, "balanced"],
}
# 指定初始 C 探索使用的固定文字特徵設定。
BASE = dict(ngram_range=(1, 2), min_df=1, class_weight=None)
# 統一所有圖表的外觀。
plt.rcParams.update({
    # 設定畫布、座標區及輸出圖片背景。
    "figure.facecolor":BG, "axes.facecolor":BG, "savefig.facecolor":BG,
    # 設定文字與座標刻度顏色。
    "text.color":INK, "axes.labelcolor":INK, "xtick.color":INK, "ytick.color":INK,
    # 設定邊框顏色並隱藏上方及右方邊框。
    "axes.edgecolor":"#C9BDA9", "axes.spines.top":False, "axes.spines.right":False,
    # 設定字體大小與標題粗細。
    "font.size":11, "axes.titleweight":"bold",
})


# 依資料切分名稱與檔案類型讀取 CSV。
def read_data(split, kind="participant_labeled"):
    # 組合官方資料檔名。
    stem = f"dico_nli_{split}_track1_{kind}"
    # 依序尋找原名及帶有下載後綴的檔案。
    file = next((p for p in [DATA/f"{stem}.csv", DATA/f"{stem}(1).csv"] if p.exists()), None)
    # 若找不到任何候選檔案則報錯。
    if file is None:
        raise FileNotFoundError(f"請將 {stem}.csv 放在 {DATA}")
    # 將欄位讀為字串並保留空字串。
    df = pd.read_csv(file, dtype=str, keep_default_na=False)
    # 檢查 ID 欄位是否存在且不為空、不重複。
    if "instance_id" not in df or df.instance_id.eq("").any() or df.instance_id.duplicated().any():
        raise ValueError(f"instance_id 缺失或重複：{file}")
    # 回傳資料表。
    return df


# 建立兩個文字欄位的特徵轉換器。
def make_vectorizer(cfg):
    # 與 M01 相同：分開編碼前提和假設，保留順序及否定詞。
    # 建立單一欄位使用的 TF-IDF 向量化器。
    def tfidf():
        return TfidfVectorizer(
            # 統一小寫，並依設定選擇 n-gram 範圍。
            lowercase=True, ngram_range=tuple(cfg["ngram_range"]),
            # 設定最低文件頻率、對數詞頻與 L2 正規化。
            min_df=cfg["min_df"], sublinear_tf=True, norm="l2",
            # 使用允許單字元詞彙的 Unicode 分詞規則。
            token_pattern=r"(?u)\b\w+\b",
        )
    # 將兩欄分別向量化後合併。
    return ColumnTransformer(
        [("premise", tfidf(), "text1"), ("hypothesis", tfidf(), "text2")],
        # 提高保留稀疏矩陣的門檻。
        sparse_threshold=1.0,
    )


# 訓練線性 SVM 並回傳是否收斂。
def fit_svm(cfg, X, y):
    # LinearSVC 的 C 為錯分懲罰強度，C 越大通常正則化越弱。
    # 四分類採 One-vs-Rest；squared hinge loss，並非機率輸出。
    # max_iter 只是求解器迭代上限，不是深度學習 epoch。
    # 先嘗試兩萬次迭代，未收斂時再以十萬次上限重新訓練。
    for limit in (20000, 100000):
        # 建立新的分類器。
        model = LinearSVC(
            # 設定 C、類別權重及 L2 正則化。
            C=cfg["C"], class_weight=cfg["class_weight"], penalty="l2",
            # 設定平方 hinge loss、自動選擇求解形式及收斂容差。
            loss="squared_hinge", dual="auto", tol=1e-4,
            # 設定迭代上限及亂數種子。
            max_iter=limit, random_state=SEED,
        )
        # 將訓練期間的警告收集到 caught。
        with warnings.catch_warnings(record=True) as caught:
            # 確保收斂警告會被記錄。
            warnings.simplefilter("always", ConvergenceWarning)
            # 使用特徵矩陣與標籤訓練模型。
            model.fit(X, y)
        # 檢查是否出現未收斂警告。
        converged = not any(issubclass(w.category, ConvergenceWarning) for w in caught)
        # 若已收斂便不再重試。
        if converged:
            return model, True
    # 兩次均未收斂時回傳最後一個模型及 False。
    return model, False


# 計算一般分類評估指標。
def metrics(y, pred):
    return {
        # 正確預測筆數占全部樣本的比例。
        "accuracy": float(accuracy_score(y, pred)),
        # 依各類別樣本數加權平均 F1。
        "weighted_f1": float(f1_score(y, pred, average="weighted", zero_division=0)),
        # 對各類別 F1 等權平均。
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
    }


# 計算方向一致性指標及配對明細。
def directional(reference, ids, pred):
    # 只在模型評估階段使用 reverse_pair_id，絕不加入文字特徵。
    # 將 ID 轉為清單。
    ids = list(ids)
    # 確認 ID 數量與預測數量一致且不重複。
    if len(ids) != len(pred) or len(set(ids)) != len(ids):
        raise ValueError("ID 數量錯誤")
    # 以 ID 對齊參考標籤。
    gold = reference.set_index("instance_id").loc[ids]
    # 建立 ID 到預測標籤的對照表。
    p = dict(zip(ids, pred))
    # 記錄已計算的配對及結果。
    seen, rows = set(), []
    # 逐筆檢查參考資料。
    for i, row in gold.iterrows():
        # 跳過未定義可逆關係的標籤。
        if row.label not in REV:
            continue
        # 取得反向樣本 ID。
        j = row.reverse_pair_id
        # 檢查反向樣本存在、不是自己、雙向連結及標籤一致。
        if (j not in gold.index or j == i or
            gold.loc[j, "reverse_pair_id"] != i or gold.loc[j, "label"] != REV[row.label]):
            raise ValueError(f"可逆配對缺失或不一致：{i}")
        # 建立不受 ID 順序影響的配對鍵值。
        key = frozenset((i, j))
        # 避免同一組正反向樣本重複計分。
        if key in seen:
            continue
        # 記錄已處理的配對。
        seen.add(key)
        # 取出正向與反向預測。
        a, b = p[i], p[j]
        # 記錄配對 ID、真實標籤及兩個預測。
        rows.append({"instance_id":i, "reverse_pair_id":j,
                     "gold":row.label, "prediction":a, "reverse_prediction":b,
                     # SoftCons：兩個預測符合可逆標籤對應。
                     "soft":int(a in REV and REV[a] == b),
                     # HardCons：兩個方向的預測皆符合真實標籤。
                     "hard":int(a == row.label and b == gold.loc[j, "label"])})
    # 確認至少有一組可逆配對。
    if not rows:
        raise ValueError("無可逆配對")
    # 將配對結果轉為表格。
    detail = pd.DataFrame(rows)
    # 回傳兩項一致性比例、配對數量及明細。
    return {"soft_cons":float(detail.soft.mean()), "hard_cons":float(detail.hard.mean()),
            "reversible_pairs":len(detail)}, detail


# 檢查兩種資料檔的真實標籤是否一致。
def check_reference(df, ref):
    # 依 participant 的 ID 順序排列 reference 標籤。
    aligned = ref.set_index("instance_id").loc[df.instance_id, "label"].to_numpy()
    # 逐項比較對齊後的標籤。
    if not np.array_equal(aligned, df.label.to_numpy()):
        raise ValueError("reference 與 participant 標籤不吻合")


# 統一儲存圖表。
def save_fig(fig, name):
    # 輸出高解析度 PNG 並裁切多餘空白。
    fig.savefig(FIG/name, dpi=220, bbox_inches="tight", facecolor=BG, pad_inches=.2)
    # 關閉圖表以釋放資源。
    plt.close(fig)


# 繪製不同 C 值的訓練與驗證表現。
def plot_c_curve(df, name, title):
    # 先依 C 值排序。
    df = df.sort_values("C")
    # 建立圖表及座標區。
    fig, ax = plt.subplots(figsize=(9,5))
    # 繪製訓練集 Weighted F1。
    ax.plot(df.C, df.train_weighted_f1, "o-", color=BLUE, label="Train F1")
    # 繪製內部驗證集 Weighted F1。
    ax.plot(df.C, df.val_weighted_f1, "o-", color=BROWN, label="Internal validation F1")
    # 只從已收斂設定中尋找最佳點。
    valid = df[df.converged]
    if len(valid):
        # 優先選驗證 F1 最大者，同分選較小 C。
        top = valid.sort_values(["val_weighted_f1","C"], ascending=[False,True]).iloc[0]
        # 以虛線標示該曲線的最佳 C。
        ax.axvline(top.C, color=GREEN, linestyle="--", label=f"Best on curve C={top.C:g}")
    # 使用對數橫軸及固定 F1 顯示範圍。
    ax.set(xscale="log", xlabel="C (log scale)", ylabel="Weighted F1", title=title, ylim=(0,1.05))
    # 加入淡色格線。
    ax.grid(alpha=.2)
    # 顯示圖例。
    ax.legend(facecolor=BG)
    # 儲存 C 曲線圖。
    save_fig(fig, name)
    # 泛化差距單獨繪製，並保留完整數值於 CSV。
    # 建立泛化差距圖。
    fig, ax = plt.subplots(figsize=(9,4.5))
    # 計算訓練 F1 減去驗證 F1。
    ax.plot(df.C, df.train_weighted_f1 - df.val_weighted_f1, "o-", color=BROWN)
    # 設定泛化差距圖的座標及標題。
    ax.set(xscale="log", xlabel="C (log scale)", ylabel="Train F1 − Validation F1",
           title=title+" | Generalization Gap")
    ax.grid(alpha=.2)
    # 儲存泛化差距圖片。
    save_fig(fig, name.replace(".png","_gap.png"))


# 主要模型訓練與評估流程。
def train():
    # 逐一建立所需輸出資料夾。
    for folder in (OUT, FIG, TABLE, MODELS):
        folder.mkdir(parents=True, exist_ok=True)
    # 讀取完整官方訓練資料。
    tr_full = read_data("train")
    # 讀取官方開發資料。
    dev = read_data("dev")
    # 讀取訓練集參考資料。
    train_ref = read_data("train", "reference")
    # 讀取開發集參考資料。
    dev_ref = read_data("dev", "reference")
    # 檢查訓練集及開發集的欄位與標籤。
    for df in (tr_full, dev):
        # 確認文字、群組 ID 與標籤欄位存在。
        if not set(TEXT+["pair_id","label"]).issubset(df.columns):
            raise ValueError("缺少必要欄位")
        # 確認標籤合法且群組 ID 不為空。
        if not df.label.isin(LABELS).all() or df.pair_id.eq("").any():
            raise ValueError("未知標籤或缺少 pair_id")
    # 確認官方訓練集與開發集沒有共同群組。
    if set(tr_full.pair_id) & set(dev.pair_id):
        raise ValueError("train/dev 配對重疊")
    # 核對訓練集的參考標籤。
    check_reference(tr_full, train_ref)
    # 與 M01 相同的單折、約 80/20 分組切分。
    # 建立五折分層群組切分器。
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    # 只取第一折，形成約 80/20 的內部切分。
    ti, vi = next(splitter.split(tr_full[TEXT], tr_full.label, groups=tr_full.pair_id))
    # 依索引建立內部訓練集與驗證集。
    tr, val = tr_full.iloc[ti].copy(), tr_full.iloc[vi].copy()
    # 再次檢查兩集合有無共同群組。
    if set(tr.pair_id) & set(val.pair_id):
        raise ValueError("內部切分有配對洩漏")
    # 確認兩集合都包含全部四個類別。
    if set(tr.label) != set(LABELS) or set(val.label) != set(LABELS):
        raise ValueError("內部切分缺類別")
    # 保存各樣本的內部切分紀錄。
    pd.concat([tr[["instance_id"]].assign(split="train"),
               val[["instance_id"]].assign(split="validation")]).to_csv(
        TABLE/"internal_split.csv", index=False)
    # 顯示各資料集合的筆數。
    print(f"Internal train: {len(tr)}, internal validation: {len(val)}, official dev: {len(dev)}")

    # 預先建立每種文字向量設定，僅在內部訓練集 fit，避免重複向量化。
    # 建立向量快取，避免相同設定重複計算。
    cache = {}
    # 建立超參數實驗結果清單。
    results = []
    # 取得指定設定的訓練及驗證特徵矩陣。
    def vectors(cfg):
        # 以 n-gram 與 min_df 作為快取鍵值。
        key = (tuple(cfg["ngram_range"]), cfg["min_df"])
        # 僅在未曾建立相同特徵時進行轉換。
        if key not in cache:
            # 建立該設定的向量化器。
            v = make_vectorizer(cfg)
            # 只以內部訓練集建立詞彙及 IDF，驗證集僅轉換。
            cache[key] = (csr_matrix(v.fit_transform(tr[TEXT])), csr_matrix(v.transform(val[TEXT])))
        # 回傳已建立的兩個稀疏矩陣。
        return cache[key]

    # 執行單一超參數設定的實驗。
    def evaluate_config(cfg, trial):
        # 取得對應的文字特徵。
        Xtr, Xval = vectors(cfg)
        # 記錄開始訓練的時間。
        start = time.perf_counter()
        # 訓練 SVM 並取得收斂狀態。
        model, converged = fit_svm(cfg, Xtr, tr.label.to_numpy())
        # 計算訓練耗時，包含可能的重試。
        elapsed = time.perf_counter()-start
        # 取得訓練及驗證資料的預測結果。
        tp, vp = model.predict(Xtr), model.predict(Xval)
        # 分別計算兩個集合的分類指標。
        a, b = metrics(tr.label, tp), metrics(val.label, vp)
        # 計算內部驗證集的一致性指標。
        consistency, _ = directional(train_ref, val.instance_id, vp)
        # 彙整試驗編號、參數、收斂狀態及評估結果。
        row = dict(trial=trial, **cfg, converged=converged,
                   # 記錄最後一次求解器的迭代次數與訓練時間。
                   solver_iterations=int(model.n_iter_), fit_seconds=elapsed,
                   **{f"train_{k}":v for k,v in a.items()},
                   **{f"val_{k}":v for k,v in b.items()},
                   **{f"val_{k}":v for k,v in consistency.items()})
        # 計算訓練與驗證的 Weighted F1 差距。
        row["f1_gap"] = a["weighted_f1"]-b["weighted_f1"]
        # 在終端機顯示本次試驗的參數與結果。
        print(f"Trial {trial:02d}: C={cfg['C']:g}, ngram={cfg['ngram_range']}, "
              f"min_df={cfg['min_df']}, weight={cfg['class_weight']} | "
              f"Train F1={a['weighted_f1']:.4f} Val F1={b['weighted_f1']:.4f} "
              f"converged={converged}")
        # 回傳單次試驗紀錄。
        return row

    # 先跑 baseline C 探索，再跑剩餘組合；初始探索結果直接納入 96 組網格。
    # 取得超參數名稱及順序。
    keys = list(GRID)
    # 建立設定的唯一識別鍵。
    def key(cfg):
        return tuple(cfg[k] for k in keys)
    # 先建立固定 TF-IDF 設定下的八個 C 探索組合。
    probes = [dict(**BASE,C=c) for c in GRID["C"]]
    # 建立全部超參數的排列組合。
    grid = [dict(zip(keys, values)) for values in product(*(GRID[k] for k in keys))]
    # 記錄已加入的設定。
    seen = set()
    # 保存不重複且依序排列的設定。
    ordered = []
    # 先處理初始探索，再處理完整網格。
    for cfg in probes+grid:
        # 跳過已加入的組合。
        if key(cfg) not in seen:
            # 標記設定已加入。
            seen.add(key(cfg))
            # 將設定加入實驗順序。
            ordered.append(cfg)
    # 顯示實際不重複的組合數。
    print(f"Unique hyperparameter combinations: {len(ordered)}")

    # 依序執行每個超參數設定。
    for i,cfg in enumerate(ordered,start=1):
        # 訓練及評估本組設定。
        row = evaluate_config(cfg,i)
        # 將結果加入清單。
        results.append(row)
        # 每完成一組就更新 CSV。
        pd.DataFrame(results).to_csv(TABLE/"search_results.csv", index=False)
        # 初始 C 探索完成後輸出專用圖表。
        if i==len(probes):
            # 將已完成的探索結果轉為資料表。
            probe = pd.DataFrame(results)
            # 儲存探索結果。
            probe.to_csv(TABLE/"probe_c_curve.csv", index=False)
            # 繪製初始 C 曲線及泛化差距。
            plot_c_curve(probe,"01_probe_c_curve.png","M02 | Baseline C Sweep")

    # 主標準與 M01 一致：內部驗證 Weighted F1 最大。
    # 同分時以 HardCons、SoftCons 較高優先，再選較小 C。
    # 將所有試驗結果轉成資料表。
    df = pd.DataFrame(results)
    # 依收斂狀態、驗證 F1、一致性、C 和試驗編號排序。
    ranked = df.sort_values(["converged","val_weighted_f1","val_hard_cons",
                             "val_soft_cons","C","trial"],
                            ascending=[False,False,False,False,True,True])
    # 儲存排序後的完整結果。
    ranked.to_csv(TABLE/"search_results_ranked.csv",index=False)
    # 排除未收斂組別。
    valid = ranked[ranked.converged]
    # 若沒有收斂模型則停止。
    if valid.empty:
        raise RuntimeError("所有組別均未收斂；請檢查求解器設定")
    # 取得排名最高的已收斂試驗編號。
    best_id = int(valid.iloc[0].trial)
    # 找出該試驗原始紀錄。
    winner = next(row for row in results if row["trial"]==best_id)
    # 取出最佳超參數。
    cfg = {k:winner[k] for k in keys}
    # 儲存最佳設定與結果。
    (OUT/"best_config.json").write_text(json.dumps(winner,indent=2),encoding="utf-8")
    # 篩選與最佳模型相同 TF-IDF 及類別權重的試驗。
    same = df[df.ngram_range.map(lambda t: tuple(t)==tuple(cfg["ngram_range"])) &
              df.min_df.eq(cfg["min_df"]) &
              df.class_weight.fillna("None").eq(str(cfg["class_weight"]))]
    # 繪製所選設定下不同 C 的表現。
    plot_c_curve(same,"02_best_setting_c_curve.png","M02 | Selected TF-IDF Settings")
    # 取排名前十的收斂模型並反轉顯示順序。
    top=valid.head(10).iloc[::-1]
    # 建立排名圖。
    fig,ax=plt.subplots(figsize=(9,5))
    # 繪製水平 F1 長條圖。
    bars=ax.barh([f"Trial {i}" for i in top.trial],top.val_weighted_f1,color=GREEN)
    # 在長條旁標示分數。
    ax.bar_label(bars,fmt="%.4f",padding=4)
    # 設定橫軸範圍及圖表標題。
    ax.set(xlim=(0,1.12),xlabel="Internal validation Weighted F1",
           title="M02 | Top 10 Converged Configurations")
    # 儲存前十名圖表。
    save_fig(fig,"03_top10_parameters.png")

    # 最佳參數重新 fit 全部官方 train，official dev 不參與搜尋。
    # 依最佳參數建立新的向量化器。
    v = make_vectorizer(cfg)
    # 以全部官方訓練資料重新建立 TF-IDF 特徵。
    Xfull=csr_matrix(v.fit_transform(tr_full[TEXT]))
    # 重新訓練最佳 SVM 模型。
    model, converged=fit_svm(cfg,Xfull,tr_full.label.to_numpy())
    # 若最終模型未收斂則停止輸出。
    if not converged:
        raise RuntimeError("最佳模型在完整訓練集未收斂，停止輸出最終模型")
    # 將向量化器與分類器組合成 Pipeline。
    pipeline=Pipeline([("tfidf",v),("classifier",model)])
    # 保存完整模型供後續預測使用。
    joblib.dump(pipeline,MODELS/"m02_linear_svm.joblib")
    # 預測完整訓練集。
    tp=pipeline.predict(tr_full[TEXT])
    # 預測官方開發集。
    pred=pipeline.predict(dev[TEXT])
    # 取得各類別決策分數，並非機率。
    margins=pipeline.decision_function(dev[TEXT])
    # 核對官方開發集參考標籤。
    check_reference(dev,dev_ref)
    # 計算訓練集及開發集的分類指標。
    a,b=metrics(tr_full.label,tp),metrics(dev.label,pred)
    # 分別處理兩個集合的方向一致性。
    for df0,pr,ref,sco,name in [(tr_full,tp,train_ref,a,"train"),(dev,pred,dev_ref,b,"dev")]:
        # 取得一致性指標與詳細配對結果。
        d,detail=directional(ref,df0.instance_id,pr)
        # 將一致性指標加入原有評估結果。
        sco.update(d)
        # 保存各集合的配對明細。
        detail.to_csv(TABLE/f"{name}_consistency.csv",index=False)
    # 彙整模型、亂數種子、最佳設定及評估結果。
    summary={"model":"M02_TFIDF_LinearSVM","seed":SEED,
             "best_config":winner,"train":a,"official_dev":b,
             "score_note":"Local SoftCons/HardCons, not official scorer",
             "margin_note":"LinearSVC decision_function values are not probabilities"}
    # 輸出 JSON 格式的實驗摘要。
    (OUT/"metrics.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    # 輸出 CSV 格式的最終指標。
    pd.DataFrame({"train":a,"official_dev":b}).to_csv(TABLE/"final_metrics.csv")

    # 建立開發集提交資料表。
    submission=pd.DataFrame({"instance_id":dev.instance_id,"label":pred})
    # 讀取官方開發集提交模板。
    template=read_data("dev","submission_template")
    # 檢查預測與模板 ID 是否一致。
    if set(template.instance_id)!=set(submission.instance_id):
        raise ValueError("提交模板 ID 不一致")
    # 依模板順序合併預測並輸出 CSV。
    template[["instance_id"]].merge(submission,on="instance_id",validate="one_to_one").to_csv(
        OUT/"dev_submission.csv",index=False)
    # 複製原始 ID、文字及真實標籤作為分析表。
    detail=dev[["instance_id",*TEXT,"label"]].copy()
    # 加入預測標籤。
    detail["prediction"]=pred
    # 標記每筆預測是否正確。
    detail["correct"]=detail.label.eq(detail.prediction)
    # 依模型類別順序逐一加入決策分數。
    for i,name in enumerate(pipeline.classes_):
        detail[f"margin_{name}"]=margins[:,i]
    # 保存所有開發集預測結果。
    detail.to_csv(TABLE/"dev_predictions.csv",index=False)
    # 另外保存錯誤預測，方便分析。
    detail[~detail.correct].to_csv(TABLE/"dev_errors.csv",index=False)
    # 產生各類別的 Precision、Recall、F1 及 Support。
    report=pd.DataFrame(classification_report(dev.label,pred,labels=LABELS,
                         output_dict=True,zero_division=0)).T
    # 儲存分類報告。
    report.to_csv(TABLE/"classification_report.csv")
    # 計算混淆矩陣，列為真實類別，欄為預測類別。
    cm=confusion_matrix(dev.label,pred,labels=LABELS)
    # 輸出混淆矩陣數值。
    pd.DataFrame(cm,index=LABELS,columns=LABELS).to_csv(TABLE/"confusion_matrix.csv")
    # 建立混淆矩陣圖。
    fig,ax=plt.subplots(figsize=(7,6))
    # 依數值大小套用自訂漸層色。
    im=ax.imshow(cm,cmap=LinearSegmentedColormap.from_list("beige",[BG,GREEN,"#243E45"]))
    # 逐列走訪真實類別。
    for i in range(len(LABELS)):
        # 逐欄走訪預測類別。
        for j in range(len(LABELS)):
            # 在格子中央標出樣本數，依背景深淺調整字色。
            ax.text(j,i,str(cm[i,j]),ha="center",va="center",
                    color="white" if cm[i,j]>cm.max()*.55 else INK)
    # 設定預測類別的橫軸標籤。
    ax.set_xticks(range(4),[SHORT[x] for x in LABELS],rotation=20,ha="right")
    # 設定真實類別的縱軸標籤。
    ax.set_yticks(range(4),[SHORT[x] for x in LABELS])
    # 設定座標名稱與標題。
    ax.set(xlabel="Predicted",ylabel="Gold",title="M02 | Development Confusion Matrix")
    # 加入顏色對應數值的色條。
    fig.colorbar(im,ax=ax,shrink=.8)
    # 保存混淆矩陣圖。
    save_fig(fig,"04_confusion_matrix.png")

    # 指定最終比較的五項指標。
    ks=["accuracy","weighted_f1","macro_f1","soft_cons","hard_cons"]
    # 建立各指標在橫軸的位置。
    x=np.arange(len(ks))
    # 建立最終指標比較圖。
    fig,ax=plt.subplots(figsize=(10,5))
    # 將訓練集及開發集的長條分開排列。
    for shift,score,color,label in [(-.19,a,BLUE,"Train"),(.19,b,BROWN,"Official dev")]:
        # 依指定偏移量繪製長條。
        bars=ax.bar(x+shift,[score[k] for k in ks],.36,color=color,label=label)
        # 以百分比顯示各指標數值。
        ax.bar_label(bars,labels=[f"{score[k]:.1%}" for k in ks],padding=3)
    # 設定指標名稱。
    ax.set_xticks(x,["Accuracy","Weighted F1","Macro F1","SoftCons","HardCons"])
    # 保留長條上方顯示標籤的空間。
    ax.set_ylim(0,1.15)
    # 設定圖表標題及間距。
    ax.set_title("M02 | Final Metrics",pad=34)
    # 將圖例放在圖表上方。
    ax.legend(loc="lower center",bbox_to_anchor=(.5,1.01),ncol=2,frameon=False)
    # 保存最終指標比較圖。
    save_fig(fig,"05_final_metrics.png")

    # 建立各類別表現比較圖。
    fig,ax=plt.subplots(figsize=(9,5))
    # 建立四個類別的橫軸位置。
    x=np.arange(4)
    # 分別繪製 Precision、Recall 與 F1。
    for shift,col,color in [(-.25,"precision",GREEN),(0,"recall",BLUE),(.25,"f1-score",BROWN)]:
        # 依固定標籤順序取得指標數值。
        vals=report.loc[LABELS,col].to_numpy()
        # 利用偏移量將三項長條並排。
        bars=ax.bar(x+shift,vals,.23,color=color,label=col)
        # 標示各長條的指標數值。
        ax.bar_label(bars,fmt="%.2f",fontsize=9,padding=3)
    # 設定各類別的簡短名稱。
    ax.set_xticks(x,[SHORT[x] for x in LABELS])
    # 設定縱軸顯示範圍。
    ax.set_ylim(0,1.14)
    # 設定圖表標題。
    ax.set_title("M02 | Per-Class Development Metrics",pad=34)
    # 將三項指標的圖例排列於上方。
    ax.legend(loc="lower center",bbox_to_anchor=(.5,1.01),ncol=3,frameon=False)
    # 保存各類別表現圖。
    save_fig(fig,"06_class_performance.png")
    # 在終端機輸出完整實驗摘要。
    print(json.dumps(summary,indent=2))
    # 顯示輸出資料夾位置。
    print(f"Outputs: {OUT}")


# 載入已儲存模型並對新資料進行預測。
def predict(path,destination):
    # 讀取輸入 CSV 並保留字串格式。
    df=pd.read_csv(path,dtype=str,keep_default_na=False)
    # 檢查必要欄位及 ID 是否重複。
    if not set(["instance_id",*TEXT]).issubset(df.columns) or df.instance_id.duplicated().any():
        raise ValueError("測試 CSV 需唯一 instance_id、text1、text2")
    # 載入先前儲存的完整 Pipeline。
    model=joblib.load(MODELS/"m02_linear_svm.joblib")
    # 建立預測檔案所在的資料夾。
    destination.parent.mkdir(parents=True,exist_ok=True)
    # 預測文字類別並輸出 ID 與標籤。
    pd.DataFrame({"instance_id":df.instance_id,"label":model.predict(df[TEXT])}).to_csv(destination,index=False)


# 只有直接執行此檔案才進入命令列流程。
if __name__=="__main__":
    # 建立命令列參數解析器。
    parser=argparse.ArgumentParser()
    # 指定選用的預測資料路徑。
    parser.add_argument("--predict",type=Path)
    # 指定預測輸出路徑及預設檔名。
    parser.add_argument("--output",type=Path,default=OUT/"test_submission.csv")
    # 解析使用者提供的參數。
    args=parser.parse_args()
    # 若有指定預測檔案，執行預測模式。
    if args.predict:
        # 使用指定輸入及輸出路徑。
        predict(args.predict,args.output)
    # 沒有指定預測檔案時進入訓練模式。
    else:
        # 執行完整訓練與評估流程。
        train()
