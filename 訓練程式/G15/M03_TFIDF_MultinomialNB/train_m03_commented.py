"""M03 – TF-IDF + Multinomial Naive Bayes（DiCo-NLI Track 1 English）"""
# Path 用來組合與管理檔案路徑。
from pathlib import Path
# product 產生超參數的笛卡兒積。
from itertools import product
# argparse 解析命令列參數。
import argparse
# json 用來儲存及輸出實驗設定與結果。
import json
# time 用來量測模型訓練耗時。
import time

# joblib 用來儲存及載入訓練完成的模型。
import joblib
# 載入 Matplotlib 繪圖套件。
import matplotlib
# 使用不需圖形介面的 Agg 後端，方便直接輸出圖片。
matplotlib.use("Agg")
# 載入常用繪圖介面。
import matplotlib.pyplot as plt
# 建立自訂的連續色階。
from matplotlib.colors import LinearSegmentedColormap
# NumPy 提供陣列及數值運算。
import numpy as np
# Pandas 用來處理 CSV 與表格資料。
import pandas as pd
# CSR 稀疏矩陣可減少文字向量的記憶體使用量。
from scipy.sparse import csr_matrix
# ColumnTransformer 對不同欄位分別執行特徵轉換。
from sklearn.compose import ColumnTransformer
# TF-IDF 將文字轉換為非負的詞彙權重向量。
from sklearn.feature_extraction.text import TfidfVectorizer
# 載入多項式樸素貝氏分類器。
from sklearn.naive_bayes import MultinomialNB
# 分層分組切分兼顧類別比例與配對完整性。
from sklearn.model_selection import StratifiedGroupKFold
# 載入準確率、F1、分類報告、混淆矩陣及對數損失函式。
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix, log_loss
# Pipeline 串接文字轉換與分類器。
from sklearn.pipeline import Pipeline

# 取得本程式所在的資料夾，不依賴終端機的目前工作目錄。
ROOT = Path(__file__).resolve().parent
# 指定資料集資料夾。
DATA = ROOT / "data"
# 指定實驗輸出資料夾。
OUT = ROOT / "outputs"
# 指定圖表輸出位置。
FIG = OUT / "figures"
# 指定 CSV 表格輸出位置。
TABLE = OUT / "tables"
# 指定訓練模型儲存位置。
MODELS = OUT / "models"
# 固定亂數種子，使資料切分可重現。
SEED = 42
# 只選擇前提與假設文字作為模型輸入。
TEXT = ["text1", "text2"]
# 將四種類別依字母順序排列，統一評估與機率欄位順序。
LABELS = sorted(["EQUIVALENCE", "FORWARD_ENTAILMENT", "BACKWARD_ENTAILMENT", "NEGATIVE_OTHER"])
# 定義圖表顯示的簡短類別名稱。
SHORT = {"BACKWARD_ENTAILMENT":"Backward", "EQUIVALENCE":"Equivalence",
         "FORWARD_ENTAILMENT":"Forward", "NEGATIVE_OTHER":"Other"}
# 定義交換前提與假設時的可逆標籤對應；不包含 NEGATIVE_OTHER。
REV = {"EQUIVALENCE":"EQUIVALENCE", "FORWARD_ENTAILMENT":"BACKWARD_ENTAILMENT",
       "BACKWARD_ENTAILMENT":"FORWARD_ENTAILMENT"}
# 統一圖表使用的米色背景及配色。
BG, BLUE, GREEN, BROWN, INK = "#F5EFE2", "#567787", "#658574", "#B78352", "#3D352C"

# 2 × 3 × 8 × 2 = 96 個不同設定。
# 定義網格搜尋的候選超參數。
GRID = {
    # 比較 unigram 與 unigram 加 bigram 特徵。
    "ngram_range": [(1, 1), (1, 2)],
    # 詞彙至少出現在指定數量的文件中才會保留。
    "min_df": [1, 2, 3],
    # alpha 為加法平滑強度，避免未觀察到的詞造成零機率。
    "alpha": [0.0001, 0.001, 0.01, 0.1, 0.3, 1.0, 3.0, 10.0],
    # True 根據訓練資料估計類別先驗；False 採均勻先驗。
    "fit_prior": [True, False],
}
# 固定基準向量設定，後續只改變 alpha 進行初步探索。
BASE = dict(ngram_range=(1, 2), min_df=1, fit_prior=True)
# 統一設定 Matplotlib 圖表外觀。
plt.rcParams.update({
    # 設定圖表背景顏色。
    "figure.facecolor":BG, "axes.facecolor":BG, "savefig.facecolor":BG,
    # 設定文字、座標軸標籤與刻度顏色。
    "text.color":INK, "axes.labelcolor":INK, "xtick.color":INK, "ytick.color":INK,
    # 設定邊框顏色並隱藏上方與右方邊框。
    "axes.edgecolor":"#C9BDA9", "axes.spines.top":False, "axes.spines.right":False,
    # 設定字體大小與標題粗細。
    "font.size":11, "axes.titleweight":"bold",
})


# 讀取指定資料切分與檔案種類的 CSV。
def read_data(split, kind="participant_labeled"):
    # 依官方檔名規則組合檔名。
    stem = f"dico_nli_{split}_track1_{kind}"
    # 依序尋找原始檔名與下載後帶 (1) 的檔名。
    file = next((p for p in [DATA/f"{stem}.csv", DATA/f"{stem}(1).csv"] if p.exists()), None)
    # 若兩種檔名都不存在，停止並提示資料位置。
    if file is None:
        raise FileNotFoundError(f"請將 {stem}.csv 放在 {DATA}")
    # 所有欄位以字串讀取，空字串不自動轉成 NaN。
    df = pd.read_csv(file, dtype=str, keep_default_na=False)
    # 確認樣本 ID 欄位存在，且沒有空白或重複 ID。
    if "instance_id" not in df or df.instance_id.eq("").any() or df.instance_id.duplicated().any():
        raise ValueError(f"instance_id 缺失或重複：{file}")
    # 回傳讀取完成的資料表。
    return df


# 依指定超參數建立 TF-IDF 特徵轉換器。
def make_vectorizer(cfg):
    # 與 M01 相同：分開編碼前提和假設，保留順序及否定詞。
    # 內部函式每次建立一個獨立的向量器。
    def tfidf():
        # 建立 TF-IDF 向量器。
        return TfidfVectorizer(
            # 統一小寫，並設定單詞或相鄰雙詞特徵。
            lowercase=True, ngram_range=tuple(cfg["ngram_range"]),
            # 設定最低文件頻率、對數詞頻與 L2 正規化。
            min_df=cfg["min_df"], sublinear_tf=True, norm="l2",
            # 允許單字元詞彙的 Unicode 分詞規則。
            token_pattern=r"(?u)\b\w+\b",
        )
    # 將兩個文字欄位的特徵分開建立後再合併。
    return ColumnTransformer(
        # text1 為前提，text2 為假設，各使用自己的向量器。
        [("premise", tfidf(), "text1"), ("hypothesis", tfidf(), "text2")],
        # 盡可能保留稀疏矩陣形式。
        sparse_threshold=1.0,
    )


# 使用指定設定訓練多項式樸素貝氏分類器。
def fit_nb(cfg, X, y):
    # 非負 TF-IDF 作為加權詞頻；MNB 直接估計條件機率及類別先驗。
    # alpha > 0 防止未見詞的零機率，無需迭代求解或 Early Stopping。
    # 設定平滑強度及是否從資料估計類別先驗。
    model = MultinomialNB(alpha=cfg["alpha"], fit_prior=cfg["fit_prior"])
    # 根據非負特徵與標籤估計模型參數。
    model.fit(X, y)
    # 回傳訓練完成的分類器。
    return model


# 計算分類表現，輸入真實標籤、預測標籤與預測機率。
def metrics(y, pred, prob):
    return {
        # Accuracy 為正確分類的樣本比例。
        "accuracy": float(accuracy_score(y, pred)),
        # Weighted F1 依各類別的真實樣本數加權平均。
        "weighted_f1": float(f1_score(y, pred, average="weighted", zero_division=0)),
        # Macro F1 對各類別的 F1 給予相同權重。
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        # Log Loss 衡量真實標籤所獲預測機率，越低越好。
        "log_loss": float(log_loss(y, prob, labels=LABELS)),
    }


# 計算本地實作的方向一致性指標及配對明細。
def directional(reference, ids, pred):
    # 只在模型評估階段使用 reverse_pair_id，絕不加入文字特徵。
    # 轉為清單，保持樣本 ID 的原始順序。
    ids = list(ids)
    # 檢查預測數量是否一致，以及 ID 是否唯一。
    if len(ids) != len(pred) or len(set(ids)) != len(ids):
        raise ValueError("ID 數量錯誤")
    # 依指定 ID 對齊參考答案。
    gold = reference.set_index("instance_id").loc[ids]
    # 建立樣本 ID 對應預測標籤的字典。
    p = dict(zip(ids, pred))
    # seen 記錄已計算配對，rows 保存每組明細。
    seen, rows = set(), []
    # 逐一處理參考答案中的樣本。
    for i, row in gold.iterrows():
        # 只處理 REV 定義的可逆類別。
        if row.label not in REV:
            continue
        # 取得目前樣本的反向配對 ID。
        j = row.reverse_pair_id
        # 確認配對存在、不是自己、可互相指回且真實標籤符合反向規則。
        if (j not in gold.index or j == i or
            gold.loc[j, "reverse_pair_id"] != i or gold.loc[j, "label"] != REV[row.label]):
            raise ValueError(f"可逆配對缺失或不一致：{i}")
        # 使用無順序集合表示一組配對，避免正反方向重複計算。
        key = frozenset((i, j))
        # 已計算過的配對直接跳過。
        if key in seen:
            continue
        # 標記配對已處理。
        seen.add(key)
        # 取得原方向與反方向的預測標籤。
        a, b = p[i], p[j]
        # 儲存配對 ID、真實標籤及兩個方向的預測結果。
        rows.append({"instance_id":i, "reverse_pair_id":j,
                     "gold":row.label, "prediction":a, "reverse_prediction":b,
                     # SoftCons：兩個預測符合反向標籤規則即記為 1。
                     "soft":int(a in REV and REV[a] == b),
                     # HardCons：兩個方向均預測正確才記為 1。
                     "hard":int(a == row.label and b == gold.loc[j, "label"])})
    # 若沒有可逆配對，無法計算此指標。
    if not rows:
        raise ValueError("無可逆配對")
    # 將配對結果轉為表格。
    detail = pd.DataFrame(rows)
    # 回傳兩種一致性的平均值、配對數及詳細表格。
    return {"soft_cons":float(detail.soft.mean()), "hard_cons":float(detail.hard.mean()),
            "reversible_pairs":len(detail)}, detail


# 檢查 participant 與 reference 的真實標籤是否一致。
def check_reference(df, ref):
    # 依 participant 的樣本順序重新排列 reference 標籤。
    aligned = ref.set_index("instance_id").loc[df.instance_id, "label"].to_numpy()
    # 比較兩份標籤陣列是否完全一致。
    if not np.array_equal(aligned, df.label.to_numpy()):
        raise ValueError("reference 與 participant 標籤不吻合")


# 將圖表存檔並釋放繪圖資源。
def save_fig(fig, name):
    # 以 220 DPI 儲存圖表，裁切多餘空白並保留邊距。
    fig.savefig(FIG/name, dpi=220, bbox_inches="tight", facecolor=BG, pad_inches=.2)
    # 關閉圖表，避免大量繪圖時累積記憶體。
    plt.close(fig)


# 繪製不同 alpha 設定下的模型表現與泛化差距。
def plot_alpha_curve(df, prefix, title):
    # 依 alpha 大小排序，確保曲線連接順序正確。
    df = df.sort_values("alpha")
    # 依驗證 F1、一致性、較大 alpha 與較小 trial 編號選出曲線最佳設定。
    top = df.sort_values(["val_weighted_f1","val_hard_cons","val_soft_cons","alpha","trial"],
                         ascending=[False,False,False,False,True]).iloc[0]
    # 分別繪製 Weighted F1 與 Log Loss 曲線。
    for metric, label in [("weighted_f1","Weighted F1"), ("log_loss","Log Loss")]:
        # 建立畫布與座標軸。
        fig, ax = plt.subplots(figsize=(9,5))
        # 繪製內部訓練集的指標曲線。
        ax.plot(df.alpha, df[f"train_{metric}"], "o-", color=BLUE, label="Train")
        # 繪製內部驗證集的指標曲線。
        ax.plot(df.alpha, df[f"val_{metric}"], "o-", color=BROWN, label="Internal validation")
        # 用垂直虛線標記依 F1 等條件選出的最佳 alpha。
        ax.axvline(top.alpha, color=GREEN, linestyle="--", label=f"Best F1 on curve alpha={top.alpha:g}")
        # 將 alpha 軸設成對數尺度，並設定標籤與標題。
        ax.set(xscale="log", xlabel="alpha (log scale)", ylabel=label, title=f"{title} | {label}")
        # 只有 F1 圖固定 Y 軸範圍；Log Loss 不限制為 0 到 1。
        if metric=="weighted_f1":
            ax.set_ylim(0,1.05)
        # 顯示淡色格線。
        ax.grid(alpha=.2)
        # 顯示圖例。
        ax.legend(facecolor=BG)
        # 依指標名稱儲存圖片。
        save_fig(fig, f"{prefix}_{metric}.png")
    # 比較不同平滑強度的泛化差距，不把 alpha 視為時間或 epoch。
    # 建立泛化差距圖表。
    fig, ax = plt.subplots(figsize=(9,4.5))
    # 泛化差距為訓練 F1 減去驗證 F1。
    ax.plot(df.alpha, df.train_weighted_f1 - df.val_weighted_f1, "o-", color=BROWN)
    # 設定對數橫軸與差距圖標題。
    ax.set(xscale="log", xlabel="alpha (log scale)", ylabel="Train F1 − Validation F1",
           title=title+" | Generalization Gap")
    # 顯示格線。
    ax.grid(alpha=.2)
    # 儲存泛化差距圖。
    save_fig(fig, f"{prefix}_gap.png")


# 主要訓練流程：讀取、切分、搜尋、重新訓練、評估及輸出。
def train():
    # 逐一建立各輸出資料夾。
    for folder in (OUT, FIG, TABLE, MODELS):
        # 若資料夾已存在則不報錯，必要時建立上層資料夾。
        folder.mkdir(parents=True, exist_ok=True)
    # 讀取完整官方訓練資料。
    tr_full = read_data("train")
    # 讀取官方開發資料。
    dev = read_data("dev")
    # 讀取官方訓練集參考答案與配對資料。
    train_ref = read_data("train", "reference")
    # 讀取官方開發集參考答案與配對資料。
    dev_ref = read_data("dev", "reference")
    # 逐一檢查訓練集與開發集。
    for df in (tr_full, dev):
        # 確認文字、配對 ID 及標籤欄位存在。
        if not set(TEXT+["pair_id","label"]).issubset(df.columns):
            raise ValueError("缺少必要欄位")
        # 檢查標籤合法且配對 ID 非空白。
        if not df.label.isin(LABELS).all() or df.pair_id.eq("").any():
            raise ValueError("未知標籤或缺少 pair_id")
    # 禁止官方訓練集與開發集出現相同 pair_id。
    if set(tr_full.pair_id) & set(dev.pair_id):
        raise ValueError("train/dev 配對重疊")
    # 確認訓練集的兩份真實標籤一致。
    check_reference(tr_full, train_ref)
    # 與 M01 相同的單折、約 80/20 分組切分。
    # 設定五折分層分組切分器。
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    # 只取第一折作為內部驗證；不是完整五折交叉驗證。
    ti, vi = next(splitter.split(tr_full[TEXT], tr_full.label, groups=tr_full.pair_id))
    # 依索引建立內部訓練集與驗證集副本。
    tr, val = tr_full.iloc[ti].copy(), tr_full.iloc[vi].copy()
    # 確認兩個內部集合的配對 ID 不重疊。
    if set(tr.pair_id) & set(val.pair_id):
        raise ValueError("內部切分有配對洩漏")
    # 確認兩個內部集合都包含四種類別。
    if set(tr.label) != set(LABELS) or set(val.label) != set(LABELS):
        raise ValueError("內部切分缺類別")
    # 保存各樣本的內部切分歸屬，以便重現實驗。
    pd.concat([tr[["instance_id"]].assign(split="train"),
               val[["instance_id"]].assign(split="validation")]).to_csv(
        TABLE/"internal_split.csv", index=False)
    # 顯示各集合的實際樣本數。
    print(f"Internal train: {len(tr)}, internal validation: {len(val)}, official dev: {len(dev)}")

    # 預先建立每種文字向量設定，僅在內部訓練集 fit，避免重複向量化。
    # 快取相同文字向量設定的矩陣。
    cache = {}
    # 保存各組超參數的評估結果。
    results = []
    # 依設定取得訓練與驗證特徵矩陣。
    def vectors(cfg):
        # 以 n-gram 範圍與最低文件頻率作為快取鍵。
        key = (tuple(cfg["ngram_range"]), cfg["min_df"])
        # 若尚未建立這組文字特徵才重新計算。
        if key not in cache:
            # 建立對應的文字向量器。
            v = make_vectorizer(cfg)
            # 只用內部訓練資料 fit，驗證資料只 transform，避免特徵洩漏。
            cache[key] = (csr_matrix(v.fit_transform(tr[TEXT])), csr_matrix(v.transform(val[TEXT])))
        # 回傳快取中的兩份稀疏矩陣。
        return cache[key]

    # 訓練並評估單一超參數組合。
    def evaluate_config(cfg, trial):
        # 取得該組合的文字特徵矩陣。
        Xtr, Xval = vectors(cfg)
        # 記錄訓練開始時間。
        start = time.perf_counter()
        # 使用內部訓練集訓練 MNB。
        model = fit_nb(cfg, Xtr, tr.label.to_numpy())
        # 計算模型 fit 的耗時（不含前面的向量化）。
        elapsed = time.perf_counter()-start
        # 分別預測內部訓練集與驗證集標籤。
        tp, vp = model.predict(Xtr), model.predict(Xval)
        # 計算兩個集合的分類指標與 Log Loss。
        a, b = metrics(tr.label, tp, model.predict_proba(Xtr)), metrics(val.label, vp, model.predict_proba(Xval))
        # 使用訓練集 reference 計算內部驗證集的一致性；忽略明細。
        consistency, _ = directional(train_ref, val.instance_id, vp)
        # 建立結果字典，記錄組別、參數、耗時與各項指標。
        row = dict(trial=trial, **cfg, fit_seconds=elapsed,
                   # 為訓練指標加上 train_ 前綴。
                   **{f"train_{k}":v for k,v in a.items()},
                   # 為驗證分類指標加上 val_ 前綴。
                   **{f"val_{k}":v for k,v in b.items()},
                   # 為驗證方向一致性指標加上 val_ 前綴。
                   **{f"val_{k}":v for k,v in consistency.items()})
        # 計算訓練 F1 與驗證 F1 的差距。
        row["f1_gap"] = a["weighted_f1"]-b["weighted_f1"]
        # 在終端機印出本組參數與評估結果。
        print(f"Trial {trial:02d}: alpha={cfg['alpha']:g}, ngram={cfg['ngram_range']}, "
              f"min_df={cfg['min_df']}, fit_prior={cfg['fit_prior']} | "
              f"Train F1={a['weighted_f1']:.4f} Val F1={b['weighted_f1']:.4f} "
              f"Val Loss={b['log_loss']:.4f}")
        # 回傳單組實驗結果。
        return row

    # 先跑 baseline alpha 探索，再跑剩餘組合；初始探索結果直接納入 96 組網格。
    # 依網格字典的順序取得參數名稱。
    keys = list(GRID)
    # 將參數設定轉換為可比較及去重的 tuple。
    def key(cfg):
        return tuple(cfg[k] for k in keys)
    # 固定 BASE 設定，逐一測試所有 alpha。
    probes = [dict(**BASE,alpha=a) for a in GRID["alpha"]]
    # 建立所有候選超參數的笛卡兒積。
    grid = [dict(zip(keys, values)) for values in product(*(GRID[k] for k in keys))]
    # 記錄已加入的設定，避免重複實驗。
    seen = set()
    # 保存實際執行的參數順序。
    ordered = []
    # 優先安排基準探索，再加入完整網格。
    for cfg in probes+grid:
        # 只有尚未出現過的設定才加入。
        if key(cfg) not in seen:
            # 將設定標記為已出現。
            seen.add(key(cfg))
            # 加入待執行清單。
            ordered.append(cfg)
    # 顯示去重後的參數組合數量。
    print(f"Unique hyperparameter combinations: {len(ordered)}")

    # 依序執行每一組超參數，編號從 1 開始。
    for i,cfg in enumerate(ordered,start=1):
        # 訓練與評估目前組合。
        row = evaluate_config(cfg,i)
        # 保存本組結果。
        results.append(row)
        # 每完成一組即更新 CSV，保留已完成的結果。
        pd.DataFrame(results).to_csv(TABLE/"search_results.csv", index=False)
        # 基準 alpha 探索全部完成時輸出其結果。
        if i==len(probes):
            # 將基準探索結果轉為表格。
            probe = pd.DataFrame(results)
            # 儲存基準 alpha 曲線原始數據。
            probe.to_csv(TABLE/"probe_alpha_curve.csv", index=False)
            # 繪製基準 alpha 探索曲線。
            plot_alpha_curve(probe,"01_probe_alpha_curve","M03 | Baseline Alpha Sweep")

    # 主標準與 M01 一致：內部驗證 Weighted F1 最大。
    # 同分時以 HardCons、SoftCons 較高優先，再選較大 alpha（較強平滑）。
    # 將所有實驗結果轉為 DataFrame。
    df = pd.DataFrame(results)
    # 依驗證 F1、HardCons、SoftCons、較大 alpha、較小 trial 排名。
    ranked = df.sort_values(["val_weighted_f1","val_hard_cons",
                             "val_soft_cons","alpha","trial"],
                            ascending=[False,False,False,False,True])
    # 儲存排序後的完整搜尋結果。
    ranked.to_csv(TABLE/"search_results_ranked.csv",index=False)
    # 取得第一名的實驗編號。
    best_id = int(ranked.iloc[0].trial)
    # 從原始結果清單取得最佳設定及指標。
    winner = next(row for row in results if row["trial"]==best_id)
    # 只擷取模型所需的超參數。
    cfg = {k:winner[k] for k in keys}
    # 以 JSON 保存最佳組別資訊。
    (OUT/"best_config.json").write_text(json.dumps(winner,indent=2),encoding="utf-8")
    # 篩選與最佳設定具有相同 n-gram、min_df 及 fit_prior 的組別。
    same = df[df.ngram_range.map(lambda t: tuple(t)==tuple(cfg["ngram_range"])) &
              df.min_df.eq(cfg["min_df"]) &
              df.fit_prior.eq(cfg["fit_prior"])]
    # 繪製最佳文字設定下各 alpha 的表現曲線。
    plot_alpha_curve(same,"02_best_setting_alpha_curve","M03 | Selected TF-IDF Settings")
    # 選出前十名並反轉順序，方便水平長條圖閱讀。
    top=ranked.head(10).iloc[::-1]
    # 建立前十名圖表。
    fig,ax=plt.subplots(figsize=(9,5))
    # 以組別編號為標籤、驗證 Weighted F1 為長條長度。
    bars=ax.barh([f"Trial {i}" for i in top.trial],top.val_weighted_f1,color=GREEN)
    # 在長條旁顯示四位小數的分數。
    ax.bar_label(bars,fmt="%.4f",padding=4)
    # 設定圖表範圍及標題。
    ax.set(xlim=(0,1.12),xlabel="Internal validation Weighted F1",
           title="M03 | Top 10 Configurations")
    # 儲存前十名超參數圖。
    save_fig(fig,"03_top10_parameters.png")

    # 最佳參數重新 fit 全部官方 train，official dev 不參與搜尋。
    # 依最佳設定重新建立文字向量器。
    v = make_vectorizer(cfg)
    # 在完整官方訓練集重新 fit 並建立稀疏特徵矩陣。
    Xfull=csr_matrix(v.fit_transform(tr_full[TEXT]))
    # 使用完整官方訓練集重新訓練 MNB。
    model=fit_nb(cfg,Xfull,tr_full.label.to_numpy())
    # 串接已訓練的文字向量器與分類器。
    pipeline=Pipeline([("tfidf",v),("classifier",model)])
    # 將完整 Pipeline 儲存為 joblib 檔案。
    joblib.dump(pipeline,MODELS/"m03_multinomial_nb.joblib")
    # 預測完整官方訓練集標籤。
    tp=pipeline.predict(tr_full[TEXT])
    # 預測官方開發集標籤。
    pred=pipeline.predict(dev[TEXT])
    # 取得官方開發集的各類別預測機率。
    prob=pipeline.predict_proba(dev[TEXT])
    # 確認開發集真實標籤與 reference 一致。
    check_reference(dev,dev_ref)
    # 計算完整訓練集及官方開發集分類指標。
    a,b=metrics(tr_full.label,tp,pipeline.predict_proba(tr_full[TEXT])),metrics(dev.label,pred,prob)
    # 分別對兩個集合計算方向一致性。
    for df0,pr,ref,sco,name in [(tr_full,tp,train_ref,a,"train"),(dev,pred,dev_ref,b,"dev")]:
        # 取得一致性分數與逐配對明細。
        d,detail=directional(ref,df0.instance_id,pr)
        # 將一致性分數加入對應集合的指標字典。
        sco.update(d)
        # 分別保存訓練集及開發集的配對評估明細。
        detail.to_csv(TABLE/f"{name}_consistency.csv",index=False)
    # 建立最終實驗摘要，並註明本地評分與機率限制。
    summary={"model":"M03_TFIDF_MultinomialNB","seed":SEED,
             "best_config":winner,"train":a,"official_dev":b,
             "score_note":"Local SoftCons/HardCons, not official scorer",
             "probability_note":"MultinomialNB posterior probabilities; calibration not guaranteed"}
    # 將完整摘要寫入 JSON。
    (OUT/"metrics.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    # 以 CSV 保存兩個集合的最終指標。
    pd.DataFrame({"train":a,"official_dev":b}).to_csv(TABLE/"final_metrics.csv")

    # 建立官方開發集提交用的 ID 與預測標籤表格。
    submission=pd.DataFrame({"instance_id":dev.instance_id,"label":pred})
    # 讀取官方提交模板。
    template=read_data("dev","submission_template")
    # 確認預測 ID 與模板 ID 集合一致。
    if set(template.instance_id)!=set(submission.instance_id):
        raise ValueError("提交模板 ID 不一致")
    # 依模板順序合併預測，並驗證一對一關係後輸出 CSV。
    template[["instance_id"]].merge(submission,on="instance_id",validate="one_to_one").to_csv(
        OUT/"dev_submission.csv",index=False)
    # 建立含原始文字與真實標籤的預測明細表。
    detail=dev[["instance_id",*TEXT,"label"]].copy()
    # 加入預測類別欄位。
    detail["prediction"]=pred
    # 判斷每筆樣本是否預測正確。
    detail["correct"]=detail.label.eq(detail.prediction)
    # 依模型類別順序逐一加入預測機率欄位。
    for i,name in enumerate(pipeline.classes_):
        # 儲存目前類別對應的機率欄。
        detail[f"prob_{name}"]=prob[:,i]
    # 保存完整開發集預測明細。
    detail.to_csv(TABLE/"dev_predictions.csv",index=False)
    # 另外保存預測錯誤的樣本，方便錯誤分析。
    detail[~detail.correct].to_csv(TABLE/"dev_errors.csv",index=False)
    # 計算各類別的 Precision、Recall、F1 與 support 等資料。
    report=pd.DataFrame(classification_report(dev.label,pred,labels=LABELS,
                         output_dict=True,zero_division=0)).T
    # 儲存分類報告 CSV。
    report.to_csv(TABLE/"classification_report.csv")
    # 計算固定標籤順序的混淆矩陣。
    cm=confusion_matrix(dev.label,pred,labels=LABELS)
    # 以真實類別為列、預測類別為欄儲存混淆矩陣。
    pd.DataFrame(cm,index=LABELS,columns=LABELS).to_csv(TABLE/"confusion_matrix.csv")
    # 建立混淆矩陣畫布。
    fig,ax=plt.subplots(figsize=(7,6))
    # 使用自訂米色至深色的色階顯示數量。
    im=ax.imshow(cm,cmap=LinearSegmentedColormap.from_list("beige",[BG,GREEN,"#243E45"]))
    # 逐一遍歷真實類別。
    for i in range(len(LABELS)):
        # 逐一遍歷預測類別。
        for j in range(len(LABELS)):
            # 在每個格子中顯示樣本數，較深格子使用白色文字。
            ax.text(j,i,str(cm[i,j]),ha="center",va="center",
                    color="white" if cm[i,j]>cm.max()*.55 else INK)
    # 設定預測類別的 X 軸標籤。
    ax.set_xticks(range(4),[SHORT[x] for x in LABELS],rotation=20,ha="right")
    # 設定真實類別的 Y 軸標籤。
    ax.set_yticks(range(4),[SHORT[x] for x in LABELS])
    # 設定座標軸名稱與圖表標題。
    ax.set(xlabel="Predicted",ylabel="Gold",title="M03 | Development Confusion Matrix")
    # 加入表示數量的色階圖例。
    fig.colorbar(im,ax=ax,shrink=.8)
    # 儲存混淆矩陣圖片。
    save_fig(fig,"04_confusion_matrix.png")

    # 指定要比較的五項最終評估指標。
    ks=["accuracy","weighted_f1","macro_f1","soft_cons","hard_cons"]
    # 建立各指標在 X 軸的位置。
    x=np.arange(len(ks))
    # 建立最終指標比較圖。
    fig,ax=plt.subplots(figsize=(10,5))
    # 使用不同位移和顏色繪製訓練集與官方開發集。
    for shift,score,color,label in [(-.19,a,BLUE,"Train"),(.19,b,BROWN,"Official dev")]:
        # 依各指標分數繪製長條。
        bars=ax.bar(x+shift,[score[k] for k in ks],.36,color=color,label=label)
        # 在長條上方以百分比顯示分數。
        ax.bar_label(bars,labels=[f"{score[k]:.1%}" for k in ks],padding=3)
    # 設定各指標名稱。
    ax.set_xticks(x,["Accuracy","Weighted F1","Macro F1","SoftCons","HardCons"])
    # 保留長條上方的文字顯示空間。
    ax.set_ylim(0,1.15)
    # 設定圖表標題。
    ax.set_title("M03 | Final Metrics",pad=34)
    # 將圖例置於圖表上方，並排顯示兩個集合。
    ax.legend(loc="lower center",bbox_to_anchor=(.5,1.01),ncol=2,frameon=False)
    # 儲存最終指標圖。
    save_fig(fig,"05_final_metrics.png")

    # 建立各類別表現的比較圖。
    fig,ax=plt.subplots(figsize=(9,5))
    # 設定四種類別在 X 軸的位置。
    x=np.arange(4)
    # 分別繪製 Precision、Recall 與 F1-score 長條。
    for shift,col,color in [(-.25,"precision",GREEN),(0,"recall",BLUE),(.25,"f1-score",BROWN)]:
        # 依固定類別順序取得該指標的分數。
        vals=report.loc[LABELS,col].to_numpy()
        # 使用不同水平位移讓同類別的三根長條並排。
        bars=ax.bar(x+shift,vals,.23,color=color,label=col)
        # 在長條上顯示兩位小數的分數。
        ax.bar_label(bars,fmt="%.2f",fontsize=9,padding=3)
    # 設定各類別簡稱。
    ax.set_xticks(x,[SHORT[x] for x in LABELS])
    # 保留長條上方的顯示空間。
    ax.set_ylim(0,1.14)
    # 設定各類別表現圖標題。
    ax.set_title("M03 | Per-Class Development Metrics",pad=34)
    # 將三項指標的圖例放於圖表上方。
    ax.legend(loc="lower center",bbox_to_anchor=(.5,1.01),ncol=3,frameon=False)
    # 儲存各類別指標比較圖。
    save_fig(fig,"06_class_performance.png")
    # 以 JSON 格式在終端機顯示最終實驗摘要。
    print(json.dumps(summary,indent=2))
    # 顯示輸出資料夾位置。
    print(f"Outputs: {OUT}")


# 使用已儲存的模型對外部 CSV 進行預測。
def predict(path,destination):
    # 讀取待預測資料，保留字串及空白欄位。
    df=pd.read_csv(path,dtype=str,keep_default_na=False)
    # 檢查必要欄位是否存在以及 ID 是否重複。
    if not set(["instance_id",*TEXT]).issubset(df.columns) or df.instance_id.duplicated().any():
        raise ValueError("測試 CSV 需唯一 instance_id、text1、text2")
    # 載入訓練完成的 M03 Pipeline。
    model=joblib.load(MODELS/"m03_multinomial_nb.joblib")
    # 建立指定輸出路徑的上層資料夾。
    destination.parent.mkdir(parents=True,exist_ok=True)
    # 輸出每筆樣本的 ID 與預測標籤，不使用真實標籤。
    pd.DataFrame({"instance_id":df.instance_id,"label":model.predict(df[TEXT])}).to_csv(destination,index=False)


# 只有直接執行本檔案時才進入命令列流程。
if __name__=="__main__":
    # 建立命令列參數解析器。
    parser=argparse.ArgumentParser()
    # --predict 指定要預測的 CSV 路徑。
    parser.add_argument("--predict",type=Path)
    # --output 指定預測輸出路徑，預設為 test_submission.csv。
    parser.add_argument("--output",type=Path,default=OUT/"test_submission.csv")
    # 解析使用者傳入的命令列參數。
    args=parser.parse_args()
    # 若指定預測檔案，執行已訓練模型的預測流程。
    if args.predict:
        # 傳入預測資料與輸出路徑。
        predict(args.predict,args.output)
    else:
        # 若未指定預測檔案，執行完整訓練流程。
        train()
