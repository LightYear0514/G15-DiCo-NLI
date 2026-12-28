"""M04 – TF-IDF + XGBoost（DiCo-NLI Track 1 English）"""
# 使用 Path 以物件方式處理檔案及資料夾路徑。
from pathlib import Path
# product 用於產生超參數的笛卡兒積。
from itertools import product
# 解析命令列參數。
import argparse
# 讀寫 JSON 格式的實驗設定及結果。
import json
# 量測實驗執行時間。
import time

# 儲存及載入訓練完成的模型物件。
import joblib
# 載入繪圖套件並設定非互動式後端。
import matplotlib
# 使用 Agg 後端，無須開啟視窗即可輸出圖片。
matplotlib.use("Agg")
# 匯入繪製圖表的介面。
import matplotlib.pyplot as plt
# 建立自訂漸層色盤。
from matplotlib.colors import LinearSegmentedColormap
# 處理數值陣列及矩陣運算。
import numpy as np
# 處理 CSV 與表格資料。
import pandas as pd
# 使用 CSR 稀疏矩陣保存文字特徵，減少記憶體使用。
from scipy.sparse import csr_matrix
# 將不同欄位的特徵轉換結果合併。
from sklearn.compose import ColumnTransformer
# 將文字轉換為 TF-IDF 權重向量。
from sklearn.feature_extraction.text import TfidfVectorizer
# 匯入 XGBoost 分類器。
from xgboost import XGBClassifier
# 依標籤比例與群組進行資料切分。
from sklearn.model_selection import StratifiedGroupKFold
# 匯入分類正確率、F1、分類報告、混淆矩陣及對數損失指標。
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix, log_loss

# 取得目前程式所在的資料夾絕對路徑。
ROOT = Path(__file__).resolve().parent
# 指定輸入資料位置。
DATA = ROOT / "data"
# 指定所有實驗輸出的根目錄。
OUT = ROOT / "outputs"
# 圖表輸出資料夾。
FIG = OUT / "figures"
# 表格輸出資料夾。
TABLE = OUT / "tables"
# 模型儲存資料夾。
MODELS = OUT / "models"
# 固定亂數種子以提高可重現性。
SEED = 42
# 只使用兩個文字欄位作為模型輸入。
TEXT = ["text1", "text2"]
# 將四種類別依字母順序排列，統一標籤索引。
LABELS = sorted(["EQUIVALENCE", "FORWARD_ENTAILMENT", "BACKWARD_ENTAILMENT", "NEGATIVE_OTHER"])
# 設定圖表上使用的簡短類別名稱。
SHORT = {"BACKWARD_ENTAILMENT":"Backward", "EQUIVALENCE":"Equivalence",
         "FORWARD_ENTAILMENT":"Forward", "NEGATIVE_OTHER":"Other"}
# 定義可逆標籤的對應關係；NEGATIVE_OTHER 不列入此映射。
REV = {"EQUIVALENCE":"EQUIVALENCE", "FORWARD_ENTAILMENT":"BACKWARD_ENTAILMENT",
       "BACKWARD_ENTAILMENT":"FORWARD_ENTAILMENT"}
# 設定米色背景及圖表配色。
BG, BLUE, GREEN, BROWN, INK = "#F5EFE2", "#567787", "#658574", "#B78352", "#3D352C"

# 2 × 2 × 3 × 2 × 2 = 48 個不同組合。
# 定義超參數搜尋範圍。
GRID = {
    # 比較單詞特徵與單詞加相鄰雙詞特徵。
    "ngram_range": [(1, 1), (1, 2)],
    # 詞彙至少出現在指定數量的文件才保留。
    "min_df": [1, 2],
    # 比較不同決策樹最大深度，控制模型複雜度。
    "max_depth": [2, 4, 6],
    # 學習率控制每輪新增樹對預測的修正幅度。
    "learning_rate": [0.05, 0.1],
    # L2 正則化係數控制葉節點權重的懲罰強度。
    "reg_lambda": [1.0, 5.0],
}
# 設定第一組觀察模型的基準超參數。
BASE = dict(ngram_range=(1, 2), min_df=1, max_depth=4,
            learning_rate=0.1, reg_lambda=1.0)
# 預設每組訓練 300 個 boosting rounds。
MAX_ROUNDS = 300
# 每隔 10 輪建立一個分類指標檢查點。
CHECKPOINT_STEP = 10
# 預設使用四個運算執行緒。
THREADS = 4
# 將標籤清單轉為陣列，方便依索引還原文字標籤。
LABEL_ARRAY = np.array(LABELS)
# 建立文字標籤到整數類別 ID 的對照表。
LABEL_TO_ID = {name:i for i,name in enumerate(LABELS)}
# 統一 Matplotlib 圖表外觀。
plt.rcParams.update({
    "figure.facecolor":BG, "axes.facecolor":BG, "savefig.facecolor":BG,
    "text.color":INK, "axes.labelcolor":INK, "xtick.color":INK, "ytick.color":INK,
    "axes.edgecolor":"#C9BDA9", "axes.spines.top":False, "axes.spines.right":False,
    "font.size":11, "axes.titleweight":"bold",
})


# 讀取指定資料切分與檔案種類的 CSV。
def read_data(split, kind="participant_labeled"):
    # 依官方檔名格式組合檔名。
    stem = f"dico_nli_{split}_track1_{kind}"
    # 依序搜尋原始檔名與帶有 (1) 後綴的檔案。
    file = next((p for p in [DATA/f"{stem}.csv", DATA/f"{stem}(1).csv"] if p.exists()), None)
    # 找不到任何候選檔案時停止並提示位置。
    if file is None:
        raise FileNotFoundError(f"請將 {stem}.csv 放在 {DATA}")
    # 以字串讀取所有欄位，避免空字串被自動轉為 NaN。
    df = pd.read_csv(file, dtype=str, keep_default_na=False)
    # 檢查識別碼欄位是否缺失、空白或重複。
    if "instance_id" not in df or df.instance_id.eq("").any() or df.instance_id.duplicated().any():
        raise ValueError(f"instance_id 缺失或重複：{file}")
    # 回傳讀取並檢查完成的資料表。
    return df


# 依指定超參數建立兩欄文字的向量化器。
def make_vectorizer(cfg):
    # 與 M01 相同：分開編碼前提和假設，保留順序及否定詞。
    # 建立一個獨立的 TF-IDF 轉換器。
    def tfidf():
        return TfidfVectorizer(
            # 統一小寫並套用 n-gram 設定。
            lowercase=True, ngram_range=tuple(cfg["ngram_range"]),
            # 指定最低文件頻率、對數詞頻縮放及 L2 正規化。
            min_df=cfg["min_df"], sublinear_tf=True, norm="l2",
            # 允許 Unicode 單字字元，包含單字元詞彙。
            token_pattern=r"(?u)\b\w+\b",
        )
    # 將兩個欄位的向量化結果合併，保留前提與假設的區別。
    return ColumnTransformer(
        [("premise", tfidf(), "text1"), ("hypothesis", tfidf(), "text2")],
        # 盡可能維持稀疏輸出；後續仍會明確轉為 CSR。
        sparse_threshold=1.0,
    )


# 將文字類別轉換為 XGBoost 使用的整數 ID。
def encode(y):
    return np.array([LABEL_TO_ID[x] for x in y], dtype=np.int32)


# 建立指定超參數、訓練輪數及執行緒數的分類器。
def make_classifier(cfg, rounds, threads):
    # 四分類機率；hist 建樹可直接處理稀疏 TF-IDF。
    # boosting round 代表一輪加法建樹；此四分類通常每輪有四棵樹。
    return XGBClassifier(
        # 使用多類別機率目標，類別數為四。
        objective="multi:softprob", num_class=len(LABELS),
        # 記錄多類別對數損失並指定 boosting 輪數。
        eval_metric="mlogloss", n_estimators=rounds,
        # 設定樹深及學習率。
        max_depth=cfg["max_depth"], learning_rate=cfg["learning_rate"],
        # 設定 L2 正則化，L1 正則化設為零。
        reg_lambda=cfg["reg_lambda"], reg_alpha=0.0,
        # 每輪使用部分樣本及特徵，並設定最小子節點權重。
        subsample=0.8, colsample_bytree=0.8, min_child_weight=1,
        # 不設額外分裂增益門檻，採直方圖建樹並限制分箱數。
        gamma=0, tree_method="hist", max_bin=64,
        # 指定執行緒、亂數種子與訊息輸出等級。
        n_jobs=threads, random_state=SEED, verbosity=0,
    )


# 將每筆樣本最大機率所在欄位轉回原始文字類別。
def decode(prob):
    return LABEL_ARRAY[np.argmax(prob, axis=1)]


# 依訓練與驗證損失的變化偵測啟發式過擬合警訊。
def detect_overfit(history, delta=0.01, consecutive=5):
    # 連續 5 輪驗證 loss 超過先前最低值 + delta，
    # 同時訓練 loss 比該最低點的訓練 loss 更低，記錄第一輪警訊。
    # 初始化歷史最低驗證損失、對應訓練損失及連續警訊次數。
    best_loss, train_at_best, streak = float("inf"),float("inf"),0
    # 依序檢查每輪訓練紀錄。
    for row in history:
        # 驗證損失創新低時更新基準並清除連續警訊。
        if row["val_log_loss"] < best_loss:
            best_loss,train_at_best,streak=row["val_log_loss"],row["train_log_loss"],0
        # 驗證損失惡化且訓練損失下降時累積警訊。
        elif row["val_log_loss"]>best_loss+delta and row["train_log_loss"]<train_at_best:
            streak+=1
            # 達到連續次數門檻時回傳這段警訊的起始輪數。
            if streak>=consecutive:
                return row["round"]-consecutive+1
        else:
            # 條件不連續成立時重新計數。
            streak=0
    # 沒有符合條件的警訊則回傳 None。
    return None


# 統一計算分類結果與預測機率的評估指標。
def metrics(y, pred, prob):
    return {
        # 正確預測筆數占全部樣本的比例。
        "accuracy": float(accuracy_score(y, pred)),
        # 按各類別真實樣本數加權計算 F1。
        "weighted_f1": float(f1_score(y, pred, average="weighted", zero_division=0)),
        # 對四個類別的 F1 等權平均。
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        # 依真實類別的預測機率計算多類別對數損失。
        "log_loss": float(log_loss(y, prob, labels=LABELS)),
    }


# 計算正反方向配對的本地一致性指標。
def directional(reference, ids, pred):
    # 只在模型評估階段使用 reverse_pair_id，絕不加入文字特徵。
    # 將樣本 ID 轉為清單，便於檢查及對應。
    ids = list(ids)
    # 確認每筆預測具有唯一對應的樣本 ID。
    if len(ids) != len(pred) or len(set(ids)) != len(ids):
        raise ValueError("ID 數量錯誤")
    # 依輸入 ID 順序對齊參考資料。
    gold = reference.set_index("instance_id").loc[ids]
    # 建立 ID 到預測標籤的字典。
    p = dict(zip(ids, pred))
    # 分別保存已計算的配對及逐對評估結果。
    seen, rows = set(), []
    # 逐筆檢查參考標籤與反向配對。
    for i, row in gold.iterrows():
        # 跳過未定義可逆關係的標籤。
        if row.label not in REV:
            continue
        # 取得反向樣本的 ID。
        j = row.reverse_pair_id
        # 檢查反向樣本存在、非自身配對、雙向 ID 互指且標籤符合映射。
        if (j not in gold.index or j == i or
            gold.loc[j, "reverse_pair_id"] != i or gold.loc[j, "label"] != REV[row.label]):
            raise ValueError(f"可逆配對缺失或不一致：{i}")
        # 使用不分順序的集合表示一組正反配對。
        key = frozenset((i, j))
        # 已計算過的配對不再重複計分。
        if key in seen:
            continue
        # 將目前配對記入已處理集合。
        seen.add(key)
        # 取得兩個方向的模型預測標籤。
        a, b = p[i], p[j]
        # 記錄配對 ID、真實標籤、預測結果及兩種一致性分數。
        rows.append({"instance_id":i, "reverse_pair_id":j,
                     "gold":row.label, "prediction":a, "reverse_prediction":b,
                     # SoftCons：兩個預測標籤符合可逆映射即得一分。
                     "soft":int(a in REV and REV[a] == b),
                     # HardCons：兩個方向均預測正確才得一分。
                     "hard":int(a == row.label and b == gold.loc[j, "label"])})
    # 無可逆配對時無法計算一致性指標。
    if not rows:
        raise ValueError("無可逆配對")
    # 轉為表格，方便輸出及計算平均。
    detail = pd.DataFrame(rows)
    # 回傳兩種本地一致性平均值、配對數及詳細資料。
    return {"soft_cons":float(detail.soft.mean()), "hard_cons":float(detail.hard.mean()),
            "reversible_pairs":len(detail)}, detail


# 確認參考資料與參與者資料的真實標籤一致。
def check_reference(df, ref):
    # 以 instance_id 對齊參考標籤。
    aligned = ref.set_index("instance_id").loc[df.instance_id, "label"].to_numpy()
    # 若對齊後的標籤陣列不同則提出錯誤。
    if not np.array_equal(aligned, df.label.to_numpy()):
        raise ValueError("reference 與 participant 標籤不吻合")


# 將圖表存檔並釋放繪圖資源。
def save_fig(fig, name):
    # 以指定解析度及背景輸出圖片，裁切多餘空白。
    fig.savefig(FIG/name, dpi=220, bbox_inches="tight", facecolor=BG, pad_inches=.2)
    plt.close(fig)


# 繪製 boosting 過程的損失、分類表現及泛化差距。
def plot_history(history, checkpoints, best_round, warning_round, prefix, title):
    # 將每輪損失與檢查點紀錄轉為表格。
    h=pd.DataFrame(history)
    c=pd.DataFrame(checkpoints)
    # 損失使用每輪紀錄，F1 及正確率使用檢查點紀錄。
    for metric, label, data in [("log_loss","Multiclass Log Loss",h),
                                ("weighted_f1","Weighted F1",c),
                                ("accuracy","Accuracy",c)]:
        # 為目前指標建立新圖表。
        fig,ax=plt.subplots(figsize=(9,5))
        # 繪製訓練集指標曲線。
        ax.plot(data["round"],data[f"train_{metric}"],color=BLUE,lw=2,label="Train")
        # 繪製內部驗證集指標曲線。
        ax.plot(data["round"],data[f"val_{metric}"],color=BROWN,lw=2,label="Internal validation")
        # 以虛線標出依 F1 選出的最佳輪數。
        ax.axvline(best_round,color=GREEN,linestyle="--",label=f"Selected F1 round={best_round}")
        # 若有過擬合警訊，以陰影標示警訊開始至最後一輪。
        if warning_round is not None:
            ax.axvspan(warning_round,h["round"].max(),color=BROWN,alpha=.10,
                       label=f"Overfit warning={warning_round}")
        # 設定座標軸與圖名。
        ax.set(xlabel="Boosting round",ylabel=label,title=f"{title} | {label}")
        # 分類分數限制在適合 0 至 1 的顯示範圍。
        if metric!="log_loss":
            ax.set_ylim(0,1.05)
        # 加入格線及圖例，再儲存圖片。
        ax.grid(alpha=.2)
        ax.legend(facecolor=BG)
        save_fig(fig,f"{prefix}_{metric}.png")
    # 另外繪製訓練與驗證 Weighted F1 的差距。
    fig,ax=plt.subplots(figsize=(9,4.5))
    # 差距為訓練 F1 減去驗證 F1。
    ax.plot(c["round"],c.train_weighted_f1-c.val_weighted_f1,color=BROWN)
    # 標記選定輪數。
    ax.axvline(best_round,color=GREEN,linestyle="--")
    ax.set(xlabel="Boosting round",ylabel="Train F1 − Validation F1",
           title=title+" | Generalization Gap")
    ax.grid(alpha=.2)
    save_fig(fig,f"{prefix}_gap.png")


# 主訓練流程，接受訓練輪數與執行緒參數。
def train(rounds=MAX_ROUNDS,threads=THREADS):
    # 建立所有輸出資料夾，已存在時不報錯。
    for folder in (OUT, FIG, TABLE, MODELS):
        folder.mkdir(parents=True, exist_ok=True)
    # 讀取完整官方訓練資料。
    tr_full = read_data("train")
    # 讀取官方開發資料。
    dev = read_data("dev")
    # 讀取訓練集的參考標籤及反向配對資訊。
    train_ref = read_data("train", "reference")
    # 讀取開發集的參考資訊。
    dev_ref = read_data("dev", "reference")
    # 逐一檢查訓練與開發資料格式。
    for df in (tr_full, dev):
        # 確認文字欄位、配對 ID 與標籤均存在。
        if not set(TEXT+["pair_id","label"]).issubset(df.columns):
            raise ValueError("缺少必要欄位")
        # 確認標籤合法且配對 ID 非空。
        if not df.label.isin(LABELS).all() or df.pair_id.eq("").any():
            raise ValueError("未知標籤或缺少 pair_id")
    # 確認官方訓練集與開發集沒有相同配對 ID。
    if set(tr_full.pair_id) & set(dev.pair_id):
        raise ValueError("train/dev 配對重疊")
    # 核對官方訓練資料的參考標籤。
    check_reference(tr_full, train_ref)
    # 與 M01 相同的單折、約 80/20 分組切分。
    # 設定五折分層分組切分器。
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    # 只取第一折，作為約 80/20 的內部訓練與驗證切分。
    ti, vi = next(splitter.split(tr_full[TEXT], tr_full.label, groups=tr_full.pair_id))
    # 依索引建立兩個獨立資料表。
    tr, val = tr_full.iloc[ti].copy(), tr_full.iloc[vi].copy()
    # 確認同一配對不會跨越內部訓練與驗證集。
    if set(tr.pair_id) & set(val.pair_id):
        raise ValueError("內部切分有配對洩漏")
    # 確認兩個集合均含四種類別。
    if set(tr.label) != set(LABELS) or set(val.label) != set(LABELS):
        raise ValueError("內部切分缺類別")
    # 輸出每筆樣本的內部切分歸屬以便重現實驗。
    pd.concat([tr[["instance_id"]].assign(split="train"),
               val[["instance_id"]].assign(split="validation")]).to_csv(
        TABLE/"internal_split.csv", index=False)
    # 顯示三個資料集合的筆數。
    print(f"Internal train: {len(tr)}, internal validation: {len(val)}, official dev: {len(dev)}")

    # 預先建立每種文字向量設定，僅在內部訓練集 fit，避免重複向量化。
    # 建立向量快取與實驗結果清單。
    cache = {}
    results = []
    # 取得指定文字設定對應的訓練與驗證矩陣。
    def vectors(cfg):
        # 以 n-gram 及 min_df 作為快取鍵。
        key = (tuple(cfg["ngram_range"]), cfg["min_df"])
        # 只有尚未建立的向量設定才重新向量化。
        if key not in cache:
            v = make_vectorizer(cfg)
            # 只以內部訓練集 fit；驗證集僅 transform。
            cache[key] = (csr_matrix(v.fit_transform(tr[TEXT])), csr_matrix(v.transform(val[TEXT])))
        # 回傳可重複使用的兩個 CSR 矩陣。
        return cache[key]

    # 每組模型只訓練一次完整 rounds；每輪記錄 loss，
    # 用 iteration_range 讀取已訓練模型的前 r 輪預測，避免反覆重訓。
    # 建立保存各組每輪損失及檢查點的容器。
    all_histories, all_checkpoints = [], []
    # 執行單一超參數組合的完整訓練與評估。
    def evaluate_config(cfg, trial):
        # 取得目前設定的文字特徵。
        Xtr,Xval=vectors(cfg)
        # 將兩個集合的真實標籤編碼為整數。
        ytr,yval=encode(tr.label),encode(val.label)
        # 記錄開始時間。
        start=time.perf_counter()
        # 初始化指定輪數的 XGBoost 模型。
        model=make_classifier(cfg,rounds,threads)
        # 一次完成全部 boosting 輪數並記錄兩個集合的損失。
        model.fit(Xtr,ytr,eval_set=[(Xtr,ytr),(Xval,yval)],verbose=False)
        # 取得 XGBoost 保存的評估歷史。
        raw=model.evals_result()
        # 讀取訓練集每輪的多類別對數損失。
        loss_tr=raw["validation_0"]["mlogloss"]
        # 讀取內部驗證集每輪的多類別對數損失。
        loss_val=raw["validation_1"]["mlogloss"]
        # 確認兩組歷史紀錄均包含指定輪數。
        if len(loss_tr)!=rounds or len(loss_val)!=rounds:
            raise RuntimeError("boosting round 紀錄不完整")
        # 將每輪損失整理為包含輪數的字典清單。
        history=[dict(round=r,train_log_loss=float(loss_tr[r-1]),
                      val_log_loss=float(loss_val[r-1])) for r in range(1,rounds+1)]
        # 第一輪、每 10 輪及最後一輪評估 F1 / Accuracy。
        # 建立去重且排序的檢查點輪數清單。
        checkpoint_rounds=sorted(set([1,rounds,*range(CHECKPOINT_STEP,rounds+1,CHECKPOINT_STEP)]))
        # 建立保存各檢查點評估結果的清單。
        checkpoints=[]
        # 逐一評估每個指定輪數。
        for r in checkpoint_rounds:
            # 只使用模型前 r 輪，取得訓練集的預測機率。
            tr_prob=model.predict_proba(Xtr,iteration_range=(0,r))
            # 只使用模型前 r 輪，取得驗證集的預測機率。
            val_prob=model.predict_proba(Xval,iteration_range=(0,r))
            # 將兩組機率轉成預測類別。
            tp,vp=decode(tr_prob),decode(val_prob)
            # 分別計算訓練及驗證分類指標。
            a,b=metrics(tr.label,tp,tr_prob),metrics(val.label,vp,val_prob)
            # 計算內部驗證集的本地方向一致性。
            con,_=directional(train_ref,val.instance_id,vp)
            # 整合訓練、驗證及一致性指標並加上欄位前綴。
            checkpoints.append(dict(round=r,**{f"train_{k}":v for k,v in a.items()},
                                    **{f"val_{k}":v for k,v in b.items()},
                                    **{f"val_{k}":v for k,v in con.items()}))
        # 主目標為內部 validation F1；同分以 HardCons、SoftCons、
        # 較低 Log Loss、較少輪數依序決定。
        # 依 F1、一致性、較低損失及較少輪數選擇最佳檢查點。
        best=max(checkpoints,key=lambda r:(r["val_weighted_f1"],r["val_hard_cons"],
                  r["val_soft_cons"],-r["val_log_loss"],-r["round"]))
        # 根據每輪損失歷史偵測過擬合警訊。
        warning=detect_overfit(history)
        # 整理本組超參數、最佳輪數、最低損失輪數、耗時及指標。
        row=dict(trial=trial,**cfg,rounds_run=rounds,best_round=best["round"],
                 min_val_loss_round=int(np.argmin(loss_val))+1,
                 overfit_warning_round=warning,fit_eval_seconds=time.perf_counter()-start,
                 **{k:v for k,v in best.items() if k!="round"})
        # 計算最佳檢查點的泛化差距。
        row["f1_gap"]=row["train_weighted_f1"]-row["val_weighted_f1"]
        # 即時顯示本次實驗的最佳輪數及驗證 F1。
        print(f"Trial {trial:02d} | best round={row['best_round']} | "
              f"Val F1={row['val_weighted_f1']:.4f} | params={cfg}",flush=True)
        # 回傳本組摘要、完整歷史及檢查點資料。
        return row,history,checkpoints

    # 初始觀察組包含於 48 組網格，不重複訓練。
    # 取得超參數名稱並固定其順序。
    keys=list(GRID)
    # 將設定轉為可比較的 tuple。
    def key(cfg):
        return tuple(cfg[k] for k in keys)
    # 產生所有超參數組合的笛卡兒積。
    grid=[dict(zip(keys,values)) for values in product(*(GRID[k] for k in keys))]
    # 建立執行順序清單及已出現設定集合。
    ordered,seen=[],set()
    # 先放基準組，再加入網格中的其他組合。
    for cfg in [BASE]+grid:
        # 僅保留未出現過的超參數設定。
        if key(cfg) not in seen:
            seen.add(key(cfg))
            ordered.append(cfg)
    # 顯示唯一組合數及每組訓練輪數。
    print(f"Unique configurations: {len(ordered)}, rounds each: {rounds}")
    # 依序執行每組實驗，編號從一開始。
    for i,cfg in enumerate(ordered,start=1):
        # 取得本組評估摘要、每輪歷史及檢查點。
        row,history,checkpoints=evaluate_config(cfg,i)
        # 保存本組摘要。
        results.append(row)
        # 加上試驗編號後保存每輪歷史。
        all_histories.extend(dict(trial=i,**r) for r in history)
        # 加上試驗編號後保存檢查點資料。
        all_checkpoints.extend(dict(trial=i,**r) for r in checkpoints)
        # 每組完成立即保存，中斷時仍能讀取既有紀錄。
        # 輸出截至目前的所有試驗摘要。
        pd.DataFrame(results).to_csv(TABLE/"search_results.csv",index=False)
        # 輸出每一輪的損失歷史。
        pd.DataFrame(all_histories).to_csv(TABLE/"all_round_history.csv",index=False)
        # 輸出各檢查點的分類與一致性指標。
        pd.DataFrame(all_checkpoints).to_csv(TABLE/"round_checkpoints.csv",index=False)
        # 第一組為初始觀察模型，額外儲存其詳細紀錄與圖表。
        if i==1:
            pd.DataFrame(history).to_csv(TABLE/"probe_history.csv",index=False)
            pd.DataFrame(checkpoints).to_csv(TABLE/"probe_checkpoints.csv",index=False)
            # 輸出初始觀察組的 JSON 摘要。
            (OUT/"probe_summary.json").write_text(json.dumps(row,indent=2),encoding="utf-8")
            plot_history(history,checkpoints,row["best_round"],row["overfit_warning_round"],
                         "01_probe","M04 | Initial Model")

    # 將所有試驗摘要轉成資料表。
    df=pd.DataFrame(results)
    # 依驗證 F1、一致性、損失、輪數及試驗編號排序。
    ranked=df.sort_values(["val_weighted_f1","val_hard_cons","val_soft_cons",
                           "val_log_loss","best_round","trial"],
                          ascending=[False,False,False,True,True,True])
    # 儲存排序後的超參數搜尋結果。
    ranked.to_csv(TABLE/"search_results_ranked.csv",index=False)
    # 取出排名第一的試驗編號。
    best_id=int(ranked.iloc[0].trial)
    # 從原始結果清單取得最佳試驗的完整紀錄。
    winner=next(row for row in results if row["trial"]==best_id)
    # 只擷取模型需要的超參數。
    cfg={k:winner[k] for k in keys}
    # 取得最佳試驗所選定的 boosting 輪數。
    best_round=winner["best_round"]
    # 儲存最佳設定及評估摘要。
    (OUT/"best_config.json").write_text(json.dumps(winner,indent=2),encoding="utf-8")
    # 篩選最佳試驗的完整歷史與檢查點並繪圖。
    plot_history([r for r in all_histories if r["trial"]==best_id],
                 [r for r in all_checkpoints if r["trial"]==best_id],
                 best_round,winner["overfit_warning_round"],"02_best_trial","M04 | Best Configuration")
    # 取得前十名結果並反轉順序，方便水平長條圖展示。
    top=ranked.head(10).iloc[::-1]
    fig,ax=plt.subplots(figsize=(9,5))
    # 依各試驗的驗證 F1 繪製水平長條圖。
    bars=ax.barh([f"Trial {i}" for i in top.trial],top.val_weighted_f1,color=GREEN)
    # 在長條旁顯示四位小數的分數。
    ax.bar_label(bars,fmt="%.4f",padding=4)
    ax.set(xlim=(0,1.12),xlabel="Internal validation Weighted F1",
           title="M04 | Top 10 Configurations")
    # 儲存前十名超參數比較圖。
    save_fig(fig,"03_top10_parameters.png")

    # 使用完整官方 train 重 fit TF-IDF，並訓練選定輪數。
    # 官方 dev 僅在這一步之後做最終評估。
    # 以最佳設定建立新的 TF-IDF 向量化器。
    v=make_vectorizer(cfg)
    # 在完整官方訓練資料重新 fit 並產生稀疏矩陣。
    Xfull=csr_matrix(v.fit_transform(tr_full[TEXT]))
    # 使用已建立的詞彙及權重轉換官方開發資料。
    Xdev=csr_matrix(v.transform(dev[TEXT]))
    # 以選定的最佳輪數初始化最終模型。
    model=make_classifier(cfg,best_round,threads)
    # 在完整官方訓練集重新訓練模型。
    model.fit(Xfull,encode(tr_full.label),verbose=False)
    # 將向量化器、模型、類別、最佳設定及輪數一併儲存。
    joblib.dump({"vectorizer":v,"classifier":model,"labels":LABELS,
                 "config":cfg,"best_round":best_round},MODELS/"m04_xgboost.joblib")
    # 取得完整訓練集的預測機率。
    train_prob=model.predict_proba(Xfull)
    # 取得官方開發集的預測機率。
    prob=model.predict_proba(Xdev)
    # 將機率轉換為文字標籤。
    tp,pred=decode(train_prob),decode(prob)
    # 確認開發資料與參考資料的真實標籤一致。
    check_reference(dev,dev_ref)
    # 計算兩個集合的分類評估指標。
    a,b=metrics(tr_full.label,tp,train_prob),metrics(dev.label,pred,prob)
    # 分別計算訓練與開發集的方向一致性。
    for df0,pr,ref,sco,name in [(tr_full,tp,train_ref,a,"train"),(dev,pred,dev_ref,b,"dev")]:
        # 取得一致性摘要與配對詳細表格。
        d,detail=directional(ref,df0.instance_id,pr)
        # 將一致性指標加入該集合的評估摘要。
        sco.update(d)
        # 分別儲存兩個集合的配對評估結果。
        detail.to_csv(TABLE/f"{name}_consistency.csv",index=False)
    # 整合模型名稱、種子、最佳設定及最終評估結果。
    summary={"model":"M04_TFIDF_XGBoost","seed":SEED,
             "best_config":winner,"train":a,"official_dev":b,
             # 註明一致性分數為本地實作，並非官方評分器。
             "score_note":"Local SoftCons/HardCons, not official scorer",
             # 註明模型輸出機率不保證經過校準。
             "probability_note":"XGBoost softprob probabilities; calibration not guaranteed"}
    # 將完整摘要儲存為 JSON。
    (OUT/"metrics.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    # 將訓練與開發集指標儲存為 CSV。
    pd.DataFrame({"train":a,"official_dev":b}).to_csv(TABLE/"final_metrics.csv")

    # 建立包含樣本 ID 與預測標籤的提交表格。
    submission=pd.DataFrame({"instance_id":dev.instance_id,"label":pred})
    # 讀取官方開發集提交模板。
    template=read_data("dev","submission_template")
    # 檢查提交資料與模板的 ID 是否相同。
    if set(template.instance_id)!=set(submission.instance_id):
        raise ValueError("提交模板 ID 不一致")
    # 依模板順序合併並驗證一對一關係後輸出。
    template[["instance_id"]].merge(submission,on="instance_id",validate="one_to_one").to_csv(
        OUT/"dev_submission.csv",index=False)
    # 複製樣本 ID、文字欄位與真實標籤，建立預測明細。
    detail=dev[["instance_id",*TEXT,"label"]].copy()
    # 加入模型預測標籤。
    detail["prediction"]=pred
    # 標記每筆預測是否正確。
    detail["correct"]=detail.label.eq(detail.prediction)
    # 依類別順序加入各類別的預測機率欄位。
    for i,name in enumerate(LABELS):
        detail[f"prob_{name}"]=prob[:,i]
    # 輸出完整開發集預測明細。
    detail.to_csv(TABLE/"dev_predictions.csv",index=False)
    # 另外輸出預測錯誤的樣本供分析。
    detail[~detail.correct].to_csv(TABLE/"dev_errors.csv",index=False)
    # 計算各類別 Precision、Recall、F1 及 Support。
    report=pd.DataFrame(classification_report(dev.label,pred,labels=LABELS,
                         output_dict=True,zero_division=0)).T
    # 儲存分類報告。
    report.to_csv(TABLE/"classification_report.csv")
    # 建立以真實類別為列、預測類別為欄的混淆矩陣。
    cm=confusion_matrix(dev.label,pred,labels=LABELS)
    # 以統一標籤順序輸出混淆矩陣 CSV。
    pd.DataFrame(cm,index=LABELS,columns=LABELS).to_csv(TABLE/"confusion_matrix.csv")
    # 建立混淆矩陣圖表。
    fig,ax=plt.subplots(figsize=(7,6))
    # 以指定漸層色盤呈現各格計數。
    im=ax.imshow(cm,cmap=LinearSegmentedColormap.from_list("beige",[BG,GREEN,"#243E45"]))
    # 逐列逐欄標示每個格子的樣本數。
    for i in range(len(LABELS)):
        for j in range(len(LABELS)):
            # 依格子計數選擇文字顏色以維持可讀性。
            ax.text(j,i,str(cm[i,j]),ha="center",va="center",
                    color="white" if cm[i,j]>cm.max()*.55 else INK)
    # 設定預測類別的橫軸標籤。
    ax.set_xticks(range(4),[SHORT[x] for x in LABELS],rotation=20,ha="right")
    # 設定真實類別的縱軸標籤。
    ax.set_yticks(range(4),[SHORT[x] for x in LABELS])
    # 加入座標軸名稱與圖名。
    ax.set(xlabel="Predicted",ylabel="Gold",title="M04 | Development Confusion Matrix")
    # 加入顏色與計數的對照色條。
    fig.colorbar(im,ax=ax,shrink=.8)
    # 儲存混淆矩陣圖片。
    save_fig(fig,"04_confusion_matrix.png")

    # 指定最終比較圖使用的五項評估指標。
    ks=["accuracy","weighted_f1","macro_f1","soft_cons","hard_cons"]
    # 建立各指標的橫軸位置。
    x=np.arange(len(ks))
    fig,ax=plt.subplots(figsize=(10,5))
    # 分別繪製訓練與官方開發集的長條，利用位移並排展示。
    for shift,score,color,label in [(-.19,a,BLUE,"Train"),(.19,b,BROWN,"Official dev")]:
        # 依指標順序擷取分數並繪製長條。
        bars=ax.bar(x+shift,[score[k] for k in ks],.36,color=color,label=label)
        # 以百分比標示每項指標。
        ax.bar_label(bars,labels=[f"{score[k]:.1%}" for k in ks],padding=3)
    # 設定橫軸指標名稱。
    ax.set_xticks(x,["Accuracy","Weighted F1","Macro F1","SoftCons","HardCons"])
    # 保留長條上方文字的顯示空間。
    ax.set_ylim(0,1.15)
    # 設定最終評估圖標題。
    ax.set_title("M04 | Final Metrics",pad=34)
    # 將圖例放在圖表上方。
    ax.legend(loc="lower center",bbox_to_anchor=(.5,1.01),ncol=2,frameon=False)
    # 儲存最終指標比較圖。
    save_fig(fig,"05_final_metrics.png")

    # 建立各類別表現比較圖。
    fig,ax=plt.subplots(figsize=(9,5))
    # 為四個類別建立橫軸位置。
    x=np.arange(4)
    # 依序繪製 Precision、Recall 與 F1 三組長條。
    for shift,col,color in [(-.25,"precision",GREEN),(0,"recall",BLUE),(.25,"f1-score",BROWN)]:
        # 從分類報告取出指定類別及指標的數值。
        vals=report.loc[LABELS,col].to_numpy()
        # 使用位移將三組長條並排。
        bars=ax.bar(x+shift,vals,.23,color=color,label=col)
        # 顯示兩位小數的指標值。
        ax.bar_label(bars,fmt="%.2f",fontsize=9,padding=3)
    # 以簡短類別名稱設定橫軸。
    ax.set_xticks(x,[SHORT[x] for x in LABELS])
    # 設定縱軸顯示範圍。
    ax.set_ylim(0,1.14)
    # 設定各類別評估圖標題。
    ax.set_title("M04 | Per-Class Development Metrics",pad=34)
    # 將三個圖例並排放在上方。
    ax.legend(loc="lower center",bbox_to_anchor=(.5,1.01),ncol=3,frameon=False)
    # 儲存各類別表現圖。
    save_fig(fig,"06_class_performance.png")
    # 在終端機印出完整 JSON 評估摘要。
    print(json.dumps(summary,indent=2))
    # 顯示輸出資料夾路徑。
    print(f"Outputs: {OUT}")


# 獨立預測流程：讀取新資料並使用已儲存模型產生提交檔。
def predict(path,destination):
    # 以字串讀取測試 CSV 並保留空字串。
    df=pd.read_csv(path,dtype=str,keep_default_na=False)
    # 檢查必要欄位及 ID 是否重複。
    if not set(["instance_id",*TEXT]).issubset(df.columns) or df.instance_id.duplicated().any():
        raise ValueError("測試 CSV 需唯一 instance_id、text1、text2")
    # 載入最終模型及其文字向量化器等資訊。
    bundle=joblib.load(MODELS/"m04_xgboost.joblib")
    # 使用已訓練的向量化器轉換測試文字，不重新 fit。
    X=csr_matrix(bundle["vectorizer"].transform(df[TEXT]))
    # 取得各樣本的四分類預測機率。
    p=bundle["classifier"].predict_proba(X)
    # 將最大機率所對應的類別索引還原為文字標籤。
    pred=np.array(bundle["labels"])[np.argmax(p,axis=1)]
    # 確保輸出目的地的上層資料夾存在。
    destination.parent.mkdir(parents=True,exist_ok=True)
    # 將樣本 ID 與預測標籤輸出至指定 CSV。
    pd.DataFrame({"instance_id":df.instance_id,"label":pred}).to_csv(destination,index=False)


# 只有直接執行此檔案時才進入命令列主程式。
if __name__=="__main__":
    # 建立命令列參數解析器。
    parser=argparse.ArgumentParser()
    # 指定待預測的資料檔路徑。
    parser.add_argument("--predict",type=Path)
    # 指定預測輸出位置，預設為 test_submission.csv。
    parser.add_argument("--output",type=Path,default=OUT/"test_submission.csv")
    # 允許從命令列指定 boosting 輪數。
    parser.add_argument("--rounds",type=int,default=MAX_ROUNDS)
    # 允許從命令列指定執行緒數。
    parser.add_argument("--threads",type=int,default=THREADS)
    # 解析使用者輸入的命令列參數。
    args=parser.parse_args()
    # 確認輪數及執行緒數皆為正整數。
    if args.rounds<1 or args.threads<1:
        parser.error("--rounds and --threads must be positive")
    # 若指定預測檔案則執行預測模式。
    if args.predict:
        predict(args.predict,args.output)
    else:
        # 未指定預測檔案時執行訓練模式。
        train(args.rounds,args.threads)
