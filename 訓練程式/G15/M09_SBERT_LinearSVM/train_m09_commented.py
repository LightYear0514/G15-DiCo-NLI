"""M09 – Sentence-BERT + Linear SVM（DiCo-NLI Track 1 English）"""
# 路徑物件，方便跨平台操作檔案與資料夾。
from pathlib import Path
# 產生超參數候選值的笛卡兒積。
from itertools import product
# 解析命令列參數。
import argparse
# 讀寫 JSON 格式的實驗設定與結果。
import json
# 提供高精度計時功能。
import time
# 捕捉求解器的收斂警告。
import warnings
# 計算文字及模型設定的雜湊值。
import hashlib
# 複製其他實驗的有效快取檔案。
import shutil
# 提供張量運算及 GPU 推論功能。
import torch
# 取得 Sentence Transformers 套件版本。
import sentence_transformers
# 匯入預訓練句子編碼器。
from sentence_transformers import SentenceTransformer

# 儲存與載入訓練完成的分類器。
import joblib
import matplotlib
# 使用非互動式繪圖後端，直接輸出圖片。
matplotlib.use("Agg")
# 提供繪圖功能。
import matplotlib.pyplot as plt
# 建立自訂色階。
from matplotlib.colors import LinearSegmentedColormap
# 提供陣列與數值運算。
import numpy as np
# 提供表格與 CSV 資料處理。
import pandas as pd
# 匯入線性支持向量分類器。
from sklearn.svm import LinearSVC
# 匯入未收斂警告類型。
from sklearn.exceptions import ConvergenceWarning
# 使用分層且分組的資料切分工具。
from sklearn.model_selection import StratifiedGroupKFold
# 匯入分類評估指標。
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

# 取得目前程式所在資料夾的絕對路徑。
ROOT = Path(__file__).resolve().parent
# 指定輸入資料位置。
DATA = ROOT / "data"
# 指定實驗輸出位置。
OUT = ROOT / "outputs"
# 指定圖表輸出位置。
FIG = OUT / "figures"
# 指定表格輸出位置。
TABLE = OUT / "tables"
# 指定模型輸出位置。
MODELS = OUT / "models"
# 固定亂數種子以提高可重現性。
SEED = 42
# 只使用兩個文字欄位作為輸入。
TEXT = ["text1", "text2"]
# 建立排序後的四種分類標籤。
LABELS = sorted(["EQUIVALENCE", "FORWARD_ENTAILMENT", "BACKWARD_ENTAILMENT", "NEGATIVE_OTHER"])
# 設定圖表使用的簡短標籤名稱。
SHORT = {"BACKWARD_ENTAILMENT":"Backward", "EQUIVALENCE":"Equivalence",
         "FORWARD_ENTAILMENT":"Forward", "NEGATIVE_OTHER":"Other"}
# 定義交換前提與假設後的對應標籤，不包含 NEGATIVE_OTHER。
REV = {"EQUIVALENCE":"EQUIVALENCE", "FORWARD_ENTAILMENT":"BACKWARD_ENTAILMENT",
       "BACKWARD_ENTAILMENT":"FORWARD_ENTAILMENT"}
# 設定圖表配色。
BG, BLUE, GREEN, BROWN, INK = "#F5EFE2", "#567787", "#658574", "#B78352", "#3D352C"

# 與 M08 完全相同的 encoder、固定 revision 與特徵融合。
# 指定預訓練英文句子編碼器。
MODEL_ID="sentence-transformers/all-MiniLM-L6-v2"
# 固定模型版本，避免模型更新造成差異。
MODEL_REVISION="c9745ed1d9f207416be6d2e6f8de32d1f16199bf"
# 指定每個句子向量的維度。
EMBED_DIM=384
# 記錄融合特徵的版本名稱。
FEATURE_VERSION="sbert-u-v-diff-abs-product-v1"
# 指定語意向量快取目錄。
CACHE=OUT/"cache"
# Dense sentence embeddings 與稀疏 TF-IDF 尺度不同，補測較小 C。
# 10 × 2 = 20 個不重複組合；其中 10 組初始 C 探查併入搜尋。
GRID = {
    # 比較十種錯分懲罰參數 C。
    "C": [0.001, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0],
    # 比較不加權與依類別頻率平衡權重。
    "class_weight": [None, "balanced"],
}
# 初始 C 探索不使用類別平衡權重。
BASE=dict(class_weight=None)
# 統一圖表外觀。
plt.rcParams.update({
    "figure.facecolor":BG, "axes.facecolor":BG, "savefig.facecolor":BG,
    "text.color":INK, "axes.labelcolor":INK, "xtick.color":INK, "ytick.color":INK,
    "axes.edgecolor":"#C9BDA9", "axes.spines.top":False, "axes.spines.right":False,
    "font.size":11, "axes.titleweight":"bold",
})


# 依資料切分與檔案類型讀取官方 CSV。
def read_data(split, kind="participant_labeled"):
    # 組合官方資料檔名。
    stem = f"dico_nli_{split}_track1_{kind}"
    # 尋找原名或帶有 (1) 後綴的檔案。
    file = next((p for p in [DATA/f"{stem}.csv", DATA/f"{stem}(1).csv"] if p.exists()), None)
    # 若兩種檔名皆不存在，回報錯誤。
    if file is None:
        raise FileNotFoundError(f"請將 {stem}.csv 放在 {DATA}")
    # 以字串讀取所有欄位，保留空字串。
    df = pd.read_csv(file, dtype=str, keep_default_na=False)
    # 檢查樣本 ID 是否缺失、空白或重複。
    if "instance_id" not in df or df.instance_id.eq("").any() or df.instance_id.duplicated().any():
        raise ValueError(f"instance_id 缺失或重複：{file}")
    # 回傳資料表。
    return df


# 依照使用者要求決定運算裝置。
def choose_device(requested):
    if requested=="auto":
        # 自動模式優先使用可用的 CUDA GPU。
        return "cuda" if torch.cuda.is_available() else "cpu"
    # 若指定 CUDA 但無可用 GPU，停止執行。
    if requested.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("要求 CUDA 但目前 PyTorch 未偵測到可用 GPU；改用 --device cpu")
    # 回傳指定的裝置名稱。
    return requested


# 載入固定版本的句子編碼器。
def load_encoder(device):
    # 模型權重固定，不進行 fine-tuning。第一次執行須下載模型。
    # 不允許執行模型儲存庫的自訂遠端程式碼。
    model=SentenceTransformer(MODEL_ID,revision=MODEL_REVISION,device=device,
                              trust_remote_code=False)
    # 切換至推論模式，例如停用 dropout。
    model.eval()
    # 遍歷模型所有參數。
    for param in model.parameters():
        # 停用梯度計算所需的參數追蹤。
        param.requires_grad_(False)
    # 檢查模型實際輸出維度。
    if model.get_sentence_embedding_dimension()!=EMBED_DIM:
        raise ValueError("模型輸出向量維度與預期不符")
    return model


# 建立依文字內容及編碼設定決定的快取識別碼。
def digest_texts(df):
    # 快取依照實際文字內容、順序、模型版本與編碼設定辨識。
    # 不使用 pair_id、instance_id、label 進行語意特徵建模。
    # 將模型版本、正規化方式及兩欄文字組成字典。
    payload={"model_id":MODEL_ID,"revision":MODEL_REVISION,
             "normalization":"l2","embedding_dtype":"float32",
             "text1":df.text1.tolist(),"text2":df.text2.tolist()}
    # 將字典序列化後計算 SHA-256 雜湊值。
    return hashlib.sha256(json.dumps(payload,ensure_ascii=False,separators=(",",":")).encode("utf-8")).hexdigest()


# 驗證兩組向量的形狀、資料型別與有限數值。
def validate_embeddings(u,v,n):
    return (u.shape==v.shape==(n,EMBED_DIM) and u.dtype==np.float32
            and v.dtype==np.float32 and np.isfinite(u).all() and np.isfinite(v).all())


# 取得成對句子的語意向量，可選擇使用快取。
def encode_pairs(df,split,batch_size,device,encoder_holder,use_cache=True):
    # 凍結的模型只看單一短語；重複短語僅編碼一次。
    # 官方 dev 在選好參數以後才呼叫此函式。
    # 計算目前資料的內容指紋。
    signature=digest_texts(df)
    # 依資料切分名稱建立快取檔案路徑。
    path=CACHE/f"{split}_embeddings.npz"
    # 建立快取資料夾。
    CACHE.mkdir(parents=True,exist_ok=True)
    # M09 自己的 cache 優先，其次復用同層 M08 的相同 encoder cache。
    # 必須雜湊、維度、dtype、數值皆一致才採用；不依賴檔名假定內容。
    # 尋找同層 M08 專案的對應快取。
    m08_cache=ROOT.parent/"M08_SBERT_LogisticRegression"/"outputs"/"cache"/path.name
    # 僅在允許快取時嘗試載入。
    if use_cache:
        # 優先檢查 M09 本身，再檢查 M08。
        for candidate in [path,m08_cache]:
            # 跳過不存在的候選檔案。
            if not candidate.exists():
                continue
            # 嘗試讀取候選快取。
            try:
                # 禁用 pickle 物件反序列化。
                with np.load(candidate,allow_pickle=False) as cache:
                    # 讀取前提與假設向量。
                    u,v=cache["u"],cache["v"]
                    # 同時驗證雜湊及向量有效性。
                    valid=(str(cache["signature"].item())==signature and
                           validate_embeddings(u,v,len(df)))
                # 不符合目前設定時不採用該快取。
                if not valid:
                    print(f"Cache does not match current text/model: {candidate}",flush=True)
                    continue
                # 若使用 M08 快取，複製至 M09 目錄。
                if candidate!=path:
                    # 複製檔案並盡可能保留中繼資料。
                    shutil.copy2(candidate,path)
                    print(f"Reused M08 {split} embedding cache: {candidate}",flush=True)
                else:
                    print(f"Loaded M09 {split} embedding cache: {path}",flush=True)
                # 回傳有效快取中的兩組向量。
                return u,v
            # 捕捉讀取失敗或欄位缺失等錯誤。
            except (OSError,ValueError,KeyError):
                print(f"Invalid cache {candidate}; trying other options",flush=True)
    # 快取未命中時，必要時才載入編碼器。
    if encoder_holder.get("model") is None:
        encoder_holder["model"]=load_encoder(device)
    # 取得已載入的編碼器。
    encoder=encoder_holder["model"]
    # 將兩欄文字轉為串列。
    aa,bb=df.text1.tolist(),df.text2.tolist()
    # 去除重複文字並保留首次出現順序。
    unique=list(dict.fromkeys(aa+bb))
    # 建立文字到向量列索引的對照。
    indices={t:i for i,t in enumerate(unique)}
    print(f"Encoding {split}: {len(unique)} unique phrases, device={device}",flush=True)
    # 推論期間不建立梯度追蹤資訊。
    with torch.inference_mode():
        # 批次編碼，輸出 L2 正規化的 NumPy 向量。
        matrix=encoder.encode(unique,batch_size=batch_size,normalize_embeddings=True,
                              convert_to_numpy=True,show_progress_bar=True)
    # 將向量統一為 float32。
    matrix=np.asarray(matrix,dtype=np.float32)
    # 依原始前提順序取回向量。
    u=matrix[[indices[t] for t in aa]]
    # 依原始假設順序取回向量。
    v=matrix[[indices[t] for t in bb]]
    # 再次檢查生成的向量。
    if not validate_embeddings(u,v,len(df)):
        raise ValueError("向量維度或數值無效")
    # 允許快取時才儲存新向量。
    if use_cache:
        # 使用壓縮 NPZ 保存向量與版本資訊。
        np.savez_compressed(path,u=u,v=v,signature=np.array(signature),
                            model_id=np.array(MODEL_ID),revision=np.array(MODEL_REVISION),
                            normalize=np.array("l2"),device=np.array(device),
                            sentence_transformers_version=np.array(sentence_transformers.__version__),
                            torch_version=np.array(str(torch.__version__)))
    # 回傳兩組語意向量。
    return u,v


# 將前提與假設融合成分類器輸入。
def fuse(u,v):
    # 固定 5 個語意向量區塊，保留順序與正負方向差。
    # u*v 是逐元素乘法；絕對差與乘積交換時不變，
    # 原始 u/v 及有號差 u-v 在交換後會變換。
    # 檢查兩個矩陣是否有一致且正確的維度。
    if u.shape!=v.shape or u.ndim!=2 or u.shape[1]!=EMBED_DIM:
        raise ValueError("embedding shape mismatch")
    # 拼接五個 384 維區塊，得到 1920 維 float64 特徵。
    return np.concatenate([u,v,u-v,np.abs(u-v),u*v],axis=1).astype(np.float64,copy=False)


# 依設定訓練線性 SVM 並檢查是否收斂。
def fit_svm(cfg, X, y):
    # LinearSVC 的 C 為錯分懲罰強度，C 越大通常正則化越弱。
    # 四分類採 One-vs-Rest；squared hinge loss，並非機率輸出。
    # max_iter 只是求解器迭代上限，不是深度學習 epoch。
    # 先嘗試 20000 次迭代上限，未收斂則重新訓練至 100000 次上限。
    for limit in (20000, 100000):
        # 建立新的線性 SVM 分類器。
        model = LinearSVC(
            # 指定 C、類別權重及 L2 正則化。
            C=cfg["C"], class_weight=cfg["class_weight"], penalty="l2",
            # 設定平方鉸鏈損失、自動選擇求解形式與收斂容差。
            loss="squared_hinge", dual="auto", tol=1e-4,
            # 指定求解器迭代上限及亂數種子。
            max_iter=limit, random_state=SEED,
        )
        # 在此區塊記錄訓練警告。
        with warnings.catch_warnings(record=True) as caught:
            # 確保收斂警告會被捕捉。
            warnings.simplefilter("always", ConvergenceWarning)
            # 以融合向量與真實標籤訓練模型。
            model.fit(X, y)
        # 未捕捉到收斂警告時視為已收斂。
        converged = not any(issubclass(w.category, ConvergenceWarning) for w in caught)
        if converged:
            # 回傳模型與成功狀態。
            return model, True
    # 兩次嘗試皆未收斂時回傳最後模型與失敗狀態。
    return model, False


# 計算分類效能指標。
def metrics(y, pred):
    return {
        # 計算正確分類樣本比例。
        "accuracy": float(accuracy_score(y, pred)),
        # 依各類別樣本數加權平均 F1。
        "weighted_f1": float(f1_score(y, pred, average="weighted", zero_division=0)),
        # 計算各類別等權重的平均 F1。
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
    }


# 計算本地實作的方向一致性指標。
def directional(reference, ids, pred):
    # 只在模型評估階段使用 reverse_pair_id，絕不加入文字特徵。
    # 將 ID 轉為串列以方便對齊。
    ids = list(ids)
    # 檢查預測數量及 ID 唯一性。
    if len(ids) != len(pred) or len(set(ids)) != len(ids):
        raise ValueError("ID 數量錯誤")
    # 依指定 ID 順序取得真實標籤。
    gold = reference.set_index("instance_id").loc[ids]
    # 建立 ID 到預測標籤的對照表。
    p = dict(zip(ids, pred))
    # 初始化已處理配對集合與結果串列。
    seen, rows = set(), []
    # 逐筆檢查真實標籤及反向配對。
    for i, row in gold.iterrows():
        # 排除未定義反向對應的類別。
        if row.label not in REV:
            continue
        # 取得反向樣本 ID。
        j = row.reverse_pair_id
        # 檢查反向樣本存在、非自身且雙向標籤符合規則。
        if (j not in gold.index or j == i or
            gold.loc[j, "reverse_pair_id"] != i or gold.loc[j, "label"] != REV[row.label]):
            raise ValueError(f"可逆配對缺失或不一致：{i}")
        # 使用無順序集合識別同一配對。
        key = frozenset((i, j))
        # 已計算過的配對不再重複計分。
        if key in seen:
            continue
        # 標記配對已處理。
        seen.add(key)
        # 取得兩個方向的預測標籤。
        a, b = p[i], p[j]
        # 保存配對資訊、預測與一致性結果；soft 檢查預測方向對應，hard 要求兩側均正確。
        rows.append({"instance_id":i, "reverse_pair_id":j,
                     "gold":row.label, "prediction":a, "reverse_prediction":b,
                     "soft":int(a in REV and REV[a] == b),
                     "hard":int(a == row.label and b == gold.loc[j, "label"])})
    # 若無有效配對則停止計分。
    if not rows:
        raise ValueError("無可逆配對")
    # 將逐對結果轉為表格。
    detail = pd.DataFrame(rows)
    # 回傳兩種一致性平均值、配對數及明細。
    return {"soft_cons":float(detail.soft.mean()), "hard_cons":float(detail.hard.mean()),
            "reversible_pairs":len(detail)}, detail


# 核對參考檔與參賽者資料的真實標籤。
def check_reference(df, ref):
    # 依樣本 ID 對齊參考標籤。
    aligned = ref.set_index("instance_id").loc[df.instance_id, "label"].to_numpy()
    # 比較對齊後的標籤陣列。
    if not np.array_equal(aligned, df.label.to_numpy()):
        raise ValueError("reference 與 participant 標籤不吻合")


# 將圖表輸出至指定資料夾。
def save_fig(fig, name):
    # 設定解析度、背景與邊界。
    fig.savefig(FIG/name, dpi=220, bbox_inches="tight", facecolor=BG, pad_inches=.2)
    # 關閉圖表以釋放資源。
    plt.close(fig)


# 繪製不同 C 的效能曲線。
def plot_c_curve(df, name, title):
    # 依 C 值排序。
    df = df.sort_values("C")
    # 建立圖表及座標軸。
    fig, ax = plt.subplots(figsize=(9,5))
    # 繪製訓練集 Weighted F1。
    ax.plot(df.C, df.train_weighted_f1, "o-", color=BLUE, label="Train F1")
    # 繪製內部驗證集 Weighted F1。
    ax.plot(df.C, df.val_weighted_f1, "o-", color=BROWN, label="Internal validation F1")
    # 篩選已收斂的實驗。
    valid = df[df.converged]
    if len(valid):
        # 依驗證 F1 降序、C 升序挑選曲線最佳點。
        top = valid.sort_values(["val_weighted_f1","C"], ascending=[False,True]).iloc[0]
        # 以垂直虛線標示最佳 C。
        ax.axvline(top.C, color=GREEN, linestyle="--", label=f"Best on curve C={top.C:g}")
    # 設定對數橫軸、標題及縱軸範圍。
    ax.set(xscale="log", xlabel="C (log scale)", ylabel="Weighted F1", title=title, ylim=(0,1.05))
    # 加上淡色格線。
    ax.grid(alpha=.2)
    # 顯示圖例。
    ax.legend(facecolor=BG)
    # 儲存效能曲線。
    save_fig(fig, name)
    # 泛化差距單獨繪製，並保留完整數值於 CSV。
    fig, ax = plt.subplots(figsize=(9,4.5))
    # 計算訓練 F1 與驗證 F1 的差距。
    ax.plot(df.C, df.train_weighted_f1 - df.val_weighted_f1, "o-", color=BROWN)
    # 設定泛化差距圖表的座標軸。
    ax.set(xscale="log", xlabel="C (log scale)", ylabel="Train F1 − Validation F1",
           title=title+" | Generalization Gap")
    ax.grid(alpha=.2)
    # 使用另一檔名儲存差距圖。
    save_fig(fig, name.replace(".png","_gap.png"))


# 主要訓練流程，可指定裝置、批次大小及快取開關。
def train(device="auto",batch_size=64,no_cache=False):
    # 決定實際使用的編碼裝置。
    device=choose_device(device)
    # 建立容器以共用已載入的編碼器。
    encoder_holder={}
    # 依序建立各個輸出目錄。
    for folder in (OUT, FIG, TABLE, MODELS):
        folder.mkdir(parents=True, exist_ok=True)
    # 讀取完整官方訓練資料。
    tr_full = read_data("train")
    # 讀取官方開發資料。
    dev = read_data("dev")
    # 讀取訓練集參考配對資料。
    train_ref = read_data("train", "reference")
    # 讀取開發集參考配對資料。
    dev_ref = read_data("dev", "reference")
    # 檢查兩個資料集的欄位及標籤。
    for df in (tr_full, dev):
        if not set(TEXT+["pair_id","label"]).issubset(df.columns):
            raise ValueError("缺少必要欄位")
        if not df.label.isin(LABELS).all() or df.pair_id.eq("").any():
            raise ValueError("未知標籤或缺少 pair_id")
    # 確認官方訓練與開發資料的配對不重疊。
    if set(tr_full.pair_id) & set(dev.pair_id):
        raise ValueError("train/dev 配對重疊")
    # 驗證訓練資料的參考標籤。
    check_reference(tr_full, train_ref)
    # 與 M01 相同的單折、約 80/20 分組切分。
    # 建立五折分層分組切分器。
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    # 只取得第一折索引，並非完整五折交叉驗證。
    ti, vi = next(splitter.split(tr_full[TEXT], tr_full.label, groups=tr_full.pair_id))
    # 建立內部訓練及驗證資料表。
    tr, val = tr_full.iloc[ti].copy(), tr_full.iloc[vi].copy()
    # 檢查兩者是否有配對洩漏。
    if set(tr.pair_id) & set(val.pair_id):
        raise ValueError("內部切分有配對洩漏")
    # 確保兩個子集合都含四個類別。
    if set(tr.label) != set(LABELS) or set(val.label) != set(LABELS):
        raise ValueError("內部切分缺類別")
    # 保存內部切分的樣本 ID 及用途。
    pd.concat([tr[["instance_id"]].assign(split="train"),
               val[["instance_id"]].assign(split="validation")]).to_csv(
        TABLE/"internal_split.csv", index=False)
    # 顯示三個資料集的樣本數。
    print(f"Internal train: {len(tr)}, internal validation: {len(val)}, official dev: {len(dev)}")

    # 冷凍 encoder 並未擬合資料。所有 train embeddings 只編碼一次，
    # ti/vi 固定分組索引用於切分；official dev 此時不生成 embeddings。
    # 取得完整官方訓練集的凍結語意向量。
    u,v=encode_pairs(tr_full,"train",batch_size,device,encoder_holder,use_cache=not no_cache)
    # 將兩組向量融合成 1920 維特徵。
    Xfull=fuse(u,v)
    # 依切分索引取出訓練及驗證矩陣。
    Xtr,Xval=Xfull[ti],Xfull[vi]
    # 顯示向量與融合特徵維度。
    print(f"Embedding dim={EMBED_DIM}, pair feature dim={Xfull.shape[1]}",flush=True)
    # 初始化搜尋結果串列。
    results=[]
    # 定義單組超參數的訓練及評估流程。
    def evaluate_config(cfg,trial):
        # 記錄訓練起始時間。
        start=time.perf_counter()
        # 訓練 SVM 並取得收斂狀態。
        model,converged=fit_svm(cfg,Xtr,tr.label.to_numpy())
        # 計算訓練耗時，包含可能的重試。
        elapsed=time.perf_counter()-start
        # 分別預測訓練及驗證資料。
        tp,vp=model.predict(Xtr),model.predict(Xval)
        # 計算兩個集合的分類指標。
        a,b=metrics(tr.label,tp),metrics(val.label,vp)
        # 計算內部驗證集方向一致性。
        consistency,_=directional(train_ref,val.instance_id,vp)
        # 組合超參數、收斂狀態、耗時及各項指標。
        row=dict(trial=trial,**cfg,converged=converged,
                 solver_iterations=int(model.n_iter_),fit_seconds=elapsed,
                 **{f"train_{k}":v for k,v in a.items()},
                 **{f"val_{k}":v for k,v in b.items()},
                 **{f"val_{k}":v for k,v in consistency.items()})
        # 記錄訓練與驗證 Weighted F1 差距。
        row["f1_gap"]=a["weighted_f1"]-b["weighted_f1"]
        # 顯示目前實驗參數及結果。
        print(f"Trial {trial:02d}: C={cfg['C']:g}, class_weight={cfg['class_weight']} | "
              f"Train F1={a['weighted_f1']:.4f} Val F1={b['weighted_f1']:.4f} "
              f"converged={converged}",flush=True)
        # 回傳單組實驗紀錄。
        return row

    # 先跑 baseline C 探索，再跑剩餘組合；初始探索結果直接納入 20 組網格。
    # 取得超參數欄位名稱。
    keys = list(GRID)
    # 定義用於去除重複設定的鍵值。
    def key(cfg):
        return tuple(cfg[k] for k in keys)
    # 建立固定類別權重下的十組 C 探索。
    probes = [dict(**BASE,C=c) for c in GRID["C"]]
    # 建立完整網格的所有參數組合。
    grid = [dict(zip(keys, values)) for values in product(*(GRID[k] for k in keys))]
    # 初始化已處理設定集合。
    seen = set()
    # 保存去重後的設定順序。
    ordered = []
    # 先排列初始探索，再排列完整網格。
    for cfg in probes+grid:
        # 只加入尚未出現的設定。
        if key(cfg) not in seen:
            seen.add(key(cfg))
            ordered.append(cfg)
    # 顯示不同參數組合總數。
    print(f"Unique hyperparameter combinations: {len(ordered)}")

    # 逐組訓練及評估。
    for i,cfg in enumerate(ordered,start=1):
        # 執行單組設定。
        row = evaluate_config(cfg,i)
        # 加入搜尋結果。
        results.append(row)
        # 每組完成後即保存目前所有結果。
        pd.DataFrame(results).to_csv(TABLE/"search_results.csv", index=False)
        # 初始探索完成時另外輸出曲線資料。
        if i==len(probes):
            probe = pd.DataFrame(results)
            # 保存初始 C 探索的數值。
            probe.to_csv(TABLE/"probe_c_curve.csv", index=False)
            # 繪製初始 C 探索曲線。
            plot_c_curve(probe,"01_probe_c_curve.png","M09 | Baseline C Sweep")

    # 主標準與 M01 一致：內部驗證 Weighted F1 最大。
    # 同分時以 HardCons、SoftCons 較高優先，再選較小 C。
    # 將搜尋結果轉為資料表。
    df = pd.DataFrame(results)
    # 依收斂、驗證 F1、一致性及 C 等條件排序。
    ranked = df.sort_values(["converged","val_weighted_f1","val_hard_cons",
                             "val_soft_cons","C","trial"],
                            ascending=[False,False,False,False,True,True])
    # 保存排序後的完整搜尋結果。
    ranked.to_csv(TABLE/"search_results_ranked.csv",index=False)
    # 只保留收斂的設定。
    valid = ranked[ranked.converged]
    # 若沒有收斂的設定則停止訓練流程。
    if valid.empty:
        raise RuntimeError("所有組別均未收斂；請檢查求解器設定")
    # 取出排名第一的有效試驗編號。
    best_id = int(valid.iloc[0].trial)
    # 取得該試驗的原始紀錄。
    winner = next(row for row in results if row["trial"]==best_id)
    # 擷取最佳超參數。
    cfg = {k:winner[k] for k in keys}
    # 將最佳設定寫入 JSON。
    (OUT/"best_config.json").write_text(json.dumps(winner,indent=2),encoding="utf-8")
    # 篩出與最佳類別權重相同的實驗。
    same=df[df.class_weight.fillna("None").eq(str(cfg["class_weight"]))]
    # 繪製最佳權重設定下的 C 曲線。
    plot_c_curve(same,"02_best_setting_c_curve.png","M09 | Selected Class Weight")
    # 取前十名並反轉繪圖順序。
    top=valid.head(10).iloc[::-1]
    fig,ax=plt.subplots(figsize=(9,5))
    # 繪製前十名驗證 F1 的水平長條圖。
    bars=ax.barh([f"Trial {i}" for i in top.trial],top.val_weighted_f1,color=GREEN)
    # 在長條旁標註四位小數的分數。
    ax.bar_label(bars,fmt="%.4f",padding=4)
    ax.set(xlim=(0,1.12),xlabel="Internal validation Weighted F1",
           title="M09 | Top 10 Converged Configurations")
    # 保存前十名圖表。
    save_fig(fig,"03_top10_parameters.png")

    # 以完整官方 train 重新 fit 最佳 Linear SVM；此時才處理官方 dev。
    # 使用完整官方訓練資料重新訓練最佳 SVM。
    model,converged=fit_svm(cfg,Xfull,tr_full.label.to_numpy())
    # 確認最終模型已收斂。
    if not converged:
        raise RuntimeError("最佳模型在完整訓練集未收斂，停止輸出")
    # 封裝分類器、超參數與編碼器版本資訊。
    bundle={"classifier":model,"config":cfg,"model_id":MODEL_ID,"revision":MODEL_REVISION,
            "feature_version":FEATURE_VERSION,"embedding_dim":EMBED_DIM,
            "normalize_embeddings":True}
    # 保存模型封裝，不包含編碼器權重。
    joblib.dump(bundle,MODELS/"m09_sbert_svm.joblib")
    # 選定模型後才取得官方開發集語意向量。
    ud,vd=encode_pairs(dev,"dev",batch_size,device,encoder_holder,use_cache=not no_cache)
    # 建立官方開發集的融合特徵。
    Xdev=fuse(ud,vd)
    # 預測完整官方訓練集。
    tp=model.predict(Xfull)
    # 預測官方開發集。
    pred=model.predict(Xdev)
    # 取得各類別決策分數，並非機率。
    margins=model.decision_function(Xdev)

    # 平均絕對係數供五個語意向量區塊的分析，不代表因果重要性。
    # 定義五個語意區塊的圖表名稱。
    blocks=["u: Premise","v: Hypothesis","u-v: Signed difference",
            "|u-v|: Abs difference","u*v: Product"]
    # 先對各類別係數取絕對值平均，再對每個 384 維區塊平均。
    magnitude=np.abs(model.coef_).mean(axis=0).reshape(5,EMBED_DIM).mean(axis=1)
    # 建立區塊係數分析表。
    coef=pd.DataFrame({"feature_block":blocks,"mean_abs_coefficient":magnitude})
    # 保存係數分析數值。
    coef.to_csv(TABLE/"embedding_block_coefficients.csv",index=False)
    fig,ax=plt.subplots(figsize=(9,4.5))
    # 繪製五個區塊的平均絕對係數。
    ax.barh(blocks,magnitude,color=GREEN)
    # 反轉縱軸，使第一個區塊置頂。
    ax.invert_yaxis()
    ax.set(xlabel="Mean absolute coefficient",title="M09 | Embedding block coefficients")
    # 保存區塊分析圖。
    save_fig(fig,"07_embedding_block_coefficients.png")
    # 核對開發集參考標籤。
    check_reference(dev,dev_ref)
    # 計算完整訓練及開發集分類指標。
    a,b=metrics(tr_full.label,tp),metrics(dev.label,pred)
    # 分別評估兩個資料集的方向一致性。
    for df0,pr,ref,sco,name in [(tr_full,tp,train_ref,a,"train"),(dev,pred,dev_ref,b,"dev")]:
        # 取得一致性指標及逐對明細。
        d,detail=directional(ref,df0.instance_id,pr)
        # 將一致性指標加入分類結果。
        sco.update(d)
        # 保存每個集合的配對明細。
        detail.to_csv(TABLE/f"{name}_consistency.csv",index=False)
    # 組合模型版本、設定、指標及評分限制等資訊。
    summary={"model":"M09_SBERT_LinearSVM","seed":SEED,
             "encoder":MODEL_ID,"revision":MODEL_REVISION,"embedding_dim":EMBED_DIM,
             "pair_feature_dim":5*EMBED_DIM,"requested_encoding_device":device,"sentence_transformers_version":sentence_transformers.__version__,
             "torch_version":str(torch.__version__),
             "best_config":winner,"train":a,"official_dev":b,
             "score_note":"Local SoftCons/HardCons, not official scorer",
             "margin_note":"LinearSVC decision_function values are not probabilities"}
    # 保存完整 JSON 評估摘要。
    (OUT/"metrics.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    # 保存訓練及開發集指標比較表。
    pd.DataFrame({"train":a,"official_dev":b}).to_csv(TABLE/"final_metrics.csv")

    # 建立包含 ID 與預測標籤的提交資料。
    submission=pd.DataFrame({"instance_id":dev.instance_id,"label":pred})
    # 讀取官方提交模板。
    template=read_data("dev","submission_template")
    # 檢查模板與預測 ID 是否一致。
    if set(template.instance_id)!=set(submission.instance_id):
        raise ValueError("提交模板 ID 不一致")
    # 依模板 ID 順序合併預測並輸出提交檔。
    template[["instance_id"]].merge(submission,on="instance_id",validate="one_to_one").to_csv(
        OUT/"dev_submission.csv",index=False)
    # 複製開發集文字、ID 與真實標籤。
    detail=dev[["instance_id",*TEXT,"label"]].copy()
    # 加入預測標籤欄位。
    detail["prediction"]=pred
    # 標記是否預測正確。
    detail["correct"]=detail.label.eq(detail.prediction)
    # 遍歷分類器的類別順序。
    for i,name in enumerate(model.classes_):
        # 保存各類別的決策分數。
        detail[f"margin_{name}"]=margins[:,i]
    # 輸出全部開發集預測明細。
    detail.to_csv(TABLE/"dev_predictions.csv",index=False)
    # 另外保存分類錯誤的樣本。
    detail[~detail.correct].to_csv(TABLE/"dev_errors.csv",index=False)
    # 計算每類 Precision、Recall、F1 與樣本數等報告。
    report=pd.DataFrame(classification_report(dev.label,pred,labels=LABELS,
                         output_dict=True,zero_division=0)).T
    # 保存分類報告。
    report.to_csv(TABLE/"classification_report.csv")
    # 建立四分類混淆矩陣。
    cm=confusion_matrix(dev.label,pred,labels=LABELS)
    # 保存混淆矩陣的原始計數。
    pd.DataFrame(cm,index=LABELS,columns=LABELS).to_csv(TABLE/"confusion_matrix.csv")
    fig,ax=plt.subplots(figsize=(7,6))
    # 使用自訂色階繪製混淆矩陣。
    im=ax.imshow(cm,cmap=LinearSegmentedColormap.from_list("beige",[BG,GREEN,"#243E45"]))
    # 逐列遍歷真實類別。
    for i in range(len(LABELS)):
        # 逐欄遍歷預測類別。
        for j in range(len(LABELS)):
            # 在格子中央標出樣本數，依背景深淺調整文字顏色。
            ax.text(j,i,str(cm[i,j]),ha="center",va="center",
                    color="white" if cm[i,j]>cm.max()*.55 else INK)
    # 設定橫軸類別名稱及旋轉角度。
    ax.set_xticks(range(4),[SHORT[x] for x in LABELS],rotation=20,ha="right")
    # 設定縱軸類別名稱。
    ax.set_yticks(range(4),[SHORT[x] for x in LABELS])
    # 標示橫軸為預測、縱軸為真實標籤。
    ax.set(xlabel="Predicted",ylabel="Gold",title="M09 | Development Confusion Matrix")
    # 加入色階說明。
    fig.colorbar(im,ax=ax,shrink=.8)
    # 保存混淆矩陣圖。
    save_fig(fig,"04_confusion_matrix.png")

    # 選定最終比較的五種指標。
    ks=["accuracy","weighted_f1","macro_f1","soft_cons","hard_cons"]
    # 建立各指標的橫軸位置。
    x=np.arange(len(ks))
    fig,ax=plt.subplots(figsize=(10,5))
    # 分別繪製訓練與官方開發集長條。
    for shift,score,color,label in [(-.19,a,BLUE,"Train"),(.19,b,BROWN,"Official dev")]:
        # 以不同位移並列兩個集合的分數。
        bars=ax.bar(x+shift,[score[k] for k in ks],.36,color=color,label=label)
        # 以百分比標註各長條。
        ax.bar_label(bars,labels=[f"{score[k]:.1%}" for k in ks],padding=3)
    # 設定指標名稱。
    ax.set_xticks(x,["Accuracy","Weighted F1","Macro F1","SoftCons","HardCons"])
    # 預留上方空間以容納數值標籤。
    ax.set_ylim(0,1.15)
    # 設定圖表標題。
    ax.set_title("M09 | Final Metrics",pad=34)
    # 將圖例置於圖表上方。
    ax.legend(loc="lower center",bbox_to_anchor=(.5,1.01),ncol=2,frameon=False)
    # 保存最終指標比較圖。
    save_fig(fig,"05_final_metrics.png")

    fig,ax=plt.subplots(figsize=(9,5))
    # 建立四個類別的橫軸位置。
    x=np.arange(4)
    # 分別繪製 Precision、Recall 及 F1。
    for shift,col,color in [(-.25,"precision",GREEN),(0,"recall",BLUE),(.25,"f1-score",BROWN)]:
        # 從分類報告依標籤順序取出指標。
        vals=report.loc[LABELS,col].to_numpy()
        # 以不同位置並排各項指標。
        bars=ax.bar(x+shift,vals,.23,color=color,label=col)
        # 標示兩位小數的數值。
        ax.bar_label(bars,fmt="%.2f",fontsize=9,padding=3)
    # 設定各類別簡稱。
    ax.set_xticks(x,[SHORT[x] for x in LABELS])
    ax.set_ylim(0,1.14)
    ax.set_title("M09 | Per-Class Development Metrics",pad=34)
    ax.legend(loc="lower center",bbox_to_anchor=(.5,1.01),ncol=3,frameon=False)
    # 保存各類別效能圖。
    save_fig(fig,"06_class_performance.png")
    # 印出完整評估摘要。
    print(json.dumps(summary,indent=2))
    # 顯示輸出目錄。
    print(f"Outputs: {OUT}")


# 對新測試資料執行預測，不重新訓練分類器。
def predict(path,destination,device="auto",batch_size=64):
    # 讀取測試 CSV 並保留空字串。
    df=pd.read_csv(path,dtype=str,keep_default_na=False)
    # 檢查必要欄位與 ID 唯一性。
    if not set(["instance_id",*TEXT]).issubset(df.columns) or df.instance_id.duplicated().any():
        raise ValueError("測試 CSV 需唯一 instance_id、text1、text2")
    # 載入已儲存的分類器及其設定。
    bundle=joblib.load(MODELS/"m09_sbert_svm.joblib")
    # 核對編碼器名稱、版本及融合方式。
    if (bundle["model_id"],bundle["revision"],bundle["feature_version"])!=(MODEL_ID,MODEL_REVISION,FEATURE_VERSION):
        raise ValueError("分類器與目前 encoder 或 feature version 不相符")
    # 依固定編碼器產生測試向量，不讀寫資料集快取。
    u,v=encode_pairs(df,"test",batch_size,choose_device(device),{},use_cache=False)
    # 建立預測輸出目錄。
    destination.parent.mkdir(parents=True,exist_ok=True)
    # 將 ID 與分類結果寫成 CSV。
    pd.DataFrame({"instance_id":df.instance_id,
                  "label":bundle["classifier"].predict(fuse(u,v))}).to_csv(destination,index=False)


# 直接執行本檔時才解析命令列並啟動流程。
if __name__=="__main__":
    # 建立命令列參數解析器。
    parser=argparse.ArgumentParser()
    # 指定測試資料路徑，提供此參數時進入預測模式。
    parser.add_argument("--predict",type=Path)
    # 指定預測結果輸出位置。
    parser.add_argument("--output",type=Path,default=OUT/"test_submission.csv")
    # 指定 CPU、CUDA 或自動選擇裝置。
    parser.add_argument("--device",default="auto",help="auto, cpu, cuda, cuda:0")
    # 指定句子編碼的批次大小。
    parser.add_argument("--batch-size",type=int,default=64)
    # 啟用時不使用資料集向量快取。
    parser.add_argument("--no-cache",action="store_true",help="不讀寫或復用 embedding cache")
    # 解析使用者輸入的命令列參數。
    args=parser.parse_args()
    # 檢查批次大小是否為正整數。
    if args.batch_size<1:
        parser.error("--batch-size must be positive")
    # 根據是否提供預測路徑決定執行模式。
    if args.predict:
        # 執行已訓練模型的預測流程。
        predict(args.predict,args.output,args.device,args.batch_size)
    else:
        # 未指定預測路徑時執行訓練流程。
        train(args.device,args.batch_size,args.no_cache)
