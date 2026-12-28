"""M08: Sentence-BERT + SGD Logistic Regression (DiCo-NLI Track 1 English)."""
# 匯入 Path，方便組合及管理檔案路徑。
from pathlib import Path
# 使用笛卡兒積產生所有超參數組合。
from itertools import product
# 解析命令列執行參數。
import argparse
# 讀寫 JSON 格式的設定與評估結果。
import json
# 量測訓練與搜尋耗時。
import time
# 利用 SHA-256 建立文字內容的快取識別碼。
import hashlib
# 匯入 PyTorch，供裝置判斷與模型推論使用。
import torch
# 匯入套件以記錄版本資訊。
import sentence_transformers
# 載入 Sentence-BERT 的句子編碼器介面。
from sentence_transformers import SentenceTransformer

# 儲存與讀取訓練完成的分類器。
import joblib
import matplotlib
# 使用非互動式繪圖後端，直接輸出圖片。
matplotlib.use("Agg")
import matplotlib.pyplot as plt
# 建立自訂色階供混淆矩陣使用。
from matplotlib.colors import LinearSegmentedColormap
# 處理向量、矩陣及數值運算。
import numpy as np
# 讀取 CSV 並整理表格。
import pandas as pd
# 使用支援逐批更新的線性分類器。
from sklearn.linear_model import SGDClassifier
# 匯入分類評估指標。
from sklearn.metrics import (
    accuracy_score, f1_score, log_loss, classification_report, confusion_matrix,
)
# 以類別比例及配對群組進行資料切分。
from sklearn.model_selection import StratifiedGroupKFold
# 計算每筆樣本的類別平衡權重。
from sklearn.utils.class_weight import compute_sample_weight

# 取得目前腳本所在資料夾。
ROOT = Path(__file__).resolve().parent
# 設定輸入資料路徑。
DATA = ROOT / "data"
# 設定實驗輸出根目錄。
OUT = ROOT / "outputs"
# 設定圖表輸出位置。
FIG = OUT / "figures"
# 設定 CSV 表格輸出位置。
TABLE = OUT / "tables"
# 設定模型儲存位置。
MODELS = OUT / "models"
# 固定亂數種子，提高實驗可重現性。
SEED = 42
# 每組分類器完整訓練 80 輪。
MAX_EPOCHS = 80
# 指定前提及假設的文字欄位。
TEXT = ["text1", "text2"]
# 排序四種類別，建立固定的標籤順序。
LABELS = np.array(sorted(["EQUIVALENCE", "FORWARD_ENTAILMENT",
                          "BACKWARD_ENTAILMENT", "NEGATIVE_OTHER"]))
# 定義交換前提與假設後的可逆標籤對應。
REV = {"EQUIVALENCE": "EQUIVALENCE", "FORWARD_ENTAILMENT": "BACKWARD_ENTAILMENT",
       "BACKWARD_ENTAILMENT": "FORWARD_ENTAILMENT"}

# 米色圖表，與 M01 基準版本維持一致。
BG = "#F5EFE2"
BLUE, GREEN, BROWN, INK = "#567787", "#658574", "#B78352", "#3D352C"
# 統一所有圖表的外觀與字體。
plt.rcParams.update({
    "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
    "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK,
    "ytick.color": INK, "axes.edgecolor": "#C9BDA9",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.titleweight": "bold", "font.size": 11,
})

# 冷凍英文 Sentence-BERT。固定模型版本，第一回需要 Hugging Face 下載。
# 指定預訓練英文句子編碼器。
MODEL_ID="sentence-transformers/all-MiniLM-L6-v2"
# 鎖定模型版本，避免日後權重更新造成差異。
MODEL_REVISION="c9745ed1d9f207416be6d2e6f8de32d1f16199bf"
# 每個句子向量包含 384 個維度。
EMBED_DIM=384
# 標記向量融合方式的版本。
FEATURE_VERSION="sbert-u-v-diff-abs-product-v1"
# 設定向量快取目錄。
CACHE=OUT/"cache"
# 4 × 3 × 2 = 24 組；初始 probe 包含在網格中。
# 定義分類器超參數搜尋網格。
GRID = {
    # 比較不同 L2 正則化強度。
    "alpha": [5e-6, 1e-5, 1e-4, 1e-3],
    # 比較固定學習率的候選值。
    "eta0": [0.01, 0.05, 0.1],
    # 比較是否依類別頻率平衡樣本權重。
    "class_weight": [None, "balanced"],
}
# 指定第一組觀察實驗的參數。
BASE = dict(alpha=5e-6,eta0=0.1,class_weight=None)


# 依資料切分及檔案類型載入 CSV。
def read_data(split, kind="participant_labeled"):
    # 同時接受官方原名以及下載後的 (1) 後綴。
    # 組合官方資料檔案名稱。
    name = f"dico_nli_{split}_track1_{kind}"
    # 建立兩種可能的檔案路徑。
    candidates = [DATA / f"{name}.csv", DATA / f"{name}(1).csv"]
    # 取得第一個存在的檔案。
    path = next((p for p in candidates if p.exists()), None)
    # 找不到資料時停止並顯示提示。
    if path is None:
        raise FileNotFoundError(f"請將 {name}.csv 放到 {DATA}")
    # 將欄位讀為字串，保留空字串。
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    # 檢查樣本 ID 是否重複。
    if df.instance_id.duplicated().any():
        raise ValueError(f"重複 ID：{path}")
    # 回傳資料表。
    return df


# 依使用者指定值決定編碼裝置。
def choose_device(requested):
    # auto 模式優先使用可用的 CUDA GPU。
    if requested=="auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    # 指定 CUDA 卻沒有可用 GPU 時回報錯誤。
    if requested.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("要求 CUDA 但目前 PyTorch 未偵測到可用 GPU；改用 --device cpu")
    # 回傳指定裝置名稱。
    return requested


# 載入固定版本的預訓練編碼器。
def load_encoder(device):
    # 模型權重固定，不進行 fine-tuning。第一次執行須下載模型。
    # 關閉遠端自訂程式碼信任選項並指定裝置。
    model=SentenceTransformer(MODEL_ID,revision=MODEL_REVISION,device=device,
                              trust_remote_code=False)
    # 切換到評估模式。
    model.eval()
    # 逐一關閉參數梯度，避免更新編碼器權重。
    for param in model.parameters():
        param.requires_grad_(False)
    # 確認模型輸出維度符合設定。
    if model.get_sentence_embedding_dimension()!=EMBED_DIM:
        raise ValueError("模型輸出向量維度與預期不符")
    # 回傳凍結的編碼器。
    return model


# 根據資料內容產生快取指紋。
def digest_texts(df):
    # 快取依照實際文字內容、順序、模型版本與編碼設定辨識。
    # 不使用 pair_id、instance_id、label 進行語意特徵建模。
    # 組合模型版本、正規化設定及有序文字內容。
    payload={"model_id":MODEL_ID,"revision":MODEL_REVISION,
             "normalization":"l2","embedding_dtype":"float32",
             "text1":df.text1.tolist(),"text2":df.text2.tolist()}
    # 將 JSON 編碼為 UTF-8，計算 SHA-256 雜湊。
    return hashlib.sha256(json.dumps(payload,ensure_ascii=False,separators=(",",":")).encode("utf-8")).hexdigest()


# 檢查兩組向量的形狀、資料型別與有限數值。
def validate_embeddings(u,v,n):
    return (u.shape==v.shape==(n,EMBED_DIM) and u.dtype==np.float32
            and v.dtype==np.float32 and np.isfinite(u).all() and np.isfinite(v).all())


# 將每對文字轉換成兩組句子向量，必要時使用快取。
def encode_pairs(df,split,batch_size,device,encoder_holder,use_cache=True):
    # 凍結的模型只看單一短語；重複短語僅編碼一次。
    # 官方 dev 在選好參數以後才呼叫此函式。
    # 計算目前資料的快取指紋。
    signature=digest_texts(df)
    # 依資料切分指定 NPZ 快取檔名。
    path=CACHE/f"{split}_embeddings.npz"
    # 建立快取資料夾。
    CACHE.mkdir(parents=True,exist_ok=True)
    # 僅在啟用快取且檔案存在時嘗試讀取。
    if use_cache and path.exists():
        try:
            # 禁止 pickle，讀取既有 NumPy 壓縮檔。
            with np.load(path,allow_pickle=False) as cache:
                # 取出前提與假設向量。
                u,v=cache["u"],cache["v"]
                # 確認指紋一致且向量有效才重用。
                if str(cache["signature"].item())==signature and validate_embeddings(u,v,len(df)):
                    print(f"Loaded {split} embedding cache: {path}",flush=True)
                    return u,v
        # 快取損壞或欄位不完整時重新編碼。
        except (OSError,ValueError,KeyError):
            print(f"Invalid cache {path}; regenerating",flush=True)
    # 尚未載入編碼器時才建立模型。
    if encoder_holder.get("model") is None:
        encoder_holder["model"]=load_encoder(device)
    # 重用已載入的編碼器。
    encoder=encoder_holder["model"]
    # 分別取出兩個文字欄位。
    aa,bb=df.text1.tolist(),df.text2.tolist()
    # 去除重複短語並保留首次出現順序。
    unique=list(dict.fromkeys(aa+bb))
    # 建立短語到向量列索引的對照表。
    indices={t:i for i,t in enumerate(unique)}
    print(f"Encoding {split}: {len(unique)} unique phrases, device={device}",flush=True)
    # 在推論模式下執行，不建立梯度計算圖。
    with torch.inference_mode():
        # 批次產生 L2 正規化的句子向量。
        matrix=encoder.encode(unique,batch_size=batch_size,normalize_embeddings=True,
                              convert_to_numpy=True,show_progress_bar=True)
    # 統一向量資料型別為 float32。
    matrix=np.asarray(matrix,dtype=np.float32)
    # 依原始前提順序還原向量。
    u=matrix[[indices[t] for t in aa]]
    # 依原始假設順序還原向量。
    v=matrix[[indices[t] for t in bb]]
    # 檢查編碼結果是否有效。
    if not validate_embeddings(u,v,len(df)):
        raise ValueError("向量維度或數值無效")
    # 啟用快取時保存向量及環境資訊。
    if use_cache:
        np.savez_compressed(path,u=u,v=v,signature=np.array(signature),
                            model_id=np.array(MODEL_ID),revision=np.array(MODEL_REVISION),
                            normalize=np.array("l2"),device=np.array(device),
                            sentence_transformers_version=np.array(sentence_transformers.__version__),
                            torch_version=np.array(str(torch.__version__)))
    # 回傳兩個方向的句子向量。
    return u,v


# 將兩組向量融合為分類器輸入。
def fuse(u,v):
    # 固定 5 個語意向量區塊，保留順序與正負方向差。
    # u*v 是逐元素乘法；絕對差與乘積交換時不變，
    # 原始 u/v 及有號差 u-v 在交換後會變換。
    # 確認兩組向量具有相同的二維形狀。
    if u.shape!=v.shape or u.ndim!=2 or u.shape[1]!=EMBED_DIM:
        raise ValueError("embedding shape mismatch")
    # 串接五個 384 維區塊，形成 1920 維特徵並轉為 float64。
    return np.concatenate([u,v,u-v,np.abs(u-v),u*v],axis=1).astype(np.float64,copy=False)


# 依目前設定建立 SGD 邏輯分類器。
def make_classifier(cfg):
    # SGDClassifier(log_loss) 是線性邏輯分類器，支援 partial_fit。
    # 平衡權重由 sample_weight 計算，避免 partial_fit 不支援 balanced 的限制。
    # 採用 log loss、L2 正則化及固定學習率。
    return SGDClassifier(
        loss="log_loss", penalty="l2", alpha=cfg["alpha"],
        learning_rate="constant", eta0=cfg["eta0"],
        shuffle=False, random_state=SEED,
    )


# 計算每筆訓練樣本的權重。
def weights(y, cfg):
    # 平衡模式使用類別頻率權重，否則全部為 1。
    return (compute_sample_weight("balanced", y)
            if cfg["class_weight"] == "balanced" else np.ones(len(y)))


# 執行一次完整訓練輪次。
def step(model, X, y, w, rng):
    # 每個 epoch 隨機洗牌，一次遍歷全部訓練樣本。
    # 隨機排列訓練樣本索引。
    idx = rng.permutation(len(y))
    # 以同一排列更新特徵、標籤與權重，保留完整類別清單。
    model.partial_fit(X[idx], y[idx], classes=LABELS, sample_weight=w[idx])


# 計算分類器在指定資料集上的指標。
def scores(model, X, y):
    # 取得各類別預測機率。
    prob = model.predict_proba(X)
    # 取得預測類別。
    pred = model.predict(X)
    return {
        # 計算預測機率的交叉熵損失。
        "loss": float(log_loss(y, prob, labels=model.classes_)),
        # 計算正確分類比例。
        "accuracy": float(accuracy_score(y, pred)),
        # 依各類別樣本數加權計算 F1。
        "weighted_f1": float(f1_score(y, pred, average="weighted", zero_division=0)),
    }


# 以歷史損失判斷可能的過擬合警訊，並非早停。
def detect_overfit(history, delta=0.01, consecutive=5):
    """啟發式警訊：驗證 loss 比先前最低點高 delta，
    同時訓練 loss 低於該最低點時的訓練 loss，連續成立 5 輪。
    回傳第一輪警訊；若未觀察到則回傳 None。"""
    # 初始化最低驗證損失。
    best_loss = float("inf")
    # 記錄最低驗證損失當時的訓練損失。
    train_at_best = float("inf")
    # 初始化連續符合警訊條件的輪數。
    streak = 0
    # 依輪次檢查歷史紀錄。
    for row in history:
        # 發現更低驗證損失時更新基準。
        if row["val_loss"] < best_loss:
            best_loss = row["val_loss"]
            train_at_best = row["train_loss"]
            streak = 0
        # 驗證損失上升且訓練損失下降時累計警訊。
        elif (row["val_loss"] > best_loss + delta
              and row["train_loss"] < train_at_best):
            streak += 1
            # 達連續輪數門檻時回傳起始輪次。
            if streak >= consecutive:
                return row["epoch"] - consecutive + 1
        else:
            streak = 0
    # 未出現警訊則回傳 None。
    return None


# 執行單組超參數的完整訓練與評估。
def run_trial(cfg, Xtr, Xval, ytr, yval):
    # 建立新的分類器。
    model = make_classifier(cfg)
    # 初始化固定種子的亂數產生器。
    rng = np.random.default_rng(SEED)
    # 取得訓練資料權重。
    w = weights(ytr, cfg)
    # 建立逐輪指標紀錄。
    history = []
    # 初始化最佳結果。
    best = None
    # 逐輪訓練，不提前停止。
    for epoch in range(1, MAX_EPOCHS + 1):
        # 更新一次模型。
        step(model, Xtr, ytr, w, rng)
        # 分別計算訓練與驗證指標。
        a, b = scores(model, Xtr, ytr), scores(model, Xval, yval)
        # 將輪次與兩組指標整理成一筆紀錄。
        row = {"epoch": epoch, **{f"train_{k}": v for k, v in a.items()},
               **{f"val_{k}": v for k, v in b.items()}}
        # 加入完整歷史。
        history.append(row)

        # Weighted F1 優先；同分時選驗證 loss 較低的模型。
        # 建立排序鍵，F1 越高且 loss 越低越好。
        key = (row["val_weighted_f1"], -row["val_loss"])
        # 目前結果優於先前最佳值時更新紀錄。
        if best is None or key > best[0]:
            best = (key, row.copy())
            # 複製最佳輪次的驗證預測。
            best_pred = model.predict(Xval).copy()

    # 回傳歷史、最佳紀錄、過擬合警訊與最佳預測。
    return history, best[1], detect_overfit(history), best_pred


# 定義統一的圖片儲存函式。
def save_plot(fig, name):
    # 以 220 dpi 輸出圖表並調整邊界。
    fig.savefig(FIG / name, dpi=220, bbox_inches="tight", facecolor=BG, pad_inches=.2)
    # 關閉圖表以釋放資源。
    plt.close(fig)


# 繪製各輪訓練與驗證曲線。
def plot_history(history, best_epoch, overfit_epoch, prefix):
    # 將歷史紀錄轉成資料表。
    df = pd.DataFrame(history)
    # 依序繪製損失、加權 F1 及準確率。
    for metric, title in [("loss", "Log Loss"), ("weighted_f1", "Weighted F1"),
                          ("accuracy", "Accuracy")]:
        # 建立畫布及座標軸。
        fig, ax = plt.subplots(figsize=(9, 5))
        # 繪製訓練曲線。
        ax.plot(df.epoch, df[f"train_{metric}"], color=BLUE, lw=2, label="Train")
        # 繪製內部驗證曲線。
        ax.plot(df.epoch, df[f"val_{metric}"], color=BROWN, lw=2, label="Internal validation")
        # 以虛線標示選定輪次。
        ax.axvline(best_epoch, color=GREEN, linestyle="--", label=f"Selected epoch {best_epoch}")
        # 有過擬合警訊時標示警訊區間。
        if overfit_epoch is not None:
            ax.axvspan(overfit_epoch, df.epoch.max(), color="#B78352", alpha=.12,
                       label=f"Overfit warning {overfit_epoch}")
        # 設定座標軸與標題。
        ax.set(xlabel="Epoch", ylabel=title,
               title=f"M08 | {prefix.replace('_', ' ').title()} - {title}")
        # 加入淡色格線。
        ax.grid(alpha=.2)
        # 顯示圖例。
        ax.legend(facecolor=BG)
        # 保存各指標圖片。
        save_plot(fig, f"{prefix}_{metric}.png")


# 計算本地實作的方向一致性指標。
def paired_metrics(reference, prediction):
    # 僅用於最終評分，不讓反向配對 ID 介入預測。
    # 依樣本 ID 建立正解索引。
    gold = reference.set_index("instance_id")
    # 依樣本 ID 建立預測索引。
    pred = prediction.set_index("instance_id")["label"]
    # 確認兩者包含相同樣本。
    if set(gold.index) != set(pred.index):
        raise ValueError("參考與預測 ID 不一致")
    # 建立已計算配對集合與詳細紀錄。
    seen, rows = set(), []
    # 逐一檢查參考樣本。
    for i, row in gold.iterrows():
        # 跳過未定義反向規則的類別。
        if row.label not in REV:
            continue
        # 取得反向配對 ID。
        j = row.reverse_pair_id
        # 檢查反向樣本存在且雙向指向正確。
        if j not in gold.index or j == i or gold.loc[j, "reverse_pair_id"] != i:
            raise ValueError(f"反向配對資料不完整：{i}")
        # 檢查正解符合反向標籤規則。
        if gold.loc[j, "label"] != REV[row.label]:
            raise ValueError(f"反向標籤不一致：{i}")
        # 使用無順序集合代表一組配對。
        key = frozenset([i, j])
        # 跳過已評估的配對，避免重複計數。
        if key in seen:
            continue
        # 標記配對已評估。
        seen.add(key)
        # SoftCons：預測標籤是否符合反向對應。
        soft = int(pred[i] in REV and REV[pred[i]] == pred[j])
        # HardCons：兩個方向是否均預測正確。
        hard = int(pred[i] == row.label and pred[j] == gold.loc[j, "label"])
        # 記錄單組配對的評估結果。
        rows.append(dict(instance_id=i, reverse_pair_id=j, soft=soft, hard=hard))
    # 沒有可逆配對時停止評估。
    if not rows:
        raise ValueError("沒有可逆配對")
    # 將配對紀錄轉成資料表。
    pairs = pd.DataFrame(rows)
    # 取平均作為兩項一致性指標。
    return float(pairs.soft.mean()), float(pairs.hard.mean()), pairs


# 主流程：資料切分、編碼、搜尋、重訓及評估。
def main(device="auto",batch_size=64,no_cache=False):
    # 決定 CPU 或 GPU 編碼裝置。
    device=choose_device(device)
    # 建立延遲載入編碼器的容器。
    encoder_holder={}
    # 建立所需輸出目錄。
    for folder in (OUT, FIG, TABLE, MODELS):
        folder.mkdir(parents=True, exist_ok=True)
    # 讀取官方訓練資料。
    train = read_data("train")
    # 讀取官方開發資料。
    dev = read_data("dev")
    # 檢查兩組資料的標籤及配對欄位。
    for df in (train, dev):
        if not df.label.isin(LABELS).all():
            raise ValueError("資料有未知標籤")
        if not df.pair_id.astype(bool).all():
            raise ValueError("資料缺少 pair_id")
    # 確認官方訓練與開發資料沒有群組重疊。
    if set(train.pair_id) & set(dev.pair_id):
        raise ValueError("官方 train/dev 來源配對重疊")

    # 僅由官方 train 切一個約 80/20 的分組驗證集。
    # pair_id 只用於切分，避免原始與反向樣本流入不同集合。
    # 建立五折分層群組切分器。
    split = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    # 只取第一折作為約 80/20 的內部切分。
    ti, vi = next(split.split(train[TEXT], train.label, groups=train.pair_id))
    # 依索引建立兩組獨立資料表。
    tr, val = train.iloc[ti].copy(), train.iloc[vi].copy()
    # 確認內部切分沒有群組重疊。
    if set(tr.pair_id) & set(val.pair_id):
        raise ValueError("內部驗證切分有配對洩漏")
    # 取出訓練與驗證標籤陣列。
    ytr, yval = tr.label.to_numpy(), val.label.to_numpy()
    # 確認兩組均包含全部類別。
    if set(ytr) != set(LABELS) or set(yval) != set(LABELS):
        raise ValueError("內部切分缺少某個類別")
    # 保存切分結果以便重現。
    pd.concat([tr[["instance_id"]].assign(split="train"),
               val[["instance_id"]].assign(split="validation")]).to_csv(
        TABLE / "internal_split.csv", index=False)
    print(f"Internal train={len(tr)}, internal validation={len(val)}, official dev={len(dev)}")

    # Frozen encoder 不從官方 train 學參數，先取得全部 train embeddings。
    # 內部 train/validation 仍依固定 group split 分別使用，不使用 official dev。
    # 一次編碼全部官方訓練文字；不更新編碼器權重。
    u,v=encode_pairs(train,"train",batch_size,device,encoder_holder,use_cache=not no_cache)
    # 融合所有訓練文字的向量。
    Xfull=fuse(u,v)
    # 依內部切分索引取出分類器輸入。
    Xtr,Xval=Xfull[ti],Xfull[vi]
    # 顯示單句及融合後的特徵維度。
    print(f"Embedding dim={EMBED_DIM}; pair feature dim={Xfull.shape[1]}",flush=True)
    # 載入訓練資料參考標籤。
    train_ref=read_data("train","reference")
    # 依 ID 比對參考與參賽者標籤。
    if not np.array_equal(train_ref.set_index("instance_id").loc[train.instance_id,"label"].to_numpy(),train.label.to_numpy()):
        raise ValueError("訓練 reference 與 participant 標籤不一致")
    # 取出內部驗證樣本對應的參考資料。
    val_ref=train_ref[train_ref.instance_id.isin(val.instance_id)]

    # 取得網格參數名稱。
    keys=list(GRID)
    # 建立所有參數的笛卡兒積組合。
    combos=[dict(zip(keys,values)) for values in product(*(GRID[k] for k in keys))]
    # 建立有序搜尋清單及去重集合。
    ordered,seen=[],set()
    # 先放入觀察組，再加入所有網格組合。
    for cfg in [BASE]+combos:
        # 將設定轉為可雜湊的 tuple。
        key=tuple(cfg[k] for k in keys)
        # 僅加入尚未出現的設定。
        if key not in seen:
            seen.add(key)
            ordered.append(cfg)
    print(f"Unique parameter combinations: {len(ordered)}",flush=True)
    # 初始化搜尋結果及逐輪歷史。
    results,all_history=[],[]
    # 開始計時。
    start=time.perf_counter()
    # 依序執行每組參數。
    for index,cfg in enumerate(ordered,start=1):
        # 訓練分類器並取得最佳輪次預測。
        hist,best,overfit,best_pred=run_trial(cfg,Xtr,Xval,ytr,yval)
        # 組合驗證樣本 ID 與最佳預測。
        val_prediction=pd.DataFrame({"instance_id":val.instance_id,"label":best_pred})
        # 計算驗證配對一致性。
        soft,hard,pairs=paired_metrics(val_ref,val_prediction)
        # 彙整參數、最佳指標及訓練歷史摘要。
        result={"trial":index,**cfg,"best_epoch":best["epoch"],
                **{k:v for k,v in best.items() if k!="epoch"},
                "val_soft_cons":soft,"val_hard_cons":hard,"val_reversible_pairs":len(pairs),
                "overfit_warning_epoch":overfit,"epochs_run":len(hist)}
        # 保存本次搜尋結果。
        results.append(result)
        # 為每輪紀錄加入實驗編號。
        all_history.extend({"trial":index,**r} for r in hist)
        # 印出搜尋進度及最佳分數。
        print(f"[{index:02d}/{len(ordered)}] F1={best['val_weighted_f1']:.4f}, epoch={best['epoch']}, params={cfg}",flush=True)
        # 每組結束立即保存搜尋表。
        pd.DataFrame(results).to_csv(TABLE/"search_results.csv",index=False)
        # 保存所有已完成組別的逐輪歷史。
        pd.DataFrame(all_history).to_csv(TABLE/"all_epoch_history.csv",index=False)
        # 第一組額外輸出觀察實驗資訊。
        if index==1:
            pd.DataFrame(hist).to_csv(TABLE/"probe_history.csv",index=False)
            (OUT/"probe_summary.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
            plot_history(hist,best["epoch"],overfit,"01_probe")

    # 依 F1 降序、loss 升序及編號升序排名。
    ranked = sorted(results, key=lambda r: (-r["val_weighted_f1"], r["val_loss"], r["trial"]))
    # 取得最佳參數組。
    winner = ranked[0]
    # 保存排名表。
    pd.DataFrame(ranked).to_csv(TABLE / "search_results_ranked.csv", index=False)
    # 擷取最佳超參數。
    cfg = {k: winner[k] for k in GRID}
    # 取得最佳訓練輪數。
    best_epoch = winner["best_epoch"]
    # 篩出最佳組的學習歷史。
    selected_history = [r for r in all_history if r["trial"] == winner["trial"]]
    # 繪製最佳組學習曲線。
    plot_history(selected_history, best_epoch, winner["overfit_warning_epoch"], "02_best_trial")
    # 保存最佳設定與搜尋耗時。
    (OUT / "best_config.json").write_text(json.dumps({
        **winner, "search_seconds": time.perf_counter() - start
    }, indent=2), encoding="utf-8")

    # 取前十名並反轉順序以便繪圖。
    top = pd.DataFrame(ranked[:10]).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 5))
    # 繪製各組驗證 F1 的水平長條。
    bars = ax.barh([f"Trial {i}" for i in top.trial], top.val_weighted_f1, color=GREEN)
    # 標示四位小數的分數。
    ax.bar_label(bars, fmt="%.4f", padding=4)
    ax.set(xlim=(0, 1.12), xlabel="Internal validation Weighted F1",
           title="M08 | Top 10 Hyperparameter Trials")
    # 保存超參數比較圖。
    save_plot(fig, "03_top10_parameters.png")

    # 最佳參數與最佳 Epoch 重新訓練全量官方 train。
    # official dev 的 embeddings 只在模型已選定後生成。
    # 最佳設定選定後才編碼官方開發資料。
    ud,vd=encode_pairs(dev,"dev",batch_size,device,encoder_holder,use_cache=not no_cache)
    # 融合開發資料的語意向量。
    Xdev=fuse(ud,vd)
    # 取得完整官方訓練標籤。
    yfull=train.label.to_numpy()
    # 重新建立最佳設定的分類器。
    model=make_classifier(cfg)
    # 重設固定種子的亂數產生器。
    rng=np.random.default_rng(SEED)
    # 計算全量訓練權重。
    w=weights(yfull,cfg)
    # 依最佳輪數在完整官方訓練集重訓。
    for epoch in range(1,best_epoch+1):
        step(model,Xfull,yfull,w,rng)
        print(f"Final refit epoch {epoch}/{best_epoch}",flush=True)
    # 保留固定 encoder 版本及特徵融合方式，分類器不包含可重新下載的 encoder 權重。
    # 打包分類器與編碼器識別、融合版本等資訊。
    bundle={"classifier":model,"config":cfg,"model_id":MODEL_ID,"revision":MODEL_REVISION,
            "feature_version":FEATURE_VERSION,"embedding_dim":EMBED_DIM,"best_epoch":best_epoch,
            "normalize_embeddings":True}
    # 將模型組合保存為 joblib 檔。
    joblib.dump(bundle,MODELS/"m08_sbert_lr.joblib")

    # 各語意區塊的平均絕對係數，供分析（不代表因果重要性）。
    # 定義五種語意特徵區塊名稱。
    blocks=["u: Premise","v: Hypothesis","u-v: Signed difference",
            "|u-v|: Abs difference","u*v: Product"]
    # 先對類別取絕對係數平均，再對各區塊的維度取平均。
    magnitude=np.abs(model.coef_).mean(axis=0).reshape(5,EMBED_DIM).mean(axis=1)
    # 整理區塊係數表。
    coef=pd.DataFrame({"feature_block":blocks,"mean_abs_coefficient":magnitude})
    # 輸出係數 CSV。
    coef.to_csv(TABLE/"embedding_block_coefficients.csv",index=False)
    fig,ax=plt.subplots(figsize=(9,4.5))
    # 繪製區塊平均絕對係數。
    ax.barh(blocks,magnitude,color=GREEN)
    # 反轉 Y 軸以維持區塊順序。
    ax.invert_yaxis()
    ax.set(xlabel="Mean absolute coefficient",title="M08 | Embedding block coefficients")
    # 保存語意區塊係數圖。
    save_plot(fig,"06_embedding_block_coefficients.png")

    # 預測官方開發集類別。
    pred=model.predict(Xdev)
    # 取得官方開發集各類別機率。
    prob=model.predict_proba(Xdev)
    # 建立含 ID 與預測標籤的表格。
    prediction = pd.DataFrame({"instance_id": dev.instance_id, "label": pred})
    # 載入官方提交模板。
    template = read_data("dev", "submission_template")
    # 確認提交模板與預測 ID 一致。
    if set(template.instance_id) != set(prediction.instance_id):
        raise ValueError("提交模板 ID 不一致")
    # 依模板順序合併預測並檢查一對一關係。
    prediction = template[["instance_id"]].merge(prediction, on="instance_id", validate="one_to_one")
    # 輸出提交 CSV。
    prediction.to_csv(OUT / "dev_submission.csv", index=False)
    # 讀取官方開發集參考資料。
    ref = read_data("dev", "reference")
    # 確認參考標籤與開發集標籤一致。
    if not np.array_equal(ref.set_index("instance_id").loc[dev.instance_id, "label"].to_numpy(),
                          dev.label.to_numpy()):
        raise ValueError("參考與 participant 標籤不一致")
    # 計算官方開發集的本地一致性指標。
    soft, hard, pairs = paired_metrics(ref, prediction)
    # 保存每組配對的詳細結果。
    pairs.to_csv(TABLE / "dev_consistency.csv", index=False)

    # 計算開發集分類分數。
    dev_score = scores(model, Xdev, dev.label.to_numpy())
    # 補充 Macro F1 及方向一致性指標。
    dev_score.update(macro_f1=float(f1_score(dev.label, pred, average="macro", zero_division=0)),
                     soft_cons=soft, hard_cons=hard, reversible_pairs=len(pairs))
    # 計算完整訓練集分類分數。
    train_score = scores(model, Xfull, yfull)
    # 取得完整訓練集預測。
    train_pred=model.predict(Xfull)
    # 計算訓練集配對一致性。
    st,ht,pt=paired_metrics(train_ref,pd.DataFrame({"instance_id":train.instance_id,"label":train_pred}))
    # 補充訓練集 Macro F1 及一致性指標。
    train_score.update(macro_f1=float(f1_score(yfull,train_pred,average="macro",zero_division=0)),
                       soft_cons=st,hard_cons=ht,reversible_pairs=len(pt))
    # 保存訓練集配對結果。
    pt.to_csv(TABLE/"train_consistency.csv",index=False)
    # 彙整模型資訊、套件版本及實驗分數。
    summary = {"model":"M08_SBERT_LogisticRegression","encoder":MODEL_ID,"revision":MODEL_REVISION,"embedding_dim":EMBED_DIM,"pair_feature_dim":5*EMBED_DIM,"encoding_device":device,"sentence_transformers_version":sentence_transformers.__version__,"torch_version":str(torch.__version__),"selected_trial": winner, "train": train_score, "official_dev": dev_score,
               "scoring_note": "SoftCons/HardCons: local implementation; not official scorer"}
    # 輸出 JSON 評估摘要。
    (OUT / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    # 輸出訓練與開發集比較表。
    pd.DataFrame({"train": train_score, "official_dev": dev_score}).to_csv(TABLE / "final_metrics.csv")
    # 建立各類別 precision、recall、F1 等報告。
    report = pd.DataFrame(classification_report(dev.label, pred, labels=LABELS,
                    output_dict=True, zero_division=0)).T
    # 保存分類報告。
    report.to_csv(TABLE / "classification_report.csv")
    # 複製文字、ID 與真實標籤供錯誤分析。
    detail = dev[["instance_id", "text1", "text2", "label"]].copy()
    # 加入預測標籤。
    detail["prediction"] = pred
    # 標記預測是否正確。
    detail["correct"] = detail.label == detail.prediction
    # 依模型類別順序加入各類別機率。
    for j, label in enumerate(model.classes_):
        detail[f"prob_{label}"] = prob[:, j]
    # 保存完整預測明細。
    detail.to_csv(TABLE / "dev_predictions.csv", index=False)
    # 另外保存錯誤分類樣本。
    detail.loc[~detail.correct].to_csv(TABLE / "dev_errors.csv", index=False)

    # 設定圖表用的簡短類別名稱。
    short = {"BACKWARD_ENTAILMENT":"Backward", "EQUIVALENCE":"Equivalence",
             "FORWARD_ENTAILMENT":"Forward", "NEGATIVE_OTHER":"Other"}
    # 計算混淆矩陣，列為真實類別、欄為預測類別。
    cm = confusion_matrix(dev.label, pred, labels=LABELS)
    # 保存混淆矩陣 CSV。
    pd.DataFrame(cm, index=LABELS, columns=LABELS).to_csv(TABLE / "confusion_matrix.csv")
    fig, ax = plt.subplots(figsize=(7, 6))
    # 使用自訂色階呈現分類數量。
    im = ax.imshow(cm, cmap=LinearSegmentedColormap.from_list("beige", [BG, GREEN, "#243E45"]))
    # 逐列逐欄標示矩陣數值。
    for i in range(4):
        for j in range(4):
            ax.text(j, i, str(cm[i,j]), ha="center", va="center",
                    color="white" if cm[i,j] > cm.max()*.55 else INK)
    # 設定預測類別軸標籤。
    ax.set_xticks(range(4), [short[x] for x in LABELS], rotation=20, ha="right")
    # 設定真實類別軸標籤。
    ax.set_yticks(range(4), [short[x] for x in LABELS])
    ax.set(xlabel="Predicted", ylabel="Gold", title="M08 | Official Development Confusion Matrix")
    # 加入色階圖例。
    fig.colorbar(im, ax=ax)
    # 保存混淆矩陣圖片。
    save_plot(fig, "04_confusion_matrix.png")

    # 指定最終圖表的五項評估指標。
    keys = ["accuracy", "weighted_f1", "macro_f1", "soft_cons", "hard_cons"]
    fig, ax = plt.subplots(figsize=(9, 5))
    # 取出開發集指標數值。
    vals = [dev_score[k] for k in keys]
    # 繪製各指標長條。
    bars = ax.bar(["Accuracy", "Weighted F1", "Macro F1", "SoftCons", "HardCons"],
                  vals, color=[BLUE,GREEN,BROWN,BLUE,GREEN])
    # 以百分比標示長條數值。
    ax.bar_label(bars, labels=[f"{v:.2%}" for v in vals], padding=4)
    ax.set(ylim=(0,1.14), ylabel="Score", title="M08 | Final Development Metrics")
    # 保存最終評估圖。
    save_plot(fig, "05_final_metrics.png")
    # 在終端機顯示 JSON 摘要。
    print(json.dumps(summary, indent=2))
    # 顯示輸出資料夾位置。
    print("Saved:", OUT)


# 載入已訓練模型，對新資料產生預測。
def predict(input_path,output_path,device="auto",batch_size=64):
    # 讀取測試資料 CSV。
    df=pd.read_csv(input_path,dtype=str,keep_default_na=False)
    # 檢查必要欄位及 ID 唯一性。
    if not {"instance_id",*TEXT}.issubset(df.columns) or df.instance_id.duplicated().any():
        raise ValueError("測試資料需要唯一 instance_id，以及 text1、text2")
    # 載入已儲存的分類器組合。
    bundle=joblib.load(MODELS/"m08_sbert_lr.joblib")
    # 確認分類器與目前編碼器及融合版本相容。
    if (bundle["model_id"],bundle["revision"],bundle["feature_version"])!=(MODEL_ID,MODEL_REVISION,FEATURE_VERSION):
        raise ValueError("分類器與目前 encoder 或 feature version 不相符")
    # 不使用資料集快取，直接編碼測試文字。
    u,v=encode_pairs(df,"test",batch_size,choose_device(device),{},use_cache=False)
    # 融合測試語意向量。
    X=fuse(u,v)
    # 建立預測輸出資料夾。
    output_path.parent.mkdir(parents=True,exist_ok=True)
    # 輸出樣本 ID 與分類結果。
    pd.DataFrame({"instance_id":df.instance_id,
                  "label":bundle["classifier"].predict(X)}).to_csv(output_path,index=False)


# 僅在直接執行本腳本時處理命令列參數。
if __name__ == "__main__":
    # 建立命令列解析器。
    parser = argparse.ArgumentParser()
    # 指定欲預測的輸入 CSV。
    parser.add_argument("--predict", type=Path)
    # 指定預測輸出路徑。
    parser.add_argument("--output", type=Path, default=OUT / "test_submission.csv")
    # 指定編碼裝置，預設自動選擇。
    parser.add_argument("--device",default="auto",help="auto, cpu, cuda, cuda:0")
    # 指定句子編碼的批次大小。
    parser.add_argument("--batch-size",type=int,default=64)
    # 提供停用向量快取的選項。
    parser.add_argument("--no-cache",action="store_true",help="不讀取或寫入資料集 embedding cache")
    # 解析使用者輸入。
    args = parser.parse_args()
    # 批次大小必須為正整數。
    if args.batch_size<1:
        parser.error("--batch-size must be positive")
    # 提供預測路徑時進入預測模式。
    if args.predict:
        predict(args.predict,args.output,args.device,args.batch_size)
    else:
        # 未提供預測路徑時執行完整訓練。
        main(args.device,args.batch_size,args.no_cache)
