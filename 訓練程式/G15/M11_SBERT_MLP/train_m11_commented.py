"""M11 – Sentence-BERT + MLP（DiCo-NLI Track 1 English）"""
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

# 匯入 Matplotlib 繪圖套件。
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
# 匯入 PyTorch 神經網路模組，用於建立 MLP。
from torch import nn
# 使用分層且分組的資料切分工具。
from sklearn.model_selection import StratifiedGroupKFold
# 匯入分類正確率、F1、分類報告、混淆矩陣及對數損失指標。
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix, log_loss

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

# 與 M08/M09 固定相同的 encoder、revision 與 1920 維特徵融合。
# 指定與 M08、M09 相同的英文句子編碼器。
MODEL_ID="sentence-transformers/all-MiniLM-L6-v2"
# 固定模型的版本識別碼，以維持實驗可重現性。
MODEL_REVISION="c9745ed1d9f207416be6d2e6f8de32d1f16199bf"
# 每個句子向量有 384 個維度。
EMBED_DIM=384
# 記錄五區塊語意特徵融合的版本。
FEATURE_VERSION="sbert-u-v-diff-abs-product-v1"
# 設定語意向量快取資料夾。
CACHE=OUT/"cache"
# 3 種隱藏層配置 × 2 學習率 × 2 dropout = 12 組。
# 定義 MLP 超參數搜尋空間。
GRID = {
    # 比較三種隱藏層寬度與深度配置。
    "hidden_layers": [(128,), (256,128), (512,256)],
    # 比較 AdamW 的初始學習率。
    "learning_rate": [0.0003, 0.001],
    # 比較兩種 Dropout 機率。
    "dropout": [0.1, 0.3],
}
# 定義第一組探查參數，包含雙隱藏層配置。
BASE=dict(hidden_layers=(256,128),learning_rate=0.001,dropout=0.3)
# 每組搜尋預設完整訓練 80 個 epoch。
MAX_EPOCHS = 80
# 設定 PyTorch CPU 運算執行緒數量。
THREADS = 4
# 分類器訓練時每個 mini-batch 最多包含 64 筆樣本。
TRAIN_BATCH_SIZE = 64
# 設定 AdamW 的權重衰減係數。
WEIGHT_DECAY = 0.0001
# 將標籤清單轉為陣列，方便依索引還原文字標籤。
LABEL_ARRAY = np.array(LABELS)
# 建立文字標籤到整數類別 ID 的對照表。
LABEL_TO_ID = {name:i for i,name in enumerate(LABELS)}
# 統一圖表外觀。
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
    # M11 自己的 cache 優先，其次復用同層 M08、M09、M10 的相同 encoder cache。
    # 必須雜湊、維度、dtype、數值皆一致才採用；不依賴檔名假定內容。
    # 尋找同層 M08 的快取路徑。
    m08_cache=ROOT.parent/"M08_SBERT_LogisticRegression"/"outputs"/"cache"/path.name
    # 尋找同層 M10 的快取路徑。
    m10_cache=ROOT.parent/"M10_SBERT_XGBoost"/"outputs"/"cache"/path.name
    # 尋找同層 M09 的快取路徑。
    m09_cache=ROOT.parent/"M09_SBERT_LinearSVM"/"outputs"/"cache"/path.name
    # 僅在允許快取時嘗試載入。
    if use_cache:
        # 依序嘗試本模型、M08、M09、M10 的快取。
        for candidate in [path,m08_cache,m09_cache,m10_cache]:
            # 跳過不存在的候選檔案。
            if not candidate.exists():
                continue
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
                    # 將通過驗證的其他實驗快取複製到 M10。
                    shutil.copy2(candidate,path)
                    print(f"Reused sibling {split} embedding cache: {candidate}",flush=True)
                else:
                    # 顯示已載入 M11 本身的快取。
                    print(f"Loaded M11 {split} embedding cache: {path}",flush=True)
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
    # 僅在允許快取時嘗試載入。
    if use_cache:
        # 使用壓縮 NPZ 保存向量與版本資訊。
        np.savez_compressed(path,u=u,v=v,signature=np.array(signature),
                            model_id=np.array(MODEL_ID),revision=np.array(MODEL_REVISION),
                            normalize=np.array("l2"),device=np.array(device),
                            sentence_transformers_version=np.array(sentence_transformers.__version__),
                            torch_version=np.array(str(torch.__version__)))
    return u,v


# 將前提與假設融合成分類器輸入。
def fuse(u,v):
    # 固定 5 個語意向量區塊，保留順序與正負方向差。
    # u*v 是逐元素乘法；絕對差與乘積交換時不變，
    # 原始 u/v 及有號差 u-v 在交換後會變換。
    # 檢查兩個矩陣是否有一致且正確的維度。
    if u.shape!=v.shape or u.ndim!=2 or u.shape[1]!=EMBED_DIM:
        raise ValueError("embedding shape mismatch")
    # 拼接五個 384 維區塊成 1920 維特徵，並轉成 float32。
    return np.concatenate([u,v,u-v,np.abs(u-v),u*v],axis=1).astype(np.float32,copy=False)


# 將文字類別轉換為 XGBoost 使用的整數 ID。
def encode(y):
    return np.array([LABEL_TO_ID[x] for x in y], dtype=np.int32)


# 定義繼承 PyTorch Module 的多層感知器。
class MLP(nn.Module):
    """固定 1920 維輸入，隱藏層 ReLU + Dropout，4 類 logits 輸出。"""
    # 根據超參數建立網路結構。
    def __init__(self, cfg):
        # 初始化父類別，以便正確註冊神經網路模組。
        super().__init__()
        # 建立儲存各層模組的清單。
        layers=[]
        # 第一層的輸入維度為五倍句子向量維度。
        in_dim=5*EMBED_DIM
        # 依序走訪設定中的各隱藏層寬度。
        for width in cfg["hidden_layers"]:
            # 每個隱藏層依序加入全連接層、ReLU 與 Dropout。
            layers.extend([nn.Linear(in_dim,width),nn.ReLU(),nn.Dropout(cfg["dropout"])])
            # 將當前層輸出寬度設為下一層的輸入維度。
            in_dim=width
        # 加入四分類輸出層，輸出未正規化的 logits。
        layers.append(nn.Linear(in_dim,len(LABELS)))
        # 將所有層組成依序執行的神經網路。
        self.network=nn.Sequential(*layers)

    # 定義前向傳播方法。
    def forward(self,x):
        # 將輸入依序通過各層並回傳 logits。
        return self.network(x)


# 初始化分類器和最佳化器。
def initialize(cfg,device):
    # 固定 PyTorch 的亂數種子。
    torch.manual_seed(SEED)
    # 若指定 CUDA 裝置，另外設定 GPU 亂數種子。
    if device.startswith("cuda"):
        # 設定所有 CUDA 裝置的亂數種子。
        torch.cuda.manual_seed_all(SEED)
    # 建立 MLP 並搬移至指定運算裝置。
    model=MLP(cfg).to(device)
    # 使用 AdamW 更新 MLP 參數，套用指定學習率與權重衰減。
    optimizer=torch.optim.AdamW(model.parameters(),lr=cfg["learning_rate"],
                                weight_decay=WEIGHT_DECAY)
    # 回傳模型與最佳化器。
    return model,optimizer


# 將特徵及類別標籤轉為 PyTorch 張量。
def tensors(X,y,device):
    # 特徵採 float32，類別索引採 long，並放在指定裝置。
    return (torch.as_tensor(X,dtype=torch.float32,device=device),
            torch.as_tensor(encode(y),dtype=torch.long,device=device))


# 定義一次完整訓練 epoch 的流程。
def train_epoch(model,optimizer,X,y,rng):
    # 切換到訓練模式，使 Dropout 生效。
    model.train()  # Dropout 開啟
    # 每個 trial 使用相同 seed 的獨立 shuffle 序列。
    # 隨機排列樣本索引，再切割成 mini-batch。
    for indices in torch.randperm(len(y),generator=rng).split(TRAIN_BATCH_SIZE):
        # 將索引移至與特徵相同的裝置。
        idx=indices.to(X.device)
        # 清除前一批次的梯度，避免非預期的梯度累積。
        optimizer.zero_grad(set_to_none=True)
        # 前向傳播取得 logits，計算多分類交叉熵。
        loss=nn.functional.cross_entropy(model(X[idx]),y[idx])
        # 檢查損失是否為有限數值。
        if not torch.isfinite(loss):
            # 若出現 NaN 或 Inf，停止訓練並回報錯誤。
            raise RuntimeError("MLP training loss became non-finite")
        # 反向傳播計算參數梯度。
        loss.backward()
        # 由 AdamW 根據梯度更新參數。
        optimizer.step()


# 使用推論模式，避免建立梯度計算圖。
@torch.inference_mode()
# 定義機率預測函式。
def probabilities(model,X,device):
    # 切換為評估模式，關閉 Dropout。
    model.eval()  # 關閉 Dropout，確保評估一致
    # 若輸入尚非 PyTorch 張量，先進行轉換。
    if not isinstance(X,torch.Tensor):
        # 將輸入轉為指定裝置上的 float32 張量。
        X=torch.as_tensor(X,dtype=torch.float32,device=device)
    # 每批最多 512 筆，將 logits 經 Softmax 轉為機率後移至 CPU 並合併。
    prob=torch.cat([model(batch).softmax(dim=1).cpu()
                    for batch in X.split(512)]).numpy().astype(np.float64)
    # 再次正規化每列機率，使其總和為 1。
    return prob/prob.sum(axis=1,keepdims=True)


# 將每筆樣本最大機率所在欄位轉回原始文字類別。
def decode(prob):
    return LABEL_ARRAY[np.argmax(prob, axis=1)]


# 定義以 epoch 為單位的過擬合警訊判斷。
def detect_overfit(history, delta=0.01, consecutive=5):
    # 連續 5 個 epoch 的驗證 loss 超過先前最低值 + delta，
    # 同時訓練 loss 比該最低點的訓練 loss 更低，記錄第一個 epoch 警訊。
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
                # 回傳連續警訊首次出現的 epoch。
                return row["epoch"]-consecutive+1
        else:
            # 條件不連續成立時重新計數。
            streak=0
    return None


# 統一計算分類結果與預測機率的評估指標。
def metrics(y, pred, prob):
    # 回傳人工特徵字典，以下各鍵對應一個數值欄位。
    return {
        # 計算正確分類樣本比例。
        "accuracy": float(accuracy_score(y, pred)),
        # 依各類別樣本數加權平均 F1。
        "weighted_f1": float(f1_score(y, pred, average="weighted", zero_division=0)),
        # 計算各類別等權重的平均 F1。
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        # 依真實類別的預測機率計算多類別對數損失。
        "log_loss": float(log_loss(y, prob, labels=LABELS)),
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
        seen.add(key)
        # 取得兩個方向的預測標籤。
        a, b = p[i], p[j]
        # 保存配對資訊、預測與一致性結果；soft 檢查預測方向對應，hard 要求兩側均正確。
        rows.append({"instance_id":i, "reverse_pair_id":j,
                     "gold":row.label, "prediction":a, "reverse_prediction":b,
                     # SoftCons：兩個預測符合可逆標籤對應。
                     "soft":int(a in REV and REV[a] == b),
                     # HardCons：兩個方向的預測皆符合真實標籤。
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
    plt.close(fig)


# 繪製每輪訓練、驗證及方向一致性歷史。
def plot_history(history, checkpoints, best_epoch, warning_epoch, prefix, title):
    # 將每輪損失與檢查點紀錄轉為表格。
    h=pd.DataFrame(history)
    c=pd.DataFrame(checkpoints)
    # 損失使用每輪紀錄，F1 及正確率使用檢查點紀錄。
    for metric, label, data in [("log_loss","Multiclass Log Loss",h),
                                ("weighted_f1","Weighted F1",c),
                                ("accuracy","Accuracy",c)]:
        # 建立排名圖。
        fig,ax=plt.subplots(figsize=(9,5))
        # 繪製訓練集的指標曲線。
        ax.plot(data["epoch"],data[f"train_{metric}"],color=BLUE,lw=2,label="Train")
        # 繪製內部驗證集的指標曲線。
        ax.plot(data["epoch"],data[f"val_{metric}"],color=BROWN,lw=2,label="Internal validation")
        # 用虛線標示依選模規則挑出的最佳 epoch。
        ax.axvline(best_epoch,color=GREEN,linestyle="--",label=f"Selected F1 epoch={best_epoch}")
        # 若偵測到過擬合警訊，標示相關區間。
        if warning_epoch is not None:
            # 以半透明區域標示警訊開始至訓練結束。
            ax.axvspan(warning_epoch,h["epoch"].max(),color=BROWN,alpha=.10,
                       label=f"Overfit warning={warning_epoch}")
        # 設定橫軸為 epoch 並加入指標名稱。
        ax.set(xlabel="Epoch",ylabel=label,title=f"{title} | {label}")
        # 分類分數限制在適合 0 至 1 的顯示範圍。
        if metric!="log_loss":
            ax.set_ylim(0,1.05)
        # 加上淡色格線。
        ax.grid(alpha=.2)
        # 顯示圖例。
        ax.legend(facecolor=BG)
        save_fig(fig,f"{prefix}_{metric}.png")
    # 建立方向一致性曲線圖。
    fig,ax=plt.subplots(figsize=(9,5))
    # 繪製驗證集 SoftCons。
    ax.plot(c["epoch"],c.val_soft_cons,color=BLUE,label="Validation SoftCons")
    # 繪製驗證集 HardCons。
    ax.plot(c["epoch"],c.val_hard_cons,color=BROWN,label="Validation HardCons")
    # 標示選定的最佳 epoch。
    ax.axvline(best_epoch,color=GREEN,linestyle="--",label=f"Selected epoch={best_epoch}")
    # 設定一致性圖的標題及座標軸範圍。
    ax.set(xlabel="Epoch",ylabel="Consistency",title=title+" | Directional Consistency",ylim=(0,1.05))
    ax.grid(alpha=.2)
    ax.legend(facecolor=BG)
    # 儲存方向一致性圖。
    save_fig(fig,f"{prefix}_consistency.png")
    # 另外繪製訓練與驗證 Weighted F1 的差距。
    fig,ax=plt.subplots(figsize=(9,4.5))
    # 計算並繪製訓練與驗證 Weighted F1 的差距。
    ax.plot(c["epoch"],c.train_weighted_f1-c.val_weighted_f1,color=BROWN)
    # 標記最佳 epoch。
    ax.axvline(best_epoch,color=GREEN,linestyle="--")
    # 設定泛化差距圖的座標軸及標題。
    ax.set(xlabel="Epoch",ylabel="Train F1 − Validation F1",
           title=title+" | Generalization Gap")
    # 加上淡色格線。
    ax.grid(alpha=.2)
    save_fig(fig,f"{prefix}_gap.png")


# 主訓練流程，接受 epoch、執行緒、裝置、編碼批次大小與快取選項。
def train(epochs=MAX_EPOCHS,threads=THREADS,device="auto",batch_size=64,no_cache=False):
    # 設定 PyTorch CPU 運算執行緒數量。
    torch.set_num_threads(threads)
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
        # 確認文字、群組 ID 與標籤欄位存在。
        if not set(TEXT+["pair_id","label"]).issubset(df.columns):
            raise ValueError("缺少必要欄位")
        # 確認標籤合法且群組 ID 不為空。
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

    # Encoder 已凍結，只處理官方 train 並依原有分組索引切分。
    # official dev 不參與參數搜尋。
    # 取得完整官方訓練集的固定語意向量，可使用已驗證快取。
    u,v=encode_pairs(tr_full,"train",batch_size,device,encoder_holder,use_cache=not no_cache)
    # 將兩組向量融合成 1920 維特徵。
    Xfull=fuse(u,v)
    # 依照分組切分索引取得內部訓練與驗證特徵。
    Xtr,Xval=Xfull[ti],Xfull[vi]
    # 顯示向量與融合特徵維度。
    print(f"Embedding dim={EMBED_DIM}, pair feature dim={Xfull.shape[1]}",flush=True)
    results=[]

    # 每輪都評估，完整跑完上限以觀察過擬合。
    # 將內部訓練資料轉為指定裝置上的張量。
    Xt,yt=tensors(Xtr,tr.label,device)
    # 將內部驗證資料轉為指定裝置上的張量。
    Xv,yv=tensors(Xval,val.label,device)
    # 建立所有試驗的完整歷史與檢查點清單。
    all_histories,all_checkpoints=[],[]
    # 定義單組超參數的訓練及評估流程。
    def evaluate_config(cfg,trial):
        # 記錄訓練起始時間。
        start=time.perf_counter()
        # 重新初始化 MLP 及 AdamW。
        model,optimizer=initialize(cfg,device)
        # 建立固定亂數種子的獨立 CPU 洗牌產生器。
        rng=torch.Generator().manual_seed(SEED)
        # 建立該組試驗的逐輪紀錄清單。
        history=[]
        # 顯示當前試驗編號與參數。
        print(f"Trial {trial:02d}: {cfg}",flush=True)
        # 依指定 epoch 數完整訓練，不因警訊而提前停止。
        for epoch in range(1,epochs+1):
            # 執行一個 epoch 的 mini-batch 訓練。
            train_epoch(model,optimizer,Xt,yt,rng)
            # 計算訓練集預測機率。
            tr_prob=probabilities(model,Xt,device)
            # 計算內部驗證集預測機率。
            val_prob=probabilities(model,Xv,device)
            # 將兩組機率轉成預測類別。
            tp,vp=decode(tr_prob),decode(val_prob)
            # 分別計算訓練及驗證分類指標。
            a,b=metrics(tr.label,tp,tr_prob),metrics(val.label,vp,val_prob)
            # 計算內部驗證集的本地方向一致性。
            con,_=directional(train_ref,val.instance_id,vp)
            # 將每個 epoch 的分類與方向一致性指標加入歷史。
            history.append(dict(epoch=epoch,**{f"train_{k}":v for k,v in a.items()},
                                **{f"val_{k}":v for k,v in b.items()},
                                **{f"val_{k}":v for k,v in con.items()}))
            # 第一輪、每十輪及最後一輪輸出進度。
            if epoch==1 or epoch%10==0 or epoch==epochs:
                # 顯示訓練損失、驗證損失及驗證 F1。
                print(f"  Epoch {epoch:03d}/{epochs} Train loss={a['log_loss']:.4f} "
                      f"Val loss={b['log_loss']:.4f} Val F1={b['weighted_f1']:.4f}",flush=True)
        # 選擇最佳 epoch：依序優先較高 Weighted F1、HardCons、SoftCons、較低 Log Loss 與較早 epoch。
        best=max(history,key=lambda r:(r["val_weighted_f1"],r["val_hard_cons"],
                 r["val_soft_cons"],-r["val_log_loss"],-r["epoch"]))
        # 建立本組試驗的摘要，包含選定 epoch 及訓練總輪數。
        row=dict(trial=trial,**cfg,epochs_run=epochs,best_epoch=best["epoch"],
                 min_val_loss_epoch=min(history,key=lambda r:r["val_log_loss"])["epoch"],
                 overfit_warning_epoch=detect_overfit(history),
                 fit_eval_seconds=time.perf_counter()-start,
                 **{k:v for k,v in best.items() if k!="epoch"})
        # 計算訓練與驗證的 Weighted F1 差距。
        row["f1_gap"]=row["train_weighted_f1"]-row["val_weighted_f1"]
        # 回傳摘要與歷史；此版本每輪均評估，因此歷史同時作為檢查點。
        return row,history,history

    # 初始觀察組包含於 12 組網格，不重複訓練。
    # 取得超參數名稱並固定其順序。
    keys=list(GRID)
    # 定義用於去除重複設定的鍵值。
    def key(cfg):
        return tuple(cfg[k] for k in keys)
    # 產生所有超參數組合的笛卡兒積。
    grid=[dict(zip(keys,values)) for values in product(*(GRID[k] for k in keys))]
    # 建立執行順序清單及已出現設定集合。
    ordered,seen=[],set()
    # 先放基準組，再加入網格中的其他組合。
    for cfg in [BASE]+grid:
        # 只加入尚未出現的設定。
        if key(cfg) not in seen:
            # 標記設定已加入。
            seen.add(key(cfg))
            # 將設定加入實驗順序。
            ordered.append(cfg)
    # 顯示不重複的參數組合數與每組訓練 epoch 數。
    print(f"Unique configurations: {len(ordered)}, epochs each: {epochs}")
    # 逐組訓練及評估。
    for i,cfg in enumerate(ordered,start=1):
        # 取得本組評估摘要、每輪歷史及檢查點。
        row,history,checkpoints=evaluate_config(cfg,i)
        # 加入搜尋結果。
        results.append(row)
        # 加上試驗編號後保存每輪歷史。
        all_histories.extend(dict(trial=i,**r) for r in history)
        # 加上試驗編號後保存檢查點資料。
        all_checkpoints.extend(dict(trial=i,**r) for r in checkpoints)
        # 每組完成立即保存，中斷時仍能讀取既有紀錄。
        # 輸出截至目前的所有試驗摘要。
        pd.DataFrame(results).to_csv(TABLE/"search_results.csv",index=False)
        # 儲存各組完整 epoch 歷史。
        pd.DataFrame(all_histories).to_csv(TABLE/"all_epoch_history.csv",index=False)
        # 儲存每輪評估檢查點。
        pd.DataFrame(all_checkpoints).to_csv(TABLE/"epoch_checkpoints.csv",index=False)
        # 第一組為初始觀察模型，額外儲存其詳細紀錄與圖表。
        if i==1:
            pd.DataFrame(history).to_csv(TABLE/"probe_history.csv",index=False)
            pd.DataFrame(checkpoints).to_csv(TABLE/"probe_checkpoints.csv",index=False)
            # 輸出初始觀察組的 JSON 摘要。
            (OUT/"probe_summary.json").write_text(json.dumps(row,indent=2),encoding="utf-8")
            plot_history(history,checkpoints,row["best_epoch"],row["overfit_warning_epoch"],
                         "01_probe","M11 | Initial Model")

    # 將所有試驗摘要轉成資料表。
    df=pd.DataFrame(results)
    # 依驗證 F1、一致性、損失、最佳 epoch 及試驗編號排序。
    ranked=df.sort_values(["val_weighted_f1","val_hard_cons","val_soft_cons",
                           "val_log_loss","best_epoch","trial"],
                          ascending=[False,False,False,True,True,True])
    # 保存排序後的完整搜尋結果。
    ranked.to_csv(TABLE/"search_results_ranked.csv",index=False)
    # 取出排名第一的試驗編號。
    best_id=int(ranked.iloc[0].trial)
    # 從原始結果清單取得最佳試驗的完整紀錄。
    winner=next(row for row in results if row["trial"]==best_id)
    # 只擷取模型需要的超參數。
    cfg={k:winner[k] for k in keys}
    # 取出最佳組合的選定訓練 epoch 數。
    best_epoch=winner["best_epoch"]
    # 將最佳設定寫入 JSON。
    (OUT/"best_config.json").write_text(json.dumps(winner,indent=2),encoding="utf-8")
    # 篩選最佳試驗的完整歷史與檢查點並繪圖。
    plot_history([r for r in all_histories if r["trial"]==best_id],
                 [r for r in all_checkpoints if r["trial"]==best_id],
                 best_epoch,winner["overfit_warning_epoch"],"02_best_trial","M11 | Best Configuration")
    # 取得前十名結果並反轉順序，方便水平長條圖展示。
    top=ranked.head(10).iloc[::-1]
    # 建立排名圖。
    fig,ax=plt.subplots(figsize=(9,5))
    # 繪製前十名驗證 F1 的水平長條圖。
    bars=ax.barh([f"Trial {i}" for i in top.trial],top.val_weighted_f1,color=GREEN)
    # 在長條旁標註四位小數的分數。
    ax.bar_label(bars,fmt="%.4f",padding=4)
    # 設定橫軸範圍及圖表標題。
    ax.set(xlim=(0,1.12),xlabel="Internal validation Weighted F1",
           title="M11 | Top 10 Configurations")
    # 保存前十名圖表。
    save_fig(fig,"03_top10_parameters.png")

    # 新初始化 MLP，用最佳 epoch 完整重訓官方 train，再評估 dev。
    # 重新初始化最佳配置的 MLP 與 AdamW。
    model,optimizer=initialize(cfg,device)
    # 將完整官方訓練資料轉為張量。
    Xft,yft=tensors(Xfull,tr_full.label,device)
    # 重新建立固定種子的洗牌產生器。
    rng=torch.Generator().manual_seed(SEED)
    # 以選定的 epoch 數重新訓練完整官方訓練集。
    for epoch in range(1,best_epoch+1):
        # 執行完整訓練資料的一輪參數更新。
        train_epoch(model,optimizer,Xft,yft,rng)
    # 將模型參數自計算圖分離並移至 CPU，連同模型設定打包。
    bundle={"state_dict":{k:v.detach().cpu() for k,v in model.state_dict().items()},
            "labels":LABELS,"model_id":MODEL_ID,"revision":MODEL_REVISION,
            "feature_version":FEATURE_VERSION,"embedding_dim":EMBED_DIM,
            "normalize_embeddings":True,"config":cfg,"best_epoch":best_epoch}
    # 將模型權重與設定儲存為 PyTorch 檔案。
    torch.save(bundle,MODELS/"m11_sbert_mlp.pt")
    # 模型選定後才生成官方開發集語意向量。
    ud,vd=encode_pairs(dev,"dev",batch_size,device,encoder_holder,use_cache=not no_cache)
    # 建立官方開發集的融合特徵。
    Xdev=fuse(ud,vd)
    # 取得完整訓練集的預測機率。
    train_prob=probabilities(model,Xft,device)
    # 取得官方驗證集的預測機率。
    prob=probabilities(model,Xdev,device)
    tp,pred=decode(train_prob),decode(prob)

    # 核對開發集參考標籤。
    check_reference(dev,dev_ref)
    # 計算兩個集合的分類評估指標。
    a,b=metrics(tr_full.label,tp,train_prob),metrics(dev.label,pred,prob)
    # 分別評估兩個資料集的方向一致性。
    for df0,pr,ref,sco,name in [(tr_full,tp,train_ref,a,"train"),(dev,pred,dev_ref,b,"dev")]:
        # 取得一致性指標及逐對明細。
        d,detail=directional(ref,df0.instance_id,pr)
        # 將一致性指標加入分類結果。
        sco.update(d)
        # 保存每個集合的配對明細。
        detail.to_csv(TABLE/f"{name}_consistency.csv",index=False)
    summary={"model":"M11_SBERT_MLP","seed":SEED,
             "encoder":MODEL_ID,"revision":MODEL_REVISION,"embedding_dim":EMBED_DIM,
             "pair_feature_dim":5*EMBED_DIM,"requested_device":device,
             "sentence_transformers_version":sentence_transformers.__version__,"torch_version":str(torch.__version__),
             "best_config":winner,"train":a,"official_dev":b,
             # 註明一致性分數為本地實作，並非官方評分器。
             "score_note":"Local SoftCons/HardCons, not official scorer",
             "probability_note":"MLP softmax probabilities; calibration not guaranteed"}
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
    # 依類別順序加入各類別的預測機率欄位。
    for i,name in enumerate(LABELS):
        detail[f"prob_{name}"]=prob[:,i]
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
    # 建立混淆矩陣圖。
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
    ax.set(xlabel="Predicted",ylabel="Gold",title="M11 | Development Confusion Matrix")
    # 加入色階說明。
    fig.colorbar(im,ax=ax,shrink=.8)
    # 保存混淆矩陣圖。
    save_fig(fig,"04_confusion_matrix.png")

    # 選定最終比較的五種指標。
    ks=["accuracy","weighted_f1","macro_f1","soft_cons","hard_cons"]
    # 建立各指標的橫軸位置。
    x=np.arange(len(ks))
    # 建立最終指標比較圖。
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
    ax.set_title("M11 | Final Metrics",pad=34)
    # 將圖例置於圖表上方。
    ax.legend(loc="lower center",bbox_to_anchor=(.5,1.01),ncol=2,frameon=False)
    # 保存最終指標比較圖。
    save_fig(fig,"05_final_metrics.png")

    # 建立排名圖。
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
    # 設定縱軸顯示範圍。
    ax.set_ylim(0,1.14)
    ax.set_title("M11 | Per-Class Development Metrics",pad=34)
    # 將三項指標的圖例排列於上方。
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
    device=choose_device(device)
    # 安全載入支援 weights_only 的模型檔，先映射至 CPU。
    bundle=torch.load(MODELS/"m11_sbert_mlp.pt",map_location="cpu",weights_only=True)
    # 核對模型識別、版本、特徵融合版本及類別順序。
    if (bundle["model_id"],bundle["revision"],bundle["feature_version"])!=(MODEL_ID,MODEL_REVISION,FEATURE_VERSION) or bundle["labels"]!=LABELS:
        raise ValueError("分類器與目前 encoder、feature version 或 labels 不相符")
    # 根據儲存的超參數重建 MLP 並移至指定裝置。
    model=MLP(bundle["config"]).to(device)
    # 載入訓練完成的模型參數。
    model.load_state_dict(bundle["state_dict"])
    u,v=encode_pairs(df,"test",batch_size,device,{},use_cache=False)
    # 融合測試向量，計算機率並還原預測標籤。
    pred=decode(probabilities(model,fuse(u,v),device))
    # 建立預測輸出目錄。
    destination.parent.mkdir(parents=True,exist_ok=True)
    # 將樣本 ID 與預測標籤輸出至指定 CSV。
    pd.DataFrame({"instance_id":df.instance_id,"label":pred}).to_csv(destination,index=False)


# 直接執行本檔時才解析命令列並啟動流程。
if __name__=="__main__":
    # 建立命令列參數解析器。
    parser=argparse.ArgumentParser()
    # 指定測試資料路徑，提供此參數時進入預測模式。
    parser.add_argument("--predict",type=Path)
    # 指定預測結果輸出位置。
    parser.add_argument("--output",type=Path,default=OUT/"test_submission.csv")
    # 設定每組訓練的 epoch 數。
    parser.add_argument("--epochs",type=int,default=MAX_EPOCHS)
    # 提供命令列參數以調整 XGBoost 執行緒數。
    parser.add_argument("--threads",type=int,default=THREADS)
    # 設定編碼器與 MLP 的運算裝置。
    parser.add_argument("--device",default="auto",help="Encoder and MLP device: auto, cpu, cuda, cuda:0")
    # 設定句子向量編碼的批次大小。
    parser.add_argument("--batch-size",type=int,default=64)
    # 允許停用快取讀取、寫入及跨實驗復用。
    parser.add_argument("--no-cache",action="store_true",help="不讀寫或復用 embedding cache")
    # 解析使用者輸入的命令列參數。
    args=parser.parse_args()
    # 檢查批次大小是否為正整數。
    if args.batch_size<1:
        parser.error("--batch-size must be positive")
    # 確認 epoch 數及執行緒數均為正值。
    if args.epochs<1 or args.threads<1:
        parser.error("--epochs and --threads must be positive")
    # 根據是否提供預測路徑決定執行模式。
    if args.predict:
        # 執行已訓練模型的預測流程。
        predict(args.predict,args.output,args.device,args.batch_size)
    else:
        # 未指定預測模式時執行訓練流程。
        train(args.epochs,args.threads,args.device,args.batch_size,args.no_cache)
