"""M18 – DeBERTa-v3-NLI + Bidirectional NLI + Consistency Loss（DiCo-NLI Track 1 English）"""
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
# 匯入 Python 亂數模組，用於固定訓練的亂數種子。
import random
# 匯入數學函式，供 warmup 步數向上取整使用。
import math
# 匯入垃圾回收模組，供每組實驗結束後清理資源。
import gc
# 提供張量運算及 GPU 推論功能。
import torch
# 匯入 Transformers 套件，以便記錄套件版本。
import transformers
# 匯入分詞器、序列分類模型、動態補齊工具與學習率排程器。
from transformers import AutoTokenizer, AutoModelForSequenceClassification, DataCollatorWithPadding, get_linear_schedule_with_warmup
# 匯入批次資料載入器。
from torch.utils.data import DataLoader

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

# 已在 MultiNLI / FEVER-NLI / ANLI 微調的 DeBERTa-v3-base，固定 revision 並完整遷移微調。
# 指定已接受其他 NLI 任務訓練的 DeBERTa-v3 來源模型。
MODEL_ID="MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
# 固定來源 NLI checkpoint 的版本識別碼。
MODEL_REVISION="6f5cf0a2b59cabb106aca4c287eed12e357e90eb"
# 設定學習率、批次大小及一致性損失權重的搜尋範圍，預設共 18 組。
GRID={"learning_rate":[2e-5,3e-5,5e-5],"batch_size":[8,16],"consistency_weight":[0.1,0.5,1.0]}
# 指定初始探查組，一致性損失權重為 0.5。
BASE=dict(learning_rate=2e-5,batch_size=16,consistency_weight=0.5)
# 設定三種反向融合權重，同一訓練配置共用模型，不因融合權重重新訓練。
REVERSE_WEIGHTS=(0.5,0.25,0.1)
# 預設每組微調八個 epoch。
MAX_EPOCHS=8
# 設定兩段文字共同編碼後的最大 token 長度。
MAX_LENGTH=128
# 設定 PyTorch CPU 運算執行緒數。
THREADS=4
# 設定 AdamW 權重衰減係數。
WEIGHT_DECAY=0.01
# 前 10% 更新步數用於學習率暖身，實際步數向上取整。
WARMUP_RATIO=0.1
# 設定梯度整體範數裁剪上限。
GRAD_CLIP=1.0
# 指定 M18 微調模型及 tokenizer 的儲存目錄。
MODEL_DIR=MODELS/"m18_deberta_nli_bidirectional_consistency"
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


# 固定各亂數來源的種子，以提高實驗可重現性。
def set_seed():
    # 固定 Python 亂數種子。
    random.seed(SEED)
    # 固定 NumPy 亂數種子。
    np.random.seed(SEED)
    # 固定 PyTorch 亂數種子。
    torch.manual_seed(SEED)
    # 檢查是否有可用 CUDA 裝置。
    if torch.cuda.is_available():
        # 固定所有 CUDA 裝置的亂數種子。
        torch.cuda.manual_seed_all(SEED)


# 將每筆前提與假設共同轉為 DeBERTa-v3 輸入。
def tokenize_pairs(df,tokenizer,max_length,labeled=True):
    # DeBERTa-v3 共同編碼兩段文字：[CLS] text1 [SEP] text2 [SEP]。
    # 不使用 pair_id、instance_id 或 reference 作為模型輸入。
    # 保留原始順序；padding 延後至每個 batch，以降低計算成本。
    # 一次傳入兩個文字欄位，保留文字對的順序。
    encoded=tokenizer(df.text1.tolist(),df.text2.tolist(),
                      # 優先截斷較長的序列，並暫不補齊至固定長度。
                      truncation="longest_first",max_length=max_length,padding=False,
                      # 不回傳 token type IDs，維持此模型的原始輸入設定。
                      return_token_type_ids=False)
    # 將欄位式編碼結果轉為逐筆樣本字典。
    items=[{key:values[i] for key,values in encoded.items()} for i in range(len(df))]
    # 只有有標籤的資料才加入訓練標籤。
    if labeled:
        # 逐筆對應樣本與原始文字標籤。
        for item,label in zip(items,df.label):
            # 將文字類別轉為整數類別 ID。
            item["labels"]=LABEL_TO_ID[label]
    # 回傳可交給 DataLoader 的樣本清單。
    return items


# 建立批次載入器，控制洗牌與動態 padding。
def loader(items,tokenizer,batch_size,shuffle=False):
    # 建立固定種子的 PyTorch 亂數產生器。
    rng=torch.Generator().manual_seed(SEED)
    # 依指定批次大小與洗牌設定建立資料載入器。
    return DataLoader(items,batch_size=batch_size,shuffle=shuffle,
                      # 每個批次動態補齊至該批次最長序列，輸出 PyTorch 張量。
                      collate_fn=DataCollatorWithPadding(tokenizer=tokenizer,return_tensors="pt"),
                      # 使用主程序載入資料，並指定亂數產生器。
                      num_workers=0,generator=rng)


# 定義來源三分類模型轉換為 DiCo 四分類模型的函式。
def replace_nli_head(model):
    # 來源 checkpoint 的 3 類標籤與 DiCo 的 4 類並不相同。
    # 保留 encoder 與已訓練 pooler，只替換最終 classifier 線性層。
    # 確認來源模型設定及實際分類層皆為三類輸出。
    if model.config.num_labels!=3 or model.classifier.out_features!=3:
        # 若來源分類層不符預期，立即停止。
        raise ValueError("Expected a three-class NLI checkpoint")
    # 定義來源 NLI 的三種預期標籤。
    expected={"entailment","neutral","contradiction"}
    # 將來源標籤轉小寫後比較集合，不依賴標籤排列順序。
    if {str(v).lower() for v in model.config.id2label.values()}!=expected:
        # 來源標籤不符合預期時回報錯誤。
        raise ValueError("Unexpected source NLI labels")
    # 保留原分類層的參考，以取得輸入維度及權重屬性。
    old=model.classifier
    # 建立新的四分類全連接層，沿用舊層輸入維度。
    new=torch.nn.Linear(old.in_features,len(LABELS),
                        # 新分類層沿用原權重所在裝置與資料型別。
                        device=old.weight.device,dtype=old.weight.dtype)
    # 依模型設定的初始化標準差，以常態分布初始化新權重。
    torch.nn.init.normal_(new.weight,mean=0.0,std=model.config.initializer_range)
    # 將新分類層偏差初始化為零。
    torch.nn.init.zeros_(new.bias)
    # 只替換最終分類線性層，保留原 encoder 與 pooler。
    model.classifier=new
    # 更新模型本身的類別數。
    model.num_labels=len(LABELS)
    # 同步更新模型設定中的類別數。
    model.config.num_labels=len(LABELS)
    # 建立整數 ID 到 DiCo 文字標籤的映射。
    model.config.id2label={i:label for i,label in enumerate(LABELS)}
    # 建立 DiCo 文字標籤到整數 ID 的反向映射。
    model.config.label2id=dict(LABEL_TO_ID)
    # 清除原任務類型設定，讓模型依新標籤推斷分類問題類型。
    model.config.problem_type=None
    # 回傳完成分類層替換的模型。
    return model


# 重新載入來源 NLI 模型，並建立最佳化器及學習率排程器。
def initialize(cfg,device,steps_per_epoch,horizon):
    # 每個 trial / 最後重訓皆重新載入相同 NLI checkpoint。
    # 不強行映射 3→4 類，不使用 ignore_mismatched_sizes 跳過其他權重。
    # 在載入來源模型之前固定亂數種子。
    set_seed()
    # 載入原始三分類 NLI checkpoint，不在載入時強制改變分類數。
    model=AutoModelForSequenceClassification.from_pretrained(
        # 指定來源模型名稱與固定版本。
        MODEL_ID,revision=MODEL_REVISION,
        # 禁止遠端自訂程式碼，使用 safetensors 權重並轉成 float32。
        trust_remote_code=False,use_safetensors=True).float()
    # 固定新 head 的初始化種子，並保留原始 NLI encoder/pooler。
    # 再次固定亂數種子，使新分類層的初始化可重現。
    set_seed()
    # 替換成四分類輸出層，並將模型移至指定運算裝置。
    model=replace_nli_head(model).to(device)
    # LayerNorm 與 bias 不衰減；其他參數使用 AdamW weight decay。
    # 分別收集需要與不需要權重衰減的參數。
    decay,no_decay=[],[]
    # 遍歷模型的具名參數。
    for name,param in model.named_parameters():
        # 僅處理允許梯度更新的參數。
        if param.requires_grad:
            # 將 bias 與 LayerNorm 參數歸入不衰減組，其餘歸入衰減組。
            (no_decay if name.endswith(".bias") or "LayerNorm." in name else decay).append(param)
    # 建立 AdamW 最佳化器，為不同參數組指定衰減設定。
    optimizer=torch.optim.AdamW(
        [{"params":decay,"weight_decay":WEIGHT_DECAY},
         {"params":no_decay,"weight_decay":0.0}],lr=cfg["learning_rate"])
    # 以排程規劃的 epoch 數乘每輪批次數，計算總更新步數。
    steps=horizon*steps_per_epoch
    # 建立先線性暖身、再線性降低學習率的排程器。
    scheduler=get_linear_schedule_with_warmup(optimizer,
                   num_warmup_steps=math.ceil(steps*WARMUP_RATIO),num_training_steps=steps)
    # 回傳模型、最佳化器及學習率排程器。
    return model,optimizer,scheduler


# 建立交換文字順序的資料，不依賴反向配對 ID。
def reversed_texts(df):
    # 不依賴 reference 資料。直接交換原始文字，反向輸入無新增監督標籤。
    # 將 text2 與 text1 互換，維持每筆資料的原始列順序。
    return pd.DataFrame({"text1":df.text2.to_numpy(),"text2":df.text1.to_numpy()})


# 建立正反向成對的訓練載入器，只對可逆標籤樣本產生反向批次。
def paired_loader(items,swapped,tokenizer,batch_size):
    """原始資料仍依 batch_size shuffle；只對已標註可逆的訓練列建立 reverse batch。"""
    # 確認正向與反向資料筆數一致。
    if len(items)!=len(swapped):
        # 筆數不符時停止，避免配對錯誤。
        raise ValueError("Paired inputs length mismatch")
    # 建立批次動態補齊工具，將資料轉為 PyTorch 張量。
    padding=DataCollatorWithPadding(tokenizer=tokenizer,return_tensors="pt")
    # 取得三種可逆類別的整數標籤集合。
    eligible={LABEL_TO_ID[c] for c in REV}
    # 定義每批資料的自訂整理函式。
    def collate(rows):
        # 取出所有原始順序的訓練樣本。
        original=[a for a,b in rows]
        # 找出真實標籤屬於可逆類別的列索引。
        indices=[i for i,(a,b) in enumerate(rows) if a["labels"] in eligible]
        # 只取出這些列的交換順序輸入，不替反向資料指定監督標籤。
        reverse=[rows[i][1] for i in indices]
        # 分別補齊正反向批次；沒有可逆樣本時反向批次為 None，並回傳對應索引。
        return padding(original),padding(reverse) if reverse else None,indices
    # 將正反向資料逐筆配對，再以固定種子洗牌及分批。
    return DataLoader(list(zip(items,swapped)),batch_size=batch_size,shuffle=True,
                      collate_fn=collate,num_workers=0,generator=torch.Generator().manual_seed(SEED))


# 定義 Jensen-Shannon divergence（JSD），衡量正反向預測分布的差異。
def consistency_jsd(logits_forward,logits_reverse):
    # 對齊交換後的類別：Forward <-> Backward；Equivalence 不變。
    # NEGATIVE_OTHER 只是可逆樣本中的誤分類機率座標，無負樣本反向約束。
    # 只對訓練 gold 為可逆類別的樣本調用此函式。
    # 確認兩組 logits 的形狀相同且每筆有四個類別。
    if logits_forward.shape!=logits_reverse.shape or logits_forward.ndim!=2 or logits_forward.shape[1]!=len(LABELS):
        # 維度不合時停止計算。
        raise ValueError("Consistency logits shape mismatch")
    # 建立反向類別欄位排列：Forward 與 Backward 互換，其他兩類維持原欄位。
    perm=[LABEL_TO_ID[REV.get(c,c)] for c in LABELS]
    # 將正向 logits 轉成對數機率，使用 float32 計算。
    logp=torch.nn.functional.log_softmax(logits_forward.float(),dim=1)
    # 先對齊反向類別，再計算反向對數機率。
    logq=torch.nn.functional.log_softmax(logits_reverse[:,perm].float(),dim=1)
    # 以 logaddexp 穩定計算兩個機率分布平均值的對數。
    logm=torch.logaddexp(logp,logq)-math.log(2.0)
    # 計算每筆樣本的 JSD，即兩分布對平均分布的 KL divergence 之平均。
    js=0.5*((logp.exp()*(logp-logm)).sum(dim=1)+(logq.exp()*(logq-logm)).sum(dim=1))
    # 將可能因浮點誤差產生的微小負值限制為零。
    return js.clamp_min(0.0)


# 訓練一輪，以所有原始樣本的交叉熵加上加權一致性損失作為目標。
def train_epoch(model,optimizer,scheduler,batches,device,consistency_weight):
    """CE 所有原始樣本 + lambda * 每個原始樣本平均 JSD（負樣本貢獻 0）。"""
    # 切換至訓練模式，啟用 Dropout 等訓練行為。
    model.train()
    # 初始化原始樣本及可逆樣本計數。
    count=eligible_count=0
    # 初始化交叉熵及未加權 JSD 的累計值。
    ce_sum=js_sum=0.0
    # 逐批取得原始輸入、可逆反向輸入及其索引。
    for original,reverse,indices in batches:
        # 將原始批次的張量移至指定裝置。
        original={k:v.to(device) for k,v in original.items()}
        # 取得本批原始樣本總數，包含不可逆樣本。
        n=len(original["labels"])
        # 清除前一批梯度，避免非預期的梯度累積。
        optimizer.zero_grad(set_to_none=True)
        # 對全部原始樣本進行前向傳播。
        outputs=model(**original)
        # 取出原始四分類監督訓練的交叉熵。
        ce=outputs.loss
        # 建立與 CE 相同裝置及型別的純量零，作為無一致性約束時的預設值。
        consistency=ce.new_zeros(())
        # 只有權重大於零且存在可逆樣本時才執行反向文字分支。
        if consistency_weight>0 and indices:
            # 將反向文字張量移至指定裝置。
            reverse={k:v.to(device) for k,v in reverse.items()}
            # 用同一個模型取得反向文字的 logits，不計算額外監督交叉熵。
            reverse_logits=model(**reverse).logits
            # 不 detach 任一預測，兩條分支皆可反向傳播。
            # 取出正向可逆列，與對應反向 logits 計算 JSD；兩分支皆保留梯度。
            js=consistency_jsd(outputs.logits[indices],reverse_logits)
            # 以整批原始樣本數為分母，讓不可逆樣本的一致性損失貢獻為零。
            consistency=js.sum()/n
        # 總損失等於交叉熵加上一致性權重乘以平均 JSD。
        loss=ce+consistency_weight*consistency
        # 檢查總損失是否為有限數值。
        if not torch.isfinite(loss):
            # 若出現 NaN 或 Inf，停止訓練並回報錯誤。
            raise RuntimeError("Non-finite CE + consistency training loss")
        # 反向傳播總損失，更新兩分支共用參數所需的梯度。
        loss.backward()
        # 限制梯度整體範數，降低梯度過大的風險。
        torch.nn.utils.clip_grad_norm_(model.parameters(),GRAD_CLIP)
        # 由 AdamW 更新模型參數。
        optimizer.step()
        # 每次更新後推進學習率排程。
        scheduler.step()
        # 累計本批原始樣本數。
        count+=n
        # 累計本批可逆樣本數。
        eligible_count+=len(indices)
        # 將批次平均 CE 乘以樣本數，累計供 epoch 統計使用，不保留梯度。
        ce_sum+=float(ce.detach().cpu())*n
        # 將批次平均 JSD 乘以樣本數，累計未加權的一致性損失。
        js_sum+=float(consistency.detach().cpu())*n
    # 檢查本輪是否有任何訓練樣本。
    if count==0:
        # 空訓練輪次不允許計算平均損失。
        raise ValueError("Empty training epoch")
    # 回傳按原始樣本數平均的 CE、JSD、加權 JSD、總目標及可逆樣本數。
    return {"train_step_ce":ce_sum/count,"train_step_jsd":js_sum/count,
            "train_step_weighted_jsd":consistency_weight*js_sum/count,
            "train_step_objective":(ce_sum+consistency_weight*js_sum)/count,
            "train_reversible_rows":eligible_count}


# 使用推論模式停用梯度追蹤，減少評估成本。
@torch.inference_mode()
# 分批取得四個類別的預測機率。
def probabilities(model,batches,device):
    # 切換為評估模式，關閉 Dropout。
    model.eval()
    # 準備收集各批次的預測機率。
    parts=[]
    # 逐批次進行推論。
    for batch in batches:
        # 排除標籤欄位，僅將模型輸入移至指定裝置。
        inputs={k:v.to(device) for k,v in batch.items() if k!="labels"}
        # 前向傳播取得四分類的原始 logits。
        logits=model(**inputs).logits
        # 將 logits 轉為 float32 後做 softmax，再移回 CPU 轉為 NumPy。
        parts.append(logits.float().softmax(dim=-1).cpu().numpy())
    # 依樣本順序合併所有批次機率，轉為 float64。
    prob=np.concatenate(parts,axis=0).astype(np.float64)
    # 確認所有預測機率均為有限數值。
    if not np.isfinite(prob).all():
        # 若機率出現 NaN 或 Inf，停止並回報錯誤。
        raise RuntimeError("Non-finite DeBERTa-v3 probabilities")
    # 再次按列正規化，使每筆類別機率總和為一。
    return prob/prob.sum(axis=1,keepdims=True)


# 定義雙向機率融合：對齊反向標籤後，僅重新分配三個可逆類別的機率。
def fuse_bidirectional(forward,reverse,weight):
    """只融合三個有明確逆向映射的類別，保留正向 NEGATIVE_OTHER 機率。
    P'(c)=(1-w)*P(c)+w*S_forward*Q_aligned(c)/S_reverse
    其中 S 為三種可逆類別的機率總和；反向三類 mass 為 0 時退回原值。
    """
    # 將正向機率轉為雙精度陣列，以利後續數值運算。
    forward=np.asarray(forward,dtype=np.float64)
    # 將交換文字後的反向機率同樣轉為雙精度陣列。
    reverse=np.asarray(reverse,dtype=np.float64)
    # 確認兩組機率皆為相同形狀的二維矩陣，且每筆具有四類機率。
    if forward.shape!=reverse.shape or forward.ndim!=2 or forward.shape[1]!=len(LABELS):
        # 維度不符時停止，避免不同樣本或類別錯誤對齊。
        raise ValueError("雙向機率維度不一致")
    # 檢查權重是否介於 0 與 1，以及機率是否皆為有限值。
    if not 0<=weight<=1 or not np.isfinite(forward).all() or not np.isfinite(reverse).all():
        # 權重或數值不合法時回報錯誤。
        raise ValueError("雙向機率或融合權重無效")
    # 驗證機率皆非負，且每筆四類機率總和近似 1。
    if (forward<0).any() or (reverse<0).any() or not np.allclose(forward.sum(1),1) or not np.allclose(reverse.sum(1),1):
        # 拒絕未正規化或包含負值的輸入。
        raise ValueError("輸入必須為已正規化的非負機率")
    # 取得三個可逆類別在正向機率矩陣的欄位索引。
    cols=[LABEL_TO_ID[x] for x in REV]
    # 依 REV 對應反向欄位：等價不變，Forward 與 Backward 互換。
    flipped=[LABEL_TO_ID[REV[x]] for x in REV]
    # 擷取正向三個可逆類別的機率矩陣。
    p=forward[:,cols]
    # 擷取反向三類機率，欄位已轉回正向語意順序。
    q=reverse[:,flipped]
    # 計算每筆正向可逆類別的機率總量，保留此總量不變。
    mass=p.sum(axis=1,keepdims=True)
    # 計算每筆反向可逆類別的機率總量，作為條件正規化分母。
    q_mass=q.sum(axis=1,keepdims=True)
    # 將反向三類比例縮放為正向總量；反向總量為零時沿用 p，避免除零。
    aligned=np.divide(q*mass,q_mass,out=p.copy(),where=q_mass>0)
    # 複製正向四類機率，避免修改原陣列並保留 NEGATIVE_OTHER。
    out=forward.copy()
    # 依權重混合正向與已對齊縮放的反向三類機率，不變更其他類別。
    out[:,cols]=(1-weight)*p+weight*aligned
    # 回傳融合後的四類機率，三個可逆類別總量與原正向相同。
    return out


# 將每筆樣本最大機率所在欄位轉回原始文字類別。
def decode(prob):
    return LABEL_ARRAY[np.argmax(prob, axis=1)]


# 依驗證損失及訓練損失的變化判斷過擬合警訊，並非提前停止。
def detect_overfit(history, delta=0.01, consecutive=2):
    # 連續 2 個 epoch 的驗證 loss 超過先前最低值 + delta，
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

    # 建立訓練損失組成的比較圖。
    fig,ax=plt.subplots(figsize=(9,5))
    # 繪製總訓練目標損失曲線。
    ax.plot(h["epoch"],h.train_step_objective,color=INK,label="Total objective")
    # 繪製原始樣本交叉熵曲線。
    ax.plot(h["epoch"],h.train_step_ce,color=BLUE,label="Cross entropy")
    # 繪製已乘上一致性權重的 JSD 曲線。
    ax.plot(h["epoch"],h.train_step_weighted_jsd,color=BROWN,label="Weighted JSD")
    # 標示選定的最佳 epoch。
    ax.axvline(best_epoch,color=GREEN,linestyle="--",label=f"Selected epoch={best_epoch}")
    # 設定損失組成圖的標題與座標軸。
    ax.set(xlabel="Epoch",ylabel="Mean training-step loss",title=title+" | Loss Components")
    ax.grid(alpha=.2)
    ax.legend(facecolor=BG)
    # 儲存損失組成比較圖。
    save_fig(fig,f"{prefix}_loss_components.png")


# 整合 M17 的一致性訓練與 M16 的雙向推論，接受兩種權重的候選值。
def train(epochs=MAX_EPOCHS,threads=THREADS,device="auto",batch_sizes=(8,16),max_length=MAX_LENGTH,consistency_weights=(0.1,0.5,1.0),reverse_weights=REVERSE_WEIGHTS):
    # 限制 PyTorch CPU 執行緒數。
    torch.set_num_threads(threads)
    # 選擇使用 CPU 或 CUDA 裝置。
    device=choose_device(device)
    # 輸出目前裝置及最大序列長度。
    print(f"Device: {device}; max_length={max_length}",flush=True)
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

    # 固定 tokenizer，僅 tokenize 官方 train；官方 dev 不參與搜尋。
    # 載入固定版本的 DeBERTa-v3 分詞器。
    tokenizer=AutoTokenizer.from_pretrained(MODEL_ID,revision=MODEL_REVISION,
                                           # 關閉 fast tokenizer，使用原程式指定的慢速分詞器。
                                           trust_remote_code=False,use_fast=False)
    # 將全部官方訓練文字對轉為 token 序列。
    full_items=tokenize_pairs(tr_full,tokenizer,max_length)
    # 交換官方訓練資料文字順序後編碼，不加入反向監督標籤。
    swapped_items=tokenize_pairs(reversed_texts(tr_full),tokenizer,max_length,labeled=False)
    # 依內部訓練索引選取編碼後的樣本。
    train_items=[full_items[i] for i in ti]
    # 依內部訓練索引取得對應反向輸入，驗證資料不參與一致性訓練。
    train_swapped=[swapped_items[i] for i in ti]
    # 依內部驗證索引選取編碼後的樣本。
    val_items=[full_items[i] for i in vi]
    # 依內部驗證索引取出交換文字順序的輸入。
    val_swapped=[swapped_items[i] for i in vi]
    results=[]
    all_histories,all_checkpoints=[],[]

    # 評估一組訓練超參數，並共用該模型搜尋多個推論融合權重。
    def evaluate_config(cfg,train_id):
        # 記錄實驗開始時間。
        start=time.perf_counter()
        # 取出本組設定的批次大小。
        bs=cfg["batch_size"]
        # 建立成對訓練批次，僅對可逆樣本進行反向分支。
        train_batches=paired_loader(train_items,train_swapped,tokenizer,bs)
        # 建立不洗牌的訓練評估批次，保持預測順序。
        train_eval=loader(train_items,tokenizer,bs)
        # 建立不洗牌的驗證評估批次。
        val_eval=loader(val_items,tokenizer,bs)
        # 建立訓練集反向推論批次，維持原始樣本順序。
        train_rev_eval=loader(train_swapped,tokenizer,bs)
        # 建立驗證集反向推論批次，不使用反向標籤。
        val_rev_eval=loader(val_swapped,tokenizer,bs)
        # 依批次數與完整搜尋輪數初始化模型及排程器。
        model,optimizer,scheduler=initialize(cfg,device,len(train_batches),epochs)
        # 為每個候選反向權重建立獨立的評估歷史。
        histories={w:[] for w in reverse_weights}
        # 印出本次實際微調的組別與設定。
        print(f"Training config {train_id:02d}: {cfg}",flush=True)
        # 完整執行指定的微調輪數，不因過擬合警訊提前停止。
        for epoch in range(1,epochs+1):
            # M17 的 CE + masked JSD 訓練，另用 M16 的雙向融合評估。
            # 執行一輪 CE 加 masked JSD 訓練，取得各損失組成統計。
            step_stats=train_epoch(model,optimizer,scheduler,train_batches,device,cfg["consistency_weight"])
            # 對訓練集原始文字順序推論。
            tr_raw=probabilities(model,train_eval,device)
            # 對驗證集原始文字順序推論。
            val_raw=probabilities(model,val_eval,device)
            # 使用同一模型對訓練集交換順序的文字推論。
            tr_reverse=probabilities(model,train_rev_eval,device)
            # 使用同一模型對驗證集交換順序的文字推論。
            val_reverse=probabilities(model,val_rev_eval,device)
            # 遍歷三種反向權重，各自記錄此 epoch 的表現。
            for w,history in histories.items():
                # 將訓練集正反向機率依目前權重融合。
                tr_prob=fuse_bidirectional(tr_raw,tr_reverse,w)
                # 將驗證集正反向機率依目前權重融合。
                val_prob=fuse_bidirectional(val_raw,val_reverse,w)
                # 取融合機率最高的類別作為兩個資料集的預測。
                tp,vp=decode(tr_prob),decode(val_prob)
                # 計算融合後訓練集及驗證集的分類指標。
                a,b=metrics(tr.label,tp,tr_prob),metrics(val.label,vp,val_prob)
                # 以訓練 reference 的驗證子集計算方向一致性，只供評估。
                con,_=directional(train_ref,val.instance_id,vp)
                # 將同一輪訓練損失與此融合權重的評估指標合併記錄。
                history.append(dict(epoch=epoch,**step_stats,**{f"train_{k}":v for k,v in a.items()},
                                    **{f"val_{k}":v for k,v in b.items()},
                                    **{f"val_{k}":v for k,v in con.items()}))
                # 顯示目前 epoch、權重及訓練與驗證表現。
                print(f"  Epoch {epoch:02d}/{epochs} w={w:g} "
                      f"Train loss={a['log_loss']:.4f} Val loss={b['log_loss']:.4f} "
                      f"Val F1={b['weighted_f1']:.4f} JSD={step_stats['train_step_jsd']:.4f}",flush=True)
                # 依訓練組別與融合權重的位置計算唯一試驗編號。
                trial=(train_id-1)*len(reverse_weights)+reverse_weights.index(w)+1
                # 每輪立即保存該權重的歷史紀錄。
                pd.DataFrame(history).to_csv(TABLE/f"trial_{trial:02d}_history.csv",index=False)
        # 準備儲存同一訓練模型的各種權重結果。
        entries=[]
        # 逐一整理三種融合權重的完整歷史。
        for j,(w,history) in enumerate(histories.items(),start=1):
            # 計算此訓練組別下的推論試驗編號。
            trial=(train_id-1)*len(reverse_weights)+j
            # 依驗證 Weighted F1、HardCons、SoftCons、較低 loss、較早 epoch 依序選最佳輪次。
            best=max(history,key=lambda r:(r["val_weighted_f1"],r["val_hard_cons"],
                     r["val_soft_cons"],-r["val_log_loss"],-r["epoch"]))
            # 記錄訓練組別、融合權重、最佳 epoch、最低 loss 輪次及過擬合警訊等結果。
            row=dict(trial=trial,train_id=train_id,**cfg,reverse_weight=w,
                     epochs_run=epochs,best_epoch=best["epoch"],
                     min_val_loss_epoch=min(history,key=lambda r:r["val_log_loss"])["epoch"],
                     overfit_warning_epoch=detect_overfit(history),
                     fit_eval_seconds_shared=time.perf_counter()-start,
                     **{k:v for k,v in best.items() if k!="epoch"})
            # 計算訓練與驗證 Weighted F1 的差距。
            row["f1_gap"]=row["train_weighted_f1"]-row["val_weighted_f1"]
            # 將此權重的摘要與歷史加入回傳清單。
            entries.append((row,history))
        # 移除模型、最佳化器及排程器的區域參照。
        del model,optimizer,scheduler
        # 執行 Python 垃圾回收。
        gc.collect()
        # 僅在 CUDA 裝置下執行 GPU 快取清理。
        if device.startswith("cuda"):
            # 釋放 PyTorch 未使用的 CUDA 快取記憶體。
            torch.cuda.empty_cache()
        # 回傳同一訓練組下的所有融合權重結果。
        return entries

    # 初始觀察組包含於網格，不重複訓練。
    # 以命令列指定的批次大小及一致性權重更新搜尋網格並去除重複值。
    search_grid=dict(GRID,batch_size=list(dict.fromkeys(batch_sizes)),
                     consistency_weight=list(dict.fromkeys(consistency_weights)))
    # 初始探查優先採用批次大小 16 與一致性權重 0.5，若不在候選中則採第一個值。
    base=dict(BASE,batch_size=16 if 16 in batch_sizes else batch_sizes[0],
              consistency_weight=0.5 if 0.5 in consistency_weights else consistency_weights[0])
    # 取得實際搜尋網格的參數名稱。
    keys=list(search_grid)
    # 定義用於去除重複設定的鍵值。
    def key(cfg):
        return tuple(cfg[k] for k in keys)
    # 以笛卡兒積產生全部參數組合。
    grid=[dict(zip(keys,values)) for values in product(*(search_grid[k] for k in keys))]
    # 建立執行順序清單及已出現設定集合。
    ordered,seen=[],set()
    for cfg in [base]+grid:
        # 只加入尚未出現的設定。
        if key(cfg) not in seen:
            # 標記設定已加入。
            seen.add(key(cfg))
            # 將設定加入實驗順序。
            ordered.append(cfg)
    # 顯示實際訓練組數與融合後的推論配置總數，預設為 18 與 54。
    print(f"Training configurations: {len(ordered)}, inference configurations: {len(ordered)*len(reverse_weights)}, epochs each: {epochs}")
    # 逐組訓練及評估。
    for i,cfg in enumerate(ordered,start=1):
        # 執行一次訓練組，取得三個融合權重的結果。
        entries=evaluate_config(cfg,i)
        # 逐一整理該訓練組產生的推論結果。
        for row,history in entries:
            # 取出唯一推論試驗編號。
            trial=row["trial"]
            # 累積試驗摘要。
            results.append(row)
            # 合併所有 epoch 歷史，附上試驗編號與反向權重。
            all_histories.extend(dict(trial=trial,reverse_weight=row["reverse_weight"],**r) for r in history)
            # 保存相同的逐輪紀錄作為評估 checkpoint 表。
            all_checkpoints.extend(dict(trial=trial,reverse_weight=row["reverse_weight"],**r) for r in history)
            # 每組訓練結束後即保存所有權重的歷史。
            # 將目前累積的搜尋摘要寫入 CSV。
            pd.DataFrame(results).to_csv(TABLE/"search_results.csv",index=False)
            # 將完整逐輪歷史寫入 CSV。
            pd.DataFrame(all_histories).to_csv(TABLE/"all_epoch_history.csv",index=False)
            # 保存評估 checkpoint 表。
            pd.DataFrame(all_checkpoints).to_csv(TABLE/"epoch_checkpoints.csv",index=False)
            # 第一個試驗為基準訓練組搭配 0.5 權重。
            if trial==1:
                # 保存基準試驗的逐輪歷史。
                pd.DataFrame(history).to_csv(TABLE/"probe_history.csv",index=False)
                # 保存基準試驗的 checkpoint 表。
                pd.DataFrame(history).to_csv(TABLE/"probe_checkpoints.csv",index=False)
                # 將基準試驗摘要寫入 JSON。
                (OUT/"probe_summary.json").write_text(json.dumps(row,indent=2),encoding="utf-8")
                # 繪製基準試驗的訓練、驗證與一致性曲線。
                plot_history(history,history,row["best_epoch"],row["overfit_warning_epoch"],
                             "01_probe","M18 | Initial Model")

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
    # 取出內部驗證選出的反向機率融合權重。
    reverse_weight=winner["reverse_weight"]
    # 將最佳設定寫入 JSON。
    (OUT/"best_config.json").write_text(json.dumps(winner,indent=2),encoding="utf-8")
    # 篩選最佳試驗的完整歷史與檢查點並繪圖。
    plot_history([r for r in all_histories if r["trial"]==best_id],
                 [r for r in all_checkpoints if r["trial"]==best_id],
                 best_epoch,winner["overfit_warning_epoch"],"02_best_trial","M18 | Best Configuration")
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
           title=f"M18 | Top {len(top)} Configurations")
    # 保存前十名圖表。
    save_fig(fig,"03_top10_parameters.png")

    # 最終重新載入同一 NLI checkpoint，替換四類 head，使用全部官方 train。
    # LR schedule 仍以搜尋時的 epochs 為 horizon，
    # 保留相同相對 epoch 的學習率型態，於 best_epoch 停止。
    # 取得最佳設定的批次大小。
    bs=cfg["batch_size"]
    # 以全部官方訓練資料建立成對批次，重訓時仍使用一致性損失。
    full_batches=paired_loader(full_items,swapped_items,tokenizer,bs)
    # 重新載入預訓練模型，排程仍以搜尋時的完整 epoch 上限規劃。
    model,optimizer,scheduler=initialize(cfg,device,len(full_batches),epochs)
    # 建立最終重訓的損失歷史紀錄。
    final_history=[]
    # 只訓練至選出的最佳 epoch。
    for epoch in range(1,best_epoch+1):
        # 以最佳一致性權重進行全量重訓的一個 epoch。
        stats=train_epoch(model,optimizer,scheduler,full_batches,device,cfg["consistency_weight"])
        # 記錄本輪的 CE、JSD 與總目標等統計。
        final_history.append(dict(epoch=epoch,**stats))
        # 每輪保存最終重訓損失歷史。
        pd.DataFrame(final_history).to_csv(TABLE/"final_refit_loss_history.csv",index=False)
        # 顯示最終重訓進度。
        print(f"Final refit: epoch {epoch}/{best_epoch}",flush=True)
    # 以 safetensors 格式保存微調後的模型。
    model.save_pretrained(MODEL_DIR,safe_serialization=True)
    # 保存對應的分詞器與詞彙設定。
    tokenizer.save_pretrained(MODEL_DIR)
    # 保存模型版本、標籤、超參數與最大序列長度等實驗資訊。
    (MODEL_DIR/"experiment.json").write_text(json.dumps({
        "model_id":MODEL_ID,"revision":MODEL_REVISION,"labels":LABELS,
        "config":cfg,"best_epoch":best_epoch,"schedule_horizon":epochs,
        # 記錄最大輸入長度及來源 NLI 訓練任務。
        "max_length":max_length,"source_task":"MultiNLI + FEVER-NLI + ANLI",
        # 記錄已替換分類頭，且訓練目標為 CE 加遮罩式 JSD。
        "source_head_replaced":True,"training_objective":"CE_plus_masked_JSD_v1",
        # 記錄最終採用雙向推論及所選融合權重。
        "inference":"bidirectional","reverse_weight":reverse_weight,
        # 保存條件式可逆類別機率總量融合方法的版本。
        "fusion_method":"conditional_reversible_mass_v1"},indent=2),encoding="utf-8")
    # 選定並重訓模型後，才對官方 dev 進行分詞。
    dev_items=tokenize_pairs(dev,tokenizer,max_length)
    # 交換官方 dev 的兩段文字並編碼，不需要反向標籤。
    dev_rev_items=tokenize_pairs(reversed_texts(dev),tokenizer,max_length,labeled=False)
    # 取得完整訓練集原順序的四類機率。
    train_raw=probabilities(model,loader(full_items,tokenizer,bs),device)
    # 使用同一最終模型取得全部訓練樣本交換順序後的機率。
    train_reverse=probabilities(model,loader(swapped_items,tokenizer,bs),device)
    # 取得官方 dev 原順序的四類機率。
    dev_raw=probabilities(model,loader(dev_items,tokenizer,bs),device)
    # 取得官方 dev 交換順序的四類機率。
    dev_reverse=probabilities(model,loader(dev_rev_items,tokenizer,bs),device)
    # 使用選定權重融合完整訓練集的雙向機率。
    train_prob=fuse_bidirectional(train_raw,train_reverse,reverse_weight)
    # 使用相同權重融合官方 dev 的雙向機率。
    prob=fuse_bidirectional(dev_raw,dev_reverse,reverse_weight)
    # 將兩組機率轉為預測文字標籤。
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
    # 同一已微調模型，在完全相同樣本比較單向與雙向，無需 M15 weights。
    # 將未融合的原順序機率轉成分類結果，作為單向對照。
    raw_tp,raw_pred=decode(train_raw),decode(dev_raw)
    # 計算單向訓練集分類指標。
    raw_train=metrics(tr_full.label,raw_tp,train_raw)
    # 計算單向官方 dev 分類指標。
    raw_dev=metrics(dev.label,raw_pred,dev_raw)
    # 補上單向訓練集的方向一致性指標。
    raw_train.update(directional(train_ref,tr_full.instance_id,raw_tp)[0])
    # 補上單向官方 dev 的方向一致性指標。
    raw_dev.update(directional(dev_ref,dev.instance_id,raw_pred)[0])
    # 輸出同一模型在單向及雙向推論下的指標比較表。
    pd.DataFrame({"train_forward":raw_train,"train_bidirectional":a,
                  "dev_forward":raw_dev,"dev_bidirectional":b}).to_csv(TABLE/"directional_ablation.csv")
    # 指定消融實驗要比較的五個評估指標。
    ks0=["accuracy","weighted_f1","macro_f1","soft_cons","hard_cons"]
    # 建立各指標在圖上的水平座標。
    xx=np.arange(len(ks0))
    # 建立單向與雙向對照長條圖。
    fig,ax=plt.subplots(figsize=(10,5))
    # 分別遍歷單向與雙向 dev 結果，使用不同位置與顏色。
    for shift,score,color,label in [(-.19,raw_dev,BLUE,"Forward only"),(.19,b,GREEN,"Bidirectional")]:
        # 繪製各項指標的長條。
        bars=ax.bar(xx+shift,[score[k] for k in ks0],.36,color=color,label=label)
        # 在長條上標示百分比。
        ax.bar_label(bars,labels=[f"{score[k]:.1%}" for k in ks0],padding=3)
    # 設定水平軸的指標名稱。
    ax.set_xticks(xx,["Accuracy","Weighted F1","Macro F1","SoftCons","HardCons"])
    # 設定垂直軸範圍並保留標籤空間。
    ax.set_ylim(0,1.15)
    # 設定同模型單向與雙向消融比較圖標題。
    ax.set_title("M18 | Same-Model Directional Ablation",pad=34)
    # 將圖例放在圖表上方。
    ax.legend(loc="lower center",bbox_to_anchor=(.5,1.01),ncol=2,frameon=False)
    # 輸出方向性消融比較圖片。
    save_fig(fig,"07_directional_ablation.png")
    # 彙整 M18 實驗設定、模型資訊及最終評估結果。
    summary={"model":"M18_DeBERTa_NLI_Bidirectional_Consistency","seed":SEED,
             "encoder":MODEL_ID,"revision":MODEL_REVISION,"max_length":max_length,
             # 記錄來源 NLI 任務與分類層替換資訊。
             "source_task":"MultiNLI + FEVER-NLI + ANLI","source_head_replaced":True,
             "schedule_horizon":epochs,"batch_sizes":list(batch_sizes),"consistency_weights":list(consistency_weights),
             # 記錄一致性訓練目標、雙向推論模式與運算裝置。
             "training_objective":"CE_plus_masked_JSD_v1","inference":"bidirectional","requested_device":device,
             # 記錄所有候選反向權重、最佳權重與融合方法版本。
             "reverse_weights":list(reverse_weights),"reverse_weight":reverse_weight,"fusion_method":"conditional_reversible_mass_v1",
             "transformers_version":transformers.__version__,"torch_version":str(torch.__version__),
             "best_config":winner,"train":a,"official_dev":b,
             "same_model_forward_train":raw_train,"same_model_forward_dev":raw_dev,
             # 註明一致性分數為本地實作，並非官方評分器。
             "score_note":"Local SoftCons/HardCons, not official scorer",
             "probability_note":"Fused probabilities; original NEGATIVE_OTHER kept; calibration not guaranteed"}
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
    # 記錄融合前的單向預測類別。
    detail["forward_prediction"]=raw_pred
    # 標記雙向融合是否改變最終預測類別。
    detail["changed_by_fusion"]=raw_pred!=pred
    # 標記是否預測正確。
    detail["correct"]=detail.label.eq(detail.prediction)
    # 依類別順序加入各類別的預測機率欄位。
    for i,name in enumerate(LABELS):
        detail[f"prob_{name}"]=prob[:,i]
        # 保存每一類別的原順序機率。
        detail[f"forward_prob_{name}"]=dev_raw[:,i]
        # 保存交換文字後尚未對齊的各類機率，供分析。
        detail[f"swapped_prob_{name}"]=dev_reverse[:,i]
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
    ax.set(xlabel="Predicted",ylabel="Gold",title="M18 | Development Confusion Matrix")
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
    ax.set_title("M18 | Final Metrics",pad=34)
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
    ax.set_title("M18 | Per-Class Development Metrics",pad=34)
    # 將三項指標的圖例排列於上方。
    ax.legend(loc="lower center",bbox_to_anchor=(.5,1.01),ncol=3,frameon=False)
    # 保存各類別效能圖。
    save_fig(fig,"06_class_performance.png")
    # 印出完整評估摘要。
    print(json.dumps(summary,indent=2))
    # 顯示輸出目錄。
    print(f"Outputs: {OUT}")


# 載入已保存的 DeBERTa-v3 模型，對外部測試資料進行預測。
def predict(path,destination,device="auto",batch_size=8):
    # 讀取測試 CSV，保留文字欄位與空字串。
    df=pd.read_csv(path,dtype=str,keep_default_na=False)
    # 檢查必要欄位以及 ID 是否唯一且非空。
    if not set(["instance_id",*TEXT]).issubset(df.columns) or df.instance_id.duplicated().any() or df.instance_id.eq("").any():
        raise ValueError("測試 CSV 需唯一且非空的 instance_id、text1、text2")
    # 選擇推論裝置。
    device=choose_device(device)
    # 讀取訓練時保存的實驗設定。
    meta=json.loads((MODEL_DIR/"experiment.json").read_text(encoding="utf-8"))
    # 檢查模型識別碼、固定版本與標籤是否符合目前程式。
    if meta["model_id"]!=MODEL_ID or meta["revision"]!=MODEL_REVISION or meta["labels"]!=LABELS:
        raise ValueError("模型設定與目前程式不一致")
    # 從本機載入慢速分詞器，禁止遠端程式碼並避免重新下載。
    tokenizer=AutoTokenizer.from_pretrained(MODEL_DIR,local_files_only=True,trust_remote_code=False,use_fast=False)
    # 從本機載入微調完成的四分類模型。
    model=AutoModelForSequenceClassification.from_pretrained(MODEL_DIR,local_files_only=True,
                trust_remote_code=False,use_safetensors=True).to(device)
    # 檢查模型的類別 ID 映射是否與目前標籤順序一致。
    if model.config.id2label!={i:label for i,label in enumerate(LABELS)}:
        raise ValueError("模型標籤映射不一致")
    # 依訓練時的最大長度編碼測試文字對，不加入標籤。
    items=tokenize_pairs(df,tokenizer,meta["max_length"],labeled=False)
    # 將測試資料交換文字順序後編碼，不需要真實標籤或配對 ID。
    swapped=tokenize_pairs(reversed_texts(df),tokenizer,meta["max_length"],labeled=False)
    # 檢查儲存的融合方法版本是否符合目前程式。
    if meta.get("fusion_method")!="conditional_reversible_mass_v1":
        # 若融合方法不一致，停止推論以避免套用錯誤設定。
        raise ValueError("融合方法與目前程式不一致")
    # 分別推論原順序與交換順序，再使用儲存的最佳權重融合並解碼。
    pred=decode(fuse_bidirectional(probabilities(model,loader(items,tokenizer,batch_size),device),
                                   probabilities(model,loader(swapped,tokenizer,batch_size),device),
                                   float(meta["reverse_weight"])))
    # 建立預測結果的輸出目錄。
    destination.parent.mkdir(parents=True,exist_ok=True)
    # 將樣本 ID 與預測標籤輸出為 CSV。
    pd.DataFrame({"instance_id":df.instance_id,"label":pred}).to_csv(destination,index=False)


# 直接執行本檔時才解析命令列並啟動流程。
if __name__=="__main__":
    # 建立命令列參數解析器。
    parser=argparse.ArgumentParser()
    # 指定測試資料路徑，提供此參數時進入預測模式。
    parser.add_argument("--predict",type=Path)
    # 指定預測結果輸出位置。
    parser.add_argument("--output",type=Path,default=OUT/"test_submission.csv")
    # 設定每組微調實驗的 epoch 上限。
    parser.add_argument("--epochs",type=int,default=MAX_EPOCHS)
    # 設定 CPU 運算執行緒數。
    parser.add_argument("--threads",type=int,default=THREADS)
    # 指定 CPU、CUDA 或自動選擇裝置。
    parser.add_argument("--device",default="auto",help="auto, cpu, cuda, cuda:0")
    # 允許從命令列指定一個或多個搜尋用批次大小。
    parser.add_argument("--batch-sizes",type=int,nargs="+",default=GRID["batch_size"])
    # 允許在命令列提供一個或多個一致性損失權重。
    parser.add_argument("--consistency-weights",type=float,nargs="+",default=GRID["consistency_weight"])
    # 允許由命令列指定反向融合權重，預設為三種候選值。
    parser.add_argument("--reverse-weights",type=float,nargs="+",default=list(REVERSE_WEIGHTS))
    # 設定文字對的最大 token 長度。
    parser.add_argument("--max-length",type=int,default=MAX_LENGTH)
    # 設定測試推論時的批次大小。
    parser.add_argument("--predict-batch-size",type=int,default=8)
    # 解析使用者輸入的命令列參數。
    args=parser.parse_args()
    # 檢查訓練輪數、執行緒數及批次大小皆為正值。
    if args.epochs<1 or args.threads<1 or args.predict_batch_size<1 or any(b<1 for b in args.batch_sizes):
        parser.error("epochs, threads and batch sizes must be positive")
    # 檢查一致性權重是否皆為有限且非負的數值。
    if any(not math.isfinite(w) or w<0 for w in args.consistency_weights):
        # 拒絕負權重、NaN 或無限值。
        parser.error("--consistency-weights must be finite and nonnegative")
    # 檢查每個反向權重為有限數值，且大於零、不超過一。
    if any(not math.isfinite(w) or not 0<w<=1 for w in args.reverse_weights):
        # 反向權重不符限制時回報命令列參數錯誤。
        parser.error("--reverse-weights must be finite and in (0, 1]")
    # 限制最大序列長度於原程式指定的 8 至 512 範圍。
    if not 8<=args.max_length<=512:
        parser.error("--max-length must be between 8 and 512")
    # 套用命令列指定的 CPU 執行緒數。
    torch.set_num_threads(args.threads)
    # 根據是否提供預測路徑決定執行模式。
    if args.predict:
        # 若提供測試檔路徑，執行預測流程。
        predict(args.predict,args.output,args.device,args.predict_batch_size)
    else:
        # 執行完整搜尋與重訓；反向權重先去重並保留輸入順序。
        train(args.epochs,args.threads,args.device,args.batch_sizes,args.max_length,args.consistency_weights,tuple(dict.fromkeys(args.reverse_weights)))
