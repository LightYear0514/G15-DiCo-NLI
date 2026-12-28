"""M18 – DeBERTa-v3-NLI + Bidirectional NLI + Consistency Loss（DiCo-NLI Track 1 English）"""
from pathlib import Path
from itertools import product
import argparse
import json
import time
import random
import math
import gc
import torch
import transformers
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    DataCollatorWithPadding,
    get_linear_schedule_with_warmup
)
from torch.utils.data import DataLoader

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
    log_loss
)

# 指定官方模型
MODEL_ID = "FacebookAI/roberta-base"
MODEL_REVISION = "e2da8e2f811d1448a5b465c236feacd80ffbac7b"

# 安全載入 Tokenizer
tokenizer = AutoTokenizer.from_pretrained(
    MODEL_ID,
    revision=MODEL_REVISION,
    trust_remote_code=False
)

# 安全載入四分類模型
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_ID,
    revision=MODEL_REVISION,
    trust_remote_code=False,
    use_safetensors=True,
    num_labels=4
)


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = ROOT / "outputs"
FIG = OUT / "figures"
TABLE = OUT / "tables"
MODELS = OUT / "models"
SEED = 42
TEXT = ["text1", "text2"]
LABELS = sorted(["EQUIVALENCE", "FORWARD_ENTAILMENT", "BACKWARD_ENTAILMENT", "NEGATIVE_OTHER"])
SHORT = {"BACKWARD_ENTAILMENT":"Backward", "EQUIVALENCE":"Equivalence",
         "FORWARD_ENTAILMENT":"Forward", "NEGATIVE_OTHER":"Other"}
REV = {"EQUIVALENCE":"EQUIVALENCE", "FORWARD_ENTAILMENT":"BACKWARD_ENTAILMENT",
       "BACKWARD_ENTAILMENT":"FORWARD_ENTAILMENT"}
BG, BLUE, GREEN, BROWN, INK = "#F5EFE2", "#567787", "#658574", "#B78352", "#3D352C"

# 已在 MultiNLI / FEVER-NLI / ANLI 微調的 DeBERTa-v3-base，固定 revision 並完整遷移微調。
MODEL_ID="MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
MODEL_REVISION="6f5cf0a2b59cabb106aca4c287eed12e357e90eb"
GRID={"learning_rate":[2e-5,3e-5,5e-5],"batch_size":[8,16],"consistency_weight":[0.1,0.5,1.0]}
BASE=dict(learning_rate=2e-5,batch_size=16,consistency_weight=0.5)
REVERSE_WEIGHTS=(0.5,0.25,0.1)
MAX_EPOCHS=8
MAX_LENGTH=128
THREADS=4
WEIGHT_DECAY=0.01
WARMUP_RATIO=0.1
GRAD_CLIP=1.0
MODEL_DIR=MODELS/"m18_deberta_nli_bidirectional_consistency"
LABEL_ARRAY = np.array(LABELS)
LABEL_TO_ID = {name:i for i,name in enumerate(LABELS)}
plt.rcParams.update({
    "figure.facecolor":BG, "axes.facecolor":BG, "savefig.facecolor":BG,
    "text.color":INK, "axes.labelcolor":INK, "xtick.color":INK, "ytick.color":INK,
    "axes.edgecolor":"#C9BDA9", "axes.spines.top":False, "axes.spines.right":False,
    "font.size":11, "axes.titleweight":"bold",
})


def read_data(split, kind="participant_labeled"):
    stem = f"dico_nli_{split}_track1_{kind}"
    file = next((p for p in [DATA/f"{stem}.csv", DATA/f"{stem}(1).csv"] if p.exists()), None)
    if file is None:
        raise FileNotFoundError(f"請將 {stem}.csv 放在 {DATA}")
    df = pd.read_csv(file, dtype=str, keep_default_na=False)
    if "instance_id" not in df or df.instance_id.eq("").any() or df.instance_id.duplicated().any():
        raise ValueError(f"instance_id 缺失或重複：{file}")
    return df


def choose_device(requested):
    if requested=="auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("要求 CUDA 但目前 PyTorch 未偵測到可用 GPU；改用 --device cpu")
    return requested


def set_seed():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)


def tokenize_pairs(df,tokenizer,max_length,labeled=True):
    # DeBERTa-v3 共同編碼兩段文字：[CLS] text1 [SEP] text2 [SEP]。
    # 不使用 pair_id、instance_id 或 reference 作為模型輸入。
    # 保留原始順序；padding 延後至每個 batch，以降低計算成本。
    encoded=tokenizer(df.text1.tolist(),df.text2.tolist(),
                      truncation="longest_first",max_length=max_length,padding=False,
                      return_token_type_ids=False)
    items=[{key:values[i] for key,values in encoded.items()} for i in range(len(df))]
    if labeled:
        for item,label in zip(items,df.label):
            item["labels"]=LABEL_TO_ID[label]
    return items


def loader(items,tokenizer,batch_size,shuffle=False):
    rng=torch.Generator().manual_seed(SEED)
    return DataLoader(items,batch_size=batch_size,shuffle=shuffle,
                      collate_fn=DataCollatorWithPadding(tokenizer=tokenizer,return_tensors="pt"),
                      num_workers=0,generator=rng)


def replace_nli_head(model):
    # 來源 checkpoint 的 3 類標籤與 DiCo 的 4 類並不相同。
    # 保留 encoder 與已訓練 pooler，只替換最終 classifier 線性層。
    if model.config.num_labels!=3 or model.classifier.out_features!=3:
        raise ValueError("Expected a three-class NLI checkpoint")
    expected={"entailment","neutral","contradiction"}
    if {str(v).lower() for v in model.config.id2label.values()}!=expected:
        raise ValueError("Unexpected source NLI labels")
    old=model.classifier
    new=torch.nn.Linear(old.in_features,len(LABELS),
                        device=old.weight.device,dtype=old.weight.dtype)
    torch.nn.init.normal_(new.weight,mean=0.0,std=model.config.initializer_range)
    torch.nn.init.zeros_(new.bias)
    model.classifier=new
    model.num_labels=len(LABELS)
    model.config.num_labels=len(LABELS)
    model.config.id2label={i:label for i,label in enumerate(LABELS)}
    model.config.label2id=dict(LABEL_TO_ID)
    model.config.problem_type=None
    return model


def initialize(cfg,device,steps_per_epoch,horizon):
    # 每個 trial / 最後重訓皆重新載入相同 NLI checkpoint。
    # 不強行映射 3→4 類，不使用 ignore_mismatched_sizes 跳過其他權重。
    set_seed()
    model=AutoModelForSequenceClassification.from_pretrained(
        MODEL_ID,revision=MODEL_REVISION,
        trust_remote_code=False,use_safetensors=True).float()
    # 固定新 head 的初始化種子，並保留原始 NLI encoder/pooler。
    set_seed()
    model=replace_nli_head(model).to(device)
    # LayerNorm 與 bias 不衰減；其他參數使用 AdamW weight decay。
    decay,no_decay=[],[]
    for name,param in model.named_parameters():
        if param.requires_grad:
            (no_decay if name.endswith(".bias") or "LayerNorm." in name else decay).append(param)
    optimizer=torch.optim.AdamW(
        [{"params":decay,"weight_decay":WEIGHT_DECAY},
         {"params":no_decay,"weight_decay":0.0}],lr=cfg["learning_rate"])
    steps=horizon*steps_per_epoch
    scheduler=get_linear_schedule_with_warmup(optimizer,
                   num_warmup_steps=math.ceil(steps*WARMUP_RATIO),num_training_steps=steps)
    return model,optimizer,scheduler


def reversed_texts(df):
    # 不依賴 reference 資料。直接交換原始文字，反向輸入無新增監督標籤。
    return pd.DataFrame({"text1":df.text2.to_numpy(),"text2":df.text1.to_numpy()})


def paired_loader(items,swapped,tokenizer,batch_size):
    """原始資料仍依 batch_size shuffle；只對已標註可逆的訓練列建立 reverse batch。"""
    if len(items)!=len(swapped):
        raise ValueError("Paired inputs length mismatch")
    padding=DataCollatorWithPadding(tokenizer=tokenizer,return_tensors="pt")
    eligible={LABEL_TO_ID[c] for c in REV}
    def collate(rows):
        original=[a for a,b in rows]
        indices=[i for i,(a,b) in enumerate(rows) if a["labels"] in eligible]
        reverse=[rows[i][1] for i in indices]
        return padding(original),padding(reverse) if reverse else None,indices
    return DataLoader(list(zip(items,swapped)),batch_size=batch_size,shuffle=True,
                      collate_fn=collate,num_workers=0,generator=torch.Generator().manual_seed(SEED))


def consistency_jsd(logits_forward,logits_reverse):
    # 對齊交換後的類別：Forward <-> Backward；Equivalence 不變。
    # NEGATIVE_OTHER 只是可逆樣本中的誤分類機率座標，無負樣本反向約束。
    # 只對訓練 gold 為可逆類別的樣本調用此函式。
    if logits_forward.shape!=logits_reverse.shape or logits_forward.ndim!=2 or logits_forward.shape[1]!=len(LABELS):
        raise ValueError("Consistency logits shape mismatch")
    perm=[LABEL_TO_ID[REV.get(c,c)] for c in LABELS]
    logp=torch.nn.functional.log_softmax(logits_forward.float(),dim=1)
    logq=torch.nn.functional.log_softmax(logits_reverse[:,perm].float(),dim=1)
    logm=torch.logaddexp(logp,logq)-math.log(2.0)
    js=0.5*((logp.exp()*(logp-logm)).sum(dim=1)+(logq.exp()*(logq-logm)).sum(dim=1))
    return js.clamp_min(0.0)


def train_epoch(model,optimizer,scheduler,batches,device,consistency_weight):
    """CE 所有原始樣本 + lambda * 每個原始樣本平均 JSD（負樣本貢獻 0）。"""
    model.train()
    count=eligible_count=0
    ce_sum=js_sum=0.0
    for original,reverse,indices in batches:
        original={k:v.to(device) for k,v in original.items()}
        n=len(original["labels"])
        optimizer.zero_grad(set_to_none=True)
        outputs=model(**original)
        ce=outputs.loss
        consistency=ce.new_zeros(())
        if consistency_weight>0 and indices:
            reverse={k:v.to(device) for k,v in reverse.items()}
            reverse_logits=model(**reverse).logits
            # 不 detach 任一預測，兩條分支皆可反向傳播。
            js=consistency_jsd(outputs.logits[indices],reverse_logits)
            consistency=js.sum()/n
        loss=ce+consistency_weight*consistency
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite CE + consistency training loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),GRAD_CLIP)
        optimizer.step()
        scheduler.step()
        count+=n
        eligible_count+=len(indices)
        ce_sum+=float(ce.detach().cpu())*n
        js_sum+=float(consistency.detach().cpu())*n
    if count==0:
        raise ValueError("Empty training epoch")
    return {"train_step_ce":ce_sum/count,"train_step_jsd":js_sum/count,
            "train_step_weighted_jsd":consistency_weight*js_sum/count,
            "train_step_objective":(ce_sum+consistency_weight*js_sum)/count,
            "train_reversible_rows":eligible_count}


@torch.inference_mode()
def probabilities(model,batches,device):
    model.eval()
    parts=[]
    for batch in batches:
        inputs={k:v.to(device) for k,v in batch.items() if k!="labels"}
        logits=model(**inputs).logits
        parts.append(logits.float().softmax(dim=-1).cpu().numpy())
    prob=np.concatenate(parts,axis=0).astype(np.float64)
    if not np.isfinite(prob).all():
        raise RuntimeError("Non-finite DeBERTa-v3 probabilities")
    return prob/prob.sum(axis=1,keepdims=True)


def fuse_bidirectional(forward,reverse,weight):
    """只融合三個有明確逆向映射的類別，保留正向 NEGATIVE_OTHER 機率。
    P'(c)=(1-w)*P(c)+w*S_forward*Q_aligned(c)/S_reverse
    其中 S 為三種可逆類別的機率總和；反向三類 mass 為 0 時退回原值。
    """
    forward=np.asarray(forward,dtype=np.float64)
    reverse=np.asarray(reverse,dtype=np.float64)
    if forward.shape!=reverse.shape or forward.ndim!=2 or forward.shape[1]!=len(LABELS):
        raise ValueError("雙向機率維度不一致")
    if not 0<=weight<=1 or not np.isfinite(forward).all() or not np.isfinite(reverse).all():
        raise ValueError("雙向機率或融合權重無效")
    if (forward<0).any() or (reverse<0).any() or not np.allclose(forward.sum(1),1) or not np.allclose(reverse.sum(1),1):
        raise ValueError("輸入必須為已正規化的非負機率")
    cols=[LABEL_TO_ID[x] for x in REV]
    flipped=[LABEL_TO_ID[REV[x]] for x in REV]
    p=forward[:,cols]
    q=reverse[:,flipped]
    mass=p.sum(axis=1,keepdims=True)
    q_mass=q.sum(axis=1,keepdims=True)
    aligned=np.divide(q*mass,q_mass,out=p.copy(),where=q_mass>0)
    out=forward.copy()
    out[:,cols]=(1-weight)*p+weight*aligned
    return out


def decode(prob):
    return LABEL_ARRAY[np.argmax(prob, axis=1)]


def detect_overfit(history, delta=0.01, consecutive=2):
    # 連續 2 個 epoch 的驗證 loss 超過先前最低值 + delta，
    # 同時訓練 loss 比該最低點的訓練 loss 更低，記錄第一個 epoch 警訊。
    best_loss, train_at_best, streak = float("inf"),float("inf"),0
    for row in history:
        if row["val_log_loss"] < best_loss:
            best_loss,train_at_best,streak=row["val_log_loss"],row["train_log_loss"],0
        elif row["val_log_loss"]>best_loss+delta and row["train_log_loss"]<train_at_best:
            streak+=1
            if streak>=consecutive:
                return row["epoch"]-consecutive+1
        else:
            streak=0
    return None


def metrics(y, pred, prob):
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "weighted_f1": float(f1_score(y, pred, average="weighted", zero_division=0)),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "log_loss": float(log_loss(y, prob, labels=LABELS)),
    }


def directional(reference, ids, pred):
    # 只在模型評估階段使用 reverse_pair_id，絕不加入文字特徵。
    ids = list(ids)
    if len(ids) != len(pred) or len(set(ids)) != len(ids):
        raise ValueError("ID 數量錯誤")
    gold = reference.set_index("instance_id").loc[ids]
    p = dict(zip(ids, pred))
    seen, rows = set(), []
    for i, row in gold.iterrows():
        if row.label not in REV:
            continue
        j = row.reverse_pair_id
        if (j not in gold.index or j == i or
            gold.loc[j, "reverse_pair_id"] != i or gold.loc[j, "label"] != REV[row.label]):
            raise ValueError(f"可逆配對缺失或不一致：{i}")
        key = frozenset((i, j))
        if key in seen:
            continue
        seen.add(key)
        a, b = p[i], p[j]
        rows.append({"instance_id":i, "reverse_pair_id":j,
                     "gold":row.label, "prediction":a, "reverse_prediction":b,
                     "soft":int(a in REV and REV[a] == b),
                     "hard":int(a == row.label and b == gold.loc[j, "label"])})
    if not rows:
        raise ValueError("無可逆配對")
    detail = pd.DataFrame(rows)
    return {"soft_cons":float(detail.soft.mean()), "hard_cons":float(detail.hard.mean()),
            "reversible_pairs":len(detail)}, detail


def check_reference(df, ref):
    aligned = ref.set_index("instance_id").loc[df.instance_id, "label"].to_numpy()
    if not np.array_equal(aligned, df.label.to_numpy()):
        raise ValueError("reference 與 participant 標籤不吻合")


def save_fig(fig, name):
    fig.savefig(FIG/name, dpi=220, bbox_inches="tight", facecolor=BG, pad_inches=.2)
    plt.close(fig)


def plot_history(history, checkpoints, best_epoch, warning_epoch, prefix, title):
    h=pd.DataFrame(history)
    c=pd.DataFrame(checkpoints)
    for metric, label, data in [("log_loss","Multiclass Log Loss",h),
                                ("weighted_f1","Weighted F1",c),
                                ("accuracy","Accuracy",c)]:
        fig,ax=plt.subplots(figsize=(9,5))
        ax.plot(data["epoch"],data[f"train_{metric}"],color=BLUE,lw=2,label="Train")
        ax.plot(data["epoch"],data[f"val_{metric}"],color=BROWN,lw=2,label="Internal validation")
        ax.axvline(best_epoch,color=GREEN,linestyle="--",label=f"Selected F1 epoch={best_epoch}")
        if warning_epoch is not None:
            ax.axvspan(warning_epoch,h["epoch"].max(),color=BROWN,alpha=.10,
                       label=f"Overfit warning={warning_epoch}")
        ax.set(xlabel="Epoch",ylabel=label,title=f"{title} | {label}")
        if metric!="log_loss":
            ax.set_ylim(0,1.05)
        ax.grid(alpha=.2)
        ax.legend(facecolor=BG)
        save_fig(fig,f"{prefix}_{metric}.png")
    fig,ax=plt.subplots(figsize=(9,5))
    ax.plot(c["epoch"],c.val_soft_cons,color=BLUE,label="Validation SoftCons")
    ax.plot(c["epoch"],c.val_hard_cons,color=BROWN,label="Validation HardCons")
    ax.axvline(best_epoch,color=GREEN,linestyle="--",label=f"Selected epoch={best_epoch}")
    ax.set(xlabel="Epoch",ylabel="Consistency",title=title+" | Directional Consistency",ylim=(0,1.05))
    ax.grid(alpha=.2)
    ax.legend(facecolor=BG)
    save_fig(fig,f"{prefix}_consistency.png")
    fig,ax=plt.subplots(figsize=(9,4.5))
    ax.plot(c["epoch"],c.train_weighted_f1-c.val_weighted_f1,color=BROWN)
    ax.axvline(best_epoch,color=GREEN,linestyle="--")
    ax.set(xlabel="Epoch",ylabel="Train F1 − Validation F1",
           title=title+" | Generalization Gap")
    ax.grid(alpha=.2)
    save_fig(fig,f"{prefix}_gap.png")

    fig,ax=plt.subplots(figsize=(9,5))
    ax.plot(h["epoch"],h.train_step_objective,color=INK,label="Total objective")
    ax.plot(h["epoch"],h.train_step_ce,color=BLUE,label="Cross entropy")
    ax.plot(h["epoch"],h.train_step_weighted_jsd,color=BROWN,label="Weighted JSD")
    ax.axvline(best_epoch,color=GREEN,linestyle="--",label=f"Selected epoch={best_epoch}")
    ax.set(xlabel="Epoch",ylabel="Mean training-step loss",title=title+" | Loss Components")
    ax.grid(alpha=.2)
    ax.legend(facecolor=BG)
    save_fig(fig,f"{prefix}_loss_components.png")


def train(epochs=MAX_EPOCHS,threads=THREADS,device="auto",batch_sizes=(8,16),max_length=MAX_LENGTH,consistency_weights=(0.1,0.5,1.0),reverse_weights=REVERSE_WEIGHTS):
    torch.set_num_threads(threads)
    device=choose_device(device)
    print(f"Device: {device}; max_length={max_length}",flush=True)
    for folder in (OUT, FIG, TABLE, MODELS):
        folder.mkdir(parents=True, exist_ok=True)
    tr_full = read_data("train")
    dev = read_data("dev")
    train_ref = read_data("train", "reference")
    dev_ref = read_data("dev", "reference")
    for df in (tr_full, dev):
        if not set(TEXT+["pair_id","label"]).issubset(df.columns):
            raise ValueError("缺少必要欄位")
        if not df.label.isin(LABELS).all() or df.pair_id.eq("").any():
            raise ValueError("未知標籤或缺少 pair_id")
    if set(tr_full.pair_id) & set(dev.pair_id):
        raise ValueError("train/dev 配對重疊")
    check_reference(tr_full, train_ref)
    # 與 M01 相同的單折、約 80/20 分組切分。
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    ti, vi = next(splitter.split(tr_full[TEXT], tr_full.label, groups=tr_full.pair_id))
    tr, val = tr_full.iloc[ti].copy(), tr_full.iloc[vi].copy()
    if set(tr.pair_id) & set(val.pair_id):
        raise ValueError("內部切分有配對洩漏")
    if set(tr.label) != set(LABELS) or set(val.label) != set(LABELS):
        raise ValueError("內部切分缺類別")
    pd.concat([tr[["instance_id"]].assign(split="train"),
               val[["instance_id"]].assign(split="validation")]).to_csv(
        TABLE/"internal_split.csv", index=False)
    print(f"Internal train: {len(tr)}, internal validation: {len(val)}, official dev: {len(dev)}")

    # 固定 tokenizer，僅 tokenize 官方 train；官方 dev 不參與搜尋。
    tokenizer=AutoTokenizer.from_pretrained(MODEL_ID,revision=MODEL_REVISION,
                                           trust_remote_code=False,use_fast=False)
    full_items=tokenize_pairs(tr_full,tokenizer,max_length)
    swapped_items=tokenize_pairs(reversed_texts(tr_full),tokenizer,max_length,labeled=False)
    train_items=[full_items[i] for i in ti]
    train_swapped=[swapped_items[i] for i in ti]
    val_items=[full_items[i] for i in vi]
    val_swapped=[swapped_items[i] for i in vi]
    results=[]
    all_histories,all_checkpoints=[],[]

    def evaluate_config(cfg,train_id):
        start=time.perf_counter()
        bs=cfg["batch_size"]
        train_batches=paired_loader(train_items,train_swapped,tokenizer,bs)
        train_eval=loader(train_items,tokenizer,bs)
        val_eval=loader(val_items,tokenizer,bs)
        train_rev_eval=loader(train_swapped,tokenizer,bs)
        val_rev_eval=loader(val_swapped,tokenizer,bs)
        model,optimizer,scheduler=initialize(cfg,device,len(train_batches),epochs)
        histories={w:[] for w in reverse_weights}
        print(f"Training config {train_id:02d}: {cfg}",flush=True)
        for epoch in range(1,epochs+1):
            # M17 的 CE + masked JSD 訓練，另用 M16 的雙向融合評估。
            step_stats=train_epoch(model,optimizer,scheduler,train_batches,device,cfg["consistency_weight"])
            tr_raw=probabilities(model,train_eval,device)
            val_raw=probabilities(model,val_eval,device)
            tr_reverse=probabilities(model,train_rev_eval,device)
            val_reverse=probabilities(model,val_rev_eval,device)
            for w,history in histories.items():
                tr_prob=fuse_bidirectional(tr_raw,tr_reverse,w)
                val_prob=fuse_bidirectional(val_raw,val_reverse,w)
                tp,vp=decode(tr_prob),decode(val_prob)
                a,b=metrics(tr.label,tp,tr_prob),metrics(val.label,vp,val_prob)
                con,_=directional(train_ref,val.instance_id,vp)
                history.append(dict(epoch=epoch,**step_stats,**{f"train_{k}":v for k,v in a.items()},
                                    **{f"val_{k}":v for k,v in b.items()},
                                    **{f"val_{k}":v for k,v in con.items()}))
                print(f"  Epoch {epoch:02d}/{epochs} w={w:g} "
                      f"Train loss={a['log_loss']:.4f} Val loss={b['log_loss']:.4f} "
                      f"Val F1={b['weighted_f1']:.4f} JSD={step_stats['train_step_jsd']:.4f}",flush=True)
                trial=(train_id-1)*len(reverse_weights)+reverse_weights.index(w)+1
                pd.DataFrame(history).to_csv(TABLE/f"trial_{trial:02d}_history.csv",index=False)
        entries=[]
        for j,(w,history) in enumerate(histories.items(),start=1):
            trial=(train_id-1)*len(reverse_weights)+j
            best=max(history,key=lambda r:(r["val_weighted_f1"],r["val_hard_cons"],
                     r["val_soft_cons"],-r["val_log_loss"],-r["epoch"]))
            row=dict(trial=trial,train_id=train_id,**cfg,reverse_weight=w,
                     epochs_run=epochs,best_epoch=best["epoch"],
                     min_val_loss_epoch=min(history,key=lambda r:r["val_log_loss"])["epoch"],
                     overfit_warning_epoch=detect_overfit(history),
                     fit_eval_seconds_shared=time.perf_counter()-start,
                     **{k:v for k,v in best.items() if k!="epoch"})
            row["f1_gap"]=row["train_weighted_f1"]-row["val_weighted_f1"]
            entries.append((row,history))
        del model,optimizer,scheduler
        gc.collect()
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
        return entries

    # 初始觀察組包含於網格，不重複訓練。
    search_grid=dict(GRID,batch_size=list(dict.fromkeys(batch_sizes)),
                     consistency_weight=list(dict.fromkeys(consistency_weights)))
    base=dict(BASE,batch_size=16 if 16 in batch_sizes else batch_sizes[0],
              consistency_weight=0.5 if 0.5 in consistency_weights else consistency_weights[0])
    keys=list(search_grid)
    def key(cfg):
        return tuple(cfg[k] for k in keys)
    grid=[dict(zip(keys,values)) for values in product(*(search_grid[k] for k in keys))]
    ordered,seen=[],set()
    for cfg in [base]+grid:
        if key(cfg) not in seen:
            seen.add(key(cfg))
            ordered.append(cfg)
    print(f"Training configurations: {len(ordered)}, inference configurations: {len(ordered)*len(reverse_weights)}, epochs each: {epochs}")
    for i,cfg in enumerate(ordered,start=1):
        entries=evaluate_config(cfg,i)
        for row,history in entries:
            trial=row["trial"]
            results.append(row)
            all_histories.extend(dict(trial=trial,reverse_weight=row["reverse_weight"],**r) for r in history)
            all_checkpoints.extend(dict(trial=trial,reverse_weight=row["reverse_weight"],**r) for r in history)
            # 每組訓練結束後即保存所有權重的歷史。
            pd.DataFrame(results).to_csv(TABLE/"search_results.csv",index=False)
            pd.DataFrame(all_histories).to_csv(TABLE/"all_epoch_history.csv",index=False)
            pd.DataFrame(all_checkpoints).to_csv(TABLE/"epoch_checkpoints.csv",index=False)
            if trial==1:
                pd.DataFrame(history).to_csv(TABLE/"probe_history.csv",index=False)
                pd.DataFrame(history).to_csv(TABLE/"probe_checkpoints.csv",index=False)
                (OUT/"probe_summary.json").write_text(json.dumps(row,indent=2),encoding="utf-8")
                plot_history(history,history,row["best_epoch"],row["overfit_warning_epoch"],
                             "01_probe","M18 | Initial Model")

    df=pd.DataFrame(results)
    ranked=df.sort_values(["val_weighted_f1","val_hard_cons","val_soft_cons",
                           "val_log_loss","best_epoch","trial"],
                          ascending=[False,False,False,True,True,True])
    ranked.to_csv(TABLE/"search_results_ranked.csv",index=False)
    best_id=int(ranked.iloc[0].trial)
    winner=next(row for row in results if row["trial"]==best_id)
    cfg={k:winner[k] for k in keys}
    best_epoch=winner["best_epoch"]
    reverse_weight=winner["reverse_weight"]
    (OUT/"best_config.json").write_text(json.dumps(winner,indent=2),encoding="utf-8")
    plot_history([r for r in all_histories if r["trial"]==best_id],
                 [r for r in all_checkpoints if r["trial"]==best_id],
                 best_epoch,winner["overfit_warning_epoch"],"02_best_trial","M18 | Best Configuration")
    top=ranked.head(10).iloc[::-1]
    fig,ax=plt.subplots(figsize=(9,5))
    bars=ax.barh([f"Trial {i}" for i in top.trial],top.val_weighted_f1,color=GREEN)
    ax.bar_label(bars,fmt="%.4f",padding=4)
    ax.set(xlim=(0,1.12),xlabel="Internal validation Weighted F1",
           title=f"M18 | Top {len(top)} Configurations")
    save_fig(fig,"03_top10_parameters.png")

    # 最終重新載入同一 NLI checkpoint，替換四類 head，使用全部官方 train。
    # LR schedule 仍以搜尋時的 epochs 為 horizon，
    # 保留相同相對 epoch 的學習率型態，於 best_epoch 停止。
    bs=cfg["batch_size"]
    full_batches=paired_loader(full_items,swapped_items,tokenizer,bs)
    model,optimizer,scheduler=initialize(cfg,device,len(full_batches),epochs)
    final_history=[]
    for epoch in range(1,best_epoch+1):
        stats=train_epoch(model,optimizer,scheduler,full_batches,device,cfg["consistency_weight"])
        final_history.append(dict(epoch=epoch,**stats))
        pd.DataFrame(final_history).to_csv(TABLE/"final_refit_loss_history.csv",index=False)
        print(f"Final refit: epoch {epoch}/{best_epoch}",flush=True)
    model.save_pretrained(MODEL_DIR,safe_serialization=True)
    tokenizer.save_pretrained(MODEL_DIR)
    (MODEL_DIR/"experiment.json").write_text(json.dumps({
        "model_id":MODEL_ID,"revision":MODEL_REVISION,"labels":LABELS,
        "config":cfg,"best_epoch":best_epoch,"schedule_horizon":epochs,
        "max_length":max_length,"source_task":"MultiNLI + FEVER-NLI + ANLI",
        "source_head_replaced":True,"training_objective":"CE_plus_masked_JSD_v1",
        "inference":"bidirectional","reverse_weight":reverse_weight,
        "fusion_method":"conditional_reversible_mass_v1"},indent=2),encoding="utf-8")
    dev_items=tokenize_pairs(dev,tokenizer,max_length)
    dev_rev_items=tokenize_pairs(reversed_texts(dev),tokenizer,max_length,labeled=False)
    train_raw=probabilities(model,loader(full_items,tokenizer,bs),device)
    train_reverse=probabilities(model,loader(swapped_items,tokenizer,bs),device)
    dev_raw=probabilities(model,loader(dev_items,tokenizer,bs),device)
    dev_reverse=probabilities(model,loader(dev_rev_items,tokenizer,bs),device)
    train_prob=fuse_bidirectional(train_raw,train_reverse,reverse_weight)
    prob=fuse_bidirectional(dev_raw,dev_reverse,reverse_weight)
    tp,pred=decode(train_prob),decode(prob)

    check_reference(dev,dev_ref)
    a,b=metrics(tr_full.label,tp,train_prob),metrics(dev.label,pred,prob)
    for df0,pr,ref,sco,name in [(tr_full,tp,train_ref,a,"train"),(dev,pred,dev_ref,b,"dev")]:
        d,detail=directional(ref,df0.instance_id,pr)
        sco.update(d)
        detail.to_csv(TABLE/f"{name}_consistency.csv",index=False)
    # 同一已微調模型，在完全相同樣本比較單向與雙向，無需 M15 weights。
    raw_tp,raw_pred=decode(train_raw),decode(dev_raw)
    raw_train=metrics(tr_full.label,raw_tp,train_raw)
    raw_dev=metrics(dev.label,raw_pred,dev_raw)
    raw_train.update(directional(train_ref,tr_full.instance_id,raw_tp)[0])
    raw_dev.update(directional(dev_ref,dev.instance_id,raw_pred)[0])
    pd.DataFrame({"train_forward":raw_train,"train_bidirectional":a,
                  "dev_forward":raw_dev,"dev_bidirectional":b}).to_csv(TABLE/"directional_ablation.csv")
    ks0=["accuracy","weighted_f1","macro_f1","soft_cons","hard_cons"]
    xx=np.arange(len(ks0))
    fig,ax=plt.subplots(figsize=(10,5))
    for shift,score,color,label in [(-.19,raw_dev,BLUE,"Forward only"),(.19,b,GREEN,"Bidirectional")]:
        bars=ax.bar(xx+shift,[score[k] for k in ks0],.36,color=color,label=label)
        ax.bar_label(bars,labels=[f"{score[k]:.1%}" for k in ks0],padding=3)
    ax.set_xticks(xx,["Accuracy","Weighted F1","Macro F1","SoftCons","HardCons"])
    ax.set_ylim(0,1.15)
    ax.set_title("M18 | Same-Model Directional Ablation",pad=34)
    ax.legend(loc="lower center",bbox_to_anchor=(.5,1.01),ncol=2,frameon=False)
    save_fig(fig,"07_directional_ablation.png")
    summary={"model":"M18_DeBERTa_NLI_Bidirectional_Consistency","seed":SEED,
             "encoder":MODEL_ID,"revision":MODEL_REVISION,"max_length":max_length,
             "source_task":"MultiNLI + FEVER-NLI + ANLI","source_head_replaced":True,
             "schedule_horizon":epochs,"batch_sizes":list(batch_sizes),"consistency_weights":list(consistency_weights),
             "training_objective":"CE_plus_masked_JSD_v1","inference":"bidirectional","requested_device":device,
             "reverse_weights":list(reverse_weights),"reverse_weight":reverse_weight,"fusion_method":"conditional_reversible_mass_v1",
             "transformers_version":transformers.__version__,"torch_version":str(torch.__version__),
             "best_config":winner,"train":a,"official_dev":b,
             "same_model_forward_train":raw_train,"same_model_forward_dev":raw_dev,
             "score_note":"Local SoftCons/HardCons, not official scorer",
             "probability_note":"Fused probabilities; original NEGATIVE_OTHER kept; calibration not guaranteed"}
    (OUT/"metrics.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    pd.DataFrame({"train":a,"official_dev":b}).to_csv(TABLE/"final_metrics.csv")

    submission=pd.DataFrame({"instance_id":dev.instance_id,"label":pred})
    template=read_data("dev","submission_template")
    if set(template.instance_id)!=set(submission.instance_id):
        raise ValueError("提交模板 ID 不一致")
    template[["instance_id"]].merge(submission,on="instance_id",validate="one_to_one").to_csv(
        OUT/"dev_submission.csv",index=False)
    detail=dev[["instance_id",*TEXT,"label"]].copy()
    detail["prediction"]=pred
    detail["forward_prediction"]=raw_pred
    detail["changed_by_fusion"]=raw_pred!=pred
    detail["correct"]=detail.label.eq(detail.prediction)
    for i,name in enumerate(LABELS):
        detail[f"prob_{name}"]=prob[:,i]
        detail[f"forward_prob_{name}"]=dev_raw[:,i]
        detail[f"swapped_prob_{name}"]=dev_reverse[:,i]
    detail.to_csv(TABLE/"dev_predictions.csv",index=False)
    detail[~detail.correct].to_csv(TABLE/"dev_errors.csv",index=False)
    report=pd.DataFrame(classification_report(dev.label,pred,labels=LABELS,
                         output_dict=True,zero_division=0)).T
    report.to_csv(TABLE/"classification_report.csv")
    cm=confusion_matrix(dev.label,pred,labels=LABELS)
    pd.DataFrame(cm,index=LABELS,columns=LABELS).to_csv(TABLE/"confusion_matrix.csv")
    fig,ax=plt.subplots(figsize=(7,6))
    im=ax.imshow(cm,cmap=LinearSegmentedColormap.from_list("beige",[BG,GREEN,"#243E45"]))
    for i in range(len(LABELS)):
        for j in range(len(LABELS)):
            ax.text(j,i,str(cm[i,j]),ha="center",va="center",
                    color="white" if cm[i,j]>cm.max()*.55 else INK)
    ax.set_xticks(range(4),[SHORT[x] for x in LABELS],rotation=20,ha="right")
    ax.set_yticks(range(4),[SHORT[x] for x in LABELS])
    ax.set(xlabel="Predicted",ylabel="Gold",title="M18 | Development Confusion Matrix")
    fig.colorbar(im,ax=ax,shrink=.8)
    save_fig(fig,"04_confusion_matrix.png")

    ks=["accuracy","weighted_f1","macro_f1","soft_cons","hard_cons"]
    x=np.arange(len(ks))
    fig,ax=plt.subplots(figsize=(10,5))
    for shift,score,color,label in [(-.19,a,BLUE,"Train"),(.19,b,BROWN,"Official dev")]:
        bars=ax.bar(x+shift,[score[k] for k in ks],.36,color=color,label=label)
        ax.bar_label(bars,labels=[f"{score[k]:.1%}" for k in ks],padding=3)
    ax.set_xticks(x,["Accuracy","Weighted F1","Macro F1","SoftCons","HardCons"])
    ax.set_ylim(0,1.15)
    ax.set_title("M18 | Final Metrics",pad=34)
    ax.legend(loc="lower center",bbox_to_anchor=(.5,1.01),ncol=2,frameon=False)
    save_fig(fig,"05_final_metrics.png")

    fig,ax=plt.subplots(figsize=(9,5))
    x=np.arange(4)
    for shift,col,color in [(-.25,"precision",GREEN),(0,"recall",BLUE),(.25,"f1-score",BROWN)]:
        vals=report.loc[LABELS,col].to_numpy()
        bars=ax.bar(x+shift,vals,.23,color=color,label=col)
        ax.bar_label(bars,fmt="%.2f",fontsize=9,padding=3)
    ax.set_xticks(x,[SHORT[x] for x in LABELS])
    ax.set_ylim(0,1.14)
    ax.set_title("M18 | Per-Class Development Metrics",pad=34)
    ax.legend(loc="lower center",bbox_to_anchor=(.5,1.01),ncol=3,frameon=False)
    save_fig(fig,"06_class_performance.png")
    print(json.dumps(summary,indent=2))
    print(f"Outputs: {OUT}")


def predict(path,destination,device="auto",batch_size=8):
    df=pd.read_csv(path,dtype=str,keep_default_na=False)
    if not set(["instance_id",*TEXT]).issubset(df.columns) or df.instance_id.duplicated().any() or df.instance_id.eq("").any():
        raise ValueError("測試 CSV 需唯一且非空的 instance_id、text1、text2")
    device=choose_device(device)
    meta=json.loads((MODEL_DIR/"experiment.json").read_text(encoding="utf-8"))
    if meta["model_id"]!=MODEL_ID or meta["revision"]!=MODEL_REVISION or meta["labels"]!=LABELS:
        raise ValueError("模型設定與目前程式不一致")
    tokenizer=AutoTokenizer.from_pretrained(MODEL_DIR,local_files_only=True,trust_remote_code=False,use_fast=False)
    model=AutoModelForSequenceClassification.from_pretrained(MODEL_DIR,local_files_only=True,
                trust_remote_code=False,use_safetensors=True).to(device)
    if model.config.id2label!={i:label for i,label in enumerate(LABELS)}:
        raise ValueError("模型標籤映射不一致")
    items=tokenize_pairs(df,tokenizer,meta["max_length"],labeled=False)
    swapped=tokenize_pairs(reversed_texts(df),tokenizer,meta["max_length"],labeled=False)
    if meta.get("fusion_method")!="conditional_reversible_mass_v1":
        raise ValueError("融合方法與目前程式不一致")
    pred=decode(fuse_bidirectional(probabilities(model,loader(items,tokenizer,batch_size),device),
                                   probabilities(model,loader(swapped,tokenizer,batch_size),device),
                                   float(meta["reverse_weight"])))
    destination.parent.mkdir(parents=True,exist_ok=True)
    pd.DataFrame({"instance_id":df.instance_id,"label":pred}).to_csv(destination,index=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--predict",type=Path)
    parser.add_argument("--output",type=Path,default=OUT/"test_submission.csv")
    parser.add_argument("--epochs",type=int,default=MAX_EPOCHS)
    parser.add_argument("--threads",type=int,default=THREADS)
    parser.add_argument("--device",default="auto",help="auto, cpu, cuda, cuda:0")
    parser.add_argument("--batch-sizes",type=int,nargs="+",default=GRID["batch_size"])
    parser.add_argument("--consistency-weights",type=float,nargs="+",default=GRID["consistency_weight"])
    parser.add_argument("--reverse-weights",type=float,nargs="+",default=list(REVERSE_WEIGHTS))
    parser.add_argument("--max-length",type=int,default=MAX_LENGTH)
    parser.add_argument("--predict-batch-size",type=int,default=8)
    args=parser.parse_args()
    if args.epochs<1 or args.threads<1 or args.predict_batch_size<1 or any(b<1 for b in args.batch_sizes):
        parser.error("epochs, threads and batch sizes must be positive")
    if any(not math.isfinite(w) or w<0 for w in args.consistency_weights):
        parser.error("--consistency-weights must be finite and nonnegative")
    if any(not math.isfinite(w) or not 0<w<=1 for w in args.reverse_weights):
        parser.error("--reverse-weights must be finite and in (0, 1]")
    if not 8<=args.max_length<=512:
        parser.error("--max-length must be between 8 and 512")
    torch.set_num_threads(args.threads)
    if args.predict:
        predict(args.predict,args.output,args.device,args.predict_batch_size)
    else:
        train(args.epochs,args.threads,args.device,args.batch_sizes,args.max_length,args.consistency_weights,tuple(dict.fromkeys(args.reverse_weights)))
