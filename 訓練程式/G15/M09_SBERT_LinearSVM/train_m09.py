"""M09 – Sentence-BERT + Linear SVM（DiCo-NLI Track 1 English）"""
from pathlib import Path
from itertools import product
import argparse
import json
import time
import warnings
import hashlib
import shutil
import torch
import sentence_transformers
from sentence_transformers import SentenceTransformer
model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2",
    trust_remote_code=False,
    model_kwargs={"use_safetensors": True}
)

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
from sklearn.svm import LinearSVC
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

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

# 與 M08 完全相同的 encoder、固定 revision 與特徵融合。
MODEL_ID="sentence-transformers/all-MiniLM-L6-v2"
MODEL_REVISION="c9745ed1d9f207416be6d2e6f8de32d1f16199bf"
EMBED_DIM=384
FEATURE_VERSION="sbert-u-v-diff-abs-product-v1"
CACHE=OUT/"cache"
# Dense sentence embeddings 與稀疏 TF-IDF 尺度不同，補測較小 C。
# 10 × 2 = 20 個不重複組合；其中 10 組初始 C 探查併入搜尋。
GRID = {
    "C": [0.001, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0],
    "class_weight": [None, "balanced"],
}
BASE=dict(class_weight=None)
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


def load_encoder(device):
    # 模型權重固定，不進行 fine-tuning。第一次執行須下載模型。
    model=SentenceTransformer(MODEL_ID,revision=MODEL_REVISION,device=device,
                              trust_remote_code=False)
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    if model.get_sentence_embedding_dimension()!=EMBED_DIM:
        raise ValueError("模型輸出向量維度與預期不符")
    return model


def digest_texts(df):
    # 快取依照實際文字內容、順序、模型版本與編碼設定辨識。
    # 不使用 pair_id、instance_id、label 進行語意特徵建模。
    payload={"model_id":MODEL_ID,"revision":MODEL_REVISION,
             "normalization":"l2","embedding_dtype":"float32",
             "text1":df.text1.tolist(),"text2":df.text2.tolist()}
    return hashlib.sha256(json.dumps(payload,ensure_ascii=False,separators=(",",":")).encode("utf-8")).hexdigest()


def validate_embeddings(u,v,n):
    return (u.shape==v.shape==(n,EMBED_DIM) and u.dtype==np.float32
            and v.dtype==np.float32 and np.isfinite(u).all() and np.isfinite(v).all())


def encode_pairs(df,split,batch_size,device,encoder_holder,use_cache=True):
    # 凍結的模型只看單一短語；重複短語僅編碼一次。
    # 官方 dev 在選好參數以後才呼叫此函式。
    signature=digest_texts(df)
    path=CACHE/f"{split}_embeddings.npz"
    CACHE.mkdir(parents=True,exist_ok=True)
    # M09 自己的 cache 優先，其次復用同層 M08 的相同 encoder cache。
    # 必須雜湊、維度、dtype、數值皆一致才採用；不依賴檔名假定內容。
    m08_cache=ROOT.parent/"M08_SBERT_LogisticRegression"/"outputs"/"cache"/path.name
    if use_cache:
        for candidate in [path,m08_cache]:
            if not candidate.exists():
                continue
            try:
                with np.load(candidate,allow_pickle=False) as cache:
                    u,v=cache["u"],cache["v"]
                    valid=(str(cache["signature"].item())==signature and
                           validate_embeddings(u,v,len(df)))
                if not valid:
                    print(f"Cache does not match current text/model: {candidate}",flush=True)
                    continue
                if candidate!=path:
                    shutil.copy2(candidate,path)
                    print(f"Reused M08 {split} embedding cache: {candidate}",flush=True)
                else:
                    print(f"Loaded M09 {split} embedding cache: {path}",flush=True)
                return u,v
            except (OSError,ValueError,KeyError):
                print(f"Invalid cache {candidate}; trying other options",flush=True)
    if encoder_holder.get("model") is None:
        encoder_holder["model"]=load_encoder(device)
    encoder=encoder_holder["model"]
    aa,bb=df.text1.tolist(),df.text2.tolist()
    unique=list(dict.fromkeys(aa+bb))
    indices={t:i for i,t in enumerate(unique)}
    print(f"Encoding {split}: {len(unique)} unique phrases, device={device}",flush=True)
    with torch.inference_mode():
        matrix=encoder.encode(unique,batch_size=batch_size,normalize_embeddings=True,
                              convert_to_numpy=True,show_progress_bar=True)
    matrix=np.asarray(matrix,dtype=np.float32)
    u=matrix[[indices[t] for t in aa]]
    v=matrix[[indices[t] for t in bb]]
    if not validate_embeddings(u,v,len(df)):
        raise ValueError("向量維度或數值無效")
    if use_cache:
        np.savez_compressed(path,u=u,v=v,signature=np.array(signature),
                            model_id=np.array(MODEL_ID),revision=np.array(MODEL_REVISION),
                            normalize=np.array("l2"),device=np.array(device),
                            sentence_transformers_version=np.array(sentence_transformers.__version__),
                            torch_version=np.array(str(torch.__version__)))
    return u,v


def fuse(u,v):
    # 固定 5 個語意向量區塊，保留順序與正負方向差。
    # u*v 是逐元素乘法；絕對差與乘積交換時不變，
    # 原始 u/v 及有號差 u-v 在交換後會變換。
    if u.shape!=v.shape or u.ndim!=2 or u.shape[1]!=EMBED_DIM:
        raise ValueError("embedding shape mismatch")
    return np.concatenate([u,v,u-v,np.abs(u-v),u*v],axis=1).astype(np.float64,copy=False)


def fit_svm(cfg, X, y):
    # LinearSVC 的 C 為錯分懲罰強度，C 越大通常正則化越弱。
    # 四分類採 One-vs-Rest；squared hinge loss，並非機率輸出。
    # max_iter 只是求解器迭代上限，不是深度學習 epoch。
    for limit in (20000, 100000):
        model = LinearSVC(
            C=cfg["C"], class_weight=cfg["class_weight"], penalty="l2",
            loss="squared_hinge", dual="auto", tol=1e-4,
            max_iter=limit, random_state=SEED,
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            model.fit(X, y)
        converged = not any(issubclass(w.category, ConvergenceWarning) for w in caught)
        if converged:
            return model, True
    return model, False


def metrics(y, pred):
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "weighted_f1": float(f1_score(y, pred, average="weighted", zero_division=0)),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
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


def plot_c_curve(df, name, title):
    df = df.sort_values("C")
    fig, ax = plt.subplots(figsize=(9,5))
    ax.plot(df.C, df.train_weighted_f1, "o-", color=BLUE, label="Train F1")
    ax.plot(df.C, df.val_weighted_f1, "o-", color=BROWN, label="Internal validation F1")
    valid = df[df.converged]
    if len(valid):
        top = valid.sort_values(["val_weighted_f1","C"], ascending=[False,True]).iloc[0]
        ax.axvline(top.C, color=GREEN, linestyle="--", label=f"Best on curve C={top.C:g}")
    ax.set(xscale="log", xlabel="C (log scale)", ylabel="Weighted F1", title=title, ylim=(0,1.05))
    ax.grid(alpha=.2)
    ax.legend(facecolor=BG)
    save_fig(fig, name)
    # 泛化差距單獨繪製，並保留完整數值於 CSV。
    fig, ax = plt.subplots(figsize=(9,4.5))
    ax.plot(df.C, df.train_weighted_f1 - df.val_weighted_f1, "o-", color=BROWN)
    ax.set(xscale="log", xlabel="C (log scale)", ylabel="Train F1 − Validation F1",
           title=title+" | Generalization Gap")
    ax.grid(alpha=.2)
    save_fig(fig, name.replace(".png","_gap.png"))


def train(device="auto",batch_size=64,no_cache=False):
    device=choose_device(device)
    encoder_holder={}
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

    # 冷凍 encoder 並未擬合資料。所有 train embeddings 只編碼一次，
    # ti/vi 固定分組索引用於切分；official dev 此時不生成 embeddings。
    u,v=encode_pairs(tr_full,"train",batch_size,device,encoder_holder,use_cache=not no_cache)
    Xfull=fuse(u,v)
    Xtr,Xval=Xfull[ti],Xfull[vi]
    print(f"Embedding dim={EMBED_DIM}, pair feature dim={Xfull.shape[1]}",flush=True)
    results=[]
    def evaluate_config(cfg,trial):
        start=time.perf_counter()
        model,converged=fit_svm(cfg,Xtr,tr.label.to_numpy())
        elapsed=time.perf_counter()-start
        tp,vp=model.predict(Xtr),model.predict(Xval)
        a,b=metrics(tr.label,tp),metrics(val.label,vp)
        consistency,_=directional(train_ref,val.instance_id,vp)
        row=dict(trial=trial,**cfg,converged=converged,
                 solver_iterations=int(model.n_iter_),fit_seconds=elapsed,
                 **{f"train_{k}":v for k,v in a.items()},
                 **{f"val_{k}":v for k,v in b.items()},
                 **{f"val_{k}":v for k,v in consistency.items()})
        row["f1_gap"]=a["weighted_f1"]-b["weighted_f1"]
        print(f"Trial {trial:02d}: C={cfg['C']:g}, class_weight={cfg['class_weight']} | "
              f"Train F1={a['weighted_f1']:.4f} Val F1={b['weighted_f1']:.4f} "
              f"converged={converged}",flush=True)
        return row

    # 先跑 baseline C 探索，再跑剩餘組合；初始探索結果直接納入 20 組網格。
    keys = list(GRID)
    def key(cfg):
        return tuple(cfg[k] for k in keys)
    probes = [dict(**BASE,C=c) for c in GRID["C"]]
    grid = [dict(zip(keys, values)) for values in product(*(GRID[k] for k in keys))]
    seen = set()
    ordered = []
    for cfg in probes+grid:
        if key(cfg) not in seen:
            seen.add(key(cfg))
            ordered.append(cfg)
    print(f"Unique hyperparameter combinations: {len(ordered)}")

    for i,cfg in enumerate(ordered,start=1):
        row = evaluate_config(cfg,i)
        results.append(row)
        pd.DataFrame(results).to_csv(TABLE/"search_results.csv", index=False)
        if i==len(probes):
            probe = pd.DataFrame(results)
            probe.to_csv(TABLE/"probe_c_curve.csv", index=False)
            plot_c_curve(probe,"01_probe_c_curve.png","M09 | Baseline C Sweep")

    # 主標準與 M01 一致：內部驗證 Weighted F1 最大。
    # 同分時以 HardCons、SoftCons 較高優先，再選較小 C。
    df = pd.DataFrame(results)
    ranked = df.sort_values(["converged","val_weighted_f1","val_hard_cons",
                             "val_soft_cons","C","trial"],
                            ascending=[False,False,False,False,True,True])
    ranked.to_csv(TABLE/"search_results_ranked.csv",index=False)
    valid = ranked[ranked.converged]
    if valid.empty:
        raise RuntimeError("所有組別均未收斂；請檢查求解器設定")
    best_id = int(valid.iloc[0].trial)
    winner = next(row for row in results if row["trial"]==best_id)
    cfg = {k:winner[k] for k in keys}
    (OUT/"best_config.json").write_text(json.dumps(winner,indent=2),encoding="utf-8")
    same=df[df.class_weight.fillna("None").eq(str(cfg["class_weight"]))]
    plot_c_curve(same,"02_best_setting_c_curve.png","M09 | Selected Class Weight")
    top=valid.head(10).iloc[::-1]
    fig,ax=plt.subplots(figsize=(9,5))
    bars=ax.barh([f"Trial {i}" for i in top.trial],top.val_weighted_f1,color=GREEN)
    ax.bar_label(bars,fmt="%.4f",padding=4)
    ax.set(xlim=(0,1.12),xlabel="Internal validation Weighted F1",
           title="M09 | Top 10 Converged Configurations")
    save_fig(fig,"03_top10_parameters.png")

    # 以完整官方 train 重新 fit 最佳 Linear SVM；此時才處理官方 dev。
    model,converged=fit_svm(cfg,Xfull,tr_full.label.to_numpy())
    if not converged:
        raise RuntimeError("最佳模型在完整訓練集未收斂，停止輸出")
    bundle={"classifier":model,"config":cfg,"model_id":MODEL_ID,"revision":MODEL_REVISION,
            "feature_version":FEATURE_VERSION,"embedding_dim":EMBED_DIM,
            "normalize_embeddings":True}
    joblib.dump(bundle,MODELS/"m09_sbert_svm.joblib")
    ud,vd=encode_pairs(dev,"dev",batch_size,device,encoder_holder,use_cache=not no_cache)
    Xdev=fuse(ud,vd)
    tp=model.predict(Xfull)
    pred=model.predict(Xdev)
    margins=model.decision_function(Xdev)

    # 平均絕對係數供五個語意向量區塊的分析，不代表因果重要性。
    blocks=["u: Premise","v: Hypothesis","u-v: Signed difference",
            "|u-v|: Abs difference","u*v: Product"]
    magnitude=np.abs(model.coef_).mean(axis=0).reshape(5,EMBED_DIM).mean(axis=1)
    coef=pd.DataFrame({"feature_block":blocks,"mean_abs_coefficient":magnitude})
    coef.to_csv(TABLE/"embedding_block_coefficients.csv",index=False)
    fig,ax=plt.subplots(figsize=(9,4.5))
    ax.barh(blocks,magnitude,color=GREEN)
    ax.invert_yaxis()
    ax.set(xlabel="Mean absolute coefficient",title="M09 | Embedding block coefficients")
    save_fig(fig,"07_embedding_block_coefficients.png")
    check_reference(dev,dev_ref)
    a,b=metrics(tr_full.label,tp),metrics(dev.label,pred)
    for df0,pr,ref,sco,name in [(tr_full,tp,train_ref,a,"train"),(dev,pred,dev_ref,b,"dev")]:
        d,detail=directional(ref,df0.instance_id,pr)
        sco.update(d)
        detail.to_csv(TABLE/f"{name}_consistency.csv",index=False)
    summary={"model":"M09_SBERT_LinearSVM","seed":SEED,
             "encoder":MODEL_ID,"revision":MODEL_REVISION,"embedding_dim":EMBED_DIM,
             "pair_feature_dim":5*EMBED_DIM,"requested_encoding_device":device,"sentence_transformers_version":sentence_transformers.__version__,
             "torch_version":str(torch.__version__),
             "best_config":winner,"train":a,"official_dev":b,
             "score_note":"Local SoftCons/HardCons, not official scorer",
             "margin_note":"LinearSVC decision_function values are not probabilities"}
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
    detail["correct"]=detail.label.eq(detail.prediction)
    for i,name in enumerate(model.classes_):
        detail[f"margin_{name}"]=margins[:,i]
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
    ax.set(xlabel="Predicted",ylabel="Gold",title="M09 | Development Confusion Matrix")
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
    ax.set_title("M09 | Final Metrics",pad=34)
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
    ax.set_title("M09 | Per-Class Development Metrics",pad=34)
    ax.legend(loc="lower center",bbox_to_anchor=(.5,1.01),ncol=3,frameon=False)
    save_fig(fig,"06_class_performance.png")
    print(json.dumps(summary,indent=2))
    print(f"Outputs: {OUT}")


def predict(path,destination,device="auto",batch_size=64):
    df=pd.read_csv(path,dtype=str,keep_default_na=False)
    if not set(["instance_id",*TEXT]).issubset(df.columns) or df.instance_id.duplicated().any():
        raise ValueError("測試 CSV 需唯一 instance_id、text1、text2")
    bundle=joblib.load(MODELS/"m09_sbert_svm.joblib")
    if (bundle["model_id"],bundle["revision"],bundle["feature_version"])!=(MODEL_ID,MODEL_REVISION,FEATURE_VERSION):
        raise ValueError("分類器與目前 encoder 或 feature version 不相符")
    u,v=encode_pairs(df,"test",batch_size,choose_device(device),{},use_cache=False)
    destination.parent.mkdir(parents=True,exist_ok=True)
    pd.DataFrame({"instance_id":df.instance_id,
                  "label":bundle["classifier"].predict(fuse(u,v))}).to_csv(destination,index=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--predict",type=Path)
    parser.add_argument("--output",type=Path,default=OUT/"test_submission.csv")
    parser.add_argument("--device",default="auto",help="auto, cpu, cuda, cuda:0")
    parser.add_argument("--batch-size",type=int,default=64)
    parser.add_argument("--no-cache",action="store_true",help="不讀寫或復用 embedding cache")
    args=parser.parse_args()
    if args.batch_size<1:
        parser.error("--batch-size must be positive")
    if args.predict:
        predict(args.predict,args.output,args.device,args.batch_size)
    else:
        train(args.device,args.batch_size,args.no_cache)
