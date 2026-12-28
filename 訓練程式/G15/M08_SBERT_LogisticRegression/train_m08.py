"""M08: Sentence-BERT + SGD Logistic Regression (DiCo-NLI Track 1 English)."""
from pathlib import Path
from itertools import product
import argparse
import json
import time
import hashlib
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
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import (
    accuracy_score, f1_score, log_loss, classification_report, confusion_matrix,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.utils.class_weight import compute_sample_weight

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = ROOT / "outputs"
FIG = OUT / "figures"
TABLE = OUT / "tables"
MODELS = OUT / "models"
SEED = 42
MAX_EPOCHS = 80
TEXT = ["text1", "text2"]
LABELS = np.array(sorted(["EQUIVALENCE", "FORWARD_ENTAILMENT",
                          "BACKWARD_ENTAILMENT", "NEGATIVE_OTHER"]))
REV = {"EQUIVALENCE": "EQUIVALENCE", "FORWARD_ENTAILMENT": "BACKWARD_ENTAILMENT",
       "BACKWARD_ENTAILMENT": "FORWARD_ENTAILMENT"}

# 米色圖表，與 M01 基準版本維持一致。
BG = "#F5EFE2"
BLUE, GREEN, BROWN, INK = "#567787", "#658574", "#B78352", "#3D352C"
plt.rcParams.update({
    "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
    "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK,
    "ytick.color": INK, "axes.edgecolor": "#C9BDA9",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.titleweight": "bold", "font.size": 11,
})

# 冷凍英文 Sentence-BERT。固定模型版本，第一回需要 Hugging Face 下載。
MODEL_ID="sentence-transformers/all-MiniLM-L6-v2"
MODEL_REVISION="c9745ed1d9f207416be6d2e6f8de32d1f16199bf"
EMBED_DIM=384
FEATURE_VERSION="sbert-u-v-diff-abs-product-v1"
CACHE=OUT/"cache"
# 4 × 3 × 2 = 24 組；初始 probe 包含在網格中。
GRID = {
    "alpha": [5e-6, 1e-5, 1e-4, 1e-3],
    "eta0": [0.01, 0.05, 0.1],
    "class_weight": [None, "balanced"],
}
BASE = dict(alpha=5e-6,eta0=0.1,class_weight=None)


def read_data(split, kind="participant_labeled"):
    # 同時接受官方原名以及下載後的 (1) 後綴。
    name = f"dico_nli_{split}_track1_{kind}"
    candidates = [DATA / f"{name}.csv", DATA / f"{name}(1).csv"]
    path = next((p for p in candidates if p.exists()), None)
    if path is None:
        raise FileNotFoundError(f"請將 {name}.csv 放到 {DATA}")
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    if df.instance_id.duplicated().any():
        raise ValueError(f"重複 ID：{path}")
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
    if use_cache and path.exists():
        try:
            with np.load(path,allow_pickle=False) as cache:
                u,v=cache["u"],cache["v"]
                if str(cache["signature"].item())==signature and validate_embeddings(u,v,len(df)):
                    print(f"Loaded {split} embedding cache: {path}",flush=True)
                    return u,v
        except (OSError,ValueError,KeyError):
            print(f"Invalid cache {path}; regenerating",flush=True)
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


def make_classifier(cfg):
    # SGDClassifier(log_loss) 是線性邏輯分類器，支援 partial_fit。
    # 平衡權重由 sample_weight 計算，避免 partial_fit 不支援 balanced 的限制。
    return SGDClassifier(
        loss="log_loss", penalty="l2", alpha=cfg["alpha"],
        learning_rate="constant", eta0=cfg["eta0"],
        shuffle=False, random_state=SEED,
    )


def weights(y, cfg):
    return (compute_sample_weight("balanced", y)
            if cfg["class_weight"] == "balanced" else np.ones(len(y)))


def step(model, X, y, w, rng):
    # 每個 epoch 隨機洗牌，一次遍歷全部訓練樣本。
    idx = rng.permutation(len(y))
    model.partial_fit(X[idx], y[idx], classes=LABELS, sample_weight=w[idx])


def scores(model, X, y):
    prob = model.predict_proba(X)
    pred = model.predict(X)
    return {
        "loss": float(log_loss(y, prob, labels=model.classes_)),
        "accuracy": float(accuracy_score(y, pred)),
        "weighted_f1": float(f1_score(y, pred, average="weighted", zero_division=0)),
    }


def detect_overfit(history, delta=0.01, consecutive=5):
    """啟發式警訊：驗證 loss 比先前最低點高 delta，
    同時訓練 loss 低於該最低點時的訓練 loss，連續成立 5 輪。
    回傳第一輪警訊；若未觀察到則回傳 None。"""
    best_loss = float("inf")
    train_at_best = float("inf")
    streak = 0
    for row in history:
        if row["val_loss"] < best_loss:
            best_loss = row["val_loss"]
            train_at_best = row["train_loss"]
            streak = 0
        elif (row["val_loss"] > best_loss + delta
              and row["train_loss"] < train_at_best):
            streak += 1
            if streak >= consecutive:
                return row["epoch"] - consecutive + 1
        else:
            streak = 0
    return None


def run_trial(cfg, Xtr, Xval, ytr, yval):
    model = make_classifier(cfg)
    rng = np.random.default_rng(SEED)
    w = weights(ytr, cfg)
    history = []
    best = None
    for epoch in range(1, MAX_EPOCHS + 1):
        step(model, Xtr, ytr, w, rng)
        a, b = scores(model, Xtr, ytr), scores(model, Xval, yval)
        row = {"epoch": epoch, **{f"train_{k}": v for k, v in a.items()},
               **{f"val_{k}": v for k, v in b.items()}}
        history.append(row)

        # Weighted F1 優先；同分時選驗證 loss 較低的模型。
        key = (row["val_weighted_f1"], -row["val_loss"])
        if best is None or key > best[0]:
            best = (key, row.copy())
            best_pred = model.predict(Xval).copy()

    return history, best[1], detect_overfit(history), best_pred


def save_plot(fig, name):
    fig.savefig(FIG / name, dpi=220, bbox_inches="tight", facecolor=BG, pad_inches=.2)
    plt.close(fig)


def plot_history(history, best_epoch, overfit_epoch, prefix):
    df = pd.DataFrame(history)
    for metric, title in [("loss", "Log Loss"), ("weighted_f1", "Weighted F1"),
                          ("accuracy", "Accuracy")]:
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.plot(df.epoch, df[f"train_{metric}"], color=BLUE, lw=2, label="Train")
        ax.plot(df.epoch, df[f"val_{metric}"], color=BROWN, lw=2, label="Internal validation")
        ax.axvline(best_epoch, color=GREEN, linestyle="--", label=f"Selected epoch {best_epoch}")
        if overfit_epoch is not None:
            ax.axvspan(overfit_epoch, df.epoch.max(), color="#B78352", alpha=.12,
                       label=f"Overfit warning {overfit_epoch}")
        ax.set(xlabel="Epoch", ylabel=title,
               title=f"M08 | {prefix.replace('_', ' ').title()} - {title}")
        ax.grid(alpha=.2)
        ax.legend(facecolor=BG)
        save_plot(fig, f"{prefix}_{metric}.png")


def paired_metrics(reference, prediction):
    # 僅用於最終評分，不讓反向配對 ID 介入預測。
    gold = reference.set_index("instance_id")
    pred = prediction.set_index("instance_id")["label"]
    if set(gold.index) != set(pred.index):
        raise ValueError("參考與預測 ID 不一致")
    seen, rows = set(), []
    for i, row in gold.iterrows():
        if row.label not in REV:
            continue
        j = row.reverse_pair_id
        if j not in gold.index or j == i or gold.loc[j, "reverse_pair_id"] != i:
            raise ValueError(f"反向配對資料不完整：{i}")
        if gold.loc[j, "label"] != REV[row.label]:
            raise ValueError(f"反向標籤不一致：{i}")
        key = frozenset([i, j])
        if key in seen:
            continue
        seen.add(key)
        soft = int(pred[i] in REV and REV[pred[i]] == pred[j])
        hard = int(pred[i] == row.label and pred[j] == gold.loc[j, "label"])
        rows.append(dict(instance_id=i, reverse_pair_id=j, soft=soft, hard=hard))
    if not rows:
        raise ValueError("沒有可逆配對")
    pairs = pd.DataFrame(rows)
    return float(pairs.soft.mean()), float(pairs.hard.mean()), pairs


def main(device="auto",batch_size=64,no_cache=False):
    device=choose_device(device)
    encoder_holder={}
    for folder in (OUT, FIG, TABLE, MODELS):
        folder.mkdir(parents=True, exist_ok=True)
    train = read_data("train")
    dev = read_data("dev")
    for df in (train, dev):
        if not df.label.isin(LABELS).all():
            raise ValueError("資料有未知標籤")
        if not df.pair_id.astype(bool).all():
            raise ValueError("資料缺少 pair_id")
    if set(train.pair_id) & set(dev.pair_id):
        raise ValueError("官方 train/dev 來源配對重疊")

    # 僅由官方 train 切一個約 80/20 的分組驗證集。
    # pair_id 只用於切分，避免原始與反向樣本流入不同集合。
    split = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    ti, vi = next(split.split(train[TEXT], train.label, groups=train.pair_id))
    tr, val = train.iloc[ti].copy(), train.iloc[vi].copy()
    if set(tr.pair_id) & set(val.pair_id):
        raise ValueError("內部驗證切分有配對洩漏")
    ytr, yval = tr.label.to_numpy(), val.label.to_numpy()
    if set(ytr) != set(LABELS) or set(yval) != set(LABELS):
        raise ValueError("內部切分缺少某個類別")
    pd.concat([tr[["instance_id"]].assign(split="train"),
               val[["instance_id"]].assign(split="validation")]).to_csv(
        TABLE / "internal_split.csv", index=False)
    print(f"Internal train={len(tr)}, internal validation={len(val)}, official dev={len(dev)}")

    # Frozen encoder 不從官方 train 學參數，先取得全部 train embeddings。
    # 內部 train/validation 仍依固定 group split 分別使用，不使用 official dev。
    u,v=encode_pairs(train,"train",batch_size,device,encoder_holder,use_cache=not no_cache)
    Xfull=fuse(u,v)
    Xtr,Xval=Xfull[ti],Xfull[vi]
    print(f"Embedding dim={EMBED_DIM}; pair feature dim={Xfull.shape[1]}",flush=True)
    train_ref=read_data("train","reference")
    if not np.array_equal(train_ref.set_index("instance_id").loc[train.instance_id,"label"].to_numpy(),train.label.to_numpy()):
        raise ValueError("訓練 reference 與 participant 標籤不一致")
    val_ref=train_ref[train_ref.instance_id.isin(val.instance_id)]

    keys=list(GRID)
    combos=[dict(zip(keys,values)) for values in product(*(GRID[k] for k in keys))]
    ordered,seen=[],set()
    for cfg in [BASE]+combos:
        key=tuple(cfg[k] for k in keys)
        if key not in seen:
            seen.add(key)
            ordered.append(cfg)
    print(f"Unique parameter combinations: {len(ordered)}",flush=True)
    results,all_history=[],[]
    start=time.perf_counter()
    for index,cfg in enumerate(ordered,start=1):
        hist,best,overfit,best_pred=run_trial(cfg,Xtr,Xval,ytr,yval)
        val_prediction=pd.DataFrame({"instance_id":val.instance_id,"label":best_pred})
        soft,hard,pairs=paired_metrics(val_ref,val_prediction)
        result={"trial":index,**cfg,"best_epoch":best["epoch"],
                **{k:v for k,v in best.items() if k!="epoch"},
                "val_soft_cons":soft,"val_hard_cons":hard,"val_reversible_pairs":len(pairs),
                "overfit_warning_epoch":overfit,"epochs_run":len(hist)}
        results.append(result)
        all_history.extend({"trial":index,**r} for r in hist)
        print(f"[{index:02d}/{len(ordered)}] F1={best['val_weighted_f1']:.4f}, epoch={best['epoch']}, params={cfg}",flush=True)
        pd.DataFrame(results).to_csv(TABLE/"search_results.csv",index=False)
        pd.DataFrame(all_history).to_csv(TABLE/"all_epoch_history.csv",index=False)
        if index==1:
            pd.DataFrame(hist).to_csv(TABLE/"probe_history.csv",index=False)
            (OUT/"probe_summary.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
            plot_history(hist,best["epoch"],overfit,"01_probe")

    ranked = sorted(results, key=lambda r: (-r["val_weighted_f1"], r["val_loss"], r["trial"]))
    winner = ranked[0]
    pd.DataFrame(ranked).to_csv(TABLE / "search_results_ranked.csv", index=False)
    cfg = {k: winner[k] for k in GRID}
    best_epoch = winner["best_epoch"]
    selected_history = [r for r in all_history if r["trial"] == winner["trial"]]
    plot_history(selected_history, best_epoch, winner["overfit_warning_epoch"], "02_best_trial")
    (OUT / "best_config.json").write_text(json.dumps({
        **winner, "search_seconds": time.perf_counter() - start
    }, indent=2), encoding="utf-8")

    top = pd.DataFrame(ranked[:10]).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.barh([f"Trial {i}" for i in top.trial], top.val_weighted_f1, color=GREEN)
    ax.bar_label(bars, fmt="%.4f", padding=4)
    ax.set(xlim=(0, 1.12), xlabel="Internal validation Weighted F1",
           title="M08 | Top 10 Hyperparameter Trials")
    save_plot(fig, "03_top10_parameters.png")

    # 最佳參數與最佳 Epoch 重新訓練全量官方 train。
    # official dev 的 embeddings 只在模型已選定後生成。
    ud,vd=encode_pairs(dev,"dev",batch_size,device,encoder_holder,use_cache=not no_cache)
    Xdev=fuse(ud,vd)
    yfull=train.label.to_numpy()
    model=make_classifier(cfg)
    rng=np.random.default_rng(SEED)
    w=weights(yfull,cfg)
    for epoch in range(1,best_epoch+1):
        step(model,Xfull,yfull,w,rng)
        print(f"Final refit epoch {epoch}/{best_epoch}",flush=True)
    # 保留固定 encoder 版本及特徵融合方式，分類器不包含可重新下載的 encoder 權重。
    bundle={"classifier":model,"config":cfg,"model_id":MODEL_ID,"revision":MODEL_REVISION,
            "feature_version":FEATURE_VERSION,"embedding_dim":EMBED_DIM,"best_epoch":best_epoch,
            "normalize_embeddings":True}
    joblib.dump(bundle,MODELS/"m08_sbert_lr.joblib")

    # 各語意區塊的平均絕對係數，供分析（不代表因果重要性）。
    blocks=["u: Premise","v: Hypothesis","u-v: Signed difference",
            "|u-v|: Abs difference","u*v: Product"]
    magnitude=np.abs(model.coef_).mean(axis=0).reshape(5,EMBED_DIM).mean(axis=1)
    coef=pd.DataFrame({"feature_block":blocks,"mean_abs_coefficient":magnitude})
    coef.to_csv(TABLE/"embedding_block_coefficients.csv",index=False)
    fig,ax=plt.subplots(figsize=(9,4.5))
    ax.barh(blocks,magnitude,color=GREEN)
    ax.invert_yaxis()
    ax.set(xlabel="Mean absolute coefficient",title="M08 | Embedding block coefficients")
    save_plot(fig,"06_embedding_block_coefficients.png")

    pred=model.predict(Xdev)
    prob=model.predict_proba(Xdev)
    prediction = pd.DataFrame({"instance_id": dev.instance_id, "label": pred})
    template = read_data("dev", "submission_template")
    if set(template.instance_id) != set(prediction.instance_id):
        raise ValueError("提交模板 ID 不一致")
    prediction = template[["instance_id"]].merge(prediction, on="instance_id", validate="one_to_one")
    prediction.to_csv(OUT / "dev_submission.csv", index=False)
    ref = read_data("dev", "reference")
    if not np.array_equal(ref.set_index("instance_id").loc[dev.instance_id, "label"].to_numpy(),
                          dev.label.to_numpy()):
        raise ValueError("參考與 participant 標籤不一致")
    soft, hard, pairs = paired_metrics(ref, prediction)
    pairs.to_csv(TABLE / "dev_consistency.csv", index=False)

    dev_score = scores(model, Xdev, dev.label.to_numpy())
    dev_score.update(macro_f1=float(f1_score(dev.label, pred, average="macro", zero_division=0)),
                     soft_cons=soft, hard_cons=hard, reversible_pairs=len(pairs))
    train_score = scores(model, Xfull, yfull)
    train_pred=model.predict(Xfull)
    st,ht,pt=paired_metrics(train_ref,pd.DataFrame({"instance_id":train.instance_id,"label":train_pred}))
    train_score.update(macro_f1=float(f1_score(yfull,train_pred,average="macro",zero_division=0)),
                       soft_cons=st,hard_cons=ht,reversible_pairs=len(pt))
    pt.to_csv(TABLE/"train_consistency.csv",index=False)
    summary = {"model":"M08_SBERT_LogisticRegression","encoder":MODEL_ID,"revision":MODEL_REVISION,"embedding_dim":EMBED_DIM,"pair_feature_dim":5*EMBED_DIM,"encoding_device":device,"sentence_transformers_version":sentence_transformers.__version__,"torch_version":str(torch.__version__),"selected_trial": winner, "train": train_score, "official_dev": dev_score,
               "scoring_note": "SoftCons/HardCons: local implementation; not official scorer"}
    (OUT / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    pd.DataFrame({"train": train_score, "official_dev": dev_score}).to_csv(TABLE / "final_metrics.csv")
    report = pd.DataFrame(classification_report(dev.label, pred, labels=LABELS,
                    output_dict=True, zero_division=0)).T
    report.to_csv(TABLE / "classification_report.csv")
    detail = dev[["instance_id", "text1", "text2", "label"]].copy()
    detail["prediction"] = pred
    detail["correct"] = detail.label == detail.prediction
    for j, label in enumerate(model.classes_):
        detail[f"prob_{label}"] = prob[:, j]
    detail.to_csv(TABLE / "dev_predictions.csv", index=False)
    detail.loc[~detail.correct].to_csv(TABLE / "dev_errors.csv", index=False)

    short = {"BACKWARD_ENTAILMENT":"Backward", "EQUIVALENCE":"Equivalence",
             "FORWARD_ENTAILMENT":"Forward", "NEGATIVE_OTHER":"Other"}
    cm = confusion_matrix(dev.label, pred, labels=LABELS)
    pd.DataFrame(cm, index=LABELS, columns=LABELS).to_csv(TABLE / "confusion_matrix.csv")
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, cmap=LinearSegmentedColormap.from_list("beige", [BG, GREEN, "#243E45"]))
    for i in range(4):
        for j in range(4):
            ax.text(j, i, str(cm[i,j]), ha="center", va="center",
                    color="white" if cm[i,j] > cm.max()*.55 else INK)
    ax.set_xticks(range(4), [short[x] for x in LABELS], rotation=20, ha="right")
    ax.set_yticks(range(4), [short[x] for x in LABELS])
    ax.set(xlabel="Predicted", ylabel="Gold", title="M08 | Official Development Confusion Matrix")
    fig.colorbar(im, ax=ax)
    save_plot(fig, "04_confusion_matrix.png")

    keys = ["accuracy", "weighted_f1", "macro_f1", "soft_cons", "hard_cons"]
    fig, ax = plt.subplots(figsize=(9, 5))
    vals = [dev_score[k] for k in keys]
    bars = ax.bar(["Accuracy", "Weighted F1", "Macro F1", "SoftCons", "HardCons"],
                  vals, color=[BLUE,GREEN,BROWN,BLUE,GREEN])
    ax.bar_label(bars, labels=[f"{v:.2%}" for v in vals], padding=4)
    ax.set(ylim=(0,1.14), ylabel="Score", title="M08 | Final Development Metrics")
    save_plot(fig, "05_final_metrics.png")
    print(json.dumps(summary, indent=2))
    print("Saved:", OUT)


def predict(input_path,output_path,device="auto",batch_size=64):
    df=pd.read_csv(input_path,dtype=str,keep_default_na=False)
    if not {"instance_id",*TEXT}.issubset(df.columns) or df.instance_id.duplicated().any():
        raise ValueError("測試資料需要唯一 instance_id，以及 text1、text2")
    bundle=joblib.load(MODELS/"m08_sbert_lr.joblib")
    if (bundle["model_id"],bundle["revision"],bundle["feature_version"])!=(MODEL_ID,MODEL_REVISION,FEATURE_VERSION):
        raise ValueError("分類器與目前 encoder 或 feature version 不相符")
    u,v=encode_pairs(df,"test",batch_size,choose_device(device),{},use_cache=False)
    X=fuse(u,v)
    output_path.parent.mkdir(parents=True,exist_ok=True)
    pd.DataFrame({"instance_id":df.instance_id,
                  "label":bundle["classifier"].predict(X)}).to_csv(output_path,index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--predict", type=Path)
    parser.add_argument("--output", type=Path, default=OUT / "test_submission.csv")
    parser.add_argument("--device",default="auto",help="auto, cpu, cuda, cuda:0")
    parser.add_argument("--batch-size",type=int,default=64)
    parser.add_argument("--no-cache",action="store_true",help="不讀取或寫入資料集 embedding cache")
    args = parser.parse_args()
    if args.batch_size<1:
        parser.error("--batch-size must be positive")
    if args.predict:
        predict(args.predict,args.output,args.device,args.batch_size)
    else:
        main(args.device,args.batch_size,args.no_cache)
