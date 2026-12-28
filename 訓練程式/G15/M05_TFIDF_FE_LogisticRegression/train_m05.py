"""M05: TF-IDF + Feature Engineering + SGD Logistic Regression."""
from pathlib import Path
from itertools import product
import argparse
import json
import time
import re
from functools import lru_cache
from difflib import SequenceMatcher
from nltk.corpus import wordnet as wn
from scipy.sparse import csr_matrix, hstack
from sklearn.preprocessing import StandardScaler

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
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

# 2*2*3*2*2*2 = 96 個不同組合；首次 probe 屬於網格。
GRID = {
    "ngram_range": [(1, 1), (1, 2)],
    "min_df": [1, 2],
    "alpha": [5e-6, 1e-4, 1e-3],
    "eta0": [0.05, 0.1],
    "class_weight": [None, "balanced"],
    "feature_weight": [0.25, 1.0],
}
# 與 M01 第二次最佳化的主要設定一致，額外加入特徵權重。
BASE = dict(ngram_range=(1,1), min_df=2, alpha=5e-6, eta0=0.1,
            class_weight=None, feature_weight=0.25)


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


def make_vectorizer(cfg):
    # A、B 分開編碼；不使用 ID、pair_id 或任何反向樣本資訊。
    def tfidf():
        return TfidfVectorizer(
            lowercase=True, ngram_range=tuple(cfg["ngram_range"]),
            min_df=cfg["min_df"], sublinear_tf=True, norm="l2",
            token_pattern=r"(?u)\b\w+\b",
        )
    return ColumnTransformer(
        [("premise", tfidf(), "text1"), ("hypothesis", tfidf(), "text2")],
        sparse_threshold=1.0,
    )


# 英語詞彙特徵；固定規則，不依賴其他樣本、label 或 ID。
TOKEN_RE = re.compile(r"[a-z]+(?:'[a-z]+)?|[0-9]+(?:\.[0-9]+)?", re.I)
NEG = {"no","not","never","none","neither","nor","without","nobody","nothing","nowhere","cannot"}
QUANT = {"all","every","each","some","any","many","few","most","both","either","neither","several","only"}
STOP = set("a an the of to in on at for from by with as and or but is am are was were be been being have has had do does did that this these those it its he she they them we you i my your his her their our who which what".split()) | NEG | QUANT

def wordnet_ready():
    try:
        wn.ensure_loaded()
    except LookupError as exc:
        raise RuntimeError("缺少 WordNet，請執行 python -m nltk.downloader wordnet 後再試。") from exc

def tokens(s):
    return TOKEN_RE.findall(s.lower().replace("’","'"))

def ratio(a,b):
    return a/b if b else 0.0

def negative(t):
    return t in NEG or t.endswith("n't")

@lru_cache(maxsize=40000)
def lexical_senses(token):
    # 取每個 POS 最前 3 個候選詞義，限制多義詞噪音與運算成本。
    syns=set()
    for pos in (wn.NOUN,wn.VERB,wn.ADJ,wn.ADV):
        syns.update(wn.synsets(token,pos=pos)[:3])
    return frozenset(syns)

@lru_cache(maxsize=40000)
def hypernyms(token):
    # 收集最多 4 層上位詞；A 與 B 的順序會影響涵蓋率。
    out=set()
    for syn in lexical_senses(token):
        out.update(syn.closure(lambda s:s.hypernyms()+s.instance_hypernyms(),depth=4))
    return frozenset(out)

@lru_cache(maxsize=40000)
def antonyms(token):
    out=set()
    for syn in lexical_senses(token):
        for lemma in syn.lemmas():
            out.update(a.synset() for a in lemma.antonyms())
    return frozenset(out)

def lexical_coverage(src,dst,relation):
    # src 中每個有關係的 token 只記一次，以 src 長度作分母。
    target={s for word in dst for s in lexical_senses(word)}
    return ratio(sum(bool(relation(w)&target) for w in src),len(src))

def pair_features(a,b):
    ta,tb=tokens(a),tokens(b)
    sa,sb=set(ta),set(tb)
    i=len(sa&sb); u=len(sa|sb)
    ca={t for t in sa if t.isalpha() and t not in STOP}
    cb={t for t in sb if t.isalpha() and t not in STOP}
    nc_a=sum(negative(t) for t in ta); nc_b=sum(negative(t) for t in tb)
    qa,qb=set(ta)&QUANT,set(tb)&QUANT
    na={t for t in ta if t[0].isdigit()}
    nb={t for t in tb if t[0].isdigit()}
    # 字串相似度取雙向平均，避免 SequenceMatcher 的順序差異。
    seq=(SequenceMatcher(None,a.lower(),b.lower(),autojunk=False).ratio()+
         SequenceMatcher(None,b.lower(),a.lower(),autojunk=False).ratio())/2
    return {
        "tokens_a":len(ta),"tokens_b":len(tb),"tokens_diff":len(ta)-len(tb),
        "tokens_abs_diff":abs(len(ta)-len(tb)),
        "tokens_ratio_a_b":ratio(len(ta),max(1,len(tb))),
        "tokens_ratio_b_a":ratio(len(tb),max(1,len(ta))),
        "chars_a":len(a),"chars_b":len(b),"chars_diff":len(a)-len(b),
        "word_overlap_count":i,"jaccard":ratio(i,u),
        "dice":ratio(2*i,len(sa)+len(sb)),
        "coverage_a_in_b":ratio(i,len(sa)),"coverage_b_in_a":ratio(i,len(sb)),
        "a_only":len(sa-sb),"b_only":len(sb-sa),
        "content_overlap":ratio(len(ca&cb),len(ca|cb)),
        "content_a_in_b":ratio(len(ca&cb),len(ca)),
        "content_b_in_a":ratio(len(ca&cb),len(cb)),
        "character_similarity":seq,
        "exact_normalized_match":int(ta==tb and bool(ta)),
        "negation_a":nc_a,"negation_b":nc_b,"negation_diff":nc_a-nc_b,
        "negation_mismatch":int(bool(nc_a)!=bool(nc_b)),
        "quantifier_a":len(qa),"quantifier_b":len(qb),"quantifier_mismatch":int(qa!=qb),
        "number_a":len(na),"number_b":len(nb),"number_overlap":len(na&nb),
        "number_mismatch":int(na!=nb),
        "wordnet_synonym_a_b":lexical_coverage(ca,cb,lexical_senses),
        "wordnet_synonym_b_a":lexical_coverage(cb,ca,lexical_senses),
        "wordnet_hypernym_a_b":lexical_coverage(ca,cb,hypernyms),
        "wordnet_hypernym_b_a":lexical_coverage(cb,ca,hypernyms),
        "wordnet_antonym_a_b":lexical_coverage(ca,cb,antonyms),
        "wordnet_antonym_b_a":lexical_coverage(cb,ca,antonyms),
    }

def raw_features(df):
    return pd.DataFrame([pair_features(a,b) for a,b in zip(df.text1,df.text2)],index=df.index)

def shared_vectorizer(cfg):
    # cosine 必須使用同一詞彙空間；只在當輪訓練資料擬合。
    return TfidfVectorizer(lowercase=True,ngram_range=tuple(cfg["ngram_range"]),
           min_df=cfg["min_df"],sublinear_tf=True,norm="l2",token_pattern=r"(?u)\b\w+\b")

def add_cosine(df,raw,shared):
    a=shared.transform(df.text1)
    b=shared.transform(df.text2)
    result=raw.copy()
    result["tfidf_cosine"]=np.asarray(a.multiply(b).sum(axis=1)).ravel()
    return result

def fit_features(df,raw,cfg):
    v=make_vectorizer(cfg)
    text=csr_matrix(v.fit_transform(df[TEXT]))
    shared=shared_vectorizer(cfg)
    shared.fit(pd.concat([df.text1,df.text2],ignore_index=True))
    fe=add_cosine(df,raw,shared)
    scaler=StandardScaler()
    normalized=scaler.fit_transform(fe)
    state={"vectorizer":v,"shared":shared,"scaler":scaler,"feature_names":fe.columns.tolist()}
    return text,normalized,fe,state

def transform_features(df,raw,state):
    text=csr_matrix(state["vectorizer"].transform(df[TEXT]))
    fe=add_cosine(df,raw,state["shared"])[state["feature_names"]]
    return text,state["scaler"].transform(fe),fe

def fuse(text,fe,weight):
    # 以 sqrt(feature_count) 修正特徵數量；權重控制相對 TF-IDF 的影響。
    return hstack([text,csr_matrix(fe*(weight/np.sqrt(fe.shape[1])))],format="csr")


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
               title=f"M05 | {prefix.replace('_', ' ').title()} - {title}")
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


def main():
    wordnet_ready()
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

    # 只從文字抽取特徵；WordNet 是外部英文詞彙知識，不用 PhrasIS。
    print("Extracting lexical and directional features...",flush=True)
    raw_tr,raw_val=raw_features(tr),raw_features(val)
    print(f"Engineered features: {raw_tr.shape[1]+1}",flush=True)
    train_ref=read_data("train","reference")
    if not np.array_equal(train_ref.set_index("instance_id").loc[train.instance_id,"label"].to_numpy(),train.label.to_numpy()):
        raise ValueError("訓練 reference 與 participant 標籤不一致")
    val_ref=train_ref[train_ref.instance_id.isin(val.instance_id)]
    cache={}
    def matrices(cfg):
        key=(tuple(cfg["ngram_range"]),cfg["min_df"])
        if key not in cache:
            t,ft,_,state=fit_features(tr,raw_tr,cfg)
            v,fv,_=transform_features(val,raw_val,state)
            cache[key]=(t,ft,v,fv)
        t,ft,v,fv=cache[key]
        return fuse(t,ft,cfg["feature_weight"]), fuse(v,fv,cfg["feature_weight"])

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
        Xtr,Xval=matrices(cfg)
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
           title="M05 | Top 10 Hyperparameter Trials")
    save_plot(fig, "03_top10_parameters.png")

    # 最佳參數與輪數用完整官方訓練資料重新 fit；此時才轉換官方 dev。
    raw_full=raw_features(train)
    text_full,fe_full,rawfull,state=fit_features(train,raw_full,cfg)
    text_dev,fe_dev,rawdev=transform_features(dev,raw_features(dev),state)
    Xfull=fuse(text_full,fe_full,cfg["feature_weight"])
    Xdev=fuse(text_dev,fe_dev,cfg["feature_weight"])
    # 保存原始人工特徵，ID 僅供輸出與錯誤分析。
    for df,fe,name in [(train,rawfull,"train"),(dev,rawdev,"dev")]:
        output=fe.copy()
        output.insert(0,"instance_id",df.instance_id.to_numpy())
        output.to_csv(TABLE/f"{name}_engineered_features.csv",index=False)
    yfull=train.label.to_numpy()
    model=make_classifier(cfg)
    rng=np.random.default_rng(SEED)
    w=weights(yfull,cfg)
    for epoch in range(1,best_epoch+1):
        step(model,Xfull,yfull,w,rng)
        print(f"Final refit epoch {epoch}/{best_epoch}",flush=True)
    bundle={**state,"classifier":model,"config":cfg,"feature_weight":cfg["feature_weight"],
            "best_epoch":best_epoch}
    joblib.dump(bundle,MODELS/"m05_feature_lr.joblib")

    # 係數絕對值乘上標準化後的特徵權重，解釋每一標準差變動的係數大小。
    names=state["feature_names"]
    magnitude=np.abs(model.coef_[:,-len(names):]).mean(axis=0)
    magnitude*=cfg["feature_weight"]/np.sqrt(len(names))
    importance=pd.DataFrame({"feature":names,"mean_abs_standardized_coefficient":magnitude})
    importance=importance.sort_values("mean_abs_standardized_coefficient",ascending=False)
    importance.to_csv(TABLE/"engineered_feature_coefficients.csv",index=False)
    top_fe=importance.head(12).iloc[::-1]
    fig,ax=plt.subplots(figsize=(9,5.5))
    ax.barh(top_fe.feature,top_fe.mean_abs_standardized_coefficient,color=GREEN)
    ax.set(xlabel="Mean absolute coefficient per standardized feature",title="M05 | Top engineered feature coefficients")
    save_plot(fig,"06_engineered_feature_coefficients.png")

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
    summary = {"model":"M05_TFIDF_FE_LogisticRegression","engineered_feature_count":len(names),"wordnet_version":wn.get_version(),"selected_trial": winner, "train": train_score, "official_dev": dev_score,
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
    ax.set(xlabel="Predicted", ylabel="Gold", title="M05 | Official Development Confusion Matrix")
    fig.colorbar(im, ax=ax)
    save_plot(fig, "04_confusion_matrix.png")

    keys = ["accuracy", "weighted_f1", "macro_f1", "soft_cons", "hard_cons"]
    fig, ax = plt.subplots(figsize=(9, 5))
    vals = [dev_score[k] for k in keys]
    bars = ax.bar(["Accuracy", "Weighted F1", "Macro F1", "SoftCons", "HardCons"],
                  vals, color=[BLUE,GREEN,BROWN,BLUE,GREEN])
    ax.bar_label(bars, labels=[f"{v:.2%}" for v in vals], padding=4)
    ax.set(ylim=(0,1.14), ylabel="Score", title="M05 | Final Development Metrics")
    save_plot(fig, "05_final_metrics.png")
    print(json.dumps(summary, indent=2))
    print("Saved:", OUT)


def predict(input_path, output_path):
    df = pd.read_csv(input_path, dtype=str, keep_default_na=False)
    if not {"instance_id", *TEXT}.issubset(df.columns) or df.instance_id.duplicated().any():
        raise ValueError("測試資料需要唯一 instance_id，以及 text1、text2")
    wordnet_ready()
    bundle=joblib.load(MODELS/"m05_feature_lr.joblib")
    text,fe,_=transform_features(df,raw_features(df),bundle)
    X=fuse(text,fe,bundle["feature_weight"])
    output_path.parent.mkdir(parents=True,exist_ok=True)
    pd.DataFrame({"instance_id":df.instance_id,
                  "label":bundle["classifier"].predict(X)}).to_csv(output_path,index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--predict", type=Path)
    parser.add_argument("--output", type=Path, default=OUT / "test_submission.csv")
    args = parser.parse_args()
    if args.predict:
        predict(args.predict, args.output)
    else:
        main()
