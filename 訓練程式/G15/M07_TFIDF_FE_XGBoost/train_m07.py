"""M07 – TF-IDF + Feature Engineering + XGBoost（DiCo-NLI Track 1 English）"""
from pathlib import Path
from itertools import product
import argparse
import json
import time
import re
from functools import lru_cache
from difflib import SequenceMatcher
from nltk.corpus import wordnet as wn

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from xgboost import XGBClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix, log_loss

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

# 2 × 2 × 3 × 2 × 2 = 48 個不同組合。
GRID = {
    "ngram_range": [(1, 1), (1, 2)],
    "min_df": [1, 2],
    "max_depth": [2, 4, 6],
    "learning_rate": [0.05, 0.1],
    "reg_lambda": [1.0, 5.0],
}
# 探查組以 M04 最佳參數為起點，另加入 39 個人工特徵。
BASE = dict(ngram_range=(1, 1), min_df=2, max_depth=6,
            learning_rate=0.1, reg_lambda=1.0)
MAX_ROUNDS = 300
CHECKPOINT_STEP = 10
THREADS = 4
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


def make_vectorizer(cfg):
    # 與 M01 相同：分開編碼前提和假設，保留順序及否定詞。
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


def explicit_numeric_csr(fe):
    # XGBoost 對 CSR 中未儲存的元素當作 missing。人工特徵的 0
    # 本身可能有意義（例如沒有否定詞），所以全部明確儲存，包括零。
    values=np.asarray(fe,dtype=np.float32)
    if not np.isfinite(values).all():
        raise ValueError("人工特徵含 NaN / Inf")
    n,m=values.shape
    idx=np.tile(np.arange(m,dtype=np.int32),n)
    ptr=np.arange(0,(n+1)*m,m,dtype=np.int64)
    return csr_matrix((values.ravel(),idx,ptr),shape=(n,m))


def fuse(text,fe):
    # 決策樹不需要線性分類器的 StandardScaler、feature_weight。
    # 明確保留人工特徵 0，稀疏 TF-IDF 的原本儲存方式則與 M04 相同。
    block=explicit_numeric_csr(fe)
    result=hstack([csr_matrix(text),block],format="csr")
    if result.nnz != text.nnz+block.nnz:
        raise RuntimeError("拼接時人工特徵的明確零值未保留")
    return result


def fit_features(df,raw,cfg):
    # 所有 TF-IDF 詞彙表（含共用 cosine）只能由此訓練集合 fit。
    v=make_vectorizer(cfg)
    text=csr_matrix(v.fit_transform(df[TEXT]))
    shared=shared_vectorizer(cfg)
    shared.fit(pd.concat([df.text1,df.text2],ignore_index=True))
    fe=add_cosine(df,raw,shared)
    state={"vectorizer":v,"shared":shared,"feature_names":fe.columns.tolist(),
           "tfidf_dimensions":int(text.shape[1])}
    return fuse(text,fe),fe,state


def transform_features(df,raw,state):
    text=csr_matrix(state["vectorizer"].transform(df[TEXT]))
    fe=add_cosine(df,raw,state["shared"])[state["feature_names"]]
    if text.shape[1]!=state["tfidf_dimensions"]:
        raise ValueError("TF-IDF 維度不一致")
    return fuse(text,fe),fe



def encode(y):
    return np.array([LABEL_TO_ID[x] for x in y], dtype=np.int32)


def make_classifier(cfg, rounds, threads):
    # 四分類機率；hist 建樹可直接處理稀疏 TF-IDF。
    # boosting round 代表一輪加法建樹；此四分類通常每輪有四棵樹。
    return XGBClassifier(
        objective="multi:softprob", num_class=len(LABELS),
        eval_metric="mlogloss", n_estimators=rounds,
        max_depth=cfg["max_depth"], learning_rate=cfg["learning_rate"],
        reg_lambda=cfg["reg_lambda"], reg_alpha=0.0,
        subsample=0.8, colsample_bytree=0.8, min_child_weight=1,
        gamma=0, tree_method="hist", max_bin=64,
        n_jobs=threads, random_state=SEED, verbosity=0,
    )


def decode(prob):
    return LABEL_ARRAY[np.argmax(prob, axis=1)]


def detect_overfit(history, delta=0.01, consecutive=5):
    # 連續 5 輪驗證 loss 超過先前最低值 + delta，
    # 同時訓練 loss 比該最低點的訓練 loss 更低，記錄第一輪警訊。
    best_loss, train_at_best, streak = float("inf"),float("inf"),0
    for row in history:
        if row["val_log_loss"] < best_loss:
            best_loss,train_at_best,streak=row["val_log_loss"],row["train_log_loss"],0
        elif row["val_log_loss"]>best_loss+delta and row["train_log_loss"]<train_at_best:
            streak+=1
            if streak>=consecutive:
                return row["round"]-consecutive+1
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


def plot_history(history, checkpoints, best_round, warning_round, prefix, title):
    h=pd.DataFrame(history)
    c=pd.DataFrame(checkpoints)
    for metric, label, data in [("log_loss","Multiclass Log Loss",h),
                                ("weighted_f1","Weighted F1",c),
                                ("accuracy","Accuracy",c)]:
        fig,ax=plt.subplots(figsize=(9,5))
        ax.plot(data["round"],data[f"train_{metric}"],color=BLUE,lw=2,label="Train")
        ax.plot(data["round"],data[f"val_{metric}"],color=BROWN,lw=2,label="Internal validation")
        ax.axvline(best_round,color=GREEN,linestyle="--",label=f"Selected F1 round={best_round}")
        if warning_round is not None:
            ax.axvspan(warning_round,h["round"].max(),color=BROWN,alpha=.10,
                       label=f"Overfit warning={warning_round}")
        ax.set(xlabel="Boosting round",ylabel=label,title=f"{title} | {label}")
        if metric!="log_loss":
            ax.set_ylim(0,1.05)
        ax.grid(alpha=.2)
        ax.legend(facecolor=BG)
        save_fig(fig,f"{prefix}_{metric}.png")
    fig,ax=plt.subplots(figsize=(9,4.5))
    ax.plot(c["round"],c.train_weighted_f1-c.val_weighted_f1,color=BROWN)
    ax.axvline(best_round,color=GREEN,linestyle="--")
    ax.set(xlabel="Boosting round",ylabel="Train F1 − Validation F1",
           title=title+" | Generalization Gap")
    ax.grid(alpha=.2)
    save_fig(fig,f"{prefix}_gap.png")


def train(rounds=MAX_ROUNDS,threads=THREADS):
    wordnet_ready()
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

    # 一次取出不依全資料統計的 38 個逐對特徵，依不同 TF-IDF 設定補上 cosine。
    # 不使用 instance_id、pair_id 或 gold label 作為模型輸入。
    print("Extracting lexical and directional features...",flush=True)
    raw_tr,raw_val=raw_features(tr),raw_features(val)
    print(f"Engineered feature count: {raw_tr.shape[1]+1}",flush=True)
    cache={}
    results=[]
    def vectors(cfg):
        key=(tuple(cfg["ngram_range"]),cfg["min_df"])
        if key not in cache:
            xt,_,state=fit_features(tr,raw_tr,cfg)
            xv,_=transform_features(val,raw_val,state)
            cache[key]=(xt,xv)
        return cache[key]

    # 每組模型只訓練一次完整 rounds；每輪記錄 loss，
    # 用 iteration_range 讀取已訓練模型的前 r 輪預測，避免反覆重訓。
    all_histories, all_checkpoints = [], []
    def evaluate_config(cfg, trial):
        Xtr,Xval=vectors(cfg)
        ytr,yval=encode(tr.label),encode(val.label)
        start=time.perf_counter()
        model=make_classifier(cfg,rounds,threads)
        model.fit(Xtr,ytr,eval_set=[(Xtr,ytr),(Xval,yval)],verbose=False)
        raw=model.evals_result()
        loss_tr=raw["validation_0"]["mlogloss"]
        loss_val=raw["validation_1"]["mlogloss"]
        if len(loss_tr)!=rounds or len(loss_val)!=rounds:
            raise RuntimeError("boosting round 紀錄不完整")
        history=[dict(round=r,train_log_loss=float(loss_tr[r-1]),
                      val_log_loss=float(loss_val[r-1])) for r in range(1,rounds+1)]
        # 第一輪、每 10 輪及最後一輪評估 F1 / Accuracy。
        checkpoint_rounds=sorted(set([1,rounds,*range(CHECKPOINT_STEP,rounds+1,CHECKPOINT_STEP)]))
        checkpoints=[]
        for r in checkpoint_rounds:
            tr_prob=model.predict_proba(Xtr,iteration_range=(0,r))
            val_prob=model.predict_proba(Xval,iteration_range=(0,r))
            tp,vp=decode(tr_prob),decode(val_prob)
            a,b=metrics(tr.label,tp,tr_prob),metrics(val.label,vp,val_prob)
            con,_=directional(train_ref,val.instance_id,vp)
            checkpoints.append(dict(round=r,**{f"train_{k}":v for k,v in a.items()},
                                    **{f"val_{k}":v for k,v in b.items()},
                                    **{f"val_{k}":v for k,v in con.items()}))
        # 主目標為內部 validation F1；同分以 HardCons、SoftCons、
        # 較低 Log Loss、較少輪數依序決定。
        best=max(checkpoints,key=lambda r:(r["val_weighted_f1"],r["val_hard_cons"],
                  r["val_soft_cons"],-r["val_log_loss"],-r["round"]))
        warning=detect_overfit(history)
        row=dict(trial=trial,**cfg,rounds_run=rounds,best_round=best["round"],
                 min_val_loss_round=int(np.argmin(loss_val))+1,
                 overfit_warning_round=warning,fit_eval_seconds=time.perf_counter()-start,
                 **{k:v for k,v in best.items() if k!="round"})
        row["f1_gap"]=row["train_weighted_f1"]-row["val_weighted_f1"]
        print(f"Trial {trial:02d} | best round={row['best_round']} | "
              f"Val F1={row['val_weighted_f1']:.4f} | params={cfg}",flush=True)
        return row,history,checkpoints

    # 初始觀察組包含於 48 組網格，不重複訓練。
    keys=list(GRID)
    def key(cfg):
        return tuple(cfg[k] for k in keys)
    grid=[dict(zip(keys,values)) for values in product(*(GRID[k] for k in keys))]
    ordered,seen=[],set()
    for cfg in [BASE]+grid:
        if key(cfg) not in seen:
            seen.add(key(cfg))
            ordered.append(cfg)
    print(f"Unique configurations: {len(ordered)}, rounds each: {rounds}")
    for i,cfg in enumerate(ordered,start=1):
        row,history,checkpoints=evaluate_config(cfg,i)
        results.append(row)
        all_histories.extend(dict(trial=i,**r) for r in history)
        all_checkpoints.extend(dict(trial=i,**r) for r in checkpoints)
        # 每組完成立即保存，中斷時仍能讀取既有紀錄。
        pd.DataFrame(results).to_csv(TABLE/"search_results.csv",index=False)
        pd.DataFrame(all_histories).to_csv(TABLE/"all_round_history.csv",index=False)
        pd.DataFrame(all_checkpoints).to_csv(TABLE/"round_checkpoints.csv",index=False)
        if i==1:
            pd.DataFrame(history).to_csv(TABLE/"probe_history.csv",index=False)
            pd.DataFrame(checkpoints).to_csv(TABLE/"probe_checkpoints.csv",index=False)
            (OUT/"probe_summary.json").write_text(json.dumps(row,indent=2),encoding="utf-8")
            plot_history(history,checkpoints,row["best_round"],row["overfit_warning_round"],
                         "01_probe","M07 | Initial Model")

    df=pd.DataFrame(results)
    ranked=df.sort_values(["val_weighted_f1","val_hard_cons","val_soft_cons",
                           "val_log_loss","best_round","trial"],
                          ascending=[False,False,False,True,True,True])
    ranked.to_csv(TABLE/"search_results_ranked.csv",index=False)
    best_id=int(ranked.iloc[0].trial)
    winner=next(row for row in results if row["trial"]==best_id)
    cfg={k:winner[k] for k in keys}
    best_round=winner["best_round"]
    (OUT/"best_config.json").write_text(json.dumps(winner,indent=2),encoding="utf-8")
    plot_history([r for r in all_histories if r["trial"]==best_id],
                 [r for r in all_checkpoints if r["trial"]==best_id],
                 best_round,winner["overfit_warning_round"],"02_best_trial","M07 | Best Configuration")
    top=ranked.head(10).iloc[::-1]
    fig,ax=plt.subplots(figsize=(9,5))
    bars=ax.barh([f"Trial {i}" for i in top.trial],top.val_weighted_f1,color=GREEN)
    ax.bar_label(bars,fmt="%.4f",padding=4)
    ax.set(xlim=(0,1.12),xlabel="Internal validation Weighted F1",
           title="M07 | Top 10 Configurations")
    save_fig(fig,"03_top10_parameters.png")

    # 選定參數與輪數後，使用完整官方 train 重新擬合。
    Xfull,rawfull,state=fit_features(tr_full,raw_features(tr_full),cfg)
    Xdev,rawdev=transform_features(dev,raw_features(dev),state)
    model=make_classifier(cfg,best_round,threads)
    model.fit(Xfull,encode(tr_full.label),verbose=False)
    joblib.dump({**state,"classifier":model,"labels":LABELS,
                 "config":cfg,"best_round":best_round},MODELS/"m07_feature_xgboost.joblib")
    # 保存人工特徵原值，ID 僅供輸出及核對。
    for df0,raw,name in [(tr_full,rawfull,"train"),(dev,rawdev,"dev")]:
        output=raw.copy()
        output.insert(0,"instance_id",df0.instance_id.to_numpy())
        output.to_csv(TABLE/f"{name}_engineered_features.csv",index=False)

    # XGBoost gain：各特徵被用於分裂時的平均增益。
    # 未出現在 gain dict 的欄位未被用於分裂，記為 0。
    gain=model.get_booster().get_score(importance_type="gain")
    names=state["feature_names"]
    offset=state["tfidf_dimensions"]
    imp=pd.DataFrame({"feature":names,"gain":[float(gain.get(f"f{offset+i}",0.0))
                       for i in range(len(names))]})
    imp=imp.sort_values("gain",ascending=False)
    imp.to_csv(TABLE/"engineered_feature_gain.csv",index=False)
    top_fe=imp.head(12).iloc[::-1]
    fig,ax=plt.subplots(figsize=(9,5.5))
    ax.barh(top_fe.feature,top_fe.gain,color=GREEN)
    ax.set(xlabel="Average split gain",title="M07 | Top engineered features by gain")
    save_fig(fig,"07_engineered_feature_gain.png")

    train_prob=model.predict_proba(Xfull)
    prob=model.predict_proba(Xdev)
    tp,pred=decode(train_prob),decode(prob)
    check_reference(dev,dev_ref)
    a,b=metrics(tr_full.label,tp,train_prob),metrics(dev.label,pred,prob)
    for df0,pr,ref,sco,name in [(tr_full,tp,train_ref,a,"train"),(dev,pred,dev_ref,b,"dev")]:
        d,detail=directional(ref,df0.instance_id,pr)
        sco.update(d)
        detail.to_csv(TABLE/f"{name}_consistency.csv",index=False)
    summary={"model":"M07_TFIDF_FE_XGBoost","seed":SEED,
             "engineered_feature_count":len(names),"wordnet_version":wn.get_version(),
             "best_config":winner,"train":a,"official_dev":b,
             "score_note":"Local SoftCons/HardCons, not official scorer",
             "probability_note":"XGBoost softprob probabilities; calibration not guaranteed"}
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
    for i,name in enumerate(LABELS):
        detail[f"prob_{name}"]=prob[:,i]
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
    ax.set(xlabel="Predicted",ylabel="Gold",title="M07 | Development Confusion Matrix")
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
    ax.set_title("M07 | Final Metrics",pad=34)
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
    ax.set_title("M07 | Per-Class Development Metrics",pad=34)
    ax.legend(loc="lower center",bbox_to_anchor=(.5,1.01),ncol=3,frameon=False)
    save_fig(fig,"06_class_performance.png")
    print(json.dumps(summary,indent=2))
    print(f"Outputs: {OUT}")


def predict(path,destination):
    df=pd.read_csv(path,dtype=str,keep_default_na=False)
    if not set(["instance_id",*TEXT]).issubset(df.columns) or df.instance_id.duplicated().any():
        raise ValueError("測試 CSV 需唯一 instance_id、text1、text2")
    wordnet_ready()
    bundle=joblib.load(MODELS/"m07_feature_xgboost.joblib")
    X,_=transform_features(df,raw_features(df),bundle)
    p=bundle["classifier"].predict_proba(X)
    pred=np.array(bundle["labels"])[np.argmax(p,axis=1)]
    destination.parent.mkdir(parents=True,exist_ok=True)
    pd.DataFrame({"instance_id":df.instance_id,"label":pred}).to_csv(destination,index=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--predict",type=Path)
    parser.add_argument("--output",type=Path,default=OUT/"test_submission.csv")
    parser.add_argument("--rounds",type=int,default=MAX_ROUNDS)
    parser.add_argument("--threads",type=int,default=THREADS)
    args=parser.parse_args()
    if args.rounds<1 or args.threads<1:
        parser.error("--rounds and --threads must be positive")
    if args.predict:
        predict(args.predict,args.output)
    else:
        train(args.rounds,args.threads)
