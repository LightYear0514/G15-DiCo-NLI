"""M06 – TF-IDF + Feature Engineering + Linear SVM（DiCo-NLI Track 1 English）"""
from pathlib import Path
from itertools import product
import argparse
import json
import time
import warnings
import re
from functools import lru_cache
from difflib import SequenceMatcher
from nltk.corpus import wordnet as wn
from sklearn.preprocessing import StandardScaler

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

# 2 × 2 × 6 × 2 × 2 = 96 個不同組合。
GRID = {
    "ngram_range": [(1, 1), (1, 2)],
    "min_df": [1, 2],
    "C": [0.01, 0.1, 0.3, 1.0, 3.0, 10.0],
    "class_weight": [None, "balanced"],
    "feature_weight": [0.25, 1.0],
}
# 初始 C 探查沿用 M02 最佳 TF-IDF 與 class_weight 設定，加入人工特徵。
BASE = dict(ngram_range=(1, 2), min_df=2, class_weight="balanced", feature_weight=0.25)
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


def train():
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

    # 人工特徵與 M05 完全相同，僅由當前 A/B 文字抽取。
    # scaler 與共用 cosine 詞彙空間只 fit 內部 train。
    print("Extracting lexical and directional features...",flush=True)
    raw_tr,raw_val=raw_features(tr),raw_features(val)
    print(f"Engineered features: {raw_tr.shape[1]+1}",flush=True)
    cache={}
    results=[]
    def vectors(cfg):
        key=(tuple(cfg["ngram_range"]),cfg["min_df"])
        if key not in cache:
            t,ft,_,state=fit_features(tr,raw_tr,cfg)
            v,fv,_=transform_features(val,raw_val,state)
            cache[key]=(t,ft,v,fv)
        t,ft,v,fv=cache[key]
        return fuse(t,ft,cfg["feature_weight"]), fuse(v,fv,cfg["feature_weight"])

    def evaluate_config(cfg, trial):
        Xtr, Xval = vectors(cfg)
        start = time.perf_counter()
        model, converged = fit_svm(cfg, Xtr, tr.label.to_numpy())
        elapsed = time.perf_counter()-start
        tp, vp = model.predict(Xtr), model.predict(Xval)
        a, b = metrics(tr.label, tp), metrics(val.label, vp)
        consistency, _ = directional(train_ref, val.instance_id, vp)
        row = dict(trial=trial, **cfg, converged=converged,
                   solver_iterations=int(model.n_iter_), fit_seconds=elapsed,
                   **{f"train_{k}":v for k,v in a.items()},
                   **{f"val_{k}":v for k,v in b.items()},
                   **{f"val_{k}":v for k,v in consistency.items()})
        row["f1_gap"] = a["weighted_f1"]-b["weighted_f1"]
        print(f"Trial {trial:02d}: C={cfg['C']:g}, ngram={cfg['ngram_range']}, "
              f"min_df={cfg['min_df']}, class_weight={cfg['class_weight']}, FE weight={cfg['feature_weight']} | "
              f"Train F1={a['weighted_f1']:.4f} Val F1={b['weighted_f1']:.4f} "
              f"converged={converged}")
        return row

    # 先跑 baseline C 探索，再跑剩餘組合；初始 6 組 C 探查直接納入 96 組網格。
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
            plot_c_curve(probe,"01_probe_c_curve.png","M06 | Baseline C Sweep")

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
    same = df[df.ngram_range.map(lambda t: tuple(t)==tuple(cfg["ngram_range"])) &
              df.min_df.eq(cfg["min_df"]) &
              df.class_weight.fillna("None").eq(str(cfg["class_weight"])) &
              df.feature_weight.eq(cfg["feature_weight"])]
    plot_c_curve(same,"02_best_setting_c_curve.png","M06 | Selected TF-IDF Settings")
    top=valid.head(10).iloc[::-1]
    fig,ax=plt.subplots(figsize=(9,5))
    bars=ax.barh([f"Trial {i}" for i in top.trial],top.val_weighted_f1,color=GREEN)
    ax.bar_label(bars,fmt="%.4f",padding=4)
    ax.set(xlim=(0,1.12),xlabel="Internal validation Weighted F1",
           title="M06 | Top 10 Converged Configurations")
    save_fig(fig,"03_top10_parameters.png")

    # 完整官方 train 重新 fit 向量器與特徵 scaler，dev 到此才使用。
    text_full,fe_full,rawfull,state=fit_features(tr_full,raw_features(tr_full),cfg)
    text_dev,fe_dev,rawdev=transform_features(dev,raw_features(dev),state)
    Xfull=fuse(text_full,fe_full,cfg["feature_weight"])
    Xdev=fuse(text_dev,fe_dev,cfg["feature_weight"])
    model,converged=fit_svm(cfg,Xfull,tr_full.label.to_numpy())
    if not converged:
        raise RuntimeError("最佳模型在完整訓練集未收斂，停止輸出最終模型")
    bundle={**state,"classifier":model,"config":cfg,"feature_weight":cfg["feature_weight"]}
    joblib.dump(bundle,MODELS/"m06_feature_svm.joblib")
    # ID 僅用於特徵表核對，模型未使用 ID。
    for df0,raw,name in [(tr_full,rawfull,"train"),(dev,rawdev,"dev")]:
        output=raw.copy()
        output.insert(0,"instance_id",df0.instance_id.to_numpy())
        output.to_csv(TABLE/f"{name}_engineered_features.csv",index=False)

    # 每個標準差變動的平均係數強度，而非因果特徵重要性。
    names=state["feature_names"]
    magnitude=np.abs(model.coef_[:,-len(names):]).mean(axis=0)
    magnitude*=cfg["feature_weight"]/np.sqrt(len(names))
    importance=pd.DataFrame({"feature":names,"mean_abs_standardized_coefficient":magnitude})
    importance=importance.sort_values("mean_abs_standardized_coefficient",ascending=False)
    importance.to_csv(TABLE/"engineered_feature_coefficients.csv",index=False)
    top_fe=importance.head(12).iloc[::-1]
    fig,ax=plt.subplots(figsize=(9,5.5))
    ax.barh(top_fe.feature,top_fe.mean_abs_standardized_coefficient,color=GREEN)
    ax.set(xlabel="Mean absolute coefficient per standardized feature",
           title="M06 | Top engineered feature coefficients")
    save_fig(fig,"07_engineered_feature_coefficients.png")
    tp=model.predict(Xfull)
    pred=model.predict(Xdev)
    margins=model.decision_function(Xdev)
    check_reference(dev,dev_ref)
    a,b=metrics(tr_full.label,tp),metrics(dev.label,pred)
    for df0,pr,ref,sco,name in [(tr_full,tp,train_ref,a,"train"),(dev,pred,dev_ref,b,"dev")]:
        d,detail=directional(ref,df0.instance_id,pr)
        sco.update(d)
        detail.to_csv(TABLE/f"{name}_consistency.csv",index=False)
    summary={"model":"M06_TFIDF_FE_LinearSVM","seed":SEED,
             "engineered_feature_count":len(names),"wordnet_version":wn.get_version(),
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
    ax.set(xlabel="Predicted",ylabel="Gold",title="M06 | Development Confusion Matrix")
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
    ax.set_title("M06 | Final Metrics",pad=34)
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
    ax.set_title("M06 | Per-Class Development Metrics",pad=34)
    ax.legend(loc="lower center",bbox_to_anchor=(.5,1.01),ncol=3,frameon=False)
    save_fig(fig,"06_class_performance.png")
    print(json.dumps(summary,indent=2))
    print(f"Outputs: {OUT}")


def predict(path,destination):
    df=pd.read_csv(path,dtype=str,keep_default_na=False)
    if not set(["instance_id",*TEXT]).issubset(df.columns) or df.instance_id.duplicated().any():
        raise ValueError("測試 CSV 需唯一 instance_id、text1、text2")
    wordnet_ready()
    bundle=joblib.load(MODELS/"m06_feature_svm.joblib")
    text,fe,_=transform_features(df,raw_features(df),bundle)
    X=fuse(text,fe,bundle["feature_weight"])
    destination.parent.mkdir(parents=True,exist_ok=True)
    pd.DataFrame({"instance_id":df.instance_id,"label":bundle["classifier"].predict(X)}).to_csv(destination,index=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--predict",type=Path)
    parser.add_argument("--output",type=Path,default=OUT/"test_submission.csv")
    args=parser.parse_args()
    if args.predict:
        predict(args.predict,args.output)
    else:
        train()
