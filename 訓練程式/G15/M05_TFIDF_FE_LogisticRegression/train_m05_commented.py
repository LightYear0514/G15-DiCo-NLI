"""M05: TF-IDF + Feature Engineering + SGD Logistic Regression."""
# 使用 Path 處理跨平台檔案路徑。
from pathlib import Path
# 使用笛卡兒積產生超參數組合。
from itertools import product
# 解析命令列參數。
import argparse
# 讀寫 JSON 格式的實驗紀錄。
import json
# 測量訓練與搜尋時間。
import time
# 使用正規表示式進行文字分詞。
import re
# 快取詞彙查詢結果，避免重複運算。
from functools import lru_cache
# 計算字串序列相似度。
from difflib import SequenceMatcher
# 使用 WordNet 英文詞彙語意資料庫。
from nltk.corpus import wordnet as wn
# 使用 CSR 稀疏矩陣及水平矩陣拼接。
from scipy.sparse import csr_matrix, hstack
# 將人工特徵標準化為零均值、單位變異數（常數欄位例外）。
from sklearn.preprocessing import StandardScaler

# 儲存與載入模型及前處理器。
import joblib
# 載入繪圖套件。
import matplotlib
# 使用非互動式後端，直接輸出圖片。
matplotlib.use("Agg")
# 建立圖表。
import matplotlib.pyplot as plt
# 自訂混淆矩陣色階。
from matplotlib.colors import LinearSegmentedColormap
# 提供陣列與數值運算。
import numpy as np
# 處理表格及 CSV 資料。
import pandas as pd
# 對不同欄位套用不同文字轉換器。
from sklearn.compose import ColumnTransformer
# 將文字轉為 TF-IDF 向量。
from sklearn.feature_extraction.text import TfidfVectorizer
# 使用隨機梯度下降訓練線性分類器。
from sklearn.linear_model import SGDClassifier
# 匯入分類評估指標。
from sklearn.metrics import (
    accuracy_score, f1_score, log_loss, classification_report, confusion_matrix,
)
# 分層且依群組切分資料，降低配對洩漏。
from sklearn.model_selection import StratifiedGroupKFold
# 計算各樣本的類別平衡權重。
from sklearn.utils.class_weight import compute_sample_weight

# 取得目前腳本所在資料夾。
ROOT = Path(__file__).resolve().parent
# 指定資料來源目錄。
DATA = ROOT / "data"
# 指定實驗輸出目錄。
OUT = ROOT / "outputs"
# 指定圖片輸出目錄。
FIG = OUT / "figures"
# 指定表格輸出目錄。
TABLE = OUT / "tables"
# 指定模型輸出目錄。
MODELS = OUT / "models"
# 固定亂數種子。
SEED = 42
# 每組完整訓練 80 輪。
MAX_EPOCHS = 80
# 指定前提與假設文字欄位。
TEXT = ["text1", "text2"]
# 將四種分類標籤排序並轉為 NumPy 陣列。
LABELS = np.array(sorted(["EQUIVALENCE", "FORWARD_ENTAILMENT",
                          "BACKWARD_ENTAILMENT", "NEGATIVE_OTHER"]))
# 定義可逆標籤的對應關係，不包含 NEGATIVE_OTHER。
REV = {"EQUIVALENCE": "EQUIVALENCE", "FORWARD_ENTAILMENT": "BACKWARD_ENTAILMENT",
       "BACKWARD_ENTAILMENT": "FORWARD_ENTAILMENT"}

# 米色圖表，與 M01 基準版本維持一致。
# 設定圖表背景色。
BG = "#F5EFE2"
# 設定曲線、長條及文字色彩。
BLUE, GREEN, BROWN, INK = "#567787", "#658574", "#B78352", "#3D352C"
# 統一 Matplotlib 圖表外觀。
plt.rcParams.update({
    "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
    "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK,
    "ytick.color": INK, "axes.edgecolor": "#C9BDA9",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.titleweight": "bold", "font.size": 11,
})

# 2*2*3*2*2*2 = 96 個不同組合；首次 probe 屬於網格。
# 定義超參數搜尋空間。
GRID = {
    # 比較單詞與單詞加雙詞組合。
    "ngram_range": [(1, 1), (1, 2)],
    # 過濾出現文件數低於門檻的詞。
    "min_df": [1, 2],
    # 比較 L2 正則化強度。
    "alpha": [5e-6, 1e-4, 1e-3],
    # 比較固定學習率。
    "eta0": [0.05, 0.1],
    # 比較等權重及類別平衡權重。
    "class_weight": [None, "balanced"],
    # 控制人工特徵相對於文字向量的影響。
    "feature_weight": [0.25, 1.0],
}
# 與 M01 第二次最佳化的主要設定一致，額外加入特徵權重。
# 設定第一組觀察模型的參數。
BASE = dict(ngram_range=(1,1), min_df=2, alpha=5e-6, eta0=0.1,
            class_weight=None, feature_weight=0.25)


# 依資料切分名稱及檔案種類讀取官方 CSV。
def read_data(split, kind="participant_labeled"):
    # 同時接受官方原名以及下載後的 (1) 後綴。
    # 組合官方檔名主體。
    name = f"dico_nli_{split}_track1_{kind}"
    # 建立兩種可能的檔案路徑。
    candidates = [DATA / f"{name}.csv", DATA / f"{name}(1).csv"]
    # 選取第一個存在的檔案。
    path = next((p for p in candidates if p.exists()), None)
    # 若找不到檔案則停止並提示位置。
    if path is None:
        raise FileNotFoundError(f"請將 {name}.csv 放到 {DATA}")
    # 所有欄位讀成字串，空欄位不自動轉成 NaN。
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    # 檢查樣本 ID 是否重複。
    if df.instance_id.duplicated().any():
        raise ValueError(f"重複 ID：{path}")
    # 回傳讀取完成的資料表。
    return df


# 建立前提與假設各自獨立的 TF-IDF 轉換器。
def make_vectorizer(cfg):
    # A、B 分開編碼；不使用 ID、pair_id 或任何反向樣本資訊。
    # 定義產生單個文字向量器的內部函式。
    def tfidf():
        # 建立 TF-IDF 向量器；以下設定控制大小寫、詞組、詞頻及正規化。
        return TfidfVectorizer(
            # 統一小寫並套用指定的 n-gram 範圍。
            lowercase=True, ngram_range=tuple(cfg["ngram_range"]),
            # 設定最低文件頻率、對數詞頻及 L2 正規化。
            min_df=cfg["min_df"], sublinear_tf=True, norm="l2",
            # 使用允許單字元詞彙的 Unicode 分詞規則。
            token_pattern=r"(?u)\b\w+\b",
        )
    # 將兩欄文字特徵水平組合。
    return ColumnTransformer(
        [("premise", tfidf(), "text1"), ("hypothesis", tfidf(), "text2")],
        # 儘量維持稀疏矩陣格式。
        sparse_threshold=1.0,
    )


# 英語詞彙特徵；固定規則，不依賴其他樣本、label 或 ID。
# 定義英文單詞、縮寫及數字的擷取規則。
TOKEN_RE = re.compile(r"[a-z]+(?:'[a-z]+)?|[0-9]+(?:\.[0-9]+)?", re.I)
# 否定詞集合，用來辨識否定語意。
NEG = {"no","not","never","none","neither","nor","without","nobody","nothing","nowhere","cannot"}
# 量詞集合，用來辨識範圍及數量差異。
QUANT = {"all","every","each","some","any","many","few","most","both","either","neither","several","only"}
# 定義內容詞分析時排除的常見功能詞、否定詞與量詞。
STOP = set("a an the of to in on at for from by with as and or but is am are was were be been being have has had do does did that this these those it its he she they them we you i my your his her their our who which what".split()) | NEG | QUANT

# 檢查本機是否已安裝 WordNet 語料庫。
def wordnet_ready():
    try:
        # 嘗試載入 WordNet。
        wn.ensure_loaded()
    # 捕捉缺少語料庫時的錯誤。
    except LookupError as exc:
        raise RuntimeError("缺少 WordNet，請執行 python -m nltk.downloader wordnet 後再試。") from exc

# 將句子轉為小寫、統一撇號後擷取詞彙。
def tokens(s):
    return TOKEN_RE.findall(s.lower().replace("’","'"))

# 安全除法：分母為零時回傳 0。
def ratio(a,b):
    return a/b if b else 0.0

# 判斷詞彙是否為否定詞或否定縮寫。
def negative(t):
    return t in NEG or t.endswith("n't")

# 快取最多四萬個詞彙的詞義查詢結果。
@lru_cache(maxsize=40000)
# 取得 WordNet 中可能的詞義集合。
def lexical_senses(token):
    # 取每個 POS 最前 3 個候選詞義，限制多義詞噪音與運算成本。
    # 建立不重複詞義的集合。
    syns=set()
    # 依名詞、動詞、形容詞、副詞逐一查詢。
    for pos in (wn.NOUN,wn.VERB,wn.ADJ,wn.ADV):
        # 每種詞性最多保留前三個詞義。
        syns.update(wn.synsets(token,pos=pos)[:3])
    # 回傳不可變集合，供快取及集合運算使用。
    return frozenset(syns)

# 快取上位詞查詢結果。
@lru_cache(maxsize=40000)
# 查詢詞彙的上位語意概念。
def hypernyms(token):
    # 收集最多 4 層上位詞；A 與 B 的順序會影響涵蓋率。
    # 建立上位詞集合。
    out=set()
    # 逐一處理可能詞義。
    for syn in lexical_senses(token):
        # 沿一般上位詞與實例上位詞關係搜尋最多四層。
        out.update(syn.closure(lambda s:s.hypernyms()+s.instance_hypernyms(),depth=4))
    return frozenset(out)

# 快取反義詞查詢結果。
@lru_cache(maxsize=40000)
# 查詢詞彙的反義詞語意集合。
def antonyms(token):
    out=set()
    # 遍歷詞彙可能的詞義。
    for syn in lexical_senses(token):
        # 遍歷該詞義包含的詞條。
        for lemma in syn.lemmas():
            # 將各反義詞所屬詞義加入集合。
            out.update(a.synset() for a in lemma.antonyms())
    return frozenset(out)

# 計算來源詞彙在目標詞彙中的語意關係涵蓋率。
def lexical_coverage(src,dst,relation):
    # src 中每個有關係的 token 只記一次，以 src 長度作分母。
    # 建立目標詞彙的所有候選詞義集合。
    target={s for word in dst for s in lexical_senses(word)}
    # 計算有關係的來源詞數占來源詞數的比例。
    return ratio(sum(bool(relation(w)&target) for w in src),len(src))

# 從單一前提 A 與假設 B 抽取人工特徵。
def pair_features(a,b):
    # 分別取得兩句的詞彙序列。
    ta,tb=tokens(a),tokens(b)
    # 轉成集合，以便計算不重複詞彙。
    sa,sb=set(ta),set(tb)
    # 計算交集及聯集的詞彙數。
    i=len(sa&sb); u=len(sa|sb)
    # 擷取 A 的純英文字母內容詞並排除停用詞。
    ca={t for t in sa if t.isalpha() and t not in STOP}
    # 對 B 執行相同內容詞擷取。
    cb={t for t in sb if t.isalpha() and t not in STOP}
    # 分別計算兩句的否定詞出現次數。
    nc_a=sum(negative(t) for t in ta); nc_b=sum(negative(t) for t in tb)
    # 取得兩句出現的量詞集合。
    qa,qb=set(ta)&QUANT,set(tb)&QUANT
    # 取得 A 中以數字開頭的 token 集合。
    na={t for t in ta if t[0].isdigit()}
    # 取得 B 中以數字開頭的 token 集合。
    nb={t for t in tb if t[0].isdigit()}
    # 字串相似度取雙向平均，避免 SequenceMatcher 的順序差異。
    seq=(SequenceMatcher(None,a.lower(),b.lower(),autojunk=False).ratio()+
         SequenceMatcher(None,b.lower(),a.lower(),autojunk=False).ratio())/2
    # 回傳人工特徵字典，以下各鍵對應一個數值欄位。
    return {
        # 記錄兩句詞數與有方向的詞數差。
        "tokens_a":len(ta),"tokens_b":len(tb),"tokens_diff":len(ta)-len(tb),
        # 計算詞數差的絕對值。
        "tokens_abs_diff":abs(len(ta)-len(tb)),
        # 計算 A 對 B 的詞數比例。
        "tokens_ratio_a_b":ratio(len(ta),max(1,len(tb))),
        # 計算 B 對 A 的詞數比例。
        "tokens_ratio_b_a":ratio(len(tb),max(1,len(ta))),
        # 計算字元長度及有方向的長度差。
        "chars_a":len(a),"chars_b":len(b),"chars_diff":len(a)-len(b),
        # 計算共同詞數及 Jaccard 相似度（交集除以聯集）。
        "word_overlap_count":i,"jaccard":ratio(i,u),
        # 計算 Dice 相似度（兩倍交集除以兩集合大小之和）。
        "dice":ratio(2*i,len(sa)+len(sb)),
        # 分別計算共同詞彙占 A、B 的比例。
        "coverage_a_in_b":ratio(i,len(sa)),"coverage_b_in_a":ratio(i,len(sb)),
        # 計算各句獨有的詞彙數量。
        "a_only":len(sa-sb),"b_only":len(sb-sa),
        # 計算內容詞 Jaccard 相似度。
        "content_overlap":ratio(len(ca&cb),len(ca|cb)),
        # 計算 A 內容詞被 B 涵蓋的比例。
        "content_a_in_b":ratio(len(ca&cb),len(ca)),
        # 計算 B 內容詞被 A 涵蓋的比例。
        "content_b_in_a":ratio(len(ca&cb),len(cb)),
        # 記錄雙向平均字串相似度。
        "character_similarity":seq,
        # 判斷兩句分詞後是否完全相同且非空。
        "exact_normalized_match":int(ta==tb and bool(ta)),
        # 記錄否定詞數及其方向差。
        "negation_a":nc_a,"negation_b":nc_b,"negation_diff":nc_a-nc_b,
        # 判斷是否只有其中一句含否定詞。
        "negation_mismatch":int(bool(nc_a)!=bool(nc_b)),
        # 記錄量詞種類數及兩句量詞集合是否不同。
        "quantifier_a":len(qa),"quantifier_b":len(qb),"quantifier_mismatch":int(qa!=qb),
        # 記錄數字種類數及共同數字數量。
        "number_a":len(na),"number_b":len(nb),"number_overlap":len(na&nb),
        # 判斷數字集合是否不同。
        "number_mismatch":int(na!=nb),
        # 計算 A 到 B 的 WordNet 同詞義涵蓋率。
        "wordnet_synonym_a_b":lexical_coverage(ca,cb,lexical_senses),
        # 計算 B 到 A 的 WordNet 同詞義涵蓋率。
        "wordnet_synonym_b_a":lexical_coverage(cb,ca,lexical_senses),
        # 計算 A 到 B 的上位詞涵蓋率。
        "wordnet_hypernym_a_b":lexical_coverage(ca,cb,hypernyms),
        # 計算 B 到 A 的上位詞涵蓋率。
        "wordnet_hypernym_b_a":lexical_coverage(cb,ca,hypernyms),
        # 計算 A 到 B 的反義詞涵蓋率。
        "wordnet_antonym_a_b":lexical_coverage(ca,cb,antonyms),
        # 計算 B 到 A 的反義詞涵蓋率。
        "wordnet_antonym_b_a":lexical_coverage(cb,ca,antonyms),
    }

# 對資料表中每對句子抽取人工特徵並保留原索引。
def raw_features(df):
    return pd.DataFrame([pair_features(a,b) for a,b in zip(df.text1,df.text2)],index=df.index)

# 建立用於餘弦相似度的共用詞彙空間。
def shared_vectorizer(cfg):
    # cosine 必須使用同一詞彙空間；只在當輪訓練資料擬合。
    return TfidfVectorizer(lowercase=True,ngram_range=tuple(cfg["ngram_range"]),
           min_df=cfg["min_df"],sublinear_tf=True,norm="l2",token_pattern=r"(?u)\b\w+\b")

# 將 TF-IDF 餘弦相似度加入人工特徵。
def add_cosine(df,raw,shared):
    # 使用共用向量器轉換 A。
    a=shared.transform(df.text1)
    # 使用共用向量器轉換 B。
    b=shared.transform(df.text2)
    # 複製原始特徵表，避免直接修改傳入資料。
    result=raw.copy()
    # L2 正規化向量的逐列內積即餘弦相似度（零向量結果為零）。
    result["tfidf_cosine"]=np.asarray(a.multiply(b).sum(axis=1)).ravel()
    # 回傳加入餘弦相似度後的表格。
    return result

# 在訓練資料擬合文字與人工特徵前處理器。
def fit_features(df,raw,cfg):
    # 建立分欄 TF-IDF 向量器。
    v=make_vectorizer(cfg)
    # 擬合並轉換訓練文字，保留 CSR 格式。
    text=csr_matrix(v.fit_transform(df[TEXT]))
    # 建立計算餘弦相似度的共用向量器。
    shared=shared_vectorizer(cfg)
    # 使用訓練資料的兩個文字欄位共同建立詞彙表。
    shared.fit(pd.concat([df.text1,df.text2],ignore_index=True))
    # 將餘弦相似度加入人工特徵。
    fe=add_cosine(df,raw,shared)
    # 建立人工特徵標準化器。
    scaler=StandardScaler()
    # 只以此訓練資料估計標準化參數並進行轉換。
    normalized=scaler.fit_transform(fe)
    # 保存後續轉換所需的向量器、標準化器及欄位順序。
    state={"vectorizer":v,"shared":shared,"scaler":scaler,"feature_names":fe.columns.tolist()}
    # 回傳文字矩陣、標準化特徵、原始特徵及前處理狀態。
    return text,normalized,fe,state

# 使用既有前處理器轉換驗證或測試資料，不重新擬合。
def transform_features(df,raw,state):
    # 轉換文字欄位為稀疏矩陣。
    text=csr_matrix(state["vectorizer"].transform(df[TEXT]))
    # 計算人工特徵並對齊訓練時的欄位順序。
    fe=add_cosine(df,raw,state["shared"])[state["feature_names"]]
    # 使用訓練階段的平均值與尺度進行標準化。
    return text,state["scaler"].transform(fe),fe

# 將文字向量與人工特徵拼接成最終輸入。
def fuse(text,fe,weight):
    # 以 sqrt(feature_count) 修正特徵數量；權重控制相對 TF-IDF 的影響。
    return hstack([text,csr_matrix(fe*(weight/np.sqrt(fe.shape[1])))],format="csr")


# 建立 SGD 邏輯分類器。
def make_classifier(cfg):
    # SGDClassifier(log_loss) 是線性邏輯分類器，支援 partial_fit。
    # 平衡權重由 sample_weight 計算，避免 partial_fit 不支援 balanced 的限制。
    # 以下設定使用對數損失與 L2 正則化。
    return SGDClassifier(
        loss="log_loss", penalty="l2", alpha=cfg["alpha"],
        # 使用固定學習率。
        learning_rate="constant", eta0=cfg["eta0"],
        # 由外部控制洗牌順序，並固定模型亂數種子。
        shuffle=False, random_state=SEED,
    )


# 依設定計算每個訓練樣本的權重。
def weights(y, cfg):
    return (compute_sample_weight("balanced", y)
            if cfg["class_weight"] == "balanced" else np.ones(len(y)))


# 執行一輪完整訓練。
def step(model, X, y, w, rng):
    # 每個 epoch 隨機洗牌，一次遍歷全部訓練樣本。
    # 產生隨機樣本順序。
    idx = rng.permutation(len(y))
    # 按洗牌順序更新模型，並提供完整類別清單及樣本權重。
    model.partial_fit(X[idx], y[idx], classes=LABELS, sample_weight=w[idx])


# 計算分類器在指定資料上的評估指標。
def scores(model, X, y):
    # 取得各類別預測機率。
    prob = model.predict_proba(X)
    # 取得預測類別。
    pred = model.predict(X)
    return {
        # 計算多分類對數損失，越小越好。
        "loss": float(log_loss(y, prob, labels=model.classes_)),
        # 計算正確分類比例。
        "accuracy": float(accuracy_score(y, pred)),
        # 計算依各類別樣本數加權的 F1。
        "weighted_f1": float(f1_score(y, pred, average="weighted", zero_division=0)),
    }


# 依訓練與驗證損失變化偵測過擬合警訊，不停止訓練。
def detect_overfit(history, delta=0.01, consecutive=5):
    """啟發式警訊：驗證 loss 比先前最低點高 delta，
    同時訓練 loss 低於該最低點時的訓練 loss，連續成立 5 輪。
    回傳第一輪警訊；若未觀察到則回傳 None。"""
    # 初始化歷史最佳驗證損失。
    best_loss = float("inf")
    # 記錄最佳驗證點對應的訓練損失。
    train_at_best = float("inf")
    # 初始化連續警訊計數。
    streak = 0
    # 逐輪檢查紀錄。
    for row in history:
        # 若驗證損失創新低則更新基準。
        if row["val_loss"] < best_loss:
            best_loss = row["val_loss"]
            train_at_best = row["train_loss"]
            streak = 0
        # 若驗證損失升高且訓練損失降低，符合警訊條件。
        elif (row["val_loss"] > best_loss + delta
              and row["train_loss"] < train_at_best):
            # 增加連續符合條件的輪數。
            streak += 1
            if streak >= consecutive:
                # 回傳首次符合連續警訊的起始輪數。
                return row["epoch"] - consecutive + 1
        else:
            streak = 0
    # 未偵測到警訊時回傳 None。
    return None


# 執行一組超參數的完整訓練及驗證。
def run_trial(cfg, Xtr, Xval, ytr, yval):
    # 重新初始化分類器。
    model = make_classifier(cfg)
    # 建立固定種子的洗牌亂數產生器。
    rng = np.random.default_rng(SEED)
    # 計算訓練樣本權重。
    w = weights(ytr, cfg)
    # 建立逐輪紀錄清單。
    history = []
    # 尚未選出最佳輪數。
    best = None
    # 從第 1 輪訓練至 MAX_EPOCHS。
    for epoch in range(1, MAX_EPOCHS + 1):
        # 執行一次模型更新。
        step(model, Xtr, ytr, w, rng)
        # 分別計算訓練及驗證指標。
        a, b = scores(model, Xtr, ytr), scores(model, Xval, yval)
        # 將指標加上 train 或 val 前綴，並記錄輪數。
        row = {"epoch": epoch, **{f"train_{k}": v for k, v in a.items()},
               **{f"val_{k}": v for k, v in b.items()}}
        # 保存本輪紀錄。
        history.append(row)

        # Weighted F1 優先；同分時選驗證 loss 較低的模型。
        # 先最大化驗證 F1，再最小化驗證損失。
        key = (row["val_weighted_f1"], -row["val_loss"])
        if best is None or key > best[0]:
            # 更新最佳評估紀錄。
            best = (key, row.copy())
            # 保存最佳輪數當時的驗證預測，而非最後一輪的預測。
            best_pred = model.predict(Xval).copy()

    # 回傳完整歷史、最佳紀錄、警訊輪數及最佳驗證預測。
    return history, best[1], detect_overfit(history), best_pred


# 將圖表寫入指定目錄並釋放繪圖資源。
def save_plot(fig, name):
    fig.savefig(FIG / name, dpi=220, bbox_inches="tight", facecolor=BG, pad_inches=.2)
    plt.close(fig)


# 繪製訓練與驗證學習曲線。
def plot_history(history, best_epoch, overfit_epoch, prefix):
    df = pd.DataFrame(history)
    # 逐一繪製損失、Weighted F1 與準確率。
    for metric, title in [("loss", "Log Loss"), ("weighted_f1", "Weighted F1"),
                          ("accuracy", "Accuracy")]:
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.plot(df.epoch, df[f"train_{metric}"], color=BLUE, lw=2, label="Train")
        ax.plot(df.epoch, df[f"val_{metric}"], color=BROWN, lw=2, label="Internal validation")
        # 以虛線標記選定輪數。
        ax.axvline(best_epoch, color=GREEN, linestyle="--", label=f"Selected epoch {best_epoch}")
        # 若有過擬合警訊則標示警訊區間。
        if overfit_epoch is not None:
            ax.axvspan(overfit_epoch, df.epoch.max(), color="#B78352", alpha=.12,
                       label=f"Overfit warning {overfit_epoch}")
        ax.set(xlabel="Epoch", ylabel=title,
               title=f"M05 | {prefix.replace('_', ' ').title()} - {title}")
        ax.grid(alpha=.2)
        ax.legend(facecolor=BG)
        save_plot(fig, f"{prefix}_{metric}.png")


# 計算可逆配對的本地 SoftCons 與 HardCons。
def paired_metrics(reference, prediction):
    # 僅用於最終評分，不讓反向配對 ID 介入預測。
    # 使用樣本 ID 作為參考標籤索引。
    gold = reference.set_index("instance_id")
    # 以樣本 ID 對應模型預測。
    pred = prediction.set_index("instance_id")["label"]
    # 確認參考資料與預測的 ID 集合完全一致。
    if set(gold.index) != set(pred.index):
        raise ValueError("參考與預測 ID 不一致")
    # 建立已處理配對集合及結果清單。
    seen, rows = set(), []
    # 逐筆檢查參考樣本。
    for i, row in gold.iterrows():
        # 排除未定義反向標籤的類別。
        if row.label not in REV:
            continue
        # 取得反向樣本 ID。
        j = row.reverse_pair_id
        # 檢查反向配對存在、非自身且雙向 ID 一致。
        if j not in gold.index or j == i or gold.loc[j, "reverse_pair_id"] != i:
            raise ValueError(f"反向配對資料不完整：{i}")
        # 確認兩筆真實標籤符合反向對應規則。
        if gold.loc[j, "label"] != REV[row.label]:
            raise ValueError(f"反向標籤不一致：{i}")
        # 使用無順序集合表示同一配對。
        key = frozenset([i, j])
        # 跳過已處理配對，避免雙重計數。
        if key in seen:
            continue
        seen.add(key)
        # SoftCons：兩個預測標籤符合可逆關係即為 1。
        soft = int(pred[i] in REV and REV[pred[i]] == pred[j])
        # HardCons：兩個預測均正確才為 1。
        hard = int(pred[i] == row.label and pred[j] == gold.loc[j, "label"])
        # 保存單一配對的評分結果。
        rows.append(dict(instance_id=i, reverse_pair_id=j, soft=soft, hard=hard))
    # 若無可評分配對則停止。
    if not rows:
        raise ValueError("沒有可逆配對")
    # 將配對結果轉成表格。
    pairs = pd.DataFrame(rows)
    # 回傳兩種一致性平均值與詳細表格。
    return float(pairs.soft.mean()), float(pairs.hard.mean()), pairs


# 主訓練流程：資料檢查、特徵抽取、搜尋與最終評估。
def main():
    # 確認 WordNet 已可使用。
    wordnet_ready()
    # 逐一建立實驗輸出資料夾。
    for folder in (OUT, FIG, TABLE, MODELS):
        folder.mkdir(parents=True, exist_ok=True)
    # 讀取官方訓練資料。
    train = read_data("train")
    # 讀取官方開發資料。
    dev = read_data("dev")
    # 逐一檢查兩份資料的標籤與配對欄位。
    for df in (train, dev):
        if not df.label.isin(LABELS).all():
            raise ValueError("資料有未知標籤")
        if not df.pair_id.astype(bool).all():
            raise ValueError("資料缺少 pair_id")
    # 確認官方訓練與開發資料不共用配對 ID。
    if set(train.pair_id) & set(dev.pair_id):
        raise ValueError("官方 train/dev 來源配對重疊")

    # 僅由官方 train 切一個約 80/20 的分組驗證集。
    # pair_id 只用於切分，避免原始與反向樣本流入不同集合。
    # 建立五折分層群組切分器。
    split = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    # 只取第一折，形成約 80/20 內部訓練及驗證集。
    ti, vi = next(split.split(train[TEXT], train.label, groups=train.pair_id))
    # 依索引擷取兩份資料。
    tr, val = train.iloc[ti].copy(), train.iloc[vi].copy()
    # 檢查內部訓練與驗證是否有配對重疊。
    if set(tr.pair_id) & set(val.pair_id):
        raise ValueError("內部驗證切分有配對洩漏")
    # 取得兩份資料的標籤陣列。
    ytr, yval = tr.label.to_numpy(), val.label.to_numpy()
    # 確保兩份資料均含四種類別。
    if set(ytr) != set(LABELS) or set(yval) != set(LABELS):
        raise ValueError("內部切分缺少某個類別")
    # 輸出樣本切分紀錄以供重現實驗。
    pd.concat([tr[["instance_id"]].assign(split="train"),
               val[["instance_id"]].assign(split="validation")]).to_csv(
        TABLE / "internal_split.csv", index=False)
    print(f"Internal train={len(tr)}, internal validation={len(val)}, official dev={len(dev)}")

    # 只從文字抽取特徵；WordNet 是外部英文詞彙知識，不用 PhrasIS。
    print("Extracting lexical and directional features...",flush=True)
    # 預先抽取兩份資料的固定人工特徵。
    raw_tr,raw_val=raw_features(tr),raw_features(val)
    # 顯示人工特徵數，額外加上尚未計算的餘弦相似度。
    print(f"Engineered features: {raw_tr.shape[1]+1}",flush=True)
    # 讀取訓練參考資料供一致性評估使用。
    train_ref=read_data("train","reference")
    # 依 ID 對齊並檢查參考與參賽資料標籤。
    if not np.array_equal(train_ref.set_index("instance_id").loc[train.instance_id,"label"].to_numpy(),train.label.to_numpy()):
        raise ValueError("訓練 reference 與 participant 標籤不一致")
    # 取出內部驗證集對應的參考資料。
    val_ref=train_ref[train_ref.instance_id.isin(val.instance_id)]
    # 建立前處理結果快取。
    cache={}
    # 取得指定設定的融合特徵矩陣。
    def matrices(cfg):
        # 以 n-gram 與最低文件頻率作為快取鍵。
        key=(tuple(cfg["ngram_range"]),cfg["min_df"])
        # 只有尚未建立的文字設定才重新擬合。
        if key not in cache:
            # 在內部訓練集擬合前處理器。
            t,ft,_,state=fit_features(tr,raw_tr,cfg)
            # 使用相同前處理器轉換內部驗證集。
            v,fv,_=transform_features(val,raw_val,state)
            # 快取文字矩陣及人工特徵。
            cache[key]=(t,ft,v,fv)
        # 取出已建立的矩陣。
        t,ft,v,fv=cache[key]
        # 依當前特徵權重融合兩份矩陣。
        return fuse(t,ft,cfg["feature_weight"]), fuse(v,fv,cfg["feature_weight"])

    # 取得網格參數名稱。
    keys=list(GRID)
    # 使用笛卡兒積建立所有參數組合。
    combos=[dict(zip(keys,values)) for values in product(*(GRID[k] for k in keys))]
    # 建立排序清單及去重集合。
    ordered,seen=[],set()
    # 先放入觀察組，再加入其他組合。
    for cfg in [BASE]+combos:
        # 將設定轉為可比較的元組。
        key=tuple(cfg[k] for k in keys)
        # 僅保留未出現的參數組合。
        if key not in seen:
            seen.add(key)
            ordered.append(cfg)
    print(f"Unique parameter combinations: {len(ordered)}",flush=True)
    # 初始化搜尋結果及逐輪歷史。
    results,all_history=[],[]
    # 開始計時。
    start=time.perf_counter()
    # 逐組執行超參數搜尋。
    for index,cfg in enumerate(ordered,start=1):
        # 取得目前設定的訓練及驗證矩陣。
        Xtr,Xval=matrices(cfg)
        # 完整訓練並取得最佳輪數的驗證預測。
        hist,best,overfit,best_pred=run_trial(cfg,Xtr,Xval,ytr,yval)
        # 建立含樣本 ID 的驗證預測表。
        val_prediction=pd.DataFrame({"instance_id":val.instance_id,"label":best_pred})
        # 使用驗證參考資料計算方向一致性。
        soft,hard,pairs=paired_metrics(val_ref,val_prediction)
        # 整合當前參數、最佳輪數、指標及警訊。
        result={"trial":index,**cfg,"best_epoch":best["epoch"],
                **{k:v for k,v in best.items() if k!="epoch"},
                "val_soft_cons":soft,"val_hard_cons":hard,"val_reversible_pairs":len(pairs),
                "overfit_warning_epoch":overfit,"epochs_run":len(hist)}
        # 保存該組搜尋結果。
        results.append(result)
        # 保存帶有試驗編號的逐輪紀錄。
        all_history.extend({"trial":index,**r} for r in hist)
        print(f"[{index:02d}/{len(ordered)}] F1={best['val_weighted_f1']:.4f}, epoch={best['epoch']}, params={cfg}",flush=True)
        # 每組完成即更新搜尋結果 CSV。
        pd.DataFrame(results).to_csv(TABLE/"search_results.csv",index=False)
        # 更新全部逐輪紀錄 CSV。
        pd.DataFrame(all_history).to_csv(TABLE/"all_epoch_history.csv",index=False)
        # 第一組另外保存觀察組結果及曲線。
        if index==1:
            pd.DataFrame(hist).to_csv(TABLE/"probe_history.csv",index=False)
            (OUT/"probe_summary.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
            plot_history(hist,best["epoch"],overfit,"01_probe")

    # 依驗證 Weighted F1 降序、loss 升序、試驗編號升序排序。
    ranked = sorted(results, key=lambda r: (-r["val_weighted_f1"], r["val_loss"], r["trial"]))
    # 選擇排名第一的設定。
    winner = ranked[0]
    pd.DataFrame(ranked).to_csv(TABLE / "search_results_ranked.csv", index=False)
    # 擷取最佳超參數。
    cfg = {k: winner[k] for k in GRID}
    # 取得最佳訓練輪數。
    best_epoch = winner["best_epoch"]
    # 取出最佳組的完整逐輪紀錄。
    selected_history = [r for r in all_history if r["trial"] == winner["trial"]]
    # 繪製最佳組學習曲線。
    plot_history(selected_history, best_epoch, winner["overfit_warning_epoch"], "02_best_trial")
    # 保存最佳設定與總搜尋耗時。
    (OUT / "best_config.json").write_text(json.dumps({
        **winner, "search_seconds": time.perf_counter() - start
    }, indent=2), encoding="utf-8")

    # 取得前十名並反轉，供水平長條圖使用。
    top = pd.DataFrame(ranked[:10]).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.barh([f"Trial {i}" for i in top.trial], top.val_weighted_f1, color=GREEN)
    ax.bar_label(bars, fmt="%.4f", padding=4)
    ax.set(xlim=(0, 1.12), xlabel="Internal validation Weighted F1",
           title="M05 | Top 10 Hyperparameter Trials")
    save_plot(fig, "03_top10_parameters.png")

    # 最佳參數與輪數用完整官方訓練資料重新 fit；此時才轉換官方 dev。
    # 抽取完整官方訓練資料的固定人工特徵。
    raw_full=raw_features(train)
    # 在完整訓練集重新擬合所有前處理器。
    text_full,fe_full,rawfull,state=fit_features(train,raw_full,cfg)
    # 使用重新擬合的狀態轉換官方開發集。
    text_dev,fe_dev,rawdev=transform_features(dev,raw_features(dev),state)
    # 依最佳人工特徵權重融合完整訓練矩陣。
    Xfull=fuse(text_full,fe_full,cfg["feature_weight"])
    # 以相同權重融合開發集矩陣。
    Xdev=fuse(text_dev,fe_dev,cfg["feature_weight"])
    # 保存原始人工特徵，ID 僅供輸出與錯誤分析。
    # 分別輸出兩份資料的原始人工特徵。
    for df,fe,name in [(train,rawfull,"train"),(dev,rawdev,"dev")]:
        output=fe.copy()
        # 插入樣本 ID 供結果追蹤，不作為模型輸入。
        output.insert(0,"instance_id",df.instance_id.to_numpy())
        output.to_csv(TABLE/f"{name}_engineered_features.csv",index=False)
    # 取得完整訓練集標籤。
    yfull=train.label.to_numpy()
    # 重新建立分類器。
    model=make_classifier(cfg)
    # 重設固定種子的亂數產生器。
    rng=np.random.default_rng(SEED)
    # 重新計算完整訓練集的樣本權重。
    w=weights(yfull,cfg)
    # 依搜尋選出的輪數訓練最終模型。
    for epoch in range(1,best_epoch+1):
        step(model,Xfull,yfull,w,rng)
        print(f"Final refit epoch {epoch}/{best_epoch}",flush=True)
    # 將模型、前處理器、參數及輪數打包。
    bundle={**state,"classifier":model,"config":cfg,"feature_weight":cfg["feature_weight"],
            "best_epoch":best_epoch}
    # 保存完整模型套件。
    joblib.dump(bundle,MODELS/"m05_feature_lr.joblib")

    # 係數絕對值乘上標準化後的特徵權重，解釋每一標準差變動的係數大小。
    # 取得人工特徵的欄位名稱。
    names=state["feature_names"]
    # 擷取分類器末端人工特徵係數，計算各類別絕對值平均。
    magnitude=np.abs(model.coef_[:,-len(names):]).mean(axis=0)
    # 乘回融合時的尺度，表示標準化特徵變動一單位的係數大小。
    magnitude*=cfg["feature_weight"]/np.sqrt(len(names))
    # 建立人工特徵係數表；此數值不是因果貢獻。
    importance=pd.DataFrame({"feature":names,"mean_abs_standardized_coefficient":magnitude})
    # 依平均絕對係數降序排序。
    importance=importance.sort_values("mean_abs_standardized_coefficient",ascending=False)
    # 輸出完整人工特徵係數表。
    importance.to_csv(TABLE/"engineered_feature_coefficients.csv",index=False)
    # 取前十二名供圖表展示。
    top_fe=importance.head(12).iloc[::-1]
    fig,ax=plt.subplots(figsize=(9,5.5))
    ax.barh(top_fe.feature,top_fe.mean_abs_standardized_coefficient,color=GREEN)
    ax.set(xlabel="Mean absolute coefficient per standardized feature",title="M05 | Top engineered feature coefficients")
    save_plot(fig,"06_engineered_feature_coefficients.png")

    # 預測官方開發集的標籤。
    pred=model.predict(Xdev)
    # 取得官方開發集的預測機率。
    prob=model.predict_proba(Xdev)
    # 建立提交用的 ID 與標籤表。
    prediction = pd.DataFrame({"instance_id": dev.instance_id, "label": pred})
    # 讀取官方提交模板。
    template = read_data("dev", "submission_template")
    # 確認提交樣本 ID 集合一致。
    if set(template.instance_id) != set(prediction.instance_id):
        raise ValueError("提交模板 ID 不一致")
    # 依模板順序對齊預測結果，並驗證一對一合併。
    prediction = template[["instance_id"]].merge(prediction, on="instance_id", validate="one_to_one")
    # 輸出開發集提交檔。
    prediction.to_csv(OUT / "dev_submission.csv", index=False)
    # 讀取官方開發集參考資料。
    ref = read_data("dev", "reference")
    # 依 ID 對齊並確認真實標籤一致。
    if not np.array_equal(ref.set_index("instance_id").loc[dev.instance_id, "label"].to_numpy(),
                          dev.label.to_numpy()):
        raise ValueError("參考與 participant 標籤不一致")
    # 計算開發集一致性指標及配對細節。
    soft, hard, pairs = paired_metrics(ref, prediction)
    pairs.to_csv(TABLE / "dev_consistency.csv", index=False)

    # 計算開發集基本評估指標。
    dev_score = scores(model, Xdev, dev.label.to_numpy())
    # 補充 Macro F1、SoftCons、HardCons 及配對數量。
    dev_score.update(macro_f1=float(f1_score(dev.label, pred, average="macro", zero_division=0)),
                     soft_cons=soft, hard_cons=hard, reversible_pairs=len(pairs))
    # 計算完整訓練集的基本指標。
    train_score = scores(model, Xfull, yfull)
    # 取得完整訓練集預測標籤。
    train_pred=model.predict(Xfull)
    # 計算完整訓練集一致性指標。
    st,ht,pt=paired_metrics(train_ref,pd.DataFrame({"instance_id":train.instance_id,"label":train_pred}))
    # 補充訓練集 Macro F1 與一致性指標。
    train_score.update(macro_f1=float(f1_score(yfull,train_pred,average="macro",zero_division=0)),
                       soft_cons=st,hard_cons=ht,reversible_pairs=len(pt))
    pt.to_csv(TABLE/"train_consistency.csv",index=False)
    # 建立摘要，記錄模型名稱、特徵數、WordNet 版本及分數。
    summary = {"model":"M05_TFIDF_FE_LogisticRegression","engineered_feature_count":len(names),"wordnet_version":wn.get_version(),"selected_trial": winner, "train": train_score, "official_dev": dev_score,
               "scoring_note": "SoftCons/HardCons: local implementation; not official scorer"}
    # 將實驗摘要保存為 JSON。
    (OUT / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    # 將訓練及開發集分數保存為 CSV。
    pd.DataFrame({"train": train_score, "official_dev": dev_score}).to_csv(TABLE / "final_metrics.csv")
    # 產生各類別 Precision、Recall、F1 等分類報告。
    report = pd.DataFrame(classification_report(dev.label, pred, labels=LABELS,
                    output_dict=True, zero_division=0)).T
    report.to_csv(TABLE / "classification_report.csv")
    # 複製開發集文字及真實標籤供錯誤分析。
    detail = dev[["instance_id", "text1", "text2", "label"]].copy()
    # 加入預測標籤欄位。
    detail["prediction"] = pred
    # 標記每筆預測是否正確。
    detail["correct"] = detail.label == detail.prediction
    # 依分類器類別順序逐欄保存預測機率。
    for j, label in enumerate(model.classes_):
        detail[f"prob_{label}"] = prob[:, j]
    # 保存全部預測細節。
    detail.to_csv(TABLE / "dev_predictions.csv", index=False)
    # 另存錯誤分類樣本。
    detail.loc[~detail.correct].to_csv(TABLE / "dev_errors.csv", index=False)

    # 建立圖表使用的簡短類別名稱。
    short = {"BACKWARD_ENTAILMENT":"Backward", "EQUIVALENCE":"Equivalence",
             "FORWARD_ENTAILMENT":"Forward", "NEGATIVE_OTHER":"Other"}
    # 計算混淆矩陣：列為真實類別、欄為預測類別。
    cm = confusion_matrix(dev.label, pred, labels=LABELS)
    # 保存混淆矩陣數值。
    pd.DataFrame(cm, index=LABELS, columns=LABELS).to_csv(TABLE / "confusion_matrix.csv")
    # 建立混淆矩陣圖表。
    fig, ax = plt.subplots(figsize=(7, 6))
    # 使用自訂色階呈現樣本數量。
    im = ax.imshow(cm, cmap=LinearSegmentedColormap.from_list("beige", [BG, GREEN, "#243E45"]))
    # 遍歷四個真實類別。
    for i in range(4):
        # 遍歷四個預測類別。
        for j in range(4):
            # 在每個矩陣格內顯示樣本數量。
            ax.text(j, i, str(cm[i,j]), ha="center", va="center",
                    color="white" if cm[i,j] > cm.max()*.55 else INK)
    # 設定預測類別的橫軸刻度。
    ax.set_xticks(range(4), [short[x] for x in LABELS], rotation=20, ha="right")
    # 設定真實類別的縱軸刻度。
    ax.set_yticks(range(4), [short[x] for x in LABELS])
    ax.set(xlabel="Predicted", ylabel="Gold", title="M05 | Official Development Confusion Matrix")
    fig.colorbar(im, ax=ax)
    save_plot(fig, "04_confusion_matrix.png")

    # 選取五項最終評估指標。
    keys = ["accuracy", "weighted_f1", "macro_f1", "soft_cons", "hard_cons"]
    fig, ax = plt.subplots(figsize=(9, 5))
    # 按指定順序擷取開發集分數。
    vals = [dev_score[k] for k in keys]
    # 繪製最終指標長條圖。
    bars = ax.bar(["Accuracy", "Weighted F1", "Macro F1", "SoftCons", "HardCons"],
                  vals, color=[BLUE,GREEN,BROWN,BLUE,GREEN])
    # 以百分比標示分數。
    ax.bar_label(bars, labels=[f"{v:.2%}" for v in vals], padding=4)
    ax.set(ylim=(0,1.14), ylabel="Score", title="M05 | Final Development Metrics")
    save_plot(fig, "05_final_metrics.png")
    # 印出完整實驗摘要。
    print(json.dumps(summary, indent=2))
    print("Saved:", OUT)


# 載入已保存模型對新資料執行預測。
def predict(input_path, output_path):
    # 讀取待預測 CSV 並保留文字欄位。
    df = pd.read_csv(input_path, dtype=str, keep_default_na=False)
    # 檢查必要欄位及 ID 唯一性。
    if not {"instance_id", *TEXT}.issubset(df.columns) or df.instance_id.duplicated().any():
        raise ValueError("測試資料需要唯一 instance_id，以及 text1、text2")
    # 確認 WordNet 語料庫可用。
    wordnet_ready()
    # 載入模型及前處理套件。
    bundle=joblib.load(MODELS/"m05_feature_lr.joblib")
    # 抽取新資料特徵並使用已保存的前處理器轉換。
    text,fe,_=transform_features(df,raw_features(df),bundle)
    # 依訓練時的權重融合文字與人工特徵。
    X=fuse(text,fe,bundle["feature_weight"])
    # 建立預測輸出檔的父目錄。
    output_path.parent.mkdir(parents=True,exist_ok=True)
    # 輸出樣本 ID 及模型預測類別。
    pd.DataFrame({"instance_id":df.instance_id,
                  "label":bundle["classifier"].predict(X)}).to_csv(output_path,index=False)


# 只有直接執行此檔案時才處理命令列。
if __name__ == "__main__":
    # 建立命令列參數解析器。
    parser = argparse.ArgumentParser()
    # 可選擇指定待預測 CSV 路徑。
    parser.add_argument("--predict", type=Path)
    # 指定預測結果輸出路徑。
    parser.add_argument("--output", type=Path, default=OUT / "test_submission.csv")
    # 解析使用者提供的參數。
    args = parser.parse_args()
    # 若指定預測檔案則進入推論模式。
    if args.predict:
        predict(args.predict, args.output)
    else:
        # 未指定預測檔案時執行完整訓練。
        main()
