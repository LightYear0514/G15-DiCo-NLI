"""M07 – TF-IDF + Feature Engineering + XGBoost（DiCo-NLI Track 1 English）"""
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
# 使用 CSR 稀疏矩陣及水平矩陣拼接。
from scipy.sparse import csr_matrix, hstack
# 對不同欄位套用不同文字轉換器。
from sklearn.compose import ColumnTransformer
# 將文字轉為 TF-IDF 向量。
from sklearn.feature_extraction.text import TfidfVectorizer
# 匯入 XGBoost 分類器。
from xgboost import XGBClassifier
# 分層且依群組切分資料，降低配對洩漏。
from sklearn.model_selection import StratifiedGroupKFold
# 匯入分類正確率、F1、分類報告、混淆矩陣及對數損失指標。
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix, log_loss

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
# 指定前提與假設文字欄位。
TEXT = ["text1", "text2"]
# 設定四種分類標籤並固定排序。
LABELS = sorted(["EQUIVALENCE", "FORWARD_ENTAILMENT", "BACKWARD_ENTAILMENT", "NEGATIVE_OTHER"])
# 設定圖表使用的簡短標籤。
SHORT = {"BACKWARD_ENTAILMENT":"Backward", "EQUIVALENCE":"Equivalence",
         "FORWARD_ENTAILMENT":"Forward", "NEGATIVE_OTHER":"Other"}
# 設定交換兩句文字後的可逆標籤對應關係。
REV = {"EQUIVALENCE":"EQUIVALENCE", "FORWARD_ENTAILMENT":"BACKWARD_ENTAILMENT",
       "BACKWARD_ENTAILMENT":"FORWARD_ENTAILMENT"}
# 設定圖表背景及各項配色。
BG, BLUE, GREEN, BROWN, INK = "#F5EFE2", "#567787", "#658574", "#B78352", "#3D352C"

# 2 × 2 × 3 × 2 × 2 = 48 個不同組合。
# 定義網格搜尋的超參數候選值。
GRID = {
    # 比較單詞特徵與單詞加相鄰雙詞特徵。
    "ngram_range": [(1, 1), (1, 2)],
    # 設定詞彙至少出現於多少份文件才保留。
    "min_df": [1, 2],
    # 比較不同決策樹最大深度，控制模型複雜度。
    "max_depth": [2, 4, 6],
    # 學習率控制每輪新增樹對預測的修正幅度。
    "learning_rate": [0.05, 0.1],
    # L2 正則化係數控制葉節點權重的懲罰強度。
    "reg_lambda": [1.0, 5.0],
}
# 探查組以 M04 最佳參數為起點，另加入 39 個人工特徵。
BASE = dict(ngram_range=(1, 1), min_df=2, max_depth=6,
            learning_rate=0.1, reg_lambda=1.0)
# 預設每組訓練 300 個 boosting rounds。
MAX_ROUNDS = 300
# 每隔 10 輪建立一個分類指標檢查點。
CHECKPOINT_STEP = 10
# 預設使用四個運算執行緒。
THREADS = 4
# 將標籤清單轉為陣列，方便依索引還原文字標籤。
LABEL_ARRAY = np.array(LABELS)
# 建立文字標籤到整數類別 ID 的對照表。
LABEL_TO_ID = {name:i for i,name in enumerate(LABELS)}
# 統一 Matplotlib 圖表外觀。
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


# 依資料切分名稱及檔案種類讀取官方 CSV。
def read_data(split, kind="participant_labeled"):
    # 組合官方資料檔名。
    stem = f"dico_nli_{split}_track1_{kind}"
    # 依序尋找原名及帶有下載後綴的檔案。
    file = next((p for p in [DATA/f"{stem}.csv", DATA/f"{stem}(1).csv"] if p.exists()), None)
    # 若找不到任何候選檔案則報錯。
    if file is None:
        raise FileNotFoundError(f"請將 {stem}.csv 放在 {DATA}")
    # 將欄位讀為字串並保留空字串。
    df = pd.read_csv(file, dtype=str, keep_default_na=False)
    # 檢查 ID 欄位是否存在且不為空、不重複。
    if "instance_id" not in df or df.instance_id.eq("").any() or df.instance_id.duplicated().any():
        raise ValueError(f"instance_id 缺失或重複：{file}")
    # 回傳讀取完成的資料表。
    return df


# 建立前提與假設各自獨立的 TF-IDF 轉換器。
def make_vectorizer(cfg):
    # 與 M01 相同：分開編碼前提和假設，保留順序及否定詞。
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

@lru_cache(maxsize=40000)
# 查詢詞彙的反義詞語意集合。
def antonyms(token):
    # 建立上位詞集合。
    out=set()
    # 逐一處理可能詞義。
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

# 從有順序的兩個句子抽取人工特徵。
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


# 將人工特徵轉為 CSR 稀疏矩陣，明確保存所有數值（包含零）。
def explicit_numeric_csr(fe):
    # XGBoost 對 CSR 中未儲存的元素當作 missing。人工特徵的 0
    # 本身可能有意義（例如沒有否定詞），所以全部明確儲存，包括零。
    # 將人工特徵轉成 float32 陣列。
    values=np.asarray(fe,dtype=np.float32)
    # 檢查所有數值是否有限，避免 NaN 或無窮大。
    if not np.isfinite(values).all():
        raise ValueError("人工特徵含 NaN / Inf")
    # 取得樣本數 n 與人工特徵數 m。
    n,m=values.shape
    # 為每筆樣本建立完整的欄位索引。
    idx=np.tile(np.arange(m,dtype=np.int32),n)
    # 建立 CSR 每列資料的起始位置，每列固定儲存 m 個元素。
    ptr=np.arange(0,(n+1)*m,m,dtype=np.int64)
    # 以資料值、欄位索引及列指標建立矩陣，保留明確的零值。
    return csr_matrix((values.ravel(),idx,ptr),shape=(n,m))


# 水平合併文字向量與人工特徵。
def fuse(text,fe):
    # 決策樹不需要線性分類器的 StandardScaler、feature_weight。
    # 明確保留人工特徵 0，稀疏 TF-IDF 的原本儲存方式則與 M04 相同。
    # 將人工特徵轉為保留零值的 CSR 矩陣。
    block=explicit_numeric_csr(fe)
    # 沿欄方向拼接兩種特徵，輸出 CSR 格式。
    result=hstack([csr_matrix(text),block],format="csr")
    # 檢查儲存元素數是否等於兩區塊總和；nnz 包含明確儲存的零。
    if result.nnz != text.nnz+block.nnz:
        raise RuntimeError("拼接時人工特徵的明確零值未保留")
    # 回傳合併完成的特徵矩陣。
    return result


# 以訓練資料擬合文字向量器，並建立融合特徵。
def fit_features(df,raw,cfg):
    # 所有 TF-IDF 詞彙表（含共用 cosine）只能由此訓練集合 fit。
    # 建立分開編碼前提與假設的向量器。
    v=make_vectorizer(cfg)
    # 在訓練文字上擬合詞彙表與 IDF，並轉為 CSR。
    text=csr_matrix(v.fit_transform(df[TEXT]))
    # 建立兩句共用的 TF-IDF 向量器。
    shared=shared_vectorizer(cfg)
    # 合併兩欄訓練文字，用於擬合共同詞彙空間。
    shared.fit(pd.concat([df.text1,df.text2],ignore_index=True))
    # 將餘弦相似度加入人工特徵。
    fe=add_cosine(df,raw,shared)
    # 保存向量器、人工特徵欄位順序及文字向量維度。
    state={"vectorizer":v,"shared":shared,"feature_names":fe.columns.tolist(),
           "tfidf_dimensions":int(text.shape[1])}
    # 回傳融合矩陣、人工特徵表及轉換狀態。
    return fuse(text,fe),fe,state


# 使用已擬合的狀態轉換新資料，不重新學習詞彙表。
def transform_features(df,raw,state):
    # 使用既有向量器轉換文字。
    text=csr_matrix(state["vectorizer"].transform(df[TEXT]))
    # 補上餘弦相似度並依訓練時的欄位順序排列。
    fe=add_cosine(df,raw,state["shared"])[state["feature_names"]]
    # 確認文字向量維度與訓練時相同。
    if text.shape[1]!=state["tfidf_dimensions"]:
        raise ValueError("TF-IDF 維度不一致")
    # 回傳融合矩陣及人工特徵表。
    return fuse(text,fe),fe



# 將文字類別轉換為 XGBoost 使用的整數 ID。
def encode(y):
    return np.array([LABEL_TO_ID[x] for x in y], dtype=np.int32)


# 建立指定超參數、訓練輪數及執行緒數的分類器。
def make_classifier(cfg, rounds, threads):
    # 四分類機率；hist 建樹可直接處理稀疏 TF-IDF。
    # boosting round 代表一輪加法建樹；此四分類通常每輪有四棵樹。
    return XGBClassifier(
        # 使用多類別機率目標，類別數為四。
        objective="multi:softprob", num_class=len(LABELS),
        # 記錄多類別對數損失並指定 boosting 輪數。
        eval_metric="mlogloss", n_estimators=rounds,
        # 設定樹深及學習率。
        max_depth=cfg["max_depth"], learning_rate=cfg["learning_rate"],
        # 設定 L2 正則化，L1 正則化設為零。
        reg_lambda=cfg["reg_lambda"], reg_alpha=0.0,
        # 每輪使用部分樣本及特徵，並設定最小子節點權重。
        subsample=0.8, colsample_bytree=0.8, min_child_weight=1,
        # 不設額外分裂增益門檻，採直方圖建樹並限制分箱數。
        gamma=0, tree_method="hist", max_bin=64,
        # 指定執行緒、亂數種子與訊息輸出等級。
        n_jobs=threads, random_state=SEED, verbosity=0,
    )


# 將每筆樣本最大機率所在欄位轉回原始文字類別。
def decode(prob):
    return LABEL_ARRAY[np.argmax(prob, axis=1)]


# 依訓練與驗證損失的變化偵測啟發式過擬合警訊。
def detect_overfit(history, delta=0.01, consecutive=5):
    # 連續 5 輪驗證 loss 超過先前最低值 + delta，
    # 同時訓練 loss 比該最低點的訓練 loss 更低，記錄第一輪警訊。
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
                return row["round"]-consecutive+1
        else:
            # 條件不連續成立時重新計數。
            streak=0
    # 沒有符合條件的警訊則回傳 None。
    return None


# 統一計算分類結果與預測機率的評估指標。
def metrics(y, pred, prob):
    # 回傳人工特徵字典，以下各鍵對應一個數值欄位。
    return {
        # 計算正確分類比例。
        "accuracy": float(accuracy_score(y, pred)),
        # 計算依各類別樣本數加權的 F1。
        "weighted_f1": float(f1_score(y, pred, average="weighted", zero_division=0)),
        # 對各類別 F1 等權平均。
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        # 依真實類別的預測機率計算多類別對數損失。
        "log_loss": float(log_loss(y, prob, labels=LABELS)),
    }


# 計算方向一致性指標及配對明細。
def directional(reference, ids, pred):
    # 只在模型評估階段使用 reverse_pair_id，絕不加入文字特徵。
    # 將 ID 轉為清單。
    ids = list(ids)
    # 確認 ID 數量與預測數量一致且不重複。
    if len(ids) != len(pred) or len(set(ids)) != len(ids):
        raise ValueError("ID 數量錯誤")
    # 以 ID 對齊參考標籤。
    gold = reference.set_index("instance_id").loc[ids]
    # 建立 ID 到預測標籤的對照表。
    p = dict(zip(ids, pred))
    # 建立已處理配對集合及結果清單。
    seen, rows = set(), []
    # 逐筆檢查參考樣本。
    for i, row in gold.iterrows():
        # 排除未定義反向標籤的類別。
        if row.label not in REV:
            continue
        # 取得反向樣本 ID。
        j = row.reverse_pair_id
        # 檢查反向樣本存在、不是自己、雙向連結及標籤一致。
        if (j not in gold.index or j == i or
            gold.loc[j, "reverse_pair_id"] != i or gold.loc[j, "label"] != REV[row.label]):
            raise ValueError(f"可逆配對缺失或不一致：{i}")
        # 建立不受 ID 順序影響的配對鍵值。
        key = frozenset((i, j))
        # 跳過已處理配對，避免雙重計數。
        if key in seen:
            continue
        # 記錄已處理的配對。
        seen.add(key)
        # 取出正向與反向預測。
        a, b = p[i], p[j]
        # 記錄配對 ID、真實標籤及兩個預測。
        rows.append({"instance_id":i, "reverse_pair_id":j,
                     "gold":row.label, "prediction":a, "reverse_prediction":b,
                     # SoftCons：兩個預測符合可逆標籤對應。
                     "soft":int(a in REV and REV[a] == b),
                     # HardCons：兩個方向的預測皆符合真實標籤。
                     "hard":int(a == row.label and b == gold.loc[j, "label"])})
    # 若無可評分配對則停止。
    if not rows:
        raise ValueError("無可逆配對")
    # 將配對結果轉為表格。
    detail = pd.DataFrame(rows)
    # 回傳兩項一致性比例、配對數量及明細。
    return {"soft_cons":float(detail.soft.mean()), "hard_cons":float(detail.hard.mean()),
            "reversible_pairs":len(detail)}, detail


# 檢查兩種資料檔的真實標籤是否一致。
def check_reference(df, ref):
    # 依 participant 的 ID 順序排列 reference 標籤。
    aligned = ref.set_index("instance_id").loc[df.instance_id, "label"].to_numpy()
    # 逐項比較對齊後的標籤。
    if not np.array_equal(aligned, df.label.to_numpy()):
        raise ValueError("reference 與 participant 標籤不吻合")


# 統一儲存圖表。
def save_fig(fig, name):
    # 輸出高解析度 PNG 並裁切多餘空白。
    fig.savefig(FIG/name, dpi=220, bbox_inches="tight", facecolor=BG, pad_inches=.2)
    # 關閉圖表以釋放資源。
    plt.close(fig)


# 繪製 boosting 過程的損失、分類表現及泛化差距。
def plot_history(history, checkpoints, best_round, warning_round, prefix, title):
    # 將每輪損失與檢查點紀錄轉為表格。
    h=pd.DataFrame(history)
    c=pd.DataFrame(checkpoints)
    # 損失使用每輪紀錄，F1 及正確率使用檢查點紀錄。
    for metric, label, data in [("log_loss","Multiclass Log Loss",h),
                                ("weighted_f1","Weighted F1",c),
                                ("accuracy","Accuracy",c)]:
        # 建立排名圖。
        fig,ax=plt.subplots(figsize=(9,5))
        # 繪製訓練集指標曲線。
        ax.plot(data["round"],data[f"train_{metric}"],color=BLUE,lw=2,label="Train")
        # 繪製內部驗證集指標曲線。
        ax.plot(data["round"],data[f"val_{metric}"],color=BROWN,lw=2,label="Internal validation")
        # 以虛線標出依 F1 選出的最佳輪數。
        ax.axvline(best_round,color=GREEN,linestyle="--",label=f"Selected F1 round={best_round}")
        # 若有過擬合警訊，以陰影標示警訊開始至最後一輪。
        if warning_round is not None:
            ax.axvspan(warning_round,h["round"].max(),color=BROWN,alpha=.10,
                       label=f"Overfit warning={warning_round}")
        # 設定座標軸與圖名。
        ax.set(xlabel="Boosting round",ylabel=label,title=f"{title} | {label}")
        # 分類分數限制在適合 0 至 1 的顯示範圍。
        if metric!="log_loss":
            ax.set_ylim(0,1.05)
        # 加入淡色格線。
        ax.grid(alpha=.2)
        # 顯示圖例。
        ax.legend(facecolor=BG)
        save_fig(fig,f"{prefix}_{metric}.png")
    # 另外繪製訓練與驗證 Weighted F1 的差距。
    fig,ax=plt.subplots(figsize=(9,4.5))
    # 差距為訓練 F1 減去驗證 F1。
    ax.plot(c["round"],c.train_weighted_f1-c.val_weighted_f1,color=BROWN)
    # 標記選定輪數。
    ax.axvline(best_round,color=GREEN,linestyle="--")
    ax.set(xlabel="Boosting round",ylabel="Train F1 − Validation F1",
           title=title+" | Generalization Gap")
    # 加入淡色格線。
    ax.grid(alpha=.2)
    save_fig(fig,f"{prefix}_gap.png")


# 主訓練流程，接受訓練輪數與執行緒參數。
def train(rounds=MAX_ROUNDS,threads=THREADS):
    # 確認 WordNet 已可使用。
    wordnet_ready()
    # 逐一建立實驗輸出資料夾。
    for folder in (OUT, FIG, TABLE, MODELS):
        folder.mkdir(parents=True, exist_ok=True)
    # 讀取完整官方訓練資料。
    tr_full = read_data("train")
    # 讀取官方開發資料。
    dev = read_data("dev")
    # 讀取訓練集參考資料。
    train_ref = read_data("train", "reference")
    # 讀取開發集參考資料。
    dev_ref = read_data("dev", "reference")
    # 檢查訓練集及開發集的欄位與標籤。
    for df in (tr_full, dev):
        # 確認文字、群組 ID 與標籤欄位存在。
        if not set(TEXT+["pair_id","label"]).issubset(df.columns):
            raise ValueError("缺少必要欄位")
        # 確認標籤合法且群組 ID 不為空。
        if not df.label.isin(LABELS).all() or df.pair_id.eq("").any():
            raise ValueError("未知標籤或缺少 pair_id")
    # 確認官方訓練集與開發集沒有共同群組。
    if set(tr_full.pair_id) & set(dev.pair_id):
        raise ValueError("train/dev 配對重疊")
    # 核對訓練集的參考標籤。
    check_reference(tr_full, train_ref)
    # 與 M01 相同的單折、約 80/20 分組切分。
    # 建立五折分層群組切分器。
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    # 只取第一折，形成約 80/20 的內部切分。
    ti, vi = next(splitter.split(tr_full[TEXT], tr_full.label, groups=tr_full.pair_id))
    # 依索引建立內部訓練集與驗證集。
    tr, val = tr_full.iloc[ti].copy(), tr_full.iloc[vi].copy()
    # 檢查內部訓練與驗證是否有配對重疊。
    if set(tr.pair_id) & set(val.pair_id):
        raise ValueError("內部切分有配對洩漏")
    # 確認兩集合都包含全部四個類別。
    if set(tr.label) != set(LABELS) or set(val.label) != set(LABELS):
        raise ValueError("內部切分缺類別")
    # 輸出樣本切分紀錄以供重現實驗。
    pd.concat([tr[["instance_id"]].assign(split="train"),
               val[["instance_id"]].assign(split="validation")]).to_csv(
        TABLE/"internal_split.csv", index=False)
    # 顯示各資料集合的筆數。
    print(f"Internal train: {len(tr)}, internal validation: {len(val)}, official dev: {len(dev)}")

    # 一次取出不依全資料統計的 38 個逐對特徵，依不同 TF-IDF 設定補上 cosine。
    # 不使用 instance_id、pair_id 或 gold label 作為模型輸入。
    # 只從文字抽取特徵；WordNet 是外部英文詞彙知識，不用 PhrasIS。
    print("Extracting lexical and directional features...",flush=True)
    # 預先抽取兩份資料的固定人工特徵。
    raw_tr,raw_val=raw_features(tr),raw_features(val)
    print(f"Engineered feature count: {raw_tr.shape[1]+1}",flush=True)
    # 建立前處理結果快取。
    cache={}
    results=[]
    # 依向量設定取得快取特徵，再套用當前人工特徵權重。
    def vectors(cfg):
        # 以 n-gram 與最低文件頻率作為快取鍵。
        key=(tuple(cfg["ngram_range"]),cfg["min_df"])
        # 只有尚未建立的文字設定才重新擬合。
        if key not in cache:
            # 只用內部訓練集擬合向量器並融合人工特徵。
            xt,_,state=fit_features(tr,raw_tr,cfg)
            # 用相同狀態轉換內部驗證資料。
            xv,_=transform_features(val,raw_val,state)
            # 快取訓練及驗證矩陣以避免重複抽取。
            cache[key]=(xt,xv)
        # 回傳可重複使用的兩個 CSR 矩陣。
        return cache[key]

    # 每組模型只訓練一次完整 rounds；每輪記錄 loss，
    # 用 iteration_range 讀取已訓練模型的前 r 輪預測，避免反覆重訓。
    # 建立保存各組每輪損失及檢查點的容器。
    all_histories, all_checkpoints = [], []
    # 評估單組超參數並記錄訓練時間、分類成績與方向一致性。
    def evaluate_config(cfg, trial):
        # 取得目前設定的文字特徵。
        Xtr,Xval=vectors(cfg)
        # 將兩個集合的真實標籤編碼為整數。
        ytr,yval=encode(tr.label),encode(val.label)
        # 記錄開始時間。
        start=time.perf_counter()
        # 初始化指定輪數的 XGBoost 模型。
        model=make_classifier(cfg,rounds,threads)
        # 一次完成全部 boosting 輪數並記錄兩個集合的損失。
        model.fit(Xtr,ytr,eval_set=[(Xtr,ytr),(Xval,yval)],verbose=False)
        # 取得 XGBoost 保存的評估歷史。
        raw=model.evals_result()
        # 讀取訓練集每輪的多類別對數損失。
        loss_tr=raw["validation_0"]["mlogloss"]
        # 讀取內部驗證集每輪的多類別對數損失。
        loss_val=raw["validation_1"]["mlogloss"]
        # 確認兩組歷史紀錄均包含指定輪數。
        if len(loss_tr)!=rounds or len(loss_val)!=rounds:
            raise RuntimeError("boosting round 紀錄不完整")
        # 將每輪損失整理為包含輪數的字典清單。
        history=[dict(round=r,train_log_loss=float(loss_tr[r-1]),
                      val_log_loss=float(loss_val[r-1])) for r in range(1,rounds+1)]
        # 第一輪、每 10 輪及最後一輪評估 F1 / Accuracy。
        # 建立去重且排序的檢查點輪數清單。
        checkpoint_rounds=sorted(set([1,rounds,*range(CHECKPOINT_STEP,rounds+1,CHECKPOINT_STEP)]))
        # 建立保存各檢查點評估結果的清單。
        checkpoints=[]
        # 逐一評估每個指定輪數。
        for r in checkpoint_rounds:
            # 只使用模型前 r 輪，取得訓練集的預測機率。
            tr_prob=model.predict_proba(Xtr,iteration_range=(0,r))
            # 只使用模型前 r 輪，取得驗證集的預測機率。
            val_prob=model.predict_proba(Xval,iteration_range=(0,r))
            # 將兩組機率轉成預測類別。
            tp,vp=decode(tr_prob),decode(val_prob)
            # 分別計算訓練及驗證分類指標。
            a,b=metrics(tr.label,tp,tr_prob),metrics(val.label,vp,val_prob)
            # 計算內部驗證集的本地方向一致性。
            con,_=directional(train_ref,val.instance_id,vp)
            # 整合訓練、驗證及一致性指標並加上欄位前綴。
            checkpoints.append(dict(round=r,**{f"train_{k}":v for k,v in a.items()},
                                    **{f"val_{k}":v for k,v in b.items()},
                                    **{f"val_{k}":v for k,v in con.items()}))
        # 主目標為內部 validation F1；同分以 HardCons、SoftCons、
        # 較低 Log Loss、較少輪數依序決定。
        # 依 F1、一致性、較低損失及較少輪數選擇最佳檢查點。
        best=max(checkpoints,key=lambda r:(r["val_weighted_f1"],r["val_hard_cons"],
                  r["val_soft_cons"],-r["val_log_loss"],-r["round"]))
        # 根據每輪損失歷史偵測過擬合警訊。
        warning=detect_overfit(history)
        # 整理本組超參數、最佳輪數、最低損失輪數、耗時及指標。
        row=dict(trial=trial,**cfg,rounds_run=rounds,best_round=best["round"],
                 min_val_loss_round=int(np.argmin(loss_val))+1,
                 overfit_warning_round=warning,fit_eval_seconds=time.perf_counter()-start,
                 **{k:v for k,v in best.items() if k!="round"})
        # 計算最佳檢查點的泛化差距。
        row["f1_gap"]=row["train_weighted_f1"]-row["val_weighted_f1"]
        # 即時顯示本次實驗的最佳輪數及驗證 F1。
        print(f"Trial {trial:02d} | best round={row['best_round']} | "
              f"Val F1={row['val_weighted_f1']:.4f} | params={cfg}",flush=True)
        # 回傳本組摘要、完整歷史及檢查點資料。
        return row,history,checkpoints

    # 初始觀察組包含於 48 組網格，不重複訓練。
    # 取得超參數名稱並固定其順序。
    keys=list(GRID)
    # 建立設定的唯一識別鍵。
    def key(cfg):
        return tuple(cfg[k] for k in keys)
    # 產生所有超參數組合的笛卡兒積。
    grid=[dict(zip(keys,values)) for values in product(*(GRID[k] for k in keys))]
    # 建立執行順序清單及已出現設定集合。
    ordered,seen=[],set()
    # 先放基準組，再加入網格中的其他組合。
    for cfg in [BASE]+grid:
        # 跳過已加入的組合。
        if key(cfg) not in seen:
            # 標記設定已加入。
            seen.add(key(cfg))
            # 將設定加入實驗順序。
            ordered.append(cfg)
    # 顯示唯一組合數及每組訓練輪數。
    print(f"Unique configurations: {len(ordered)}, rounds each: {rounds}")
    # 依序執行每個超參數設定。
    for i,cfg in enumerate(ordered,start=1):
        # 取得本組評估摘要、每輪歷史及檢查點。
        row,history,checkpoints=evaluate_config(cfg,i)
        # 將結果加入清單。
        results.append(row)
        # 加上試驗編號後保存每輪歷史。
        all_histories.extend(dict(trial=i,**r) for r in history)
        # 加上試驗編號後保存檢查點資料。
        all_checkpoints.extend(dict(trial=i,**r) for r in checkpoints)
        # 每組完成立即保存，中斷時仍能讀取既有紀錄。
        # 輸出截至目前的所有試驗摘要。
        pd.DataFrame(results).to_csv(TABLE/"search_results.csv",index=False)
        # 輸出每一輪的損失歷史。
        pd.DataFrame(all_histories).to_csv(TABLE/"all_round_history.csv",index=False)
        # 輸出各檢查點的分類與一致性指標。
        pd.DataFrame(all_checkpoints).to_csv(TABLE/"round_checkpoints.csv",index=False)
        # 第一組為初始觀察模型，額外儲存其詳細紀錄與圖表。
        if i==1:
            pd.DataFrame(history).to_csv(TABLE/"probe_history.csv",index=False)
            pd.DataFrame(checkpoints).to_csv(TABLE/"probe_checkpoints.csv",index=False)
            # 輸出初始觀察組的 JSON 摘要。
            (OUT/"probe_summary.json").write_text(json.dumps(row,indent=2),encoding="utf-8")
            plot_history(history,checkpoints,row["best_round"],row["overfit_warning_round"],
                         "01_probe","M07 | Initial Model")

    # 將所有試驗摘要轉成資料表。
    df=pd.DataFrame(results)
    # 依驗證 F1、一致性、損失、輪數及試驗編號排序。
    ranked=df.sort_values(["val_weighted_f1","val_hard_cons","val_soft_cons",
                           "val_log_loss","best_round","trial"],
                          ascending=[False,False,False,True,True,True])
    # 儲存排序後的完整結果。
    ranked.to_csv(TABLE/"search_results_ranked.csv",index=False)
    # 取出排名第一的試驗編號。
    best_id=int(ranked.iloc[0].trial)
    # 從原始結果清單取得最佳試驗的完整紀錄。
    winner=next(row for row in results if row["trial"]==best_id)
    # 只擷取模型需要的超參數。
    cfg={k:winner[k] for k in keys}
    # 取得最佳試驗所選定的 boosting 輪數。
    best_round=winner["best_round"]
    # 儲存最佳設定與結果。
    (OUT/"best_config.json").write_text(json.dumps(winner,indent=2),encoding="utf-8")
    # 篩選最佳試驗的完整歷史與檢查點並繪圖。
    plot_history([r for r in all_histories if r["trial"]==best_id],
                 [r for r in all_checkpoints if r["trial"]==best_id],
                 best_round,winner["overfit_warning_round"],"02_best_trial","M07 | Best Configuration")
    # 取得前十名結果並反轉順序，方便水平長條圖展示。
    top=ranked.head(10).iloc[::-1]
    # 建立排名圖。
    fig,ax=plt.subplots(figsize=(9,5))
    # 繪製水平 F1 長條圖。
    bars=ax.barh([f"Trial {i}" for i in top.trial],top.val_weighted_f1,color=GREEN)
    # 在長條旁標示分數。
    ax.bar_label(bars,fmt="%.4f",padding=4)
    # 設定橫軸範圍及圖表標題。
    ax.set(xlim=(0,1.12),xlabel="Internal validation Weighted F1",
           title="M07 | Top 10 Configurations")
    # 儲存前十名圖表。
    save_fig(fig,"03_top10_parameters.png")

    # 選定參數與輪數後，使用完整官方 train 重新擬合。
    # 在完整官方訓練集重新擬合向量器並取得融合特徵。
    Xfull,rawfull,state=fit_features(tr_full,raw_features(tr_full),cfg)
    # 使用完整訓練集所建立的狀態轉換官方開發集。
    Xdev,rawdev=transform_features(dev,raw_features(dev),state)
    # 以選定的最佳輪數初始化最終模型。
    model=make_classifier(cfg,best_round,threads)
    # 在完整官方訓練集重新訓練模型。
    model.fit(Xfull,encode(tr_full.label),verbose=False)
    joblib.dump({**state,"classifier":model,"labels":LABELS,
                 "config":cfg,"best_round":best_round},MODELS/"m07_feature_xgboost.joblib")
    # 保存人工特徵原值，ID 僅供輸出及核對。
    # ID 僅用於特徵表核對，模型未使用 ID。
    for df0,raw,name in [(tr_full,rawfull,"train"),(dev,rawdev,"dev")]:
        output=raw.copy()
        output.insert(0,"instance_id",df0.instance_id.to_numpy())
        output.to_csv(TABLE/f"{name}_engineered_features.csv",index=False)

    # XGBoost gain：各特徵被用於分裂時的平均增益。
    # 未出現在 gain dict 的欄位未被用於分裂，記為 0。
    # 取得各特徵被用於樹分裂時的平均增益字典。
    gain=model.get_booster().get_score(importance_type="gain")
    # 取出人工特徵名稱，順序與融合矩陣一致。
    names=state["feature_names"]
    # 取得文字特徵維度，作為人工特徵的起始欄位偏移量。
    offset=state["tfidf_dimensions"]
    # 依 XGBoost 的 f索引 對應人工特徵，未使用的特徵增益記為零。
    imp=pd.DataFrame({"feature":names,"gain":[float(gain.get(f"f{offset+i}",0.0))
                       for i in range(len(names))]})
    # 依平均分裂增益由高至低排序。
    imp=imp.sort_values("gain",ascending=False)
    # 將人工特徵的增益分析輸出成 CSV。
    imp.to_csv(TABLE/"engineered_feature_gain.csv",index=False)
    # 選取前十二項並反轉排列，供水平長條圖使用。
    top_fe=imp.head(12).iloc[::-1]
    fig,ax=plt.subplots(figsize=(9,5.5))
    # 以水平長條圖呈現人工特徵平均分裂增益。
    ax.barh(top_fe.feature,top_fe.gain,color=GREEN)
    # 設定增益圖的座標標籤及標題；增益不代表因果關係。
    ax.set(xlabel="Average split gain",title="M07 | Top engineered features by gain")
    # 儲存人工特徵增益圖。
    save_fig(fig,"07_engineered_feature_gain.png")

    # 取得完整訓練集的預測機率。
    train_prob=model.predict_proba(Xfull)
    # 取得官方開發集的預測機率。
    prob=model.predict_proba(Xdev)
    # 將機率轉換為文字標籤。
    tp,pred=decode(train_prob),decode(prob)
    # 核對官方開發集參考標籤。
    check_reference(dev,dev_ref)
    # 計算兩個集合的分類評估指標。
    a,b=metrics(tr_full.label,tp,train_prob),metrics(dev.label,pred,prob)
    # 分別處理兩個集合的方向一致性。
    for df0,pr,ref,sco,name in [(tr_full,tp,train_ref,a,"train"),(dev,pred,dev_ref,b,"dev")]:
        # 取得一致性指標與詳細配對結果。
        d,detail=directional(ref,df0.instance_id,pr)
        # 將一致性指標加入原有評估結果。
        sco.update(d)
        # 保存各集合的配對明細。
        detail.to_csv(TABLE/f"{name}_consistency.csv",index=False)
    summary={"model":"M07_TFIDF_FE_XGBoost","seed":SEED,
             "engineered_feature_count":len(names),"wordnet_version":wn.get_version(),
             "best_config":winner,"train":a,"official_dev":b,
             # 註明一致性分數為本地實作，並非官方評分器。
             "score_note":"Local SoftCons/HardCons, not official scorer",
             # 註明模型輸出機率不保證經過校準。
             "probability_note":"XGBoost softprob probabilities; calibration not guaranteed"}
    # 輸出 JSON 格式的實驗摘要。
    (OUT/"metrics.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    # 輸出 CSV 格式的最終指標。
    pd.DataFrame({"train":a,"official_dev":b}).to_csv(TABLE/"final_metrics.csv")

    # 建立開發集提交資料表。
    submission=pd.DataFrame({"instance_id":dev.instance_id,"label":pred})
    # 讀取官方開發集提交模板。
    template=read_data("dev","submission_template")
    # 檢查預測與模板 ID 是否一致。
    if set(template.instance_id)!=set(submission.instance_id):
        raise ValueError("提交模板 ID 不一致")
    # 依模板順序合併預測並輸出 CSV。
    template[["instance_id"]].merge(submission,on="instance_id",validate="one_to_one").to_csv(
        OUT/"dev_submission.csv",index=False)
    # 複製原始 ID、文字及真實標籤作為分析表。
    detail=dev[["instance_id",*TEXT,"label"]].copy()
    # 加入預測標籤。
    detail["prediction"]=pred
    # 標記每筆預測是否正確。
    detail["correct"]=detail.label.eq(detail.prediction)
    # 依類別順序加入各類別的預測機率欄位。
    for i,name in enumerate(LABELS):
        detail[f"prob_{name}"]=prob[:,i]
    # 保存所有開發集預測結果。
    detail.to_csv(TABLE/"dev_predictions.csv",index=False)
    # 另外保存錯誤預測，方便分析。
    detail[~detail.correct].to_csv(TABLE/"dev_errors.csv",index=False)
    # 產生各類別的 Precision、Recall、F1 及 Support。
    report=pd.DataFrame(classification_report(dev.label,pred,labels=LABELS,
                         output_dict=True,zero_division=0)).T
    # 儲存分類報告。
    report.to_csv(TABLE/"classification_report.csv")
    # 計算混淆矩陣，列為真實類別，欄為預測類別。
    cm=confusion_matrix(dev.label,pred,labels=LABELS)
    # 輸出混淆矩陣數值。
    pd.DataFrame(cm,index=LABELS,columns=LABELS).to_csv(TABLE/"confusion_matrix.csv")
    # 建立混淆矩陣圖。
    fig,ax=plt.subplots(figsize=(7,6))
    # 依數值大小套用自訂漸層色。
    im=ax.imshow(cm,cmap=LinearSegmentedColormap.from_list("beige",[BG,GREEN,"#243E45"]))
    # 逐列走訪真實類別。
    for i in range(len(LABELS)):
        # 逐欄走訪預測類別。
        for j in range(len(LABELS)):
            # 在格子中央標出樣本數，依背景深淺調整字色。
            ax.text(j,i,str(cm[i,j]),ha="center",va="center",
                    color="white" if cm[i,j]>cm.max()*.55 else INK)
    # 設定預測類別的橫軸標籤。
    ax.set_xticks(range(4),[SHORT[x] for x in LABELS],rotation=20,ha="right")
    # 設定真實類別的縱軸標籤。
    ax.set_yticks(range(4),[SHORT[x] for x in LABELS])
    ax.set(xlabel="Predicted",ylabel="Gold",title="M07 | Development Confusion Matrix")
    # 加入顏色對應數值的色條。
    fig.colorbar(im,ax=ax,shrink=.8)
    # 保存混淆矩陣圖。
    save_fig(fig,"04_confusion_matrix.png")

    # 指定最終比較的五項指標。
    ks=["accuracy","weighted_f1","macro_f1","soft_cons","hard_cons"]
    # 建立各指標在橫軸的位置。
    x=np.arange(len(ks))
    # 建立最終指標比較圖。
    fig,ax=plt.subplots(figsize=(10,5))
    # 將訓練集及開發集的長條分開排列。
    for shift,score,color,label in [(-.19,a,BLUE,"Train"),(.19,b,BROWN,"Official dev")]:
        # 依指定偏移量繪製長條。
        bars=ax.bar(x+shift,[score[k] for k in ks],.36,color=color,label=label)
        # 以百分比顯示各指標數值。
        ax.bar_label(bars,labels=[f"{score[k]:.1%}" for k in ks],padding=3)
    # 設定指標名稱。
    ax.set_xticks(x,["Accuracy","Weighted F1","Macro F1","SoftCons","HardCons"])
    # 保留長條上方顯示標籤的空間。
    ax.set_ylim(0,1.15)
    ax.set_title("M07 | Final Metrics",pad=34)
    # 將圖例放在圖表上方。
    ax.legend(loc="lower center",bbox_to_anchor=(.5,1.01),ncol=2,frameon=False)
    # 保存最終指標比較圖。
    save_fig(fig,"05_final_metrics.png")

    # 建立排名圖。
    fig,ax=plt.subplots(figsize=(9,5))
    # 建立四個類別的橫軸位置。
    x=np.arange(4)
    # 分別繪製 Precision、Recall 與 F1。
    for shift,col,color in [(-.25,"precision",GREEN),(0,"recall",BLUE),(.25,"f1-score",BROWN)]:
        # 依固定標籤順序取得指標數值。
        vals=report.loc[LABELS,col].to_numpy()
        # 利用偏移量將三項長條並排。
        bars=ax.bar(x+shift,vals,.23,color=color,label=col)
        # 標示各長條的指標數值。
        ax.bar_label(bars,fmt="%.2f",fontsize=9,padding=3)
    # 設定各類別的簡短名稱。
    ax.set_xticks(x,[SHORT[x] for x in LABELS])
    # 設定縱軸顯示範圍。
    ax.set_ylim(0,1.14)
    ax.set_title("M07 | Per-Class Development Metrics",pad=34)
    # 將三項指標的圖例排列於上方。
    ax.legend(loc="lower center",bbox_to_anchor=(.5,1.01),ncol=3,frameon=False)
    # 保存各類別表現圖。
    save_fig(fig,"06_class_performance.png")
    # 在終端機輸出完整實驗摘要。
    print(json.dumps(summary,indent=2))
    # 顯示輸出資料夾位置。
    print(f"Outputs: {OUT}")


# 載入已儲存模型並對新資料進行預測。
def predict(path,destination):
    # 讀取輸入 CSV 並保留字串格式。
    df=pd.read_csv(path,dtype=str,keep_default_na=False)
    # 檢查必要欄位及 ID 是否重複。
    if not set(["instance_id",*TEXT]).issubset(df.columns) or df.instance_id.duplicated().any():
        raise ValueError("測試 CSV 需唯一 instance_id、text1、text2")
    # 確認 WordNet 已可使用。
    wordnet_ready()
    # 載入已訓練的 M07 模型與向量器狀態。
    bundle=joblib.load(MODELS/"m07_feature_xgboost.joblib")
    # 抽取測試文字的人工特徵，並使用已保存的狀態融合。
    X,_=transform_features(df,raw_features(df),bundle)
    # 計算測試樣本的四分類預測機率。
    p=bundle["classifier"].predict_proba(X)
    # 將最大機率對應的類別索引還原為文字標籤。
    pred=np.array(bundle["labels"])[np.argmax(p,axis=1)]
    # 建立預測檔案所在的資料夾。
    destination.parent.mkdir(parents=True,exist_ok=True)
    # 將樣本 ID 與預測標籤輸出至指定 CSV。
    pd.DataFrame({"instance_id":df.instance_id,"label":pred}).to_csv(destination,index=False)


# 只有直接執行此檔案才進入命令列流程。
if __name__=="__main__":
    # 建立命令列參數解析器。
    parser=argparse.ArgumentParser()
    # 指定選用的預測資料路徑。
    parser.add_argument("--predict",type=Path)
    # 指定預測輸出路徑及預設檔名。
    parser.add_argument("--output",type=Path,default=OUT/"test_submission.csv")
    # 允許從命令列指定 boosting 輪數。
    parser.add_argument("--rounds",type=int,default=MAX_ROUNDS)
    # 允許從命令列指定執行緒數。
    parser.add_argument("--threads",type=int,default=THREADS)
    # 解析使用者提供的參數。
    args=parser.parse_args()
    # 確認輪數及執行緒數皆為正整數。
    if args.rounds<1 or args.threads<1:
        parser.error("--rounds and --threads must be positive")
    # 若指定預測檔案則進入推論模式。
    if args.predict:
        # 使用指定輸入及輸出路徑。
        predict(args.predict,args.output)
    else:
        # 未指定預測檔案時執行訓練模式。
        train(args.rounds,args.threads)
