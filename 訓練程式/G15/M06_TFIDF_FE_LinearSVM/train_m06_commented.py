"""M06 – TF-IDF + Feature Engineering + Linear SVM（DiCo-NLI Track 1 English）"""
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
# 捕捉模型求解器發出的警告。
import warnings
# 使用正規表示式進行文字分詞。
import re
# 快取詞彙查詢結果，避免重複運算。
from functools import lru_cache
# 計算字串序列相似度。
from difflib import SequenceMatcher
# 使用 WordNet 英文詞彙語意資料庫。
from nltk.corpus import wordnet as wn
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
# 使用 CSR 稀疏矩陣及水平矩陣拼接。
from scipy.sparse import csr_matrix, hstack
# 對不同欄位套用不同文字轉換器。
from sklearn.compose import ColumnTransformer
# 將文字轉為 TF-IDF 向量。
from sklearn.feature_extraction.text import TfidfVectorizer
# 匯入線性支援向量分類器。
from sklearn.svm import LinearSVC
# 辨識求解器未收斂的警告。
from sklearn.exceptions import ConvergenceWarning
# 分層且依群組切分資料，降低配對洩漏。
from sklearn.model_selection import StratifiedGroupKFold
# 匯入分類評估指標與混淆矩陣工具。
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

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

# 2 × 2 × 6 × 2 × 2 = 96 個不同組合。
# 定義網格搜尋的超參數候選值。
GRID = {
    # 比較單詞特徵與單詞加相鄰雙詞特徵。
    "ngram_range": [(1, 1), (1, 2)],
    # 設定詞彙至少出現於多少份文件才保留。
    "min_df": [1, 2],
    # 設定 SVM 的錯分懲罰參數 C，較大值通常代表較弱正則化。
    "C": [0.01, 0.1, 0.3, 1.0, 3.0, 10.0],
    # 比較不加權與依類別頻率平衡權重。
    "class_weight": [None, "balanced"],
    # 比較人工特徵相對於 TF-IDF 的權重。
    "feature_weight": [0.25, 1.0],
}
# 初始 C 探查沿用 M02 最佳 TF-IDF 與 class_weight 設定，加入人工特徵。
# 設定初始探查的固定參數，C 將另外逐一測試。
BASE = dict(ngram_range=(1, 2), min_df=2, class_weight="balanced", feature_weight=0.25)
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
    # 收集最多 4 層上位詞；A 與 B 的順序會影響涵蓋率。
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




# 建立並訓練線性 SVM，必要時提高求解器迭代上限重新訓練。
def fit_svm(cfg, X, y):
    # LinearSVC 的 C 為錯分懲罰強度，C 越大通常正則化越弱。
    # 四分類採 One-vs-Rest；squared hinge loss，並非機率輸出。
    # max_iter 只是求解器迭代上限，不是深度學習 epoch。
    # 先嘗試兩萬次迭代，若未收斂再以十萬次上限重訓。
    for limit in (20000, 100000):
        # 依目前超參數建立新的線性分類器。
        model = LinearSVC(
            # 設定錯分懲罰、類別權重及 L2 正則化。
            C=cfg["C"], class_weight=cfg["class_weight"], penalty="l2",
            # 採平方 hinge loss，自動選擇求解形式，並設定收斂容許值。
            loss="squared_hinge", dual="auto", tol=1e-4,
            # 指定求解器迭代上限與亂數種子。
            max_iter=limit, random_state=SEED,
        )
        # 捕捉模型訓練期間產生的警告。
        with warnings.catch_warnings(record=True) as caught:
            # 確保收斂警告會被記錄。
            warnings.simplefilter("always", ConvergenceWarning)
            # 使用特徵矩陣與標籤訓練模型。
            model.fit(X, y)
        # 若未捕捉到收斂警告，將本次訓練標記為已收斂。
        converged = not any(issubclass(w.category, ConvergenceWarning) for w in caught)
        # 若已收斂便不再重試。
        if converged:
            return model, True
    # 兩次均未收斂時回傳最後一個模型及 False。
    return model, False


# 計算一般分類評估指標。
def metrics(y, pred):
    # 回傳人工特徵字典，以下各鍵對應一個數值欄位。
    return {
        # 計算正確分類比例。
        "accuracy": float(accuracy_score(y, pred)),
        # 計算依各類別樣本數加權的 F1。
        "weighted_f1": float(f1_score(y, pred, average="weighted", zero_division=0)),
        # 對各類別 F1 等權平均。
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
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


# 繪製不同 C 值的訓練與驗證表現。
def plot_c_curve(df, name, title):
    # 先依 C 值排序。
    df = df.sort_values("C")
    # 建立圖表及座標區。
    fig, ax = plt.subplots(figsize=(9,5))
    # 繪製訓練集 Weighted F1。
    ax.plot(df.C, df.train_weighted_f1, "o-", color=BLUE, label="Train F1")
    # 繪製內部驗證集 Weighted F1。
    ax.plot(df.C, df.val_weighted_f1, "o-", color=BROWN, label="Internal validation F1")
    # 只從已收斂設定中尋找最佳點。
    valid = df[df.converged]
    if len(valid):
        # 優先選驗證 F1 最大者，同分選較小 C。
        top = valid.sort_values(["val_weighted_f1","C"], ascending=[False,True]).iloc[0]
        # 以虛線標示該曲線的最佳 C。
        ax.axvline(top.C, color=GREEN, linestyle="--", label=f"Best on curve C={top.C:g}")
    # 使用對數橫軸及固定 F1 顯示範圍。
    ax.set(xscale="log", xlabel="C (log scale)", ylabel="Weighted F1", title=title, ylim=(0,1.05))
    # 加入淡色格線。
    ax.grid(alpha=.2)
    # 顯示圖例。
    ax.legend(facecolor=BG)
    # 儲存 C 曲線圖。
    save_fig(fig, name)
    # 泛化差距單獨繪製，並保留完整數值於 CSV。
    # 建立泛化差距圖。
    fig, ax = plt.subplots(figsize=(9,4.5))
    # 計算訓練 F1 減去驗證 F1。
    ax.plot(df.C, df.train_weighted_f1 - df.val_weighted_f1, "o-", color=BROWN)
    # 設定泛化差距圖的座標及標題。
    ax.set(xscale="log", xlabel="C (log scale)", ylabel="Train F1 − Validation F1",
           title=title+" | Generalization Gap")
    # 加入淡色格線。
    ax.grid(alpha=.2)
    # 儲存泛化差距圖片。
    save_fig(fig, name.replace(".png","_gap.png"))


# 主訓練流程：資料檢查、特徵工程、參數搜尋及最終評估。
def train():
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

    # 人工特徵與 M05 完全相同，僅由當前 A/B 文字抽取。
    # scaler 與共用 cosine 詞彙空間只 fit 內部 train。
    # 只從文字抽取特徵；WordNet 是外部英文詞彙知識，不用 PhrasIS。
    print("Extracting lexical and directional features...",flush=True)
    # 預先抽取兩份資料的固定人工特徵。
    raw_tr,raw_val=raw_features(tr),raw_features(val)
    # 顯示人工特徵數，額外加上尚未計算的餘弦相似度。
    print(f"Engineered features: {raw_tr.shape[1]+1}",flush=True)
    # 建立前處理結果快取。
    cache={}
    results=[]
    # 依向量設定取得快取特徵，再套用當前人工特徵權重。
    def vectors(cfg):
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

    # 評估單組超參數並記錄訓練時間、分類成績與方向一致性。
    def evaluate_config(cfg, trial):
        # 取得對應的文字特徵。
        Xtr, Xval = vectors(cfg)
        # 記錄開始訓練的時間。
        start = time.perf_counter()
        # 使用融合特徵訓練 SVM，取得模型及收斂狀態。
        model, converged = fit_svm(cfg, Xtr, tr.label.to_numpy())
        # 計算訓練耗時，包含可能的重試。
        elapsed = time.perf_counter()-start
        # 取得訓練及驗證資料的預測結果。
        tp, vp = model.predict(Xtr), model.predict(Xval)
        # 分別計算兩個集合的分類指標。
        a, b = metrics(tr.label, tp), metrics(val.label, vp)
        # 計算內部驗證集的一致性指標。
        consistency, _ = directional(train_ref, val.instance_id, vp)
        # 彙整試驗編號、參數、收斂狀態及評估結果。
        row = dict(trial=trial, **cfg, converged=converged,
                   # 記錄最後一次求解器的迭代次數與訓練時間。
                   solver_iterations=int(model.n_iter_), fit_seconds=elapsed,
                   **{f"train_{k}":v for k,v in a.items()},
                   **{f"val_{k}":v for k,v in b.items()},
                   **{f"val_{k}":v for k,v in consistency.items()})
        # 計算訓練與驗證的 Weighted F1 差距。
        row["f1_gap"] = a["weighted_f1"]-b["weighted_f1"]
        # 在終端機顯示本次試驗的參數與結果。
        print(f"Trial {trial:02d}: C={cfg['C']:g}, ngram={cfg['ngram_range']}, "
              f"min_df={cfg['min_df']}, class_weight={cfg['class_weight']}, FE weight={cfg['feature_weight']} | "
              f"Train F1={a['weighted_f1']:.4f} Val F1={b['weighted_f1']:.4f} "
              f"converged={converged}")
        # 回傳單次試驗紀錄。
        return row

    # 先跑 baseline C 探索，再跑剩餘組合；初始 6 組 C 探查直接納入 96 組網格。
    # 先跑 baseline C 探索，再跑剩餘組合；初始探索結果直接納入 96 組網格。
    # 取得超參數名稱及順序。
    keys = list(GRID)
    # 建立設定的唯一識別鍵。
    def key(cfg):
        return tuple(cfg[k] for k in keys)
    # 建立初始六組 C 探查設定。
    probes = [dict(**BASE,C=c) for c in GRID["C"]]
    # 建立全部超參數的排列組合。
    grid = [dict(zip(keys, values)) for values in product(*(GRID[k] for k in keys))]
    # 記錄已加入的設定。
    seen = set()
    # 保存不重複且依序排列的設定。
    ordered = []
    # 先處理初始探索，再處理完整網格。
    for cfg in probes+grid:
        # 跳過已加入的組合。
        if key(cfg) not in seen:
            # 標記設定已加入。
            seen.add(key(cfg))
            # 將設定加入實驗順序。
            ordered.append(cfg)
    # 顯示實際不重複的組合數。
    print(f"Unique hyperparameter combinations: {len(ordered)}")

    # 依序執行每個超參數設定。
    for i,cfg in enumerate(ordered,start=1):
        # 訓練及評估本組設定。
        row = evaluate_config(cfg,i)
        # 將結果加入清單。
        results.append(row)
        # 每完成一組就更新 CSV。
        pd.DataFrame(results).to_csv(TABLE/"search_results.csv", index=False)
        # 初始 C 探索完成後輸出專用圖表。
        if i==len(probes):
            # 將已完成的探索結果轉為資料表。
            probe = pd.DataFrame(results)
            # 儲存探索結果。
            probe.to_csv(TABLE/"probe_c_curve.csv", index=False)
            plot_c_curve(probe,"01_probe_c_curve.png","M06 | Baseline C Sweep")

    # 主標準與 M01 一致：內部驗證 Weighted F1 最大。
    # 同分時以 HardCons、SoftCons 較高優先，再選較小 C。
    # 將所有試驗結果轉成資料表。
    df = pd.DataFrame(results)
    # 先依收斂狀態排序，再比較 F1、一致性、C 與試驗編號。
    ranked = df.sort_values(["converged","val_weighted_f1","val_hard_cons",
                             "val_soft_cons","C","trial"],
                            ascending=[False,False,False,False,True,True])
    # 儲存排序後的完整結果。
    ranked.to_csv(TABLE/"search_results_ranked.csv",index=False)
    # 僅保留已收斂的設定作為最終候選。
    valid = ranked[ranked.converged]
    # 若沒有收斂模型則停止。
    if valid.empty:
        raise RuntimeError("所有組別均未收斂；請檢查求解器設定")
    # 取得排名最高的已收斂試驗編號。
    best_id = int(valid.iloc[0].trial)
    # 找出該試驗原始紀錄。
    winner = next(row for row in results if row["trial"]==best_id)
    # 取出最佳超參數。
    cfg = {k:winner[k] for k in keys}
    # 儲存最佳設定與結果。
    (OUT/"best_config.json").write_text(json.dumps(winner,indent=2),encoding="utf-8")
    # 篩選與最佳模型相同 TF-IDF 及類別權重的試驗。
    same = df[df.ngram_range.map(lambda t: tuple(t)==tuple(cfg["ngram_range"])) &
              df.min_df.eq(cfg["min_df"]) &
              df.class_weight.fillna("None").eq(str(cfg["class_weight"])) &
              df.feature_weight.eq(cfg["feature_weight"])]
    plot_c_curve(same,"02_best_setting_c_curve.png","M06 | Selected TF-IDF Settings")
    # 取排名前十的收斂模型並反轉顯示順序。
    top=valid.head(10).iloc[::-1]
    # 建立排名圖。
    fig,ax=plt.subplots(figsize=(9,5))
    # 繪製水平 F1 長條圖。
    bars=ax.barh([f"Trial {i}" for i in top.trial],top.val_weighted_f1,color=GREEN)
    # 在長條旁標示分數。
    ax.bar_label(bars,fmt="%.4f",padding=4)
    # 設定橫軸範圍及圖表標題。
    ax.set(xlim=(0,1.12),xlabel="Internal validation Weighted F1",
           title="M06 | Top 10 Converged Configurations")
    # 儲存前十名圖表。
    save_fig(fig,"03_top10_parameters.png")

    # 完整官方 train 重新 fit 向量器與特徵 scaler，dev 到此才使用。
    # 使用完整官方訓練資料重新擬合向量器和人工特徵標準化器。
    text_full,fe_full,rawfull,state=fit_features(tr_full,raw_features(tr_full),cfg)
    # 使用重新擬合的狀態轉換官方開發集。
    text_dev,fe_dev,rawdev=transform_features(dev,raw_features(dev),state)
    # 依最佳人工特徵權重融合完整訓練矩陣。
    Xfull=fuse(text_full,fe_full,cfg["feature_weight"])
    # 以相同權重融合開發集矩陣。
    Xdev=fuse(text_dev,fe_dev,cfg["feature_weight"])
    # 以選定參數及完整訓練特徵重新訓練 SVM。
    model,converged=fit_svm(cfg,Xfull,tr_full.label.to_numpy())
    # 若最終模型未收斂則停止輸出。
    if not converged:
        raise RuntimeError("最佳模型在完整訓練集未收斂，停止輸出最終模型")
    # 將特徵轉換狀態、分類器與最佳參數封裝。
    bundle={**state,"classifier":model,"config":cfg,"feature_weight":cfg["feature_weight"]}
    # 儲存可供後續推論的完整模型組合。
    joblib.dump(bundle,MODELS/"m06_feature_svm.joblib")
    # ID 僅用於特徵表核對，模型未使用 ID。
    for df0,raw,name in [(tr_full,rawfull,"train"),(dev,rawdev,"dev")]:
        output=raw.copy()
        output.insert(0,"instance_id",df0.instance_id.to_numpy())
        output.to_csv(TABLE/f"{name}_engineered_features.csv",index=False)

    # 每個標準差變動的平均係數強度，而非因果特徵重要性。
    # 係數絕對值乘上標準化後的特徵權重，解釋每一標準差變動的係數大小。
    # 取得人工特徵的欄位名稱。
    names=state["feature_names"]
    # 取各類別人工特徵係數的絕對值並計算平均。
    magnitude=np.abs(model.coef_[:,-len(names):]).mean(axis=0)
    # 乘回融合時的縮放比例，表示每標準差變動對決策分數的係數強度。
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
    ax.set(xlabel="Mean absolute coefficient per standardized feature",
           title="M06 | Top engineered feature coefficients")
    save_fig(fig,"07_engineered_feature_coefficients.png")
    tp=model.predict(Xfull)
    # 預測官方開發集的標籤。
    pred=model.predict(Xdev)
    # 取得各類別的決策分數，這些分數不是機率。
    margins=model.decision_function(Xdev)
    # 核對官方開發集參考標籤。
    check_reference(dev,dev_ref)
    # 計算訓練集及開發集的分類指標。
    a,b=metrics(tr_full.label,tp),metrics(dev.label,pred)
    # 分別處理兩個集合的方向一致性。
    for df0,pr,ref,sco,name in [(tr_full,tp,train_ref,a,"train"),(dev,pred,dev_ref,b,"dev")]:
        # 取得一致性指標與詳細配對結果。
        d,detail=directional(ref,df0.instance_id,pr)
        # 將一致性指標加入原有評估結果。
        sco.update(d)
        # 保存各集合的配對明細。
        detail.to_csv(TABLE/f"{name}_consistency.csv",index=False)
    summary={"model":"M06_TFIDF_FE_LinearSVM","seed":SEED,
             "engineered_feature_count":len(names),"wordnet_version":wn.get_version(),
             "best_config":winner,"train":a,"official_dev":b,
             "score_note":"Local SoftCons/HardCons, not official scorer",
             "margin_note":"LinearSVC decision_function values are not probabilities"}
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
    for i,name in enumerate(model.classes_):
        # 依分類器的類別順序儲存各類別決策分數。
        detail[f"margin_{name}"]=margins[:,i]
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
    ax.set(xlabel="Predicted",ylabel="Gold",title="M06 | Development Confusion Matrix")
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
    ax.set_title("M06 | Final Metrics",pad=34)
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
    ax.set_title("M06 | Per-Class Development Metrics",pad=34)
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
    # 載入已訓練的 M06 模型及特徵轉換設定。
    bundle=joblib.load(MODELS/"m06_feature_svm.joblib")
    # 抽取新資料特徵並使用已保存的前處理器轉換。
    text,fe,_=transform_features(df,raw_features(df),bundle)
    # 依訓練時的權重融合文字與人工特徵。
    X=fuse(text,fe,bundle["feature_weight"])
    # 建立預測檔案所在的資料夾。
    destination.parent.mkdir(parents=True,exist_ok=True)
    pd.DataFrame({"instance_id":df.instance_id,"label":bundle["classifier"].predict(X)}).to_csv(destination,index=False)


# 只有直接執行此檔案才進入命令列流程。
if __name__=="__main__":
    # 建立命令列參數解析器。
    parser=argparse.ArgumentParser()
    # 指定選用的預測資料路徑。
    parser.add_argument("--predict",type=Path)
    # 指定預測輸出路徑及預設檔名。
    parser.add_argument("--output",type=Path,default=OUT/"test_submission.csv")
    # 解析使用者提供的參數。
    args=parser.parse_args()
    # 若指定預測檔案則進入推論模式。
    if args.predict:
        # 使用指定輸入及輸出路徑。
        predict(args.predict,args.output)
    else:
        # 執行完整訓練與評估流程。
        train()
