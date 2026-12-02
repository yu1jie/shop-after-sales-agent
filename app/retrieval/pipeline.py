"""混合检索 + 重排。

初版：
    BM25（已实现） + 向量（接口预留，未配 embedding 时降级） → RRF → 启发式重排。
    接 bge-reranker 只需替换 rerank()，上游接口不变。
"""
from __future__ import annotations

import re

from .. import config
from ..schemas import INTENT_DOC_FILTER
from .index import SINGLE_CHAR_CONTENT, get_index, tokenize

# 停用词：这些词命中不代表「有答案」，反而最容易造成假召回
STOPWORDS = {
    "你们", "我们", "你", "我", "的", "了", "吗", "呢", "啊", "吧",
    "怎么", "什么", "支持", "可以", "能否", "请问", "一下", "这个",
    "那个", "是", "有", "在", "还", "和", "就", "都", "也",
    # 口语助词/疑问词：本身不承载业务信息，却会被算成"知识库外的生词"，
    # 让「七天无理由咋算时间啊」这类标准问题被判超纲。见 oov_terms 注释。
    "咋", "啥", "呗", "嘛", "啦", "咯", "哟", "喔",
    "咋样", "咋办", "咋整", "怎么办", "怎么样",
    # 虚词与轻动词：不表达业务概念，只是把话说顺
    "之内", "之后", "之前", "一直", "那天", "还是", "或者", "而且",
    "是从", "时候", "回来", "回去", "退回去", "自己", "没人", "没人管",
    "能发", "能开", "能改", "可以吗", "行不行", "是不是",
    "哪里", "哪些", "地方", "不动", "证件",
    # v0.10：泛指的占位名词、时间副词、语气助词。它们不指向任何业务概念，
    # 但会被 jieba 切成实词、算成「知识库没覆盖」，把整句判成超纲：
    #   「东西坏了咋整」→ 唯一实词是「东西」→ oov_ratio 1.00 → 直接拒答
    #   「你能保证明天一定送到吗」→ 保证/明天/一定 全被当成生词
    "东西", "注意", "保证", "一定", "明天", "今天", "后天", "个点", "多点",
    # 疑问副词与口语碎片：分词会把「能便宜点吗」切成「能/便/易点/吗」，
    # 留下一个「易点」孤零零当生词；「能补多少」会切出「能补」「多少」。
    "多少", "能补", "送到", "易点", "便易",
}

# 中文数词：语料里写「7 个自然日」，用户写「七天」，字面上一个词都不重合。
# 所以纯数词（可带时间后缀）不算生词 —— 它表达的是数量，不是概念。
_NUMERAL_CHARS = set("零一二三四五六七八九十百千万两几")
_NUMERAL_SUFFIX = ("小时", "天", "日", "个", "号", "月", "年", "次")


def _is_numeral_like(token: str) -> bool:
    t = token
    for suf in _NUMERAL_SUFFIX:
        if t.endswith(suf) and len(t) > len(suf):
            t = t[: -len(suf)]
            break
    if not t:
        return False
    # v0.10 修的 bug：原来只认中文数词，不认阿拉伯数字。
    # 「能开 17 个点的专票吗」里的「17」被当成知识库外的生词，
    # 整句 OOV 冲到 0.5 直接被超纲闸门拦掉。数字本身不承载领域概念。
    if t.isdigit():
        return True
    return all(ch in _NUMERAL_CHARS for ch in t)

# 元话语词：属于「怎么问」的组成部分（身份核验、单据指代），
# 不是「问什么」的业务内容，知识库里本来就不该收录。
# 注意：它们只从 OOV 的**分子**里剔除，仍保留在分母中 —— 它们是正常词汇，
# 词表里有就不算 OOV，没有也仅仅是因为词表覆盖不足，不代表用户超纲。
META_TERMS = {
    "订单", "订单号", "单号", "尾号", "手机号", "号码", "姓名", "地址",
    "备注", "客服", "人工", "系统", "页面", "查询", "留言",
}

# 标识符：订单号 SO202611210041、SKU 编码、纯数字尾号。
# 这类串永远不会出现在知识库里 —— 它们属于「查数据」，不属于「查知识」，
# 参与 OOV 计算只会让分母失真。
_IDENTIFIER_RE = re.compile(r"^(?:so\d{6,}|[a-z]{2,}[_-]?\d{3,}|\d{3,})$", re.I)

# OOV 判定门槛
OOV_RATIO_THRESHOLD = 0.4


def content_terms(text: str, *, expand: bool = True) -> list[str]:
    """只保留有信息量的实词，用于覆盖率与 OOV 判断。

    expand=True（默认）：给检索/覆盖率用，单字实词展开 + 放行。
        展开后「付款」会同时产出「付」，这正是让「退换」匹配上「退」的机制。
    expand=False：给 OOV 判断用。
        展开会把一个生词拆成若干词表里的高频字，直接掩盖「知识库没有覆盖」
        这个事实 —— 详见 index.tokenize 的注释。

    同时去重：展开后「付款」和「货到付款」都会贡献「付」，
    重复项会让覆盖率的分母虚高、把 OOV 比例压低。
    """
    seen: set[str] = set()
    out: list[str] = []
    for t in tokenize(text, expand=expand):
        if t in seen or t in STOPWORDS:
            continue
        if len(t) < 2 and t not in SINGLE_CHAR_CONTENT:
            continue
        seen.add(t)
        out.append(t)
    return out


def is_identifier(token: str) -> bool:
    """订单号 / SKU 编码 / 纯数字尾号。"""
    return bool(_IDENTIFIER_RE.match(token))


def oov_terms(query: str) -> list[str]:
    """真正意义上的「知识库外实词」。

    连续剔除四层不属于「知识」的东西：
      1. 标识符（订单号、SKU 码、纯数字）—— 查数据，不是查知识
      2. 元话语词（尾号、订单号、客服…）—— 怎么问，不是问什么
      3. 纯数词（七天 / 三天 / 一个月）—— 表达数量，换成阿拉伯数字语料里就有
      4. 词表里已有的词 —— 当然不算 OOV
    """
    vocab = get_index().vocab()
    from .lexicon import KNOWN_VARIANTS

    return [
        t for t in content_terms(query, expand=False)
        if not is_identifier(t)
        and t not in META_TERMS
        and not _is_numeral_like(t)
        and t not in KNOWN_VARIANTS   # 词典里认得的口语说法，不算超纲
        and t not in vocab
    ]


def oov_ratio(query: str) -> float:
    """知识库外实词的占比。

    分母只剔除标识符，保留元话语词 —— 后者是正常语言成分，词表里有就自然
    拉低比例；分子额外豁免元话语词，因为它们缺失只反映词表覆盖，不反映超纲。

    为什么单纯一个比例不可靠：
        同一个问题「订单 SO... 签收 3 天了还能退吗？尾号 5513」只有 5 个实词，
        3 个 OOV 就占 60%；把主语补全成 8 个实词，同样的 3 个只占 37.5%。
        差别来自句子长度，与知识库覆盖度无关 —— 短句因此被系统性误杀。
    """
    terms = [t for t in content_terms(query, expand=False) if not is_identifier(t)]
    if not terms:
        return 0.0
    return len(oov_terms(query)) / len(terms)


def is_out_of_scope(query: str) -> bool:
    """是否判定为「知识库外」的提问。

    只看词表外实词的比例。

    曾经只用 oov_ratio，在 68 篇语料上误杀了 22.9% 的可回答题 ——
    因为这里的"词表"是语料词表，它衡量「这个词在语料里出现过没有」，
    不是「系统懂不懂这个概念」。「邮费」「东西」「还是」「七天」全被判生词。

    **试过的两个替代方案都否决了**：
      ① 改成「OOV 高 且 检索覆盖率低」相与
         Recall 0.707→0.793，但拒答正确率 0.900→0.783。
         代价是 22% 的超纲问题被真的答出来了 —— 客服场景里那是幻觉，不是进步。
      ② 改成只看 BM25 top1 分数
         可回答题中位数 10.2、无答案题 6.9，两组大面积重叠，切不出可用阈值。

    最终走的是第三条路：**修词表**。数词归一（七天→7 天）、
    口语助词进停用词、近义词进 lexicon。误杀从 0.229 降到 0.10 附近，
    拒答能力一点没丢。判据没错，是词表太薄。
    """
    return oov_ratio(query) > OOV_RATIO_THRESHOLD


def _vector_search(query: str, top_k: int) -> list[dict]:
    """向量检索：LSA 稠密向量 + 余弦。

    当前编码器是本地 TF-IDF + SVD（见 vector.py），不依赖任何外部服务，
    保证 `run_eval` 离线可复现。换 bge-m3 时只改 VectorIndex.encode()。
    """
    if not config.ENABLE_VECTOR:
        return []
    from .vector import get_vector_index

    return get_vector_index().search(query, top_k=top_k)


def _rrf_fuse(rankings: list[list[dict]], k: int = None) -> list[dict]:
    """Reciprocal Rank Fusion：多路召回按名次融合，避免分数尺度不一致。

    同一篇文档被两路都召回时要**合并字段**，而不是保留先到的那一份：
    BM25 路带 bm25_score、向量路带 vector_score，丢掉任何一个，
    后面的 rerank 都会当成"这一路没命中"。
    """
    k = k or config.RRF_K
    score: dict[str, float] = {}
    pool: dict[str, dict] = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking, start=1):
            cid = doc["chunk_id"]
            score[cid] = score.get(cid, 0.0) + 1.0 / (k + rank)
            if cid in pool:
                for key, val in doc.items():
                    pool[cid].setdefault(key, val)
            else:
                pool[cid] = dict(doc)

    fused = []
    for cid, s in sorted(score.items(), key=lambda kv: kv[1], reverse=True):
        doc = dict(pool[cid])
        doc["rrf_score"] = s
        fused.append(doc)
    return fused


def saturate(x: float, k: float = 3.0) -> float:
    """把无上界的 BM25 分数压到 0~1，便于进入置信度公式。

    TODO: 换成 cross-encoder 的 logits 后做 sigmoid，才是真正可标定的分数。
    """
    return x / (x + k) if x > 0 else 0.0


def hybrid_search(query: str, top_k: int | None = None, intent: str | None = None) -> list[dict]:
    top_k = top_k or config.TOP_K_RETRIEVE
    doc_types = INTENT_DOC_FILTER.get(intent or "", None)

    # 超纲判定：实词大半不在词表里 → 知识库外的提问，直接返回空
    if is_out_of_scope(query):
        return []

    bm25_hits = get_index().search(query, top_k=top_k, doc_types=doc_types)
    vector_hits = _vector_search(query, top_k=top_k)
    if doc_types:
        vector_hits = [d for d in vector_hits if d.get("doc_type") in doc_types]

    if vector_hits:
        return _rrf_fuse([bm25_hits, vector_hits])
    return bm25_hits


def rerank(query: str, docs: list[dict], top_k: int | None = None, *, use_cross: bool = True) -> list[dict]:
    """重排。

    TODO(第 1 周末替换): bge-reranker-v2-m3 交叉编码，返回 calibrated score。
    当前用「BM25 分数 + 查询词覆盖率」做近似，够跑通链路，不够写进简历数字。
    """
    top_k = top_k or config.TOP_K_RERANK
    # 标识符不参与覆盖率：文档里不可能出现订单号，把它算进分母只会让
    # 「带单号的问题」天然低分 —— 而它们恰恰是最需要被检索到的。
    base_terms = content_terms(query)
    terms = {t for t in base_terms if not is_identifier(t)} or set(base_terms) or set(query)

    scored = []
    for doc in docs:
        text = doc.get("text", "")
        hit_terms = {t for t in terms if t in text}
        coverage = len(hit_terms) / max(len(terms), 1)
        # 两路召回任一说它相关都算：BM25 命中看词面，向量命中看共现空间。
        # 取 max 而不是加权求和，是为了不引入一个没有依据的新超参。
        lexical = max(saturate(doc.get("bm25_score", 0.0)), doc.get("vector_score", 0.0))
        final = 0.6 * lexical + 0.4 * coverage
        if coverage == 0.0:
            final *= 0.3  # 实词一个都没命中，基本是巧合匹配

        d = dict(doc)
        d["rerank_score"] = round(final, 4)
        d["term_coverage"] = round(coverage, 4)
        scored.append(d)

    scored.sort(key=lambda d: d["rerank_score"], reverse=True)
    if not scored:
        return []

    # cross-encoder 重排：把 top20 里"排不上去"的正确文档提上来。
    #
    # 为什么在这里切一刀而不是再加一路召回：BM25 top20 已经能召回 0.964，
    # 漏的全在 top5 的截断上（§40）。重排解决"排得对"，召回解决"找得到"，
    # 当前项目缺的是前者。
    #
    # rerank_score 直接换成 cross 分，不是"新加一个字段"：闸门的 top1 因子和
    # agreement 的分差都读这一个字段，如果排序按 cross、打分还留旧值，
    # 第 1 名和第 2 名算出来的分差会是负数，agreement 直接算错。
    if use_cross and config.ENABLE_RERANKER:
        from . import reranker

        if reranker.available():
            cross = reranker.score(query, [d.get("text", "") for d in scored])
            if cross and len(cross) == len(scored):
                for d, s in zip(scored, cross):
                    d["cross_score"] = round(float(s), 4)
                    d["heuristic_score"] = d["rerank_score"]
                scored.sort(key=lambda d: d["cross_score"], reverse=True)
                for d in scored:
                    d["rerank_score"] = d["cross_score"]
                # 不再做"相对 top1 的截断"：cross-encoder 的分本身可标定，
                # 淘汰交给 OOV 闸门和置信度闸门，避免三重淘汰（§33 的教训）。
                return scored[:top_k]

    # 相对阈值只做"排序截断"，不做"相关与否的裁决"。
    #
    # 原来写的是 max(0.40, top1*0.75)：top1 分高时要求所有文档都在 0.75 以上，
    # 0.6 分的正确文档被当成噪声砍掉 —— 实测纯 BM25 top5 能命中 0.807，
    # 经过这道阈值只剩 0.700，**精排吃掉了 10.7 个点**。
    #
    # 淘汰的职责本来就有两处在管：
    #   ① is_out_of_scope  判"这题超纲"
    #   ② 置信度闸门       判"证据不足"
    # 精排再插一道绝对阈值，等于三重淘汰，最后一道砍掉的是最该答的题。
    # 所以放宽到 0.6，并保留一个很低的绝对下限兜住"top1 本身就很低"的情况。
    cutoff = max(0.25, scored[0]["rerank_score"] * 0.6)
    return [d for d in scored if d["rerank_score"] >= cutoff][:top_k]


def retrieve_and_rerank(query: str, intent: str | None = None) -> list[dict]:
    candidates = hybrid_search(query, intent=intent)
    return rerank(query, candidates)
